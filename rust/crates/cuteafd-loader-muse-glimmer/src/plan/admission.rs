//! The same physical owners feed offline forecasts and measured startup budgets.
use super::{
    drafter::{self, GlimmerDrafter},
    Config, Family, KvLayout, WeightLayout, ID, MUSE_GLIMMER,
};
use crate::families::muse_glimmer::{weights, AttentionProgramNames, RankWorkspace, PAGE_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    memory_layout::{
        Basis, Category, DeviceKind, DeviceLayout, HostLayout, Item, MemoryKind, MemoryLayout,
    },
    prefix::HostCacheGeometry,
};
use cuteafd_loader_io::media::muse_vision;
use cuteafd_loader_placement::{
    formats::{fitq2::DenseProjectionStaging, trellis_core::ProjectionScratchLayout},
    placement::{self, graph_reserve, planner as p, FfnMode, LayerMode},
    plan::{checkpoint::Checkpoint, fitq_decode, fitq_prefill, fitq_programs::Int8Programs},
    serving_capacity::decode_graph_buckets::BucketsMode,
    shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES},
};
use cuteafd_loader_plan::plan::{
    encoder::{EncoderKind, EncoderPlacement},
    layout::{self, LayoutOptions},
    ExpertPlacement, MediaMode, PlanInput, PlanReport, SolvedPhaseLedger,
};

/// Default installed coordinator program manifest inspected when `opts.workspace_manifest`
/// is `None` (matches `serve-muse-glimmer --manifest` and `run-family.sh` container layouts).
pub const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

#[cfg(any(test, feature = "test-support"))]
std::thread_local! {
    static DEFAULT_MANIFEST_OVERRIDE: std::cell::RefCell<Option<std::path::PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `path` as the fallback installed manifest path inspected when
/// `LayoutOptions::workspace_manifest` is `None` (thread-local, test-only).
#[cfg(any(test, feature = "test-support"))]
pub fn with_default_manifest_for_tests<R>(
    path: &std::path::Path,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<std::path::PathBuf>);
    impl Drop for Reset {
        fn drop(&mut self) {
            DEFAULT_MANIFEST_OVERRIDE.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let previous =
        DEFAULT_MANIFEST_OVERRIDE.with(|slot| slot.borrow_mut().replace(path.to_path_buf()));
    let _reset = Reset(previous);
    f()
}

fn default_installed_manifest_path() -> std::path::PathBuf {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(path) = DEFAULT_MANIFEST_OVERRIDE.with(|slot| slot.borrow().clone()) {
        return path;
    }
    std::path::PathBuf::from(INSTALLED_MANIFEST)
}

/// Select the program manifest path for planning: an explicit `workspace_manifest` always wins
/// (failing closed if unreadable), otherwise use `default_manifest` (normally
/// [`INSTALLED_MANIFEST`]) when it exists on disk.
pub fn resolve_manifest_path<'a>(
    explicit: Option<&'a std::path::Path>,
    default_manifest: &'a std::path::Path,
) -> Option<&'a std::path::Path> {
    explicit.or_else(|| default_manifest.is_file().then_some(default_manifest))
}

/// Compiled row capacity of exported `trellis_glimmer_*_fitq_*_a8` kernels.
pub const FITQ_A8_COMPILED_ROWS: usize = 4096;

/// Compiled per-launch row capacity of exported `trellis_glimmer_*_fitq_*_a8_decode` kernels
/// (`64` rows per launch; `65..=128` decode rows tile cleanly across two 64-row stripes).
pub const FITQ_A8_DECODE_COMPILED_ROWS: usize =
    cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS;

/// Whether Muse-Glimmer 1× RTX (TP1) bucketed decode/verify graphs have cleared live
/// hardware qualification (`#1085`). `DECODE_GRAPH_BUCKETS=auto` resolves ON on 1× RTX
/// (shared ladder `[1, 4, 8, 16, 32, 48, 64]`, plus `[96, 128]` for wide decode) and stays
/// OFF on 2× RTX (TP2) until TP2 golden and graph-census qualification clears (`#1086`).
pub const BUCKETS_QUALIFIED: bool = true;

/// Resolve whether Muse-Glimmer uses bucketed decode/verify graphs at planning and startup.
/// `auto` enables bucketed graphs on qualified 1× RTX (TP1) launches and keeps single-graph
/// mode on 2× RTX (TP2) until TP2 golden and census pass (`#1086`).
/// Fails closed when `BucketsMode::On` is requested with `decode_graphs = false` or zero width.
pub fn resolve_buckets(
    requested: BucketsMode,
    world: usize,
    decode_graphs: bool,
    decode_rows: u32,
) -> Result<bool> {
    match requested {
        BucketsMode::Off => Ok(false),
        BucketsMode::Auto => Ok(BUCKETS_QUALIFIED && world == 1 && decode_graphs && decode_rows > 0),
        BucketsMode::On => {
            ensure!(
                decode_graphs,
                "muse_glimmer: DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"
            );
            ensure!(
                decode_rows > 0,
                "muse_glimmer: DECODE_GRAPH_BUCKETS=on requires positive DECODE_ROWS"
            );
            Ok(true)
        }
    }
}

/// Extended bucket rungs above 128 rows for Muse-Glimmer wide decode (`129..=512`, #1117):
/// each rung aligns on a 64-row FITQ INT8 decode stripe boundary.
pub const GLIMMER_WIDE_EXTRA_RUNGS: [usize; 4] = [192, 256, 384, 512];

/// Reachable body-graph bucket widths for a Muse-Glimmer launch: the shared clamped
/// zero-waste ladder for `decode_rows <= 128`, extended with `[192, 256, 384, 512]`
/// when `decode_rows > 128`, or the single fixed masked width when unbucketed.
pub fn decode_graph_rungs(decode_rows: usize, bucketed: bool) -> Vec<usize> {
    if decode_rows == 0 {
        return Vec::new();
    }
    if bucketed {
        if decode_rows <= 128 {
            return cuteafd_loader_placement::serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets(
                decode_rows,
            );
        }
        let mut widths: Vec<usize> = cuteafd_loader_placement::serving_capacity::decode_graph_buckets::WIDE_ZERO_WASTE_ROW_BUCKETS
            .into_iter()
            .chain(GLIMMER_WIDE_EXTRA_RUNGS)
            .map(|bucket| bucket.min(decode_rows))
            .collect();
        if widths.last().copied().unwrap_or(0) < decode_rows {
            widths.push(decode_rows);
        }
        widths.sort_unstable();
        widths.dedup();
        widths
    } else {
        vec![decode_rows]
    }
}

/// Smallest Muse-Glimmer decode-graph bucket rung `>= live_rows` within `max_rows`
/// (matching [`decode_graph_rungs`]), or fixed `max_rows` when unbucketed.
pub fn decode_graph_bucket(live_rows: usize, max_rows: usize, bucketed: bool) -> usize {
    if max_rows == 0 {
        return 0;
    }
    if !bucketed {
        return max_rows;
    }
    let rows = live_rows.clamp(1, max_rows);
    decode_graph_rungs(max_rows, true)
        .into_iter()
        .find(|&rung| rung >= rows)
        .unwrap_or(max_rows)
}

/// Number of captured body-graph executables per bucket rung on one rank:
/// 1 whole-body graph on TP1 (`Key::Body(rows)`), or `2 * layers` rank-local
/// attention/FFN sections on TP2 (`Key::Attention`/`Key::FeedForward`). The
/// vocabulary head (`lm_head` + softcap) always executes outside capture at exact
/// `live_rows` (`BucketedTailCapturePolicy::ExactRowOutsideGraph`).
pub fn graph_keys_per_rung(world: usize, layers: usize) -> usize {
    if world == 1 {
        1
    } else {
        2 * layers
    }
}

/// Provisional per-rank TP2 graph-reserve estimate (2 MiB aligned) for
/// `decode_graph_rungs(decode_rows, bucketed).len() * 2 * layers` body sections.
pub fn tp2_graph_reserve_estimate_bytes(
    layers: usize,
    bucketed: bool,
    decode_rows: usize,
    rtx_bytes: u64,
) -> Result<u64> {
    let rungs = decode_graph_rungs(decode_rows, bucketed).len() as u64;
    ensure!(rungs > 0, "muse_glimmer: empty decode-graph bucket ladder");
    let count = rungs
        .checked_mul(graph_keys_per_rung(2, layers) as u64)
        .context("Glimmer TP2 graph executable count overflow")?;
    let arch = placement::ArchContext::coordinator(rtx_bytes, None);
    Ok(count
        .checked_mul(arch.graph_executable_bytes)
        .context("Glimmer TP2 graph reserve overflow")?
        .next_multiple_of(graph_reserve::GRAPH_CHUNK))
}

const MIB: u64 = 1 << 20;

/// SM120 RTX PRO 6000 `PROFILE=census` measured 13-rung (`[1..512]`) bucketed
/// decode-graph working set for 1× RTX FITQ2-K6 D512 (#1117, job `#45909`,
/// `other_bytes == 0`): `graph_cache.charged = 88,080,384 B` (`84 MiB` at Ready,
/// `90,177,536 B` = `86 MiB` after warm-prelude `Body(1, 256)`), peak single-rung
/// growth `16 MiB` (`Body(512, 64)`). Shared working-set policy (`resolve_working_set`)
/// yields `soft = 182 MiB`, `headroom = 32 MiB`, `hard = 214 MiB` (`224,395,264 B`).
pub const TP1_BUCKETED_FITQ2_D512_WORKING_SET: graph_reserve::WorkingSet =
    graph_reserve::WorkingSet {
        w1: 86 * MIB,
        step_growth: 16 * MIB,
        capture_growth: 16 * MIB,
    };

fn tp1_bucketed_working_set(is_fitq: bool, decode_rows: u32) -> graph_reserve::WorkingSet {
    if is_fitq && decode_rows > 128 {
        TP1_BUCKETED_FITQ2_D512_WORKING_SET
    } else {
        let base = if is_fitq {
            TP1_BUCKETED_FITQ2_WORKING_SET
        } else {
            TP1_BUCKETED_BF16_WORKING_SET
        };
        graph_reserve::scale_working_set_for_rows(base, decode_rows)
    }
}

/// SM120 RTX PRO 6000 `PROFILE=census` measured 7-rung (`[1, 4, 8, 16, 32, 48, 64]`)
/// bucketed decode-graph working set for 1× RTX FITQ2-K6 (#1085, job `#31912`,
/// `other_bytes == 0`): `graph_cache.charged = 48,234,496 B` (`46 MiB`, 23 × 2 MiB slabs,
/// `live_nodes = 14,476`, `live_execs = 7`; ~6.57 MiB/rung -> `8 MiB` single-rung growth).
/// Shared working-set policy (`resolve_working_set`) yields `soft = 142 MiB`,
/// `headroom = 16 MiB`, `hard = 158 MiB` (`165,675,008 B`) at D64 (`204 MiB` scaled at D128).
pub const TP1_BUCKETED_FITQ2_WORKING_SET: graph_reserve::WorkingSet = graph_reserve::WorkingSet {
    w1: 46 * MIB,
    step_growth: 8 * MIB,
    capture_growth: 8 * MIB,
};

/// SM120 RTX PRO 6000 `PROFILE=census` measured 7-rung (`[1, 4, 8, 16, 32, 48, 64]`)
/// bucketed decode-graph working set for 1× RTX BF16 (#1085, job `#31921`,
/// `other_bytes == 0`): `graph_cache.charged = 14,680,064 B` (`14 MiB`, 7 × 2 MiB slabs,
/// `live_nodes = 5,740`, `live_execs = 7`; `2 MiB`/rung).
/// Shared working-set policy (`resolve_working_set`) yields `soft = 110 MiB`,
/// `headroom = 4 MiB`, `hard = 114 MiB` (`119,537,664 B`) at D64 (`128 MiB` scaled at D128).
pub const TP1_BUCKETED_BF16_WORKING_SET: graph_reserve::WorkingSet = graph_reserve::WorkingSet {
    w1: 14 * MIB,
    step_growth: 2 * MIB,
    capture_growth: 2 * MIB,
};

/// Wave 119 #35364, SM120 BF16 TP2, i8/i8 KV. Each rank captured 728 sections
/// (7,175 nodes) and charged 88 MiB at Ready and first request. Native capture
/// deltas peaked at 4 MiB individually and 16 MiB across one 104-section rung.
const TP2_BUCKETED_BF16_WORKING_SET: graph_reserve::WorkingSet = graph_reserve::WorkingSet {
    w1: 88 * MIB,
    step_growth: 16 * MIB,
    capture_growth: 4 * MIB,
};

/// Minimum resident graph-cache reserve (bytes per rank) required to prewarm
/// Muse-Glimmer decode/verify graphs without startup prewarm failure:
/// - TP1 bucketed: measured SM120 `W1` (`14 MiB` BF16 / `46 MiB` FITQ2 @ D64,
///   scaled proportionally at D128 to `28 MiB` / `92 MiB`).
/// - TP1 single-graph: `2 MiB` BF16 (1 slab; old `4 MiB` reserve fits cleanly),
///   `8 MiB` FITQ2 @ D64 / `16 MiB` @ D128.
/// - TP2: BF16 D64 bucketed defaults to 192 MiB under the measured working-set policy.
///   Keep the tested 104 MiB minimum for explicit overrides because both ranks
///   reached W1 at capture 721 of 728, so a hard stop at W1 would truncate prewarm.
///   Other estimates are provisional (`16 MiB` single-graph,
///   `158 MiB` FITQ2 floor bucketed @ D64).
pub fn min_graph_reserve_bytes(
    world: usize,
    layers: usize,
    bucketed: bool,
    decode_rows: usize,
    is_fitq: bool,
    rtx_bytes: u64,
) -> Result<u64> {
    let rows_u32 = u32::try_from(decode_rows).context("Glimmer decode_rows overflow")?;
    if world == 1 {
        if bucketed {
            Ok(tp1_bucketed_working_set(is_fitq, rows_u32).w1)
        } else if is_fitq {
            Ok((if decode_rows > 64 { 16 } else { 8 }) * MIB)
        } else {
            Ok(graph_reserve::GRAPH_CHUNK)
        }
    } else if world == 2 {
        let mut estimate =
            tp2_graph_reserve_estimate_bytes(layers, bucketed, decode_rows, rtx_bytes)?;
        if is_fitq && bucketed {
            let tp1_fitq = graph_reserve::resolve_working_set(
                None,
                None,
                None,
                0,
                tp1_bucketed_working_set(true, rows_u32),
            )?;
            estimate = estimate.max(tp1_fitq.bytes);
        }
        Ok(estimate)
    } else {
        Ok(graph_reserve::envelope_bytes(
            graph_reserve::GraphFamily::MuseGlimmer,
            world,
            0,
        ))
    }
}

/// Resolve one rank's decode-graph reserve policy from explicit override strings
/// (`GPU_GRAPH_RESERVE`, `GPU_GRAPH_RESERVE_EXTRA`, `GPU_GRAPH_RESERVE_EXTRA_CAP`).
#[allow(clippy::too_many_arguments)]
pub fn graph_policy_with(
    text: Option<&str>,
    extra: Option<&str>,
    cap: Option<&str>,
    world: usize,
    rank: usize,
    layers: usize,
    decode_graphs: bool,
    bucketed: bool,
    decode_rows: usize,
    is_fitq: bool,
    rtx_bytes: u64,
) -> Result<(graph_reserve::Resolved, bool)> {
    if !decode_graphs {
        return Ok((graph_reserve::disabled(rank), false));
    }
    let rungs = decode_graph_rungs(decode_rows, bucketed).len() as u64;
    ensure!(rungs > 0, "muse_glimmer: empty decode-graph bucket ladder");
    let rows_u32 = u32::try_from(decode_rows).context("Glimmer decode_rows overflow")?;
    if world == 1 {
        if bucketed {
            let measured = tp1_bucketed_working_set(is_fitq, rows_u32);
            let policy = graph_reserve::resolve_working_set(text, extra, cap, rank, measured)?;
            let assumed = decode_rows > 64
                && !(is_fitq && decode_rows == 512)
                && !policy.is_user_total();
            Ok((policy, assumed))
        } else if is_fitq {
            let base = if decode_rows > 64 { 7 } else { 3 } * graph_reserve::GRAPH_CHUNK;
            let policy = graph_reserve::resolve_with_extra(
                text,
                extra,
                cap,
                rank,
                false,
                base,
                graph_reserve::GRAPH_CHUNK,
            )?;
            Ok((policy, !policy.is_user_total()))
        } else {
            let policy = graph_reserve::resolve_with_extra(
                text,
                extra,
                cap,
                rank,
                false,
                0,
                graph_reserve::GRAPH_CHUNK,
            )?;
            let assumed = decode_rows > 64 && !policy.is_user_total();
            Ok((policy, assumed))
        }
    } else if world == 2 && layers == 52 && bucketed && decode_rows == 64 && !is_fitq {
        let policy = graph_reserve::resolve_working_set(
            text, extra, cap, rank, TP2_BUCKETED_BF16_WORKING_SET,
        )?;
        Ok((policy, false))
    } else if world == 2 {
        let mut estimate =
            min_graph_reserve_bytes(world, layers, bucketed, decode_rows, is_fitq, rtx_bytes)?;
        if layers == 52 && bucketed && decode_rows > 64 && !is_fitq {
            // Wider BF16 ladders include all D64 rungs. Scale the measured working
            // set only for the provisional default, keeping the override minimum.
            let scaled = graph_reserve::scale_working_set_for_rows(
                TP2_BUCKETED_BF16_WORKING_SET,
                rows_u32,
            );
            let floor = graph_reserve::resolve_working_set(None, None, None, rank, scaled)?;
            estimate = estimate.max(floor.bytes);
        }
        let policy = graph_reserve::resolve_envelope(text, extra, cap, rank, estimate)?;
        Ok((policy, !policy.is_user_total()))
    } else {
        let estimate = graph_reserve::envelope_bytes(
            graph_reserve::GraphFamily::MuseGlimmer,
            world,
            rank,
        );
        let policy = graph_reserve::resolve_envelope(text, extra, cap, rank, estimate)?;
        Ok((policy, !policy.is_user_total()))
    }
}

/// Resolve one rank's decode-graph reserve policy and whether its default is provisional.
#[allow(clippy::too_many_arguments)]
pub fn graph_policy(
    world: usize,
    rank: usize,
    layers: usize,
    decode_graphs: bool,
    bucketed: bool,
    decode_rows: usize,
    is_fitq: bool,
    rtx_bytes: u64,
) -> Result<(graph_reserve::Resolved, bool)> {
    if !decode_graphs {
        return Ok((graph_reserve::disabled(rank), false));
    }
    let text = graph_reserve::read_env("GPU_GRAPH_RESERVE")?;
    let extra = graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    graph_policy_with(
        text.as_deref(),
        extra.as_deref(),
        cap.as_deref(),
        world,
        rank,
        layers,
        decode_graphs,
        bucketed,
        decode_rows,
        is_fitq,
        rtx_bytes,
    )
}

#[derive(Debug, Clone)]
pub struct ResolvedGraphPlan {
    pub bucketed: bool,
    pub rungs: Vec<usize>,
    pub policies: Vec<(graph_reserve::Resolved, bool)>,
    pub fallback_note: Option<String>,
}

/// Resolve bucket mode and per-rank graph reserves jointly at plan time, checking
/// any explicit `GPU_GRAPH_RESERVE` against the measured multi-rung / single-graph
/// minimum before startup prewarm can fail:
/// - Under `DECODE_GRAPH_BUCKETS=auto`, an explicit reserve smaller than the multi-rung
///   working set drops cleanly to single-graph mode when it still covers single-graph
///   prewarm (e.g., an old `4 MiB` BF16 reserve), or fails closed naming the required
///   size in MiB when it cannot fit even a single graph (e.g., `4 MiB` on FITQ2).
/// - Under explicit `DECODE_GRAPH_BUCKETS=on`, an explicit reserve smaller than the
///   multi-rung working set fails closed at plan time naming the required size in MiB.
#[allow(clippy::too_many_arguments)]
pub fn resolve_graph_plan_with(
    text: Option<&str>,
    extra: Option<&str>,
    cap: Option<&str>,
    requested_buckets: BucketsMode,
    world: usize,
    layers: usize,
    decode_graphs: bool,
    decode_rows: usize,
    is_fitq: bool,
    rtx_bytes: &[u64],
) -> Result<ResolvedGraphPlan> {
    ensure!(
        rtx_bytes.len() == world,
        "Glimmer graph plan rtx_bytes ({}) != world ({world})",
        rtx_bytes.len()
    );
    let rows_u32 = u32::try_from(decode_rows).context("Glimmer decode_rows overflow")?;
    let requested_bucketed = resolve_buckets(requested_buckets, world, decode_graphs, rows_u32)?;
    if !decode_graphs {
        return Ok(ResolvedGraphPlan {
            bucketed: false,
            rungs: decode_graph_rungs(decode_rows, false),
            policies: (0..world)
                .map(|rank| (graph_reserve::disabled(rank), false))
                .collect(),
            fallback_note: None,
        });
    }
    let build_policies = |bucketed: bool| -> Result<Vec<(graph_reserve::Resolved, bool)>> {
        (0..world)
            .map(|rank| {
                graph_policy_with(
                    text,
                    extra,
                    cap,
                    world,
                    rank,
                    layers,
                    true,
                    bucketed,
                    decode_rows,
                    is_fitq,
                    rtx_bytes[rank],
                )
            })
            .collect()
    };
    let mut bucketed = requested_bucketed;
    let mut policies = build_policies(bucketed)?;
    let mut fallback_note = None;

    if policies.iter().all(|(p, _)| p.bytes == 0) {
        if requested_buckets == BucketsMode::On {
            let need = min_graph_reserve_bytes(world, layers, true, decode_rows, is_fitq, rtx_bytes[0])?;
            anyhow::bail!(
                "muse_glimmer: DECODE_GRAPH_BUCKETS=on requires a non-zero GPU_GRAPH_RESERVE \
                 (at least {} MiB for {}-rung bucketed decode graphs; got 0 MiB)",
                need.div_ceil(MIB),
                decode_graph_rungs(decode_rows, true).len()
            );
        }
        bucketed = false;
        return Ok(ResolvedGraphPlan {
            bucketed,
            rungs: decode_graph_rungs(decode_rows, false),
            policies,
            fallback_note: None,
        });
    }

    if bucketed {
        let bucket_rungs = decode_graph_rungs(decode_rows, true).len();
        let mut short_bucket: Option<(usize, u64, u64)> = None;
        for (rank, (policy, _)) in policies.iter().enumerate() {
            if !policy.is_user_total() {
                continue;
            }
            let need = min_graph_reserve_bytes(
                world,
                layers,
                true,
                decode_rows,
                is_fitq,
                rtx_bytes[rank],
            )?;
            if policy.bytes < need {
                short_bucket = Some((rank, policy.bytes, need));
                break;
            }
        }
        if let Some((rank, got, need)) = short_bucket {
            let got_mib = got as f64 / MIB as f64;
            let need_mib = need.div_ceil(MIB);
            if requested_buckets == BucketsMode::On {
                anyhow::bail!(
                    "muse_glimmer: explicit GPU_GRAPH_RESERVE ({got_mib:.1} MiB on rank {rank}) is below \
                     the {need_mib} MiB required for {bucket_rungs}-rung bucketed decode graphs \
                     (raise GPU_GRAPH_RESERVE to at least {need_mib} MiB, unset it for the calibrated \
                     default, or set DECODE_GRAPH_BUCKETS=off)"
                );
            }
            // DECODE_GRAPH_BUCKETS=auto: drop to single-graph mode if every explicit override
            // covers the single-graph minimum (or is 0); otherwise fail closed naming both sizes.
            let single_policies = build_policies(false)?;
            for (s_rank, (s_policy, _)) in single_policies.iter().enumerate() {
                if !s_policy.is_user_total() || s_policy.bytes == 0 {
                    continue;
                }
                let single_need = min_graph_reserve_bytes(
                    world,
                    layers,
                    false,
                    decode_rows,
                    is_fitq,
                    rtx_bytes[s_rank],
                )?;
                if s_policy.bytes < single_need {
                    anyhow::bail!(
                        "muse_glimmer: explicit GPU_GRAPH_RESERVE ({:.1} MiB on rank {s_rank}) is below \
                         the {} MiB required for single-graph decode (and {need_mib} MiB for \
                         {bucket_rungs}-rung bucketed decode graphs); raise GPU_GRAPH_RESERVE, unset \
                         it for the calibrated default, or set DECODE_GRAPHS=off",
                        s_policy.bytes as f64 / MIB as f64,
                        single_need.div_ceil(MIB),
                    );
                }
            }
            let note = format!(
                "DECODE_GRAPH_BUCKETS=auto dropped to single-graph decode: explicit GPU_GRAPH_RESERVE \
                 ({got_mib:.1} MiB on rank {rank}) is below the {need_mib} MiB required for \
                 {bucket_rungs}-rung bucketed graphs."
            );
            bucketed = false;
            policies = single_policies;
            fallback_note = Some(note);
        }
    } else {
        for (rank, (policy, _)) in policies.iter().enumerate() {
            if !policy.is_user_total() || policy.bytes == 0 {
                continue;
            }
            let single_need = min_graph_reserve_bytes(
                world,
                layers,
                false,
                decode_rows,
                is_fitq,
                rtx_bytes[rank],
            )?;
            if policy.bytes < single_need {
                anyhow::bail!(
                    "muse_glimmer: explicit GPU_GRAPH_RESERVE ({:.1} MiB on rank {rank}) is below \
                     the {} MiB required for single-graph decode; raise GPU_GRAPH_RESERVE, unset it \
                     for the calibrated default, or set DECODE_GRAPHS=off",
                    policy.bytes as f64 / MIB as f64,
                    single_need.div_ceil(MIB),
                );
            }
        }
    }

    Ok(ResolvedGraphPlan {
        bucketed,
        rungs: decode_graph_rungs(decode_rows, bucketed),
        policies,
        fallback_note,
    })
}

/// Resolve bucket mode and per-rank graph reserves jointly from the process environment.
#[allow(clippy::too_many_arguments)]
pub fn resolve_graph_plan(
    requested_buckets: BucketsMode,
    world: usize,
    layers: usize,
    decode_graphs: bool,
    decode_rows: usize,
    is_fitq: bool,
    rtx_bytes: &[u64],
) -> Result<ResolvedGraphPlan> {
    let text = graph_reserve::read_env("GPU_GRAPH_RESERVE")?;
    let extra = graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    resolve_graph_plan_with(
        text.as_deref(),
        extra.as_deref(),
        cap.as_deref(),
        requested_buckets,
        world,
        layers,
        decode_graphs,
        decode_rows,
        is_fitq,
        rtx_bytes,
    )
}

pub struct Admission {
    pub dense_warning: Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    pub plan: p::ResolvedPlan,
    pub graph_policies: Vec<graph_reserve::Resolved>,
    pub decode_graph_buckets: bool,
    pub decode_graph_rungs: Vec<usize>,
    pub graph_fallback_note: Option<String>,
    pub fitq_prefill: fitq_prefill::Policy,
    pub fitq_decode: fitq_decode::Policy,
    pub fitq_decode_decision: Option<fitq_decode::Decision>,
    pub dense_scratch: Vec<Option<ProjectionScratchLayout>>,
    pub drafter: Option<GlimmerDrafter>,
    pub workspace: RankWorkspace,
    pub kv: KvLayout,
    pub slots: u64,
    pub marks: u64,
    pub host_prefix: Option<(u64, u64)>,
    pub media_cache_bytes: u64,
    pub encoder: EncoderPlacement,
}

// Glimmer's live FITQ qualification covers uniform fq6. Rank sharding changes
// local shapes but preserves each projection's code, so inspect one rank once.
fn dense_warning(
    dense: &[DenseProjectionStaging],
    world: usize,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;

    if dense.iter().all(|d| d.marker as usize == FITQ_Q4K6) {
        return None;
    }
    let books = dense
        .iter()
        .map(|d| cuteafd_loader_io::Exl3Codebook::FitqF32.native_name(d.marker as usize))
        .collect::<std::collections::BTreeSet<_>>();
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "fitq_dense",
        ID,
        format!("tp={world},codes={}", books.into_iter().collect::<Vec<_>>().join("+")),
        "Glimmer dense FITQ codes outside uniform fq6 await live fidelity qualification.",
    ))
}

fn dense_geometries(
    dense: &[DenseProjectionStaging],
) -> std::collections::BTreeSet<(usize, usize, usize, usize, &'static str)> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let mut geometries = std::collections::BTreeSet::new();
    for d in dense {
        let [n, k] = d.local_shape;
        let side = if d.side == TrellisSide::Input { 2 } else { 1 };
        let marker = d.marker as usize;
        let width = cuteafd_loader_io::formats::exl3_storage::core_width(marker);
        let book = cuteafd_loader_io::Exl3Codebook::FitqF32.native_name(marker);
        geometries.insert((k, n, side, width, book));
    }
    geometries
}

/// A single stacked ingress is valid only when all four projections of each
/// layer read the same H128 signs. Other packages keep their individual GEMMs.
pub fn attention_stack(dense: &[DenseProjectionStaging]) -> Option<cuteafd_ffi::dense_trellis::A8StackKey> {
    use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::FITQ_Q4K6};
    let projections: std::collections::BTreeMap<_, _> = dense.iter().map(|d| (d.stem.as_str(), d)).collect();
    let mut key = None;
    for q in dense.iter().filter(|d| d.stem.ends_with(".self_attn.q_proj")) {
        let prefix = q.stem.strip_suffix("q_proj")?;
        let mut widths = Vec::new();
        for name in ["q", "k", "v", "gate"] {
            let d = *projections.get(format!("{prefix}{name}_proj").as_str())?;
            if d.side != TrellisSide::Output || d.marker as usize != FITQ_Q4K6 || d.input_range != q.input_range
                || d.local_shape[1] != q.local_shape[1] || d.sign_in_record != q.sign_in_record
                || d.in_signs_part != q.in_signs_part
            {
                return None;
            }
            widths.push(d.local_shape[0]);
        }
        let group = cuteafd_ffi::dense_trellis::A8StackKey::new(q.local_shape[1], widths, 6, "fitq_q4k6")?.planar();
        if key.as_ref().is_some_and(|first| first != &group) {
            return None;
        }
        key = Some(group);
    }
    key
}

/// Resolve Muse-Glimmer's dense FITQ2 prefill policy from `EXL3_PREFILL` without a manifest
/// (offline planning / `--check-headers`). On FITQ2 with compatible activation blocks, `auto` uses INT8
/// (refusing packages lacking Glimmer A8 prefill programs with no 16-bit fallback); explicit
/// `exact` / `core:exact` stays A16.
pub fn fitq_prefill_policy(
    source: &Checkpoint,
    request: fitq_prefill::Request,
    decode_rows: u32,
) -> Result<fitq_prefill::Policy> {
    fitq_prefill_policy_with_manifest(source, request, decode_rows, None, None, 4096)
}

/// Resolve Muse-Glimmer's dense FITQ2 prefill policy from `EXL3_PREFILL` against an optional
/// loaded manifest:
/// - On FITQ2, `auto` uses A16 for incompatible activation blocks and INT8 otherwise.
///   INT8 requires all Glimmer `a8_program` entries when a program manifest is supplied.
///   Explicit `int8` fails on incompatible blocks and `exact` always stays A16.
/// - On BF16 checkpoints: `auto` and `exact` select `Policy::Exact`; `int8`/`core:int8` fails closed.
pub fn fitq_prefill_policy_with_manifest(
    source: &Checkpoint,
    request: fitq_prefill::Request,
    decode_rows: u32,
    dense: Option<&[DenseProjectionStaging]>,
    manifest: Option<&serde_json::Value>,
    capacity: usize,
) -> Result<fitq_prefill::Policy> {
    let codebook = fitq_prefill::declared_codebook(&source.config);
    request.check_checkpoint(&source.snapshot, ID, codebook)?;
    // Muse-Glimmer is a dense model whose prefill (is_prefill=true) and decode (is_prefill=false)
    // dispatch independently, so FITQ A8 prefill stays active across the full 1..=512 decode range.
    let request = request.for_decode_rows_up_to(
        decode_rows,
        cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS as u32,
    )?;
    let Some(package) = source.view.as_ref().and_then(|v| v.fitq2()) else {
        ensure!(
            request.core() != fitq_prefill::Request::Int8,
            "EXL3_PREFILL={request} requires a Muse-Glimmer FITQ2 checkpoint; \
             leave EXL3_PREFILL at auto or set it to exact"
        );
        return Ok(fitq_prefill::Policy::Exact);
    };
    if request.core().for_a8_block(package.a8)? == fitq_prefill::Request::Exact {
        return Ok(fitq_prefill::Policy::Exact);
    }
    let ships_a8 = match (manifest, dense) {
        (Some(manifest), Some(dense)) if !dense.is_empty() => {
            let mut programs = Int8Programs::default();
            for (k, n, side, width, book) in dense_geometries(dense) {
                programs.dense_prefill(manifest, (k, n, side, width, book), capacity)?;
            }
            programs.prefill()?
        }
        _ => true,
    };
    ensure!(
        ships_a8,
        "int8 prefill: the package has no FITQ A8 prefill programs for Muse-Glimmer; \
         use placement inputs exported with the A8 ABI or set EXL3_PREFILL=exact"
    );
    Ok(fitq_prefill::Policy::Int8)
}

fn manifest_has_output_live(
    manifest: &serde_json::Value,
    output_program: &str,
    decode_rows: usize,
) -> Result<bool> {
    let entries = manifest["programs"]
        .as_array()
        .context("Glimmer manifest missing programs array")?;
    let live_name = cuteafd_ffi::live_program_name(output_program);
    let mut matches = entries
        .iter()
        .filter(|entry| entry["name"].as_str() == Some(live_name.as_str()));
    let Some(entry) = matches.next() else {
        return Ok(false);
    };
    ensure!(
        matches.next().is_none(),
        "Glimmer manifest contains duplicate {live_name} entry"
    );
    let has_live_ptr = entry["pointers"]
        .as_array()
        .and_then(|ptrs| ptrs.last())
        .and_then(|p| p["name"].as_str())
        == Some(cuteafd_ffi::LIVE_ROWS_POINTER);
    ensure!(
        entry["geometry"]["live_rows"].as_bool() == Some(true) && has_live_ptr,
        "Glimmer manifest {live_name} has invalid live_rows ABI"
    );
    let cap = entry["capacity_rows"]
        .as_u64()
        .with_context(|| format!("Glimmer manifest {live_name} missing capacity_rows"))?
        as usize;
    ensure!(
        cap >= decode_rows,
        "Glimmer manifest {live_name} capacity {cap} below decode_rows {decode_rows}"
    );
    Ok(true)
}

/// Returns `Ok(None)` when every Muse-Glimmer dense projection has valid `*_a8_decode_live`
/// (input + core) and `output_live` twins covering `decode_rows`, or `Ok(Some(missing_program))`
/// when none of Glimmer's dense cores ship `*_a8_decode_live` twins (including manifests that carry
/// only shared `K2048`/`K4096` input-step twins for another family such as `qwen4moe`). Partial
/// core twin sets, missing input-step/output twins beside present core twins, or ABI mismatches
/// fail closed naming the missing/invalid program.
fn missing_dense_a8_decode_live(
    manifest: &serde_json::Value,
    dense: &[DenseProjectionStaging],
    decode_rows: usize,
) -> Result<Option<String>> {
    let geometries = dense_geometries(dense);
    let entries = manifest["programs"]
        .as_array()
        .context("Glimmer manifest missing programs array")?;
    let has_entry = |name: &str| entries.iter().any(|entry| entry["name"].as_str() == Some(name));
    let mut present = 0usize;
    let mut first_missing: Option<String> = None;
    for &(k, n, side, width, book) in &geometries {
        let policy = cuteafd_ffi::dense_trellis::DenseTrellisPolicy::from_geometry_metadata(
            &manifest["families"]["dense_trellis_k6"],
            k,
            n,
            side,
            width,
            book,
        )?;
        if cuteafd_ffi::dense_trellis::validate_package_a8_decode_live_striped(
            manifest,
            k,
            n,
            side,
            width,
            book,
            decode_rows,
        )
        .with_context(|| {
            if let Some(names) = &policy.a8_decode {
                let in_live = cuteafd_ffi::live_program_name(&names.input);
                let core_live = cuteafd_ffi::live_program_name(&names.core);
                let missing_live: Vec<&str> = [in_live.as_str(), core_live.as_str()]
                    .into_iter()
                    .filter(|name| !has_entry(name))
                    .collect();
                if !missing_live.is_empty() {
                    return format!(
                        "Muse-Glimmer FITQ2 manifest missing A8 decode *_live twin(s) {} \
                         for {book} K{k} N{n} side {side}",
                        missing_live.join(", ")
                    );
                }
            }
            format!(
                "Muse-Glimmer FITQ2 invalid A8 decode *_live twin for \
                 {book} K{k} N{n} side {side}"
            )
        })?
        .is_some()
        {
            present += 1;
        } else if first_missing.is_none() {
            first_missing = Some(
                policy
                    .a8_decode
                    .as_ref()
                    .map(|names| cuteafd_ffi::live_program_name(&names.core))
                    .unwrap_or_else(|| {
                        format!("*_a8_decode_live ({book} K{k} N{n} side {side})")
                    }),
            );
        }
    }
    ensure!(
        present == 0 || present == geometries.len(),
        "Muse-Glimmer FITQ2 manifest ships partial A8 decode *_live twins ({present}/{}, missing {})",
        geometries.len(),
        first_missing.as_deref().unwrap_or("unknown")
    );
    if present == 0 {
        return Ok(Some(
            first_missing.unwrap_or_else(|| "*_a8_decode_live".to_owned()),
        ));
    }
    for &(k, n, side, width, book) in &geometries {
        let policy = cuteafd_ffi::dense_trellis::DenseTrellisPolicy::from_geometry_metadata(
            &manifest["families"]["dense_trellis_k6"],
            k,
            n,
            side,
            width,
            book,
        )?;
        let out_live = cuteafd_ffi::live_program_name(&policy.output_program);
        ensure!(
            manifest_has_output_live(manifest, &policy.output_program, decode_rows)?,
            "Muse-Glimmer FITQ2 manifest ships A8 decode *_live twins but is missing {out_live} \
             ({book} K{k} N{n} side {side})"
        );
    }
    Ok(None)
}

/// Offline (`manifest = None`) `DECODE_GRAPH_BUCKETS` check for Muse-Glimmer FITQ decode:
/// with `#1147` dense INT8 `*_live` twins, `exact` and `int8` both accept `off`/`auto`/`on`
/// when planning without a manifest (concrete manifests are verified via
/// [`buckets_for_fitq_decode_with_manifest`]).
pub fn buckets_for_fitq_decode(
    requested: BucketsMode,
    decode: fitq_decode::Policy,
) -> Result<(BucketsMode, Option<String>)> {
    buckets_for_fitq_decode_with_manifest(
        requested,
        decode,
        None,
        None,
        FITQ_A8_DECODE_COMPILED_ROWS,
    )
}

/// Adjust requested `DECODE_GRAPH_BUCKETS` for Muse-Glimmer FITQ INT8 decode (`#1111` + `#1147`):
/// - `exact` decode or `BucketsMode::Off` leaves `requested` untouched.
/// - `int8` decode with a manifest carrying complete, valid `*_a8_decode_live` + `output_live`
///   twins (or offline without a manifest) leaves `requested` untouched (`auto` and `on` both run
///   zero-waste bucketed live-row decode graphs across `1..=128` rows).
/// - `int8` decode with a manifest lacking `*_live` twins fails closed on `BucketsMode::On` and
///   drops `BucketsMode::Auto` to single fixed-width graphs with an explicit note.
/// - Partial or ABI-mismatched `*_live` twins always fail closed.
pub fn buckets_for_fitq_decode_with_manifest(
    requested: BucketsMode,
    decode: fitq_decode::Policy,
    dense: Option<&[DenseProjectionStaging]>,
    manifest: Option<&serde_json::Value>,
    decode_rows: usize,
) -> Result<(BucketsMode, Option<String>)> {
    if !decode.is_int8() || requested == BucketsMode::Off {
        return Ok((requested, None));
    }
    let missing = match (manifest, dense) {
        (Some(manifest), Some(dense)) if !dense.is_empty() => {
            missing_dense_a8_decode_live(manifest, dense, decode_rows)?
        }
        _ => None,
    };
    let Some(missing) = missing else {
        return Ok((requested, None));
    };
    match requested {
        BucketsMode::Off => Ok((BucketsMode::Off, None)),
        BucketsMode::Auto => Ok((
            BucketsMode::Off,
            Some(format!(
                "EXL3_DECODE=int8: installed manifest lacks {missing} (#1147); \
                 keeping single fixed-width decode graph"
            )),
        )),
        BucketsMode::On => anyhow::bail!(
            "muse_glimmer: DECODE_GRAPH_BUCKETS=on with EXL3_DECODE=int8 requires {missing} \
             (#1147), which this manifest lacks; rebuild with a live_rows-capable SparkInfer pin \
             or set DECODE_GRAPH_BUCKETS=off or EXL3_DECODE=exact"
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum A8DecodeAvailability {
    Complete,
    Absent,
}

fn inspect_dense_a8_decode_manifest(
    manifest: &serde_json::Value,
    dense: &[DenseProjectionStaging],
    decode_rows: usize,
) -> Result<A8DecodeAvailability> {
    let geometries = dense_geometries(dense);
    let entries = manifest["programs"]
        .as_array()
        .context("Glimmer manifest missing programs array")?;
    let has_entry = |name: &str| entries.iter().any(|entry| entry["name"].as_str() == Some(name));
    let mut programs = Int8Programs::default();
    let mut missing = Vec::new();
    let mut stray_programs = Vec::new();
    for &(k, n, side, width, book) in &geometries {
        let policy = cuteafd_ffi::dense_trellis::DenseTrellisPolicy::from_geometry_metadata(
            &manifest["families"]["dense_trellis_k6"],
            k,
            n,
            side,
            width,
            book,
        )
        .with_context(|| {
            format!(
                "Muse-Glimmer FITQ2 manifest missing/invalid row policy for \
                 {book} K{k} N{n} side {side}"
            )
        })?;
        let Some(names) = &policy.a8_decode else {
            let expected = format!("{}_a8_decode", policy.native);
            let expected_live = cuteafd_ffi::live_program_name(&expected);
            if has_entry(&expected) {
                stray_programs.push(expected.clone());
            } else if has_entry(&expected_live) {
                stray_programs.push(expected_live);
            }
            missing.push(format!("{expected} ({book} K{k} N{n} side {side})"));
            continue;
        };
        let bundle = cuteafd_ffi::dense_trellis::validate_package_a8_decode_striped(
            manifest,
            k,
            n,
            side,
            width,
            book,
            decode_rows,
        )
        .with_context(|| {
            let missing_programs: Vec<&str> = [names.input.as_str(), names.core.as_str()]
                .into_iter()
                .filter(|name| !has_entry(name))
                .collect();
            if missing_programs.is_empty() {
                format!(
                    "Muse-Glimmer FITQ2 invalid A8 decode program pair \
                     ({}, {}) for {book} K{k} N{n} side {side}",
                    names.input, names.core
                )
            } else {
                format!(
                    "Muse-Glimmer FITQ2 manifest missing A8 decode program(s) {} \
                     for {book} K{k} N{n} side {side}",
                    missing_programs.join(", ")
                )
            }
        })?;
        if bundle.is_some() {
            programs.found();
        }
    }
    if programs.has_any() && !missing.is_empty() {
        return Err(programs.decode_refusal("glimmer", format!(
            "Muse-Glimmer FITQ2 manifest ships partial A8 decode programs (missing {})",
            missing.join(", "),
        )));
    }
    if !programs.has_any() {
        ensure!(
            stray_programs.is_empty(),
            "Muse-Glimmer FITQ2 manifest contains A8 decode program(s) {} without matching \
             row_policies (missing {}); rebuild with CUTEAFD_FITQ_A8_DECODE including glimmer \
             or set EXL3_DECODE=exact",
            stray_programs.join(", "),
            missing.join(", "),
        );
        return Ok(A8DecodeAvailability::Absent);
    }
    Ok(A8DecodeAvailability::Complete)
}

fn glimmer_resolved_decode(
    request: fitq_decode::Request,
    policy: fitq_decode::Policy,
) -> fitq_decode::Decode {
    use cuteafd_loader_placement::plan::fitq_prefill::Mode;
    if policy == fitq_decode::Policy::Exact {
        fitq_decode::Decode::EXACT
    } else if request.routed == Mode::Exact {
        fitq_decode::Decode {
            core: fitq_decode::Policy::Int8,
            routed: fitq_decode::Policy::Exact,
        }
    } else {
        fitq_decode::Decode {
            core: fitq_decode::Policy::Int8,
            routed: fitq_decode::Policy::Int8,
        }
    }
}

/// Resolve Muse-Glimmer's dense FITQ2 decode policy and planner decision from `EXL3_DECODE`
/// without a manifest (offline planning / `--check-headers`). On FITQ2, `auto` prices
/// `Policy::Int8` for `DECODE_ROWS <= 128` with `decision = None` (so manifest-less plans never
/// rewrite `auto` to explicit `int8`), and falls back cleanly to `Policy::Exact` with a reason
/// above 128; BF16 checkpoints stay `Policy::Exact` with `decision = None` and refuse explicit
/// `int8`.
pub fn fitq_decode_decision(
    source: &Checkpoint,
    request: fitq_decode::Request,
    decode_rows: u32,
) -> Result<(fitq_decode::Policy, Option<fitq_decode::Decision>)> {
    fitq_decode_decision_with_manifest(source, request, decode_rows, None, None)
}

/// Resolve Muse-Glimmer's dense FITQ2 decode policy from `EXL3_DECODE` without a manifest
/// (offline planning / `--check-headers`, assuming default SM120 Glimmer A8 decode programs exist).
pub fn fitq_decode_policy(
    source: &Checkpoint,
    request: fitq_decode::Request,
    decode_rows: u32,
) -> Result<fitq_decode::Policy> {
    Ok(fitq_decode_decision(source, request, decode_rows)?.0)
}

/// Resolve Muse-Glimmer's dense FITQ2 decode policy and planner decision from `EXL3_DECODE`
/// against an optional loaded manifest:
/// - On BF16 checkpoints: `auto` and `exact` resolve to `Policy::Exact` with `decision = None`;
///   explicit `int8` / `core:int8` / `rtx:int8` fails closed.
/// - On FITQ2 checkpoints:
///   - Incompatible activation blocks force `auto` to A16 and rule out explicit INT8.
///   - `exact` / `core:exact` forces `Policy::Exact` cleanly (oracle/fallback).
///   - `auto` / `core:auto` selects `Policy::Int8` when all required Glimmer INT8 decode programs
///     are present in `manifest` and `DECODE_ROWS` is in `1..=128`; cleanly falls back to
///     `Policy::Exact` with an explicit `why_exact` reason when **none** of Glimmer's required
///     INT8 decode programs are installed (e.g., pre-`#1221` builds or non-INT8 placement inputs)
///     or `DECODE_ROWS > 128`; and **refuses fail-closed** naming the missing program(s) when only
///     **some** INT8 decode programs are present or any entry is malformed.
///   - When `manifest` is `None` (no explicit `--workspace-manifest` and no installed image
///     manifest on disk), offline planning prices default SM120 `Policy::Int8` scratch for
///     `DECODE_ROWS <= 128`, but returns `decision = None` for `auto` core requests so launchers
///     never rewrite `EXL3_DECODE=auto` to explicit `int8` without having verified a manifest.
///   - Explicit `int8` / `core:int8` requires all Glimmer INT8 decode programs and `DECODE_ROWS`
///     in `1..=128`, refusing fail-closed if any or all are missing.
pub fn fitq_decode_decision_with_manifest(
    source: &Checkpoint,
    request: fitq_decode::Request,
    decode_rows: u32,
    dense: Option<&[DenseProjectionStaging]>,
    manifest: Option<&serde_json::Value>,
) -> Result<(fitq_decode::Policy, Option<fitq_decode::Decision>)> {
    use cuteafd_loader_placement::plan::fitq_prefill::Mode;

    let codebook = fitq_prefill::declared_codebook(&source.config);
    request.check_checkpoint(&source.snapshot, ID, codebook)?;
    let Some(package) = source.view.as_ref().and_then(|v| v.fitq2()) else {
        ensure!(
            !request.int8(),
            "EXL3_DECODE={request} requires a Muse-Glimmer FITQ2 checkpoint; \
             set EXL3_DECODE to exact to decode at 16 bits"
        );
        return Ok((fitq_decode::Policy::Exact, None));
    };
    if request.core == Mode::Exact {
        let why_exact = (request.routed == Mode::Auto)
            .then(|| "EXL3_DECODE fixes the dense core at 16 bits".to_owned());
        return Ok((
            fitq_decode::Policy::Exact,
            Some(fitq_decode::Decision {
                decode: fitq_decode::Decode::EXACT,
                why_exact,
            }),
        ));
    }
    let is_auto = request.core == Mode::Auto;
    if let Err(error) = package.a8.require_a8() {
        let why = format!("{error} (checkpoint declares {:?})", package.a8);
        ensure!(is_auto, "{}={request} refused: {why}", fitq_decode::KEY);
        return Ok((
            fitq_decode::Policy::Exact,
            Some(fitq_decode::Decision {
                decode: fitq_decode::Decode::EXACT,
                why_exact: Some(why),
            }),
        ));
    }
    let striped_max = cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS;
    if !(1..=striped_max).contains(&(decode_rows as usize)) {
        if is_auto {
            return Ok((
                fitq_decode::Policy::Exact,
                Some(fitq_decode::Decision {
                    decode: fitq_decode::Decode::EXACT,
                    why_exact: Some(format!(
                        "DECODE_ROWS is {decode_rows} and striped dense INT8 decode stops at {striped_max}"
                    )),
                }),
            ));
        }
        anyhow::bail!(
            "{}={request} needs DECODE_ROWS in 1..={striped_max}, got {decode_rows}: \
             the striped dense int8 decode path stops there",
            fitq_decode::KEY
        );
    }
    match (manifest, dense) {
        (Some(manifest), Some(dense)) if !dense.is_empty() => {
            match inspect_dense_a8_decode_manifest(manifest, dense, decode_rows as usize)? {
                A8DecodeAvailability::Complete => Ok((
                    fitq_decode::Policy::Int8,
                    Some(fitq_decode::Decision {
                        decode: glimmer_resolved_decode(request, fitq_decode::Policy::Int8),
                        why_exact: None,
                    }),
                )),
                A8DecodeAvailability::Absent if is_auto => Ok((
                    fitq_decode::Policy::Exact,
                    Some(fitq_decode::Decision {
                        decode: fitq_decode::Decode::EXACT,
                        why_exact: Some(
                            "the package has no FITQ INT8 decode programs for Muse-Glimmer \
                             (rebuild with CUTEAFD_FITQ_A8_DECODE including glimmer)"
                                .to_owned(),
                        ),
                    }),
                )),
                A8DecodeAvailability::Absent => anyhow::bail!(
                    "int8 decode: the package has no FITQ A8 decode programs for Muse-Glimmer; \
                     rebuild with CUTEAFD_FITQ_A8_DECODE including glimmer or set EXL3_DECODE=exact"
                ),
            }
        }
        _ => Ok((
            fitq_decode::Policy::Int8,
            (!is_auto).then(|| fitq_decode::Decision {
                decode: glimmer_resolved_decode(request, fitq_decode::Policy::Int8),
                why_exact: None,
            }),
        )),
    }
}

/// Resolve Muse-Glimmer's dense FITQ2 decode policy from `EXL3_DECODE` against an optional
/// loaded manifest (see [`fitq_decode_decision_with_manifest`]).
pub fn fitq_decode_policy_with_manifest(
    source: &Checkpoint,
    request: fitq_decode::Request,
    decode_rows: u32,
    dense: Option<&[DenseProjectionStaging]>,
    manifest: Option<&serde_json::Value>,
) -> Result<fitq_decode::Policy> {
    Ok(fitq_decode_decision_with_manifest(source, request, decode_rows, dense, manifest)?.0)
}

/// Offline owner output width of Glimmer's shared `#1111` `trellis_input_k*_<codebook>_a8_decode`
/// program (widest `N` across `GLIMMER_SHAPES` of input width `k`: `19968` for `K=6656`).
const fn glimmer_a8_decode_owner(k: usize, n: usize) -> usize {
    if k == 6656 && n < 19968 {
        19968
    } else {
        n
    }
}

/// Exact FITQ2 dense projection scratch layout for one rank under `(prefill_policy, decode_policy)`.
/// When `manifest` is supplied, validates `fitq_abi == 1`, all required exact
/// dense programs (including `k_order == "fitq2"`), all required `a8_program` entries
/// under `prefill_policy.dense()`, and all required `#1111` `a8_decode_input` + `a8_decode_program`
/// entries under `decode_policy.is_int8()`.
pub fn dense_scratch_layout(
    dense: &[DenseProjectionStaging],
    decode_width: usize,
    capacity: usize,
    prefill_policy: fitq_prefill::Policy,
    decode_policy: fitq_decode::Policy,
    manifest: Option<&serde_json::Value>,
) -> Result<Option<ProjectionScratchLayout>> {
    if dense.is_empty() {
        return Ok(None);
    }
    ensure!(
        (1..=capacity).contains(&decode_width) && capacity <= 4096,
        "invalid Muse-Glimmer FITQ scratch row geometry (decode_width={decode_width}, capacity={capacity})"
    );
    if decode_policy.is_int8() {
        ensure!(
            decode_width <= cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS,
            "EXL3_DECODE=int8 requires decode_width <= {}, got {decode_width}",
            cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS
        );
    }
    if let Some(manifest) = manifest {
        cuteafd_ffi::dense_trellis::validate_fitq_abi(manifest)?;
    }
    let geometries = dense_geometries(dense);
    let mut scratch: Option<ProjectionScratchLayout> = None;
    for (k, n, side, width, book) in geometries {
        if let Some(manifest) = manifest {
            let output_dtype = if side == 2 {
                cuteafd_ffi::dense_trellis::TrellisDType::F32
            } else {
                cuteafd_ffi::dense_trellis::TrellisDType::Bf16
            };
            cuteafd_ffi::dense_trellis::validate_package_geometry_bits(
                manifest,
                k,
                n,
                side,
                width,
                book,
                capacity,
                output_dtype,
            )
            .with_context(|| {
                format!(
                    "Muse-Glimmer FITQ2: no installed dense trellis program \
                     ({book} K{k} N{n} side {side})"
                )
            })?;
        }
        let a8_bytes = if prefill_policy.dense() {
            Some(if let Some(manifest) = manifest {
                let bundle = cuteafd_ffi::dense_trellis::validate_package_a8(
                    manifest,
                    k,
                    n,
                    side,
                    width,
                    book,
                    capacity,
                )?
                .with_context(|| {
                    format!(
                        "int8 prefill: the package has no FITQ A8 prefill program for \
                         Muse-Glimmer ({book} K{k} N{n} side {side}); use placement inputs \
                         exported with the A8 ABI or set EXL3_PREFILL=exact"
                    )
                })?;
                bundle.scratch
            } else {
                cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(
                    FITQ_A8_COMPILED_ROWS.max(capacity),
                    k,
                )?
            })
        } else {
            None
        };
        let a8_decode_bytes = if decode_policy.is_int8() {
            Some(if let Some(manifest) = manifest {
                let bundle = cuteafd_ffi::dense_trellis::validate_package_a8_decode_striped(
                    manifest,
                    k,
                    n,
                    side,
                    width,
                    book,
                    decode_width,
                )?
                .with_context(|| {
                    format!(
                        "int8 decode: the package has no FITQ A8 decode program for \
                         Muse-Glimmer ({book} K{k} N{n} side {side}); rebuild with \
                         Muse-Glimmer A8 decode exports or set EXL3_DECODE=exact"
                    )
                })?;
                bundle.scratch
            } else {
                cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(
                    FITQ_A8_DECODE_COMPILED_ROWS,
                    k,
                    glimmer_a8_decode_owner(k, n),
                )?
            })
        } else {
            None
        };
        let layout = match (a8_bytes, a8_decode_bytes) {
            (Some(a8), Some(a8d)) => ProjectionScratchLayout::for_a8_prefill_a8_decode(
                k,
                n,
                decode_width,
                capacity,
                false,
                book,
                width,
                a8,
                a8d,
            )?,
            (Some(a8), None) => ProjectionScratchLayout::for_a8_prefill_exact_decode(
                k,
                n,
                decode_width,
                capacity,
                false,
                book,
                width,
                a8,
            )?,
            (None, Some(a8d)) => {
                ProjectionScratchLayout::for_exact_core(k, n, capacity, false, book, width)?
                    .with_a8_decode(a8d)?
            }
            (None, None) => {
                ProjectionScratchLayout::for_exact_core(k, n, capacity, false, book, width)?
            }
        };
        if let Some(s) = &mut scratch {
            s.merge(&layout)?;
        } else {
            scratch = Some(layout);
        }
    }
    // The existing widest single projection already owns both planes.
    // Check that invariant against the installed stack before accepting it.
    if decode_policy.is_int8() {
        if let (Some(manifest), Some(key), Some(layout)) = (manifest, attention_stack(dense), &mut scratch) {
            let stripe = decode_width.min(FITQ_A8_DECODE_COMPILED_ROWS);
            if let Some(bundle) = cuteafd_ffi::dense_trellis::package_a8_stack(manifest, &key, stripe)? {
                let before = layout.clone();
                layout.cover_a8_decode_stack(stripe, key.output(), bundle.scratch)?;
                ensure!(*layout == before, "Glimmer attention stack exceeds admitted projection scratch");
            }
        }
    }
    Ok(scratch)
}

fn validate_dense_live_manifest(
    manifest: &serde_json::Value,
    dense: &[DenseProjectionStaging],
    decode_policy: fitq_decode::Policy,
    decode_rows: usize,
) -> Result<()> {
    if decode_policy.is_int8() {
        if let Some(key) = attention_stack(dense) {
            let stripe = decode_rows.min(FITQ_A8_DECODE_COMPILED_ROWS);
            if cuteafd_ffi::dense_trellis::package_a8_stack(manifest, &key, stripe)?.is_some() {
                cuteafd_ffi::dense_trellis::package_a8_stack_live(manifest, &key, stripe)?
                    .context("Glimmer INT8 attention stack missing live programs")?;
            }
        }
    }
    let entries = manifest["programs"]
        .as_array()
        .context("Glimmer manifest missing programs array")?;
    let has_live = |name: &str| {
        let live_name = cuteafd_ffi::live_program_name(name);
        entries.iter().any(|entry| {
            entry["name"].as_str() == Some(live_name.as_str())
                && entry["geometry"]["live_rows"].as_bool() == Some(true)
        })
    };
    for (k, n, side, width, book) in dense_geometries(dense) {
        let policy = cuteafd_ffi::dense_trellis::DenseTrellisPolicy::from_geometry_metadata(
            &manifest["families"]["dense_trellis_k6"],
            k,
            n,
            side,
            width,
            book,
        )?;
        if decode_policy.is_int8() {
            cuteafd_ffi::dense_trellis::validate_package_a8_decode_live_striped(
                manifest,
                k,
                n,
                side,
                width,
                book,
                decode_rows,
            )?
            .with_context(|| {
                let missing = policy
                    .a8_decode
                    .as_ref()
                    .map(|names| cuteafd_ffi::live_program_name(&names.core))
                    .unwrap_or_else(|| {
                        format!("*_a8_decode_live ({book} K{k} N{n} side {side})")
                    });
                format!(
                    "Muse-Glimmer DECODE_GRAPH_BUCKETS=on with EXL3_DECODE=int8 requires {missing} \
                     in manifest; set DECODE_GRAPH_BUCKETS=off or EXL3_DECODE=exact"
                )
            })?;
            ensure!(
                manifest_has_output_live(manifest, &policy.output_program, decode_rows)?,
                "Muse-Glimmer DECODE_GRAPH_BUCKETS=on with EXL3_DECODE=int8 requires {} \
                 (capacity >= {decode_rows}) in manifest; set DECODE_GRAPH_BUCKETS=off or \
                 EXL3_DECODE=exact",
                cuteafd_ffi::live_program_name(&policy.output_program)
            );
        } else {
            for base in [
                policy.native_input.as_str(),
                policy.native.as_str(),
                policy.output_program.as_str(),
            ] {
                ensure!(
                    has_live(base),
                    "Muse-Glimmer DECODE_GRAPH_BUCKETS=on requires {} in manifest",
                    cuteafd_ffi::live_program_name(base)
                );
            }
        }
    }
    Ok(())
}

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, p::Refusal> {
        Ok(self.0.clone())
    }
}

const TEXT_MODULES: u64 = 82 << 20;
const VISION_MODULES: u64 = 2 << 20;

pub fn choose_vision_rank(mode: MediaMode, world: usize, sparks: usize) -> bool {
    sparks == 0 && world == 2 && matches!(mode, MediaMode::Auto | MediaMode::Rtx(None))
}

/// Resolve the physical tower before the coordinator samples CUDA modules.
/// Glimmer's only possible peer owns the encoder, never text weights.
pub fn vision_owner(
    mode: MediaMode,
    replicas: usize,
    world: usize,
    sparks: usize,
) -> Result<EncoderKind> {
    if mode == MediaMode::Off {
        ensure!(sparks == 0, "Glimmer VISION=off requires zero Spark peers (no Spark experts)");
        return Ok(EncoderKind::Off);
    }
    if sparks > 0 {
        ensure!(
            sparks == 1
                && spark_vision(mode, sparks)
                && !matches!(mode, MediaMode::Spark(Some(rank)) if rank != 0),
            "Glimmer has one encoder-only Spark at rank 0 and no remote experts"
        );
        ensure!(replicas == 1, "Glimmer uses one vision tower");
        return Ok(EncoderKind::Spark { rank: 0 });
    }
    let gpu = match mode {
        MediaMode::Auto | MediaMode::Rtx(None) if world == 1 => 0,
        MediaMode::Rtx(Some(gpu)) => gpu,
        _ => anyhow::bail!("Glimmer needs a local RTX vision tower"),
    };
    ensure!(replicas == 1, "Glimmer uses one vision tower");
    ensure!(
        gpu < world,
        "Glimmer vision RTX rank {gpu} outside TP{world}"
    );
    Ok(EncoderKind::Rtx { gpu })
}

const SPARK: p::Location = p::Location {
    device: p::Device::Spark(0),
    domain: p::Domain::Device,
};

// SM121 Muse full and windowed programs: process compute memory grew
// 178,765,824 -> 180,862,976 bytes, stayed flat through handoff, and
// returned to baseline on final release (#38018).
const SPARK_VISION_MODULES: u64 = 2 << 20;

pub(super) fn spark_vision(mode: MediaMode, ranks: usize) -> bool {
    ranks > 0 && matches!(mode, MediaMode::Auto | MediaMode::Spark(_))
}

/// The encoder worker checks its own measured baseline before accepting
/// connections. Forecast that independent owner identically on both paths.
fn spark_budget(opts: &LayoutOptions) -> p::Budget {
    let spark_context = cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES;
    // The GB10 display carveout can back expert weights only. Use the same
    // available RAM as the runtime coordinator, even for uncapped plans.
    let (capacity, _) = opts.spark_capacity_part(0);
    let cap = cuteafd_core::memory_policy::MemoryPolicy::current()
        .spark_cap_bytes(capacity)
        .min(capacity);
    let reserve = placement::reserve::spark();
    p::Budget {
        id: "spark0".into(),
        locations: vec![SPARK],
        physical_bytes: capacity,
        logical_bytes: cap,
        headroom: reserve,
        baseline: p::Baseline::Forecast {
            occupied: spark_context + SPARK_VISION_MODULES,
            source: "SM121 context and calibrated Muse modules".into(),
            assumed: true,
        },
    }
}

pub fn solve(
    source: &Checkpoint,
    opts: &mut LayoutOptions,
    prefill_rows: u64,
    vision: MediaMode,
    sparks: usize,
    budgets: Vec<p::Budget>,
) -> Result<Admission> {
    let sms: Vec<u64> = (0..opts.rtx_bytes.len())
        .map(|rank| u64::from(opts.coordinator_sms(rank)))
        .collect();
    forecast(source, opts, prefill_rows, vision, sparks, &budgets, &sms)
}

// Input budgets include the text modules only. Direct automatic starts
// replace this forecast with a measured admission after the winning preload.
pub fn forecast(
    source: &Checkpoint,
    opts: &mut LayoutOptions,
    prefill_rows: u64,
    vision: MediaMode,
    sparks: usize,
    budgets: &[p::Budget],
    sms: &[u64],
) -> Result<Admission> {
    let world = opts.rtx_bytes.len();
    let choose_rank = choose_vision_rank(vision, world, sparks);
    let mut candidate = |mode| {
        let mut trial = budgets.to_vec();
        let owner = vision_owner(mode, opts.vision_replicas, world, sparks)?;
        if let EncoderKind::Rtx { gpu: rank } = owner {
            match &mut trial.get_mut(rank).context("missing RTX budget")?.baseline {
                p::Baseline::Forecast { occupied, .. } => *occupied += VISION_MODULES,
                p::Baseline::Sampled { free, .. } => *free = free.saturating_sub(VISION_MODULES),
            }
        }
        solve_with_sms(source, opts, prefill_rows, owner, trial, sms)
    };
    if !choose_rank {
        return candidate(vision);
    }
    // Compare the grown pools. For pinned or capped pools, maximize
    // remaining space on the tighter RTX across serving phases.
    let score = |a: &Admission| {
        let slack = a
            .plan
            .phases
            .iter()
            .filter(|p| {
                p.budget != "host"
                    && matches!(
                        p.phase,
                        p::Phase::Warmup | p::Phase::Ready | p::Phase::Growth
                    )
            })
            .map(|p| p.available - p.owned - p.opaque)
            .min()
            .unwrap_or(0);
        (a.plan.pool_tokens, slack)
    };
    match (
        candidate(MediaMode::Rtx(Some(0))),
        candidate(MediaMode::Rtx(Some(1))),
    ) {
        (Ok(a), Ok(b)) => Ok(if score(&b) > score(&a) { b } else { a }),
        (Ok(a), Err(_)) | (Err(_), Ok(a)) => Ok(a),
        (Err(a), Err(b)) => Err(a.context(format!(
            "Glimmer vision failed on RTX 0 and RTX 1 (RTX 1: {b:#})"
        ))),
    }
}

pub fn solve_with_sms(
    source: &Checkpoint,
    opts: &mut LayoutOptions,
    prefill_rows: u64,
    owner: EncoderKind,
    mut budgets: Vec<p::Budget>,
    sms: &[u64],
) -> Result<Admission> {
    let remote = matches!(owner, EncoderKind::Spark { .. });
    if remote {
        budgets.push(spark_budget(opts));
    }
    let cfg = Config::parse(&source.config)?;
    weights::validate(source, &cfg)?;
    let world = opts.rtx_bytes.len();
    ensure!(
        matches!(world, 1 | 2)
            && budgets.len() == world + 1 + usize::from(remote)
            && (world == 1 || opts.head_split),
        "Glimmer requires TP1 or balanced head-split TP2 and a host budget"
    );
    ensure!(
        sms.len() == world,
        "Glimmer SM count list ({}) must match coordinator world ({world})",
        sms.len()
    );
    ensure!(
        opts.decode_lanes == 1 && !opts.host_embedding,
        "Glimmer needs one local lane and a device embedding"
    );
    ensure!(
        opts.drafter_bytes == 0,
        "Glimmer drafter admission derives exact physical owners from the drafter snapshot, not --drafter-gib"
    );
    ensure!(
        !opts.tp2_dflash || (world == 2 && opts.glimmer_drafter_snapshot.is_some()),
        "Glimmer TP2 DFlash requires 2x RTX TP2 and a DFlash-2 drafter snapshot"
    );
    ensure!(
        opts.context_tokens <= cfg.max_position_embeddings as u64,
        "requested context exceeds Glimmer checkpoint"
    );
    let context = if opts.context_tokens == 0 {
        p::Context::automatic(cfg.max_position_embeddings as u64)
    } else {
        p::Context::pinned(opts.context_tokens)
    };
    let slots = opts.resolved_concurrency(ID);
    cuteafd_core::concurrency::validate(ID, slots)?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == slots) && opts.prefix_slots.is_none(),
        "Glimmer state slots follow concurrency and positional marks follow the prefix budget"
    );
    ensure!(
        (1..=4096).contains(&prefill_rows),
        "invalid Glimmer prefill span"
    );
    let rows = u64::from(opts.decode_rows);
    let capacity = rows.max(prefill_rows);
    ensure!(
        slots <= rows,
        "Glimmer needs at least one decode row per active sequence"
    );
    let default_manifest = default_installed_manifest_path();
    let manifest_json = resolve_manifest_path(opts.workspace_manifest.as_deref(), &default_manifest)
        .map(|path| -> Result<serde_json::Value> {
            let bytes = std::fs::read(path).with_context(|| {
                format!("read Glimmer workspace manifest {}", path.display())
            })?;
            serde_json::from_slice(&bytes).with_context(|| {
                format!("parse Glimmer workspace manifest {}", path.display())
            })
        })
        .transpose()?;
    let kv = KvLayout::new(&cfg, world, opts.glimmer_kv, rows)?;
    let workspace = RankWorkspace::new(
        &cfg,
        &kv,
        world,
        rows as usize,
        capacity as usize,
        slots as usize,
        context.maximum as usize,
    )?;
    let is_fitq = source.view.as_ref().is_some_and(|v| v.fitq2().is_some());
    let weight_layouts = (0..world)
        .map(|rank| WeightLayout::new(source, &cfg, rank, world))
        .collect::<Result<Vec<_>>>()?;
    let fitq_manifest = if is_fitq {
        manifest_json.as_ref()
    } else {
        None
    };
    let fitq_dense = is_fitq.then_some(weight_layouts[0].dense.as_slice());
    let fitq_prefill = fitq_prefill_policy_with_manifest(
        source,
        opts.fitq_prefill,
        opts.decode_rows,
        fitq_dense,
        fitq_manifest,
        capacity as usize,
    )?;
    let (fitq_decode, fitq_decode_decision) = fitq_decode_decision_with_manifest(
        source,
        opts.fitq_decode,
        opts.decode_rows,
        fitq_dense,
        fitq_manifest,
    )?;
    let buckets_req = if !opts.decode_graphs && opts.decode_graph_buckets == BucketsMode::Auto {
        BucketsMode::Off
    } else {
        opts.decode_graph_buckets
    };
    let (effective_buckets, decode_bucket_note) = buckets_for_fitq_decode_with_manifest(
        buckets_req,
        fitq_decode,
        fitq_dense,
        fitq_manifest,
        rows as usize,
    )?;
    let graph_plan = resolve_graph_plan(
        effective_buckets,
        world,
        cfg.num_hidden_layers,
        opts.decode_graphs,
        rows as usize,
        is_fitq,
        &opts.rtx_bytes,
    )?;
    let decode_graph_buckets = graph_plan.bucketed;
    let decode_graph_rungs = graph_plan.rungs;
    let graph_fallback_note = graph_plan.fallback_note.or(decode_bucket_note);
    if let Some(manifest) = manifest_json.as_ref() {
        let names = AttentionProgramNames::for_config(world, opts.glimmer_kv, kv.ring.rows)?;
        names.validate_manifest(manifest, decode_graph_buckets)?;
    }
    let drafter = match opts.glimmer_drafter_snapshot.as_deref() {
        Some(snapshot) => {
            let draft_kv = opts.windowed_draft_format();
            cuteafd_core::require_p3c_kv_serving(ID, &Default::default(), Some(draft_kv.label()))?;
            let draft_sequences = opts
                .draft_sequences
                .map_or(drafter::DEFAULT_DRAFT_SEQUENCES, |n| n as usize)
                .min(slots as usize)
                .max(1);
            let admitted = GlimmerDrafter::inspect_with_block(
                &cfg,
                snapshot,
                slots as usize,
                draft_sequences,
                sms,
                draft_kv,
                opts.tp2_dflash,
                opts.draft_block,
            )?;
            if let Some(manifest) = manifest_json.as_ref() {
                admitted.validate_manifest(manifest)?;
            }
            Some(admitted)
        }
        None => None,
    };
    if decode_graph_buckets {
        if let (Some(manifest), Some(dense)) = (fitq_manifest, fitq_dense) {
            validate_dense_live_manifest(manifest, dense, fitq_decode, rows as usize)?;
        }
    }
    let rank_geometry = &kv.geometry.ranks[0];
    let page = rank_geometry.persistent_unit_bytes;
    let host = HostCacheGeometry {
        unit_rows: PAGE_ROWS,
        page_bytes: page * world as u64,
        mark_bytes: rank_geometry.retained_mark_bytes * world as u64,
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let entries = opts.prefix_entries(ID);
    let enabled = entries > 0 && opts.host_cache_bytes != Some(0);
    let host_prefix = if enabled {
        let chunk = host.chunk_bytes();
        let quota = host
            .resolve(
                opts.host_cache_bytes,
                context.maximum,
                slots,
                budgets[world].physical_bytes,
                chunk,
            )
            .context("Glimmer host prefix quota")?;
        (quota > 0).then(|| (quota, chunk.min(quota)))
    } else {
        None
    };
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        slots,
        entries,
        host.mark_bytes,
        opts.mimo_prefix_mark_bytes,
        host_prefix.is_some(),
    );
    opts.record_marks(slots, entries, host.mark_bytes, marks, host_prefix.is_some());
    let mut pool_facts =
        placement::PoolFacts::new(context, opts.pool_tokens.filter(|n| *n > 0), PAGE_ROWS);
    pool_facts.encoding_limit = Some(u32::MAX as u64);
    pool_facts.target = opts.target_pool_tokens;
    for (i, b) in budgets[..world].iter().enumerate() {
        ensure!(
            b.locations == [p::Location::coordinator(i as u8)],
            "misplaced Glimmer budget for rank {i}"
        );
        pool_facts.memory.push(placement::PoolMemory {
            available_bytes: b.available()?,
            bytes_per_unit: page,
        });
    }
    let pool = placement::prepare_pool(pool_facts)?;
    let maximum = pool.maximum_tokens() / PAGE_ROWS;
    let prefill = p::PrefillShape {
        rows: prefill_rows,
        waves: 1,
    };
    let request = p::Request {
        context,
        pool: opts
            .pool_tokens
            .filter(|n| *n > 0)
            .map_or(p::Pin::Auto, p::Pin::Exact),
        onboard: p::Pin::Auto,
        prefill: p::Pin::Exact(prefill),
        operation: p::Operation::Serving,
        resident_weight_limit: Some(placement::ResidentWeights(opts.weight_budget_bytes)),
        spark_reply_formats: Default::default(),
    };
    let (quota_bytes, chunk_bytes) = host_prefix.unwrap_or_default();
    let mut allocations = p::serving::ServingOwners {
        selector: p::serving::SelectorOwners {
            location: p::Location::coordinator(0),
            capacity: rows as usize,
            vocab: cfg.vocab_size,
            device_sampling: true,
        },
        prefix: p::serving::HostPrefixOwners {
            quota_bytes,
            chunk_bytes,
        },
    }
    .allocations()?;
    let mut encoder = EncoderPlacement {
        kind: EncoderKind::Off,
        weights: 0,
        scratch: 0,
        replicas: vec![],
        reason: "VISION=off".into(),
        shortfall: 0,
    };
    let media_cache_bytes = if owner != EncoderKind::Off {
        opts.media_cache_bytes
            .unwrap_or((8u64 << 30).min(budgets[world].physical_bytes / 20))
    } else {
        0
    };
    if media_cache_bytes > 0 {
        allocations.push(p::Allocation::buffer(
            "glimmer.host.media",
            p::Location::HOST,
            media_cache_bytes,
            p::Lifetime {
                first: p::Phase::Warmup,
                last: p::Phase::Growth,
            },
            Category::Embedding,
            "media/embedding-cache",
        ));
    }
    let mut resident_weights = Vec::new();
    let mut components = Vec::new();
    let mut graph_policies = Vec::with_capacity(world);
    let mut dense_scratch = Vec::with_capacity(world);
    let mut allowances = Vec::new();
    let mut mount = MountLoad::default();
    let mut transient = 0;
    let life = p::Lifetime::RESIDENT;
    for (rank, weights) in weight_layouts.iter().enumerate() {
        let gpu = p::Location::coordinator(rank as u8);
        components.extend(p::weight_arena_components(
            &weights.arena,
            gpu,
            life,
            maximum,
            MemoryKind::Weights,
        )?);
        transient = transient.max(weights.peak_staging_bytes()?);
        for span in weights
            .vision_slices
            .values()
            .filter(|_| matches!(owner, EncoderKind::Rtx { .. }))
        {
            mount.merge(MountLoad::read(ReadBatch::new(
                span.rows.len(),
                span.stride,
                span.columns.len(),
                STEP_BYTES,
            )?));
        }
        if rank == 0 && owner != EncoderKind::Off {
            let tower = weights.vision.as_ref().context("missing Glimmer tower")?;
            // The checkpoint lists the independent, unsharded tower once.
            // Its physical owner is independent of the text shard carrying that metadata.

            encoder = EncoderPlacement {
                kind: owner.clone(),
                weights: tower.bytes() as u64,
                scratch: muse_vision::scratch_bytes_for(&source.config, muse_vision::MAX_TOKENS)
                    .map_err(anyhow::Error::msg)?,
                replicas: vec![],
                reason: if remote {
                    "Bundled vision on an encoder-only Spark"
                } else {
                    "Bundled vision on the local coordinator"
                }
                .into(),
                shortfall: 0,
            };
            let (location, name) = match owner {
                EncoderKind::Rtx { gpu } => {
                    let location = p::Location::coordinator(gpu as u8);
                    components.extend(p::weight_arena_components(
                        tower,
                        location,
                        life,
                        maximum,
                        MemoryKind::Weights,
                    )?);
                    (location, format!("glimmer.r{gpu}.vision"))
                }
                EncoderKind::Spark { rank: 0 } => {
                    // SM120 allocation tails do not apply to the GB10 worker.
                    let arena = p::Allocation::buffer(
                        tower.id(),
                        SPARK,
                        encoder.weights,
                        life,
                        Category::Weights,
                        "weight arena",
                    );
                    resident_weights.push(p::ResidentWeight::from_allocation(
                        &arena,
                        placement::ResidentWeights(encoder.weights),
                    ));
                    allocations.push(arena);
                    (SPARK, "glimmer.spark0.vision".into())
                }
                _ => anyhow::bail!("unsupported Glimmer encoder owner"),
            };
            allocations.push(p::Allocation::buffer(
                name,
                location,
                encoder.scratch,
                life,
                Category::Workspace,
                "vision scratch",
            ));
        }
        let mut add = |name: &str, bytes: u64, category, group| {
            if bytes > 0 {
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.r{rank}.{name}"),
                    gpu,
                    bytes,
                    life,
                    category,
                    group,
                ));
            }
        };
        add("full", page, Category::Kv, "paged KV");
        let staged = kv.open_page.map_or(0, |s| s.bytes() as u64);
        add(
            "open",
            slots * staged,
            Category::Kv,
            cuteafd_core::KV_BMS_STAGING_OWNER,
        );
        add(
            "signs",
            kv.signs.total_bytes() as u64,
            Category::Tables,
            cuteafd_core::RHT128_SIGN_TABLES_OWNER,
        );
        add(
            "rings",
            slots * (rank_geometry.active_state_per_sequence_bytes - staged),
            Category::Kv,
            "sliding append rings",
        );
        add(
            "marks",
            marks
                .checked_mul(rank_geometry.retained_mark_bytes)
                .context("mark bytes overflow")?,
            Category::Prefix,
            "device prefix marks",
        );
        // Only the append ring, split-K attention scratch, and vocabulary head stay decode-sized.
        let h = cfg.hidden_size as u64;
        add("lane", workspace.lane_bytes as u64, Category::Workspace, "target lane");
        add(
            "attn-scratch",
            workspace.attn_scratch_bytes as u64,
            Category::Workspace,
            "attention split-K scratch",
        );
        add(
            "kv-step",
            workspace.kv_step_bytes as u64,
            Category::Workspace,
            "sliding step KV records",
        );
        add(
            "rope-cos",
            workspace.rope_cos_bytes as u64,
            Category::Workspace,
            "step rotary cos/sin",
        );
        add(
            "rope-sin",
            workspace.rope_sin_bytes as u64,
            Category::Workspace,
            "step rotary cos/sin",
        );
        add(
            "metadata",
            workspace.metadata_bytes as u64,
            Category::Workspace,
            "row descriptors",
        );
        add(
            "positions",
            workspace.positions_bytes as u64,
            Category::Workspace,
            "step positions",
        );
        add(
            "full-slots",
            workspace.full_slots_bytes as u64,
            Category::Workspace,
            "full KV write slots",
        );
        add(
            "ring-slots",
            workspace.ring_slots_bytes as u64,
            Category::Workspace,
            "sliding ring write slots",
        );
        add(
            "step-slots",
            workspace.step_slots_bytes as u64,
            Category::Workspace,
            "sliding step slots",
        );
        add(
            "seq-first",
            workspace.seq_first_bytes as u64,
            Category::Workspace,
            "sequence start rows",
        );
        add(
            "pages",
            workspace.pages_bytes as u64,
            Category::Workspace,
            "full KV page table",
        );
        add(
            "step-header",
            workspace.step_header_bytes as u64,
            Category::Workspace,
            "decode live-rows header",
        );
        if let Some(bms) = workspace.bms {
            add(
                "bms-launch-rows",
                bms.launch_rows_bytes as u64,
                Category::Workspace,
                cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
            );
            add(
                "bms-seal-list",
                bms.seal_banks.bytes()?,
                Category::Workspace,
                cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
            );
            add(
                "bms-staging-slots",
                bms.staging_slots_bytes as u64,
                Category::Workspace,
                "bms staging slots",
            );
        }
        if rank == 0 {
            add(
                "logits",
                4 * rows * cfg.vocab_size as u64,
                Category::Workspace,
                "target vocabulary",
            );
        }
        if world == 2 {
            add(
                "local-logits",
                (2 * rows * cfg.vocab_size as u64).max(4 * capacity * h),
                Category::Workspace,
                "rank vocabulary and TP2 sum",
            );
            add(
                "reduce",
                2 * h * capacity,
                Category::Workspace,
                "TP2 reduction",
            );
        }
        let scratch = dense_scratch_layout(
            &weights.dense,
            rows as usize,
            capacity as usize,
            fitq_prefill,
            fitq_decode,
            fitq_manifest,
        )?;
        if let Some(layout) = &scratch {
            for (name, bytes) in layout.storage()?.owners {
                add(
                    &format!("trellis.{name}"),
                    bytes as u64,
                    Category::Workspace,
                    "FITQ projection",
                );
            }
        }
        dense_scratch.push(scratch);
        // Rank::new reserves a pinned upload per stable destination before
        // serving. Media shares the dead normalization plane on the GPU.
        for (name, bytes, group) in [
            ("metadata", workspace.metadata_bytes as u64, "ordered text uploads"),
            ("media", workspace.media_upload_bytes as u64, "ordered text uploads"),
            ("rope-cos", workspace.rope_cos_bytes as u64, "ordered text uploads"),
            ("rope-sin", workspace.rope_sin_bytes as u64, "ordered text uploads"),
            ("positions", workspace.positions_bytes as u64, "ordered text uploads"),
            ("full-slots", workspace.full_slots_bytes as u64, "ordered text uploads"),
            ("ring-slots", workspace.ring_slots_bytes as u64, "ordered text uploads"),
            ("step-slots", workspace.step_slots_bytes as u64, "ordered text uploads"),
            ("seq-first", workspace.seq_first_bytes as u64, "ordered text uploads"),
            ("pages", workspace.pages_bytes as u64, "ordered text uploads"),
            ("step-header", workspace.step_header_bytes as u64, "ordered text uploads"),
        ] {
            allocations.push(p::Allocation::buffer(
                format!("glimmer.r{rank}.upload.{name}"),
                p::Location::PINNED,
                bytes,
                life,
                Category::Staging,
                group,
            ));
        }
        if let Some(bms) = workspace.bms {
            for (name, bytes) in [
                ("bms-prefill-seals", bms.seal_banks.prefill_bytes),
                ("bms-commit-seals", bms.seal_banks.commit_bytes),
                ("bms-staging-slots", bms.staging_slots_bytes as u64),
            ] {
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.r{rank}.upload.{name}"),
                    p::Location::PINNED,
                    bytes,
                    life,
                    Category::Staging,
                    cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER,
                ));
            }
        }
        let (policy, assumed) = graph_plan.policies[rank];
        if policy.bytes > 0 {
            allowances.push(p::Allowance {
                location: gpu,
                bytes: policy.bytes,
                lifetime: p::Lifetime {
                    first: p::Phase::Warmup,
                    last: p::Phase::Growth,
                },
                source: graph_reserve::source(&format!("glimmer.graphs.{rank}")),
                assumed,
            });
        }
        graph_policies.push(policy);
    }
    if let Some(drafter) = &drafter {
        let draft_life = p::Lifetime {
            first: p::Phase::DraftLoad,
            last: p::Phase::Growth,
        };
        for rank in 0..drafter.draft_ranks() {
            let gpu = p::Location::coordinator(rank as u8);
            let arena = drafter.arena(rank, rank as u8)?;
            components.extend(p::weight_arena_components(
                &arena,
                gpu,
                draft_life,
                maximum,
                MemoryKind::DrafterWeights,
            )?);
            let layout = &drafter.ranks[rank];
            let prefix = format!("glimmer.drafter.r{rank}");
            let weight_ids: std::collections::BTreeSet<String> = layout
                .weight_owners()
                .map(|owner| format!("{prefix}.{}", owner.id))
                .collect();
            for owner in layout
                .allocations(&prefix, gpu)
                .into_iter()
                .filter(|owner| !weight_ids.contains(&owner.id))
            {
                allocations.push(owner);
            }
        }
        if let Some(peer) = &drafter.peer_exchange {
            for rank in 0..2 {
                let gpu = p::Location::coordinator(rank as u8);
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.drafter.r{rank}.peer.recv.0"),
                    gpu,
                    peer.receive_bytes as u64,
                    draft_life,
                    Category::Transport,
                    "Glimmer TP2 draft peer exchange",
                ));
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.drafter.r{rank}.peer.control"),
                    gpu,
                    peer.control_bytes as u64,
                    draft_life,
                    Category::Transport,
                    "Glimmer TP2 draft peer exchange",
                ));
                if peer.progress_bytes > 0 {
                    allocations.push(p::Allocation::buffer(
                        format!("glimmer.drafter.r{rank}.peer.progress"),
                        gpu,
                        peer.progress_bytes as u64,
                        draft_life,
                        Category::Transport,
                        "Glimmer TP2 draft peer exchange",
                    ));
                }
            }
        }
    }
    allocations.extend(mount.allocations("glimmer.mount"));
    if transient > 0 {
        allocations.push(p::Allocation::buffer(
            "glimmer.text-staging",
            p::Location::HOST,
            transient,
            p::Lifetime {
                first: p::Phase::Load,
                last: p::Phase::Load,
            },
            Category::Staging,
            "text weight staging",
        ));
    }
    let mut contract = p::Contract::fixed(
        PAGE_ROWS,
        maximum,
        world,
        p::Facts {
            phase_order: p::PhaseOrder::TARGET_THEN_DRAFT,
            allocations,
            resident_weights,
            deferred: vec![],
            sequential: vec![],
            reservations: vec![],
            allowances,
            driver_page_tables: vec![],
            allocation_granularity: vec![],
        },
    );
    contract.components.extend(components);
    let mode = if world == 1 {
        LayerMode::Whole {
            gpu: 0,
            ffn: FfnMode::Owner,
        }
    } else {
        LayerMode::HeadSplit
    };
    contract.variables = vec![
        p::Variable::AttentionProfiles {
            layers: (0..cfg.num_hidden_layers).collect(),
            values: vec![vec![mode; cfg.num_hidden_layers]],
        },
        p::Variable::Prefill(vec![prefill]),
        p::Variable::Lanes(vec![1]),
    ];
    for rank in 0..world {
        contract.set_byte_extent(
            &format!("glimmer.r{rank}.full"),
            p::ByteCurve::linear_rounded(
                page,
                page,
                maximum,
                p::SM120_ALLOCATION_GRANULARITY_BYTES,
            ),
        )?;
    }
    p::fixed_request_tails(
        &mut contract.components,
        maximum,
        &["weight arena", "paged KV"],
    )?;
    let pooled = p::pooled_small_request_selections(
        &contract.components,
        &contract.variables,
        p::PhaseOrder::TARGET_THEN_DRAFT,
        maximum,
    )?;
    contract.components.extend(pooled);
    let plan = placement::sampled_baseline::solve_prepared(
        request,
        budgets,
        &Prepared(contract),
        &pool,
        ID,
    )?;
    Ok(Admission {
        dense_warning: fitq_dense.and_then(|dense| dense_warning(dense, world)),
        plan,
        graph_policies,
        decode_graph_buckets,
        decode_graph_rungs,
        graph_fallback_note,
        fitq_prefill,
        fitq_decode,
        fitq_decode_decision,
        dense_scratch,
        drafter,
        workspace,
        kv,
        slots,
        marks,
        host_prefix,
        media_cache_bytes,
        encoder,
    })
}

pub(super) fn layout(
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> Result<MemoryLayout> {
    let sparks = requested.spark_ranks();
    let rows =
        layout::resolve_prefill(input, report, opts, 0, MUSE_GLIMMER.prefill_limits())?.unit_rows;
    let (total, free) = layout::recipe_host_memory(opts)?;
    let host_headroom = placement::reserve::host(total, placement::reserve::DEFAULT_HOST_FLOOR);
    let mut budgets = Vec::new();
    // SM120 stage 1 (#1073). The forecast adds tower modules per candidate.
    let context = cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES;
    for (rank, &capacity) in opts.rtx_bytes.iter().enumerate() {
        budgets.push(p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![p::Location::coordinator(rank as u8)],
            physical_bytes: capacity,
            logical_bytes: capacity,
            headroom: placement::reserve::gpu(ID),
            baseline: p::Baseline::Forecast {
                occupied: context + TEXT_MODULES,
                source: "SM120 context and modules".into(),
                assumed: true,
            },
        });
    }
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: host_headroom,
        baseline: p::Baseline::Sampled {
            free,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
    let admitted = solve(
        input.checkpoint(),
        opts,
        rows,
        report.vision,
        sparks,
        budgets,
    )?;
    let owner = match admitted.encoder.kind {
        EncoderKind::Rtx { gpu } => Some(gpu),
        _ => None,
    };
    let plan = admitted.plan;
    let mut devices = Vec::new();
    for rank in 0..opts.rtx_bytes.len() {
        let mut items = plan.items(p::Location::coordinator(rank as u8))?;
        items.push(Item::new(
            Category::Runtime,
            "CUDA context",
            "sm_120",
            context,
            Basis::Calibrated,
        ));
        items.push(Item::new(
            Category::Runtime,
            "CUDA modules",
            "sm_120",
            TEXT_MODULES
                + if owner == Some(rank) {
                    VISION_MODULES
                } else {
                    0
                },
            Basis::Estimated,
        ));
        items.extend(placement::reserve::gpu_item(ID));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: opts.rtx_bytes[rank],
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    if sparks > 0 {
        let budget = spark_budget(opts);
        let reserve = budget.headroom;
        let mut items = plan.items(SPARK)?;
        items.push(Item::new(
            Category::Runtime,
            "CUDA context",
            "sm_121",
            cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES,
            Basis::Calibrated,
        ));
        items.push(Item::new(
            Category::Runtime,
            "CUDA modules",
            "sm_121",
            SPARK_VISION_MODULES,
            Basis::Calibrated,
        ));
        if reserve > 0 {
            items.push(
                Item::new(
                    Category::Reserved,
                    "encoder reserve",
                    "SPARK_RESERVE",
                    reserve,
                    Basis::Formula,
                )
                .with_lifetime(cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve),
            );
        }
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: 0,
            capacity_bytes: budget.physical_bytes,
            worker_budget_bytes: budget.logical_bytes,
            kv_tokens: 0,
            items,
        });
    }
    let quota = admitted.host_prefix.map_or(0, |(n, _)| n);
    let mut host_items = plan.items(p::Location::HOST)?;
    host_items.extend(plan.items(p::Location::PINNED)?);
    host_items.retain(|i| i.category != Category::Prefix);
    report.host_budget_bytes = quota;
    report.host_ledger = Some(
        HostLayout::new(total, free, host_headroom, quota, host_items)
            .context("Glimmer host budget overflow")?,
    );
    report.phase_ledger = Some(SolvedPhaseLedger::from(&plan));
    // The dense inventory defaults Auto to local before placement. Publish
    // the physical encoder rank too. DeploymentSpec uses spark_expert_world()
    // for transport roles, which is zero for this dense model.
    report.spark_ranks = sparks;
    report.placement = requested;
    report.encoder = Some(admitted.encoder);
    report.max_image_tokens = Some(muse_vision::MAX_TOKENS as usize);
    let decode_fallback_note = admitted
        .fitq_decode_decision
        .as_ref()
        .and_then(|d| d.why_exact.as_deref())
        .map(|why| format!("EXL3_DECODE={} resolved to 16-bit decode: {why}.", opts.fitq_decode));
    report.exl3_decode = admitted.fitq_decode_decision;
    let extent = format!(
        "Glimmer {} token context, {} active rings and {} prefix marks.",
        plan.served_context(),
        admitted.slots,
        admitted.marks,
    );
    let mut notes = vec![
        extent,
        "Offline CUDA module and graph forecasts require reconciliation against startup measurements.".into(),
    ];
    if let Some(warning) = admitted.dense_warning.filter(|_| !opts.inventory) {
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning);
    }
    if let Some(note) = decode_fallback_note {
        notes.push(note);
    }
    if let Some(note) = admitted.graph_fallback_note {
        notes.push(note);
    }
    if let Some(drafter) = &admitted.drafter {
        notes.push(format!(
            "Glimmer DFlash-2 drafter: {:?}, TP{}, block {}, {} draft sequences, {} KV ring.",
            drafter.representation,
            drafter.draft_ranks(),
            drafter.block,
            drafter.sequences,
            drafter.kv_cache.label(),
        ));
    }
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: vec![],
        notes,
    })
}
