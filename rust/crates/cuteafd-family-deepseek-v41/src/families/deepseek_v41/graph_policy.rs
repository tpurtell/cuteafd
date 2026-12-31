//! Captured shapes per backbone layer, sharing the containing lane's buffers.
use anyhow::{ensure, Result};
use super::v41_backbone_cache::CachePlacement;
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_loader_placement::placement::graph_reserve::{self, Resolved, WorkingSet};
mod spanning;

static MAX_DECODE_ROWS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(cuteafd_core::V41_VERIFY_ROWS as u32);

/// Maximum decode/verify row width admitted for this V4.1 serving instance.
pub(super) fn max_decode_rows() -> u32 {
    #[cfg(test)]
    if let Some(rows) = SERVER_ROWS.with(std::cell::Cell::get) { return rows; }
    MAX_DECODE_ROWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Startup: register the resolved verify-row cap before any graph bank or
/// sparse-attention workspace is allocated.
pub(super) fn set_decode_rows(rows: u32) -> Result<()> {
    ensure!((1..=cuteafd_core::V41_VOCAB_ROWS as u32).contains(&rows),
        "V4.1 decode rows must be in 1..={}, got {rows}", cuteafd_core::V41_VOCAB_ROWS);
    MAX_DECODE_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Rows of one full prefill chunk. Above the decode bank a live request captures
/// only this and the 128-row decoder replay, the two large shapes every long
/// prompt repeats. Unset (tests, tools), every shape keeps capturing.
static PREFILL_ROWS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// Startup: register the serving prefill chunk. A prompt's tail chunk has an
/// odd row count that no later request repeats, so it executes eagerly instead
/// of instantiating one single-use graph per layer and site (#410 A).
pub(super) fn set_prefill_rows(rows: u32) -> Result<()> {
    ensure!(rows > 0, "prefill chunk rows must be positive");
    match PREFILL_ROWS.get() {
        Some(&set) => ensure!(set == rows, "prefill chunk rows already set to {set}"),
        None => { let _ = PREFILL_ROWS.set(rows); }
    }
    Ok(())
}

thread_local! {
    // Startup owns a dedicated CUDA worker thread. Avoid threading a layout
    // field through every primitive owner; attach refreshes it before capture.
    static RANKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
pub fn ranks() -> usize { RANKS.with(std::cell::Cell::get) }
fn set_layout(ranks: usize) { RANKS.with(|layout| layout.set(ranks)); }

thread_local! {
    // Same engine-thread scope as RANKS: startup resolves the mode once on the
    // CUDA worker thread before any bank captures, and serving reads it there.
    static BUCKETS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this engine thread captures bucketed (`*d_live_rows`) decode graphs.
pub fn buckets_active() -> bool { BUCKETS.with(std::cell::Cell::get) }

/// Startup: resolve `--decode-graph-buckets` for this engine thread through
/// the shared resolver. Call before [`attach`] and before any startup capture;
/// `on` fails closed; `auto` falls back to exact-row when anything is missing.
pub fn configure_buckets(library: &cuteafd_ffi::NativeLibrary,
    mode: crate::shared::decode_graph::DecodeGraphBuckets, decode_graphs: bool, layout: DecodeLayout) -> Result<bool> {
    use super::v41_live_rows::{live_decode_requirements, resolve, QUALIFIED};
    // Resolve against the reserve [`attach`] charges: a zero reserve on every
    // rank runs decode eagerly, so `on` must fail closed rather than report active.
    // Only `--decode-graphs false` or `GPU_GRAPH_RESERVE=0` zero it, in either
    // bucket mode, so the exact-row reserve answers before the mode resolves.
    let reserve = (0..layout.ranks).map(|rank| layout.reserve(rank, max_decode_rows(), decode_graphs, false))
        .collect::<Result<Vec<_>>>()?;
    let graphs = crate::shared::decode_graph::DecodeGraphState::effective(decode_graphs, reserve);
    // Correctness needs no `*_live` kernel: every captured V4.1 kernel is
    // per-row, persistent writes (KV/index/pool commits, route counts, expert
    // dispatch, D2H) run outside capture at the host live count, and every
    // consumer reads the host count. Banks that would need sentinel metadata
    // stay exact-row (see `v41_live_rows` module docs). The shared contract
    // still requires every V4.1 `*_live` entry point in the loaded library.
    let active = resolve(mode, QUALIFIED, graphs, max_decode_rows() as usize,
        || live_decode_requirements(library))?;
    BUCKETS.with(|buckets| buckets.set(active));
    Ok(active)
}

/// Test-only switch for this thread; the previous value comes back when the
/// guard drops, also on an early return or a failed assertion.
#[cfg(test)]
#[must_use = "the switch resets when the guard drops"]
pub struct BucketsForTest(bool);
#[cfg(test)]
pub fn buckets_for_test(active: bool) -> BucketsForTest {
    BucketsForTest(BUCKETS.with(|buckets| buckets.replace(active)))
}
#[cfg(test)]
impl Drop for BucketsForTest {
    fn drop(&mut self) { BUCKETS.with(|buckets| buckets.set(self.0)); }
}

/// Test-only decode rows of the server on this thread, until the guard drops.
#[cfg(test)]
#[must_use = "the switch resets when the guard drops"]
pub struct ServerRowsForTest(Option<u32>);
#[cfg(test)]
thread_local!(static SERVER_ROWS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) });
#[cfg(test)]
pub fn server_rows_for_test(rows: u32) -> ServerRowsForTest {
    ServerRowsForTest(SERVER_ROWS.with(|server| server.replace(Some(rows))))
}
#[cfg(test)]
impl Drop for ServerRowsForTest {
    fn drop(&mut self) { SERVER_ROWS.with(|server| server.set(self.0)); }
}

/// The row count a bucketed bank keys, captures and replays a live count of
/// `rows` at. Exact rows when buckets are off, for shapes above the decode
/// bank (prefill chunks, decoder replay), or when the rung would exceed the
/// owner's `capacity`; the owner then keeps its exact-row graph.
pub fn graph_rows(rows: u32, capacity: u32) -> u32 {
    graph_rows_for(buckets_active(), rows, max_decode_rows(), capacity)
}

/// Startup prewarm: the key a prewarm width of `rows` captures at, or `None`
/// when that key is already resident. Several prewarm widths share one bucket
/// (2, 3 and 4 all key rung 4), so a resident key is skipped whether it is
/// reached from a narrower width or from the rung width itself; re-entering
/// the cache on a resident key would count a spurious miss and an eager run.
/// `resident` must not count a hit or a miss (`GraphBank::contains`/`get`,
/// `get_shape`).
pub fn startup_capture_key(rows: u32, capacity: u32, resident: impl FnOnce(u32) -> bool) -> Option<u32> {
    let key = graph_rows(rows, capacity);
    (!resident(key)).then_some(key)
}

/// Startup capture of one prewarm width for a bucketed owner: `capture`
/// receives only the key [`startup_capture_key`] resolves (the rung when
/// buckets are active), and runs only when that key is not `resident`. Every
/// bucketed site's `capture_startup` goes through here, so none can capture
/// the exact width that no replay reaches.
pub fn startup_capture<T: ?Sized>(owner: &mut T, rows: u32, capacity: u32,
    resident: impl FnOnce(&T, u32) -> bool, capture: impl FnOnce(&mut T, u32) -> Result<()>) -> Result<()> {
    let Some(key) = startup_capture_key(rows, capacity, |key| resident(owner, key)) else { return Ok(()) };
    capture(owner, key)
}

fn graph_rows_for(active: bool, rows: u32, max_decode: u32, capacity: u32) -> u32 {
    if !active || rows == 0 || rows > max_decode { return rows; }
    let bucket = crate::shared::decode_graph::zero_waste_row_bucket(rows as usize, max_decode as usize) as u32;
    if bucket <= capacity { bucket } else { rows }
}

pub fn pinned_shape(device: i32, rows: u32) -> bool {
    let Ok(rank) = usize::try_from(device) else { return false };
    let Some(list) = cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_prewarm(ranks(), rank) else { return false };
    list.entries.iter().chain(&list.prefill_entries)
        .any(|entry| entry.rows == rows as usize && entry.pin)
}

pub(super) fn captures_shape(rows: u32) -> bool {
    large_shape_captured(rows, max_decode_rows(), PREFILL_ROWS.get().copied())
}

/// Startup decode prewarm rows shared by every V4.1 decode startup owner: the
/// trace-qualified inventory (`traced`, captured first) and, with buckets
/// active, every other row up to the decode cap (`extension`). Bucketed owners
/// key extension rows through [`startup_capture_key`] onto resident rungs, so
/// only the exact-row owners (compressor, index selection, sparse attention,
/// target head; `v41_live_rows` module docs) capture them. Without the
/// extension those owners capture each untraced verify width while serving.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodePrewarm {
    pub traced: Vec<usize>,
    pub extension: Vec<usize>,
}

/// The trace-qualified decode rows of `rank`, capped at the decode width.
pub fn traced_decode_rows(rank: usize) -> Vec<usize> {
    cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_prewarm_rows(ranks(), rank, max_decode_rows() as usize)
        .into_iter().map(|entry| entry.rows).collect()
}

/// TP2 startup decode plan: joined owners over the rows traced on both ranks,
/// and each lane's own traced rows by its logical rank (lane position 0, 1).
/// Rows are keyed by rank, never by CUDA device id: a remapped layout (devices
/// [1, 0] or [2, 3]) keeps rank 0's and rank 1's inventories.
pub fn tp2_decode_prewarm() -> (DecodePrewarm, [Vec<usize>; 2]) {
    let joint = cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_joint_prewarm_rows(ranks(),
        max_decode_rows() as usize);
    (decode_prewarm(joint), std::array::from_fn(traced_decode_rows))
}

/// This engine thread's startup decode plan over `traced` rows.
pub fn decode_prewarm(traced: Vec<usize>) -> DecodePrewarm {
    decode_prewarm_plan(buckets_active(), max_decode_rows() as usize, traced)
}

fn decode_prewarm_plan(active: bool, max_decode: usize, traced: Vec<usize>) -> DecodePrewarm {
    let extension = if active {
        (1..=max_decode).filter(|rows| !traced.contains(rows)).collect()
    } else { Vec::new() };
    DecodePrewarm { traced, extension }
}

/// Capture `plan.extension` through `capture` after a reserve-fit check against
/// each device's admitted graph reserve. The widest extension row is captured
/// first as the measured probe: its charge growth per device, times the rows
/// still missing, must fit that device's reserve. A plan that does not fit (or
/// cannot be measured) keeps the trace-qualified rows only and logs why; it
/// never refuses startup (measure, don't block).
pub fn warm_extension(devices: &[i32], plan: &DecodePrewarm,
    mut capture: impl FnMut(&[usize]) -> Result<()>) -> Result<()> {
    use crate::shared::decode_graph::device::{charge, Charge};
    let mut extension = plan.extension.clone();
    let Some(probe) = extension.pop() else { return Ok(()) };
    let charges = || devices.iter().map(|&device| charge(device)).collect::<Option<Vec<Charge>>>();
    let Some(before) = charges() else {
        tracing::warn!(?devices, "V4.1 full exact-row startup warm skipped: no graph cache to measure; \
            trace-qualified rows only");
        return Ok(());
    };
    capture(&[probe])?;
    let after = charges().unwrap_or_default();
    let bytes = |charges: &[Charge]| charges.iter().map(|c| (c.bytes, c.reserve)).collect::<Vec<_>>();
    match extension_fit(&bytes(&before), &bytes(&after), extension.len()) {
        Ok(projected) => {
            capture(&extension)?;
            let done = charges().unwrap_or_default();
            let (captures, grown) = growth(&before, &done);
            tracing::info!(?devices, traced = plan.traced.len(), extension = plan.extension.len(), probe,
                ?projected, ?captures, ?grown, "V4.1 full exact-row startup warm fits the admitted graph reserve");
            Ok(())
        }
        Err(reason) => {
            let (captures, grown) = growth(&before, &after);
            tracing::warn!(?devices, traced = plan.traced.len(), probe, %reason, ?captures, ?grown,
                "V4.1 full exact-row startup warm skipped; trace-qualified rows only");
            Ok(())
        }
    }
}

/// Measured extension cost per device: captures and charged bytes added since `before`.
fn growth(before: &[crate::shared::decode_graph::device::Charge],
    after: &[crate::shared::decode_graph::device::Charge]) -> (Vec<u64>, Vec<u64>) {
    before.iter().zip(after).map(|(b, a)| (a.captures.saturating_sub(b.captures), a.bytes.saturating_sub(b.bytes))).unzip()
}

/// Projected charge per device after the remaining extension rows, from the
/// probe row's measured growth (`after - before`, charged plus pending bytes);
/// an error names the first device whose admitted reserve it would exceed.
fn extension_fit(before: &[(u64, u64)], after: &[(u64, u64)], remaining: usize) -> Result<Vec<u64>, String> {
    if before.len() != after.len() { return Err("graph cache set changed during the probe".to_owned()) }
    before.iter().zip(after).enumerate().map(|(index, (&(charged, _), &(probed, reserve)))| {
        let row = probed.saturating_sub(charged);
        let projected = probed.saturating_add(row.saturating_mul(remaining as u64));
        if projected <= reserve { Ok(projected) } else {
            Err(format!("device #{index}: probe row grew {row} B; {remaining} more rows project {projected} B \
                over the admitted {reserve} B reserve"))
        }
    }).collect()
}

/// Only slot zero serves non-unit prompt, replay and continuation work.
pub const PREFILL_PREWARM_SLOTS: [usize; 1] = [0];
/// The terminal projects the selected last row, not the whole backbone chunk.
pub const PREFILL_HEAD_PREWARM_ROWS: [usize; 1] = [1];

/// Nonwindowed prompt/replay paths reach these exact row counts. Streamed
/// encoder units have offset bindings and deliberately remain eager (#1638).
pub fn prefill_prewarm_rows(rank: usize, capacity: usize) -> Vec<usize> {
    prefill_rows(rank, capacity, PREFILL_ROWS.get().copied())
}

fn prefill_rows(rank: usize, capacity: usize, chunk: Option<u32>) -> Vec<usize> {
    cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_prefill_rows(ranks(), rank, capacity, chunk.map(|row| row as usize))
}

/// Records one eager run of a shape the policy would graph but this owner's
/// bank cannot capture. Every site that chooses eager for that reason reports
/// through here, so `/v1/stats["graph_missing_variants"]` holds one entry per
/// variant and the first execution logs one structured warning. `site` is the
/// reporting bank's `miss_site()`: the variant is that bank's site, device and
/// `shape`, with runs attributed to the cycle that missed. `shape` names the
/// bank key's rows (the bucket when buckets are active), never the live count.
pub(super) fn note_miss(shape: String, site: Option<crate::shared::decode_graph::MissSite>,
    context: impl FnOnce() -> String) {
    crate::shared::decode_graph::note_eager_in("deepseek_v41", &shape, site, context);
}

fn large_shape_captured(rows: u32, max_decode: u32, prefill: Option<u32>) -> bool {
    rows <= max_decode || rows == cuteafd_core::coordinator_programs::V41_DECODER_REPLAY_ROWS
        || prefill.is_none_or(|chunk| rows == chunk)
}

fn site_name(name: &'static str) -> &'static str {
    match name {
        "window" => "deepseek_v41.window", "compressor" => "deepseek_v41.compressor",
        "index_selection" => "deepseek_v41.index_selection",
        "target_head" => "deepseek_v41.target_head", "target_norm" => "deepseek_v41.target_norm",
        "target_embedding" => "deepseek_v41.target_embedding", "tp2_ffn" => "deepseek_v41.tp2_ffn",
        "vocabulary_logits" => "deepseek_v41.vocabulary_logits", "vocabulary_greedy" => "deepseek_v41.vocabulary_greedy",
        "sparse_attention" => "deepseek_v41.sparse_attention", "dual_attention_tail" => "deepseek_v41.dual_attention_tail",
        "v41.attention.query" => "deepseek_v41.attention.query",
        "v41.attention.query.tp2_prefix" => "deepseek_v41.attention.query.tp2_prefix",
        "v41.attention.output" => "deepseek_v41.attention.output",
        "v41.backbone.shared" => "deepseek_v41.backbone.shared",
        "v41.router.remote" => "deepseek_v41.router.remote",
        "v41.router.local" => "deepseek_v41.router.local",
        "v41.index.query" => "deepseek_v41.index.query", "v41.engram.gate" => "deepseek_v41.engram.gate",
        "v41.projection.query.rank" => "deepseek_v41.projection.query.rank",
        "v41.projection.query.gather" => "deepseek_v41.projection.query.gather",
        "v41.projection.output.rank" => "deepseek_v41.projection.output.rank",
        "v41.projection.output.gather" => "deepseek_v41.projection.output.gather",
        "dspark_chain" => "deepseek_v41.dspark_chain",
        "dspark_cache" => "deepseek_v41.dspark_cache",
        "dspark_distributed_terminal" => "deepseek_v41.dspark_distributed_terminal",
        // Empty standalone banks are visited too; they have no serving capture sites.
        _ => name,
    }
}

/// Whether this layout keeps any spanning site in its startup prewarm.
pub fn spanning_layout(ranks: usize) -> bool { ranks > 1 }

#[derive(Clone, Copy)]
pub struct DecodeLayout {
    pub ranks: usize,
    pub lanes: u8,
    pub dual: Option<CachePlacement>,
}

impl DecodeLayout {
    /// Sparse startup_key retains (layer, exact rows) for each stable bank.
    /// Bucketed startup fills untraced widths. Exact mode can reach those same
    /// keys lazily. Neither the trace nor the extension is a second inventory.
    fn dual_working_set(self, rank: usize, rows: u32, buckets: bool, map: CachePlacement) -> Result<WorkingSet> {
        ensure!(self.ranks == 2 && rank < 2 && self.lanes > 0, "invalid dual attention graph layout");
        ensure!((1..=cuteafd_core::V41_VOCAB_ROWS as u32).contains(&rows), "invalid V4.1 decode rows: {rows}");
        let (local, incoming) = map.dual_layer_counts(rank);
        // #43916, SM120. Both 20-layer directions had identical page
        // growth, including the direction with two window-only layers.
        // Each entry is the first cumulative MiB sample containing every
        // width 1..=cap. Width 17 was first captured after all 54 traced
        // widths, so its envelope includes the traced 114 MiB. Width 59
        // completed the full 134 MiB set. Never add the two samples.
        const PREFIX_MIB: [u64; 64] = [
              2,   2,   6,   6,   8,  12,  12,  14,  16,  18,  22,  22,  26,  28,  28,  32,
            114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114,
            114, 116, 116, 120, 122, 122, 122, 122, 122, 122, 122, 124, 124, 124, 124, 124,
            124, 128, 130, 130, 130, 130, 130, 130, 130, 130, 134, 134, 134, 134, 134, 134,
        ];
        let keys = incoming * u64::from(rows);
        let peer_bytes = if incoming == 20 && rows <= 64 {
            PREFIX_MIB[rows as usize - 1] << 20
        } else {
            // Beyond the sweep estimate by reachable keys, using the
            // full-bank average. This is not a measured upper bound.
            (keys * (134 << 20)).div_ceil(1280)
        };
        let mut measured = graph_reserve::v41_working_set(2, rank, self.lanes, rows, buckets)
            .ok_or_else(|| anyhow::anyhow!("missing V4.1 TP2 graph working set"))?;
        // #43946, SM120, both ranks. The base includes the fused owner.
        // Its local half + FFN handoff tail replace it. At 20 layers x 64
        // exact widths the net growth is 302 - 174 MiB per decode lane.
        // The earlier 254 - 148 MiB sample covers 54 noncontiguous widths,
        // not cap 54. Use the full-set mean per key for unmeasured shapes.
        const OWNER_DELTA: u64 = (302 - 174) << 20;
        let owner_bytes = (local * u64::from(rows) * OWNER_DELTA).div_ceil(20 * 64);
        measured.w1 += u64::from(self.lanes) * (peer_bytes + owner_bytes);
        Ok(measured)
    }

    fn dual_warning(self, rank: usize, rows: u32, policy: &Resolved) -> Option<UnqualifiedWorkWarning> {
        if policy.bytes == 0 || policy.is_user_total() { return None; }
        let (local, incoming) = self.dual?.dual_layer_counts(rank);
        let balanced = local == 20 && incoming == 20;
        if balanced && rows == 64 && self.lanes == 1 { return None; }
        Some(UnqualifiedWorkWarning::new("graph_reserve", "deepseek_v41",
            format!("dual GPU {rank}, {incoming} incoming layers, {local} local layers, {rows} rows, {} lanes", self.lanes),
            if balanced && rows == 64 {
                "peer graphs and local replacement delta use the SM120 one-lane census per lane"
            } else if balanced && rows < 64 {
                "peer graphs use the enclosing SM120 census, local replacement delta estimated by exact key count"
            } else {
                "peer graphs and local replacement delta extrapolated from 1280 keys each per lane on SM120"
            }))
    }

    pub fn reserve(self, rank: usize, rows: u32, graphs: bool, buckets: bool) -> Result<Resolved> {
        if let Some(map) = self.dual.filter(|_| graphs) {
            let measured = self.dual_working_set(rank, rows, buckets, map)?;
            return Ok(graph_reserve::current_working_set(rank, measured)?);
        }
        Ok(graph_reserve::v41_current(self.ranks, rank, self.lanes, rows, graphs, buckets)?)
    }
}

/// Attach every bank to its device's graph reserve. Call after
/// [`configure_buckets`]: each device charges the working set of the bucket
/// mode this engine thread resolved ([`attach_reserve`]), and startup fails
/// before any bank attaches when that exceeds what admission budgeted.
pub fn attach(library: &cuteafd_ffi::NativeLibrary, layout: DecodeLayout, decode_graphs: bool,
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    mut visit: impl FnMut(&mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()>) -> Result<()> {
    use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
    tracing::warn!("V4.1 graph cache uses byte estimates: SM120 node rates are not calibrated");
    let ranks = layout.ranks;
    set_layout(ranks);
    let (rows, active) = (max_decode_rows(), buckets_active());
    let policies = (0..ranks)
        .map(|rank| attach_reserve(layout, rank, rows, decode_graphs, requested, active))
        .collect::<Result<Vec<_>>>()?;
    visit(&mut |device, name, spans, bank| {
        let policy = usize::try_from(device).ok().and_then(|rank| policies.get(rank)).cloned()
            .ok_or_else(|| anyhow::anyhow!("deepseek_v41: graph bank on device {device} outside {ranks} coordinator ranks"))?;
        bank.attach(library, device, policy.bytes, Site { name: site_name(name), cycle: Cycle::Other,
            preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes,
            spans_devices: spanning::spans(name, spans) })?;
        crate::shared::decode_graph::device::set_reserve_policy(device, policy)
    })?;
    // Admission, bucket selection and fallback may each price the same bank.
    // Report only the final policy, once per rank after all banks attach.
    for (rank, policy) in policies.iter().enumerate() {
        if let Some(warning) = layout.dual_warning(rank, rows, policy) { warning.emit(); }
    }
    Ok(())
}

/// The reserve one coordinator rank charges for the bucket mode startup
/// resolved (`active`). Admission budgeted the mode `requested` plans to
/// (`v41_buckets`, pinned to the resolver by
/// `planned_bucket_mode_agrees_with_the_engine_resolver`). If startup resolved
/// a mode whose working set is larger (`auto` falling back to exact rows on a
/// library missing a `*_live` entry point), the device was never budgeted for
/// it: fail closed naming both reserves. A smaller resolved set is charged as
/// is and logged.
fn attach_reserve(layout: DecodeLayout, rank: usize, rows: u32, decode_graphs: bool,
    requested: crate::shared::decode_graph::DecodeGraphBuckets, active: bool)
    -> Result<Resolved> {
    let planned = graph_reserve::v41_buckets(requested.into(), decode_graphs, rows).map_err(anyhow::Error::msg)?;
    let policy = layout.reserve(rank, rows, decode_graphs, active)?;
    if planned != active {
        let admitted = layout.reserve(rank, rows, decode_graphs, planned)?;
        let mode = |buckets| if buckets { "bucketed" } else { "exact-row" };
        ensure!(policy.bytes <= admitted.bytes,
            "deepseek_v41 GPU {rank}: decode graph buckets ({requested:?}) resolved {} graphs needing a {} byte \
             reserve, but admission budgeted the {} reserve of {} bytes; set DECODE_GRAPH_BUCKETS=off to admit \
             exact-row graphs, or load a library exporting every V4.1 *_live entry point",
            mode(active), policy.bytes, mode(planned), admitted.bytes);
        tracing::warn!(?requested, planned, active, rank, admitted_bytes = admitted.bytes, charged_bytes = policy.bytes,
            "V4.1 decode graph buckets resolved unlike admission planned; charging the smaller resolved reserve");
    }
    Ok(policy)
}

pub fn cycle(cycle: crate::shared::decode_graph::device::Cycle,
    mut visit: impl FnMut(&mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()>) -> Result<()> {
    visit(&mut |_, _, _, bank| { bank.cycle(cycle); Ok(()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_state_is_local_to_the_engine_thread_and_refreshes_on_restart() {
        std::thread::spawn(|| {
            assert_eq!(ranks(), 0);
            set_layout(1);
            assert_eq!(ranks(), 1);
            std::thread::spawn(|| assert_eq!(ranks(), 0)).join().unwrap();
            set_layout(2);
            assert_eq!(ranks(), 2);
        }).join().unwrap();
    }

    #[test]
    fn compressor_chain_counts_only_the_successful_replay_lookup() {
        let source = include_str!("v41_compressor.rs");
        let start = source.find("if crate::shared::memory::chain::active() && self.pending_query.is_none()").unwrap();
        let end = start + source[start..].find("crate::shared::memory::chain::settle").unwrap();
        let chain = &source[start..end];
        // Liveness validation must not count a hit or keep an evicted pointer.
        assert_eq!(chain.matches("self.selected_graph()").count(), 1);
        assert_eq!(chain.matches("self.retained_graphs.cached_launch(&(prepared.rows, state.owner))").count(), 1);
        assert!(chain.find("cached_launch").unwrap() < chain.find("census::dispatch").unwrap());
        let select = &source[source.find("fn select_graph(").unwrap()..source.find("fn selected_graph(").unwrap()];
        assert_eq!(select.matches("cached_launch").count(), 1);
        let selected = &source[source.find("fn selected_graph(").unwrap()..];
        let selected = &selected[..selected.find("\n    }").unwrap()];
        assert!(!selected.contains("cached_launch"));
    }

    #[test]
    fn startup_prefill_keys_are_reachable_from_slot_zero_and_selected_head_row() {
        use crate::shared::memory::row_window::RowWindow;
        // Enumerate the geometry consumed by startup, including a chunk that
        // coincides with replay and a capacity that excludes the chunk.
        for (capacity, chunk, expected) in [(2048, 2048, vec![128]),
            (128, 128, vec![128]), (128, 2048, vec![128])] {
            let rows = cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_prefill_rows(1, 0, capacity, Some(chunk as usize));
            assert_eq!(rows, expected);
            let keys: Vec<_> = PREFILL_PREWARM_SLOTS.into_iter().flat_map(|slot| {
                rows.iter().map(move |&rows| (slot, rows, RowWindow::NONE, false))
            }).collect();
            assert!(!keys.is_empty());
            for (slot, rows, window, attention_decode) in keys {
                assert_eq!(slot, 0);
                assert!(!window.is_windowed());
                assert!(!attention_decode);
                assert!(rows == 128 || rows == chunk as usize);
            }
            let head_keys: Vec<_> = PREFILL_PREWARM_SLOTS.into_iter()
                .flat_map(|slot| PREFILL_HEAD_PREWARM_ROWS.map(|rows| (slot, rows))).collect();
            assert_eq!(head_keys, vec![(0, 1)]);
        }
        // Tie the enumeration to both live startup implementations rather than
        // letting a correct policy test hide an unreachable caller inventory.
        for source in [include_str!("v41_native_serve.rs"), include_str!("v41_native_serve/distributed.rs")] {
            let at = source.find("for index in ").unwrap();
            let end = source[at..].find("if let Some(draft)").unwrap() + at;
            let startup = &source[at..end];
            assert!(startup.contains("graph_policy::PREFILL_PREWARM_SLOTS"));
            assert!(startup.contains("&mut prefill_slots.slots[index]"));
            assert_eq!(source.matches("slot.capture_startup_prefill(").count(), 1);
        }
        for (has_head_graph, source) in [
            (true, include_str!("v41_target_pass.rs")),
            (false, include_str!("v41_target_pass/distributed.rs")),
        ] {
            let at = source.find("pub fn capture_startup_prefill").unwrap();
            let end = source[at..].find("pub fn capture_startup(").unwrap() + at;
            let startup = &source[at..end];
            assert!(startup.contains("select_window(crate::shared::memory::row_window::RowWindow::NONE)?"));
            assert!(startup.contains("MissingTargetHead"));
            if has_head_graph {
                assert!(startup.contains("head.capture_startup(&crate::families::deepseek_v41::graph_policy::PREFILL_HEAD_PREWARM_ROWS)"));
            } else {
                assert!(!startup.contains("head.capture_startup("));
            }
            assert!(!startup.contains("head.capture_startup(&rows)"));
        }
        let lane = include_str!("v41_backbone_lane.rs");
        let at = lane.find("pub fn capture_startup_prefill").unwrap();
        let end = lane[at..].find("pub fn startup_prefill_rows").unwrap() + at;
        assert!(lane[at..end].contains("capture_startup_kind(Step::Prefill, &[], &[], false, &prewarm, local)"));
    }

    #[test]
    fn bucketed_graph_rows_round_up_only_inside_the_decode_bank() {
        // Off: every owner keeps its exact-row key.
        for rows in [1, 5, 33, 64, 128, 2048] {
            assert_eq!(graph_rows_for(false, rows, 64, 4096), rows);
        }
        for (rows, bucket) in [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64), (64, 64)] {
            assert_eq!(graph_rows_for(true, rows, 64, 64), bucket, "rows={rows}");
        }
        for (rows, bucket) in [(65, 96), (97, 128), (128, 128)] {
            assert_eq!(graph_rows_for(true, rows, 128, 128), bucket, "rows={rows}");
        }
        // Prefill chunks and the decoder replay stay exact.
        assert_eq!(graph_rows_for(true, 2048, 64, 4096), 2048);
        assert_eq!(graph_rows_for(true, 128, 64, 4096), 128);
        // A rung wider than the owner's workspace keeps the exact-row graph.
        assert_eq!(graph_rows_for(true, 5, 64, 6), 5);
        assert_eq!(graph_rows_for(true, 5, 64, 8), 8);
        // The engine-thread switch is scoped like RANKS.
        std::thread::spawn(|| {
            assert!(!buckets_active());
            {
                let _buckets = buckets_for_test(true);
                assert!(buckets_active());
                std::thread::spawn(|| assert!(!buckets_active())).join().unwrap();
            }
            assert!(!buckets_active(), "the guard restores the switch");
        }).join().unwrap();
    }

    #[test]
    fn startup_prewarm_captures_each_bucket_once_without_spurious_misses() {
        use crate::shared::decode_graph::{device::{snapshots, Basis, Cycle, Preference, Site}, GraphBank};
        std::thread::spawn(|| {
            let _buckets = buckets_for_test(true);
            let device = -311_404;
            let mut bank = GraphBank::<u32, usize>::with_family("deepseek_v41");
            bank.attach_device_for_test(device, 64 << 20, Site { name: "v41.backbone.router",
                cycle: Cycle::Decode, preference: Preference::Capture, bootstrap: 10,
                basis: Basis::Bytes, spans_devices: false }).unwrap();
            let mut captured = Vec::new();
            for rows in [1u32, 2, 3, 4] {
                let Some(key) = startup_capture_key(rows, 64, |key| bank.contains(&key)) else { continue };
                let ticket = bank.cache_ticket(&key, false, None).expect("a new bucket captures");
                bank.cache_commit(key, key as usize, ticket, 3, 1, false);
                bank.cache_measured(10);
                captured.push(key);
            }
            // 1 keys rung 1; 2, 3 and the rung width 4 itself all key rung 4.
            assert_eq!(captured, [1, 4], "rung 4 is captured exactly once");
            // The rung width reaching a resident key is skipped, not re-entered.
            assert_eq!(startup_capture_key(4, 64, |key| bank.contains(&key)), None);
            bank.cache_tick();
            let snapshot = snapshots().into_iter().find(|row| row.device == device).unwrap();
            let counters = snapshot.cycles[&Cycle::Decode];
            assert_eq!((counters.captures, counters.misses, counters.eager_runs), (2, 2, 0),
                "every miss is a capture; no spurious miss or eager run");
            // The old guard (`key != rows && resident`) let rows 4 re-enter the
            // cache on resident rung 4: that is a miss and an eager run.
            assert!(bank.cache_ticket(&4, false, None).is_none());
            bank.cache_tick();
            let snapshot = snapshots().into_iter().find(|row| row.device == device).unwrap();
            let counters = snapshot.cycles[&Cycle::Decode];
            assert_eq!((counters.misses, counters.eager_runs), (3, 1));
        }).join().unwrap();
    }

    #[test]
    fn startup_capture_records_the_rung_from_a_non_rung_width_and_skips_its_bucket() {
        use crate::shared::decode_graph::{device::{Basis, Cycle, Preference, Site}, GraphBank};
        std::thread::spawn(|| {
            let mut bank = GraphBank::<u32, usize>::with_family("deepseek_v41");
            bank.attach_device_for_test(-311_405, 64 << 20, Site { name: "v41.backbone.shared",
                cycle: Cycle::Decode, preference: Preference::Capture, bootstrap: 10,
                basis: Basis::Bytes, spans_devices: false }).unwrap();
            let mut captured = Vec::new();
            let warm = |bank: &mut GraphBank<u32, usize>, rows: u32, captured: &mut Vec<u32>| {
                startup_capture(bank, rows, 64, |bank, key| bank.contains(&key), |bank, key| {
                    let ticket = bank.cache_ticket(&key, false, None).expect("a new key captures");
                    bank.cache_commit(key, key as usize, ticket, 3, 1, false);
                    bank.cache_measured(10);
                    captured.push(key);
                    Ok(())
                }).unwrap();
            };
            {
                let _buckets = buckets_for_test(true);
                // 3 is not a rung: its capture populates rung 4, never key 3.
                warm(&mut bank, 3, &mut captured);
                assert_eq!(captured, [4]);
                assert!(bank.contains(&4) && !bank.contains(&3), "the exact width was captured");
                // 2 shares bucket 4, and the rung width itself is resident: no capture.
                warm(&mut bank, 2, &mut captured);
                warm(&mut bank, 4, &mut captured);
                assert_eq!(captured, [4], "a resident bucket was captured again");
            }
            // Exact-row mode captures the width itself.
            let _exact = buckets_for_test(false);
            warm(&mut bank, 3, &mut captured);
            assert_eq!(captured, [4, 3]);
        }).join().unwrap();
    }

    #[test]
    fn full_exact_row_startup_warm_covers_every_row_and_falls_back_over_reserve() {
        let traced = vec![1, 2, 3, 4, 9, 16, 36, 64];
        // Buckets on: traced first, then every other row up to the decode cap.
        let plan = decode_prewarm_plan(true, 128, traced.clone());
        assert_eq!(plan.traced, traced);
        let mut rows: Vec<_> = plan.traced.iter().chain(&plan.extension).copied().collect();
        rows.sort_unstable();
        assert_eq!(rows, (1..=128).collect::<Vec<_>>());
        assert!(plan.extension.iter().all(|row| !traced.contains(row)));
        // Buckets off: the trace-qualified list, unchanged.
        let plan = decode_prewarm_plan(false, 128, traced.clone());
        assert_eq!(plan, DecodePrewarm { traced: traced.clone(), extension: Vec::new() });
        // The engine-thread switch selects between the two.
        std::thread::spawn(move || {
            assert!(decode_prewarm(traced.clone()).extension.is_empty());
            let _buckets = buckets_for_test(true);
            assert!(!decode_prewarm(traced).extension.is_empty());
        }).join().unwrap();

        // Reserve fit: the probe grew 2 MiB on each device; 100 more rows add 200 MiB.
        const MIB: u64 = 1 << 20;
        let before = [(500 * MIB, 3952 * MIB), (520 * MIB, 1444 * MIB)];
        let after = [(502 * MIB, 3952 * MIB), (522 * MIB, 1444 * MIB)];
        assert_eq!(extension_fit(&before, &after, 100), Ok(vec![702 * MIB, 722 * MIB]));
        // A device whose projection exceeds its admitted reserve falls back.
        let tight = [(502 * MIB, 3952 * MIB), (522 * MIB, 700 * MIB)];
        let error = extension_fit(&before, &tight, 100).unwrap_err();
        assert!(error.starts_with("device #1:"), "{error}");
        assert!(extension_fit(&before, &after[..1], 1).is_err(), "a changed cache set is not measurable");
        assert_eq!(extension_fit(&[(MIB, 2 * MIB)], &[(2 * MIB, 2 * MIB)], 0), Ok(vec![2 * MIB]));
        // The warm log reports measured captures and charged bytes per device.
        use crate::shared::decode_graph::device::Charge;
        let start = [Charge { bytes: 10, reserve: 100, captures: 3 }, Charge { bytes: 7, reserve: 90, captures: 0 }];
        let end = [Charge { bytes: 25, reserve: 100, captures: 8 }, Charge { bytes: 7, reserve: 90, captures: 2 }];
        assert_eq!(growth(&start, &end), (vec![5, 2], vec![15, 0]));

        // The shared driver: a fitting plan captures the probe, then the rest;
        // an unmeasurable or over-reserve plan stops after at most the probe.
        let plan = DecodePrewarm { traced: vec![1], extension: vec![2, 3, 5] };
        let mut calls = Vec::new();
        warm_extension(&[-311_383], &plan, |rows| { calls.push(rows.to_vec()); Ok(()) }).unwrap();
        assert!(calls.is_empty(), "no graph cache on the device: trace-qualified rows only");
        use crate::shared::decode_graph::{device::{Basis, Cycle, Preference, Site}, GraphBank};
        let site = Site { name: "deepseek_v41.sparse_attention", cycle: Cycle::Decode,
            preference: Preference::Capture, bootstrap: 10, basis: Basis::Bytes, spans_devices: false };
        for (device, reserve, bytes, expected) in [
            (-311_384, 64 << 20, 1 << 20, vec![vec![5], vec![2, 3]]),
            (-311_385, 3 << 20, 2 << 20, vec![vec![5]]),
        ] {
            let mut bank = GraphBank::<usize, usize>::with_family("deepseek_v41");
            bank.attach_device_for_test(device, reserve, site).unwrap();
            let mut calls = Vec::new();
            warm_extension(&[device], &plan, |rows| {
                for &row in rows {
                    let ticket = bank.cache_ticket(&row, false, None).expect("an exact row captures");
                    bank.cache_commit(row, row, ticket, 3, 1, false);
                    bank.cache_measured(bytes);
                }
                calls.push(rows.to_vec());
                Ok(())
            }).unwrap();
            assert_eq!(calls, expected, "reserve {reserve} B, {bytes} B per row");
        }
    }

    #[test]
    fn tp2_startup_rows_follow_logical_ranks_not_device_ids() {
        // The lane rows must equal each logical rank's inventory whatever CUDA
        // devices the lanes sit on; a device-id lookup finds no inventory for 2
        // or 3 and would silently prewarm nothing.
        std::thread::spawn(|| {
            set_layout(2);
            let expected = [0, 1].map(|rank| cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_prewarm_rows(
                2, rank, max_decode_rows() as usize).into_iter().map(|entry| entry.rows).collect::<Vec<_>>());
            assert!(expected.iter().all(|rows| !rows.is_empty()));
            for devices in [[0i32, 1], [1, 0], [2, 3]] {
                let (plan, lanes) = tp2_decode_prewarm();
                assert_eq!(lanes, expected, "devices {devices:?}");
                assert_eq!(plan.traced, cuteafd_loader_deepseek::serving_capacity::v41_graphs::v41_joint_prewarm_rows(
                    2, max_decode_rows() as usize));
                // The pre-fix lookup keyed rows by device id.
                let by_device = devices.map(|device| traced_decode_rows(device as usize));
                if devices[0] > 1 { assert!(by_device.iter().all(Vec::is_empty)); }
            }
        }).join().unwrap();
    }

    #[test]
    fn prefill_tail_chunks_execute_eagerly_while_decode_and_full_chunks_capture() {
        let default_decode = cuteafd_core::V41_VERIFY_ROWS as u32;
        for rows in [1, 6, 38, default_decode] {
            assert!(large_shape_captured(rows, default_decode, Some(2048)));
        }
        assert!(large_shape_captured(2048, default_decode, Some(2048)));
        assert!(large_shape_captured(128, default_decode, Some(2048)));
        for rows in [default_decode + 1, 1982, 2047] {
            assert!(!large_shape_captured(rows, default_decode, Some(2048)));
        }
        assert!(large_shape_captured(128, 128, Some(2048)));
        assert!(large_shape_captured(96, 128, Some(2048)));
        assert!(!large_shape_captured(129, 128, Some(2048)));
        assert!(large_shape_captured(1982, default_decode, None));
    }

    #[test]
    fn dual_decode_prices_incoming_and_incremental_local_graphs_once_per_lane() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        let map = CachePlacement::encoder_decoder();
        for rank in 0..2 {
            for lanes in [1, 2] {
                let layout = DecodeLayout { ranks: 2, lanes, dual: Some(map) };
                for (mode, buckets) in [(DecodeGraphBuckets::Auto, true), (DecodeGraphBuckets::Off, false)] {
                    let mut expected = graph_reserve::v41_working_set(2, rank, lanes, 64, buckets).unwrap();
                    expected.w1 += u64::from(lanes) * ((134 + 128) << 20);
                    assert_eq!(layout.dual_working_set(rank, 64, buckets, map)?, expected);
                    assert_eq!(attach_reserve(layout, rank, 64, true, mode, buckets)?,
                        graph_reserve::resolve_working_set(None, None, None, rank, expected)?);
                    assert_eq!(graph_reserve::resolve_working_set(Some("0"), None, None, rank, expected)?.bytes, 0);
                }
                assert!(attach_reserve(layout, rank, 64, true, DecodeGraphBuckets::Auto, false).is_err());
                assert_eq!(layout.reserve(rank, 128, false, false)?, graph_reserve::disabled(rank));
                for (rows, mib) in [(1, 2u64), (16, 32), (17, 114), (54, 130), (59, 134), (128, 268)] {
                    let base = graph_reserve::v41_working_set(2, rank, lanes, rows, false).unwrap();
                    let dual = layout.dual_working_set(rank, rows, false, map)?;
                    assert_eq!(dual.w1 - base.w1, u64::from(lanes) * ((mib + 2 * u64::from(rows)) << 20));
                }
                // Same total number of keys, opposite sparse recipe distribution.
                let reversed = CachePlacement::new(std::array::from_fn(|layer| usize::from(layer < 20)))?;
                let other = DecodeLayout { dual: Some(reversed), ..layout };
                assert_eq!(other.reserve(rank, 64, true, true)?, layout.reserve(rank, 64, true, true)?);
                let one_owner = CachePlacement::new([rank; 40])?;
                let base = graph_reserve::v41_working_set(2, rank, lanes, 64, true).unwrap();
                let local = layout.dual_working_set(rank, 64, true, one_owner)?;
                assert_eq!(local.w1 - base.w1, u64::from(lanes) * (256 << 20));
                let peer = layout.dual_working_set(1 - rank, 64, true, one_owner)?;
                let other_base = graph_reserve::v41_working_set(2, 1 - rank, lanes, 64, true).unwrap();
                assert_eq!(peer.w1 - other_base.w1, u64::from(lanes) * (268 << 20));
            }
        }
        Ok(())
    }

    #[test]
    fn dual_graph_layout_checks_and_asymmetric_peer_ownership() -> Result<()> {
        let map = CachePlacement::new(std::array::from_fn(|layer| usize::from(layer >= 14)))?;
        let layout = DecodeLayout { ranks: 2, lanes: 1, dual: Some(map) };
        for (rank, incoming) in [(0, 26u64), (1, 14)] {
            let base = graph_reserve::v41_working_set(2, rank, 1, 64, true).unwrap();
            let dual = layout.dual_working_set(rank, 64, true, map)?;
            let local = 40 - incoming;
            assert_eq!(dual.w1 - base.w1,
                (incoming * (134 << 20)).div_ceil(20) + (local * (128 << 20)).div_ceil(20));
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, dual)?;
            let warning = layout.dual_warning(rank, 64, &policy).unwrap();
            assert!(warning.cell.contains(&format!("GPU {rank}, {incoming} incoming")));
            assert!(warning.detail.contains("extrapolated"));
        }
        for invalid in [DecodeLayout { ranks: 1, ..layout }, DecodeLayout { lanes: 0, ..layout }] {
            assert!(invalid.reserve(0, 64, true, true).is_err());
        }
        assert!(layout.reserve(2, 64, true, true).is_err());
        for rows in [0, cuteafd_core::V41_VOCAB_ROWS as u32 + 1] {
            assert!(layout.reserve(0, rows, true, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn dual_warnings_only_describe_unmeasured_automatic_reserves() -> Result<()> {
        let map = CachePlacement::encoder_decoder();
        let layout = DecodeLayout { ranks: 2, lanes: 2, dual: Some(map) };
        let measured = layout.dual_working_set(0, 64, true, map)?;
        let policy = graph_reserve::resolve_working_set(None, None, None, 0, measured)?;
        assert!(layout.dual_warning(0, 64, &policy).unwrap().detail.contains("census"));
        let single = DecodeLayout { lanes: 1, ..layout };
        assert!(single.dual_warning(0, 64, &policy).is_none());
        assert!(single.dual_warning(0, 32, &policy).unwrap().detail.contains("estimated"));
        assert!(single.dual_warning(0, 128, &policy).unwrap().detail.contains("extrapolated"));
        let local = DecodeLayout { dual: Some(CachePlacement::new([0; 40])?), ..single };
        assert!(local.dual_warning(0, 64, &policy).unwrap().cell.contains("40 local layers"));
        assert!(local.dual_warning(1, 64, &policy).unwrap().cell.contains("40 incoming layers"));
        assert!(layout.dual_warning(0, 64, &graph_reserve::disabled(0)).is_none());
        for total in ["0", "1GiB"] {
            let user = graph_reserve::resolve_working_set(Some(total), None, None, 0, measured)?;
            assert!(layout.dual_warning(0, 64, &user).is_none());
        }
        Ok(())
    }

    /// Startup charges the resolved mode's reserve and refuses one larger
    /// than admission budgeted (auto falling back to exact rows), naming both.
    #[test]
    fn attach_reserve_refuses_a_resolved_mode_admission_did_not_budget() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use cuteafd_loader_placement::placement::graph_reserve::v41_current;
        for (ranks, lanes, rows) in [(1usize, 1u8, 128u32), (2, 2, 64)] {
            for rank in 0..ranks {
                let layout = DecodeLayout { ranks, lanes, dual: None };
                let reserve = |buckets| v41_current(ranks, rank, lanes, rows, true, buckets).unwrap();
                for (requested, active) in [(DecodeGraphBuckets::Auto, true), (DecodeGraphBuckets::On, true),
                    (DecodeGraphBuckets::Off, false)] {
                    assert_eq!(attach_reserve(layout, rank, rows, true, requested, active).unwrap(), reserve(active));
                }
                // Auto fell back to exact rows: admission budgeted only the bucketed set.
                let error = attach_reserve(layout, rank, rows, true, DecodeGraphBuckets::Auto, false)
                    .unwrap_err().to_string();
                for needle in [reserve(false).bytes.to_string(), reserve(true).bytes.to_string(),
                    "DECODE_GRAPH_BUCKETS=off".into()] {
                    assert!(error.contains(&needle), "{needle} missing: {error}");
                }
                // A smaller resolved set than admitted is charged as resolved.
                assert_eq!(attach_reserve(layout, rank, rows, true, DecodeGraphBuckets::Off, true).unwrap(),
                    reserve(true));
                // Graphs off charges nothing whatever was requested short of `on`.
                for requested in [DecodeGraphBuckets::Off, DecodeGraphBuckets::Auto] {
                    assert_eq!(attach_reserve(layout, rank, rows, false, requested, false).unwrap().bytes, 0);
                }
                assert!(attach_reserve(layout, rank, rows, false, DecodeGraphBuckets::On, false).is_err());
            }
        }
    }

    #[test]
    fn decode_graphs_off_resolves_zero_reserve_and_runs_sites_eagerly() {
        use crate::shared::decode_graph::{
            device::{Basis, Cycle, Preference, Site},
            GraphBank,
        };
        use cuteafd_loader_placement::{placement::graph_reserve::disabled, placement::graph_reserve::v41_current};
        for (ranks, lanes, rows) in [(1usize, 1u8, 64u32), (1, 1, 128), (2, 2, 64), (2, 2, 128)] {
            for rank in 0..ranks {
                let policy = v41_current(ranks, rank, lanes, rows, false, false).unwrap();
                assert_eq!(policy, disabled(rank));
                assert_eq!(v41_current(ranks, rank, lanes, rows, false, true).unwrap(), disabled(rank));
                assert_eq!(policy.bytes, 0);
                let device = -4200 - (ranks as i32) * 100 - (lanes as i32) * 20 - (rows as i32 / 64) * 4 - rank as i32;
                for name in ["window", "compressor", "target_head", "sparse_attention",
                    "v41.attention.query", "v41.backbone.shared", "dspark_chain"] {
                    let mut bank = GraphBank::<u32, ()>::with_family("deepseek_v41");
                    bank.attach_device_for_test(device, policy.bytes, Site {
                        name: site_name(name),
                        cycle: Cycle::Other,
                        preference: Preference::Adaptive,
                        bootstrap: 2 << 20,
                        basis: Basis::Bytes,
                        spans_devices: spanning::spans(name, false),
                    }).unwrap();
                    for cycle in [Cycle::Decode, Cycle::Verify] {
                        bank.cache_cycle(cycle);
                        assert!(bank.cache_ticket(&rows, false, None).is_none(), "{name} should run eagerly");
                        assert!(bank.cached_launch(&rows).is_none());
                        bank.cache_tick();
                        assert!(!bank.cache_needs_boundary());
                    }
                }
            }
        }
    }

}
