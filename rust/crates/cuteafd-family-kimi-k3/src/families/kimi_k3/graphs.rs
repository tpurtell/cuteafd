//! Rank-local step graphs. Context steps include same-stream device exchange;
//! ordinary hidden/event joins remain in the shared layer executor.
//!
//! Executables are owned by the shared bounded device cache: pinned geometry is
//! prewarmed once at startup and everything else is captured lazily on the miss
//! that first needs it, or run eagerly when the controller declines. A step
//! never refuses for a missing executable.
use crate::shared::{decode_graph::{device::{Basis, Cycle, Preference, Site}, CacheAttached,
        CaptureTicket, GraphBank, GraphOwner},
    memory::device::Stream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config, serving_capacity::kimi_prewarm::kimi_bootstrap, serving_capacity::kimi_prewarm::kimi_layout, serving_capacity::kimi_prewarm::kimi_selected, serving_capacity::kimi_prewarm::KimiCoreFormat, serving_capacity::kimi_prewarm::KimiPrewarmLayout, serving_capacity::kimi_prewarm::KimiPrewarmOp};
use cuteafd_loader_placement::placement::inventory::StartupGraphs;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Attention { layer: usize, speculative: bool },
    Context { layer: usize, speculative: bool },
    Ffn(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key { pub lane: usize, pub rank: usize, pub rows: usize, pub op: Op }

/// One line per captured key. The shared cache stores this as the trace shape,
/// so `scripts/dev/graph-prewarm-from-trace.py` parses these fields.
impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "lane={} rank={} rows={} ", self.lane, self.rank, self.rows)?;
        match self.op {
            Op::Attention { layer, speculative } => write!(
                f, "op=attention layer={layer} spec={}", u8::from(speculative)),
            Op::Context { layer, speculative } => write!(
                f, "op=context layer={layer} spec={}", u8::from(speculative)),
            Op::Ffn(layer) => write!(f, "op=ffn layer={layer}"),
        }
    }
}

impl Op {
    /// The speculative (verify) variant. FFN keys carry no split.
    pub fn speculative(self) -> bool {
        match self { Self::Attention { speculative, .. } | Self::Context { speculative, .. } => speculative,
            Self::Ffn(_) => false }
    }
}

/// Scoring and diagnostic decode disable optional arithmetic graphs, not the
/// mandatory Context exchange executable. Context never runs in a row window.
pub fn replay_allowed(op: Op, optional: bool, window: bool) -> Result<bool> {
    if matches!(op, Op::Context { .. }) {
        ensure!(!window, "Kimi context graph needs its fixed row storage");
        Ok(true)
    } else {
        Ok(optional && !window)
    }
}

pub use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::GRAPH_RESERVE as RESERVE, families::kimi_k3::allocation::graph_demand as demand};
use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::graph_rows, families::kimi_k3::allocation::verify_graph_rows, families::kimi_k3::allocation::verify_graph_rows_limit};

fn geometry(op: Op) -> KimiPrewarmOp {
    match op {
        Op::Ffn(_) => KimiPrewarmOp::Ffn,
        Op::Attention { .. } => KimiPrewarmOp::Attention,
        Op::Context { .. } => KimiPrewarmOp::Context,
    }
}

pub fn prewarm_selected(layout: &KimiPrewarmLayout, key: Key, pinned: bool) -> bool {
    kimi_selected(layout, key.rows, key.op.speculative(), geometry(key.op), pinned)
}

pub fn pinned(core: KimiCoreFormat, ranks: usize, key: Key) -> bool {
    prewarm_selected(kimi_layout(core, ranks), key, true)
}

/// Project observed trace geometries onto the placement's actual sites. No new
/// prefill/window keys are invented. Sequence layout lives in device metadata.
pub fn prewarm_keys(cfg: &KimiK3Config, inventory: &[Key], layout: &KimiPrewarmLayout,
    slots: usize, capacity: usize) -> Vec<Key> {
    prewarm_keys_with_limit(cfg, inventory, layout, slots, capacity, 64)
}

pub fn prewarm_keys_with_limit(_cfg: &KimiK3Config, inventory: &[Key], layout: &KimiPrewarmLayout,
    _slots: usize, capacity: usize, decode_rows: usize) -> Vec<Key> {
    let mut keys = std::collections::HashSet::new();
    for entry in &layout.entries {
        if !(1..=decode_rows.min(capacity)).contains(&entry.rows) { continue }
        for &template in inventory {
            if entry.op.is_none() {
                if prewarm_selected(layout, template, false) { keys.insert(template); }
                continue;
            }
            let op = match (entry.op.unwrap(), template.op) {
                (KimiPrewarmOp::Ffn, Op::Ffn(layer)) => Op::Ffn(layer),
                (KimiPrewarmOp::Context, Op::Context { layer, .. }) =>
                    Op::Context { layer, speculative: entry.speculative },
                (KimiPrewarmOp::Attention, Op::Attention { layer, .. }) => {
                    Op::Attention { layer, speculative: entry.speculative }
                }
                _ => continue,
            };
            let key = Key { rows: entry.rows, op, ..template };
            if prewarm_selected(layout, key, false) { keys.insert(key); }
        }
    }
    let mut keys = keys.into_iter().collect::<Vec<_>>();
    keys.sort_by_cached_key(|key| format!("{key:?}"));
    keys
}

fn bucketed_key_order(key: &Key) -> (usize, bool, usize, usize, u8, usize) {
    let (kind, layer) = match key.op {
        Op::Ffn(layer) => (0, layer),
        Op::Attention { layer, .. } => (1, layer),
        Op::Context { layer, .. } => (2, layer),
    };
    (key.rows, key.op.speculative(), key.lane, key.rank, kind, layer)
}

/// Expand every admitted `(lane, rank, op)` template across the active zero-waste
/// `*d_live_rows` decode/verify bucket ladder (`buckets`), clamping and deduplicating
/// rungs to `capacity.min(decode_rows)` so every reachable runtime bucket is covered.
///
/// Speculative verify keys (`speculative = true`) are included for `bucket >= 2` when
/// `include_speculative` is true, covering every legal flattened verify width `2..=decode_rows`
/// with zero steady-state runtime captures. Keys are returned in ascending numeric bucket
/// order (plain before speculative) so narrower widths prewarm first.
pub fn bucketed_prewarm_keys(
    inventory: &[Key],
    buckets: &[usize],
    include_speculative: bool,
    capacity: usize,
    decode_rows: usize,
) -> Vec<Key> {
    let limit = capacity.min(decode_rows);
    if limit == 0 {
        return Vec::new();
    }
    let mut effective_buckets: Vec<usize> = buckets
        .iter()
        .copied()
        .filter(|&bucket| bucket > 0)
        .map(|bucket| bucket.min(limit))
        .collect();
    effective_buckets.sort_unstable();
    effective_buckets.dedup();
    let mut keys = std::collections::HashSet::new();
    for bucket in effective_buckets {
        for &template in inventory {
            match template.op {
                Op::Ffn(layer) => {
                    keys.insert(Key { rows: bucket, op: Op::Ffn(layer), ..template });
                }
                Op::Attention { layer, .. } => {
                    keys.insert(Key { rows: bucket, op: Op::Attention { layer, speculative: false }, ..template });
                    if include_speculative && bucket >= 2 {
                        keys.insert(Key { rows: bucket, op: Op::Attention { layer, speculative: true }, ..template });
                    }
                }
                Op::Context { layer, .. } => {
                    keys.insert(Key { rows: bucket, op: Op::Context { layer, speculative: false }, ..template });
                    if include_speculative && bucket >= 2 {
                        keys.insert(Key { rows: bucket, op: Op::Context { layer, speculative: true }, ..template });
                    }
                }
            }
        }
    }
    let mut keys = keys.into_iter().collect::<Vec<_>>();
    keys.sort_by_key(bucketed_key_order);
    keys
}

/// Fit whole `(rows, speculative)` bucket width units against every rank's admitted
/// prewarm `base_bytes` (never runtime `EXTRA`), using the family's per-executable
/// bootstrap estimate (`kimi_bootstrap`).
///
/// Unlike `fit_prewarm`, this intentionally does not consult `kimi_prewarm.json`'s
/// per-entry `capture_bytes` table because `kimi_prewarm.json` contains exact-row
/// (`DECODE_GRAPH_BUCKETS=off`) records rather than bucketed live-row geometries.
/// `bootstraps[rank]` (`kimi_bootstrap(ranks, rank)`) is the measured startup census
/// per-executable basis, not a proven per-geometry upper bound on live-row capture
/// cost; `prewarm_bucketed` backs this static fit with a runtime measured-vs-`base_bytes`
/// guard between non-pinned widths so any overrun stops further startup captures.
///
/// Bucket `1` plain (`(1, false)`) is pinned and indivisible; wider plain/speculative
/// width units are admitted as a prefix in ascending `(rows, speculative)` order so
/// every retained width is complete across all ranks and `(rows, true)` is never
/// selected without `(rows, false)` (which owns the shared `Op::Ffn` keys).
pub fn fit_bucketed_prewarm(
    keys: Vec<Key>,
    bases: &[u64],
    bootstraps: &[u64],
) -> Vec<Key> {
    if bases.len() != bootstraps.len() {
        tracing::warn!(
            bases = bases.len(),
            bootstraps = bootstraps.len(),
            "Kimi bucketed prewarm rank/budget length mismatch; disabling bucketed prewarm"
        );
        return Vec::new();
    }
    if keys.is_empty() || bases.is_empty() {
        return Vec::new();
    }
    let mut by_width: std::collections::BTreeMap<(usize, bool), Vec<Key>> = std::collections::BTreeMap::new();
    let mut seen = std::collections::HashSet::with_capacity(keys.len());
    for key in keys {
        if !seen.insert(key) { continue; }
        by_width.entry((key.rows, key.op.speculative())).or_default().push(key);
    }
    let widths: Vec<((usize, bool), Vec<Key>)> = by_width.into_iter().collect();
    let pins: Vec<bool> = widths.iter().map(|&((rows, speculative), _)| rows == 1 && !speculative).collect();
    let mut rank_counts: Vec<Vec<u64>> = Vec::with_capacity(widths.len());
    let mut out_of_range_rank: Vec<bool> = Vec::with_capacity(widths.len());
    for (_, width_keys) in &widths {
        let mut counts = vec![0u64; bases.len()];
        let mut invalid_rank = false;
        for key in width_keys {
            if let Some(slot) = counts.get_mut(key.rank) {
                *slot += 1;
            } else {
                invalid_rank = true;
            }
        }
        rank_counts.push(counts);
        out_of_range_rank.push(invalid_rank);
    }
    let fits = |selected: &[usize], bases: &[u64]| {
        if selected.iter().any(|&index| out_of_range_rank[index]) {
            return false;
        }
        bases.iter().enumerate().all(|(rank, &base)| {
            let executables: u64 = selected.iter().map(|&index| rank_counts[index][rank])
                .fold(0u64, u64::saturating_add);
            executables.saturating_mul(bootstraps[rank]) <= base
        })
    };
    let selected = cuteafd_loader_placement::placement::graph_reserve::prewarm_selection(&pins, bases, fits);
    if selected.len() < widths.len() {
        tracing::warn!(
            skipped_widths = widths.len() - selected.len(),
            base_bytes = ?bases,
            "Kimi bucketed prewarm exceeds base; skipped widths remain runtime misses (pinned bucket 1 is indivisible)"
        );
    }
    let mut fitted: Vec<Key> = selected.into_iter()
        .flat_map(|index| widths[index].1.iter().copied())
        .collect();
    fitted.sort_by_key(bucketed_key_order);
    fitted
}

/// Fit whole geometries against the admitted prewarm base, never runtime EXTRA.
/// Measured geometry shares use the same costs that produced the base. Only
/// unmeasured entries use the provisional per-executable census.
pub fn fit_prewarm(keys: Vec<Key>, layout: &KimiPrewarmLayout,
    bases: &[u64], bootstraps: &[u64]) -> Vec<Key> {
    let pins = layout.entries.iter().map(|entry| entry.pin).collect::<Vec<_>>();
    let geometries = layout.entries.iter().map(|entry| KimiPrewarmLayout {
        core: layout.core, ranks: layout.ranks, layout: layout.layout.clone(), reserve_base_bytes: Vec::new(),
        reserve_extra_bytes: 0, entries: vec![entry.clone()],
    }).collect::<Vec<_>>();
    let matches = |index: usize, key: Key| prewarm_selected(&geometries[index], key, false);
    let costs = layout.entries.iter().enumerate().map(|(index, entry)| {
        bases.iter().enumerate().map(|(rank, _)| {
            entry.capture_bytes.get(rank).copied().flatten().map(|bytes|
                if keys.iter().any(|key| key.rank == rank && matches(index, *key)) { bytes } else { 0 })
        }).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let fits = |selected: &[usize], bases: &[u64]| {
        bases.iter().enumerate().all(|(rank, base)| {
            // Bootstrap entries can overlap. Charge each fallback executable
            // once, while measured trace entries have disjoint exact geometry.
            let measured = selected.iter().filter_map(|index| costs[*index][rank])
                .fold(0u64, u64::saturating_add);
            let unmeasured = keys.iter().filter(|key| key.rank == rank && selected.iter().any(|index|
                costs[*index][rank].is_none() && matches(*index, **key))).count() as u64;
            measured.saturating_add(unmeasured.saturating_mul(bootstraps[rank])) <= *base
        })
    };
    let selected = cuteafd_loader_placement::placement::graph_reserve::prewarm_selection(&pins, bases, fits);
    if selected.len() < layout.entries.len() {
        tracing::warn!(skipped_entries = layout.entries.len() - selected.len(), base_bytes = ?bases,
            "Kimi prewarm exceeds base; skipped entries remain runtime misses (pinned set is indivisible)");
    }
    keys.into_iter().filter(|key| selected.iter().any(|index| matches(*index, *key))).collect()
}

/// Every executable the model can need, enumerated from the accepted placement.
/// Admission charges the graph reserve separately; this set enumerates keys and
/// validates placement. `verify` (the drafter's block, 0 without one) and `slots` determine every
/// flattened speculative batch width, including mixed-width multi-request steps.
pub fn inventory(cfg: &KimiK3Config, lanes: usize, capacity: usize, slots: usize, verify: usize,
    resident: impl Fn(usize, usize) -> bool) -> Result<StartupGraphs<Key>> {
    inventory_for_ranks(cfg, lanes, capacity, slots, verify, 2, resident)
}

pub fn inventory_for_ranks(cfg: &KimiK3Config, lanes: usize, capacity: usize, slots: usize, verify: usize,
    ranks: usize, resident: impl Fn(usize, usize) -> bool) -> Result<StartupGraphs<Key>> {
    inventory_with_context(cfg, lanes, capacity, slots, verify, ranks, resident, |_| false, None)
}

#[allow(clippy::too_many_arguments)]
pub fn inventory_with_context(cfg: &KimiK3Config, lanes: usize, capacity: usize, slots: usize,
    verify: usize, ranks: usize, resident: impl Fn(usize, usize) -> bool, context: impl Fn(usize) -> bool,
    decode: Option<&cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets>)
    -> Result<StartupGraphs<Key>> {
    ensure!(matches!(ranks, 1 | 2) && (1..=2).contains(&lanes) && (1..=4096).contains(&capacity) && (1..=cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize).contains(&slots), "Kimi graph lane/row capacity");
    let mut keys = Vec::new();
    for lane in 0..lanes {
        for rank in 0..ranks {
            for rows in graph_rows(verify, capacity) {
                for layer in 0..cfg.layers {
                    keys.push(Key { lane, rank, rows, op: Op::Ffn(layer) });
                    if resident(rank, layer) && !context(layer) {
                        let mut attention = |speculative| {
                            keys.push(Key { lane, rank, rows, op: Op::Attention { layer, speculative } });
                        };
                        if cuteafd_loader_kimi_k3::families::kimi_k3::allocation::GRAPH_ROWS.contains(&rows) {
                            attention(false);
                        }
                        if verify_graph_rows(verify, 1, capacity).contains(&rows) {
                            // Keep ordinary and speculative keys distinct even
                            // when they share a plain row bucket.
                            keys.push(Key { lane, rank, rows, op: Op::Attention { layer, speculative: true } });
                        }
                    }
                }
            }
            if let Some(decode) = decode {
                for rows in decode.graph_rows(verify, slots, capacity) {
                    for layer in (0..cfg.layers).filter(|&layer| context(layer) && resident(rank, layer)) {
                        for speculative in [false, true] {
                            if if speculative { verify_graph_rows_limit(verify, slots, capacity, decode.max_rows()).contains(&rows) }
                                else { decode.plain().contains(&rows) } {
                                keys.push(Key { lane, rank, rows, op: Op::Context { layer, speculative } });
                            }
                        }
                    }
                }
            }
        }
    }
    cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graphs_with_context(cfg, lanes, capacity, slots, verify, ranks, resident, context, decode)?
        .startup(keys).map_err(anyhow::Error::msg)
}

/// Use the solver's alternating selected-layer helper, not layer parity: KDA
/// gaps must not alter the MLA owner's ordinal.
pub fn owned_inventory(cfg: &KimiK3Config, lanes: usize, rows: usize, slots: usize, verify: usize)
    -> Result<StartupGraphs<Key>> {
    let owners = cuteafd_loader_placement::placement::attention::alternating_owners(
        cfg.attention.iter().map(|kind| (*kind == KimiAttention::Mla, None)), 0)?;
    inventory(cfg, lanes, rows, slots, verify, |rank, layer|
        cfg.attention[layer] == KimiAttention::Kda || rank == usize::from(owners[layer]))
}

pub fn check_placement(cfg: &KimiK3Config, placement: &cuteafd_loader_placement::placement::Placement,
    keys: &[Key]) -> Result<()> {
    check_placement_for_ranks(cfg, placement, keys, 2)
}

pub fn check_placement_for_ranks(cfg: &KimiK3Config, placement: &cuteafd_loader_placement::placement::Placement,
    keys: &[Key], ranks: usize) -> Result<()> {
    use cuteafd_loader_placement::placement::LayerMode;
    ensure!(matches!(ranks, 1 | 2) && keys.iter().all(|key| key.rank < ranks),
        "Kimi graph physical rank count");
    ensure!(placement.layers.len() == cfg.layers, "Kimi graph placement layer count");
    let inventory: std::collections::HashSet<_> = keys.iter().copied().collect();
    for key in keys {
        if let Op::Context { layer, speculative } = key.op {
            ensure!(ranks == 2 && cfg.attention.get(layer) == Some(&KimiAttention::Mla)
                && placement.layers.get(layer).is_some_and(|a| a.mode == LayerMode::ContextSplit)
                && (1..=128).contains(&key.rows) && (!speculative || key.rows >= 2),
                "Kimi context graph differs from accepted placement");
        }
        if let Op::Attention { layer, .. } = key.op {
            let mode = placement.layers.get(layer).ok_or_else(|| anyhow::anyhow!("Kimi graph layer"))?.mode;
            ensure!(matches!(mode, LayerMode::HeadSplit)
                || matches!(mode, LayerMode::Whole { gpu, .. } if usize::from(gpu) == key.rank),
                "Kimi attention graph is absent from accepted placement");
        }
    }
    for (layer, assignment) in placement.layers.iter().enumerate() {
        ensure!(ranks == 2 || matches!(assignment.mode, LayerMode::Whole { gpu: 0, .. }),
            "Kimi single-owner graphs require whole attention residency");
        for rank in 0..ranks {
            let resident = matches!(assignment.mode, LayerMode::HeadSplit | LayerMode::ContextSplit)
                || matches!(assignment.mode, LayerMode::Whole { gpu, .. } if usize::from(gpu) == rank);
            ensure!(keys.iter().any(|key| key.rank == rank && matches!(key.op,
                Op::Attention { layer: captured, .. } | Op::Context { layer: captured, .. } if captured == layer)) == resident,
                "Kimi graph inventory differs from accepted attention residency");
            if assignment.mode == LayerMode::ContextSplit {
                for key in keys.iter().filter(|key| key.rank == rank && matches!(key.op,
                    Op::Context { layer: captured, .. } if captured == layer)) {
                    let Op::Context { speculative, .. } = key.op else { unreachable!() };
                    ensure!(inventory.contains(&Key { rank: 1 - rank,
                        op: Op::Context { layer, speculative }, ..*key }),
                        "Kimi context peer graph inventory is incomplete");
                }
            }
        }
    }
    Ok(())
}

/// One lane's graph bank. Every lane on a physical device attaches to that
/// device's single bounded cache with the same reserve and basis.
pub struct Graphs<'a> {
    bank: GraphBank<Key, GraphOwner<'a, ()>>,
    context_bank: GraphBank<Key, GraphOwner<'a, ()>>,
    warmed_bucket_widths: std::collections::BTreeSet<(usize, bool)>,
    incomplete_bucket_widths: std::collections::BTreeSet<(usize, bool)>,
    replays: u64,
    captured: usize,
    device: i32,
    spans_devices: bool,
}

impl<'a> Graphs<'a> {
    pub fn new() -> Self {
        Self { bank: GraphBank::with_family("kimi_k3"),
            context_bank: GraphBank::with_family("kimi_k3"),
            warmed_bucket_widths: std::collections::BTreeSet::new(),
            incomplete_bucket_widths: std::collections::BTreeSet::new(),
            replays: 0, captured: 0, device: -1, spans_devices: false }
    }

    /// Attach to `device`'s bounded cache. `bootstrap` is one more capture at the
    /// family's measured per-executable rate, used until the device is measured.
    pub fn attach(&mut self, library: &NativeLibrary, device: i32, ranks: usize,
        rank: usize, reserve: u64, context: bool) -> Result<()> {
        self.device = device;
        self.spans_devices = context;
        self.bank.attach_device(library, device, reserve, self.site("kimi_k3.step", ranks, rank)?)?;
        self.context_bank.attach_device(library, device, reserve, self.site("kimi_k3.context", ranks, rank)?)
    }

    fn site(&self, name: &'static str, ranks: usize, rank: usize) -> Result<Site> {
        Ok(Site { name, cycle: Cycle::Other, preference: Preference::Adaptive,
            bootstrap: kimi_bootstrap(ranks, rank), basis: Basis::Bytes,
            spans_devices: super::graph_spanning::spans(name, self.spans_devices) })
    }

    #[cfg(test)]
    fn attach_for_test(&mut self, device: i32, ranks: usize, rank: usize, reserve: u64, context: bool) -> Result<()> {
        self.device = device;
        self.spans_devices = context;
        self.bank.attach_device_for_test(device, reserve, self.site("kimi_k3.step", ranks, rank)?)?;
        self.context_bank.attach_device_for_test(device, reserve, self.site("kimi_k3.context", ranks, rank)?)
    }

    pub fn attached(&self) -> bool { self.bank.cache_attached() }

    /// The physical device this lane's executables live on.
    pub fn device(&self) -> i32 { self.device }
    /// Whether any executable is resident; startup-only reconfiguration and
    /// state restore run before the first one.
    pub fn is_empty(&self) -> bool { self.captured == 0 }

    pub fn cached(&self, key: &Key) -> bool { self.bank(key.op).get(key).is_some() }

    pub fn cycle(&mut self, cycle: Cycle) {
        self.bank.cache_cycle(cycle);
        self.context_bank.cache_cycle(cycle);
    }
    pub fn needs_boundary(&self) -> bool {
        self.bank.cache_needs_boundary() || self.context_bank.cache_needs_boundary()
    }
    pub fn tick(&mut self) { self.bank.cache_tick(); self.context_bank.cache_tick(); }

    /// Control surface for the engine's completed-step measurement and eviction.
    pub fn visit(&mut self, visit: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        visit(self.device, "kimi_k3.step",
            super::graph_spanning::spans("kimi_k3.step", self.spans_devices), &mut self.bank)?;
        visit(self.device, "kimi_k3.context",
            super::graph_spanning::spans("kimi_k3.context", self.spans_devices), &mut self.context_bank)
    }

    fn bank(&self, op: Op) -> &GraphBank<Key, GraphOwner<'a, ()>> {
        if matches!(op, Op::Context { .. }) { &self.context_bank } else { &self.bank }
    }

    fn bank_mut(&mut self, op: Op) -> &mut GraphBank<Key, GraphOwner<'a, ()>> {
        if matches!(op, Op::Context { .. }) { &mut self.context_bank } else { &mut self.bank }
    }

    /// Drop every executable and this bank's cache records. The caller has
    /// already drained the lane's stream.
    pub fn clear(&mut self) {
        self.bank.cache_clear_drained();
        self.context_bank.cache_clear_drained();
        self.warmed_bucket_widths.clear();
        self.incomplete_bucket_widths.clear();
        self.captured = 0;
    }

    pub fn replays(&self) -> u64 { self.replays }

    pub fn incomplete_bucket_widths(&self) -> &std::collections::BTreeSet<(usize, bool)> {
        &self.incomplete_bucket_widths
    }

    #[cfg(test)]
    pub fn warmed_bucket_widths(&self) -> &std::collections::BTreeSet<(usize, bool)> {
        &self.warmed_bucket_widths
    }

    /// Whether `(rows, step_speculative)` belongs to a bucketed decode/verify width that
    /// failed complete startup admission and was rolled back (must run eagerly without
    /// replaying or attempting runtime capture for any op in that step, including `Op::Ffn`).
    pub fn bucket_width_incomplete(&self, rows: usize, step_speculative: bool) -> bool {
        self.incomplete_bucket_widths.contains(&(rows, step_speculative))
            || self.incomplete_bucket_widths.contains(&(rows, false))
    }

    /// Roll back any unlaunched executables for bucket width `(rows, speculative)`
    /// and exclude that width from runtime graph capture (used both on local
    /// refusal and for TP2 cross-rank symmetry). Returns removed executable count.
    pub fn mark_bucket_width_incomplete(&mut self, rows: usize, speculative: bool) -> usize {
        let matches = |key: &Key| {
            key.rows == rows && if speculative { key.op.speculative() } else { true }
        };
        let bank_removed = self.bank.count(matches);
        if bank_removed > 0 {
            self.bank.cache_remove_drained(matches);
        }
        let ctx_removed = self.context_bank.count(matches);
        if ctx_removed > 0 {
            self.context_bank.cache_remove_drained(matches);
        }
        let removed = bank_removed + ctx_removed;
        self.captured = self.captured.saturating_sub(removed);
        self.warmed_bucket_widths.remove(&(rows, speculative));
        self.incomplete_bucket_widths.insert((rows, speculative));
        if !speculative {
            self.warmed_bucket_widths.remove(&(rows, true));
            self.incomplete_bucket_widths.insert((rows, true));
        }
        removed
    }

    /// Best-effort startup prewarm of the checked-in pinned geometry. A geometry
    /// that can never replay inside a lane window is skipped, and a controller
    /// refusal only leaves that geometry lazy.
    pub fn prewarm(&mut self, stream: &Stream<'a>, core: KimiCoreFormat, ranks: usize, keys: &[Key],
        mut body: impl FnMut(Key) -> Result<()>) -> Result<usize> {
        let mut captured = 0;
        for &key in keys {
            if !prewarm_selected(kimi_layout(core, ranks), key, false) || self.cached(&key) { continue }
            let pinned = pinned(core, ranks, key);
            let Some(mut ticket) = self.bank_mut(key.op).cache_ticket(&key, pinned, None) else { continue };
            if self.capture(stream, key, ticket, &mut || body(key))? { captured += 1; }
        }
        Ok(captured)
    }

    /// Atomic per-width startup prewarm across the active zero-waste `*d_live_rows`
    /// bucket ladder. Pins bucket `1` (C1 decode) and admits wider buckets in ascending
    /// numeric row order, verifying complete coverage for each `(rows, speculative)`
    /// width before treating it as warmed. Any width whose admission or capture is
    /// refused mid-way is rolled back completely and marked incomplete so requests at
    /// that width run eagerly without triggering steady-state runtime captures.
    ///
    /// Backs `fit_bucketed_prewarm`'s bootstrap estimate with measured device graph-pool
    /// bytes: before each non-pinned width (and after the final width), compares the
    /// rank's measured graph-pool charge against `base_bytes`. If measured exceeds
    /// `base_bytes` (while keeping pinned bucket `1` intact), logs `measured_bytes` and
    /// `base_bytes` and stops capturing further widths so remaining widths stay runtime
    /// misses rather than silently overrunning `base_bytes`.
    pub fn prewarm_bucketed(&mut self, stream: &Stream<'a>, keys: &[Key],
        base_bytes: u64, mut body: impl FnMut(Key) -> Result<()>) -> Result<usize> {
        prewarm_bucketed_store(self, keys, base_bytes, |store, key, ticket| {
            store.capture(stream, key, ticket, &mut || body(key))
        })
    }

    /// Capture an explicit set of keys without consulting the checked-in prewarm list.
    /// Used by non-bucketed golden wide-batch verification so cross-device Context graphs
    /// capture sequentially per rank without launching (#1878).
    pub fn prewarm_explicit(&mut self, stream: &Stream<'a>, keys: &[Key],
        mut body: impl FnMut(Key) -> Result<()>) -> Result<usize> {
        let mut captured = 0;
        for &key in keys {
            if self.cached(&key) { continue }
            let Some(ticket) = self.bank_mut(key.op).cache_ticket(&key, false, None) else { continue };
            if self.capture(stream, key, ticket, &mut || body(key))? { captured += 1; }
        }
        Ok(captured)
    }

    /// Atomic explicit verify warmup for one bucket width (`speculative = true`).
    ///
    /// Enforces the bucketed all-or-nothing admission contract and stays synchronized with
    /// `warmed_bucket_widths` and `incomplete_bucket_widths`: rejects widths already marked
    /// incomplete, skips cleanly when already completely warmed (returning the resident count),
    /// and otherwise admits the complete verify set atomically via `prewarm_width_unit`,
    /// rolling back partial captures and failing closed on any refusal so golden verify
    /// qualification cannot silently run eager.
    pub fn prewarm_bucketed_explicit_verify(&mut self, stream: &Stream<'a>, rows: usize,
        keys: &[Key], mut body: impl FnMut(Key) -> Result<()>) -> Result<usize> {
        prewarm_bucketed_explicit_verify_store(self, rows, keys, |store, key, ticket| {
            store.capture(stream, key, ticket, &mut || body(key))
        })
    }

    /// Run one step body through the cache: replay a resident executable, else
    /// capture it, else run the body eagerly.
    pub fn graph(&mut self, stream: &Stream<'a>, key: Key, step_speculative: bool,
        allow_capture: bool, pinned: bool, mut body: impl FnMut() -> Result<()>) -> Result<()> {
        let speculative = step_speculative || key.op.speculative();
        if self.bucket_width_incomplete(key.rows, speculative) {
            return body();
        }
        if let Some(owner) = self.bank_mut(key.op).cached_launch(&key) {
            let (device, raw) = (owner.device(), owner.raw);
            ensure!(device == stream.device.id, "Kimi graph replay device changed");
            // SAFETY: the bank owns immutable capture pointers and LocalLane
            // retains this exact stream until every launch has drained.
            stream.device.run(|| unsafe { crate::shared::decode_graph::launch(&stream.device.library, raw, stream.raw, self.bank(key.op).launch_tally()) })?;
            self.replays += 1;
            return Ok(());
        }
        if !allow_capture { return body() }
        let Some(mut ticket) = self.bank_mut(key.op).cache_ticket(&key, pinned, None) else { return body() };
        // The body is recorded on this lane's stream; on refusal it runs eagerly
        // instead. Its own nested cache lookups are disabled by the caller, so
        // the recorded segment is the eager kernel sequence.
        if !self.capture(stream, key, ticket, &mut body)? { return body() }
        let owner = self.bank(key.op).get(&key).context("inserted Kimi graph")?;
        let (device, raw) = (owner.device(), owner.raw);
        ensure!(device == stream.device.id, "Kimi graph captured a foreign device");
        // SAFETY: just instantiated on this device and not yet launched.
        stream.device.run(|| unsafe { crate::shared::decode_graph::launch(&stream.device.library, raw, stream.raw, self.bank(key.op).launch_tally()) })?;
        self.replays += 1;
        Ok(())
    }

    /// Capture `body` and own the executable. `false` means the capture was
    /// declined or failed to instantiate: the caller must run the body eagerly.
    /// The ticket cancels every failed path, including by drop.
    fn capture(&mut self, stream: &Stream<'a>, key: Key, mut ticket: CaptureTicket,
        body: &mut impl FnMut() -> Result<()>) -> Result<bool> {
        // SAFETY: the lane is the only writer on this persistent stream for the
        // duration of the step body; every captured pointer is pinned by LocalLane.
        if let Err(error) = stream.device.run(|| unsafe {
            crate::shared::decode_graph::begin_capture(&stream.device.library, stream.raw, &ticket) }) {
            if self.bank_mut(key.op).cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, ?key, "Kimi graph capture unavailable; running eagerly");
            }
            return Ok(false);
        }
        if let Err(error) = body() {
            // End on the owning device, but never instantiate or update a
            // donor with a partial recording. Only a complete body may call
            // end_capture, which also finalizes the executable.
            // SAFETY: this lane began capture above and still owns the stream.
            let ended = stream.device.run(|| unsafe {
                stream.device.library.cuda_graph_capture_source(stream.raw).map(drop)
            });
            self.bank_mut(key.op).cache_ticket_failed(ticket, ended.as_ref().err().unwrap_or(&error));
            return match ended {
                Ok(()) => Err(error),
                Err(ended) => Err(error.context(format!("ending failed Kimi capture: {ended:#}"))),
            };
        }
        // SAFETY: ends the matching capture on this same retained stream.
        let ended = stream.device.run(|| unsafe {
            crate::shared::decode_graph::end_capture(&stream.device.library, stream.raw, &mut ticket) });
        match ended {
            Ok((raw, nodes, width, spans, inspection_error)) => {
                if let Some(error) = inspection_error {
                    tracing::warn!(%error, ?key, "Kimi graph topology unknown; capture is not chain reusable");
                }
                if !capture_worthwhile(nodes) {
                    // SAFETY: rejected executables were never launched; body
                    // recording has not executed any kernel.
                    unsafe { stream.device.library.cuda_graph_exec_destroy(raw)?; }
                    anyhow::bail!("Kimi graph segment {key:?} captured {nodes} nodes; expected at least two");
                }
                // SAFETY: LocalLane retains every captured pointer and drains this
                // stream before releasing the owner or its allocations.
                let owner = match unsafe {
                    GraphOwner::new(stream.device.library, stream.device.id, raw, ()) } {
                    Ok(owner) => owner,
                    Err(error) => {
                        // SAFETY: the executable was never launched.
                        unsafe { stream.device.library.cuda_graph_exec_destroy(raw)?; }
                        return Err(error);
                    }
                };
                crate::shared::decode_graph::census::capture_key("kimi_k3", "decode",
                    stream.raw as usize, key.rank as i32, Some(key.lane), &key, owner.raw);
                let spanning = spans || super::graph_spanning::spans(
                    if matches!(key.op, Op::Context { .. }) { "kimi_k3.context" } else { "kimi_k3.step" },
                    self.spans_devices);
                self.bank_mut(key.op).cache_commit(key, owner, ticket, nodes as u64, width, spanning);
                self.captured += 1;
                Ok(true)
            }
            Err(error) => {
                if self.bank_mut(key.op).cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Kimi graph instantiation unavailable; running eagerly");
                }
                Ok(false)
            }
        }
    }
}

fn capture_worthwhile(nodes: usize) -> bool { nodes >= 2 }

trait BucketPrewarmStore {
    fn key_cached(&self, key: &Key) -> bool;
    fn key_deferred(&self, key: &Key) -> bool;
    fn width_is_incomplete(&self, rows: usize, speculative: bool) -> bool;
    fn device_hard_stopped(&self) -> bool;
    fn measured_pool_bytes(&self) -> u64;
    fn take_ticket(&mut self, key: &Key, pinned: bool) -> Option<CaptureTicket>;
    fn remove_keys_drained(&mut self, keys: &[Key]) -> usize;
    fn record_width_warmed(&mut self, rows: usize, speculative: bool);
    fn record_width_incomplete(&mut self, rows: usize, speculative: bool);
    fn warmed_widths_snapshot(&self) -> Vec<(usize, bool)>;
    fn rollback_warmed_width(&mut self, rows: usize, speculative: bool) -> usize;
}

impl BucketPrewarmStore for Graphs<'_> {
    fn key_cached(&self, key: &Key) -> bool { self.cached(key) }
    fn key_deferred(&self, key: &Key) -> bool {
        let name = if matches!(key.op, Op::Context { .. }) { "kimi_k3.context" } else { "kimi_k3.step" };
        let spans = super::graph_spanning::spans(name, self.spans_devices);
        crate::shared::decode_graph::sites::defers(spans)
    }
    fn width_is_incomplete(&self, rows: usize, speculative: bool) -> bool {
        self.bucket_width_incomplete(rows, speculative)
    }
    fn device_hard_stopped(&self) -> bool {
        self.bank.cache_hard_stopped() || self.context_bank.cache_hard_stopped()
    }
    fn measured_pool_bytes(&self) -> u64 {
        self.bank.cache_charged().max(self.context_bank.cache_charged())
    }
    fn take_ticket(&mut self, key: &Key, pinned: bool) -> Option<CaptureTicket> {
        self.bank_mut(key.op).cache_ticket(key, pinned, None)
    }
    fn remove_keys_drained(&mut self, keys: &[Key]) -> usize {
        if keys.is_empty() { return 0; }
        let target: std::collections::HashSet<Key> = keys.iter().copied().collect();
        let bank_removed = self.bank.count(|k| target.contains(k));
        if bank_removed > 0 {
            self.bank.cache_remove_drained(|k| target.contains(k));
        }
        let ctx_removed = self.context_bank.count(|k| target.contains(k));
        if ctx_removed > 0 {
            self.context_bank.cache_remove_drained(|k| target.contains(k));
        }
        let removed = bank_removed + ctx_removed;
        self.captured = self.captured.saturating_sub(removed);
        removed
    }
    fn record_width_warmed(&mut self, rows: usize, speculative: bool) {
        self.incomplete_bucket_widths.remove(&(rows, speculative));
        self.warmed_bucket_widths.insert((rows, speculative));
    }
    fn record_width_incomplete(&mut self, rows: usize, speculative: bool) {
        self.warmed_bucket_widths.remove(&(rows, speculative));
        self.incomplete_bucket_widths.insert((rows, speculative));
    }
    fn warmed_widths_snapshot(&self) -> Vec<(usize, bool)> {
        self.warmed_bucket_widths.iter().copied().collect()
    }
    fn rollback_warmed_width(&mut self, rows: usize, speculative: bool) -> usize {
        self.mark_bucket_width_incomplete(rows, speculative)
    }
}

fn prewarm_bucketed_store<S: BucketPrewarmStore>(
    store: &mut S,
    keys: &[Key],
    base_bytes: u64,
    mut capture_key: impl FnMut(&mut S, Key, CaptureTicket) -> Result<bool>,
) -> Result<usize> {
    let mut by_rows: std::collections::BTreeMap<usize, (Vec<Key>, Vec<Key>)> = std::collections::BTreeMap::new();
    let mut seen = std::collections::HashSet::new();
    for &key in keys {
        if !seen.insert(key) { continue; }
        let entry = by_rows.entry(key.rows).or_default();
        if key.op.speculative() { entry.1.push(key); } else { entry.0.push(key); }
    }
    for (plain, spec) in by_rows.values_mut() {
        plain.sort_by_key(bucketed_key_order);
        spec.sort_by_key(bucketed_key_order);
    }

    let rank = keys.first().map(|key| key.rank);
    let total_width_units: usize = by_rows.values()
        .map(|(plain, spec)| usize::from(!plain.is_empty()) + usize::from(!spec.is_empty()))
        .sum();
    let mut processed_width_units = 0usize;
    let mut base_budget_warned = false;
    let mut total_captured = 0usize;

    for (&rows, (plain_keys, spec_keys)) in &by_rows {
        let mut plain_ok = true;
        if !plain_keys.is_empty() {
            // Pinned bucket 1 (`rows == 1`, plain) stays intact even if measured pool
            // bytes exceed `base_bytes`; non-pinned widths stop before starting so
            // remaining widths remain runtime misses instead of overrunning `base_bytes`.
            if rows != 1 {
                let measured_bytes = store.measured_pool_bytes();
                if measured_bytes > base_bytes {
                    let skipped_widths = total_width_units.saturating_sub(processed_width_units);
                    tracing::warn!(
                        ?rank,
                        rows,
                        speculative = false,
                        measured_bytes,
                        base_bytes,
                        skipped_widths,
                        "Kimi bucketed prewarm measured graph pool exceeds base_bytes; \
                         stopping further widths so remaining widths stay runtime misses (pinned bucket 1 stays intact)"
                    );
                    base_budget_warned = true;
                    break;
                }
            }
            let (ok, added) = prewarm_width_unit(
                store, rows, false, plain_keys, &[], true, &mut capture_key,
            )?;
            processed_width_units += 1;
            plain_ok = ok;
            total_captured += added;
        }
        if !spec_keys.is_empty() {
            if !plain_ok {
                store.record_width_incomplete(rows, true);
                processed_width_units += 1;
                continue;
            }
            let measured_bytes = store.measured_pool_bytes();
            if measured_bytes > base_bytes {
                let skipped_widths = total_width_units.saturating_sub(processed_width_units);
                tracing::warn!(
                    ?rank,
                    rows,
                    speculative = true,
                    measured_bytes,
                    base_bytes,
                    skipped_widths,
                    "Kimi bucketed prewarm measured graph pool exceeds base_bytes; \
                     stopping further widths so remaining widths stay runtime misses (pinned bucket 1 stays intact)"
                );
                base_budget_warned = true;
                break;
            }
            let shared_ffn: Vec<Key> = plain_keys.iter().copied()
                .filter(|key| matches!(key.op, Op::Ffn(_))).collect();
            let (_, added) = prewarm_width_unit(
                store, rows, true, spec_keys, &shared_ffn, true, &mut capture_key,
            )?;
            processed_width_units += 1;
            total_captured += added;
        }
    }
    if !base_budget_warned && total_captured > 0 {
        let measured_bytes = store.measured_pool_bytes();
        if measured_bytes > base_bytes {
            tracing::warn!(
                ?rank,
                measured_bytes,
                base_bytes,
                skipped_widths = 0usize,
                "Kimi bucketed prewarm measured graph pool exceeds base_bytes after final width \
                 (pinned bucket 1 stays intact)"
            );
        }
    }

    // Final cross-width coverage audit: ensure admitting a later wider bucket never
    // evicted a key from an earlier warmed width, leaving it partially warmed.
    for (rows, speculative) in store.warmed_widths_snapshot() {
        let Some((plain_keys, spec_keys)) = by_rows.get(&rows) else { continue; };
        let required: Vec<Key> = if speculative {
            spec_keys.iter().copied()
                .chain(plain_keys.iter().copied().filter(|k| matches!(k.op, Op::Ffn(_))))
                .collect()
        } else {
            plain_keys.clone()
        };
        let still_complete = required.iter().all(|key| store.key_deferred(key) || store.key_cached(key));
        if !still_complete {
            let removed = store.rollback_warmed_width(rows, speculative);
            total_captured = total_captured.saturating_sub(removed);
            tracing::warn!(
                rows, speculative, rolled_back = removed,
                "Kimi bucketed prewarm width lost coverage during startup; rolled back and excluded from runtime capture"
            );
        }
    }

    Ok(total_captured)
}

fn prewarm_bucketed_explicit_verify_store<S: BucketPrewarmStore>(
    store: &mut S,
    rows: usize,
    keys: &[Key],
    mut capture_key: impl FnMut(&mut S, Key, CaptureTicket) -> Result<bool>,
) -> Result<usize> {
    ensure!(!keys.is_empty() && keys.iter().all(|key| key.rows == rows),
        "Kimi bucketed explicit verify keys must be non-empty at bucket width {rows}");
    ensure!(!store.width_is_incomplete(rows, true),
        "Kimi bucketed explicit verify width {rows} was marked incomplete during startup; \
         refusing partial capture or silent eager fallback");

    let mut ordered = Vec::with_capacity(keys.len());
    let mut seen = std::collections::HashSet::new();
    for &key in keys {
        if seen.insert(key) {
            ordered.push(key);
        }
    }
    ordered.sort_by_key(bucketed_key_order);

    if ordered.iter().all(|key| store.key_cached(key)) {
        store.record_width_warmed(rows, true);
        return Ok(ordered.len());
    }

    let (ok, _added) = prewarm_width_unit(store, rows, true, &ordered, &[], false, &mut capture_key)?;
    let resident = ordered.iter().filter(|key| store.key_cached(key)).count();
    let deferred_missing = ordered.iter().filter(|key| !store.key_cached(key) && store.key_deferred(key)).count();
    ensure!(
        ok && resident == ordered.len(),
        "Kimi bucketed explicit verify width {rows} could not admit complete graph set \
         ({resident}/{} resident, {deferred_missing} deferred under GRAPH_PREWARM=off); \
         rolled back partial captures to prevent silent eager fallback",
        ordered.len()
    );
    Ok(resident)
}

fn prewarm_width_unit<S: BucketPrewarmStore>(
    store: &mut S,
    rows: usize,
    speculative: bool,
    width_keys: &[Key],
    extra_required: &[Key],
    allow_defer: bool,
    capture_key: &mut impl FnMut(&mut S, Key, CaptureTicket) -> Result<bool>,
) -> Result<(bool, usize)> {
    let extra_ready = extra_required.iter()
        .all(|key| store.key_cached(key) || (allow_defer && store.key_deferred(key)));
    if !extra_ready {
        store.record_width_incomplete(rows, speculative);
        tracing::warn!(
            rows, speculative, required = width_keys.len(),
            "Kimi bucketed prewarm width missing shared FFN coverage; excluded from runtime capture"
        );
        return Ok((false, 0));
    }

    let uncached_required = width_keys.iter()
        .filter(|key| !store.key_cached(key) && !(allow_defer && store.key_deferred(key)))
        .count();
    if uncached_required > 0 && store.device_hard_stopped() {
        store.record_width_incomplete(rows, speculative);
        tracing::warn!(
            rows, speculative, required = uncached_required,
            "Kimi bucketed prewarm width skipped after device-wide hard stop; excluded from runtime capture"
        );
        return Ok((false, 0));
    }

    let mut newly_captured = Vec::new();
    let mut deferred = 0usize;
    let mut refused = false;
    let mut ticket_refused = false;
    for &key in width_keys {
        if store.key_cached(&key) { continue; }
        if store.key_deferred(&key) {
            if allow_defer {
                deferred += 1;
                continue;
            }
            refused = true;
            break;
        }
        let pinned = key.rows == 1;
        let Some(ticket) = store.take_ticket(&key, pinned) else {
            refused = true;
            ticket_refused = true;
            break;
        };
        match capture_key(store, key, ticket) {
            Ok(true) => newly_captured.push(key),
            Ok(false) => {
                refused = true;
                break;
            }
            Err(error) => {
                let removed = store.remove_keys_drained(&newly_captured);
                store.record_width_incomplete(rows, speculative);
                tracing::warn!(
                    rows, speculative, rolled_back = removed, required = width_keys.len(), %error,
                    "Kimi bucketed prewarm width errored during capture; rolled back partial captures and excluded width from runtime capture"
                );
                return Err(error);
            }
        }
    }

    let complete = !refused
        && width_keys.iter().chain(extra_required.iter())
            .all(|key| store.key_cached(key) || (allow_defer && store.key_deferred(key)));
    if !complete {
        let removed = store.remove_keys_drained(&newly_captured);
        store.record_width_incomplete(rows, speculative);
        tracing::warn!(
            rows, speculative, rolled_back = removed, required = width_keys.len(), ticket_refused,
            "Kimi bucketed prewarm width incomplete; rolled back partial captures and excluded width from runtime capture"
        );
        return Ok((false, 0));
    }

    if deferred == 0 {
        store.record_width_warmed(rows, speculative);
    }
    Ok((true, newly_captured.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // At the hard cap only a cold donor can admit the second rank-local FFN.
    #[test]
    fn interrupted_capture_preserves_donor_until_complete_retry() -> Result<()> {
        use crate::shared::{decode_graph::device::LaneCycles, memory::device::Device};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

        let [donor, receiver] = [0, 1].map(|layer| Key { lane: 0, rank: 0, rows: 8, op: Op::Ffn(layer) });
        let fixture = Fixture::build_for_tests()?;
        let counts = || -> Result<(usize, usize)> {
            let events = fixture.events()?;
            Ok((events.matches('G').count(), events.matches('g').count()))
        };
        let library = fixture.load()?;
        fixture.configure_capture_nodes(&library, 2)?;
        let stream = Stream::new(Device {
            library: &library,
            id: 0,
        })?;
        let mut bank = Graphs::new();
        let reserve = 4 * kimi_bootstrap(2, 0);
        bank.attach_for_test(-90710, 2, 0, reserve, false)?;
        let mut cycles = LaneCycles::register_policy(0, 1, |visit| bank.visit(visit))?;
        assert_eq!(bank.prewarm_explicit(&stream, &[donor], |_| Ok(()))?, 1);
        stream.drain()?;
        bank.bank.cache_measured(reserve);
        let original = bank.bank.get(&donor).unwrap().raw;
        let age = |bank: &mut Graphs<'_>, cycles: &mut LaneCycles<'_>| -> Result<()> {
            for _ in 0..2 {
                // SAFETY: this policy-only lane owns both banks and all prior
                // fixture launches have drained before either epoch is credited.
                unsafe {
                    cycles.begin(|visit| bank.visit(visit))?;
                }
                cycles.complete()?;
            }
            Ok(())
        };
        for status in [0, cuteafd_ffi::CUTEAFD_STATUS_INTERNAL_ERROR] {
            age(&mut bank, &mut cycles)?;
            let error = bank
                .prewarm_explicit(&stream, &[receiver], |_| {
                    // The second interruption also fails the native end operation.
                    fixture.configure_capture(&library, status)?;
                    anyhow::bail!("interrupted FFN receiver");
                })
                .unwrap_err();
            fixture.configure_capture(&library, 0)?;
            assert_eq!(error.root_cause().to_string(), "interrupted FFN receiver");
            assert_eq!(
                error.to_string().contains("ending failed Kimi capture"),
                status != 0
            );
            let snapshot = bank.bank.device_snapshot_for_test().unwrap();
            assert_eq!(snapshot.pending_capture, 0);
            assert_eq!((snapshot.charged, snapshot.live_bytes), (reserve, reserve));
            assert_eq!(snapshot.cycles[&Cycle::Other].donor_rekeys, 0);
            assert_eq!(bank.bank.get(&donor).unwrap().raw, original);
            assert!(!bank.cached(&receiver));
            assert_eq!(counts()?, (1, 0));
            assert!(!fixture.events()?.contains('U'));
            bank.graph(&stream, donor, false, false, false, || {
                anyhow::bail!("lost donor")
            })?;
            stream.drain()?;
        }
        age(&mut bank, &mut cycles)?;
        assert_eq!(bank.prewarm_explicit(&stream, &[receiver], |_| Ok(()))?, 1);
        assert!(!bank.cached(&donor));
        bank.graph(&stream, receiver, false, false, false, || {
            anyhow::bail!("lost receiver")
        })?;
        stream.drain()?;
        let snapshot = bank.bank.device_snapshot_for_test().unwrap();
        assert_eq!(snapshot.pending_capture, 0);
        assert_eq!((snapshot.charged, snapshot.live_bytes), (reserve, reserve));
        let counters = &snapshot.cycles[&Cycle::Other];
        assert_eq!((counters.donor_rekeys, counters.updates_hard), (1, 1));
        assert_eq!(fixture.events()?.matches('U').count(), 1);
        assert_eq!(bank.replays(), 3);
        bank.clear();
        // One instantiate, one transfer. The fixture frees the old invalidated
        // handle separately from its live successor.
        assert_eq!(counts()?, (1, 2));
        let settled = bank.bank.device_snapshot_for_test().unwrap();
        assert_eq!((settled.pending_capture, settled.native_pools.live_execs), (0, 0));
        Ok(())
    }

    #[test]
    fn no_kimi_key_can_commit_fewer_than_two_nodes() {
        assert!(!capture_worthwhile(0));
        assert!(!capture_worthwhile(1));
        assert!(capture_worthwhile(2));
        let source = include_str!("graphs.rs").split("#[cfg(test)]\nmod tests").next().unwrap();
        assert!(source.find("if !capture_worthwhile(nodes)").unwrap()
            < source.find("self.bank_mut(key.op).cache_commit").unwrap());
        assert!(!source.contains("Residual("));
        let device = include_str!("device.rs").split("\n#[cfg(test)]\nmod ").next().unwrap();
        let attention = device.split("    pub fn attention(&mut self").nth(1).unwrap()
            .split("    /// The recorded attention segment").next().unwrap();
        assert!(attention.find("residual_body(MixSite::Attention(layer)").unwrap()
            < attention.find("lane.attention_body(").unwrap());
        let ffn = device.split("    pub fn ffn(&mut self").nth(1).unwrap()
            .split("    fn ffn_body(").next().unwrap();
        assert!(ffn.contains("if lane.cfg.dense[layer] { lane.residual_body("));
        // The unfused routed path is gate/up -> Situ -> down, never one launch.
        let ffi = include_str!("../../../../cuteafd-ffi/src/families/kimi_k3.rs");
        let ffn = ffi.split("impl<'a> KimiFfn<'a>").nth(1).unwrap()
            .split("pub struct KimiKdaWeights").next().unwrap();
        assert!(ffn.contains("self.gate_up.launch("));
        assert!(ffn.contains("self.situ.launch("));
        assert!(ffn.contains("self.down.launch("));
    }

    #[test]
    fn every_observed_geometry_expands_to_reachable_keys_and_nothing_else() -> Result<()> {
        use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiPrewarmEntry;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let layout = KimiPrewarmLayout { core: KimiCoreFormat::K6, ranks: 1, layout: "trace".into(),
            reserve_base_bytes: vec![1], reserve_extra_bytes: 2 << 20,
            entries: vec![
                KimiPrewarmEntry { rows: 20, speculative: true, pin: true,
                    op: Some(KimiPrewarmOp::Attention), capture_bytes: vec![] },
                KimiPrewarmEntry { rows: 20, speculative: false, pin: false,
                    op: Some(KimiPrewarmOp::Ffn), capture_bytes: vec![] },
            ] };
        let inventory = inventory_for_ranks(&cfg, 1, 4096, 16, 8, 1, |_, _| true)?;
        let keys = prewarm_keys(&cfg, &inventory.keys, &layout, 16, 4096);
        assert!(!keys.is_empty());
        for entry in &layout.entries {
            assert!(keys.iter().any(|key| key.rows == entry.rows
                && key.op.speculative() == entry.speculative
                && geometry(key.op) == entry.op.unwrap()));
        }
        for key in keys {
            assert!(prewarm_selected(&layout, key, false));
            assert!(replay_allowed(key.op, true, false)?);
            assert!(!replay_allowed(key.op, true, true)?);
        }
        assert_eq!(prewarm_keys(&cfg, &inventory.keys, &layout, 16, 4096),
            prewarm_keys(&cfg, &inventory.keys, &layout, 2, 4096));
        Ok(())
    }

    #[test]
    fn context_and_generic_trace_entries_expand_only_their_class() -> Result<()> {
        use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiPrewarmEntry;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
        let templates = [Op::Context { layer, speculative: false },
            Op::Attention { layer, speculative: false },
            Op::Ffn(layer)].map(|op|
                Key { lane: 0, rank: 0, rows: 1, op });
        for kind in [KimiPrewarmOp::Context, KimiPrewarmOp::Ffn] {
            let layout = KimiPrewarmLayout { core: KimiCoreFormat::K6, ranks: 2, layout: "trace".into(),
                reserve_base_bytes: vec![1], reserve_extra_bytes: 2 << 20,
                entries: vec![KimiPrewarmEntry { rows: 4, speculative: false, pin: true,
                    op: Some(kind), capture_bytes: vec![] }] };
            let keys = prewarm_keys(&cfg, &templates, &layout, 16, 4096);
            assert_eq!(keys.len(), 1, "only the observed operation class expands");
            assert_eq!(geometry(keys[0].op), kind);
            assert_eq!(keys[0].rows, 4);
            assert!(replay_allowed(keys[0].op, true, false)?);
        }
        Ok(())
    }

    #[test]
    fn prewarm_base_keeps_pins_indivisible_then_takes_a_prefix() {
        use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiPrewarmEntry;
        let keys = [1, 2, 4].map(|rows| Key { lane: 0, rank: 0, rows, op: Op::Ffn(0) });
        let layout = KimiPrewarmLayout { core: KimiCoreFormat::K6, ranks: 1, layout: "base-test".into(),
            reserve_base_bytes: vec![20], reserve_extra_bytes: 2 << 20,
            entries: [1, 2, 4].map(|rows| KimiPrewarmEntry { rows, speculative: false,
                pin: rows == 1, op: Some(KimiPrewarmOp::Ffn), capture_bytes: vec![] }).into() };
        assert!(fit_prewarm(keys.to_vec(), &layout, &[9], &[10]).is_empty());
        assert_eq!(fit_prewarm(keys.to_vec(), &layout, &[10], &[10]), keys[..1]);
        assert_eq!(fit_prewarm(keys.to_vec(), &layout, &[20], &[10]), keys[..2]);
        assert_eq!(fit_prewarm(keys.to_vec(), &layout, &[30], &[10]), keys);
        assert!(fit_prewarm(keys.to_vec(), &layout, &[0], &[10]).is_empty());
    }

    #[test]
    fn prewarm_base_uses_measured_rank_costs_including_zero_and_unmeasured_fallback() {
        use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiPrewarmEntry;
        let keys = (0..2).flat_map(|rank| [1, 2, 4].map(|rows|
            Key { lane: 0, rank, rows, op: Op::Ffn(0) })).collect::<Vec<_>>();
        let mut layout = KimiPrewarmLayout { core: KimiCoreFormat::K6, ranks: 2, layout: "measured".into(),
            reserve_base_bytes: vec![5, 9], reserve_extra_bytes: 2 << 20,
            entries: [1, 2, 4].map(|rows| KimiPrewarmEntry { rows, speculative: false,
                pin: rows == 1, op: Some(KimiPrewarmOp::Ffn),
                capture_bytes: match rows {
                    1 => vec![Some(2), Some(7)],
                    2 => vec![Some(0), Some(1)],
                    _ => vec![Some(3), Some(1)],
                } }).into() };
        assert_eq!(fit_prewarm(keys.clone(), &layout, &[5, 9], &[100, 200]), keys);
        let prefix = keys.iter().copied().filter(|key| key.rows <= 2).collect::<Vec<_>>();
        assert_eq!(fit_prewarm(keys.clone(), &layout, &[2, 8], &[100, 200]), prefix);
        assert!(fit_prewarm(keys.clone(), &layout, &[5, 6], &[100, 200]).is_empty());
        layout.entries[2].capture_bytes = vec![Some(3), None];
        assert_eq!(fit_prewarm(keys.clone(), &layout, &[5, 208], &[100, 200]), keys);
        assert_eq!(fit_prewarm(keys, &layout, &[5, 207], &[100, 200]), prefix);
    }

    #[test]
    fn prewarm_base_deduplicates_overlapping_unmeasured_bootstrap_entries() {
        use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiPrewarmEntry;
        let keys = vec![Key { lane: 0, rank: 0, rows: 4, op: Op::Ffn(0) }];
        let layout = KimiPrewarmLayout { core: KimiCoreFormat::K6, ranks: 1, layout: "bootstrap".into(),
            reserve_base_bytes: vec![10], reserve_extra_bytes: 2 << 20,
            entries: [false, true].map(|speculative| KimiPrewarmEntry { rows: 4,
                speculative, pin: false, op: None, capture_bytes: vec![] }).into() };
        assert_eq!(fit_prewarm(keys.clone(), &layout, &[10], &[10]), keys);
    }

    #[test]
    fn the_controller_selects_capture_from_the_reserve_and_runs_eagerly_without_one() {
        use crate::shared::decode_graph::device::Miss;
        let hot = Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) };
        // Distinct synthetic devices: the controller is per physical device.
        let mut graphs = Graphs::new();
        graphs.attach_for_test(-901, 1, 0, 8 << 20, false).unwrap();
        assert!(matches!(graphs.bank.cache_miss(&hot, true, None), Miss::Capture(_)));
        // A ticket is a reservation, not residency.
        assert!(graphs.is_empty() && !graphs.cached(&hot));
        // Zero reserve means every miss runs eagerly.
        let mut eager = Graphs::new();
        eager.attach_for_test(-902, 1, 0, 0, false).unwrap();
        assert!(matches!(eager.bank.cache_miss(&hot, true, None), Miss::Eager));
        // No reserve at all also runs eagerly.
        let mut detached = Graphs::new();
        assert!(matches!(detached.bank.cache_miss(&hot, true, None), Miss::Eager));
        // One physical device has one reserve and basis.
        let mut same = Graphs::new();
        assert!(same.attach_for_test(-901, 1, 0, 8 << 20, false).is_ok());
        let mut other = Graphs::new();
        assert!(other.attach_for_test(-901, 1, 0, 16 << 20, false).is_err());
    }

    #[test]
    fn decode_graphs_off_empties_prewarm_and_runs_attention_ffn_context_eagerly() {
        use crate::shared::decode_graph::device::Miss;
        use cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_policies;
        use cuteafd_loader_placement::placement::graph_reserve::disabled;
        use cuteafd_loader_kimi_k3::{serving_capacity::kimi_prewarm::kimi_bootstrap, serving_capacity::kimi_prewarm::kimi_layout, serving_capacity::kimi_prewarm::KimiCoreFormat};
        // Keep synthetic device IDs strictly within -950..=-980 (independent of KimiCoreFormat discriminants)
        // so parallel graph tests never collide with -981..-997.
        let mut next_device = -950;
        for (core, ranks) in [(KimiCoreFormat::K6, 2), (KimiCoreFormat::McK8, 1), (KimiCoreFormat::McK8, 2)] {
            let policies = graph_reserve_policies(core, ranks, false).unwrap();
            assert_eq!(policies.len(), ranks);
            for (rank, policy) in policies.iter().enumerate() {
                assert_eq!(*policy, disabled(rank));
            }
            let bases: Vec<u64> = policies.iter().map(|p| p.base_bytes).collect();
            let bootstraps: Vec<u64> = (0..ranks).map(|rank| kimi_bootstrap(ranks, rank)).collect();
            let candidates = vec![
                Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) },
                Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: false } },
                Key { lane: 0, rank: 0, rows: 1, op: Op::Context { layer: 0, speculative: false } },
            ];
            assert!(fit_prewarm(candidates.clone(), kimi_layout(core, ranks), &bases, &bootstraps).is_empty());
            for rank in 0..ranks {
                let mut graphs = Graphs::new();
                let device = next_device;
                next_device -= 1;
                graphs.attach_for_test(device, ranks, rank, policies[rank].bytes, ranks == 2).unwrap();
                assert!(graphs.attached());
                for key in &candidates {
                    assert!(matches!(graphs.bank_mut(key.op).cache_miss(key, true, None), Miss::Eager));
                }
            }
        }
    }

    #[test]
    fn sealed_tp2_local_misses_capture_but_context_banks_and_layouts_stay_eager() {
        use crate::shared::decode_graph::device::{Miss, seal_cross_device_capture_on_this_thread};
        struct Unseal;
        impl Drop for Unseal {
            fn drop(&mut self) { seal_cross_device_capture_on_this_thread(false); }
        }
        let _unseal = Unseal;
        seal_cross_device_capture_on_this_thread(true);
        let mut local = Graphs::new();
        local.attach_for_test(-903, 2, 0, 32 << 20, false).unwrap();
        for op in [Op::Attention { layer: 0, speculative: false }, Op::Ffn(0)] {
            let key = Key { lane: 0, rank: 0, rows: 3, op };
            assert!(matches!(local.bank_mut(op).cache_miss(&key, true, None), Miss::Capture(_)));
        }
        let op = Op::Context { layer: 0, speculative: false };
        let key = Key { lane: 0, rank: 0, rows: 3, op };
        assert!(matches!(local.bank_mut(op).cache_miss(&key, true, None), Miss::Eager));
        let mut context = Graphs::new();
        context.attach_for_test(-904, 2, 0, 32 << 20, true).unwrap();
        let key = Key { op: Op::Ffn(0), ..key };
        assert!(matches!(context.bank_mut(key.op).cache_miss(&key, true, None), Miss::Eager));
        let mut visited = Vec::new();
        local.visit(&mut |device, name, spans, _| { visited.push((device, name.to_owned(), spans)); Ok(()) }).unwrap();
        assert_eq!(visited, [(-903, "kimi_k3.step".into(), false), (-903, "kimi_k3.context".into(), true)]);
    }

    #[test]
    fn context_decode_miss_enqueues_the_same_protocol_as_startup() {
        let source = include_str!("device.rs");
        let step = source.split("    fn context_step(").nth(1).unwrap()
            .split("    pub fn context_decode(").next().unwrap();
        assert!(!step.contains("self.graphs"));
        assert!(step.contains("crate::shared::peer_split::attention::context_decode("));
        assert!(step.contains("crate::shared::peer_split::attention::context_decode_live("));
        let decode = source.split("    pub fn context_decode(").nth(1).unwrap()
            .split("    pub fn context_attention(").next().unwrap();
        assert!(decode.contains("self.graph_step(rows, super::graphs::Op::Context { layer, speculative },\n                |lane| lane.context_step(layer, rows, speculative))"));
        assert!(decode.contains("self.graph_step(bucket, super::graphs::Op::Context { layer, speculative },\n            |lane| lane.context_step(layer, bucket, speculative))?;"));
        assert!(!decode.contains("cuda_graph_begin_capture"));

        // Bucketed Context-split admission must gate on `LiveDecodeAbiSymbol::CopyRows`
        // even when `self.core` is absent.
        let reqs = source.split("pub fn live_decode_requirements(").nth(1).unwrap()
            .split("pub fn projection_thresholds(").next().unwrap();
        let ctx_branch = reqs.split("if let Some(ctx) = context {").nth(1).unwrap()
            .split("if let Some(core) = &self.core").next().unwrap();
        assert!(ctx_branch.contains("LiveDecodeAbiSymbol::CopyRows"),
            "Context-split bucketed admission must gate on CopyRows ABI symbol");
    }

    #[test]
    fn context_whole_steps_match_admission_and_capture_each_native_row_bucket() -> Result<()> {
        use cuteafd_loader_placement::placement::LayerMode;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let inputs = super::super::admission::tests::inputs(&cfg);
        let mut placement = super::super::admission::admit(inputs)?.placement;
        for (kind, assignment) in cfg.attention.iter().zip(&mut placement.layers) {
            if *kind == KimiAttention::Mla { assignment.mode = LayerMode::ContextSplit; }
        }
        let decode = cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets::from_manifest(
            &serde_json::json!({"programs":[{"name":"dense_trellis_k6_trellis_mla_q_a_mcg",
                "geometry":{"bits":6,"decode_route_thresholds":[8,16,32,48]}}]}))?;
        for slots in [1, 4, 16] { for capacity in [64, 2752, 4096] { for verify in [0, 8, 64] {
            let set = inventory_with_context(&cfg, 1, capacity, slots, verify, 2, |_, _| true,
                |layer| cfg.attention[layer] == KimiAttention::Mla, Some(&decode))?;
            let unique = set.keys.iter().collect::<std::collections::HashSet<_>>();
            assert_eq!(unique.len(), set.keys.len());
            check_placement(&cfg, &placement, &set.keys)?;
            for rank in 0..2 {
                assert_eq!(set.inventory.ranks[rank].executables,
                    set.keys.iter().filter(|key| key.rank == rank).count() as u64);
            }
            let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
            assert!(unique.contains(&Key { lane: 0, rank: 0, rows: 16,
                op: Op::Context { layer, speculative: false } }));
            assert!(!set.keys.iter().any(|key| matches!(key.op,
                Op::Attention { layer, .. } if cfg.attention[layer] == KimiAttention::Mla)));
            for rank in 0..2 {
                let plain = set.keys.iter().filter(|key| key.rank == rank && matches!(key.op,
                    Op::Context { layer: captured, speculative: false, .. } if captured == layer)).count();
                assert_eq!(plain, 7);
                for rows in [8, 32, 48] {
                    assert!(!set.keys.iter().any(|key| key.rank == rank && key.rows == rows
                        && matches!(key.op, Op::Ffn(_)))
                        || verify_graph_rows(verify, 1, capacity).contains(&rows));
                }
            }
            assert!(!set.keys.iter().any(|key| key.rows > 64 && matches!(key.op, Op::Context { .. })));
            let missing = set.keys.iter().copied().filter(|key| !(key.rank == 1 && key.rows == 16
                && matches!(key.op, Op::Context { .. }))).collect::<Vec<_>>();
            assert!(check_placement(&cfg, &placement, &missing).is_err());
        }}}
        assert!(inventory_with_context(&cfg, 1, 64, 16, 0, 1, |_, _| true,
            |layer| cfg.attention[layer] == KimiAttention::Mla, Some(&decode)).is_err());
        Ok(())
    }

    #[test]
    fn mixed_dense_edges_preserve_existing_graph_count_and_trace_selected_variants() -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let manifest = |edges: &[usize]| serde_json::json!({"programs":[{
            "name":"dense_trellis_k6_trellis_mla_q_a_mcg",
            "geometry":{"bits":6,"decode_route_thresholds":edges}}]});
        let existing = DecodeBuckets::from_manifest(&manifest(&[8,16,32,48]))?;
        let mut mixed = manifest(&[8,16,32,48]);
        mixed["programs"].as_array_mut().unwrap().push(serde_json::json!({
            "name":"dense_trellis_k6_trellis_mla_gate_mcg_k8",
            "geometry":{"bits":8,"decode_route_thresholds":[8,32,48]}}));
        let union = DecodeBuckets::from_manifest(&mixed)?;
        let old = DecodeBuckets::from_manifest(&manifest(&[16,32,48]))?;
        let inventory = |decode: &DecodeBuckets| inventory_with_context(&cfg, 1, 2752, 16, 8, 2,
            |_, _| true, |layer| cfg.attention[layer] == KimiAttention::Mla, Some(decode));
        let before = inventory(&existing)?;
        let after = inventory(&union)?;
        assert_eq!(before.keys.len(), after.keys.len());
        let old_set = inventory(&old)?;
        let context_layers = cfg.attention.iter().filter(|&&kind| kind == KimiAttention::Mla).count();
        assert_eq!(after.keys.len() - old_set.keys.len(), context_layers * 2);
        let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
        let ordinary = Key { lane:0, rank:0, rows:8, op:Op::Context { layer, speculative:false } };
        let speculative = Key { op:Op::Context { layer, speculative:true }, ..ordinary };
        assert!(after.keys.contains(&ordinary) && after.keys.contains(&speculative));
        assert!(!old_set.keys.contains(&ordinary) && old_set.keys.contains(&speculative));
        let layout = kimi_layout(KimiCoreFormat::K6, 2);
        let warmed = prewarm_keys(&cfg, &after.keys, layout, 16, 2752);
        assert!(!warmed.contains(&ordinary));
        assert!(warmed.contains(&speculative));
        assert!(!pinned(KimiCoreFormat::K6, 2, ordinary));
        assert_eq!(union.graph_rows(8,16,64), (1..=64).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn context_startup_covers_every_c1_to_c16_mixed_verify_batch() -> Result<()> {
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        // One MLA layer is sufficient for the exhaustive row/slot geometry;
        // the full-family test checks every real layer and graph accounting.
        cfg.layers = 1;
        cfg.attention = vec![KimiAttention::Mla];
        let decode = cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets::from_manifest(
            &serde_json::json!({"programs":[{"name":"dense_trellis_k6_trellis_mla_q_a_mcg",
                "geometry":{"bits":6,"decode_route_thresholds":[8,16,32,48]}}]}))?;
        for slots in 1..=16 { for verify in 2..=64 {
            let set = inventory_with_context(&cfg, 1, 2752, slots, verify, 2, |_, _| true,
                |layer| cfg.attention[layer] == KimiAttention::Mla, Some(&decode))?;
            let declared = set.keys.iter().copied().collect::<std::collections::HashSet<_>>();
            for active in 1..=slots {
                for speculative in [false, true] {
                    // Independently enumerate the scheduler's flattened batch:
                    // each active request supplies an anchor and 0..verify-1 drafts.
                    let reachable = if speculative { active.max(2)..=(active * verify).min(64) }
                        else { active..=active };
                    for rows in reachable {
                        let bucket = decode.dispatch_rows(rows, speculative)?;
                        for rank in 0..2 {
                            for layer in (0..cfg.layers).filter(|&layer| cfg.attention[layer] == KimiAttention::Mla) {
                                assert!(declared.contains(&Key { lane: 0, rank, rows: bucket,
                                    op: Op::Context { layer, speculative } }),
                                    "missing Context graph: slots={slots} verify={verify} active={active} rows={rows}");
                            }
                        }
                    }
                }
            }
            for rank in 0..2 {
                assert_eq!(set.inventory.ranks[rank].executables,
                    set.keys.iter().filter(|key| key.rank == rank).count() as u64);
            }
        }}
        Ok(())
    }

    #[test]
    fn single_owner_keys_have_no_shadow_rank_or_standalone_residual() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for capacity in [64, 2752, 4096] {
            let set = inventory_for_ranks(&cfg, 2, capacity, 16, 8, 1, |rank, _| rank == 0)?;
            assert_eq!(set.inventory.ranks.len(), 1);
            assert!(set.keys.iter().all(|key| key.rank == 0));
            assert_eq!(set.inventory.ranks[0].executables, set.keys.len() as u64);
            let unique = set.keys.iter().collect::<std::collections::HashSet<_>>();
            assert_eq!(unique.len(), set.keys.len());
            let pair = inventory(&cfg, 2, capacity, 16, 8, |_, _| true)?;
            assert_eq!(pair.keys.len(), 2 * set.keys.len());
        }
        assert!(inventory_for_ranks(&cfg, 1, 64, 16, 8, 0, |_, _| true).is_err());
        Ok(())
    }

    #[test]
    fn owned_keys_match_shared_admission_and_reject_wrong_residency() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let mut inputs = super::super::admission::tests::inputs(&cfg);
        let provisional = owned_inventory(&cfg, inputs.lanes, inputs.rows, inputs.state_slots, inputs.verify_rows)?;
        inputs.startup.extend((0..2).map(|rank| demand(&provisional.inventory, rank)));
        let admitted = super::super::admission::admit(inputs)?;
        let inventory = admitted.graph_set.as_ref().expect("winning owner graph inventory");
        check_placement(&cfg, &admitted.placement, &inventory.keys)?;
        let mut wrong = inventory.keys.clone();
        let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
        let key = wrong.iter_mut().find(|key| matches!(key.op,
            Op::Attention { layer: captured, .. } if captured == layer)).unwrap();
        key.rank = 1 - key.rank;
        assert!(check_placement(&cfg, &admitted.placement, &wrong).is_err());
        let missing = inventory.keys.iter().copied().filter(|key| !matches!(key.op,
            Op::Attention { layer: captured, .. } if captured == layer)).collect::<Vec<_>>();
        assert!(check_placement(&cfg, &admitted.placement, &missing).is_err());
        Ok(())
    }

    #[test]
    fn startup_inventory_is_exact_and_partition_sensitive() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let admitted = inventory(&cfg, 2, 4096, 16, 0, |rank, layer|
            cfg.attention[layer] == KimiAttention::Kda || rank == (layer % 2))?;
        let unique = admitted.keys.iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(unique.len(), admitted.keys.len());
        for rank in 0..2 {
            assert_eq!(admitted.inventory.ranks[rank].executables,
                admitted.keys.iter().filter(|key| key.rank == rank).count() as u64);
            assert!(admitted.inventory.bytes(rank) > 0);
            let reserve = demand(&admitted.inventory, rank);
            assert_eq!(reserve.group, RESERVE);
            assert_eq!(reserve.basis, cuteafd_core::memory_layout::Basis::Estimated);
            assert_eq!(reserve.bytes, admitted.inventory.bytes(rank));
        }
        let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Kda).unwrap();
        assert!(unique.contains(&Key { lane: 1, rank: 1, rows: 16,
            op: Op::Attention { layer, speculative: false } }));
        let small = inventory(&cfg, 1, 4096, 4, 0, |_, _| true)?;
        assert_eq!(small.keys, inventory(&cfg, 1, 4096, 16, 0, |_, _| true)?.keys);
        for (lanes, rows, slots) in [(0, 1, 1), (1, 0, 1), (1, 4097, 1), (1, 1, 0), (1, 1, 161)] {
            assert!(inventory(&cfg, lanes, rows, slots, 0, |_, _| true).is_err());
        }
        // Verify widths add exact rows and speculative single-sequence attention only.
        let verify = inventory(&cfg, 1, 4096, 4, 8, |_, _| true)?;
        let unique = verify.keys.iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(unique.len(), verify.keys.len());
        for rows in 2..=8 {
            assert!(unique.contains(&Key { lane: 0, rank: 0, rows, op: Op::Ffn(0) }));
            assert!(unique.contains(&Key { lane: 0, rank: 1, rows, op: Op::Attention { layer, speculative: true } }));
        }
        assert!(!verify.keys.iter().any(|key| key.rows > 8 && matches!(key.op, Op::Attention { speculative: true, .. })));
        for rank in 0..2 {
            assert_eq!(verify.inventory.ranks[rank].executables,
                verify.keys.iter().filter(|key| key.rank == rank).count() as u64);
        }
        assert!(verify.keys.len() > small.keys.len());
        Ok(())
    }

    #[test]
    fn bucketed_prewarm_keys_cover_zero_waste_ladder_and_speculative_verify() {
        use crate::shared::decode_graph::{
            effective_zero_waste_row_buckets, zero_waste_row_bucket, zero_waste_row_buckets,
        };
        let templates = [
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: false } },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Context { layer: 3, speculative: false } },
        ];
        // Plain decode only (no drafter): 7 buckets x 3 ops = 21 keys, zero speculative.
        let buckets_64 = zero_waste_row_buckets(64);
        let plain = bucketed_prewarm_keys(&templates, buckets_64, false, 4096, 64);
        assert_eq!(plain.len(), 7 * 3);
        assert!(plain.iter().all(|k| !k.op.speculative()));
        for &b in buckets_64 {
            assert!(plain.contains(&Key { lane: 0, rank: 0, rows: b, op: Op::Ffn(0) }));
            assert!(plain.contains(&Key { lane: 0, rank: 0, rows: b, op: Op::Attention { layer: 0, speculative: false } }));
            assert!(plain.contains(&Key { lane: 0, rank: 0, rows: b, op: Op::Context { layer: 3, speculative: false } }));
        }
        // Keys are ordered in ascending numeric bucket order (1, 4, 8, 16, ...), never string order.
        let plain_rows: Vec<usize> = plain.iter().map(|k| k.rows).collect();
        assert!(plain_rows.windows(2).all(|w| w[0] <= w[1]), "non-monotonic bucket order: {plain_rows:?}");
        // With speculation: adds speculative=true for Attention & Context on buckets >= 2 (6 buckets x 2 = +12).
        let spec = bucketed_prewarm_keys(&templates, buckets_64, true, 4096, 64);
        assert_eq!(spec.len(), 7 * 3 + 6 * 2);
        assert!(!spec.contains(&Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: true } }));
        assert!(!spec.contains(&Key { lane: 0, rank: 0, rows: 1, op: Op::Context { layer: 3, speculative: true } }));
        for &b in &buckets_64[1..] {
            assert!(spec.contains(&Key { lane: 0, rank: 0, rows: b, op: Op::Attention { layer: 0, speculative: true } }));
            assert!(spec.contains(&Key { lane: 0, rank: 0, rows: b, op: Op::Context { layer: 3, speculative: true } }));
        }
        // Wide 128 ladder extends with 96 and 128; capacity clamp deduplicates clamped rungs.
        let buckets_128 = zero_waste_row_buckets(128);
        let wide = bucketed_prewarm_keys(&templates, buckets_128, true, 4096, 128);
        assert_eq!(wide.len(), 9 * 3 + 8 * 2);
        let clamped = bucketed_prewarm_keys(&templates, buckets_128, false, 16, 128);
        assert!(clamped.iter().all(|k| k.rows <= 16));
        assert_eq!(clamped.len(), 4 * 3);

        // Non-rung decode_cap (e.g. decode_cap = 80, unit >= 80): runtime clamps 65..=80 -> 80,
        // so the effective ladder AND bucketed_prewarm_keys MUST include width 80.
        for (decode_cap, unit) in [(80usize, 80usize), (80, 4096), (24, 64), (100, 128)] {
            let active = decode_cap.min(unit);
            let effective = effective_zero_waste_row_buckets(active);
            assert!(effective.contains(&active), "effective ladder missing clamped cap {active}: {effective:?}");
            let warmed_effective = bucketed_prewarm_keys(&templates, &effective, true, unit, decode_cap);
            let warmed_raw = bucketed_prewarm_keys(&templates, zero_waste_row_buckets(active), true, unit, decode_cap);
            assert_eq!(warmed_effective, warmed_raw);
            for rows in 1..=active {
                let bucket = zero_waste_row_bucket(rows, active);
                assert!(warmed_effective.contains(&Key { lane: 0, rank: 0, rows: bucket, op: Op::Ffn(0) }),
                    "missing FFN key for rows={rows} -> bucket={bucket} (decode_cap={decode_cap}, unit={unit})");
                assert!(warmed_effective.contains(&Key {
                    lane: 0, rank: 0, rows: bucket, op: Op::Attention { layer: 0, speculative: false }
                }));
                if rows >= 2 {
                    assert!(warmed_effective.contains(&Key {
                        lane: 0, rank: 0, rows: bucket, op: Op::Attention { layer: 0, speculative: true }
                    }));
                }
            }
        }
    }

    struct TestBucketStore {
        bank: GraphBank<Key, ()>,
        context_bank: GraphBank<Key, ()>,
        warmed: std::collections::BTreeSet<(usize, bool)>,
        incomplete: std::collections::BTreeSet<(usize, bool)>,
        spans_devices: bool,
    }

    impl TestBucketStore {
        fn new(device: i32, reserve: u64, bootstrap: u64, context: bool) -> Self {
            let mut bank = GraphBank::with_family("kimi_k3");
            let mut context_bank = GraphBank::with_family("kimi_k3");
            let step_site = Site {
                name: "kimi_k3.step", cycle: Cycle::Other, preference: Preference::Adaptive,
                bootstrap, basis: Basis::Bytes,
                spans_devices: super::super::graph_spanning::spans("kimi_k3.step", context),
            };
            let ctx_site = Site {
                name: "kimi_k3.context", cycle: Cycle::Other, preference: Preference::Adaptive,
                bootstrap, basis: Basis::Bytes,
                spans_devices: super::super::graph_spanning::spans("kimi_k3.context", context),
            };
            bank.attach_device_for_test(device, reserve, step_site).unwrap();
            context_bank.attach_device_for_test(device, reserve, ctx_site).unwrap();
            Self {
                bank, context_bank,
                warmed: std::collections::BTreeSet::new(),
                incomplete: std::collections::BTreeSet::new(),
                spans_devices: context,
            }
        }
        fn bank_mut(&mut self, op: Op) -> &mut GraphBank<Key, ()> {
            if matches!(op, Op::Context { .. }) { &mut self.context_bank } else { &mut self.bank }
        }
        fn commit(&mut self, key: Key, ticket: CaptureTicket) {
            let spans = matches!(key.op, Op::Context { .. }) || self.spans_devices;
            self.bank_mut(key.op).cache_commit(key, (), ticket, 2, 1, spans);
        }
        fn width_incomplete(&self, rows: usize, step_speculative: bool) -> bool {
            self.incomplete.contains(&(rows, step_speculative))
                || self.incomplete.contains(&(rows, false))
        }
    }

    impl BucketPrewarmStore for TestBucketStore {
        fn key_cached(&self, key: &Key) -> bool {
            if matches!(key.op, Op::Context { .. }) {
                self.context_bank.get(key).is_some()
            } else {
                self.bank.get(key).is_some()
            }
        }
        fn key_deferred(&self, key: &Key) -> bool {
            let name = if matches!(key.op, Op::Context { .. }) { "kimi_k3.context" } else { "kimi_k3.step" };
            let spans = super::super::graph_spanning::spans(name, self.spans_devices);
            crate::shared::decode_graph::sites::defers(spans)
        }
        fn width_is_incomplete(&self, rows: usize, speculative: bool) -> bool {
            self.width_incomplete(rows, speculative)
        }
        fn device_hard_stopped(&self) -> bool {
            self.bank.cache_hard_stopped() || self.context_bank.cache_hard_stopped()
        }
        fn measured_pool_bytes(&self) -> u64 {
            self.bank.cache_charged().max(self.context_bank.cache_charged())
        }
        fn take_ticket(&mut self, key: &Key, pinned: bool) -> Option<CaptureTicket> {
            self.bank_mut(key.op).cache_ticket(key, pinned, None)
        }
        fn remove_keys_drained(&mut self, keys: &[Key]) -> usize {
            let target: std::collections::HashSet<Key> = keys.iter().copied().collect();
            let a = self.bank.count(|k| target.contains(k));
            if a > 0 { self.bank.cache_remove_drained(|k| target.contains(k)); }
            let b = self.context_bank.count(|k| target.contains(k));
            if b > 0 { self.context_bank.cache_remove_drained(|k| target.contains(k)); }
            a + b
        }
        fn record_width_warmed(&mut self, rows: usize, speculative: bool) {
            self.incomplete.remove(&(rows, speculative));
            self.warmed.insert((rows, speculative));
        }
        fn record_width_incomplete(&mut self, rows: usize, speculative: bool) {
            self.warmed.remove(&(rows, speculative));
            self.incomplete.insert((rows, speculative));
        }
        fn warmed_widths_snapshot(&self) -> Vec<(usize, bool)> {
            self.warmed.iter().copied().collect()
        }
        fn rollback_warmed_width(&mut self, rows: usize, speculative: bool) -> usize {
            let matches = |k: &Key| k.rows == rows && if speculative { k.op.speculative() } else { true };
            let a = self.bank.count(matches);
            if a > 0 { self.bank.cache_remove_drained(matches); }
            let b = self.context_bank.count(matches);
            if b > 0 { self.context_bank.cache_remove_drained(matches); }
            self.warmed.remove(&(rows, speculative));
            self.incomplete.insert((rows, speculative));
            if !speculative {
                self.warmed.remove(&(rows, true));
                self.incomplete.insert((rows, true));
            }
            a + b
        }
    }

    #[test]
    fn bucketed_prewarm_rolls_back_partial_width_refusal_and_marks_width_incomplete() -> Result<()> {
        let templates = [
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(1) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: false } },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 1, speculative: false } },
        ];
        // Each plain width needs 4 keys; each speculative width needs 2 keys.
        let keys = bucketed_prewarm_keys(&templates, &[1, 4, 8], true, 64, 64);

        // Case 1: reserve fits 6 keys (10 bytes each -> 60 bytes):
        // width 1 plain (4 keys) fits completely; width 4 plain needs 4 keys, hits refusal after 2,
        // so width 4 MUST roll back completely (zero keys at rows=4 remain cached) and both (4, false)
        // and (4, true) plus (8, false)/(8, true) are marked incomplete.
        let mut store = TestBucketStore::new(-981, 60, 10, false);
        let captured = prewarm_bucketed_store(&mut store, &keys, 60, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!(captured, 4, "only complete width 1 remains captured");
        assert!(store.warmed.contains(&(1, false)));
        assert!(!store.warmed.contains(&(4, false)) && !store.warmed.contains(&(4, true)));
        for width in [(4, false), (4, true), (8, false), (8, true)] {
            assert!(store.incomplete.contains(&width), "expected incomplete width {width:?}");
        }
        assert_eq!(store.bank.count(|k| k.rows == 1), 4);
        assert_eq!(store.bank.count(|k| k.rows == 4), 0, "partial width 4 must be completely rolled back");
        assert_eq!(store.bank.count(|k| k.rows == 8), 0);
        assert!(store.width_incomplete(4, false));
        assert!(store.width_incomplete(4, true));
        assert!(!store.width_incomplete(1, false));

        // Case 2: reserve fits 9 keys (90 bytes):
        // width 1 plain (4) + width 4 plain (4) = 8 keys fit; width 4 spec needs 2 keys -> refuses on 2nd
        // -> rolls back width 4 spec ONLY while preserving plain width 4 completely!
        let mut store2 = TestBucketStore::new(-982, 90, 10, false);
        let captured2 = prewarm_bucketed_store(&mut store2, &keys, 90, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!(captured2, 8);
        assert!(store2.warmed.contains(&(1, false)) && store2.warmed.contains(&(4, false)));
        assert!(!store2.warmed.contains(&(4, true)));
        assert!(store2.incomplete.contains(&(4, true)));
        assert!(!store2.incomplete.contains(&(4, false)));
        assert_eq!(store2.bank.count(|k| k.rows == 4 && !k.op.speculative()), 4);
        assert_eq!(store2.bank.count(|k| k.rows == 4 && k.op.speculative()), 0);
        assert!(!store2.width_incomplete(4, false));
        assert!(store2.width_incomplete(4, true));

        // Case 3: GRAPH_PREWARM=off defers rank-local keys without falsely marking them incomplete.
        let _off = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
        let _startup = crate::shared::decode_graph::sites::startup(true);
        let mut store3 = TestBucketStore::new(-983, 1000, 10, false);
        let captured3 = prewarm_bucketed_store(&mut store3, &keys, 1000, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!(captured3, 0);
        assert!(store3.incomplete.is_empty(), "GRAPH_PREWARM=off deferral must not mark widths incomplete");
        assert!(store3.warmed.is_empty());
        Ok(())
    }

    #[test]
    fn single_width_ticket_refusal_does_not_skip_later_fitting_widths() -> Result<()> {
        let templates = [
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(1) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: false } },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 1, speculative: false } },
        ];
        let keys = bucketed_prewarm_keys(&templates, &[1, 4, 8], true, 64, 64);

        // Plenty of reserve (not hard-stopped), but one key at width 4 is in per-key OOM backoff
        // so `GraphBank::cache_ticket` returns `None` for that key alone. Width 4 must roll back
        // completely while width 8 (same key count, fits easily) MUST still be evaluated & admitted.
        let mut store = TestBucketStore::new(-985, 500, 10, false);
        let backed_off = Key { lane: 0, rank: 0, rows: 4, op: Op::Attention { layer: 0, speculative: false } };
        let ticket = store.take_ticket(&backed_off, false).expect("initial ticket");
        let oom_err = anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "synthetic OOM backoff".into(),
            status: cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED,
            detail: String::new(),
        });
        store.bank_mut(backed_off.op).cache_ticket_failed(ticket, &oom_err);
        assert!(!store.device_hard_stopped(), "per-key OOM backoff is not a device-wide hard stop");

        let captured = prewarm_bucketed_store(&mut store, &keys, 500, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?;
        // Width 1 plain (4) + width 8 plain (4) + width 8 spec (2) = 10 keys admitted;
        // width 4 plain & spec rolled back to 0 keys.
        assert_eq!(captured, 10, "width 8 must be admitted despite width 4 ticket refusal");
        assert!(store.warmed.contains(&(1, false)));
        assert!(store.warmed.contains(&(8, false)) && store.warmed.contains(&(8, true)));
        assert!(store.incomplete.contains(&(4, false)) && store.incomplete.contains(&(4, true)));
        assert_eq!(store.bank.count(|k| k.rows == 4), 0, "width 4 partial captures must roll back");
        assert_eq!(store.bank.count(|k| k.rows == 8), 6, "width 8 plain+spec must be completely cached");

        // Explicit device-wide hard stop (zero reserve) skips cleanly with zero captures.
        let mut stopped = TestBucketStore::new(-986, 0, 10, false);
        assert!(stopped.device_hard_stopped());
        let mut capture_calls = 0usize;
        let captured_stopped = prewarm_bucketed_store(&mut stopped, &keys, 0, |s, key, ticket| {
            capture_calls += 1;
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!((captured_stopped, capture_calls), (0, 0));
        for width in [(1, false), (4, false), (4, true), (8, false), (8, true)] {
            assert!(stopped.incomplete.contains(&width), "hard-stopped width {width:?} must be incomplete");
        }
        Ok(())
    }

    #[test]
    fn bucketed_explicit_verify_warmup_rejects_incomplete_and_skips_warmed_without_partial_graphs() -> Result<()> {
        let templates = [
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(1) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: false } },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 1, speculative: false } },
        ];
        let verify_keys_for = |rows: usize| vec![
            Key { lane: 0, rank: 0, rows, op: Op::Ffn(0) },
            Key { lane: 0, rank: 0, rows, op: Op::Ffn(1) },
            Key { lane: 0, rank: 0, rows, op: Op::Attention { layer: 0, speculative: true } },
            Key { lane: 0, rank: 0, rows, op: Op::Attention { layer: 1, speculative: true } },
        ];

        // (a) Startup fits width 1 (4) + width 4 plain (4) = 8, rolls back width 4 spec (needs 2, reserve=90).
        // Explicit verify warmup on incomplete width 4 MUST fail closed without recreating partial graphs!
        let startup_keys = bucketed_prewarm_keys(&templates, &[1, 4], true, 64, 64);
        let mut store = TestBucketStore::new(-987, 90, 10, false);
        assert_eq!(prewarm_bucketed_store(&mut store, &startup_keys, 90, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?, 8);
        assert!(store.width_is_incomplete(4, true) && !store.width_is_incomplete(4, false));
        let mut explicit_captures = 0usize;
        let err = prewarm_bucketed_explicit_verify_store(&mut store, 4, &verify_keys_for(4), |s, key, ticket| {
            explicit_captures += 1;
            s.commit(key, ticket);
            Ok(true)
        }).unwrap_err().to_string();
        assert!(err.contains("incomplete"), "{err}");
        assert_eq!(explicit_captures, 0, "incomplete width must never capture partial graphs");
        assert_eq!(store.bank.count(|k| k.rows == 4 && k.op.speculative()), 0);
        assert_eq!(store.bank.count(|k| k.rows == 4 && !k.op.speculative()), 4, "plain width 4 stays intact");

        // Plain-incomplete width (both plain and spec rolled back): explicit verify also rejects cleanly.
        let mut plain_incomplete = TestBucketStore::new(-988, 60, 10, false);
        assert_eq!(prewarm_bucketed_store(&mut plain_incomplete, &startup_keys, 60, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?, 4);
        assert!(plain_incomplete.width_is_incomplete(4, false));
        let mut plain_inc_captures = 0usize;
        assert!(prewarm_bucketed_explicit_verify_store(&mut plain_incomplete, 4, &verify_keys_for(4), |s, key, ticket| {
            plain_inc_captures += 1;
            s.commit(key, ticket);
            Ok(true)
        }).is_err());
        assert_eq!(plain_inc_captures, 0);
        assert_eq!(plain_incomplete.bank.count(|k| k.rows == 4), 0);

        // (b) Already-warmed bucket width skips cleanly with zero new captures and returns cached count.
        let mut warmed = TestBucketStore::new(-989, 200, 10, false);
        assert_eq!(prewarm_bucketed_store(&mut warmed, &startup_keys, 200, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?, 10);
        let mut rewarm_captures = 0usize;
        let ready = prewarm_bucketed_explicit_verify_store(&mut warmed, 4, &verify_keys_for(4), |s, key, ticket| {
            rewarm_captures += 1;
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!(rewarm_captures, 0, "already-warmed bucket must skip capture cleanly");
        assert_eq!(ready, 4, "returns full resident verify executable count");

        // (c) Startup warmed plain only (`include_speculative = false`):
        // - With enough reserve, explicit verify admits the complete speculative width atomically.
        // - With tight reserve, explicit verify rolls back partial spec keys, preserves plain FFN, and errors.
        let plain_only = bucketed_prewarm_keys(&templates, &[1, 4], false, 64, 64);
        let mut admit_ok = TestBucketStore::new(-990, 200, 10, false);
        assert_eq!(prewarm_bucketed_store(&mut admit_ok, &plain_only, 200, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?, 8);
        let mut new_caps = 0usize;
        let admitted = prewarm_bucketed_explicit_verify_store(&mut admit_ok, 4, &verify_keys_for(4), |s, key, ticket| {
            new_caps += 1;
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!(new_caps, 2, "only the two uncached speculative attention keys capture");
        assert_eq!(admitted, 4);
        assert!(admit_ok.warmed.contains(&(4, true)) && !admit_ok.width_is_incomplete(4, true));

        let mut admit_fail = TestBucketStore::new(-991, 90, 10, false);
        assert_eq!(prewarm_bucketed_store(&mut admit_fail, &plain_only, 90, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?, 8);
        assert!(prewarm_bucketed_explicit_verify_store(&mut admit_fail, 4, &verify_keys_for(4), |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        }).is_err(), "partial refusal must fail closed instead of allowing silent eager fallback");
        assert!(admit_fail.width_is_incomplete(4, true) && !admit_fail.width_is_incomplete(4, false));
        assert_eq!(admit_fail.bank.count(|k| k.rows == 4 && k.op.speculative()), 0, "partial spec keys rolled back");
        assert_eq!(admit_fail.bank.count(|k| k.rows == 4 && !k.op.speculative()), 4, "plain width 4 preserved");
        Ok(())
    }

    #[test]
    fn incomplete_bucket_width_runs_eagerly_without_runtime_capture_attempt() -> Result<()> {
        use crate::shared::memory::device::Device;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;
        let mut graphs = Graphs::new();
        graphs.attach_for_test(-984, 1, 0, 8 << 20, false)?;

        // Marking plain width 4 incomplete excludes both plain and verify steps at rows=4.
        graphs.mark_bucket_width_incomplete(4, false);
        assert!(graphs.bucket_width_incomplete(4, false));
        assert!(graphs.bucket_width_incomplete(4, true));
        assert!(!graphs.bucket_width_incomplete(1, false));

        // Marking speculative-only width 8 incomplete excludes verify steps (`speculative = true`)
        // at rows=8 (including shared `Op::Ffn`) while leaving plain decode (`speculative = false`) enabled.
        graphs.mark_bucket_width_incomplete(8, true);
        assert!(graphs.bucket_width_incomplete(8, true));
        assert!(!graphs.bucket_width_incomplete(8, false));

        let key4 = Key { lane: 0, rank: 0, rows: 4, op: Op::Ffn(0) };
        let mut eager_calls = 0usize;
        graphs.graph(&stream, key4, false, true, false, || {
            eager_calls += 1;
            Ok(())
        })?;
        assert_eq!(eager_calls, 1, "incomplete plain width must execute body eagerly");
        assert!(graphs.is_empty() && !graphs.cached(&key4), "incomplete width must never capture at runtime");

        // Finding #4 (lazy capture case, e.g. GRAPH_PREWARM=off where FFN was deferred while
        // speculative Context rolled back): verify step (`step_speculative = true`) on uncached
        // `Op::Ffn(0)` at rows=8 MUST bypass lazy capture even with `allow_capture = true`!
        let ffn8 = Key { lane: 0, rank: 0, rows: 8, op: Op::Ffn(0) };
        let mut verify_eager = 0usize;
        graphs.graph(&stream, ffn8, true, true, false, || {
            verify_eager += 1;
            Ok(())
        })?;
        assert_eq!(verify_eager, 1, "speculative-only rollback must run verify FFN eagerly");
        assert!(!graphs.cached(&ffn8), "verify step must NOT lazily capture FFN on an incomplete verify width");

        // Plain decode (`step_speculative = false`) at the same width=8 IS allowed to capture/replay:
        // attempt capture on the fake fixture (whose 1-node capture hits the >=2 node guard), proving
        // plain decode entered the capture path instead of bypassing it.
        let plain_err = graphs.graph(&stream, ffn8, false, true, false, || Ok(()))
            .unwrap_err().to_string();
        assert!(plain_err.contains("expected at least two"),
            "plain decode at rows=8 must still attempt graph capture: {plain_err}");

        // Finding #4 (resident replay case): commit a resident `Op::Ffn(0)` executable at rows=8
        // (as when plain decode width 8 is warmed while speculative verify width 8 was rolled back).
        let ticket = graphs.bank.cache_ticket(&ffn8, false, None).expect("ticket for resident FFN");
        // SAFETY: CPU lifetime fixture creates a synthetic graph exec handle on device 0.
        let raw = unsafe {
            library.cuda_graph_begin_capture(stream.raw)?;
            library.cuda_graph_end_capture_for_test(stream.raw)?
        };
        let owner = unsafe { GraphOwner::new(&library, 0, raw, ())? };
        graphs.bank.cache_commit(ffn8, owner, ticket, 2, 1, false);
        graphs.captured += 1;
        assert!(graphs.cached(&ffn8));

        // Verify step (`step_speculative = true`) MUST bypass the cached FFN executable and run eagerly!
        let replays_before = graphs.replays();
        let mut verify_bypass = 0usize;
        graphs.graph(&stream, ffn8, true, true, false, || {
            verify_bypass += 1;
            Ok(())
        })?;
        assert_eq!(verify_bypass, 1, "verify step must bypass resident FFN replay when (8, true) is incomplete");
        assert_eq!(graphs.replays(), replays_before, "verify step must not launch cached FFN graph");

        // Plain decode (`step_speculative = false`) at the exact same width=8 STILL replays the cached FFN!
        let mut plain_eager = 0usize;
        graphs.graph(&stream, ffn8, false, true, false, || {
            plain_eager += 1;
            Ok(())
        })?;
        assert_eq!(plain_eager, 0, "plain decode must replay resident FFN graph without running eager body");
        assert_eq!(graphs.replays(), replays_before + 1, "plain decode must replay the intact shared FFN cache");

        // Explicit GRAPH_PREWARM=off end-to-end scenario: FFN is deferred at startup while a
        // speculative Context prewarm fails and marks `(8, true)` incomplete; at runtime, the
        // verify step skips lazy FFN capture while plain decode still attempts lazy FFN capture.
        let _off = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
        let mut off_graphs = Graphs::new();
        off_graphs.attach_for_test(-992, 2, 0, 8 << 20, false)?;
        {
            let _startup = crate::shared::decode_graph::sites::startup(true);
            let ctx_keys = [
                Key { lane: 0, rank: 0, rows: 8, op: Op::Ffn(0) },
                Key { lane: 0, rank: 0, rows: 8, op: Op::Context { layer: 1, speculative: false } },
                Key { lane: 0, rank: 0, rows: 8, op: Op::Context { layer: 1, speculative: true } },
            ];
            let captured = prewarm_bucketed_store(&mut off_graphs, &ctx_keys, 8 << 20, |store, key, ticket| {
                if matches!(key.op, Op::Context { speculative: true, .. }) {
                    // Simulate refusal of speculative Context key during startup.
                    let _ = ticket;
                    return Ok(false);
                }
                // SAFETY: CPU lifetime fixture creates a synthetic graph exec handle on device 0.
                let raw = unsafe {
                    library.cuda_graph_begin_capture(stream.raw)?;
                    library.cuda_graph_end_capture_for_test(stream.raw)?
                };
                let owner = unsafe { GraphOwner::new(&library, 0, raw, ())? };
                store.bank_mut(key.op).cache_commit(key, owner, ticket, 2, 1, true);
                store.captured += 1;
                Ok(true)
            })?;
            assert_eq!(captured, 1, "only plain Context captured; FFN deferred, spec Context refused");
            assert!(off_graphs.bucket_width_incomplete(8, true));
            assert!(!off_graphs.bucket_width_incomplete(8, false));
            assert!(!off_graphs.cached(&ffn8));
        }
        // Now at runtime (startup guard dropped, GRAPH_PREWARM=off still active):
        let mut off_verify_eager = 0usize;
        off_graphs.graph(&stream, ffn8, true, true, false, || {
            off_verify_eager += 1;
            Ok(())
        })?;
        assert_eq!(off_verify_eager, 1, "GRAPH_PREWARM=off verify step must skip lazy FFN capture");
        assert!(!off_graphs.cached(&ffn8));
        let off_plain_err = off_graphs.graph(&stream, ffn8, false, true, false, || Ok(()))
            .unwrap_err().to_string();
        assert!(off_plain_err.contains("expected at least two"),
            "GRAPH_PREWARM=off plain decode must still lazily capture FFN: {off_plain_err}");
        Ok(())
    }

    #[test]
    fn bucketed_prewarm_rolls_back_newly_captured_keys_on_capture_error() -> Result<()> {
        let ffn0 = Key { lane: 0, rank: 0, rows: 8, op: Op::Ffn(0) };
        let ffn1 = Key { lane: 0, rank: 0, rows: 8, op: Op::Ffn(1) };
        let attn0_spec = Key { lane: 0, rank: 0, rows: 8, op: Op::Attention { layer: 0, speculative: true } };
        let attn1_spec = Key { lane: 0, rank: 0, rows: 8, op: Op::Attention { layer: 1, speculative: true } };

        // 1. Explicit verify: shared FFN(0) captures first, then Attention(0, spec) errors.
        //    Shared FFN(0) MUST be rolled back (must not survive an Err!) and (8, true) marked incomplete.
        let mut verify_store = TestBucketStore::new(-993, 200, 10, false);
        let verify_keys = [ffn0, attn0_spec];
        let err = prewarm_bucketed_explicit_verify_store(&mut verify_store, 8, &verify_keys, |s, key, ticket| {
            if key == ffn0 {
                s.commit(key, ticket);
                return Ok(true);
            }
            let _ = ticket;
            anyhow::bail!("injected verify capture failure")
        }).unwrap_err().to_string();
        assert!(err.contains("injected verify capture failure"), "{err}");
        assert!(!verify_store.key_cached(&ffn0), "earlier shared FFN capture must roll back on Err");
        assert!(!verify_store.key_cached(&attn0_spec));
        assert_eq!(verify_store.bank.count(|k| k.rows == 8), 0);
        assert!(verify_store.width_is_incomplete(8, true));

        // 2. Explicit verify with pre-existing plain FFN(0): only newly captured Attention(0, spec)
        //    rolls back on Attention(1, spec) error, leaving pre-existing plain FFN(0) intact.
        let mut mixed_store = TestBucketStore::new(-994, 200, 10, false);
        let plain_keys = [ffn0];
        assert_eq!(prewarm_bucketed_store(&mut mixed_store, &plain_keys, 200, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?, 1);
        assert!(mixed_store.key_cached(&ffn0));
        let err = prewarm_bucketed_explicit_verify_store(&mut mixed_store, 8, &[ffn0, attn0_spec, attn1_spec], |s, key, ticket| {
            if key == attn0_spec {
                s.commit(key, ticket);
                return Ok(true);
            }
            let _ = ticket;
            anyhow::bail!("injected second spec capture error")
        }).unwrap_err().to_string();
        assert!(err.contains("injected second spec capture error"), "{err}");
        assert!(mixed_store.key_cached(&ffn0), "pre-existing plain FFN must stay intact");
        assert!(!mixed_store.key_cached(&attn0_spec), "newly captured spec key must roll back on Err");
        assert!(mixed_store.width_is_incomplete(8, true) && !mixed_store.width_is_incomplete(8, false));

        // 3. Startup prewarm: FFN(0) captures, then FFN(1) errors -> FFN(0) rolls back & width marked incomplete.
        let mut startup_store = TestBucketStore::new(-995, 200, 10, false);
        let err = prewarm_bucketed_store(&mut startup_store, &[ffn0, ffn1], 200, |s, key, ticket| {
            if key == ffn0 {
                s.commit(key, ticket);
                return Ok(true);
            }
            let _ = ticket;
            anyhow::bail!("injected startup capture error")
        }).unwrap_err().to_string();
        assert!(err.contains("injected startup capture error"), "{err}");
        assert!(!startup_store.key_cached(&ffn0), "startup partial capture must roll back on Err");
        assert_eq!(startup_store.bank.count(|k| k.rows == 8), 0);
        assert!(startup_store.width_is_incomplete(8, false) && startup_store.width_is_incomplete(8, true));
        Ok(())
    }

    #[test]
    fn explicit_verify_under_graph_prewarm_off_requires_all_keys_resident_and_rolls_back() -> Result<()> {
        let ffn0 = Key { lane: 0, rank: 0, rows: 8, op: Op::Ffn(0) };
        let attn0_spec = Key { lane: 0, rank: 0, rows: 8, op: Op::Attention { layer: 0, speculative: true } };
        let ctx1_plain = Key { lane: 0, rank: 0, rows: 8, op: Op::Context { layer: 1, speculative: false } };
        let ctx1_spec = Key { lane: 0, rank: 0, rows: 8, op: Op::Context { layer: 1, speculative: true } };

        // 1. GRAPH_PREWARM=off + sites::startup(true): rank-local FFN/Attention are deferred while
        //    spanning Context keys are resident from startup prewarm. Startup deferral succeeds,
        //    but explicit verify MUST fail closed (never Ok(1) or Ok(0) with missing local graphs!).
        let _off = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
        let _startup = crate::shared::decode_graph::sites::startup(true);
        let mut store = TestBucketStore::new(-996, 200, 10, false);
        let startup_keys = [ffn0, ctx1_plain, attn0_spec, ctx1_spec];
        let startup_captured = prewarm_bucketed_store(&mut store, &startup_keys, 200, |s, key, ticket| {
            s.commit(key, ticket);
            Ok(true)
        })?;
        assert_eq!(startup_captured, 2, "startup prewarm captures spanning Context keys and defers local keys");
        assert!(store.key_cached(&ctx1_plain) && store.key_cached(&ctx1_spec));
        assert!(!store.key_cached(&ffn0) && !store.key_cached(&attn0_spec));
        assert!(store.incomplete.is_empty(), "startup deferral must not mark widths incomplete");

        let verify_keys = [ffn0, attn0_spec, ctx1_spec];
        let mut explicit_calls = 0usize;
        let err = prewarm_bucketed_explicit_verify_store(&mut store, 8, &verify_keys, |s, key, ticket| {
            explicit_calls += 1;
            s.commit(key, ticket);
            Ok(true)
        }).unwrap_err().to_string();
        assert!(err.contains("resident") && err.contains("deferred"), "{err}");
        assert_eq!(explicit_calls, 0);
        assert!(store.width_is_incomplete(8, true));
        assert!(!store.key_cached(&ffn0) && !store.key_cached(&attn0_spec));

        // 2. If an earlier key IS newly captured before encountering a deferred key in explicit verify,
        //    the newly captured key MUST be rolled back before returning Err.
        struct PartialDeferStore {
            inner: TestBucketStore,
            deferred_key: Key,
        }
        impl BucketPrewarmStore for PartialDeferStore {
            fn key_cached(&self, key: &Key) -> bool { self.inner.key_cached(key) }
            fn key_deferred(&self, key: &Key) -> bool { *key == self.deferred_key }
            fn width_is_incomplete(&self, rows: usize, speculative: bool) -> bool {
                self.inner.width_is_incomplete(rows, speculative)
            }
            fn device_hard_stopped(&self) -> bool { self.inner.device_hard_stopped() }
            fn measured_pool_bytes(&self) -> u64 { self.inner.measured_pool_bytes() }
            fn take_ticket(&mut self, key: &Key, pinned: bool) -> Option<CaptureTicket> {
                if *key == self.deferred_key { return None; }
                self.inner.take_ticket(key, pinned)
            }
            fn remove_keys_drained(&mut self, keys: &[Key]) -> usize { self.inner.remove_keys_drained(keys) }
            fn record_width_warmed(&mut self, rows: usize, speculative: bool) {
                self.inner.record_width_warmed(rows, speculative)
            }
            fn record_width_incomplete(&mut self, rows: usize, speculative: bool) {
                self.inner.record_width_incomplete(rows, speculative)
            }
            fn warmed_widths_snapshot(&self) -> Vec<(usize, bool)> { self.inner.warmed_widths_snapshot() }
            fn rollback_warmed_width(&mut self, rows: usize, speculative: bool) -> usize {
                self.inner.rollback_warmed_width(rows, speculative)
            }
        }
        // Use a spans_devices=true store so `ffn0` takes a real ticket and captures first,
        // while `PartialDeferStore` marks `attn0_spec` as deferred.
        let mut partial = PartialDeferStore {
            inner: TestBucketStore::new(-997, 200, 10, true),
            deferred_key: attn0_spec,
        };
        // Pre-seed resident Context key as well.
        let ctx_ticket = partial.inner.take_ticket(&ctx1_spec, false).expect("context ticket");
        partial.inner.commit(ctx1_spec, ctx_ticket);
        assert!(partial.key_cached(&ctx1_spec));

        let mut captured_during_verify = Vec::new();
        let err = prewarm_bucketed_explicit_verify_store(&mut partial, 8, &[ffn0, attn0_spec, ctx1_spec], |s, key, ticket| {
            captured_during_verify.push(key);
            s.inner.commit(key, ticket);
            Ok(true)
        }).unwrap_err().to_string();
        assert!(err.contains("resident") && err.contains("deferred"), "{err}");
        assert_eq!(captured_during_verify, vec![ffn0], "ffn0 captured before hitting deferred attn0_spec");
        assert!(!partial.key_cached(&ffn0), "newly captured ffn0 must be rolled back on deferred-key refusal");
        assert!(partial.key_cached(&ctx1_spec), "pre-existing resident Context key stays untouched by local rollback");
        assert!(partial.width_is_incomplete(8, true));
        Ok(())
    }

    #[test]
    fn bucketed_prewarm_fit_retains_full_ladder_for_admitted_reserves_and_respects_tight_base() -> Result<()> {
        use cuteafd_loader_placement::placement::graph_reserve::resolve_with_extra;
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets;
        use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::{kimi_bootstrap, kimi_default, KimiCoreFormat};

        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let decode_ctx = cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets::from_manifest(
            &serde_json::json!({"programs":[{"name":"dense_trellis_k6_trellis_mla_q_a_mcg",
                "geometry":{"bits":6,"decode_route_thresholds":[8,16,32,48]}}]}))?;

        // (a) Standard admitted reserves for k3-max (K6, 2x), k31-max (McK8, 2x), k3-min (K6, 1x),
        //     k31-min (McK8, 1x), and bf16 (2x) retain 100% of the bucketed prewarm ladder across
        //     both 64-row and 128-row decode capacities (0 dropped keys, 0 steady captures).
        for (label, core, ranks, use_context) in [
            ("k3-max", KimiCoreFormat::K6, 2usize, true),
            ("k31-max", KimiCoreFormat::McK8, 2, true),
            ("k3-min", KimiCoreFormat::K6, 1, false),
            ("k31-min", KimiCoreFormat::McK8, 1, false),
            ("bf16-2x", KimiCoreFormat::Bf16, 2, true),
        ] {
            let set = if use_context {
                inventory_with_context(
                    &cfg, 1, 2752, 16, 8, ranks,
                    |_, _| true,
                    |layer| cfg.attention[layer] == KimiAttention::Mla,
                    Some(&decode_ctx),
                )?
            } else {
                inventory_for_ranks(&cfg, 1, 2752, 16, 8, ranks, |_, _| true)?
            };
            let bases: Vec<u64> = (0..ranks).map(|rank| {
                let (base, extra) = kimi_default(core, ranks, rank);
                resolve_with_extra(None, None, None, rank, false, base, extra).unwrap().base_bytes
            }).collect();
            let bootstraps: Vec<u64> = (0..ranks).map(|rank| kimi_bootstrap(ranks, rank)).collect();

            for decode_rows in [64usize, 128] {
                let buckets = effective_zero_waste_row_buckets(decode_rows);
                let keys = bucketed_prewarm_keys(&set.keys, &buckets, true, 2752, decode_rows);
                assert!(!keys.is_empty(), "{label} decode_rows={decode_rows}");
                let fitted = fit_bucketed_prewarm(keys.clone(), &bases, &bootstraps);
                assert_eq!(
                    fitted, keys,
                    "{label} decode_rows={decode_rows}: standard admitted reserve must retain 100% of bucketed ladder"
                );
                for rank in 0..ranks {
                    let count = fitted.iter().filter(|k| k.rank == rank).count() as u64;
                    assert!(
                        count * bootstraps[rank] <= bases[rank],
                        "{label} decode_rows={decode_rows} rank={rank}: fitted estimate exceeds base_bytes"
                    );
                }
            }
        }

        // (b) Artificially tight `base_bytes` budgets are strictly respected (never exceeding base_bytes),
        //     keep bucket 1 pinned & indivisible, preserve complete atomic `(rows, speculative)` width
        //     prefixes, and stay symmetric across TP2 ranks.
        let mut templates = Vec::new();
        for rank in 0..2 {
            templates.push(Key { lane: 0, rank, rows: 1, op: Op::Ffn(0) });
            templates.push(Key { lane: 0, rank, rows: 1, op: Op::Attention { layer: 0, speculative: false } });
            templates.push(Key { lane: 0, rank, rows: 1, op: Op::Context { layer: 1, speculative: false } });
        }
        let buckets = &[1usize, 4, 8, 16];
        let full = bucketed_prewarm_keys(&templates, buckets, true, 64, 64);
        // Per rank per width:
        //   (1, false): 3 keys (Ffn(0), Attn(0), Ctx(1)) -> cost 30 at bootstrap=10
        //   (4, false): 3 keys -> cumulative 60
        //   (4, true):  2 keys (Attn(0), Ctx(1)) -> cumulative 80
        //   (8, false): 3 keys -> cumulative 110
        //   (8, true):  2 keys -> cumulative 130
        //   (16, false): 3 keys -> cumulative 160
        //   (16, true): 2 keys -> cumulative 180
        let boot = [10u64, 10u64];

        // Zero or below pinned bucket 1 -> empty (pinned bucket 1 is indivisible).
        assert!(fit_bucketed_prewarm(full.clone(), &[0, 0], &boot).is_empty());
        assert!(fit_bucketed_prewarm(full.clone(), &[29, 200], &boot).is_empty());
        assert!(fit_bucketed_prewarm(full.clone(), &[200, 29], &boot).is_empty());

        let widths_of = |keys: &[Key]| -> Vec<(usize, bool)> {
            let mut w: Vec<(usize, bool)> = keys.iter().map(|k| (k.rows, k.op.speculative())).collect();
            w.sort_unstable();
            w.dedup();
            w
        };
        let check_invariants = |fitted: &[Key], bases: &[u64]| {
            for rank in 0..2 {
                let rank_keys = fitted.iter().filter(|k| k.rank == rank).count() as u64;
                assert!(rank_keys * boot[rank] <= bases[rank], "rank {rank} exceeded base_bytes");
            }
            // Symmetric across ranks and atomic per `(rows, speculative)` width.
            for &(rows, spec) in &widths_of(fitted) {
                let expected: Vec<Key> = full.iter().copied()
                    .filter(|k| k.rows == rows && k.op.speculative() == spec).collect();
                let actual: Vec<Key> = fitted.iter().copied()
                    .filter(|k| k.rows == rows && k.op.speculative() == spec).collect();
                assert_eq!(actual, expected, "width ({rows}, {spec}) must be complete");
                if spec {
                    assert!(
                        fitted.iter().any(|k| k.rows == rows && !k.op.speculative()),
                        "speculative width ({rows}, true) must not be admitted without ({rows}, false)"
                    );
                }
            }
        };

        // Exact bucket 1 only (30 bytes/rank).
        let b1 = fit_bucketed_prewarm(full.clone(), &[30, 30], &boot);
        assert_eq!(widths_of(&b1), vec![(1, false)]);
        check_invariants(&b1, &[30, 30]);

        // Fits (1, false) + (4, false) = 60, but not (4, true) = 80 (even with asymmetric rank 0 generous).
        let b4_plain = fit_bucketed_prewarm(full.clone(), &[500, 79], &boot);
        assert_eq!(widths_of(&b4_plain), vec![(1, false), (4, false)]);
        check_invariants(&b4_plain, &[500, 79]);

        // Fits (1, false) + (4, false) + (4, true) = 80, stops before (8, false) = 110.
        let b4_full = fit_bucketed_prewarm(full.clone(), &[109, 80], &boot);
        assert_eq!(widths_of(&b4_full), vec![(1, false), (4, false), (4, true)]);
        check_invariants(&b4_full, &[109, 80]);

        // Generous budget retains all widths.
        let all = fit_bucketed_prewarm(full.clone(), &[180, 180], &boot);
        assert_eq!(all, full);
        check_invariants(&all, &[180, 180]);

        Ok(())
    }

    fn capture_tracing_warnings<T>(f: impl FnOnce() -> T) -> (T, String) {
        use std::io::Write;
        use std::sync::{Arc, Mutex};
        #[derive(Clone)]
        struct Capture(Arc<Mutex<Vec<u8>>>);
        impl Write for Capture {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let buf = Arc::new(Mutex::new(Vec::new()));
        let writer = Capture(buf.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .without_time()
            .with_writer(move || writer.clone())
            .finish();
        let out = cuteafd_core::test_tracing::with_default(subscriber, f);
        let log = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        (out, log)
    }

    #[test]
    fn fit_bucketed_prewarm_warns_and_disables_on_rank_budget_length_mismatch() {
        let keys = vec![Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) }];
        let (fitted, log) = capture_tracing_warnings(|| {
            fit_bucketed_prewarm(keys.clone(), &[100], &[10, 10])
        });
        assert!(fitted.is_empty());
        assert!(
            log.contains("Kimi bucketed prewarm rank/budget length mismatch; disabling bucketed prewarm")
                && log.contains("bases=1")
                && log.contains("bootstraps=2"),
            "expected length-mismatch warning, got: {log:?}"
        );

        let (fitted2, log2) = capture_tracing_warnings(|| {
            fit_bucketed_prewarm(keys, &[100, 100], &[10])
        });
        assert!(fitted2.is_empty());
        assert!(log2.contains("bases=2") && log2.contains("bootstraps=1"), "got: {log2:?}");
    }

    #[test]
    fn bucketed_prewarm_measured_pool_guard_stops_further_widths_above_base_bytes() -> Result<()> {
        let templates = [
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(0) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Ffn(1) },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 0, speculative: false } },
            Key { lane: 0, rank: 0, rows: 1, op: Op::Attention { layer: 1, speculative: false } },
        ];
        // Width units in order: (1, false) [4], (4, false) [4], (4, true) [2], (8, false) [4], (8, true) [2].
        let keys = bucketed_prewarm_keys(&templates, &[1, 4, 8], true, 64, 64);

        // Case 1: Bucket 1 fits (4 * 15 = 60 <= 100); width (4, false) pushes measured pool to 120 > 100.
        // Remaining widths (4, true), (8, false), (8, true) MUST NOT be captured and MUST remain runtime
        // misses (not marked incomplete), with a warning logging measured_bytes and base_bytes.
        let mut store1 = TestBucketStore::new(-9981, 10_000, 10, false);
        let mut seen1 = Vec::new();
        let (res1, log1) = capture_tracing_warnings(|| {
            prewarm_bucketed_store(&mut store1, &keys, 100, |s, key, ticket| {
                seen1.push(key);
                s.commit(key, ticket);
                s.bank.cache_measured(15);
                Ok(true)
            })
        });
        assert_eq!(res1?, 8, "only (1, false) and (4, false) should capture before stopping");
        assert_eq!(store1.measured_pool_bytes(), 120);
        assert!(store1.warmed.contains(&(1, false)) && store1.warmed.contains(&(4, false)));
        assert!(!store1.warmed.contains(&(4, true)) && !store1.warmed.contains(&(8, false)));
        assert!(store1.incomplete.is_empty(), "base_bytes-skipped widths must stay runtime misses, not incomplete");
        assert!(seen1.iter().all(|k| k.rows <= 4 && !k.op.speculative()));
        assert_eq!(store1.bank.count(|k| k.rows == 4 && k.op.speculative()), 0);
        assert_eq!(store1.bank.count(|k| k.rows == 8), 0);
        assert!(
            log1.contains("measured_bytes=120")
                && log1.contains("base_bytes=100")
                && log1.contains("skipped_widths=3"),
            "expected measured_bytes/base_bytes warning, got: {log1:?}"
        );

        // Case 2: Pinned bucket 1 itself pushes measured pool to 60 > 50 (base_bytes).
        // Pinned bucket 1 MUST remain completely intact & warmed, while every non-pinned width stops
        // and stays a runtime miss.
        let mut store2 = TestBucketStore::new(-9982, 10_000, 10, false);
        let mut seen2 = Vec::new();
        let (res2, log2) = capture_tracing_warnings(|| {
            prewarm_bucketed_store(&mut store2, &keys, 50, |s, key, ticket| {
                seen2.push(key);
                s.commit(key, ticket);
                s.bank.cache_measured(15);
                Ok(true)
            })
        });
        assert_eq!(res2?, 4, "pinned bucket 1 must stay intact even when exceeding base_bytes");
        assert_eq!(store2.measured_pool_bytes(), 60);
        assert_eq!(store2.bank.count(|k| k.rows == 1), 4);
        assert_eq!(store2.bank.count(|k| k.rows > 1), 0);
        assert!(store2.warmed.contains(&(1, false)) && store2.warmed.len() == 1);
        assert!(store2.incomplete.is_empty(), "skipped widths must stay runtime misses");
        assert!(seen2.iter().all(|k| k.rows == 1));
        assert!(
            log2.contains("measured_bytes=60")
                && log2.contains("base_bytes=50")
                && log2.contains("skipped_widths=4"),
            "expected measured_bytes/base_bytes warning, got: {log2:?}"
        );

        // Case 3: Exact equality `measured_bytes == base_bytes` (100 == 100 after (4, true)) does NOT
        // stop early; (8, false) then pushes to 140 > 100 and stops before (8, true).
        let mut store3 = TestBucketStore::new(-9983, 10_000, 10, false);
        let (res3, log3) = capture_tracing_warnings(|| {
            prewarm_bucketed_store(&mut store3, &keys, 100, |s, key, ticket| {
                s.commit(key, ticket);
                s.bank.cache_measured(10);
                Ok(true)
            })
        });
        assert_eq!(res3?, 14, "(1, false) + (4, false) + (4, true) + (8, false) = 14 keys");
        assert_eq!(store3.measured_pool_bytes(), 140);
        assert!(store3.warmed.contains(&(4, true)) && store3.warmed.contains(&(8, false)));
        assert!(!store3.warmed.contains(&(8, true)));
        assert!(store3.incomplete.is_empty());
        assert_eq!(store3.bank.count(|k| k.rows == 8 && k.op.speculative()), 0);
        assert!(
            log3.contains("measured_bytes=140")
                && log3.contains("base_bytes=100")
                && log3.contains("skipped_widths=1"),
            "expected warning before (8, true), got: {log3:?}"
        );

        // Case 4: Pinned-only keys exceeding base_bytes still stay intact and emit a warning (never silent).
        let pinned_only = bucketed_prewarm_keys(&templates, &[1], false, 64, 64);
        let mut store4 = TestBucketStore::new(-9984, 10_000, 10, false);
        let (res4, log4) = capture_tracing_warnings(|| {
            prewarm_bucketed_store(&mut store4, &pinned_only, 50, |s, key, ticket| {
                s.commit(key, ticket);
                s.bank.cache_measured(15);
                Ok(true)
            })
        });
        assert_eq!(res4?, 4);
        assert!(store4.warmed.contains(&(1, false)) && store4.incomplete.is_empty());
        assert!(
            log4.contains("measured_bytes=60")
                && log4.contains("base_bytes=50")
                && log4.contains("skipped_widths=0"),
            "expected final-width warning, got: {log4:?}"
        );

        // Case 5: Measured pool stays within base_bytes across all widths -> full prewarm, zero warning.
        let mut store5 = TestBucketStore::new(-9985, 10_000, 10, false);
        let (res5, log5) = capture_tracing_warnings(|| {
            prewarm_bucketed_store(&mut store5, &keys, 200, |s, key, ticket| {
                s.commit(key, ticket);
                s.bank.cache_measured(10);
                Ok(true)
            })
        });
        assert_eq!(res5?, 16);
        assert_eq!(store5.measured_pool_bytes(), 160);
        assert_eq!(store5.warmed.len(), 5);
        assert!(store5.incomplete.is_empty());
        assert!(log5.is_empty(), "expected no warning within base_bytes, got: {log5:?}");

        Ok(())
    }
}
