//! Opt-in diagnostic physical-memory observer emitting ordered JSONL records at
//! completed cycle (and optional isolated single-capture) boundaries.
//!
//! When no observer is attached to a `DeviceCache`, normal graph capture policy,
//! synchronization, and telemetry are completely untouched.

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::io::{BufWriter, Write};
use std::path::Path;

use super::device::{Counters, Cycle};

pub(crate) const OBSERVER_SCHEMA: &str = "cuteafd.graph_census_observer/1";

/// Exact physical memory and memory-ledger sample at one settled boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct PhysicalSample {
    pub free: u64,
    pub total: u64,
    pub tracked: u64,
    pub rounding: u64,
    pub unclaimed: u64,
    pub untracked: u64,
}

impl PhysicalSample {
    pub fn from_raw(free: u64, total: u64, tracked: u64, rounding: u64, unclaimed: u64) -> Self {
        let untracked = total
            .saturating_sub(free)
            .saturating_sub(tracked)
            .saturating_sub(rounding)
            .saturating_sub(unclaimed);
        Self { free, total, tracked, rounding, unclaimed, untracked }
    }
}

/// Attribution contract for single-capture delta measurements.
/// Never attributes a multi-capture aggregate growth to any single capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CaptureDeltaAttribution {
    NoCapturesSettled,
    IsolatedSingleCapture,
    MultiCaptureAggregateRefused,
}

/// Metadata for one settled graph capture owner within an observation interval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct SettledCaptureInfo {
    pub owner_id: u64,
    pub bank_id: u64,
    pub key_id: u64,
    pub site: String,
    pub key_shape: String,
    pub native_nodes: Option<u64>,
    pub parallel_width: usize,
    pub spans_devices: bool,
    pub native_topology_id: Option<String>,
    pub native_signature_len: Option<usize>,
    pub estimate_bytes: u64,
    /// Proportional share assigned by `DeviceCache::settle_captures`.
    /// When `settled_count > 1`, this is an accounting distribution share, NOT an
    /// isolated single-capture physical measurement.
    pub distributed_share_bytes: u64,
}

/// Stable SHA-256 topology digest of a native graph signature (`Vec<u64>`).
pub(crate) fn native_topology_id(signature: Option<&[u64]>) -> Option<String> {
    let words = signature.filter(|words| !words.is_empty())?;
    let mut hasher = Sha256::new();
    for &word in words {
        hasher.update(word.to_le_bytes());
    }
    Some(format!("{:x}", hasher.finalize()))
}

/// Cumulative or per-step graph cache counters aggregated across cycles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct CountersSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub captures: u64,
    pub segments_launched: u64,
    pub eager_runs: u64,
    pub evictions: u64,
    pub physical_floor_skips: u64,
    pub eager_vampire: u64,
    pub hot_guard_skips: u64,
    pub updates_soft: u64,
    pub updates_hard: u64,
    pub donor_rekeys: u64,
    pub update_failures: u64,
    pub no_cold_donor_soft: u64,
    pub no_cold_donor_hard: u64,
    pub eager_projected_hard_stop: u64,
    pub eager_soft_room: u64,
    pub eager_hard_stop: u64,
    pub eager_sealed: u64,
    pub eager_preference: u64,
    pub eager_other: u64,
}

impl CountersSnapshot {
    pub fn from_cycles(cycles: &HashMap<Cycle, Counters>) -> Self {
        let mut out = Self::default();
        for c in cycles.values() {
            out.hits = out.hits.saturating_add(c.hits);
            out.misses = out.misses.saturating_add(c.misses);
            out.captures = out.captures.saturating_add(c.captures);
            out.segments_launched = out.segments_launched.saturating_add(c.segments_launched);
            out.eager_runs = out.eager_runs.saturating_add(c.eager_runs);
            out.evictions = out.evictions.saturating_add(c.evictions);
            out.physical_floor_skips = out.physical_floor_skips.saturating_add(c.physical_floor_skips);
            out.eager_vampire = out.eager_vampire.saturating_add(c.eager_vampire);
            out.hot_guard_skips = out.hot_guard_skips.saturating_add(c.hot_guard_skips);
            out.updates_soft = out.updates_soft.saturating_add(c.updates_soft);
            out.updates_hard = out.updates_hard.saturating_add(c.updates_hard);
            out.donor_rekeys = out.donor_rekeys.saturating_add(c.donor_rekeys);
            out.update_failures = out.update_failures.saturating_add(c.update_failures);
            out.no_cold_donor_soft = out.no_cold_donor_soft.saturating_add(c.no_cold_donor_soft);
            out.no_cold_donor_hard = out.no_cold_donor_hard.saturating_add(c.no_cold_donor_hard);
            out.eager_projected_hard_stop = out.eager_projected_hard_stop.saturating_add(c.eager_projected_hard_stop);
            out.eager_soft_room = out.eager_soft_room.saturating_add(c.eager_soft_room);
            out.eager_hard_stop = out.eager_hard_stop.saturating_add(c.eager_hard_stop);
            out.eager_sealed = out.eager_sealed.saturating_add(c.eager_sealed);
            out.eager_preference = out.eager_preference.saturating_add(c.eager_preference);
            out.eager_other = out.eager_other.saturating_add(c.eager_other);
        }
        out
    }

    pub fn delta_since(&self, before: &Self) -> Self {
        Self {
            hits: self.hits.saturating_sub(before.hits),
            misses: self.misses.saturating_sub(before.misses),
            captures: self.captures.saturating_sub(before.captures),
            segments_launched: self.segments_launched.saturating_sub(before.segments_launched),
            eager_runs: self.eager_runs.saturating_sub(before.eager_runs),
            evictions: self.evictions.saturating_sub(before.evictions),
            physical_floor_skips: self.physical_floor_skips.saturating_sub(before.physical_floor_skips),
            eager_vampire: self.eager_vampire.saturating_sub(before.eager_vampire),
            hot_guard_skips: self.hot_guard_skips.saturating_sub(before.hot_guard_skips),
            updates_soft: self.updates_soft.saturating_sub(before.updates_soft),
            updates_hard: self.updates_hard.saturating_sub(before.updates_hard),
            donor_rekeys: self.donor_rekeys.saturating_sub(before.donor_rekeys),
            update_failures: self.update_failures.saturating_sub(before.update_failures),
            no_cold_donor_soft: self.no_cold_donor_soft.saturating_sub(before.no_cold_donor_soft),
            no_cold_donor_hard: self.no_cold_donor_hard.saturating_sub(before.no_cold_donor_hard),
            eager_projected_hard_stop: self.eager_projected_hard_stop.saturating_sub(before.eager_projected_hard_stop),
            eager_soft_room: self.eager_soft_room.saturating_sub(before.eager_soft_room),
            eager_hard_stop: self.eager_hard_stop.saturating_sub(before.eager_hard_stop),
            eager_sealed: self.eager_sealed.saturating_sub(before.eager_sealed),
            eager_preference: self.eager_preference.saturating_sub(before.eager_preference),
            eager_other: self.eager_other.saturating_sub(before.eager_other),
        }
    }
}

/// Snapshot taken at the beginning of a diagnostic step so the completed-cycle
/// record can report exact step-level before/after deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepStartSnapshot {
    pub before_sample: Option<PhysicalSample>,
    pub charged_before: u64,
    pub raw_level_before: Option<u64>,
    pub pending_count_before: usize,
    pub counters_before: CountersSnapshot,
}

/// One JSONL record emitted by `DiagnosticObserver`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct CycleObservationRecord {
    pub schema: &'static str,
    pub seq: u64,
    pub record_kind: &'static str,
    pub session_id: String,
    pub family: String,
    pub site: String,
    pub rank: usize,
    pub device: i32,
    pub device_uuid: String,
    pub sm: String,
    pub phase: String,
    pub cycle_index: u64,
    pub completed_cycle: u64,
    pub event_pending_cycles: u64,
    pub graph_owner_id: Option<u64>,
    pub key_shape: Option<String>,
    pub before: Option<PhysicalSample>,
    pub after: PhysicalSample,
    pub observed_growth_bytes: u64,
    pub raw_untracked_delta_bytes: i64,
    pub charged_before_bytes: u64,
    pub charged_after_bytes: u64,
    pub raw_level_before_bytes: Option<u64>,
    pub raw_level_after_bytes: Option<u64>,
    pub reserve_bytes: u64,
    pub soft_limit_bytes: u64,
    pub soft_margin_bytes: u64,
    pub pending_count_before: usize,
    pub pending_count_after: usize,
    pub pending_bytes_after: u64,
    pub unmeasured_after: bool,
    pub measurement_failed: bool,
    pub hard_stopped: bool,
    pub settled_count: usize,
    pub settled_captures: Vec<SettledCaptureInfo>,
    pub native_topology_ids: Vec<String>,
    /// Strictly `Some(delta)` iff `settled_count == 1`; strictly `None` when
    /// zero or multiple captures settled together (refusing multi-capture
    /// aggregate attribution to any single capture).
    pub isolated_single_capture_delta_bytes: Option<u64>,
    pub capture_delta_attribution: CaptureDeltaAttribution,
    pub counters: CountersSnapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counters_delta: Option<CountersSnapshot>,
}

/// Completed-cycle observation returned to the golden census driver for fail-closed validation.
#[derive(Debug, Clone)]
pub(crate) struct CompletedCycleObservation {
    pub phase: String,
    pub step_arena_growth_bytes: u64,
    pub charged_after_bytes: u64,
    pub raw_level_after_bytes: Option<u64>,
    pub pending_count_after: usize,
    pub pending_bytes_after: u64,
    pub event_pending_cycles: u64,
    pub unmeasured_after: bool,
    pub measurement_failed: bool,
    pub hard_stopped: bool,
    pub settled_count: usize,
    pub isolated_single_capture_delta_bytes: Option<u64>,
    pub capture_delta_attribution: CaptureDeltaAttribution,
    pub counters_delta: CountersSnapshot,
    pub counters_total: CountersSnapshot,
}

impl CompletedCycleObservation {
    /// Fail closed on any unhealthy graph census condition: measurement failure,
    /// hard stop, unmeasured/pending captures, eager fallback, donor rekeys or
    /// evictions under the trial cap, or truncated/unexpected capture/hit counts.
    pub fn validate_census_step(
        &self,
        expected_captures: u64,
        expected_hits: u64,
        is_replay: bool,
    ) -> Result<()> {
        let phase = &self.phase;
        ensure!(!self.measurement_failed, "{phase}: graph physical measurement failed");
        ensure!(!self.hard_stopped, "{phase}: graph cache hit hard stop under trial cap");
        ensure!(
            !self.unmeasured_after && self.pending_count_after == 0 && self.pending_bytes_after == 0,
            "{phase}: unmeasured or pending captures remain after completed cycle (unmeasured={}, pending_count={}, pending_bytes={})",
            self.unmeasured_after,
            self.pending_count_after,
            self.pending_bytes_after
        );
        ensure!(
            self.event_pending_cycles == 0,
            "{phase}: event completion still has {} pending cycles after drain",
            self.event_pending_cycles
        );
        ensure!(
            self.counters_delta.eager_runs == 0
                && self.counters_delta.physical_floor_skips == 0
                && self.counters_delta.eager_hard_stop == 0
                && self.counters_delta.eager_projected_hard_stop == 0
                && self.counters_delta.eager_soft_room == 0
                && self.counters_delta.eager_vampire == 0
                && self.counters_delta.eager_sealed == 0
                && self.counters_delta.eager_preference == 0
                && self.counters_delta.eager_other == 0,
            "{phase}: eager fallback occurred during census step (eager_runs={}, floor_skips={}, hard_stop={}, projected_hard_stop={}, soft_room={}, vampire={}, other={})",
            self.counters_delta.eager_runs,
            self.counters_delta.physical_floor_skips,
            self.counters_delta.eager_hard_stop,
            self.counters_delta.eager_projected_hard_stop,
            self.counters_delta.eager_soft_room,
            self.counters_delta.eager_vampire,
            self.counters_delta.eager_other,
        );
        ensure!(
            self.counters_delta.donor_rekeys == 0
                && self.counters_delta.evictions == 0
                && self.counters_delta.updates_soft == 0
                && self.counters_delta.updates_hard == 0,
            "{phase}: donor rekey or eviction occurred under trial cap (donor_rekeys={}, evictions={}, updates_soft={}, updates_hard={})",
            self.counters_delta.donor_rekeys,
            self.counters_delta.evictions,
            self.counters_delta.updates_soft,
            self.counters_delta.updates_hard,
        );
        if is_replay {
            ensure!(
                self.counters_delta.captures == 0 && self.settled_count == 0,
                "{phase}: unexpected {} captures ({} settled) during replay pass",
                self.counters_delta.captures,
                self.settled_count
            );
            ensure!(
                self.capture_delta_attribution == CaptureDeltaAttribution::NoCapturesSettled
                    && self.isolated_single_capture_delta_bytes.is_none(),
                "{phase}: replay pass carried unexpected capture attribution {:?}",
                self.capture_delta_attribution
            );
            ensure!(
                self.counters_delta.hits == expected_hits,
                "{phase}: replay pass recorded {} graph hits, expected {expected_hits}",
                self.counters_delta.hits
            );
        } else {
            ensure!(
                self.counters_delta.captures == expected_captures,
                "{phase}: capture pass settled {} captures, expected {expected_captures} (possible truncated capture set)",
                self.counters_delta.captures
            );
            ensure!(
                self.settled_count as u64 == expected_captures,
                "{phase}: observer recorded {} settled capture records, expected {expected_captures}",
                self.settled_count
            );
            let attribution_ok = match expected_captures {
                0 => {
                    self.capture_delta_attribution == CaptureDeltaAttribution::NoCapturesSettled
                        && self.isolated_single_capture_delta_bytes.is_none()
                }
                1 => {
                    self.capture_delta_attribution == CaptureDeltaAttribution::IsolatedSingleCapture
                        && self.isolated_single_capture_delta_bytes.is_some()
                }
                _ => {
                    self.capture_delta_attribution
                        == CaptureDeltaAttribution::MultiCaptureAggregateRefused
                        && self.isolated_single_capture_delta_bytes.is_none()
                }
            };
            ensure!(
                attribution_ok,
                "{phase}: inconsistent capture attribution {:?} (isolated={:?}) for {expected_captures} settled captures",
                self.capture_delta_attribution,
                self.isolated_single_capture_delta_bytes
            );
            ensure!(
                self.counters_delta.hits == expected_hits,
                "{phase}: capture pass recorded {} hits, expected {expected_hits}",
                self.counters_delta.hits
            );
        }
        Ok(())
    }
}

/// Static provenance attached to one diagnostic observer session.
#[derive(Debug, Clone)]
pub(crate) struct ObserverConfig {
    pub session_id: String,
    pub family: String,
    pub site: String,
    pub rank: usize,
    pub device: i32,
    pub device_uuid: String,
    pub sm: String,
    pub isolate_captures: bool,
}

/// Aggregate measurements accumulated over an observer session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct ObserverStats {
    pub records_emitted: u64,
    pub isolated_capture_count: u64,
    pub multi_capture_refused_settlements: u64,
    pub any_unisolated_capture: bool,
    /// Largest single-capture growth ONLY when every capture settled in isolation;
    /// `None` if no captures occurred or if ANY capture settled inside a multi-capture aggregate.
    pub largest_isolated_single_capture_growth_bytes: Option<u64>,
    pub max_observed_complete_step_growth_bytes: u64,
    pub high_water_charged_bytes: u64,
}

/// Opt-in per-device diagnostic JSONL observer attached to `DeviceCache`.
pub(crate) struct DiagnosticObserver {
    config: ObserverConfig,
    phase: String,
    seq: u64,
    step_settled: Vec<SettledCaptureInfo>,
    isolated_capture_count: u64,
    multi_capture_refused_settlements: u64,
    any_unisolated_capture: bool,
    largest_isolated_capture_bytes: Option<u64>,
    max_complete_step_growth_bytes: u64,
    high_water_charged_bytes: u64,
    writer: Box<dyn Write + Send>,
    write_error: Option<String>,
}

/// Build the attribution tuple `(isolated_delta, attribution, single_owner_id, single_key_shape)`
/// enforcing the strict refusal of multi-capture aggregate attribution.
pub(crate) fn attribute_capture_delta(
    settled: &[SettledCaptureInfo],
    observed_growth: u64,
) -> (Option<u64>, CaptureDeltaAttribution, Option<u64>, Option<String>) {
    match settled {
        [] => (None, CaptureDeltaAttribution::NoCapturesSettled, None, None),
        [only] => (
            Some(observed_growth),
            CaptureDeltaAttribution::IsolatedSingleCapture,
            Some(only.owner_id),
            Some(only.key_shape.clone()),
        ),
        _ => (
            None,
            CaptureDeltaAttribution::MultiCaptureAggregateRefused,
            None,
            None,
        ),
    }
}

fn collect_topology_ids(settled: &[SettledCaptureInfo]) -> Vec<String> {
    settled
        .iter()
        .filter_map(|info| info.native_topology_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

impl DiagnosticObserver {
    /// Open a new diagnostic JSONL file (`create_new`, refusing to overwrite existing evidence).
    pub fn to_file(config: ObserverConfig, path: &Path) -> Result<Self> {
        ensure!(
            path.is_absolute(),
            "diagnostic observer JSONL path must be absolute: {}",
            path.display()
        );
        let parent = path
            .parent()
            .filter(|dir| dir.is_dir())
            .with_context(|| format!("diagnostic observer parent directory missing for {}", path.display()))?;
        let _ = parent;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("create diagnostic observer JSONL {}", path.display()))?;
        Ok(Self::with_writer(config, Box::new(BufWriter::new(file))))
    }

    pub fn with_writer(config: ObserverConfig, writer: Box<dyn Write + Send>) -> Self {
        Self {
            config,
            phase: "seed".to_owned(),
            seq: 0,
            step_settled: Vec::new(),
            isolated_capture_count: 0,
            multi_capture_refused_settlements: 0,
            any_unisolated_capture: false,
            largest_isolated_capture_bytes: None,
            max_complete_step_growth_bytes: 0,
            high_water_charged_bytes: 0,
            writer,
            write_error: None,
        }
    }

    pub fn isolate_captures(&self) -> bool {
        self.config.isolate_captures
    }

    pub fn set_phase(&mut self, phase: String) {
        self.phase = phase;
        self.step_settled.clear();
    }

    pub fn take_step_settled(&mut self) -> Vec<SettledCaptureInfo> {
        std::mem::take(&mut self.step_settled)
    }

    pub fn stats(&self) -> ObserverStats {
        let largest = if self.any_unisolated_capture {
            None
        } else {
            self.largest_isolated_capture_bytes
        };
        ObserverStats {
            records_emitted: self.seq,
            isolated_capture_count: self.isolated_capture_count,
            multi_capture_refused_settlements: self.multi_capture_refused_settlements,
            any_unisolated_capture: self.any_unisolated_capture,
            largest_isolated_single_capture_growth_bytes: largest,
            max_observed_complete_step_growth_bytes: self.max_complete_step_growth_bytes,
            high_water_charged_bytes: self.high_water_charged_bytes,
        }
    }

    pub fn check_health(&self) -> Result<()> {
        if let Some(error) = &self.write_error {
            bail!("diagnostic observer JSONL write failed: {error}");
        }
        Ok(())
    }

    /// Record a physical capture settlement (isolated single capture or multi-capture cycle batch).
    #[allow(clippy::too_many_arguments)]
    pub fn record_settlement(
        &mut self,
        record_kind: &'static str,
        cycle_index: u64,
        completed_cycle: u64,
        event_pending_cycles: u64,
        before: Option<PhysicalSample>,
        after: PhysicalSample,
        observed_growth: u64,
        charged_before: u64,
        charged_after: u64,
        raw_level_before: Option<u64>,
        raw_level_after: Option<u64>,
        reserve_bytes: u64,
        soft_limit_bytes: u64,
        soft_margin_bytes: u64,
        pending_count_before: usize,
        pending_count_after: usize,
        pending_bytes_after: u64,
        unmeasured_after: bool,
        measurement_failed: bool,
        hard_stopped: bool,
        settled: Vec<SettledCaptureInfo>,
        counters: CountersSnapshot,
    ) {
        let (isolated_delta, attribution, owner_id, key_shape) =
            attribute_capture_delta(&settled, observed_growth);
        match attribution {
            CaptureDeltaAttribution::IsolatedSingleCapture => {
                self.isolated_capture_count += 1;
                self.largest_isolated_capture_bytes = Some(
                    self.largest_isolated_capture_bytes
                        .map_or(observed_growth, |prev| prev.max(observed_growth)),
                );
            }
            CaptureDeltaAttribution::MultiCaptureAggregateRefused => {
                self.multi_capture_refused_settlements += 1;
                self.any_unisolated_capture = true;
            }
            CaptureDeltaAttribution::NoCapturesSettled => {}
        }
        self.high_water_charged_bytes = self.high_water_charged_bytes.max(charged_after);
        self.step_settled.extend(settled.iter().cloned());
        let native_topology_ids = collect_topology_ids(&settled);
        let raw_untracked_delta_bytes = before.map_or(0, |b| after.untracked as i64 - b.untracked as i64);
        self.seq += 1;
        let record = CycleObservationRecord {
            schema: OBSERVER_SCHEMA,
            seq: self.seq,
            record_kind,
            session_id: self.config.session_id.clone(),
            family: self.config.family.clone(),
            site: self.config.site.clone(),
            rank: self.config.rank,
            device: self.config.device,
            device_uuid: self.config.device_uuid.clone(),
            sm: self.config.sm.clone(),
            phase: self.phase.clone(),
            cycle_index,
            completed_cycle,
            event_pending_cycles,
            graph_owner_id: owner_id,
            key_shape,
            before,
            after,
            observed_growth_bytes: observed_growth,
            raw_untracked_delta_bytes,
            charged_before_bytes: charged_before,
            charged_after_bytes: charged_after,
            raw_level_before_bytes: raw_level_before,
            raw_level_after_bytes: raw_level_after,
            reserve_bytes,
            soft_limit_bytes,
            soft_margin_bytes,
            pending_count_before,
            pending_count_after,
            pending_bytes_after,
            unmeasured_after,
            measurement_failed,
            hard_stopped,
            settled_count: settled.len(),
            settled_captures: settled,
            native_topology_ids,
            isolated_single_capture_delta_bytes: isolated_delta,
            capture_delta_attribution: attribution,
            counters,
            counters_delta: None,
        };
        self.write_json_line(&record);
    }

    /// Record a completed-cycle boundary (including seed and zero-capture replay steps).
    #[allow(clippy::too_many_arguments)]
    pub fn record_completed_cycle(
        &mut self,
        record_kind: &'static str,
        cycle_index: u64,
        completed_cycle: u64,
        event_pending_cycles: u64,
        before: Option<PhysicalSample>,
        after: PhysicalSample,
        charged_before: u64,
        charged_after: u64,
        raw_level_before: Option<u64>,
        raw_level_after: Option<u64>,
        reserve_bytes: u64,
        soft_limit_bytes: u64,
        soft_margin_bytes: u64,
        pending_count_before: usize,
        pending_count_after: usize,
        pending_bytes_after: u64,
        unmeasured_after: bool,
        measurement_failed: bool,
        hard_stopped: bool,
        settled: Vec<SettledCaptureInfo>,
        counters: CountersSnapshot,
        counters_delta: Option<CountersSnapshot>,
    ) -> CompletedCycleObservation {
        let step_growth = charged_after.saturating_sub(charged_before);
        if record_kind == "completed_cycle" {
            self.max_complete_step_growth_bytes = self.max_complete_step_growth_bytes.max(step_growth);
        }
        self.high_water_charged_bytes = self.high_water_charged_bytes.max(charged_after);
        // Use the single capture's settled physical share (`distributed_share_bytes`)
        // rather than `step_growth` (`charged` delta after `failed_measurement_credit`),
        // so `completed_cycle.isolated_single_capture_delta_bytes` never disagrees
        // with the matching `isolated_capture` / `cycle_settlement` record.
        let single_capture_physical_delta = match settled.as_slice() {
            [only] => only.distributed_share_bytes,
            _ => 0,
        };
        let (isolated_delta, attribution, owner_id, key_shape) =
            attribute_capture_delta(&settled, single_capture_physical_delta);
        let native_topology_ids = collect_topology_ids(&settled);
        let raw_untracked_delta_bytes = before.map_or(0, |b| after.untracked as i64 - b.untracked as i64);
        self.seq += 1;
        let record = CycleObservationRecord {
            schema: OBSERVER_SCHEMA,
            seq: self.seq,
            record_kind,
            session_id: self.config.session_id.clone(),
            family: self.config.family.clone(),
            site: self.config.site.clone(),
            rank: self.config.rank,
            device: self.config.device,
            device_uuid: self.config.device_uuid.clone(),
            sm: self.config.sm.clone(),
            phase: self.phase.clone(),
            cycle_index,
            completed_cycle,
            event_pending_cycles,
            graph_owner_id: owner_id,
            key_shape,
            before,
            after,
            observed_growth_bytes: step_growth,
            raw_untracked_delta_bytes,
            charged_before_bytes: charged_before,
            charged_after_bytes: charged_after,
            raw_level_before_bytes: raw_level_before,
            raw_level_after_bytes: raw_level_after,
            reserve_bytes,
            soft_limit_bytes,
            soft_margin_bytes,
            pending_count_before,
            pending_count_after,
            pending_bytes_after,
            unmeasured_after,
            measurement_failed,
            hard_stopped,
            settled_count: settled.len(),
            settled_captures: settled,
            native_topology_ids,
            isolated_single_capture_delta_bytes: isolated_delta,
            capture_delta_attribution: attribution,
            counters,
            counters_delta,
        };
        self.write_json_line(&record);
        CompletedCycleObservation {
            phase: record.phase,
            step_arena_growth_bytes: step_growth,
            charged_after_bytes: charged_after,
            raw_level_after_bytes: raw_level_after,
            pending_count_after,
            pending_bytes_after,
            event_pending_cycles,
            unmeasured_after,
            measurement_failed,
            hard_stopped,
            settled_count: record.settled_count,
            isolated_single_capture_delta_bytes: isolated_delta,
            capture_delta_attribution: attribution,
            counters_delta: counters_delta.unwrap_or_default(),
            counters_total: counters,
        }
    }

    /// Emit a terminal JSONL summary or failure envelope and flush immediately so
    /// partial diagnostic evidence is always preserved on disk.
    pub fn write_terminal_json(&mut self, record_kind: &'static str, mut payload: serde_json::Value) -> Result<()> {
        self.seq += 1;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("schema".into(), serde_json::json!(OBSERVER_SCHEMA));
            obj.insert("seq".into(), serde_json::json!(self.seq));
            obj.insert("record_kind".into(), serde_json::json!(record_kind));
            obj.insert("session_id".into(), serde_json::json!(self.config.session_id));
            obj.insert("family".into(), serde_json::json!(self.config.family));
            obj.insert("site".into(), serde_json::json!(self.config.site));
            obj.insert("rank".into(), serde_json::json!(self.config.rank));
            obj.insert("device".into(), serde_json::json!(self.config.device));
            obj.insert("device_uuid".into(), serde_json::json!(self.config.device_uuid));
            obj.insert("sm".into(), serde_json::json!(self.config.sm));
        }
        self.write_json_line(&payload);
        self.check_health()
    }

    fn write_json_line<T: Serialize>(&mut self, value: &T) {
        if self.write_error.is_some() {
            return;
        }
        let result = serde_json::to_writer(&mut self.writer, value)
            .map_err(std::io::Error::other)
            .and_then(|()| self.writer.write_all(b"\n"))
            .and_then(|()| self.writer.flush());
        if let Err(error) = result {
            self.write_error = Some(error.to_string());
        }
    }
}

/// Resolve the physical GPU UUID for CUDA ordinal `device` via NVML, honoring
/// `CUDA_VISIBLE_DEVICES` when set. Fails closed on a real GPU if NVML is
/// unavailable or the UUID cannot be resolved.
pub(crate) fn resolve_cuda_device_uuid(device: i32) -> Result<String> {
    ensure!(device >= 0, "CUDA ordinal must be non-negative (got {device})");
    let nvml = cuteafd_ffi::nvml::Nvml::open().context("open NVML to resolve GPU UUID")?;
    let devices = nvml.devices().context("enumerate NVML GPUs")?;
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let uuid = select_nvml_uuid(visible.as_deref(), device as usize, &devices)?;
    ensure!(!uuid.is_empty(), "NVML returned empty UUID for CUDA device {device}");
    Ok(uuid)
}

fn select_nvml_uuid(
    visible: Option<&str>,
    cuda_ordinal: usize,
    devices: &[cuteafd_ffi::nvml::NvmlDevice<'_>],
) -> Result<String> {
    let entries: Vec<&str> = visible
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| text.split(',').map(str::trim).filter(|entry| !entry.is_empty()).collect())
        .unwrap_or_default();
    if entries.is_empty() {
        return devices
            .iter()
            .find(|dev| dev.identity.index as usize == cuda_ordinal)
            .map(|dev| dev.identity.uuid.clone())
            .with_context(|| format!("NVML device index {cuda_ordinal} not found"));
    }
    let selector = *entries
        .get(cuda_ordinal)
        .with_context(|| format!("CUDA device {cuda_ordinal} outside CUDA_VISIBLE_DEVICES ({entries:?})"))?;
    if selector.starts_with("GPU-") {
        devices
            .iter()
            .find(|dev| dev.identity.uuid.starts_with(selector))
            .map(|dev| dev.identity.uuid.clone())
            .with_context(|| format!("NVML device matching UUID selector {selector} not found"))
    } else {
        let index: u32 = selector
            .parse()
            .with_context(|| format!("invalid CUDA_VISIBLE_DEVICES entry {selector:?}"))?;
        devices
            .iter()
            .find(|dev| dev.identity.index == index)
            .map(|dev| dev.identity.uuid.clone())
            .with_context(|| format!("NVML device index {index} (CUDA ordinal {cuda_ordinal}) not found"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph::device::{
        attach_diagnostic_observer, detach_diagnostic_observer, diagnostic_isolate_captures,
        diagnostic_step_begin_for_test, observe_completed_cycle_sampled_for_test, observe_device_sampled_for_test,
        observe_isolated_capture_sampled_for_test, observe_seed_sampled_for_test, pending_capture_ids_for_test,
        prime_seed_accounting_state_for_test, seed_accounting_state_for_test,
        set_failed_measurement_credit_for_test, Basis, Cycle, Preference, Site,
    };
    use crate::shared::decode_graph::GraphBank;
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

    fn lines_of(buf: &SharedBuf) -> Vec<serde_json::Value> {
        let bytes = buf.0.lock().unwrap().clone();
        String::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn test_config(device: i32, isolate_captures: bool) -> ObserverConfig {
        ObserverConfig {
            session_id: format!("test-session-dev-{device}"),
            family: "qwen4_moe".into(),
            site: "qwen4_moe.segment".into(),
            rank: 0,
            device,
            device_uuid: "GPU-11111111-2222-3333-4444-555555555555".into(),
            sm: "sm_120".into(),
            isolate_captures,
        }
    }

    fn moe_site() -> Site {
        Site {
            name: "qwen4_moe.segment",
            cycle: Cycle::Decode,
            preference: Preference::Adaptive,
            bootstrap: 152_684,
            basis: Basis::Bytes,
            spans_devices: false,
        }
    }

    /// Isolated single-capture settlement attributes exact physical growth to that
    /// capture, while multi-capture settlement strictly refuses to attribute the
    /// aggregate growth to any single capture.
    #[test]
    fn observer_isolates_single_capture_and_refuses_multi_capture_aggregate_attribution() -> Result<()> {
        const MIB: u64 = 1 << 20;
        const TOTAL: u64 = 96 << 30;
        const TRACKED: u64 = 40 << 30;

        // 1. Isolated single-capture mode: 2 captures settled one at a time.
        let dev_iso = -324_001;
        let mut bank_iso: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
        bank_iso.attach_device_for_test(dev_iso, 4 << 30, moe_site())?;
        let buf_iso = SharedBuf::default();
        attach_diagnostic_observer(
            dev_iso,
            DiagnosticObserver::with_writer(test_config(dev_iso, true), Box::new(buf_iso.clone())),
        )?;
        assert!(diagnostic_isolate_captures(dev_iso));
        let mut free = TOTAL - TRACKED - (500 * MIB);
        // Seed observer at settled baseline.
        let _seed_obs = observe_seed_sampled_for_test(dev_iso, || Ok((free, TOTAL, TRACKED, 0, 0)))?;

        let step_start = diagnostic_step_begin_for_test(dev_iso, "w1_base:short_rows1:capture")?;
        let t1 = bank_iso.cache_ticket(&"seg=0 rows=1".into(), false, None).unwrap();
        let id1 = t1.id();
        bank_iso.cache_commit("seg=0 rows=1".into(), 1, t1, 16, 1, false);
        free -= 4 * MIB;
        observe_isolated_capture_sampled_for_test(dev_iso, id1, || Ok((free, TOTAL, TRACKED, 0, 0)))?;

        let t2 = bank_iso.cache_ticket(&"seg=1 rows=1".into(), false, None).unwrap();
        let id2 = t2.id();
        bank_iso.cache_commit("seg=1 rows=1".into(), 2, t2, 12, 1, false);
        free -= 2 * MIB;
        observe_isolated_capture_sampled_for_test(dev_iso, id2, || Ok((free, TOTAL, TRACKED, 0, 0)))?;

        bank_iso.cache_tick();
        let obs_iso = observe_completed_cycle_sampled_for_test(
            dev_iso,
            "completed_cycle",
            &step_start,
            || Ok((free, TOTAL, TRACKED, 0, 0)),
        )?;
        obs_iso.validate_census_step(2, 0, false)?;
        assert_eq!(obs_iso.step_arena_growth_bytes, 6 * MIB);
        // The completed_cycle record summarizes 2 captures, so its own single-capture field refuses aggregate attribution.
        assert_eq!(obs_iso.isolated_single_capture_delta_bytes, None);
        assert_eq!(obs_iso.capture_delta_attribution, CaptureDeltaAttribution::MultiCaptureAggregateRefused);

        let detached_iso = detach_diagnostic_observer(dev_iso).unwrap();
        assert!(!diagnostic_isolate_captures(dev_iso));
        let stats_iso = detached_iso.stats();
        assert_eq!(stats_iso.isolated_capture_count, 2);
        assert_eq!(stats_iso.multi_capture_refused_settlements, 0);
        assert!(!stats_iso.any_unisolated_capture);
        assert_eq!(stats_iso.largest_isolated_single_capture_growth_bytes, Some(4 * MIB));
        assert_eq!(stats_iso.max_observed_complete_step_growth_bytes, 6 * MIB);
        assert_eq!(stats_iso.high_water_charged_bytes, 6 * MIB);

        let rows_iso = lines_of(&buf_iso);
        let iso_records: Vec<_> = rows_iso.iter().filter(|r| r["record_kind"] == "isolated_capture").collect();
        assert_eq!(iso_records.len(), 2);
        assert_eq!(iso_records[0]["isolated_single_capture_delta_bytes"], 4 * MIB);
        assert_eq!(iso_records[0]["capture_delta_attribution"], "isolated_single_capture");
        assert_eq!(iso_records[0]["graph_owner_id"], id1);
        assert_eq!(iso_records[0]["device_uuid"], "GPU-11111111-2222-3333-4444-555555555555");
        assert_eq!(iso_records[0]["sm"], "sm_120");
        assert_eq!(iso_records[1]["isolated_single_capture_delta_bytes"], 2 * MIB);
        assert_eq!(iso_records[1]["capture_delta_attribution"], "isolated_single_capture");
        assert_eq!(iso_records[1]["graph_owner_id"], id2);

        // 2. Multi-capture batch settlement: 2 captures settle together in one observation interval.
        let dev_multi = -324_002;
        let mut bank_multi: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
        bank_multi.attach_device_for_test(dev_multi, 4 << 30, moe_site())?;
        let buf_multi = SharedBuf::default();
        attach_diagnostic_observer(
            dev_multi,
            DiagnosticObserver::with_writer(test_config(dev_multi, false), Box::new(buf_multi.clone())),
        )?;
        assert!(!diagnostic_isolate_captures(dev_multi));
        let mut free_m = TOTAL - TRACKED - (500 * MIB);
        observe_seed_sampled_for_test(dev_multi, || Ok((free_m, TOTAL, TRACKED, 0, 0)))?;

        let step_m = diagnostic_step_begin_for_test(dev_multi, "w1_base:short_rows1:capture")?;
        let m1 = bank_multi.cache_ticket(&"seg=0 rows=1".into(), false, None).unwrap();
        bank_multi.cache_commit("seg=0 rows=1".into(), 1, m1, 16, 1, false);
        let m2 = bank_multi.cache_ticket(&"seg=1 rows=1".into(), false, None).unwrap();
        bank_multi.cache_commit("seg=1 rows=1".into(), 2, m2, 12, 1, false);
        free_m -= 6 * MIB;
        // Both captures settle together in one physical observation.
        observe_device_sampled_for_test(dev_multi, || Ok((free_m, TOTAL, TRACKED, 0, 0)))?;
        bank_multi.cache_tick();
        let obs_m = observe_completed_cycle_sampled_for_test(
            dev_multi,
            "completed_cycle",
            &step_m,
            || Ok((free_m, TOTAL, TRACKED, 0, 0)),
        )?;
        obs_m.validate_census_step(2, 0, false)?;
        assert_eq!(obs_m.step_arena_growth_bytes, 6 * MIB);
        assert_eq!(obs_m.settled_count, 2);
        assert_eq!(obs_m.isolated_single_capture_delta_bytes, None);
        assert_eq!(obs_m.capture_delta_attribution, CaptureDeltaAttribution::MultiCaptureAggregateRefused);

        let detached_m = detach_diagnostic_observer(dev_multi).unwrap();
        let stats_m = detached_m.stats();
        assert_eq!(stats_m.isolated_capture_count, 0);
        assert_eq!(stats_m.multi_capture_refused_settlements, 1);
        assert!(stats_m.any_unisolated_capture);
        assert_eq!(
            stats_m.largest_isolated_single_capture_growth_bytes, None,
            "multi-capture settlement must strictly refuse largest-single-capture attribution"
        );
        assert_eq!(stats_m.max_observed_complete_step_growth_bytes, 6 * MIB);

        let rows_m = lines_of(&buf_multi);
        let settle_row = rows_m.iter().find(|r| r["record_kind"] == "cycle_settlement").unwrap();
        assert_eq!(settle_row["settled_count"], 2);
        assert!(settle_row["isolated_single_capture_delta_bytes"].is_null());
        assert_eq!(settle_row["capture_delta_attribution"], "multi_capture_aggregate_refused");
        assert!(settle_row["graph_owner_id"].is_null());
        assert_eq!(settle_row["observed_growth_bytes"], 6 * MIB);
        Ok(())
    }

    #[test]
    fn census_step_validation_fails_closed_on_eager_donor_eviction_pending_and_hard_stop() {
        let clean = CompletedCycleObservation {
            phase: "w1_base:short_rows1:capture".into(),
            step_arena_growth_bytes: 4 << 20,
            charged_after_bytes: 4 << 20,
            raw_level_after_bytes: Some(4 << 20),
            pending_count_after: 0,
            pending_bytes_after: 0,
            event_pending_cycles: 0,
            unmeasured_after: false,
            measurement_failed: false,
            hard_stopped: false,
            settled_count: 41,
            isolated_single_capture_delta_bytes: None,
            capture_delta_attribution: CaptureDeltaAttribution::MultiCaptureAggregateRefused,
            counters_delta: CountersSnapshot { captures: 41, hits: 0, ..Default::default() },
            counters_total: CountersSnapshot { captures: 41, hits: 0, ..Default::default() },
        };
        assert!(clean.validate_census_step(41, 0, false).is_ok());

        let mut eager = clean.clone();
        eager.counters_delta.eager_runs = 1;
        assert!(eager.validate_census_step(41, 0, false).is_err());

        let mut donor = clean.clone();
        donor.counters_delta.donor_rekeys = 1;
        assert!(donor.validate_census_step(41, 0, false).is_err());

        let mut evicted = clean.clone();
        evicted.counters_delta.evictions = 1;
        assert!(evicted.validate_census_step(41, 0, false).is_err());

        let mut soft_update = clean.clone();
        soft_update.counters_delta.updates_soft = 1;
        assert!(soft_update.validate_census_step(41, 0, false).is_err());

        let mut unmeasured = clean.clone();
        unmeasured.unmeasured_after = true;
        assert!(unmeasured.validate_census_step(41, 0, false).is_err());

        let mut pending = clean.clone();
        pending.pending_count_after = 1;
        assert!(pending.validate_census_step(41, 0, false).is_err());

        let mut failed = clean.clone();
        failed.measurement_failed = true;
        assert!(failed.validate_census_step(41, 0, false).is_err());

        let mut hard_stop = clean.clone();
        hard_stop.hard_stopped = true;
        assert!(hard_stop.validate_census_step(41, 0, false).is_err());

        let mut truncated = clean.clone();
        truncated.counters_delta.captures = 40;
        assert!(truncated.validate_census_step(41, 0, false).is_err());

        let mut bogus_attr = clean.clone();
        bogus_attr.isolated_single_capture_delta_bytes = Some(4 << 20);
        assert!(bogus_attr.validate_census_step(41, 0, false).is_err());

        let mut unsettled = clean.clone();
        unsettled.settled_count = 40;
        assert!(unsettled.validate_census_step(41, 0, false).is_err());

        // Replay pass requires 0 captures, 0 settled records, and exact expected hits.
        let mut replay = clean.clone();
        replay.settled_count = 0;
        replay.capture_delta_attribution = CaptureDeltaAttribution::NoCapturesSettled;
        replay.isolated_single_capture_delta_bytes = None;
        replay.counters_delta.captures = 0;
        replay.counters_delta.hits = 41;
        assert!(replay.validate_census_step(0, 41, true).is_ok());
        replay.counters_delta.captures = 1;
        assert!(replay.validate_census_step(0, 41, true).is_err());
        replay.counters_delta.captures = 0;
        replay.counters_delta.hits = 40;
        assert!(replay.validate_census_step(0, 41, true).is_err());
    }

    /// Even under a tiny trial cap where soft pressure or hard stop triggers
    /// eager fallback / donor eviction, the observer captures the real device
    /// state and fails closed instead of reporting a healthy census.
    #[test]
    fn small_trial_cap_eager_fallback_and_hard_stop_fail_closed() -> Result<()> {
        let dev = -324_003;
        let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
        // Reserve = 2 MiB; first capture grows 4 MiB -> hard stop triggers!
        bank.attach_device_for_test(dev, 2 << 20, moe_site())?;
        let buf = SharedBuf::default();
        attach_diagnostic_observer(
            dev,
            DiagnosticObserver::with_writer(test_config(dev, false), Box::new(buf.clone())),
        )?;
        let total = 96u64 << 30;
        let tracked = 40u64 << 30;
        let mut free = total - tracked - (100 << 20);
        observe_seed_sampled_for_test(dev, || Ok((free, total, tracked, 0, 0)))?;
        let step = diagnostic_step_begin_for_test(dev, "w1_base:tight_cap:capture")?;
        let t1 = bank.cache_ticket(&"seg=0".into(), false, None).unwrap();
        bank.cache_commit("seg=0".into(), 1, t1, 10, 1, false);
        free -= 4 << 20;
        observe_device_sampled_for_test(dev, || Ok((free, total, tracked, 0, 0)))?;
        // Next segment falls back to eager because charged (4 MiB) >= reserve (2 MiB).
        assert!(bank.cache_ticket(&"seg=1".into(), false, None).is_none());
        bank.cache_tick();
        let obs = observe_completed_cycle_sampled_for_test(
            dev,
            "completed_cycle",
            &step,
            || Ok((free, total, tracked, 0, 0)),
        )?;
        assert!(obs.hard_stopped);
        assert!(obs.counters_delta.eager_runs >= 1);
        assert!(obs.validate_census_step(2, 0, false).is_err());
        let mut detached = detach_diagnostic_observer(dev).unwrap();
        // Partial JSONL log is preserved and terminal failure record flushes cleanly.
        detached.write_terminal_json("failure", serde_json::json!({
            "status": "failed",
            "error": "hard stop under trial cap",
            "largest_isolated_single_capture_growth_bytes": serde_json::Value::Null,
        }))?;
        let lines = lines_of(&buf);
        assert!(lines.len() >= 2);
        assert_eq!(lines.last().unwrap()["record_kind"], "failure");
        assert!(lines.last().unwrap()["largest_isolated_single_capture_growth_bytes"].is_null());
        Ok(())
    }

    #[test]
    fn observe_seed_without_observer_returns_err_and_leaves_accounting_untouched() -> Result<()> {
        const MIB: u64 = 1 << 20;
        const TOTAL: u64 = 96 << 30;
        const TRACKED: u64 = 40 << 30;

        let dev = -324_010;
        let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
        bank.attach_device_for_test(dev, 4 << 30, moe_site())?;

        let initial_free = TOTAL - TRACKED - (500 * MIB);
        let before = prime_seed_accounting_state_for_test(
            dev,
            initial_free,
            TOTAL,
            TRACKED,
            Some(12 * MIB),
            true,
        );
        assert!(before.observer_baseline.is_some());
        assert_eq!(before.level, Some(12 * MIB));
        assert!(before.captured_since_observation);

        let err = observe_seed_sampled_for_test(dev, || Ok((initial_free - 64 * MIB, TOTAL, TRACKED, 0, 0)))
            .expect_err("seeding without an attached diagnostic observer must fail");
        assert!(
            format!("{err:#}").contains("no diagnostic observer attached"),
            "unexpected error: {err:#}"
        );

        let after = seed_accounting_state_for_test(dev);
        assert_eq!(
            after, before,
            "failed observe_seed_sampled must not mutate observer baseline, level, physical_sample, or captured_since_observation"
        );
        Ok(())
    }

    #[test]
    fn completed_cycle_isolated_delta_uses_settled_physical_share_under_failed_measurement_credit() -> Result<()> {
        const MIB: u64 = 1 << 20;
        const TOTAL: u64 = 96 << 30;
        const TRACKED: u64 = 40 << 30;

        let dev = -324_011;
        let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
        bank.attach_device_for_test(dev, 4 << 30, moe_site())?;
        let buf = SharedBuf::default();
        attach_diagnostic_observer(
            dev,
            DiagnosticObserver::with_writer(test_config(dev, true), Box::new(buf.clone())),
        )?;

        let mut free = TOTAL - TRACKED - (500 * MIB);
        observe_seed_sampled_for_test(dev, || Ok((free, TOTAL, TRACKED, 0, 0)))?;

        // Case 1: partial credit (`credit = 3 MiB` < `physical_growth = 5 MiB`), so `step_growth = 2 MiB`.
        set_failed_measurement_credit_for_test(dev, 3 * MIB);
        let step1 = diagnostic_step_begin_for_test(dev, "w1_base:credit_partial:capture")?;
        let t1 = bank.cache_ticket(&"seg=0 rows=1".into(), false, None).unwrap();
        let id1 = t1.id();
        bank.cache_commit("seg=0 rows=1".into(), 1, t1, 16, 1, false);
        free -= 5 * MIB;
        observe_isolated_capture_sampled_for_test(dev, id1, || Ok((free, TOTAL, TRACKED, 0, 0)))?;
        bank.cache_tick();
        let obs1 = observe_completed_cycle_sampled_for_test(
            dev,
            "completed_cycle",
            &step1,
            || Ok((free, TOTAL, TRACKED, 0, 0)),
        )?;
        obs1.validate_census_step(1, 0, false)?;
        assert_eq!(obs1.step_arena_growth_bytes, 2 * MIB);
        assert_eq!(obs1.capture_delta_attribution, CaptureDeltaAttribution::IsolatedSingleCapture);
        assert_eq!(
            obs1.isolated_single_capture_delta_bytes,
            Some(5 * MIB),
            "completed_cycle isolated delta must match settled physical share, not credit-reduced charged delta"
        );

        // Case 2: full credit (`credit = 4 MiB` > `physical_growth = 2 MiB`), so `step_growth = 0`.
        set_failed_measurement_credit_for_test(dev, 4 * MIB);
        let step2 = diagnostic_step_begin_for_test(dev, "w1_base:credit_full:capture")?;
        let t2 = bank.cache_ticket(&"seg=1 rows=1".into(), false, None).unwrap();
        let id2 = t2.id();
        bank.cache_commit("seg=1 rows=1".into(), 2, t2, 12, 1, false);
        free -= 2 * MIB;
        observe_isolated_capture_sampled_for_test(dev, id2, || Ok((free, TOTAL, TRACKED, 0, 0)))?;
        bank.cache_tick();
        let obs2 = observe_completed_cycle_sampled_for_test(
            dev,
            "completed_cycle",
            &step2,
            || Ok((free, TOTAL, TRACKED, 0, 0)),
        )?;
        obs2.validate_census_step(1, 0, false)?;
        assert_eq!(obs2.step_arena_growth_bytes, 0);
        assert_eq!(obs2.capture_delta_attribution, CaptureDeltaAttribution::IsolatedSingleCapture);
        assert_eq!(obs2.isolated_single_capture_delta_bytes, Some(2 * MIB));

        let detached = detach_diagnostic_observer(dev).unwrap();
        assert_eq!(detached.stats().largest_isolated_single_capture_growth_bytes, Some(5 * MIB));

        let rows = lines_of(&buf);
        let iso_rows: Vec<_> = rows.iter().filter(|r| r["record_kind"] == "isolated_capture").collect();
        let cycle_rows: Vec<_> = rows.iter().filter(|r| r["record_kind"] == "completed_cycle").collect();
        assert_eq!(iso_rows.len(), 2);
        assert_eq!(cycle_rows.len(), 2);
        assert_eq!(iso_rows[0]["isolated_single_capture_delta_bytes"], 5 * MIB);
        assert_eq!(cycle_rows[0]["isolated_single_capture_delta_bytes"], 5 * MIB);
        assert_eq!(iso_rows[1]["isolated_single_capture_delta_bytes"], 2 * MIB);
        assert_eq!(cycle_rows[1]["isolated_single_capture_delta_bytes"], 2 * MIB);
        Ok(())
    }

    #[test]
    fn isolated_capture_ignores_absent_id_while_other_capture_pending_and_keeps_aggregate_fallback() -> Result<()> {
        const MIB: u64 = 1 << 20;
        const TOTAL: u64 = 96 << 30;
        const TRACKED: u64 = 40 << 30;

        let dev = -324_012;
        let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
        bank.attach_device_for_test(dev, 4 << 30, moe_site())?;
        let buf = SharedBuf::default();
        attach_diagnostic_observer(
            dev,
            DiagnosticObserver::with_writer(test_config(dev, true), Box::new(buf.clone())),
        )?;

        let mut free = TOTAL - TRACKED - (500 * MIB);
        observe_seed_sampled_for_test(dev, || Ok((free, TOTAL, TRACKED, 0, 0)))?;

        // 1. Commit `id_other` so it is pending, then ask to isolate an absent id.
        let t_other = bank.cache_ticket(&"seg=0 rows=1".into(), false, None).unwrap();
        let id_other = t_other.id();
        bank.cache_commit("seg=0 rows=1".into(), 1, t_other, 16, 1, false);
        let absent_id = id_other.wrapping_add(999);
        let state_before = seed_accounting_state_for_test(dev);

        observe_isolated_capture_sampled_for_test(dev, absent_id, || {
            panic!("sample must not be called when requested capture id is not pending");
        })?;

        // `id_other` must remain pending; no observer state or isolated attribution may be polluted.
        assert_eq!(pending_capture_ids_for_test(dev), vec![id_other]);
        assert_eq!(seed_accounting_state_for_test(dev), state_before);
        let rows_after_absent = lines_of(&buf);
        assert!(
            rows_after_absent.iter().all(|r| r["record_kind"] != "isolated_capture"),
            "absent id must not emit an isolated_capture record for an unrelated pending capture"
        );

        // Now legitimately isolate `id_other` and verify it settles cleanly.
        free -= 3 * MIB;
        observe_isolated_capture_sampled_for_test(dev, id_other, || Ok((free, TOTAL, TRACKED, 0, 0)))?;
        assert!(pending_capture_ids_for_test(dev).is_empty());

        // 2. When `id_a` IS pending alongside `id_b`, isolating `id_a` still uses the
        // multi-capture aggregate fallback and refuses single-capture attribution.
        let t_a = bank.cache_ticket(&"seg=1 rows=1".into(), false, None).unwrap();
        let id_a = t_a.id();
        bank.cache_commit("seg=1 rows=1".into(), 2, t_a, 12, 1, false);
        let t_b = bank.cache_ticket(&"seg=2 rows=1".into(), false, None).unwrap();
        let id_b = t_b.id();
        bank.cache_commit("seg=2 rows=1".into(), 3, t_b, 12, 1, false);
        assert_eq!(pending_capture_ids_for_test(dev), vec![id_a, id_b]);

        free -= 6 * MIB;
        observe_isolated_capture_sampled_for_test(dev, id_a, || Ok((free, TOTAL, TRACKED, 0, 0)))?;
        assert!(pending_capture_ids_for_test(dev).is_empty());

        let detached = detach_diagnostic_observer(dev).unwrap();
        let stats = detached.stats();
        assert_eq!(stats.isolated_capture_count, 1);
        assert_eq!(stats.multi_capture_refused_settlements, 1);
        assert!(stats.any_unisolated_capture);
        assert_eq!(stats.largest_isolated_single_capture_growth_bytes, None);

        let rows = lines_of(&buf);
        let iso_rows: Vec<_> = rows.iter().filter(|r| r["record_kind"] == "isolated_capture").collect();
        assert_eq!(iso_rows.len(), 2);
        assert_eq!(iso_rows[0]["graph_owner_id"], id_other);
        assert_eq!(iso_rows[0]["capture_delta_attribution"], "isolated_single_capture");
        assert_eq!(iso_rows[0]["isolated_single_capture_delta_bytes"], 3 * MIB);
        assert_eq!(iso_rows[1]["settled_count"], 2);
        assert_eq!(iso_rows[1]["capture_delta_attribution"], "multi_capture_aggregate_refused");
        assert!(iso_rows[1]["isolated_single_capture_delta_bytes"].is_null());
        Ok(())
    }
}
