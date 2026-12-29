//! Pure cold-component placement. Budgets already exclude experts and fixed LM state.
use super::{Hint, MediaMode};
use cuteafd_loader_placement::placement::planner::ResolvedPlan;
use serde::Serialize;

const GIB: u64 = 1 << 30;

/// SM121 tower free-memory delta was 2,670,125,056 bytes for a 1,587,976,256-byte
/// ledger. The retained 1.25 GiB includes CUDA context/modules, the media BLAS
/// handle and the historical margin; do not stack a separate Spark media BLAS
/// owner. Replace it with measured selected owners in #1568.
pub const V41_SPARK_CUDA_OVERHEAD_BYTES: u64 = 5 * GIB / 4;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum EncoderKind {
    Off,
    Rtx { gpu: usize },
    Spark { rank: usize },
    SparkIdle { host: String },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EncoderPlacement {
    pub kind: EncoderKind,
    pub weights: u64,
    pub scratch: u64,
    /// Additional Spark copies; `kind` is the first replica.
    pub replicas: Vec<usize>,
    pub reason: String,
    pub shortfall: u64,
}
impl EncoderPlacement {
    pub fn vision_on(&self) -> bool {
        self.kind != EncoderKind::Off
    }

    pub fn admitted_bytes(&self) -> u64 {
        if self.kind == EncoderKind::Off { 0 } else { self.weights.saturating_add(self.scratch) }
    }
    pub fn spark_ranks(&self) -> Vec<usize> {
        match self.kind {
            EncoderKind::Spark { rank } => std::iter::once(rank).chain(self.replicas.iter().copied()).collect(),
            _ => Vec::new(),
        }
    }

    /// Record why `auto` runs without the vision tower. Bytes appear only if the solver knows them exactly.
    pub fn declined(&mut self, solved: &ResolvedPlan) {
        self.reason = format!("{NO_ROOM} beside the KV pool floor");
        if let Some((why, missing)) = solved.encoder_diagnostics.first() {
            self.reason = format!("{}: {why}", self.reason);
            self.shortfall = *missing;
        }
    }

    /// Whether `auto` turned this tower off for lack of memory.
    pub fn turned_off(&self) -> bool {
        !self.vision_on() && (self.shortfall > 0 || self.reason.starts_with(NO_ROOM))
    }

    /// What to tell the user then. The reason names the missing bytes if they are known.
    pub fn auto_off_hint(&self, option: &str) -> Hint {
        Hint { what: format!("{option}=auto turned the tower off: {}", self.reason),
            how: format!("Free memory; or {option}=spark with a Spark that has room, if the model can place its tower there; \
                or a smaller KV pool (KV_MIN_TOKENS, POOL_TOKENS) or KV format; or fewer DECODE_ROWS or PREFILL_ROWS.") }
    }
}

/// How the reason of a tower that `auto` turned off begins.
pub const NO_ROOM: &str = "no tower placement fits";

/// The candidate the solver chose. If `auto` chose to run without the tower, it carries why.
pub fn admitted(candidates: &[EncoderPlacement], solved: &ResolvedPlan) -> Option<EncoderPlacement> {
    let mut chosen = candidates.get(solved.decisions.encoder?)?.clone();
    if !chosen.vision_on() && candidates.iter().any(EncoderPlacement::vision_on) {
        chosen.declined(solved);
    }
    Some(chosen)
}

/// `candidates`, and for `auto` the choice to run without the tower. A card is always among them, even one too small
/// for the tower: the solver says what is missing only for placements it was offered.
pub fn candidates_or_off(request: &EncoderRequest, hardware: &EncoderHardware) -> Vec<EncoderPlacement> {
    let mut all = candidates(request, hardware);
    if request.mode == MediaMode::Auto && request.weights > 0 {
        if !all.iter().any(|tower| matches!(tower.kind, EncoderKind::Rtx { .. })) {
            all.extend(candidates(&EncoderRequest { mode: MediaMode::Rtx(None), ..request.clone() }, hardware));
        }
        all.push(encoder_placement(MediaMode::Off, hardware, 0, 0, 1));
    }
    all
}

/// The solver's options for an ordered candidate list; a recipe that places the vision and audio
/// towers together lists both, vision first. Candidates that differ only in their RTX share one
/// preference: the solver takes the RTX that leaves the most memory free, and the list order on a tie.
pub fn solver_options<'a, const N: usize>(candidates: impl IntoIterator<Item = [&'a EncoderPlacement; N]>)
    -> Vec<cuteafd_loader_placement::placement::planner::EncoderOption> {
    let mut homes = Vec::new();
    candidates.into_iter().enumerate().map(|(index, towers)| {
        homes.push(towers.map(|tower| (match &tower.kind {
            EncoderKind::Rtx { .. } => EncoderKind::Rtx { gpu: 0 },
            kind => kind.clone(),
        }, tower.replicas.clone())));
        cuteafd_loader_placement::placement::planner::EncoderOption { vision_on: towers[0].vision_on(),
            preference: homes.iter().position(|home| *home == homes[index]).expect("own home") }
    }).collect()
}
#[derive(Clone, Debug)]
pub struct EncoderGpuBudget {
    pub free_bytes: u64,
    /// Reservation for the requested KV target, not the opportunistic final pool.
    pub kv_target_bytes: u64,
}
#[derive(Clone, Debug)]
pub struct EncoderSparkBudget {
    pub rank: usize,
    pub host: String,
    pub idle: bool,
    pub expert_bytes: u64,
    pub free_bytes: u64,
}
#[derive(Clone, Debug)]
pub struct EncoderHardware {
    pub v41: bool,
    pub gpus: Vec<EncoderGpuBudget>,
    pub sparks: Vec<EncoderSparkBudget>,
}

/// D1 is intentionally one policy line; retain Spark default until live gates pass.
pub fn default_encoder_placement(hardware: &EncoderHardware, weights: u64, scratch: u64) -> EncoderPlacement {
    encoder_placement(MediaMode::Auto, hardware, weights, scratch, 1)
}

/// Logical RTX owner for the planner and direct serving defaults. Explicit
/// indices are validated by the caller against its own device namespace.
pub fn rtx_encoder_gpu(mode: MediaMode, v41: bool, gpus: usize) -> usize {
    match mode {
        MediaMode::Rtx(Some(gpu)) => gpu,
        _ if v41 => 0,
        _ => gpus.saturating_sub(1),
    }
}

/// The RTX the tower can run on, in the fixed order that breaks ties. It never looks at free memory.
fn rtx_order(mode: MediaMode, hardware: &EncoderHardware) -> Vec<usize> {
    let preferred = rtx_encoder_gpu(mode, hardware.v41, hardware.gpus.len());
    let mut indices: Vec<_> = (0..hardware.gpus.len())
        .filter(|&gpu| !matches!(mode, MediaMode::Rtx(Some(chosen)) if chosen != gpu)).collect();
    indices.sort_by_key(|&gpu| (gpu != preferred, gpu));
    indices
}

/// The RTX with the most memory left when everything but the tower is planned.
fn emptiest_rtx(mode: MediaMode, hardware: &EncoderHardware) -> Option<usize> {
    rtx_order(mode, hardware).into_iter().min_by_key(|&gpu| std::cmp::Reverse(
        i128::from(hardware.gpus[gpu].free_bytes) - i128::from(hardware.gpus[gpu].kv_target_bytes)))
}

pub fn encoder_placement(mode: MediaMode, hardware: &EncoderHardware, weights: u64, scratch: u64, copies: usize) -> EncoderPlacement {
    let required = weights.saturating_add(scratch);
    let off = |reason: &str, shortfall| EncoderPlacement {
        kind: EncoderKind::Off, weights: 0, scratch: 0, replicas: vec![], reason: reason.into(), shortfall,
    };
    if mode == MediaMode::Off || weights == 0 { return off("disabled or no checkpoint tower", 0); }
    let spark_overhead = if hardware.v41 { V41_SPARK_CUDA_OVERHEAD_BYTES } else { 0 };
    let spark_required = required.saturating_add(spark_overhead);
    let make = |kind, replicas, reason: &str| {
        let overhead = if matches!(&kind, EncoderKind::Spark { .. } | EncoderKind::SparkIdle { .. }) { spark_overhead } else { 0 };
        EncoderPlacement {
            kind, weights, scratch: scratch.saturating_add(overhead), replicas, reason: reason.into(), shortfall: 0,
        }
    };
    let mut sparks: Vec<_> = hardware.sparks.iter()
        .filter(|s| s.free_bytes >= spark_required.saturating_add(GIB))
        .collect();
    sparks.sort_by_key(|s| (!s.idle, s.expert_bytes, std::cmp::Reverse(s.free_bytes), s.rank));
    if matches!(mode, MediaMode::Auto | MediaMode::Spark(_)) {
        if let MediaMode::Spark(Some(rank)) = mode {
            if let Some(index) = sparks.iter().position(|s| s.rank == rank) { sparks.swap(0, index); }
            else { sparks.clear(); }
        }
        if sparks.len() >= copies.max(1) {
            let first = sparks[0];
            if first.idle && copies <= 1 {
                return make(EncoderKind::SparkIdle { host: first.host.clone() }, vec![], "idle Spark: no expert interference");
            }
            return make(EncoderKind::Spark { rank: first.rank }, sparks.iter().skip(1).take(copies.saturating_sub(1)).map(|s| s.rank).collect(),
                "Spark: lightest expert slice, then most free memory; tower + scratch + 1 GiB admitted");
        }
        if matches!(mode, MediaMode::Spark(_)) {
            let room = hardware.sparks.iter().map(|s| s.free_bytes).max().unwrap_or(0);
            return off("requested Spark encoder/replicas unavailable", spark_required.saturating_add(GIB).saturating_sub(room));
        }
    }
    if let Some(index) = emptiest_rtx(mode, hardware) {
        let gpu = &hardware.gpus[index];
        if gpu.free_bytes >= required.saturating_add(gpu.kv_target_bytes) {
            return make(EncoderKind::Rtx { gpu: index }, vec![], "RTX: KV target preserved after tower + scratch admission");
        }
        return off("tower would reduce the requested KV target", required.saturating_add(gpu.kv_target_bytes).saturating_sub(gpu.free_bytes));
    }
    off("requested RTX device absent", required)
}

/// A native tower request. Candidate reservations are tested by the owner's
/// complete placement solver, never against optional-expert leftovers.
#[derive(Clone, Debug)]
pub struct EncoderRequest {
    pub mode: MediaMode,
    pub weights: u64,
    pub scratch: u64,
    pub copies: usize,
}

pub fn candidates(request: &EncoderRequest, hardware: &EncoderHardware) -> Vec<EncoderPlacement> {
    if request.mode == MediaMode::Off || request.weights == 0 {
        return vec![encoder_placement(MediaMode::Off, hardware, 0, 0, 1)];
    }
    let mut result = Vec::new();
    let make = |kind, replicas, reason: &str| EncoderPlacement {
        scratch: request.scratch + if hardware.v41 && matches!(kind, EncoderKind::Spark { .. }) {
            V41_SPARK_CUDA_OVERHEAD_BYTES } else { 0 },
        weights: request.weights, kind, replicas, reason: reason.into(), shortfall: 0,
    };
    if matches!(request.mode, MediaMode::Auto | MediaMode::Spark(_)) {
        let required = request.weights.saturating_add(request.scratch)
            .saturating_add(if hardware.v41 { V41_SPARK_CUDA_OVERHEAD_BYTES } else { 0 });
        let mut ranks = hardware.sparks.iter().filter(|spark| spark.free_bytes >= required).collect::<Vec<_>>();
        ranks.sort_by_key(|s| (!s.idle, s.expert_bytes, std::cmp::Reverse(s.free_bytes), s.rank));
        if let MediaMode::Spark(Some(rank)) = request.mode {
            if let Some(index) = ranks.iter().position(|s| s.rank == rank) { ranks.swap(0, index); }
            else { ranks.clear(); }
        }
        // Enumerate replica sets once, retaining the explicitly requested lead.
        let copies = request.copies.max(1);
        for mask in 1usize..(1usize << ranks.len()) {
            if mask.count_ones() as usize != copies { continue; }
            if matches!(request.mode, MediaMode::Spark(Some(_))) && mask & 1 == 0 { continue; }
            let selected = ranks.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, s)| s.rank).collect::<Vec<_>>();
            result.push(make(EncoderKind::Spark { rank: selected[0] }, selected[1..].to_vec(),
                "Spark: lightest expert slice, then most free memory; exact tower + scratch ledger admitted"));
        }
    }
    if matches!(request.mode, MediaMode::Auto | MediaMode::Rtx(_)) {
        let required = request.weights.saturating_add(request.scratch);
        for gpu in rtx_order(request.mode, hardware) {
            if request.mode != MediaMode::Auto
                || hardware.gpus[gpu].free_bytes >= required.saturating_add(hardware.gpus[gpu].kv_target_bytes) {
                result.push(make(EncoderKind::Rtx { gpu }, Vec::new(),
                    "RTX candidate: tower + scratch reserved by admission"));
            }
        }
    }
    result
}

#[derive(Debug, thiserror::Error)]
#[error("{reason}; exact ledger shortfall {shortfall} bytes")]
pub struct EncoderAdmissionError {
    pub reason: String,
    pub shortfall: u64,
}

/// Return the actual successful solve with its reservations. Candidates follow
/// a fixed order and stop at the first fit; no second solve can choose a new
/// topology or silently refund a tower. Auto's final Off candidate is considered
/// only after every native placement has failed the complete solve.
pub fn admit_encoders<T>(requests: &[EncoderRequest], hardware: &EncoderHardware,
    mut solve: impl FnMut(&[EncoderPlacement]) -> anyhow::Result<T>)
    -> anyhow::Result<(Vec<EncoderPlacement>, T)> {
    fn visit<T>(requests: &[EncoderRequest], hardware: &EncoderHardware, index: usize,
        selected: &mut Vec<EncoderPlacement>,
        solve: &mut impl FnMut(&[EncoderPlacement]) -> anyhow::Result<T>) -> anyhow::Result<T> {
        if index == requests.len() { return solve(selected); }
        let request = &requests[index];
        let hardware_base = hardware;
        let mut hardware = hardware.clone();
        for placement in selected.iter() {
            if let EncoderKind::Rtx { gpu } = placement.kind {
                hardware.gpus[gpu].free_bytes = hardware.gpus[gpu].free_bytes.saturating_sub(placement.admitted_bytes());
            }
            for rank in placement.spark_ranks() {
                if let Some(spark) = hardware.sparks.iter_mut().find(|spark| spark.rank == rank) {
                    spark.free_bytes = spark.free_bytes.saturating_sub(placement.admitted_bytes());
                }
            }
        }
        let mut reasons = Vec::new();
        for candidate in candidates(request, &hardware) {
            selected.push(candidate);
            match visit(requests, hardware_base, index + 1, selected, solve) {
                Ok(result) => return Ok(result),
                Err(error) => reasons.push(format!("{:?}: {error:#}", selected[index].kind)),
            }
            selected.truncate(index);
        }
        let required = request.weights.saturating_add(request.scratch);
        let mut shortfalls = Vec::new();
        if matches!(request.mode, MediaMode::Auto | MediaMode::Spark(_)) {
            let spark_required = required.saturating_add(if hardware.v41 { V41_SPARK_CUDA_OVERHEAD_BYTES } else { 0 });
            let mut deficits = hardware.sparks.iter().map(|spark|
                (spark.rank, spark_required.saturating_sub(spark.free_bytes))).collect::<Vec<_>>();
            deficits.sort_by_key(|(_, deficit)| *deficit);
            let copies = request.copies.max(1);
            let lead = if let MediaMode::Spark(Some(rank)) = request.mode {
                deficits.iter().position(|(candidate, _)| *candidate == rank)
                    .map(|index| deficits.remove(index).1)
            } else { Some(0) };
            let remaining = copies - usize::from(matches!(request.mode, MediaMode::Spark(Some(_))));
            let deficit = if deficits.len() >= remaining {
                lead.map(|lead| lead.max(if remaining == 0 { 0 } else { deficits[remaining - 1].1 }))
            } else { None };
            shortfalls.push(("requested Spark encoder/replicas unavailable", deficit.unwrap_or(spark_required)));
        }
        if matches!(request.mode, MediaMode::Auto | MediaMode::Rtx(_)) {
            let gpu = emptiest_rtx(request.mode, &hardware).map(|index| &hardware.gpus[index]);
            shortfalls.push(gpu.map_or(("requested RTX device absent", required), |gpu|
                ("tower would reduce the requested KV target",
                    required.saturating_add(gpu.kv_target_bytes).saturating_sub(gpu.free_bytes))));
        }
        let (diagnostic_reason, shortfall) = shortfalls.into_iter().min_by_key(|(_, bytes)| *bytes)
            .unwrap_or(("disabled or no checkpoint tower", 0));
        let diagnostic = EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0,
            replicas: Vec::new(), reason: diagnostic_reason.into(), shortfall };
        let reason = if reasons.is_empty() { diagnostic.reason.clone() }
            else { format!("no native tower candidate fits the pool floor: {}", reasons.join("; ")) };
        if request.mode == MediaMode::Auto {
            selected.push(EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0,
                replicas: Vec::new(), reason, shortfall: diagnostic.shortfall });
            visit(requests, hardware_base, index + 1, selected, solve)
        } else { Err(EncoderAdmissionError { reason, shortfall: diagnostic.shortfall }.into()) }
    }
    let mut selected = Vec::new();
    let result = visit(requests, hardware, 0, &mut selected, &mut solve)?;
    Ok((selected, result))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hw(gpus: usize, sparks: usize, gib: u64) -> EncoderHardware {
        EncoderHardware { v41: false, gpus: (0..gpus).map(|_| EncoderGpuBudget { free_bytes: gib * GIB, kv_target_bytes: 8 * GIB }).collect(),
            sparks: (0..sparks).map(|rank| EncoderSparkBudget { rank, host: format!("spark{rank}"), idle: false, expert_bytes: (10 - rank as u64) * GIB, free_bytes: 20 * GIB }).collect() }
    }
    /// A tower larger than the card is still offered there, or the solver could not say what is missing.
    #[test]
    fn auto_offers_a_card_that_is_too_small() {
        let kinds = |mode, gib| candidates_or_off(&EncoderRequest { mode, weights: 5 * GIB, scratch: GIB, copies: 1 }, &hw(1, 0, gib))
            .into_iter().map(|tower| tower.kind).collect::<Vec<_>>();
        for gib in [2, 10, 96] {
            assert_eq!(kinds(MediaMode::Auto, gib), [EncoderKind::Rtx { gpu: 0 }, EncoderKind::Off], "{gib} GiB");
        }
        assert_eq!(kinds(MediaMode::Off, 96), [EncoderKind::Off]);
    }

    /// `resolve_encoder` sets the audio mode to off along with the tower. The plan says so all the same, and leaves
    /// out the bytes: that layout's pool would take some of any added memory first.
    #[test]
    fn a_declined_audio_tower_is_named_after_its_mode_became_off() {
        use crate::plan::{deployment::tests::minimal_report, layout::{resolve_encoder, LayoutOptions, Towers}};
        use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
        for (mode, hinted) in [(MediaMode::Auto, true), (MediaMode::Off, false)] {
            let mut report = minimal_report("mimo_v2", 0);
            report.audio = mode;
            let towers = Towers { name: "test", vision: Ok((0, 0)), v41: false, audio: Ok((4 * GIB, GIB)) };
            let mut card = [DeviceLayout { kind: DeviceKind::Rtx, index: 0, capacity_bytes: 3 * GIB, worker_budget_bytes: 0,
                kv_tokens: 0, items: vec![] }];
            resolve_encoder(&mut report, &towers, &mut card, &mut [], &[0], &LayoutOptions::default(), &mut Vec::new());
            assert_eq!(report.audio, MediaMode::Off);
            report.hint_declined_towers();
            let said = report.hints.iter().filter(|hint| hint.what.starts_with("AUDIO=auto turned the tower off")).collect::<Vec<_>>();
            assert_eq!(said.len(), usize::from(hinted), "{:?}", report.hints);
            assert!(said.iter().all(|hint| !hint.what.contains("bytes")), "{said:?}");
            assert_eq!(report.hints.len(), said.len());
        }
    }

    #[test]
    fn rtx_default_owner_matches_placement_policy() {
        for gpus in [1, 2] {
            for mode in [MediaMode::Auto, MediaMode::Rtx(None), MediaMode::Rtx(Some(0))] {
                for v41 in [false, true] {
                    let mut hardware = hw(gpus, 0, 96);
                    hardware.v41 = v41;
                    assert_eq!(encoder_placement(mode, &hardware, GIB, GIB, 1).kind,
                        EncoderKind::Rtx { gpu: rtx_encoder_gpu(mode, v41, gpus) });
                }
            }
        }
    }

    #[test]
    fn g9_hardware_matrix_and_fallback() {
        for (gpus, gib) in [(1, 96), (2, 96), (1, 32)] {
            assert_eq!(default_encoder_placement(&hw(gpus, 2, gib), 2 * GIB, GIB).kind, EncoderKind::Spark { rank: 1 });
            assert_eq!(default_encoder_placement(&hw(gpus, 0, gib), 2 * GIB, GIB).kind, EncoderKind::Rtx { gpu: gpus - 1 });
        }
        let mut h = hw(2, 2, 96);
        for s in &mut h.sparks { s.free_bytes = GIB; }
        assert_eq!(default_encoder_placement(&h, 2 * GIB, GIB).kind, EncoderKind::Rtx { gpu: 1 });
        h.gpus[1].free_bytes = 9 * GIB;
        assert_eq!(default_encoder_placement(&h,2*GIB,GIB).kind,EncoderKind::Rtx {gpu:0});
        h.gpus[0].free_bytes = 9 * GIB;
        let off = default_encoder_placement(&h, 2 * GIB, GIB);
        assert_eq!(off.kind, EncoderKind::Off);
        assert_eq!(off.shortfall, 2 * GIB);
        h.v41 = true;
        h.gpus[0].free_bytes = 96*GIB;
        assert_eq!(default_encoder_placement(&h, 2 * GIB, GIB).kind, EncoderKind::Rtx { gpu: 0 });
        h.sparks[0].free_bytes = 20 * GIB;
        assert_eq!(default_encoder_placement(&h, 2 * GIB, GIB).kind, EncoderKind::Spark { rank: 0 });
    }
    #[test]
    fn v41_spark_charges_measured_cuda_overhead_before_guard() {
        let mut h = hw(1, 1, 96);
        h.v41 = true;
        let ledger = 1_587_976_256;
        let admitted = ledger + V41_SPARK_CUDA_OVERHEAD_BYTES;
        h.sparks[0].free_bytes = admitted + GIB - 1;
        assert_eq!(default_encoder_placement(&h, ledger, 0).kind, EncoderKind::Rtx { gpu: 0 });
        assert_eq!(encoder_placement(MediaMode::Spark(None), &h, ledger, 0, 1).shortfall, 1);
        h.sparks[0].free_bytes += 1;
        let spark = default_encoder_placement(&h, ledger, 0);
        assert_eq!(spark.kind, EncoderKind::Spark { rank: 0 });
        assert_eq!(spark.admitted_bytes(), admitted);
        assert!(admitted > 2_670_125_056);
    }
    #[test]
    fn independent_audio_placement_sees_vision_reservation_and_preserves_kv() {
        let mut h = hw(2, 2, 96);
        for spark in &mut h.sparks { spark.expert_bytes = 80 * GIB; }
        let vision = encoder_placement(MediaMode::Auto, &h, 2 * GIB, GIB, 1);
        assert_eq!(vision.kind, EncoderKind::Spark { rank: 0 });
        h.sparks[0].free_bytes -= vision.admitted_bytes();
        let audio = encoder_placement(MediaMode::Auto, &h, 3 * GIB, 2 * GIB, 1);
        assert_eq!(audio.kind, EncoderKind::Spark { rank: 1 });
        assert_eq!(encoder_placement(MediaMode::Off, &h, 3 * GIB, 2 * GIB, 1).admitted_bytes(), 0);
        for spark in &mut h.sparks { spark.free_bytes = 6 * GIB - 1; }
        assert_eq!(encoder_placement(MediaMode::Auto, &h, 3 * GIB, 2 * GIB, 1).kind, EncoderKind::Rtx { gpu: 1 });
        h.gpus[1].free_bytes = 13 * GIB - 1;
        assert_eq!(encoder_placement(MediaMode::Auto,&h,3*GIB,2*GIB,1).kind,EncoderKind::Rtx {gpu:0});
        h.gpus[0].free_bytes = 13*GIB-1;
        assert_eq!(encoder_placement(MediaMode::Auto, &h, 3 * GIB, 2 * GIB, 1).shortfall, 1);
        assert_eq!(encoder_placement(MediaMode::Spark(None), &h, 3 * GIB, 2 * GIB, 1).shortfall, 1);
    }
    #[test]
    fn idle_explicit_replicas_and_off() {
        let mut h = hw(2, 4, 96);
        h.sparks[0].idle = true;
        assert_eq!(default_encoder_placement(&h, GIB, GIB).kind, EncoderKind::SparkIdle { host: "spark0".into() });
        assert_eq!(encoder_placement(MediaMode::Spark(Some(2)), &h, GIB, GIB, 1).kind, EncoderKind::Spark { rank: 2 });
        let p = encoder_placement(MediaMode::Auto, &h, GIB, GIB, 4);
        assert_eq!(p.spark_ranks(), vec![0, 3, 2, 1]);
        assert_eq!(encoder_placement(MediaMode::Off, &h, GIB, GIB, 1).admitted_bytes(), 0);
        assert_eq!(encoder_placement(MediaMode::Rtx(Some(5)), &h, GIB, GIB, 1).kind, EncoderKind::Off);
    }
    #[test]
    fn implicit_rtx_uses_post_reservation_headroom_without_changing_spark_auto() {
        let mut h = hw(2,1,96);
        h.gpus[0].free_bytes = 80*GIB;
        h.gpus[1].free_bytes = 90*GIB;
        h.gpus[1].kv_target_bytes = 30*GIB;
        assert_eq!(encoder_placement(MediaMode::Rtx(None),&h,2*GIB,GIB,1).kind,EncoderKind::Rtx {gpu:0});
        assert_eq!(encoder_placement(MediaMode::Rtx(Some(1)),&h,2*GIB,GIB,1).kind,EncoderKind::Rtx {gpu:1});
        let request = EncoderRequest {mode:MediaMode::Auto,weights:2*GIB,scratch:GIB,copies:1};
        let choices = candidates(&request,&h);
        assert_eq!(choices.iter().map(|c| c.kind.clone()).collect::<Vec<_>>(),
            vec![EncoderKind::Spark {rank:0},EncoderKind::Rtx {gpu:1},EncoderKind::Rtx {gpu:0}]);
        assert!(choices.iter().all(|c| c.admitted_bytes()==3*GIB && c.replicas.is_empty()));
        let explicit = EncoderRequest {mode:MediaMode::Rtx(Some(1)),..request.clone()};
        assert_eq!(candidates(&explicit,&h).len(),1);
        let (selected,()) = admit_encoders(&[request],&h,|selected| {
            anyhow::ensure!(selected[0].kind==EncoderKind::Rtx {gpu:0},"retry preferred device");Ok(())
        }).unwrap();
        assert_eq!(selected[0].kind,EncoderKind::Rtx {gpu:0});
    }

    #[test]
    fn native_trials_reuse_first_success_in_deterministic_order() {
        let hardware = hw(2, 2, 96);
        let requests = [EncoderRequest { mode: MediaMode::Auto, weights: GIB, scratch: GIB, copies: 1 }];
        let mut visited = Vec::new();
        let (selected, token) = admit_encoders(&requests, &hardware, |selected| {
            visited.push(selected[0].kind.clone());
            anyhow::ensure!(selected[0].kind == EncoderKind::Rtx { gpu: 1 }, "Spark unavailable");
            Ok(37)
        }).unwrap();
        assert_eq!(visited, vec![EncoderKind::Spark { rank: 1 }, EncoderKind::Spark { rank: 0 }, EncoderKind::Rtx { gpu: 1 }]);
        assert_eq!(selected[0].kind, EncoderKind::Rtx { gpu: 1 });
        assert_eq!(token, 37);
    }

    #[test]
    fn auto_target_pruning_uses_one_off_solve() {
        let hardware = hw(1, 0, 9);
        let requests = [EncoderRequest { mode: MediaMode::Auto, weights: GIB, scratch: GIB, copies: 1 }];
        let mut calls = 0;
        let (selected, ()) = admit_encoders(&requests, &hardware, |selected| {
            calls += 1;
            assert_eq!(selected[0].kind, EncoderKind::Off);
            Ok(())
        }).unwrap();
        assert_eq!(calls, 1);
        assert_eq!(selected[0].shortfall, GIB);
        assert_eq!(selected[0].reason, "tower would reduce the requested KV target");
    }

    #[test]
    fn native_spark_trials_use_exact_ledger_at_capacity_boundary() {
        let mut hardware = hw(0, 1, 0);
        let requests = [EncoderRequest { mode: MediaMode::Spark(None), weights: 5, scratch: 2, copies: 1 }];
        hardware.sparks[0].free_bytes = 7;
        let (selected, ()) = admit_encoders(&requests, &hardware, |selected| {
            assert_eq!(selected[0].admitted_bytes(), 7);
            Ok(())
        }).unwrap();
        assert_eq!(selected[0].kind, EncoderKind::Spark { rank: 0 });
        hardware.sparks[0].free_bytes = 6;
        let mut calls = 0;
        let error = admit_encoders(&requests, &hardware, |_| { calls += 1; Ok(()) }).unwrap_err();
        assert_eq!(error.downcast_ref::<EncoderAdmissionError>().unwrap().shortfall, 1);
        assert!(error.to_string().contains("exact ledger shortfall 1 bytes"), "{error}");
        assert_eq!(calls, 0);
        let requests = [EncoderRequest { mode: MediaMode::Auto, ..requests[0].clone() }];
        let (selected, ()) = admit_encoders(&requests, &hardware, |_| Ok(())).unwrap();
        assert_eq!(selected[0].kind, EncoderKind::Off);
        assert_eq!(selected[0].shortfall, 1);
    }

    #[test]
    fn mixed_trials_charge_prior_modality_once_and_backtrack_without_panicking() {
        let mut hardware = hw(1, 2, 96);
        for spark in &mut hardware.sparks { spark.free_bytes = 6 * GIB; spark.expert_bytes = 0; }
        let requests = [EncoderRequest { mode: MediaMode::Auto, weights: 2 * GIB, scratch: GIB, copies: 1 },
            EncoderRequest { mode: MediaMode::Auto, weights: 2 * GIB, scratch: GIB, copies: 1 }];
        let (selected, ()) = admit_encoders(&requests, &hardware, |selected| {
            anyhow::ensure!(selected[0].kind == EncoderKind::Spark { rank: 1 }, "retry first tower");
            anyhow::ensure!(selected[1].kind == EncoderKind::Spark { rank: 0 },
                "complete worker solve requires expert room beside both towers");
            Ok(())
        }).unwrap();
        assert_eq!(selected[0].kind, EncoderKind::Spark { rank: 1 });
        assert_eq!(selected[1].kind, EncoderKind::Spark { rank: 0 });
        let failure = admit_encoders::<()>(&requests, &hardware, |_| anyhow::bail!("no capacity"));
        assert!(failure.unwrap_err().to_string().contains("no capacity"));
    }

    #[test]
    fn rtx_candidates_ignore_free_memory_and_share_one_preference() {
        let mut h = hw(2, 1, 96);
        let request = |mode| EncoderRequest { mode, weights: 2 * GIB, scratch: GIB, copies: 1 };
        for free in [[96, 96], [97, 96], [96, 97], [20, 96]] {
            for (gpu, gib) in free.into_iter().enumerate() { h.gpus[gpu].free_bytes = gib * GIB; }
            let auto = candidates(&request(MediaMode::Auto), &h);
            assert_eq!(auto.iter().map(|c| c.kind.clone()).collect::<Vec<_>>(),
                vec![EncoderKind::Spark { rank: 0 }, EncoderKind::Rtx { gpu: 1 }, EncoderKind::Rtx { gpu: 0 }]);
            assert_eq!(solver_options(auto.iter().map(|c| [c])).iter().map(|o| o.preference).collect::<Vec<_>>(),
                vec![0, 1, 1]);
            for gpu in 0..2 {
                assert_eq!(candidates(&request(MediaMode::Rtx(Some(gpu))), &h).into_iter().map(|c| c.kind)
                    .collect::<Vec<_>>(), vec![EncoderKind::Rtx { gpu }]);
            }
        }
        assert!(candidates(&request(MediaMode::Rtx(Some(2))), &h).is_empty());
    }

    #[test]
    fn v41_prefers_spark_then_either_rtx_with_gpu_zero_breaking_ties() {
        let mut h = hw(2, 1, 96);
        h.v41 = true;
        let request = |mode| EncoderRequest { mode, weights: 2 * GIB, scratch: GIB, copies: 1 };
        let kinds = |mode, hw: &EncoderHardware| candidates(&request(mode), hw).into_iter()
            .map(|c| c.kind).collect::<Vec<_>>();
        let rtx = |gpu| EncoderKind::Rtx { gpu };
        let auto = candidates(&request(MediaMode::Auto), &h);
        assert_eq!(kinds(MediaMode::Auto, &h), vec![EncoderKind::Spark { rank: 0 }, rtx(0), rtx(1)]);
        assert_eq!(solver_options(auto.iter().map(|c| [c])).iter().map(|o| o.preference).collect::<Vec<_>>(),
            vec![0, 1, 1]);
        assert_eq!(kinds(MediaMode::Rtx(None), &h), vec![rtx(0), rtx(1)]);
        assert_eq!(encoder_placement(MediaMode::Rtx(None), &h, 2 * GIB, GIB, 1).kind, rtx(0));
        assert!(kinds(MediaMode::Rtx(Some(2)), &h).is_empty());

        h.sparks.clear();
        let tower = request(MediaMode::Auto);
        let target = h.gpus[0].kv_target_bytes + tower.weights + tower.scratch;
        for gpu in 0..2 {
            h.gpus[gpu].free_bytes = target;
            h.gpus[1 - gpu].free_bytes = target - 1;
            assert_eq!(kinds(MediaMode::Auto, &h), vec![rtx(gpu)]);
            assert_eq!(default_encoder_placement(&h, 2 * GIB, GIB).kind, rtx(gpu));
            // Explicit pins stay with the requested GPU for the full solver to admit or reject.
            let pin = MediaMode::Rtx(Some(1 - gpu));
            assert_eq!(kinds(pin, &h), vec![rtx(1 - gpu)]);
            assert_eq!(encoder_placement(pin, &h, 2 * GIB, GIB, 1).shortfall, 1);
        }
    }

    #[test]
    fn towers_placed_together_keep_the_order_of_their_different_homes() {
        let place = |kind| EncoderPlacement { kind, weights: 1, scratch: 0, replicas: vec![], reason: String::new(), shortfall: 0 };
        let (spark, first, second) = (place(EncoderKind::Spark { rank: 0 }),
            place(EncoderKind::Rtx { gpu: 0 }), place(EncoderKind::Rtx { gpu: 1 }));
        let options = solver_options([[&second, &spark], [&first, &spark], [&second, &second], [&first, &second]]);
        assert_eq!(options.iter().map(|o| o.preference).collect::<Vec<_>>(), vec![0, 0, 2, 2]);
    }

}
