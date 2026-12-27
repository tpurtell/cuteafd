//! Plan-only attention placement and the buffers required by context split.
use super::*;
use std::{fmt, str::FromStr};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionPlacement {
    #[default]
    Heads,
    Context,
    Layers,
}

impl fmt::Display for AttentionPlacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self { Self::Heads => "heads", Self::Context => "context", Self::Layers => "layers" })
    }
}

impl FromStr for AttentionPlacement {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "heads" => Ok(Self::Heads), "context" => Ok(Self::Context), "layers" => Ok(Self::Layers),
            _ => Err(format!("attention placement must be heads, context or layers (got {value:?})")),
        }
    }
}

/// `None` is auto; only auto may use the solver's memory lever.
pub fn parse(value: &str) -> Result<Option<AttentionPlacement>, String> {
    if value == "auto" { Ok(None) } else { value.parse().map(Some) }
}

/// How owned attention is distributed. Range ownership preserves the existing
/// V4.1 layout; alternating colocate groups can interleave with split KDA/GQA.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LayerOwnership {
    #[default]
    Ranges,
    /// One contiguous range per GPU; neither execution owner may be empty.
    NonemptyRanges,
    Alternating,
}

/// Legal contiguous boundaries, preserving selected colocate groups. Split-only
/// stretches contribute just one candidate because their owners are irrelevant.
pub fn owner_boundaries(groups: &[(bool, Option<u16>)], nonempty: bool) -> Vec<usize> {
    (0..=groups.len()).filter(|&k| {
        if nonempty && (!groups[..k].iter().any(|g| g.0) || !groups[k..].iter().any(|g| g.0)) { return false; }
        if k > 0 && !groups[k - 1].0 { return false; }
        !groups.iter().enumerate().any(|(i, &(selected, group))| selected && group.is_some_and(|group|
            groups.iter().enumerate().any(|(j, &(other, key))| other && key == Some(group) && (i < k) != (j < k))))
    }).collect()
}

/// Compare accepted admissions, not a partial estimate of their allocations.
/// The physical capacity breaks ties once a target or explicit pool is met.
pub fn owner_score(placed: &Placement) -> (u64, u64, u64) {
    let capacity = placed.pool_limits.0.iter().map(|r| r.max_units).min().unwrap_or(0);
    (placed.pool_tokens, placed.onboard_layers as u64, capacity)
}

/// Typed pool evidence survives mark-selection and contextual error wrappers.
pub trait OwnerAdmissionError {
    fn placement_error(&self) -> Option<&PlacementError>;
}

impl OwnerAdmissionError for PlacementError {
    fn placement_error(&self) -> Option<&PlacementError> { Some(self) }
}

impl OwnerAdmissionError for anyhow::Error {
    fn placement_error(&self) -> Option<&PlacementError> { self.downcast_ref() }
}

fn attainable_pool(error: &PlacementError) -> Option<u64> {
    match error {
        PlacementError::PoolDoesNotFit { fit, .. } => Some(*fit),
        PlacementError::BelowFloor { pool, .. } => Some(*pool),
        PlacementError::PrefixMarks { source, .. } | PlacementError::OwnerCandidates { source, .. } => attainable_pool(source),
        _ => None,
    }
}

/// Evaluate owner-specific costs before choosing a boundary. The callback builds
/// native/cache/graph inventory for these owners and runs ordinary admission with
/// those modes pinned; its payload carries the matching inventory to the caller.
/// Equal scores retain the first legal candidate. An unsupported candidate does
/// not mask another valid placement. If all fail, report the greatest attainable
/// pool and its selected-layer owner split; without pool evidence keep the first error.
pub fn solve_owners<T, E: From<PlacementError> + OwnerAdmissionError>(groups: &[(bool, Option<u16>)],
    ownership: LayerOwnership, first: u8,
    mut admit: impl FnMut(&[u8]) -> Result<(Placement, T), E>) -> Result<(Placement, T), E> {
    if first > 1 { return Err(PlacementError::Inventory("layers first GPU must be 0 or 1").into()); }
    if ownership == LayerOwnership::Alternating {
        return admit(&alternating_owners(groups.iter().copied(), first)?);
    }
    let mut best = None;
    let mut refusal = None;
    let mut best_refusal: Option<(u64, usize, usize, PlacementError)> = None;
    for boundary in owner_boundaries(groups, ownership == LayerOwnership::NonemptyRanges) {
        let owners = (0..groups.len()).map(|i| if i < boundary { first } else { 1 - first }).collect::<Vec<_>>();
        match admit(&owners) {
            Ok(candidate) => {
                let score = owner_score(&candidate.0);
                if best.as_ref().is_none_or(|(old, _)| score > *old) { best = Some((score, candidate)); }
            }
            Err(error) => {
                if let Some(source) = error.placement_error() {
                    if let Some(fit) = attainable_pool(source) {
                        if best_refusal.as_ref().is_none_or(|old| fit > old.0) {
                            let rank0 = groups.iter().zip(&owners).filter(|(group, owner)| group.0 && **owner == 0).count();
                            let rank1 = groups.iter().filter(|group| group.0).count() - rank0;
                            best_refusal = Some((fit, rank0, rank1, source.clone()));
                        }
                    }
                }
                if refusal.is_none() { refusal = Some(error); }
            }
        }
    }
    best.map(|(_, candidate)| candidate).ok_or_else(|| {
        if let Some((fit, rank0, rank1, source)) = best_refusal {
            return PlacementError::OwnerCandidates { fit, rank0, rank1, source: Box::new(source) }.into();
        }
        refusal.unwrap_or_else(|| PlacementError::Inventory("no legal layer ownership boundary").into())
    })
}

/// Pure alternating ownership of selected colocate groups, independent of
/// budgets, weight loading, expert onboarding and pool admission.
pub fn alternating_owners(groups: impl IntoIterator<Item = (bool, Option<u16>)>, first: u8)
    -> Result<Vec<u8>, PlacementError> {
    if first > 1 { return Err(PlacementError::Inventory("alternating first owner")); }
    let mut owners = std::collections::BTreeMap::new();
    let mut next = first;
    Ok(groups.into_iter().map(|(selected, group)| {
        if !selected { return 0; }
        if let Some(owner) = group.and_then(|group| owners.get(&group).copied()) { return owner; }
        let owner = next;
        next = 1 - next;
        if let Some(group) = group { owners.insert(group, owner); }
        owner
    }).collect())
}

/// Pool bytes per logical unit. A context unit is charged at half its bytes
/// on each GPU; the solver reserves an even number of units for the half pools.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvDemand {
    pub unit_bytes_whole: u64,
    pub unit_bytes_split: [u64; 2],
    /// None: this layer stays head-split (V4 C128/window, GLM Flash KDA).
    pub unit_bytes_context: Option<[u64; 2]>,
}

impl From<ModeBytes> for KvDemand {
    fn from(bytes: ModeBytes) -> Self {
        Self { unit_bytes_whole: bytes.whole, unit_bytes_split: bytes.split, unit_bytes_context: None }
    }
}

/// New context exchange payloads per row, each way. Existing attention/FFN
/// all-reduces are unchanged and are not counted here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextBuffers {
    /// Largest context layer's gathered records + keys, per logical unit.
    pub staging_unit_bytes: u64,
    /// Source tokens per staging unit (0 is treated as 1 for empty defaults).
    pub staging_unit_rows: u64,
    pub query_row_bytes: u64,
    pub partial_row_bytes: u64,
    pub candidate_row_bytes: u64,
    pub compiled_extent: u64,
    pub decode_rows: u64,
    /// Decode lanes that exchange concurrently (the gather-route prefill
    /// never uses the context exchange).
    pub lanes: u64,
    /// Per-GPU executor workspace that exists only under `context` (partials,
    /// candidate lists, program scratch, gather and commit tables), exactly as
    /// the family's engine allocates it; 0 when the family charges none.
    pub workspace_bytes: u64,
}

/// One GPU's context exchange storage, per (layer parity, lane) slot:
/// the assembled query `[rows, 2 halves, q]` and candidate lists `[rows, 2K]`
/// (own half written locally, the peer's half pushed in, both read in place
/// by the partial and merge kernels), the peer's partial of this GPU's heads,
/// and three flags of 16 B each. Shared by the solver's demand and the
/// runtime allocation (`shared/peer_split/context.rs`), so they agree to the
/// byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextExchangeLayout {
    pub slots: u64,
    pub rows: u64,
    pub query_bytes: u64,
    pub candidate_bytes: u64,
    pub partial_bytes: u64,
}

/// Exchanges per slot: q, candidates, partial.
pub const CONTEXT_EXCHANGES: u64 = 3;

impl ContextExchangeLayout {
    /// Two layer parities per lane.
    pub fn new(buffers: &ContextBuffers) -> Self {
        Self { slots: 2 * buffers.lanes, rows: buffers.decode_rows, query_bytes: buffers.query_row_bytes,
            candidate_bytes: buffers.candidate_row_bytes, partial_bytes: buffers.partial_row_bytes }
    }
    /// Assembled query rows: both GPUs' halves.
    pub fn query_row(&self) -> Option<u64> { self.query_bytes.checked_mul(2) }
    /// Assembled candidate rows: both GPUs' lists.
    pub fn candidate_row(&self) -> Option<u64> { self.candidate_bytes.checked_mul(2) }
    /// Receive bytes of one slot (query, candidates, partial), before flags.
    pub fn slot_bytes(&self) -> Option<[u64; 3]> {
        Some([self.rows.checked_mul(self.query_row()?)?, self.rows.checked_mul(self.candidate_row()?)?,
            self.rows.checked_mul(self.partial_bytes)?])
    }
    /// Flag words: four u32 per exchange per slot (sequence, send state, recv state).
    pub fn control_bytes(&self) -> Option<u64> {
        self.slots.checked_mul(CONTEXT_EXCHANGES)?.checked_mul(16)
    }
    /// Everything one GPU allocates for the exchange.
    pub fn bytes(&self) -> Option<u64> {
        let [q, c, p] = self.slot_bytes()?;
        q.checked_add(c)?.checked_add(p)?.checked_mul(self.slots)?.checked_add(self.control_bytes()?)
    }
}

impl ContextBuffers {
    /// PLAN attention placement sections 1/2: two staging parity slots and the
    /// context exchange exactly as it allocates ([`ContextExchangeLayout`]).
    pub fn demands(self) -> Result<Vec<Demand>, PlacementError> {
        let overflow = || PlacementError::Overflow("context buffers");
        let units = self.compiled_extent.div_ceil(self.staging_unit_rows.max(1));
        let staging = self.staging_unit_bytes.checked_mul(units)
            .and_then(|n| n.checked_mul(2)).ok_or_else(overflow)?;
        let exchange = ContextExchangeLayout::new(&self).bytes().ok_or_else(overflow)?;
        let workspace = self.workspace_bytes;
        Ok((0..2).flat_map(|gpu| [
            Demand::new(gpu, Category::Workspace, "context staging", staging, Basis::Formula),
            Demand::new(gpu, Category::Transport, "context exchange", exchange, Basis::Formula),
        ].into_iter().chain((workspace > 0).then(||
            Demand::new(gpu, Category::Workspace, "context workspace", workspace, Basis::Formula)))).collect())
    }
}

impl ExecutorModes {
    /// Recorded family default on two GPUs with peer access (one GPU always
    /// runs heads). Each family's own decision gate sets it (GLM 5.3: K3).
    pub fn attention_default(&self) -> AttentionPlacement { self.attention }

    /// Prefer split FFN ownership when available, otherwise owner reduction.
    pub fn whole_mode(&self, gpu: u8) -> Option<LayerMode> {
        [FfnMode::Split, FfnMode::Owner].into_iter()
            .map(|ffn| LayerMode::Whole { gpu, ffn }).find(|&mode| self.runs(mode))
    }

    /// Unlike the legacy layer-range modes, the new selectors are strict and
    /// never silently become heads or a one-GPU layout.
    pub fn check_attention(&self, requested: Option<AttentionPlacement>, gpus: usize, peer: bool)
        -> Result<AttentionPlacement, PlacementError> {
        // Auto takes the family default only where it can run: one GPU is heads.
        let mode = requested.unwrap_or_else(|| if gpus == 2 && peer { self.attention_default() }
            else { AttentionPlacement::Heads });
        if mode != AttentionPlacement::Heads {
            if gpus != 2 || !peer {
                return Err(PlacementError::AttentionPlacement { family: self.family, mode,
                    reason: "requires two coordinator GPUs with peer access" });
            }
            let supported = match mode {
                AttentionPlacement::Context => self.runs(LayerMode::ContextSplit),
                AttentionPlacement::Layers => (0..2).all(|gpu| self.whole_mode(gpu).is_some()),
                AttentionPlacement::Heads => unreachable!(),
            };
            if !supported {
                return Err(PlacementError::AttentionPlacement { family: self.family, mode,
                    reason: "executor not implemented" });
            }
        }
        Ok(mode)
    }
}
