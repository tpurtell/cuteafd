//! Exact storage layout for the current dense-summary Step-5 kernel ABI.
//! This is cache storage, not serving admission: executable workspace, graph,
//! transport and weight owners must contribute their actual reservations too.
use super::{CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry};
use crate::plan::families::step5::Config;
use cuteafd_core::{GqaPlaneKvLayout, GqaPlaneServingLayout};

/// CSA pages and sliding-window rings are distinct physical owners. The
/// native predictor uses the same record as the target's sliding layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5KvFormats {
    pub full: GqaPlaneServingLayout,
    pub sliding: GqaPlaneServingLayout,
}

impl From<GqaPlaneKvLayout> for Step5KvFormats {
    fn from(layout: GqaPlaneKvLayout) -> Self {
        Self { full: layout.into(), sliding: layout.into() }
    }
}

impl Step5KvFormats {
    pub fn resolve(defaults: Self, full: Option<cuteafd_core::GqaKvFormat>,
        sliding: Option<cuteafd_core::KvPrecision>) -> Result<Self, cuteafd_core::KvFormatError> {
        use cuteafd_core::{GqaKvFormat, PhysicalKvLayout};
        // CSA pages also take the BMS page formats (RFC #402); a launch needs their programs.
        let full = full.map(GqaPlaneServingLayout::resolve_with_bms).transpose()?.unwrap_or(defaults.full);
        let sliding = sliding.map(|p| GqaPlaneServingLayout::resolve(GqaKvFormat::uniform(p)))
            .transpose()?.unwrap_or(defaults.sliding);
        if matches!(sliding, GqaPlaneServingLayout::I4 | GqaPlaneServingLayout::I8I4) {
            return Err(cuteafd_core::KvFormatError::Unsupported { cache: "Step-5 SWA (windowed)",
                choice: sliding.label().into(), supported: "fp8, bf16, i8" });
        }
        // The RHT-128 values rotate whole 128-point blocks; Step-5's 192-dim heads have none.
        if full.bms_layout().is_some_and(|bms| bms.rotated()) && HEAD_DIM % RHT_BLOCK != 0 {
            return Err(cuteafd_core::KvFormatError::Unsupported {
                cache: "Step-5 CSA (RHT-128 needs head dims divisible by 128; Step-5 heads are 192)",
                choice: full.label().into(), supported: "bf16, fp8, i8, i8:i4, i4, i8:i4m, i4m" });
        }
        Ok(Self { full, sliding })
    }

    /// The BMS page format of the CSA pages, if any.
    pub fn bms(self) -> Option<cuteafd_core::GqaBmsKvLayout> { self.full.bms_layout() }

    /// Candidate programs needed by the selected cache owners. CSA runs on a
    /// whole owner; target SWA can split its heads and MTP uses whole heads.
    /// A `*_live` decode twin follows its base program's cache record.
    pub fn program_enabled(self, name: &str) -> bool {
        let name = name.strip_suffix("_live").unwrap_or(name);
        if !cuteafd_core::coordinator_programs::p3c_staged_kv_program(name) { return true; }
        let Some((namespace, stem)) = name.split_once('_') else { return false };
        let csa = namespace == "step5";
        let full = if csa { self.full.integer() } else { None };
        let sliding = self.sliding.integer();
        match stem {
            "pack_int_kv_plane_i8" | "pack_int_kv_plane_i4" => {
                let code = stem.trim_start_matches("pack_int_kv_plane_");
                [full, sliding].into_iter().flatten().any(|plane| plane.k().label() == code || plane.v().label() == code)
            }
            "swa_attention_kv_i8" => sliding.is_some(),
            "csa_attention_kv_i8" => csa && self.full == GqaPlaneServingLayout::I8,
            "csa_attention_kv_i8_i4" => csa && self.full == GqaPlaneServingLayout::I8I4,
            "csa_attention_kv_i4" => csa && self.full == GqaPlaneServingLayout::I4,
            "csa_attention_kv_i8_i4m" | "bms_seal_kv_i8_i4m" | "bms_seal_from_kv_i8_i4m" => csa && self.full == GqaPlaneServingLayout::I8I4m,
            "csa_attention_kv_i4m" | "bms_seal_kv_i4m" | "bms_seal_from_kv_i4m" => csa && self.full == GqaPlaneServingLayout::I4m,
            _ => false,
        }
    }
}

pub const PAGE_ROWS: u64 = 64;
/// Head dim of every Step-5 attention layer's K and V planes.
pub const HEAD_DIM: usize = 192;
/// Block of the 128-point RHT the rotated BMS values (`i4mr`, `i8:i4mr`) apply.
const RHT_BLOCK: usize = 128;
pub const REGION_ROWS: u64 = 8;
pub const PROXY_DIM: u64 = 256;
pub const SUMMARY_PAGE_BYTES: u64 = PAGE_ROWS / REGION_ROWS * PROXY_DIM;

/// Bytes of completed summaries in the first `rows` token rows of a page.
/// The unfinished region is represented by the committed BF16 pending bank.
pub fn summary_prefix_bytes(rows: u64) -> u64 {
    debug_assert!(rows <= PAGE_ROWS);
    rows / REGION_ROWS * PROXY_DIM
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteSpan {
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotCopy {
    pub active: ByteSpan,
    pub mark: ByteSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlidingState {
    pub layer: usize,
    pub mtp: bool,
    pub query_heads: usize,
    pub key: ByteSpan,
    pub value: ByteSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionState {
    pub layer: usize,
    pub query_heads: usize,
    /// K and V bytes per physical page on this layer's owner, independently sized: 64 token
    /// records, then a BMS plane's four block-mean headers (RFC #402 C3).
    pub key_page_bytes: u64,
    pub value_page_bytes: u64,
    /// K and V token record bytes; a page's records start at its first byte.
    pub key_record_bytes: u64,
    pub value_record_bytes: u64,
    /// BF16 [8,256], including deterministic unused slots, on each owner.
    pub pending_key: ByteSpan,
    pub pending_z: ByteSpan,
    pub next_key: ByteSpan,
    pub next_z: ByteSpan,
    /// Published complete-region summaries, colocated with owned CSA attention.
    /// The diagnostic head-split layout retains its lead-rank-only table.
    pub summaries: Option<ByteSpan>,
}

impl RegionState {
    pub fn summary_page_bytes(&self) -> u64 {
        if self.summaries.is_some() { SUMMARY_PAGE_BYTES } else { 0 }
    }

    pub fn persistent_page_bytes(&self) -> u64 {
        self.key_page_bytes + self.value_page_bytes + self.summary_page_bytes()
    }

    /// Bytes of a partial page's first `rows` K or V rows plus its header region, which a
    /// tail copy carries (an open BMS page's headers are zero; RFC #402 C4); `rows` records
    /// for every other format.
    pub fn plane_tail_bytes(page_bytes: u64, record_bytes: u64, rows: u64) -> u64 {
        rows * record_bytes + (page_bytes - PAGE_ROWS * record_bytes)
    }

    /// [`Self::plane_tail_bytes`] of both planes.
    pub fn kv_tail_bytes(&self, rows: u64) -> u64 {
        Self::plane_tail_bytes(self.key_page_bytes, self.key_record_bytes, rows)
            + Self::plane_tail_bytes(self.value_page_bytes, self.value_record_bytes, rows)
    }
}

/// One rank's BMS open-page storage (RFC #402 C4, C8): its staging over every CSA layer it
/// owns, the seal list and the launch rows its prefill seals read, each a named owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5BmsRank {
    pub staging: cuteafd_core::BmsStaging,
    pub seal_list: cuteafd_core::BmsPreparedSealBanks,
    pub launch_rows: cuteafd_core::BmsLaunchRows,
}

impl Step5BmsRank {
    /// The admission owners, in allocation order.
    pub fn owners(self) -> Result<[cuteafd_core::memory_policy::ReserveComponent; 3], cuteafd_core::BmsError> {
        Ok([self.staging.owner()?, self.seal_list.owner()?, self.launch_rows.owner()?])
    }

    pub fn bytes(self) -> Result<u64, cuteafd_core::BmsError> {
        let overflow = cuteafd_core::BmsError::Overflow { slots: self.staging.slots, layers: self.staging.layers,
            channels: self.staging.channels };
        self.owners()?.iter().try_fold(0u64, |sum, owner| sum.checked_add(owner.bytes)).ok_or(overflow)
    }
}

/// Active storage is component-major: component.offset * sequences, followed
/// by contiguous request-sized records. Marks are slot-major, with independent
/// offsets for canonical committed windows (no proposal slack or CSA summaries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankState {
    pub sliding: Vec<SlidingState>,
    pub regions: Vec<RegionState>,
    pub length: ByteSpan,
    pub next_length: ByteSpan,
    pub mtp_lengths: Vec<ByteSpan>,
    /// Target BF16 rows consumed by the first predictor.
    pub mtp_hidden: Option<ByteSpan>,
    /// Each predictor's own F32 residual history, never target-hidden aliases.
    pub mtp_stage_hidden: Vec<ByteSpan>,
    pub bytes: u64,
    pub mark_bytes: u64,
    mark_components: Vec<(ByteSpan, ByteSpan)>,
    /// BMS CSA pages: the open-page segment of this rank's marks (RFC #402 C6, N1), at this
    /// offset in each mark: every owned CSA layer's staged rows of the open page.
    pub open_page: Option<(u64, cuteafd_core::BmsMarkSegment)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step5CacheLayout {
    pub ranks: Vec<RankState>,
    pub geometry: FamilyCacheGeometry,
    pub context: u64,
    /// Shared SWA and native MTP ring format (not the CSA format).
    pub kv_format: GqaPlaneServingLayout,
    pub full_format: GqaPlaneServingLayout,
    /// KV heads and head dims of every attention layer's K and V planes.
    pub kv_heads: usize,
    pub head_dim: usize,
    pub mtp_hidden_rows: u64,
    /// Target SWA rings: [`swa_ring`] of one prefill unit.
    pub ring: cuteafd_core::prefix::AppendRing,
    /// Predictor SWA rings: [`swa_ring`] of one prefill unit too. A predictor
    /// appends at most one unit per call (`catch_up` chunks by unit capacity,
    /// the draft appends `depth + 1` rows), never the whole wave.
    pub mtp_ring: cuteafd_core::prefix::AppendRing,
    /// Predictor hidden history: `window + stages + 1` (the teacher shift
    /// through every stage) plus one whole step, page aligned. Target hidden
    /// rows are published for a complete prefill step at once, so this ring
    /// keeps the step rows; `None` without MTP.
    pub mtp_history: Option<cuteafd_core::prefix::AppendRing>,
    /// Rows one step may carry (the prefill reserve): staging and step admission.
    pub step_rows: u64,
    window: u64,
}

/// The SWA ring: `window + rows a kernel reads in one call`, page aligned.
/// A target unit's K/V are staged into the ring before its attention reads
/// them (`Step::stage`, then `Step::attend`, in order on one lane stream), so
/// the ring holds the window plus the rows of one unit. Units of a sequence
/// stage, attend and commit in order on that stream, so a whole multi-unit
/// step never occupies the ring at once: sizing by the prefill reserve only
/// wastes memory. Predictors run one unit per call for the same reason. The
/// cache layout, staging, step metadata (ring page tables) and the planner
/// all read [`cuteafd_core::prefix::swa_ring`].
pub fn swa_ring(window: u64, unit_rows: u64) -> Option<cuteafd_core::prefix::AppendRing> {
    cuteafd_core::prefix::swa_ring(window, unit_rows, PAGE_ROWS)
}

fn invalid(what: &'static str) -> CacheGeometryError {
    CacheGeometryError::Unsupported { family: "step5", what }
}

fn mul(values: &[u64]) -> Result<u64, CacheGeometryError> {
    values.iter().try_fold(1u64, |a, b| a.checked_mul(*b)
        .ok_or(CacheGeometryError::Overflow("Step-5 cache storage")))
}

impl RankState {
    fn reserve(&mut self, bytes: u64) -> Result<ByteSpan, CacheGeometryError> {
        let span = ByteSpan { offset: self.bytes, bytes };
        self.bytes = self.bytes.checked_add(bytes).and_then(|end| end.checked_add(255))
            .map(|end| end & !255)
            .ok_or(CacheGeometryError::Overflow("Step-5 sequence state"))?;
        Ok(span)
    }

    fn reserve_mark(&mut self, active: ByteSpan, bytes: u64) -> Result<(), CacheGeometryError> {
        let mark = ByteSpan { offset: self.mark_bytes, bytes };
        self.mark_bytes = self.mark_bytes.checked_add(bytes).and_then(|end| end.checked_add(255))
            .map(|end| end & !255)
            .ok_or(CacheGeometryError::Overflow("Step-5 canonical mark"))?;
        self.mark_components.push((active, mark));
        Ok(())
    }

    pub fn mark_component(&self, active: ByteSpan) -> Result<ByteSpan, CacheGeometryError> {
        self.mark_components.iter().find_map(|&(component, mark)| (component == active).then_some(mark))
            .ok_or_else(|| invalid("component is not positional mark state"))
    }

    fn ring(&mut self, layer: usize, mtp: bool, query_heads: usize, bytes: u64) -> Result<(), CacheGeometryError> {
        let key = self.reserve(bytes)?;
        let value = self.reserve(bytes)?;
        self.sliding.push(SlidingState { layer, mtp, query_heads, key, value });
        Ok(())
    }
}

impl Step5CacheLayout {
    /// Selected K/V, BF16 pending K/Z, E4M3 dense summaries; recurrence stays F32.
    /// `unit_rows` sizes every SWA ring ([`swa_ring`]: target and predictor);
    /// `step_rows` (at least one unit) sizes staging and the target hidden
    /// history, which one step publishes for later steps.
    pub fn new(cfg: &Config, ranks: usize, context: u64, mtp: usize, unit_rows: u64, step_rows: u64,
        kv_format: GqaPlaneKvLayout) -> Result<Self, CacheGeometryError> {
        Self::build(cfg, ranks, context, mtp, unit_rows, step_rows, kv_format.into(), kv_format.into(), None)
    }

    /// The serving candidate uses the same validated ownership as its weights.
    /// This storage contract alone does not admit execution or serving.
    pub fn for_execution(cfg: &Config, ownership: &crate::plan::families::step5::ownership::ExecutionOwnership,
        context: u64, mtp: usize, unit_rows: u64, step_rows: u64, kv_format: GqaPlaneKvLayout) -> Result<Self, CacheGeometryError> {
        ownership.validate_config(cfg).map_err(|_| invalid("ownership/checkpoint geometry"))?;
        Self::build(cfg, ownership.ranks(), context, mtp, unit_rows, step_rows, kv_format.into(), kv_format.into(), Some(ownership))
    }

    /// Physical candidate storage with an independently selected CSA format.
    /// This does not activate native integer execution or alter the shipping gate.
    pub fn with_full_format(cfg: &Config, ranks: usize, context: u64, mtp: usize,
        unit_rows: u64, step_rows: u64, full_format: GqaPlaneServingLayout,
        ring_format: GqaPlaneKvLayout) -> Result<Self, CacheGeometryError> {
        Self::with_formats(cfg, ranks, context, mtp, unit_rows, step_rows, full_format, ring_format.into())
    }

    /// Exact independent full and sliding/native-MTP record storage.
    pub fn with_formats(cfg: &Config, ranks: usize, context: u64, mtp: usize,
        unit_rows: u64, step_rows: u64, full_format: GqaPlaneServingLayout,
        ring_format: GqaPlaneServingLayout) -> Result<Self, CacheGeometryError> {
        Self::build(cfg, ranks, context, mtp, unit_rows, step_rows, full_format, ring_format, None)
    }

    pub fn for_execution_formats(cfg: &Config, ownership: &crate::plan::families::step5::ownership::ExecutionOwnership,
        context: u64, mtp: usize, unit_rows: u64, step_rows: u64, full_format: GqaPlaneServingLayout,
        ring_format: GqaPlaneServingLayout) -> Result<Self, CacheGeometryError> {
        ownership.validate_config(cfg).map_err(|_| invalid("ownership/checkpoint geometry"))?;
        Self::build(cfg, ownership.ranks(), context, mtp, unit_rows, step_rows, full_format, ring_format, Some(ownership))
    }

    #[allow(clippy::too_many_arguments)]
    fn build(cfg: &Config, ranks: usize, context: u64, mtp: usize, unit_rows: u64, step_rows: u64,
        full_format: GqaPlaneServingLayout, kv_format: GqaPlaneServingLayout, ownership: Option<&crate::plan::families::step5::ownership::ExecutionOwnership>) -> Result<Self, CacheGeometryError> {
        if matches!(kv_format, GqaPlaneServingLayout::I4 | GqaPlaneServingLayout::I8I4) {
            return Err(invalid("SWA and native MTP window records may not contain i4"));
        }
        if unit_rows == 0 || unit_rows > step_rows {
            return Err(invalid("prefill unit outside the step rows"));
        }
        if ![1, 2].contains(&ranks) || cfg.groups % ranks != 0 || cfg.heads % ranks != 0
            || (cfg.window, cfg.groups, cfg.dim, cfg.hidden) != (512, 4, 192, 4096)
            || cfg.full.len() != cfg.layers + cfg.mtp || cfg.layers != 92
            || mtp > cfg.mtp || cfg.full[cfg.layers..].iter().any(|full| *full)
        {
            return Err(invalid("native coordinator or MTP geometry"));
        }
        if context == 0 || context > cfg.max_context {
            return Err(invalid("context outside checkpoint extent"));
        }
        let capacity = context.div_ceil(REGION_ROWS);
        let mtp_owner = ownership.map_or(0, |o| usize::from(o.execution().spec().head_gpu));
        let window = cfg.window as u64;
        let ring = swa_ring(window, unit_rows).ok_or_else(|| invalid("append-only ring step or extent"))?;
        // A predictor appends at most one unit (a catch-up chunk or the
        // triangular draft), so its rings follow the target's: window + unit.
        let mtp_ring = swa_ring(window, unit_rows)
            .ok_or_else(|| invalid("predictor ring step or extent"))?;
        // Preserve the old frontier while appending a complete uncommitted wave,
        // including the teacher shift through all predictor stages. Target
        // hidden rows are published for a whole step at once, so this ring
        // keeps `step_rows`, unlike the predictor K/V rings above.
        let mtp_history = if mtp == 0 { None } else {
            let history_window = window.checked_add(mtp as u64 + 1)
                .ok_or(CacheGeometryError::Overflow("Step-5 MTP history window"))?;
            Some(cuteafd_core::prefix::swa_ring(history_window, step_rows, PAGE_ROWS)
                .ok_or_else(|| invalid("MTP append-only history extent"))?)
        };
        let mtp_hidden_rows = mtp_history.map_or(0, |ring| ring.rows);
        let mut states = Vec::with_capacity(ranks);
        let mut costs = Vec::with_capacity(ranks);
        for rank in 0..ranks {
            let mut state = RankState {
                sliding: Vec::new(), regions: Vec::new(),
                length: ByteSpan { offset: 0, bytes: 0 },
                next_length: ByteSpan { offset: 0, bytes: 0 },
                mtp_lengths: Vec::new(), mtp_hidden: None,
                mtp_stage_hidden: Vec::new(), bytes: 0, mark_bytes: 0, mark_components: Vec::new(),
                open_page: None,
            };
            state.length = state.reserve(8)?;
            state.next_length = state.reserve(8)?;
            let mut page_bytes = 0u64;
            for layer in 0..cfg.layers {
                let (heads, groups) = if let Some(ownership) = ownership {
                    let local = ownership.layer(layer, rank).map_err(|_| invalid("layer owner"))?;
                    (local.query_heads, local.kv_heads)
                } else { (cfg.heads / ranks, cfg.groups / ranks) };
                if heads == 0 { continue; }
                let record = kv_format.plane_record_bytes(groups, cfg.dim)[0] as u64;
                if cfg.full[layer] {
                    let [key_row, value_row] = full_format.plane_record_bytes(groups, cfg.dim);
                    let [key_page_bytes, value_page_bytes] = full_format.plane_page_bytes(groups, cfg.dim, PAGE_ROWS as usize)
                        .map(|bytes| bytes as u64);
                    let pending_key = state.reserve(REGION_ROWS * PROXY_DIM * 2)?;
                    let pending_z = state.reserve(REGION_ROWS * PROXY_DIM * 2)?;
                    let next_key = state.reserve(REGION_ROWS * PROXY_DIM * 2)?;
                    let next_z = state.reserve(REGION_ROWS * PROXY_DIM * 2)?;
                    let summaries = if ownership.is_some() || rank == 0 {
                        Some(state.reserve(mul(&[capacity, PROXY_DIM])?)?)
                    } else { None };
                    let region = RegionState { layer, query_heads: heads, key_page_bytes, value_page_bytes,
                        key_record_bytes: key_row as u64, value_record_bytes: value_row as u64,
                        pending_key, pending_z, next_key, next_z, summaries };
                    page_bytes = page_bytes.checked_add(region.persistent_page_bytes())
                        .ok_or(CacheGeometryError::Overflow("Step-5 page layers"))?;
                    state.regions.push(region);
                } else {
                    state.ring(layer, false, heads, mul(&[ring.rows, record])?)?;
                }
            }
            if rank == mtp_owner && mtp > 0 {
                for stage in 0..mtp {
                    state.ring(cfg.layers + stage, true, cfg.heads,
                        mul(&[mtp_ring.rows, kv_format.plane_record_bytes(cfg.groups, cfg.dim)[0] as u64])?)?;
                    let length = state.reserve(8)?;
                    state.mtp_lengths.push(length);
                    let hidden = state.reserve(mul(&[mtp_hidden_rows, cfg.hidden as u64, 4])?)?;
                    state.mtp_stage_hidden.push(hidden);
                }
                state.mtp_hidden = Some(state.reserve(mul(&[mtp_hidden_rows, cfg.hidden as u64, 2])?)?);
            }
            // Fixed mark slots retain only the committed positional state. The
            // context-scaled complete regions belong to the shared CSA pages.
            state.reserve_mark(state.length, state.length.bytes)?;
            for component in state.mtp_lengths.clone() {
                state.reserve_mark(component, component.bytes)?;
            }
            for sliding in state.sliding.clone() {
                let layout = if sliding.mtp { mtp_ring } else { ring };
                for component in [sliding.key, sliding.value] {
                    state.reserve_mark(component, mul(&[component.bytes / layout.rows, layout.window])?)?;
                }
            }
            for region in state.regions.clone() {
                for component in [region.pending_key, region.pending_z] {
                    state.reserve_mark(component, component.bytes)?;
                }
            }
            if let Some(history) = mtp_history {
                for component in state.mtp_hidden.into_iter().chain(state.mtp_stage_hidden.clone()) {
                    state.reserve_mark(component, mul(&[component.bytes / history.rows, history.window])?)?;
                }
            }
            if let Some(bms) = full_format.bms_layout().filter(|_| !state.regions.is_empty()) {
                let groups = state.regions[0].query_heads / 16;
                if state.regions.iter().any(|region| region.query_heads != state.regions[0].query_heads) {
                    return Err(invalid("BMS staging needs one CSA head count per rank"));
                }
                let segment = cuteafd_core::BmsMarkSegment { layers: state.regions.len(),
                    channels: bms.channels(groups, cfg.dim, cfg.dim) };
                let overflow = CacheGeometryError::Overflow("Step-5 BMS mark segment");
                let (offset, end) = segment.extend(usize::try_from(state.mark_bytes).map_err(|_| overflow.clone())?)
                    .ok_or(overflow.clone())?;
                state.mark_bytes = (end as u64).checked_add(255).map(|end| end & !255).ok_or(overflow)?;
                state.open_page = Some((offset as u64, segment));
            }
            costs.push(RankCacheGeometry {
                persistent_unit_bytes: page_bytes,
                active_state_per_sequence_bytes: state.bytes,
                retained_mark_bytes: state.mark_bytes,
                // Staged proposals belong to the actual lane workspace, not committed state.
                ..Default::default()
            });
            states.push(state);
        }
        Ok(Self {
            ranks: states,
            geometry: FamilyCacheGeometry {
                logical_unit_rows: PAGE_ROWS,
                placement: if ranks == 1 { KvPlacement::SingleDevice }
                    else if ownership.is_some() { KvPlacement::PartitionedLayers }
                    else { KvPlacement::PartitionedHeads },
                ranks: costs,
            },
            context, kv_format, full_format, kv_heads: cfg.groups, head_dim: cfg.dim, mtp_hidden_rows, ring, mtp_ring, mtp_history,
            step_rows, window,
        })
    }

    /// Prefix-cache identity of a snapshot: the K and V planes of the paged CSA-64 layers,
    /// the SWA rings and E4M3 marks, split as the ranks own them; MTP predictors' rings and
    /// hidden history ride the marks in the same planes.
    pub fn prefix_identity(&self) -> cuteafd_core::PrefixIdentity {
        let records = cuteafd_core::KvRecords::gqa_serving_planes(self.full_format, self.kv_heads, self.head_dim);
        let ring = cuteafd_core::KvRecords::gqa_serving_planes(self.kv_format, self.kv_heads, self.head_dim);
        let identity = cuteafd_core::PrefixIdentity::new("step5_csa64_e4m3_marks_v1", records)
            .with_draft(self.mtp_history.is_some()
                .then_some(cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::NativeMtp, ring)))
            .with_split(self.geometry.kv_split());
        if records != ring { identity.with_swa(ring) } else { identity }
    }

    pub fn query_heads(&self, rank: usize, layer: usize) -> Result<usize, CacheGeometryError> {
        let state = self.ranks.get(rank).ok_or_else(|| invalid("attention rank"))?;
        state.sliding.iter().find(|s| !s.mtp && s.layer == layer).map(|s| s.query_heads)
            .or_else(|| state.regions.iter().find(|s| s.layer == layer).map(|s| s.query_heads))
            .ok_or_else(|| invalid("attention layer is not owned on rank"))
    }

    /// Record layout of the target layer that owns a transaction's writer/reader.
    pub fn target_record_layout(&self, rank: usize, layer: usize) -> Result<GqaPlaneServingLayout, CacheGeometryError> {
        let state = self.ranks.get(rank).ok_or_else(|| invalid("attention rank"))?;
        if state.sliding.iter().any(|s| !s.mtp && s.layer == layer) { return Ok(self.kv_format); }
        if state.regions.iter().any(|s| s.layer == layer) { return Ok(self.full_format); }
        Err(invalid("attention layer is not owned on rank"))
    }

    /// Every compact writer geometry used by this rank's target lanes.
    /// Exclude BF16, which bypasses staging and writes its projected rows directly.
    pub fn target_pack_formats(&self, rank: usize) -> Result<Vec<(usize, GqaPlaneServingLayout)>, CacheGeometryError> {
        let state = self.ranks.get(rank).ok_or_else(|| invalid("attention rank"))?;
        let mut formats = Vec::new();
        for shape in state.sliding.iter().filter(|s| !s.mtp)
            .map(|s| (s.query_heads, self.kv_format))
            .chain(state.regions.iter().map(|s| (s.query_heads, self.full_format))) {
            if shape.1 != GqaPlaneServingLayout::Bf16 && !formats.contains(&shape) {
                formats.push(shape);
            }
        }
        Ok(formats)
    }

    /// One compact producer pair per target lane, reused after stream-ordered
    /// copies into retained storage. The independent K/V capacities cover
    /// every admitted writer geometry, not the largest K geometry twice.
    pub fn target_pack_planes(&self, rank: usize) -> Result<[usize; 2], CacheGeometryError> {
        let mut rows = [0usize; 2];
        for (heads, format) in self.target_pack_formats(rank)? {
            let [key, value] = format.plane_record_bytes(heads / 16, 192);
            rows = [rows[0].max(key), rows[1].max(value)];
        }
        let extent = |row| -> Result<usize, CacheGeometryError> {
            usize::try_from(mul(&[self.ring.step, row as u64])?)
                .map_err(|_| invalid("producer staging extent"))
        };
        Ok([extent(rows[0])?, extent(rows[1])?])
    }

    /// Canonical marks contain only committed rows, never proposal slack.
    /// Predictor frontiers are actual stage-local lengths, not inferred target shifts.
    pub fn snapshot_spans(&self, rank: usize, frontier: u64, stages: &[u64]) -> Result<Vec<ByteSpan>, CacheGeometryError> {
        Ok(self.snapshot_parts(rank, frontier, stages)?.into_iter().map(|(component, offset, _, bytes)|
            ByteSpan { offset: component.offset + offset, bytes }).collect())
    }

    // (component, physical offset, canonical mark offset, bytes).
    fn snapshot_parts(&self, rank: usize, frontier: u64, stages: &[u64])
        -> Result<Vec<(ByteSpan, u64, u64, u64)>, CacheGeometryError> {
        if frontier > self.context { return Err(invalid("snapshot frontier outside admitted context")); }
        let state = self.ranks.get(rank).ok_or_else(|| invalid("snapshot rank"))?;
        if stages.len() != state.mtp_lengths.len() || stages.iter().enumerate().any(|(stage, &end)|
            end > frontier.saturating_sub(stage as u64 + 1)
                || (stage > 0 && end > stages[stage - 1])) {
            return Err(invalid("snapshot predictor frontier is not committed"));
        }
        let mut parts = vec![(state.length, 0, 0, state.length.bytes)];
        for ring in &state.sliding {
            let end = if ring.mtp { *stages.get(ring.layer - 92)
                .ok_or_else(|| invalid("snapshot predictor stage"))? } else { frontier };
            let layout = if ring.mtp { self.mtp_ring } else { self.ring };
            for component in [ring.key, ring.value] {
                let row = component.bytes / layout.rows;
                for run in layout.visible(end) {
                    parts.push((component, run.slot * row, run.offset * row, run.rows * row));
                }
            }
        }
        for region in &state.regions {
            for component in [region.pending_key, region.pending_z] {
                parts.push((component, 0, 0, component.bytes));
            }
        }
        for &component in &state.mtp_lengths {
            parts.push((component, 0, 0, component.bytes));
        }
        if let Some(target) = state.mtp_hidden {
            let history = self.mtp_history.ok_or_else(|| invalid("MTP hidden history ring"))?;
            for (component, end) in std::iter::once((target, frontier))
                .chain(state.mtp_stage_hidden.iter().copied().zip(stages.iter().copied())) {
                let row = component.bytes / history.rows;
                for run in history.visible(end) {
                    parts.push((component, run.slot * row, run.offset * row, run.rows * row));
                }
            }
        }
        Ok(parts)
    }

    /// Bind exact copies to active component-major request planes and slot-major
    /// marks. The kernel ABI has no sequence stride between a component's rows.
    pub fn snapshot_copies(&self, rank: usize, frontier: u64, stages: &[u64], sequences: u64, sequence: u64,
        slots: u64, slot: u64) -> Result<Vec<SnapshotCopy>, CacheGeometryError> {
        if sequences == 0 || sequence >= sequences || slot >= slots {
            return Err(invalid("snapshot sequence or mark slot"));
        }
        let state = self.ranks.get(rank).ok_or_else(|| invalid("snapshot rank"))?;
        let total_active = mul(&[state.bytes, sequences])?;
        let total_marks = mul(&[state.mark_bytes, slots])?;
        self.snapshot_parts(rank, frontier, stages)?.into_iter().map(|(component, offset, canonical, bytes)| {
            let active = mul(&[component.offset, sequences])?.checked_add(mul(&[sequence, component.bytes])?)
                .and_then(|at| at.checked_add(offset))
                .ok_or(CacheGeometryError::Overflow("Step-5 active copy offset"))?;
            let retained = state.mark_component(component)?;
            if canonical.checked_add(bytes).is_none_or(|end| end > retained.bytes) {
                return Err(invalid("snapshot canonical component extent"));
            }
            let mark = mul(&[slot, state.mark_bytes])?.checked_add(retained.offset)
                .and_then(|at| at.checked_add(canonical))
                .ok_or(CacheGeometryError::Overflow("Step-5 mark copy offset"))?;
            if active.checked_add(bytes).is_none_or(|end| end > total_active)
                || mark.checked_add(bytes).is_none_or(|end| end > total_marks) {
                return Err(invalid("snapshot byte extent"));
            }
            Ok(SnapshotCopy { active: ByteSpan { offset: active, bytes },
                mark: ByteSpan { offset: mark, bytes } })
        }).collect()
    }

    /// Pending buffers describe only the current frontier, even though rings
    /// retain extra rows. Capture exact frontiers, not reconstructed history.
    pub fn capture_reach(&self) -> u64 { 0 }

    pub fn window(&self) -> u64 { self.window }

    /// Partial CSA pages copy every retained K/V row, including the causal
    /// current region; summary state includes completed regions only.
    /// A BMS page's header region rides along ([`RegionState::kv_tail_bytes`]).
    pub fn csa_tail_bytes(&self, rank: usize, rows: u64) -> Result<u64, CacheGeometryError> {
        if rows > PAGE_ROWS { return Err(invalid("CSA tail longer than a page")); }
        let state = self.ranks.get(rank).ok_or_else(|| invalid("CSA tail rank"))?;
        Ok(state.regions.iter().map(|region| region.kv_tail_bytes(rows)
            + if region.summaries.is_some() { summary_prefix_bytes(rows) } else { 0 }).sum())
    }

    /// One rank's BMS open-page storage for `sequences` request slots, `decode_rows` verify
    /// rows a step, launches of at most `launch_rows` rows and a complete host issue of
    /// at most `issue_rows` rows; `None` when the CSA pages are
    /// not BMS or the rank owns no CSA layer.
    pub fn bms_rank(&self, rank: usize, sequences: usize, decode_rows: usize, launch_rows: usize, issue_rows: usize)
        -> Result<Option<Step5BmsRank>, cuteafd_core::BmsError> {
        let Some((_, segment)) = self.ranks.get(rank).and_then(|state| state.open_page) else { return Ok(None) };
        Ok(Some(Step5BmsRank {
            staging: cuteafd_core::BmsStaging::new(sequences, segment.layers, segment.channels, decode_rows)?,
            seal_list: cuteafd_core::BmsPreparedSealBanks::new(sequences, issue_rows)?,
            launch_rows: cuteafd_core::BmsLaunchRows { rows: launch_rows, channels: segment.channels },
        }))
    }

    /// Retention follows the shared slot policy. Its active-lane floor can
    /// exceed the nominal mark budget, so charge every resulting slot.
    pub fn prefix_arena_bytes(&self, lanes: u64, entries: u64, budget: u64)
        -> Result<(u64, Vec<u64>), CacheGeometryError> {
        let mark = self.ranks.iter().try_fold(0u64, |sum, rank| sum.checked_add(rank.mark_bytes)
            .ok_or(CacheGeometryError::Overflow("Step-5 combined mark")))?;
        let slots = cuteafd_core::prefix::mark_slots_for(lanes, entries, mark, budget);
        let bytes = self.ranks.iter().map(|rank| mul(&[slots, rank.mark_bytes])).collect::<Result<_, _>>()?;
        Ok((slots, bytes))
    }
}

#[cfg(test)]
mod format_selection_tests {
    use super::*;

    #[test]
    fn mixed_records_select_only_their_physical_writers_and_readers() {
        let formats = Step5KvFormats::resolve(GqaPlaneKvLayout::Fp8.into(),
            Some("i8:i4".parse().unwrap()), Some(cuteafd_core::KvPrecision::I8)).unwrap();
        assert_eq!(formats.full, GqaPlaneServingLayout::I8I4);
        assert_eq!(formats.sliding, GqaPlaneServingLayout::I8);
        for name in ["step5_pack_int_kv_plane_i8", "step5_pack_int_kv_plane_i4",
            "step52_pack_int_kv_plane_i8", "step5_csa_attention_kv_i8_i4", "step52_swa_attention_kv_i8"] {
            assert!(formats.program_enabled(name), "{name}");
        }
        for name in ["step52_pack_int_kv_plane_i4", "step52_csa_attention_kv_i8_i4",
            "step5_csa_attention_kv_i4", "step5_csa_attention_kv_i8"] {
            assert!(!formats.program_enabled(name), "{name}");
        }
        // Default/legacy launches never load unused P3-C programs.
        let default = Step5KvFormats::from(GqaPlaneKvLayout::Fp8);
        for name in ["step5_pack_int_kv_plane_i8", "step5_pack_int_kv_plane_i4",
            "step52_pack_int_kv_plane_i8", "step5_csa_attention_kv_i8_i4", "step52_swa_attention_kv_i8"] {
            assert!(!default.program_enabled(name), "default must not load {name}");
            assert!(!default.program_enabled(&format!("{name}_live")), "default must not load {name}_live");
        }
        // Live decode twins follow their base cache record.
        assert!(formats.program_enabled("step5_csa_attention_kv_i8_i4_live"));
        assert!(!formats.program_enabled("step5_csa_attention_kv_i4_live"));
        assert!(default.program_enabled("step5_csa_attention_fp8_live"));
        // Windowed SWA i4 remains strictly refused.
        assert!(matches!(
            Step5KvFormats::resolve(GqaPlaneKvLayout::Fp8.into(), None, Some(cuteafd_core::KvPrecision::I4)),
            Err(cuteafd_core::KvFormatError::Unsupported { cache: "Step-5 SWA (windowed)", .. })
        ));
    }
}
