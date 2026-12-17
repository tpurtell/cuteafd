//! Typed Spark compute owners: one small decode execution per decode lane and
//! exactly one prefill execution per Spark. Planner, serve and golden build
//! the same value through [`SparkExecutions::admit`]; the worker allocates each
//! owner once and validates every request against its owner before launch.
use serde::{Deserialize, Serialize};

/// Most decode lanes a family runs (each owns one decode execution).
pub const MAX_SPARK_DECODE_LANES: usize = 2;
/// Most prefill units retained in flight on the single prefill owner.
pub const MAX_BUFFERED_PREFILL_UNITS: u8 = 4;

/// One independently scheduled decode lane. Capacities come from the family's
/// admitted decode extent and its covering package export, never prefill rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeExecution {
    pub capacity: u32,
    pub compiled_capacity: u32,
}

/// Exactly one scratch/stream owner per Spark. Network units retain independent
/// request/reply storage but enqueue on this stream without awaiting earlier replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefillExecution {
    /// Largest unit this owner can run. Static admission uses `unit_rows`;
    /// a future dynamic repartition must explicitly admit a larger extent.
    pub capacity: u32,
    /// Family package's covering export for that admitted extent.
    pub compiled_capacity: u32,
    /// Rows of one selected unit (the reserve divided by k). Per-unit input
    /// landing and reply staging are sized here, and prefill requests are
    /// bounded here.
    pub unit_rows: u32,
    /// Retained in-flight I/O units (k); one stream/scratch owner. Eligible
    /// segmented recipes size that arena at the admitted sum, not k arenas.
    pub buffered_units: u8,
}

/// Typed compute owners, independent of persistent endpoints and network rings.
/// The daemon allocates each decode entry once and the singleton prefill owner
/// once. Per-unit completion events retain all mapped I/O until its own reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkExecutions {
    /// Vector index is the request's execution lane for Decode and MtpVerify.
    pub decode: Vec<DecodeExecution>,
    /// Prefill and Benchmark rows use this owner, irrespective of endpoint lane.
    pub prefill: PrefillExecution,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionOwner { Decode(usize), Prefill }

/// One owner's extents for workspace accounting: singleton scratch at `compiled`,
/// stream-ordered device I/O at `capacity`, and pinned route staging of
/// `staging_rows` retained for each of `buffered_units` queued units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerExtent {
    pub owner: ExecutionOwner,
    pub capacity: u32,
    pub compiled: u32,
    pub staging_rows: u32,
    pub buffered_units: u8,
}

/// Units one merged Spark wave launches together. Staging may retain every
/// buffered unit, but one row-addressed launch holds at most this many.
pub const MAX_MERGED_UNITS: u32 = 2;

/// Code extent of a row-addressed (merged) program: two full 4096-row units.
/// Allocations use only the admitted merged rows, not this compile-time bound.
pub const SEGMENT_MAX_ROWS: u32 = MAX_MERGED_UNITS * 4096;

impl OwnerExtent {
    /// Rows of the widest merged wave (at most [`MAX_MERGED_UNITS`] units):
    /// the extent of segmented scratch and of the row-address tables.
    pub fn segment_rows(self) -> Option<u32> {
        match self.owner {
            ExecutionOwner::Prefill if self.buffered_units > 1 =>
                self.staging_rows.checked_mul(u32::from(self.buffered_units).min(MAX_MERGED_UNITS))
                    .filter(|&rows| rows <= SEGMENT_MAX_ROWS),
            _ => None,
        }
    }

    /// Rows of every retained staged unit: the extent of the per-slot device
    /// input slices (a unit can stage while an earlier pair is in flight).
    pub fn staged_rows(self) -> Option<u32> {
        self.segment_rows()?;
        self.staging_rows.checked_mul(u32::from(self.buffered_units))
    }
}

/// Physical staging allocations: the plane and tables are charged once per
/// owner; pinned descriptors are charged once per retained unit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaveStagingLayout {
    pub rows: u32,
    pub plane_bytes: u64,
    pub table_bytes: u64,
    pub pinned_per_unit: u64,
}

/// Shared planner/runtime staging layout. A singleton cap stages even a
/// one-unit prefill owner; the default merged cap preserves its existing
/// eligibility and byte extents exactly. Decode never stages.
pub fn wave_staging_layout(extent: OwnerExtent, row_bytes: u32, topk: u32,
    max_units: u32) -> Option<WaveStagingLayout> {
    if max_units == 0 || max_units > MAX_MERGED_UNITS || row_bytes == 0 || row_bytes % 16 != 0 {
        return None;
    }
    let rows = if max_units == 1 {
        if !matches!(extent.owner, ExecutionOwner::Prefill) { return Some(WaveStagingLayout::default()); }
        if extent.buffered_units == 0 || extent.staging_rows == 0 { return None; }
        extent.staging_rows
    } else {
        let Some(rows) = extent.segment_rows() else { return Some(WaveStagingLayout::default()); };
        rows
    };
    let staged = u64::from(extent.staging_rows).checked_mul(u64::from(extent.buffered_units))?;
    Some(WaveStagingLayout { rows,
        plane_bytes: staged.checked_mul(u64::from(row_bytes))?,
        table_bytes: u64::from(rows).checked_mul(16u64.checked_add(u64::from(topk).checked_mul(8)?)?)?,
        pinned_per_unit: u64::from(extent.staging_rows).checked_mul(16)?,
    })
}

/// Manifest-declared scratch planes, packed once at their package capacity.
/// All users allocate the same aligned views; no payload/arena double charge.
pub fn wave_scratch_layout<'a>(planes: impl IntoIterator<Item = (&'a str, u64)>) -> Option<(Vec<(String, u64, u64)>, u64)> {
    let mut end = 0u64;
    let mut ranges = Vec::new();
    for (name, bytes) in planes {
        if bytes == 0 || ranges.iter().any(|(old, _, _)| old == name) { return None; }
        let offset = end.checked_add(15)?.checked_div(16)?.checked_mul(16)?;
        end = offset.checked_add(bytes)?;
        ranges.push((name.to_owned(), offset, bytes));
    }
    Some((ranges, end))
}

/// Device inputs for a segmented owner: per-slot staged rows of `row_bytes`
/// (the ingress row: FP8 K32, BF16, or a packed wire), sharing the ordinary
/// plane of `capacity` rows. A separate fallback plane (`sibling_row_bytes`,
/// a BF16-input sibling package) stays disjoint: an asynchronous staged copy
/// must never overwrite its pending reads.
pub fn segment_input_bytes(capacity: u32, staged_rows: u32, row_bytes: u32, sibling_row_bytes: Option<u32>) -> Option<u64> {
    let staged = u64::from(staged_rows).checked_mul(u64::from(row_bytes))?;
    match sibling_row_bytes {
        Some(sibling) => staged.checked_add(u64::from(capacity).checked_mul(u64::from(sibling))?),
        None => Some(staged.max(u64::from(capacity).checked_mul(u64::from(row_bytes))?)),
    }
}

/// The streamed arithmetic of a row-addressed program, which fixes its
/// intermediate scratch regions (installed package metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentArithmetic {
    /// FP8/MXFP4 wire stream: one chunk-padded activation row of
    /// `act_row_bytes` (BF16 or MXFP8 down input) per routed pair.
    Stream { act_row_bytes: u32 },
    /// MXFP8 W8A8 wire stream (route weight applied before the FC2
    /// quantization): the stream's chunk-padded MXFP8 act rows, plus one F32
    /// route weight per routed pair after the down output.
    Mxfp8 { act_row_bytes: u32 },
    /// Calibrated NVFP4 W4A4 (fused gate/up): packed E2M1 input and act rows
    /// with their E4M3 block scales, `slice` the stored intermediate width.
    Nvfp4A4 { slice: u32 },
}

/// One EXL3 warp-specialized row-addressed (merged-wave) program's arena
/// geometry, as its package manifest records it (`segment_geometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exl3SegmentGeometry {
    pub maximum: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub topk: u32,
    pub experts: u32,
    pub block: u32,
    pub max_m_blocks: u32,
    /// The export's workspace SM capacity (never the running device's).
    pub workspace_sms: u32,
    /// A FITQ WS A8 program's own regions (#659); absent for every A16 program.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitq_a8: Option<FitqA8SegmentExtents>,
}

/// The FITQ WS A8 merged-wave arena (fork `mixed_trellis_segment_scratch_regions`),
/// as the exporter records it: INT8 rotation rows (one per token under the shared
/// or broadcast SUH, else one per route) and their 1/16 metadata, packed INT8
/// activations per route, the fixed-point accumulator workspace, and an `fc2`
/// region of FC2 token-range route tables appended after the shared twelve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitqA8SegmentExtents {
    pub rotation_row_bytes: u64,
    pub rotation_per_token: bool,
    pub activated_stride_bytes: u64,
    pub workspace_words: u64,
    pub fc2_bytes: u64,
}

/// Region names of an EXL3 WS segment arena, in arena order.
pub const EXL3_SEGMENT_REGIONS: [&str; 12] = ["block_expert_ids", "packed_route_indices", "packed_route_count",
    "expert_offsets", "expert_counts", "rotation_gate", "fc1", "activated", "output", "fc1_scratch",
    "fc2_scratch", "workspace"];

impl Exl3SegmentGeometry {
    /// The measured compact pairs are keyed by TP world and stored H128
    /// pitch. Different rotations can share a pitch (GLM TP6 and TP7).
    pub fn qualified_compact(geometry: crate::ExpertGeometry, world: usize, width: usize) -> bool {
        let Some(family) = geometry.family() else { return false; };
        let entry = crate::tp_units::spark_package_entry(&format!("{family}:exl3"));
        entry["compact_segment_layouts"][world.to_string()].as_u64() == Some(width as u64)
    }

    /// Private trellis table bound alongside the arena, as recorded in the SM121 exports.
    pub const LUT_BYTES: u64 = 4096;
    /// FP32-reply (BF16 ingress, native FP32 token sums) layouts whose merged
    /// waves are measured byte-identical to singleton units. Keyed by TP
    /// world and stored width (`fp32_segment_layouts` in the package ranges).
    pub fn qualified_fp32(geometry: crate::ExpertGeometry, world: usize, width: usize) -> bool {
        let Some(family) = geometry.family().filter(|_| geometry.fp32_combined_reply()) else { return false; };
        let entry = crate::tp_units::spark_package_entry(&format!("{family}:exl3"));
        entry["fp32_segment_layouts"][world.to_string()].as_u64() == Some(width as u64)
    }

    /// Partial-reply (per-expert output norm) layouts whose merged waves are
    /// measured byte-identical to singleton units: the row-addressed core
    /// followed by each member's own partial epilogue. Keyed by TP world and
    /// stored width (`partial_segment_layouts` in the package ranges).
    pub fn qualified_partial(geometry: crate::ExpertGeometry, world: usize, width: usize) -> bool {
        let Some(family) = geometry.family().filter(|_| geometry.partial_replies()) else { return false; };
        let entry = crate::tp_units::spark_package_entry(&format!("{family}:exl3"));
        entry["partial_segment_layouts"][world.to_string()].as_u64() == Some(width as u64)
    }

    /// The shipped Spark segments program for one rank's stored width: the
    /// exporter's fixed WS policy (64-row route blocks, the SM121 AOT
    /// workspace of 48 SMs, the compiled 8192-row maximum). The planner
    /// derives it; the worker requires the installed package to equal it.
    pub fn for_spark(hidden: u32, width: u32, topk: u32, experts: u32) -> Self {
        const BLOCK: u32 = 64;
        let routes = u64::from(SEGMENT_MAX_ROWS) * u64::from(topk);
        let bound = routes + u64::from(experts) * u64::from(BLOCK - 1);
        let slots = if routes < u64::from(experts) { (routes * u64::from(BLOCK)).min(bound) } else { bound };
        Self { maximum: SEGMENT_MAX_ROWS, hidden, intermediate: width, topk, experts, block: BLOCK,
            max_m_blocks: u32::try_from(slots.div_ceil(u64::from(BLOCK))).unwrap_or(u32::MAX), workspace_sms: 48,
            fitq_a8: None }
    }

    /// The shared Spark policy fields, without a codebook's own regions.
    pub fn base(self) -> Self { Self { fitq_a8: None, ..self } }

    /// Every region's name and byte size at `rows` live rows, in arena order:
    /// the shared twelve ([`Self::regions`]), with a FITQ WS A8 program's
    /// rotation, metadata, activation and workspace extents and its `fc2`
    /// tables last. `None` on an invalid extent.
    pub fn named_regions(self, rows: u32) -> Option<Vec<(&'static str, u64)>> {
        let mut regions: Vec<(&'static str, u64)> = EXL3_SEGMENT_REGIONS.into_iter().zip(self.shared_regions(rows)?).collect();
        let Some(a8) = self.fitq_a8 else { return Some(regions) };
        if a8.activated_stride_bytes == 0 || a8.workspace_words == 0 || a8.rotation_row_bytes % 16 != 0 {
            return None;
        }
        let routes = u64::from(rows) * u64::from(self.topk);
        let rotation = if a8.rotation_per_token { u64::from(rows) } else { routes }.checked_mul(a8.rotation_row_bytes)?;
        for (name, bytes) in regions.iter_mut() {
            match *name {
                "rotation_gate" => *bytes = rotation.max(16),
                "fc1" => *bytes = (rotation / 16).max(16),
                "activated" => *bytes = routes.checked_mul(a8.activated_stride_bytes)?,
                "workspace" => *bytes = a8.workspace_words.checked_mul(4)?,
                _ => {}
            }
        }
        regions.push(("fc2", a8.fc2_bytes.max(16)));
        Some(regions)
    }

    /// Each named region's offset and bytes, and the arena total, at `rows`.
    pub fn named_layout(self, rows: u32) -> Option<(Vec<(&'static str, u64, u64)>, u64)> {
        let mut at = 0u64;
        let regions = self.named_regions(rows)?.into_iter().map(|(name, bytes)| {
            let offset = at;
            at = at.checked_add(bytes.div_ceil(256) * 256)?;
            Some((name, offset, bytes))
        }).collect::<Option<Vec<_>>>()?;
        Some((regions, at))
    }

    /// Byte sizes of every region at `rows` live rows, in arena order (fork
    /// `exl3_ws_segment_scratch_regions`). Each region starts on 256 bytes.
    /// The route tables (block-expert ids, packed route indices) keep the
    /// compiled maximum: the route-pack program compiled at the maximum
    /// validates and initializes its whole bucket. `None` on an invalid extent.
    /// The shared formula only: `None` for a FITQ WS A8 program, whose arena
    /// is [`Self::named_regions`].
    pub fn regions(self, rows: u32) -> Option<[u64; 12]> {
        if self.fitq_a8.is_some() { return None; }
        self.shared_regions(rows)
    }

    fn shared_regions(self, rows: u32) -> Option<[u64; 12]> {
        if rows == 0 || rows > self.maximum || self.maximum > SEGMENT_MAX_ROWS
            || [self.hidden, self.intermediate, self.topk, self.experts, self.workspace_sms].contains(&0)
            || !matches!(self.block, 16 | 32 | 64) { return None; }
        let slots = |routes: u64| {
            let bound = routes + u64::from(self.experts) * (u64::from(self.block) - 1);
            if routes < u64::from(self.experts) { (routes * u64::from(self.block)).min(bound) } else { bound }
        };
        let routes = u64::from(rows) * u64::from(self.topk);
        let maximum_slots = slots(u64::from(self.maximum) * u64::from(self.topk));
        if u64::from(self.max_m_blocks) < maximum_slots.div_ceil(u64::from(self.block)) { return None; }
        let (h, i, e) = (u64::from(self.hidden), u64::from(self.intermediate), u64::from(self.experts));
        Some([4 * u64::from(self.max_m_blocks), 4 * maximum_slots, 4, 4 * (e + 1), 4 * e,
            2 * routes * h, 4 * routes * i, 2 * routes * i, 8 * u64::from(rows), 4, 4,
            4 * (4 * u64::from(self.workspace_sms) + 2)])
    }

    /// Each region's offset and the arena's total bytes at `rows`.
    pub fn layout(self, rows: u32) -> Option<([u64; 12], u64)> {
        let regions = self.regions(rows)?;
        let mut offsets = [0u64; 12];
        let mut at = 0u64;
        for (offset, bytes) in offsets.iter_mut().zip(regions) {
            *offset = at;
            at = at.checked_add(bytes.div_ceil(256) * 256)?;
        }
        Some((offsets, at))
    }
}

/// Pack mutually exclusive singleton shared-scratch buffers (`singleton_regions`,
/// `(name, bytes)`, each 256-byte aligned) into the non-`workspace` scratch
/// regions of one EXL3 segment arena (`segment_layout`, `segment_total` from
/// [`Exl3SegmentGeometry::named_layout`]).
///
/// Regions are packed in descending aligned-size order (breaking ties
/// deterministically by raw size descending, then region name ascending) using
/// first-fit before `"workspace"` and overflow after `"workspace"`. Every
/// segment region keeps its exact `named_layout` offset, while `"workspace"`
/// (the only `zero_on_create` segment region) is strictly untouched by every
/// singleton buffer. Returns `(singleton_offsets, slab_bytes)` with offsets in
/// the caller's original `singleton_regions` order.
pub fn pack_exl3_shared_with_segment(
    segment_layout: &[(&str, u64, u64)],
    segment_total: u64,
    singleton_regions: &[(&str, u64)],
) -> Option<(Vec<u64>, u64)> {
    let &(_, ws_off, ws_bytes) = segment_layout.iter().find(|&&(name, _, _)| name == "workspace")?;
    let ws_end = ws_off.checked_add(ws_bytes.div_ceil(256).checked_mul(256)?)?;
    if ws_end > segment_total {
        return None;
    }
    let mut aligned = Vec::with_capacity(singleton_regions.len());
    for &(_, size) in singleton_regions {
        aligned.push(size.max(16).div_ceil(256).checked_mul(256)?);
    }
    let mut order: Vec<usize> = (0..singleton_regions.len()).collect();
    order.sort_by(|&a, &b| {
        aligned[b]
            .cmp(&aligned[a])
            .then_with(|| singleton_regions[b].1.cmp(&singleton_regions[a].1))
            .then_with(|| singleton_regions[a].0.cmp(singleton_regions[b].0))
            .then_with(|| a.cmp(&b))
    });
    let mut before = 0u64;
    let mut after = ws_end;
    let mut offsets = vec![0u64; singleton_regions.len()];
    for idx in order {
        let size = aligned[idx];
        if before.checked_add(size)? <= ws_off {
            offsets[idx] = before;
            before = before.checked_add(size)?;
        } else {
            offsets[idx] = after;
            after = after.checked_add(size)?;
        }
    }
    Some((offsets, segment_total.max(after)))
}

/// Exact streamed intermediate arena with the compiled tile-table offset.
/// This does not include row descriptors, wire frames or singleton scratch.
pub fn segment_scratch_bytes(hidden: u32, experts: u32, topk: u32, arithmetic: SegmentArithmetic,
    rows: u32, maximum: u32) -> Option<u64> {
    let width = match arithmetic {
        SegmentArithmetic::Stream { act_row_bytes } | SegmentArithmetic::Mxfp8 { act_row_bytes } => act_row_bytes,
        SegmentArithmetic::Nvfp4A4 { slice } => slice };
    if hidden == 0 || experts == 0 || topk == 0 || width == 0
        || rows == 0 || rows > maximum || maximum > SEGMENT_MAX_ROWS { return None; }
    let align = |n: u64| n.checked_add(1023).map(|n| n / 1024 * 1024);
    let tiles = |p: u64| p.div_ceil(128) + u64::from(experts).min(p);
    let pairs = u64::from(rows) * u64::from(topk);
    let bound = u64::from(maximum) * u64::from(topk);
    let padded = tiles(pairs).checked_mul(128)?;
    let meta = align((4 + 3 * u64::from(experts) + tiles(bound)).checked_mul(4)?)?;
    let routes = align(pairs.checked_mul(4)?)?.checked_mul(2)?;
    let middle = match arithmetic {
        SegmentArithmetic::Stream { act_row_bytes } | SegmentArithmetic::Mxfp8 { act_row_bytes } =>
            align(padded.checked_mul(u64::from(act_row_bytes))?)?,
        SegmentArithmetic::Nvfp4A4 { slice } => {
            let (h, i) = (u64::from(hidden), u64::from(slice));
            align(padded.checked_mul(h / 2)?)?.checked_add(align(padded.checked_mul(h / 16)?)?)?
                .checked_add(align(padded.checked_mul(i / 2)?)?)?.checked_add(align(padded.checked_mul(i / 16)?)?)?
        }
    };
    let output = align(pairs.checked_mul(u64::from(hidden))?.checked_mul(2)?)?;
    let gamma = if matches!(arithmetic, SegmentArithmetic::Mxfp8 { .. }) { align(pairs.checked_mul(4)?)? } else { 0 };
    meta.checked_add(routes)?.checked_add(middle)?.checked_add(output)?.checked_add(gamma)
}

/// Bytes of one MXFP8 down-input row of a `slice`-wide intermediate: E4M3
/// codes then UE8M0 per 32, padded to 16 bytes (SparkInfer `mxfp8_down_row_bytes`).
pub fn mxfp8_act_row_bytes(slice: u32) -> Option<u32> {
    if slice == 0 || slice % 32 != 0 { return None; }
    let bytes = (u64::from(slice) + u64::from(slice / 32)).div_ceil(16) * 16;
    u32::try_from(bytes).ok()
}

/// Bytes one owner holds at its extents, from the planner's census or the
/// worker's installed artifacts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OwnerBytes {
    pub scratch: u64,
    pub io: u64,
    /// Per queued unit; multiplied by `buffered_units` only.
    pub pinned_staging: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExecutionAdmissionError {
    #[error("Spark decode lane count {lanes} must be 1..={maximum}")]
    DecodeLanes { lanes: usize, maximum: usize },
    #[error("{owner} live capacity {capacity} requires a covering export, got {compiled}")]
    Capacity { owner: &'static str, capacity: u32, compiled: u32 },
    #[error("{owner} capacity {rows} has no covering export in the package ladder {exports:?}")]
    Uncovered { owner: &'static str, rows: u32, exports: Vec<u32> },
    #[error("Spark prefill unit rows {unit_rows} must be 1..={capacity}")]
    UnitRows { unit_rows: u32, capacity: u32 },
    #[error("Spark prefill buffered units {units} must be 1..={maximum}")]
    BufferedUnits { units: u8, maximum: u8 },
    #[error("Spark decode lane {lane} is outside {lanes} admitted lanes")]
    DecodeLane { lane: u32, lanes: usize },
    #[error("{owner} rows {rows} exceed admitted capacity {capacity}, or are empty")]
    Rows { owner: &'static str, rows: u32, capacity: u32 },
}

/// The smallest export in `exports` that covers `rows` live rows.
pub fn covering_export(exports: &[u32], rows: u32) -> Option<u32> {
    exports.iter().copied().filter(|&export| export >= rows).min()
}

impl SparkExecutions {
    /// The one admission constructor: `decode_rows` per decode lane, the
    /// admitted prefill extent (`prefill_rows`), the selected unit and the
    /// retained unit count, with every compiled capacity taken from
    /// the package's export ladder. An uncovered capacity is a typed refusal,
    /// never a silently larger or smaller owner.
    pub fn admit(decode_rows: &[u32], prefill_rows: u32, unit_rows: u32, buffered_units: u8, exports: &[u32])
        -> Result<Self, ExecutionAdmissionError> {
        let cover = |owner, rows| covering_export(exports, rows).filter(|_| rows > 0)
            .ok_or_else(|| ExecutionAdmissionError::Uncovered { owner, rows, exports: exports.to_vec() });
        let decode = decode_rows.iter().map(|&rows| Ok(DecodeExecution { capacity: rows,
            compiled_capacity: cover("decode", rows)? })).collect::<Result<Vec<_>, _>>()?;
        let plan = Self { decode, prefill: PrefillExecution { capacity: prefill_rows,
            compiled_capacity: cover("prefill", prefill_rows)?, unit_rows, buffered_units } };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<(), ExecutionAdmissionError> {
        if self.decode.is_empty() || self.decode.len() > MAX_SPARK_DECODE_LANES {
            return Err(ExecutionAdmissionError::DecodeLanes { lanes: self.decode.len(), maximum: MAX_SPARK_DECODE_LANES });
        }
        let check = |owner, capacity, compiled| {
            if capacity == 0 || compiled < capacity || compiled > 4096 {
                Err(ExecutionAdmissionError::Capacity { owner, capacity, compiled })
            } else { Ok(()) }
        };
        for lane in &self.decode { check("decode", lane.capacity, lane.compiled_capacity)?; }
        check("prefill", self.prefill.capacity, self.prefill.compiled_capacity)?;
        if !(1..=self.prefill.capacity).contains(&self.prefill.unit_rows) {
            return Err(ExecutionAdmissionError::UnitRows { unit_rows: self.prefill.unit_rows,
                capacity: self.prefill.capacity });
        }
        if !(1..=MAX_BUFFERED_PREFILL_UNITS).contains(&self.prefill.buffered_units) {
            return Err(ExecutionAdmissionError::BufferedUnits { units: self.prefill.buffered_units,
                maximum: MAX_BUFFERED_PREFILL_UNITS });
        }
        Ok(())
    }

    /// Every owner's extents: each decode owner holds one unit of its own
    /// capacity; the prefill owner holds `buffered_units` units of `unit_rows`.
    pub fn owners(&self) -> impl Iterator<Item = OwnerExtent> + '_ {
        self.decode.iter().enumerate().map(|(lane, owner)| OwnerExtent { owner: ExecutionOwner::Decode(lane),
            capacity: owner.capacity, compiled: owner.compiled_capacity, staging_rows: owner.capacity, buffered_units: 1 })
            .chain(std::iter::once(OwnerExtent { owner: ExecutionOwner::Prefill, capacity: self.prefill.capacity,
                compiled: self.prefill.compiled_capacity, staging_rows: self.prefill.unit_rows,
                buffered_units: self.prefill.buffered_units }))
    }

    /// The one workspace sum shared by planner and worker: scratch and device
    /// I/O once per owner, pinned staging times its queued units. `None` on
    /// overflow; `bytes` errors propagate.
    pub fn workspace_bytes<E>(&self, mut bytes: impl FnMut(OwnerExtent) -> Result<OwnerBytes, E>)
        -> Result<Option<crate::expert_geometry::SparkWorkspaceBytes>, E> {
        let owners = self.owners().map(|extent| bytes(extent).map(|owner| crate::expert_geometry::SparkOwnerWorkspace {
            scratch_bytes: owner.scratch, io_bytes: owner.io, pinned_staging_bytes: owner.pinned_staging,
            buffered_units: extent.buffered_units })).collect::<Result<Vec<_>, E>>()?;
        Ok(crate::expert_geometry::spark_owner_workspace_bytes(owners))
    }

    /// Largest live rows any owner admits.
    pub fn capacity(&self) -> u32 {
        self.decode.iter().map(|lane| lane.capacity).fold(self.prefill.capacity, u32::max)
    }

    /// Largest compiled export any owner loads.
    pub fn compiled_capacity(&self) -> u32 {
        self.decode.iter().map(|lane| lane.compiled_capacity).fold(self.prefill.compiled_capacity, u32::max)
    }

    /// Validate a request against its typed owner before any GPU launch:
    /// `decode_lane` is `Some` for Decode/MtpVerify rows and `None` for
    /// Prefill/Benchmark rows. An endpoint lane never selects prefill scratch.
    pub fn owner(&self, decode_lane: Option<u32>, rows: u32) -> Result<ExecutionOwner, ExecutionAdmissionError> {
        self.validate()?;
        let (owner, capacity, name) = match decode_lane {
            None => (ExecutionOwner::Prefill, self.prefill.unit_rows, "prefill"),
            Some(lane) => {
                let entry = self.decode.get(lane as usize)
                    .ok_or(ExecutionAdmissionError::DecodeLane { lane, lanes: self.decode.len() })?;
                (ExecutionOwner::Decode(lane as usize), entry.capacity, "decode")
            }
        };
        if rows == 0 || rows > capacity {
            return Err(ExecutionAdmissionError::Rows { owner: name, rows, capacity });
        }
        Ok(owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LADDER: [u32; 9] = crate::EXL3_CAPACITIES;

    #[test]
    fn fitq_a8_segment_arena_matches_the_recorded_export_and_shrinks_with_live_rows() {
        // GLM Flash TP2 width 1024 `m8192-segments-a8` (SM121 CPU export of the #657
        // winner, shared FC1 rotation): the fork's regions and their 256-byte offsets.
        let a8 = FitqA8SegmentExtents { rotation_row_bytes: 4096, rotation_per_token: true,
            activated_stride_bytes: 1088, workspace_words: 4_202_880, fc2_bytes: 414_720 };
        let geometry = Exl3SegmentGeometry { fitq_a8: Some(a8), ..Exl3SegmentGeometry::for_spark(4096, 1024, 8, 288) };
        assert_eq!(geometry.base(), Exl3SegmentGeometry::for_spark(4096, 1024, 8, 288));
        let (regions, total) = geometry.named_layout(8192).unwrap();
        let recorded = [("block_expert_ids", 5232, 0), ("packed_route_indices", 334_720, 5376),
            ("packed_route_count", 4, 340_224), ("expert_offsets", 1156, 340_480), ("expert_counts", 1152, 341_760),
            ("rotation_gate", 33_554_432, 343_040), ("fc1", 2_097_152, 33_897_472), ("activated", 71_303_168, 35_994_624),
            ("output", 65_536, 107_297_792), ("fc1_scratch", 4, 107_363_328), ("fc2_scratch", 4, 107_363_584),
            ("workspace", 16_811_520, 107_363_840), ("fc2", 414_720, 124_175_360)];
        assert_eq!(regions.iter().map(|&(name, offset, bytes)| (name, bytes, offset)).collect::<Vec<_>>(), recorded);
        assert_eq!(total, 124_590_080);
        // The shared formula refuses an A8 program instead of sizing the wrong arena.
        assert_eq!((geometry.regions(8192), geometry.layout(8192)), (None, None));
        // Two 2752-row units: rotation rows per token, activations per route, the
        // accumulator workspace and FC2 tables fixed.
        let live = geometry.named_regions(5504).unwrap().into_iter().collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!((live["rotation_gate"], live["fc1"], live["activated"], live["output"], live["workspace"], live["fc2"]),
            (5504 * 4096, 5504 * 256, 5504 * 8 * 1088, 5504 * 8, 16_811_520, 414_720));
        assert!(geometry.named_layout(5504).unwrap().1 < total);
        // Per-route rotation rows and a program without prerotation.
        let routed = Exl3SegmentGeometry { fitq_a8: Some(FitqA8SegmentExtents { rotation_per_token: false, ..a8 }), ..geometry };
        assert_eq!(routed.named_regions(10).unwrap()[5], ("rotation_gate", 80 * 4096));
        let inline = Exl3SegmentGeometry { fitq_a8: Some(FitqA8SegmentExtents { rotation_row_bytes: 0, ..a8 }), ..geometry };
        assert_eq!(&inline.named_regions(10).unwrap()[5..7], &[("rotation_gate", 16), ("fc1", 16)]);
        assert!(geometry.named_layout(8193).is_none());
        // A16 programs keep the shared formula under the named layout.
        let a16 = Exl3SegmentGeometry::for_spark(4096, 1024, 8, 288);
        assert_eq!(a16.named_layout(5504).unwrap().1, a16.layout(5504).unwrap().1);
    }

    #[test]
    fn segmented_allocation_uses_live_sum_and_keeps_decode_unchanged() {
        let plan = SparkExecutions::admit(&[64], 4096, 2752, 3, &LADDER).unwrap();
        let owners = plan.owners().collect::<Vec<_>>();
        assert_eq!(owners[0].segment_rows(), None);
        // One merged launch holds two units; all three stage.
        assert_eq!(owners[1].segment_rows(), Some(5504));
        assert_eq!(owners[1].staged_rows(), Some(8256));
        assert_eq!(owners[0].staged_rows(), None);
        let stream = SegmentArithmetic::Stream { act_row_bytes: 768 };
        let size = |rows| segment_scratch_bytes(4096, 256, 8, stream, rows, SEGMENT_MAX_ROWS).unwrap();
        assert!(size(5504) < size(SEGMENT_MAX_ROWS));
        assert_eq!(size(5504), 420_051_968);
        assert!(segment_scratch_bytes(4096, 256, 8, stream, SEGMENT_MAX_ROWS + 1, SEGMENT_MAX_ROWS).is_none());
        assert!(segment_scratch_bytes(4096, 256, 8, stream, 0, SEGMENT_MAX_ROWS).is_none());
        assert!(segment_scratch_bytes(4096, 256, 8, stream, 4096, 16384).is_none(), "code bound above 2 units");
    }

    #[test]
    fn exl3_ws_segment_arena_matches_the_fork_formula_at_live_rows() {
        // GLM 5.3 TP4 rank width 512, K4/K5, block 64, SM121 workspace 48: the
        // fork's `exl3_ws_segment_scratch_bytes` (sparkinfer #342) at each size,
        // and the exported compiled-maximum arena (8192 rows).
        let glm = Exl3SegmentGeometry { maximum: 8192, hidden: 6144, intermediate: 512, topk: 8,
            experts: 256, block: 64, max_m_blocks: 1276, workspace_sms: 48, fitq_a8: None };
        for (rows, bytes) in [(2048, 252_010_496), (2752, 338_523_648), (4096, 503_685_120),
            (5504, 676_711_424), (8192, 1_007_034_368)] {
            assert_eq!(glm.layout(rows).unwrap().1, bytes, "rows {rows}");
        }
        let (offsets, _) = glm.layout(8192).unwrap();
        assert_eq!(offsets[5], 334_336, "rotation_gate follows the compiled block table");
        assert_eq!(offsets[8], 1_006_967_296, "output-address table offset");
        assert!(glm.layout(8193).is_none() && glm.layout(0).is_none());
        assert!(Exl3SegmentGeometry { max_m_blocks: 1, ..glm }.layout(1).is_none(), "undersized block table");
        // The planner's derivation equals the exported GLM TP4 and GLM Flash TP2 programs.
        assert_eq!(Exl3SegmentGeometry::for_spark(6144, 512, 8, 256), glm);
        let flash = Exl3SegmentGeometry::for_spark(4096, 1024, 8, 288);
        assert_eq!(flash.max_m_blocks, 1308);
        assert_eq!(flash.layout(8192).unwrap().1, 939_934_208, "exported GLM Flash TP2 arena");
    }

    #[test]
    fn mxfp8_segment_scratch_matches_the_fork_stream_regions() {
        // Inkling 2 MXFP8 TP6 (H 4608, 384 experts, top-8, slice 384): the fork's
        // fp8_moe_scratch_bytes(g, "stream", rows, wire, max_rows=8192) at pinned
        // SparkInfer 2b084e9d, which carries the route-weight plane after the down output.
        let act = mxfp8_act_row_bytes(384).unwrap();
        assert_eq!(act, 400, "396 bytes padded to 16");
        let mxfp8 = SegmentArithmetic::Mxfp8 { act_row_bytes: act };
        for (rows, bytes) in [(1, 546_816), (4096, 335_160_320), (5504, 443_610_112), (8192, 650_650_624)] {
            assert_eq!(segment_scratch_bytes(4608, 384, 8, mxfp8, rows, SEGMENT_MAX_ROWS), Some(bytes), "rows {rows}");
            // The plain stream list lacks exactly the F32 route-weight plane.
            let plain = segment_scratch_bytes(4608, 384, 8, SegmentArithmetic::Stream { act_row_bytes: act }, rows,
                SEGMENT_MAX_ROWS).unwrap();
            assert_eq!(bytes - plain, (u64::from(rows) * 8 * 4).div_ceil(1024) * 1024);
        }
        assert!(mxfp8_act_row_bytes(0).is_none() && mxfp8_act_row_bytes(400).is_none());
        // The largest 32-aligned slices pack past u32: refused, never wrapped.
        assert!(mxfp8_act_row_bytes(u32::MAX - 31).is_none());
        assert_eq!(mxfp8_act_row_bytes(4_160_749_536), Some(4_290_772_960));
    }

    #[test]
    fn nvfp4_a4_segment_scratch_matches_the_exporter_region_list() {
        // MiniMax TP3 (H 6144, 128 experts, top-4, slice 1024) at the 2 x 2752
        // merged wave: the fork's `_regions(stream, a4, fused)` with the
        // compiled 8192-row tile table (test_cuteafd_expert_dispatch_policy).
        let (h, e, k, i, rows) = (6144u64, 128u64, 4u64, 1024u64, 5504u64);
        let align = |n: u64| n.div_ceil(1024) * 1024;
        let pairs = rows * k;
        let padded = (pairs.div_ceil(128) + e.min(pairs)) * 128;
        let expected = align(4 * (4 + 3 * e + 8192 * k / 128 + e)) + 2 * align(pairs * 4)
            + align(padded * h / 2) + align(padded * h / 16) + align(padded * i / 2) + align(padded * i / 16)
            + align(pairs * h * 2);
        let a4 = SegmentArithmetic::Nvfp4A4 { slice: 1024 };
        assert_eq!(segment_scratch_bytes(6144, 128, 4, a4, 5504, SEGMENT_MAX_ROWS), Some(expected));
        assert!(segment_scratch_bytes(6144, 128, 4, a4, 5504, SEGMENT_MAX_ROWS).unwrap()
            < segment_scratch_bytes(6144, 128, 4, a4, 8192, SEGMENT_MAX_ROWS).unwrap());
    }

    #[test]
    fn admission_takes_covering_exports_from_the_package_ladder() {
        let plan = SparkExecutions::admit(&[64, 80], 4096, 2752, 3, &LADDER).unwrap();
        assert_eq!(plan.decode, [DecodeExecution { capacity: 64, compiled_capacity: 80 },
            DecodeExecution { capacity: 80, compiled_capacity: 80 }]);
        assert_eq!(plan.prefill, PrefillExecution { capacity: 4096, compiled_capacity: 4096,
            unit_rows: 2752, buffered_units: 3 });
        assert_eq!((plan.capacity(), plan.compiled_capacity()), (4096, 4096));
        let encoded = serde_json::to_vec(&plan).unwrap();
        assert_eq!(serde_json::from_slice::<SparkExecutions>(&encoded).unwrap(), plan);
        // Native packages export only m1/m80/main.
        let native = SparkExecutions::admit(&[64], 2752, 2752, 1, &[1, 80, 4096]).unwrap();
        assert_eq!((native.decode[0].compiled_capacity, native.prefill.compiled_capacity), (80, 4096));
    }

    #[test]
    fn uncovered_decode_or_prefill_capacity_is_a_typed_refusal() {
        assert_eq!(SparkExecutions::admit(&[128], 4096, 4096, 1, &[1, 80, 4096]).unwrap().decode[0].compiled_capacity, 4096);
        assert!(matches!(SparkExecutions::admit(&[96], 1024, 1024, 1, &[1, 80, 1024]).unwrap().decode[0],
            DecodeExecution { compiled_capacity: 1024, .. }));
        assert_eq!(SparkExecutions::admit(&[81], 64, 64, 1, &[1, 64, 80]).unwrap_err(),
            ExecutionAdmissionError::Uncovered { owner: "decode", rows: 81, exports: vec![1, 64, 80] });
        assert!(matches!(SparkExecutions::admit(&[64], 4097, 4097, 1, &LADDER),
            Err(ExecutionAdmissionError::Uncovered { owner: "prefill", rows: 4097, .. })));
        assert!(matches!(SparkExecutions::admit(&[0], 4096, 4096, 1, &LADDER),
            Err(ExecutionAdmissionError::Uncovered { owner: "decode", rows: 0, .. })));
        assert!(matches!(SparkExecutions::admit(&[], 4096, 4096, 1, &LADDER), Err(ExecutionAdmissionError::DecodeLanes { .. })));
        assert!(matches!(SparkExecutions::admit(&[64; 3], 4096, 4096, 1, &LADDER), Err(ExecutionAdmissionError::DecodeLanes { .. })));
        for units in [0, 5] {
            assert!(matches!(SparkExecutions::admit(&[64], 4096, 2048, units, &LADDER),
                Err(ExecutionAdmissionError::BufferedUnits { .. })));
        }
        assert_eq!(SparkExecutions::admit(&[64], 2048, 2752, 3, &LADDER).unwrap_err(),
            ExecutionAdmissionError::UnitRows { unit_rows: 2752, capacity: 2048 });
    }

    #[test]
    fn workspace_charges_one_prefill_scratch_and_divides_the_reserve_into_units() {
        let bytes = |plan: &SparkExecutions| plan.workspace_bytes(|extent| Ok::<_, ()>(OwnerBytes {
            scratch: u64::from(extent.compiled) * 1000, io: u64::from(extent.capacity) * 10,
            pinned_staging: u64::from(extent.staging_rows) })).unwrap().unwrap();
        let mut totals = Vec::new();
        for (unit, units) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4)] {
            let plan = SparkExecutions::admit(&[64, 64], 4096, unit, units, &LADDER).unwrap();
            let total = bytes(&plan);
            assert_eq!(total.device_bytes, 2 * (80_000 + 640) + 4_096_000 + 40_960);
            assert_eq!(total.pinned_bytes, 2 * 64 + u64::from(unit) * u64::from(units));
            totals.push(total.device_bytes);
        }
        // More waves never add scratch: the reserve is divided, not multiplied.
        assert!(totals.windows(2).all(|pair| pair[0] == pair[1]));
    }

    #[test]
    fn typed_owners_keep_decode_prefill_and_buffered_io_independent() {
        let plan = SparkExecutions { decode: vec![
            DecodeExecution { capacity: 80, compiled_capacity: 80 },
            DecodeExecution { capacity: 64, compiled_capacity: 256 }],
            prefill: PrefillExecution { capacity: 4096, compiled_capacity: 4096, unit_rows: 2752, buffered_units: 3 } };
        plan.validate().unwrap();
        assert_eq!(plan.owner(Some(0), 80).unwrap(), ExecutionOwner::Decode(0));
        assert_eq!(plan.owner(Some(1), 64).unwrap(), ExecutionOwner::Decode(1));
        assert_eq!(plan.owner(None, 2752).unwrap(), ExecutionOwner::Prefill);
        assert!(matches!(plan.owner(Some(1), 65), Err(ExecutionAdmissionError::Rows { .. })));
        assert!(matches!(plan.owner(Some(2), 1), Err(ExecutionAdmissionError::DecodeLane { .. })));
        assert!(matches!(plan.owner(None, 2753), Err(ExecutionAdmissionError::Rows { capacity: 2752, .. })));
        assert!(plan.owner(None, 0).is_err());
        let mut invalid = plan.clone(); invalid.decode[0].compiled_capacity = 64;
        assert!(matches!(invalid.validate(), Err(ExecutionAdmissionError::Capacity { owner: "decode", .. })));
        invalid = plan.clone(); invalid.prefill.compiled_capacity = 2048;
        assert!(matches!(invalid.validate(), Err(ExecutionAdmissionError::Capacity { owner: "prefill", .. })));
        invalid = plan; invalid.decode.clear();
        assert!(matches!(invalid.validate(), Err(ExecutionAdmissionError::DecodeLanes { .. })));
    }
}

#[cfg(test)]
mod segment_input_tests {
    use super::*;
    #[test]
    fn input_planes_charge_staged_ingress_rows_and_keep_bf16_readers_disjoint() {
        for (capacity, unit, count) in [(4096, 2752, 3), (4096, 769, 3), (1024, 1024, 2)] {
            let rows = unit * count;
            // FP8 K32 wire rows, BF16 rows (NVFP4 A4) and a packed NVFP4 wire row.
            for row_bytes in [4224u32, 8192, 4096 * 9 / 16 + 16] {
                let staged = u64::from(rows) * u64::from(row_bytes);
                assert_eq!(segment_input_bytes(capacity, rows, row_bytes, None),
                    Some(staged.max(u64::from(capacity) * u64::from(row_bytes))));
                let sibling = u64::from(capacity) * 8192;
                assert_eq!(segment_input_bytes(capacity, rows, row_bytes, Some(8192)), Some(sibling + staged));
                assert!(sibling + staged > sibling.max(staged), "aliasing the BF16 plane would undercharge");
            }
        }
    }
}

/// Capacity contract declared by the installed expert artifact. No family or
/// canonical row ladder participates in native decode-state admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpertExportCapacities {
    pub capacities: Vec<u32>,
    pub decode: Vec<u32>,
}
impl ExpertExportCapacities {
    pub fn from_manifest(manifest: &serde_json::Value) -> Result<Self, String> {
        let variants = manifest["variants"].as_array().ok_or("missing expert variants")?;
        let capacities = variants.iter().map(|variant| {
            variant.get("requested_rows").unwrap_or(&variant["capacity_rows"])
                .as_u64().and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0 && n <= 4096).ok_or("invalid expert export capacity")
        }).collect::<Result<Vec<_>, _>>()?;
        let decode = manifest["decode_capacities"].as_array().ok_or("missing expert decode_capacities")?
            .iter().map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid expert decode capacity")).collect::<Result<Vec<_>, _>>()?;
        let mut capacities = capacities;
        capacities.sort_unstable();
        let exports = Self { capacities, decode };
        exports.validate()?;
        Ok(exports)
    }

    /// Revalidate contracts received through the installed worker report.
    pub fn validate(&self) -> Result<(), String> {
        if self.capacities.is_empty()
            || self.capacities.iter().any(|&n| n == 0 || n > 4096)
            || !self.capacities.windows(2).all(|p| p[0] < p[1])
            || self.decode.first() != Some(&1) || !self.decode.windows(2).all(|p| p[0] < p[1])
            || self.decode.iter().any(|n| !self.capacities.contains(n)) {
            return Err("expert decode capacities must be ordered, unique compiled exports starting at m1".into());
        }
        Ok(())
    }

    pub fn covering(&self, rows: usize) -> Result<Vec<u32>, String> {
        let compiled = self.capacities.iter().copied().find(|&n| n as usize >= rows && rows > 0)
            .ok_or_else(|| format!("expert package does not cover {rows} rows"))?;
        Ok(self.capacities.iter().copied().filter(|&n| n <= compiled).collect())
    }

    pub fn grouped_decode(&self, compiled: u32) -> Result<u32, String> {
        if !self.capacities.contains(&compiled) { return Err(format!("missing compiled expert m{compiled}")); }
        self.decode.iter().copied().filter(|&n| n <= compiled).next_back()
            .ok_or_else(|| "expert package lacks admitted decode cover".into())
    }
}

#[cfg(test)]
mod expert_capacity_tests {
    use super::ExpertExportCapacities;
    #[test]
    fn shared_recipe_matches_target_and_draft_export_contracts() {
        for family in ["v41", "dsv4f", "dsv4p"] {
            for role in ["spark", "spark_tp2", "spark_tp3", "spark_tp6", "spark_tp8", "spark_w320", "rtx_backbone", "rtx_tp2", "coordinator", "dspark_tp2"] {
                let recipe = crate::mxfp4_layouts::native_export_capacities(family, role);
                let value = serde_json::json!({"decode_capacities":recipe.decode,
                    "variants":recipe.capacities.iter().map(|n| serde_json::json!({"capacity_rows":n})).collect::<Vec<_>>()});
                assert_eq!(ExpertExportCapacities::from_manifest(&value).unwrap(), recipe);
                let expected = match (family, role) {
                    ("v41", "spark" | "spark_tp6" | "spark_tp8") => crate::V41_SPARK_MAX_DECODE_ROWS as u32,
                    ("v41", "coordinator" | "dspark_tp2") => 80,
                    ("v41", _) => crate::V41_VERIFY_ROWS as u32,
                    _ => 80,
                };
                assert_eq!(recipe.grouped_decode(4096).unwrap(), expected);
            }
        }
    }

    #[test]
    fn received_capacity_contracts_require_ordered_declared_exports() {
        let exports = ExpertExportCapacities { capacities: vec![1,16,64,4096], decode: vec![1,16,64] };
        let encoded = serde_json::to_value(&exports).unwrap();
        let restored: ExpertExportCapacities = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(restored, exports);
        restored.validate().unwrap();
        for capacities in [vec![], vec![0,1,64], vec![1,64,16], vec![1,16,16,64], vec![1,4097]] {
            let invalid = ExpertExportCapacities { capacities, ..exports.clone() };
            assert!(invalid.validate().is_err());
        }
        for decode in [vec![], vec![16,64], vec![1,64,16], vec![1,16,16], vec![1,80]] {
            let invalid = ExpertExportCapacities { decode, ..exports.clone() };
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn manifests_admit_their_own_decode_ladders() {
        for ceiling in [64, 80] {
            let value = serde_json::json!({"decode_capacities":[1,16,ceiling],
                "variants":[{"capacity_rows":1},{"capacity_rows":16},
                    {"capacity_rows":ceiling},{"capacity_rows":4096}]});
            let exports = ExpertExportCapacities::from_manifest(&value).unwrap();
            assert_eq!(exports.grouped_decode(4096).unwrap(), ceiling);
            assert_eq!(exports.covering(17).unwrap(), [1,16,ceiling]);
            let mut invalid = value;
            invalid["decode_capacities"] = serde_json::json!([1,16,128]);
            assert!(ExpertExportCapacities::from_manifest(&invalid).is_err());
        }
    }
}

#[cfg(test)]
mod wave_staging_tests {
    use super::*;

    #[test]
    fn singleton_staging_and_default_merged_layout_have_exact_physical_extents() {
        for units in 1..=4 {
            for unit in [128, 2048, 2752, 4096] {
                let extent = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: unit,
                    compiled: 4096, staging_rows: unit, buffered_units: units };
                for (row, topk) in [(5280, 6), (8448, 8), (8192, 8), (2304, 8)] {
                    let single = wave_staging_layout(extent, row, topk, 1).unwrap();
                    assert_eq!(single.rows, unit);
                    assert_eq!(single.plane_bytes, u64::from(unit) * u64::from(units) * u64::from(row));
                    assert_eq!(single.table_bytes, u64::from(unit) * (16 + u64::from(topk) * 8));
                    assert_eq!(single.pinned_per_unit, u64::from(unit) * 16);
                    let merged = wave_staging_layout(extent, row, topk, MAX_MERGED_UNITS).unwrap();
                    if let Some(rows) = extent.segment_rows() {
                        assert_eq!(merged.rows, rows);
                        assert_eq!(merged.plane_bytes, u64::from(extent.staged_rows().unwrap()) * u64::from(row));
                        assert_eq!(merged.table_bytes, u64::from(rows) * (16 + u64::from(topk) * 8));
                        assert_eq!(merged.pinned_per_unit, u64::from(unit) * 16);
                    } else { assert_eq!(merged, WaveStagingLayout::default()); }
                    assert_eq!(wave_staging_layout(OwnerExtent { owner: ExecutionOwner::Decode(0), ..extent },
                        row, topk, 1).unwrap(), WaveStagingLayout::default());
                }
            }
        }
    }

    #[test]
    fn pack_exl3_shared_with_segment_fits_prefix_skips_workspace_and_extends_on_overflow() {
        // ML4 TP5 merged-wave arena (m5504): singleton shared scratch + shared wire fits inside [0..ws_off).
        let geom = Exl3SegmentGeometry::for_spark(6144, 1280, 4, 128);
        let (layout, total) = geom.named_layout(5504).unwrap();
        let ws = layout.iter().find(|&&(name, _, _)| name == "workspace").unwrap();
        let singleton = [
            ("activated", 28_180_480u64),
            ("fc1", 56_360_960),
            ("fc1_scratch", 12_582_912),
            ("fc2_scratch", 12_582_912),
            ("output", 33_816_576),
            ("packed_route_indices", 97_792),
            ("rotation_gate", 135_266_304),
            ("rotation_up", 6_291_456),
            ("wire", 33_816_576),
        ];
        let (offsets, slab) = pack_exl3_shared_with_segment(&layout, total, &singleton).unwrap();
        assert_eq!(slab, total);
        assert_eq!(offsets.len(), singleton.len());
        let mut placed: Vec<(u64, u64)> = offsets.iter().zip(&singleton)
            .map(|(&off, &(_, sz))| (off, sz.max(16).div_ceil(256) * 256))
            .collect();
        for &(off, sz) in &placed {
            assert_eq!(off % 256, 0);
            assert!(off + sz <= ws.1, "singleton buffer must not touch workspace");
        }
        placed.sort_unstable();
        for pair in placed.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "singleton buffers must be pairwise disjoint");
        }
        // Equal-size regions break ties deterministically by name (output < wire, fc1_scratch < fc2_scratch).
        let by_name: std::collections::BTreeMap<&str, u64> = singleton.iter().map(|&(n, _)| n).zip(offsets).collect();
        assert!(by_name["output"] < by_name["wire"]);
        assert!(by_name["fc1_scratch"] < by_name["fc2_scratch"]);
        // Input permutation yields identical slab size and per-name offsets.
        let mut reversed = singleton;
        reversed.reverse();
        let (rev_offsets, rev_slab) = pack_exl3_shared_with_segment(&layout, total, &reversed).unwrap();
        assert_eq!(rev_slab, slab);
        let rev_by_name: std::collections::BTreeMap<&str, u64> = reversed.iter().map(|&(n, _)| n).zip(rev_offsets).collect();
        assert_eq!(rev_by_name, by_name);

        // FITQ A8 layout with `fc2` after `workspace`: descending-size first-fit places 3072 then 1024
        // into [0..4096), while 2048 and 256 overflow after `workspace` [4096..4608).
        let a8_layout = [("rotation_gate", 0u64, 4096u64), ("workspace", 4096, 512), ("fc2", 4608, 2048)];
        let a8_regions = [("a", 256u64), ("b", 2048), ("c", 1024), ("d", 3072)];
        let (offsets, slab) = pack_exl3_shared_with_segment(&a8_layout, 6656, &a8_regions).unwrap();
        assert_eq!(offsets, [6656, 4608, 3072, 0]);
        assert_eq!(slab, 6912);
        for (&off, &(_, sz)) in offsets.iter().zip(&a8_regions) {
            assert!(off + sz <= 4096 || off >= 4608, "must remain disjoint from workspace [4096..4608)");
        }

        // Descending-size packing eliminates alphabetical fragmentation (Kimi TP6 at 1088 rows: 592 -> 412 MB).
        let kimi = Exl3SegmentGeometry::for_spark(3584, 512, 16, 896);
        let (kimi_layout, kimi_total) = kimi.named_layout(2176).unwrap();
        let kimi_m2048 = [
            ("activated", 33_554_432u64), ("block_expert_ids", 5_576), ("expert_counts", 3_584),
            ("expert_offsets", 3_588), ("fc1", 67_108_864), ("fc1_scratch", 12_582_912),
            ("fc2_scratch", 12_582_912), ("output", 14_680_064), ("packed_route_count", 16),
            ("packed_route_indices", 356_864), ("rotation_gate", 234_881_024),
            ("rotation_up", 14_680_064), ("wire", 14_680_064),
        ];
        let (kimi_offsets, kimi_slab) = pack_exl3_shared_with_segment(&kimi_layout, kimi_total, &kimi_m2048).unwrap();
        assert_eq!(kimi_slab, 411_830_272, "descending-size pack saves ~180 MB vs alphabetical 592 MB");
        let kimi_ws = kimi_layout.iter().find(|&&(n, _, _)| n == "workspace").unwrap();
        let kimi_ws_end = kimi_ws.1 + kimi_ws.2.div_ceil(256) * 256;
        for (&off, &(_, sz)) in kimi_offsets.iter().zip(&kimi_m2048) {
            assert!(off + sz <= kimi_ws.1 || off >= kimi_ws_end, "must not overlap Kimi workspace");
        }
        // Missing workspace fails closed.
        assert!(pack_exl3_shared_with_segment(&[("fc1", 0, 256)], 256, &[("fc1", 256)]).is_none());
    }
}
