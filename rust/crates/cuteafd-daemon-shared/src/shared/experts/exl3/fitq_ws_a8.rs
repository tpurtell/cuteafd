//! FITQ WS A8 routed-expert prefill (#490/#491): the fused direct-reduce FC2
//! accumulates each token's routes in a zeroed fixed-point workspace whose
//! runtime `accum_shift` is certified once per resident layer at bind time.
//! Ports SparkInfer `b12x/moe/_shared/kernels/w4a16/fitq2_slots_ws_a8_host.py`
//! (`compute_fitq_w2_scale_bound_slots`) and `fitq_ws_a8.py`
//! (`compute_fitq_ws_a8_accum_shift`) at the pinned revision;
//! `pinned_constants_match_sparkinfer` guards drift.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use crate::shared::fitq2_staging::Fitq2SourceReader;
use cuteafd_loader_placement::formats::fitq2::{LayerWideFacts, PhysicalPart};
use cuteafd_loader_io::formats::exl3_storage::{fitq_fixed_factor, fitq_srow_header_bytes, FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25,
    FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3, FITQ_Q4K6, FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5, FITQ_Q3K5,
    FITQ_Q3K5P5,
    FITQ_Q_SROW_HEADER_BYTES};

/// `FitqWsA8Kernel.WS_ABI_VERSION` of the pinned fused schedule.
pub(super) const ABI_VERSION: u32 = 315;
/// `FITQ_WS_A8_MAX_INTERMEDIATE_SIZE`: the certified K envelope.
pub(super) const MAX_INTERMEDIATE: usize = 65536;
const FP32_SAFETY: f64 = 1.001;
const MIN_ACCUM_SHIFT: i32 = -125;
const MAX_ACCUM_SHIFT: i32 = 126;
/// Byte offset of the top-k finalize input inside the workspace when the core
/// does not finalize in-kernel (`FitqWsA8Kernel.WS_ACCUM_BASE_OFF`).
pub(super) const SUM_INPUT_OFFSET: usize = 1536;

/// The exporter's record of the scratch contract (`fitq_ws_a8_record`).
#[derive(Debug, Clone, Deserialize)]
pub(super) struct Contract {
    pub abi_version: u32,
    pub schedule: String,
    pub accum_bits: u32,
    pub workspace_words: usize,
    pub tok_exp_off: usize,
    pub in_kernel_finalize: bool,
    pub activated_stride_bytes: usize,
    pub sum_input: SumInput,
    pub zero_initialized: bool,
    pub exclusive_owner: bool,
    pub prefill_only: bool,
    pub prerotate: bool,
    /// One INT8 row per token for both FC1 projections, rotated with row 0 of
    /// `gate_suh` (#622): binds only over uniform resident SUH tables.
    #[serde(default)]
    pub shared_fc1_rotation: bool,
    /// One INT8 row per token and FC1 projection, rotated with row 0 of that
    /// projection's SUH table (#750): the same uniform-table contract.
    #[serde(default)]
    pub broadcast_suh: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct SumInput {
    pub buffer: String,
    pub offset_bytes: usize,
}

impl Contract {
    /// The preconditions the native bind upholds: a zero-on-create workspace of
    /// exactly `workspace_words` int32 that only this execution owns, the
    /// fused (never retrofit) schedule, and a finalize input inside it.
    pub(super) fn validate(&self, intermediate: usize, workspace_bytes: Option<(usize, bool, &str)>) -> Result<()> {
        ensure!(self.abi_version == ABI_VERSION && self.schedule == "fused",
            "FITQ WS A8 export ABI {} / schedule {} differs from the bound {ABI_VERSION} fused schedule",
            self.abi_version, self.schedule);
        ensure!(self.accum_bits == 32 && self.prerotate,
            "FITQ WS A8 export needs a 32-bit accumulator and rotated INT8 rows (accum_bits {}, prerotate {})",
            self.accum_bits, self.prerotate);
        ensure!(self.zero_initialized && self.exclusive_owner && self.prefill_only,
            "FITQ WS A8 export lacks its zeroed, exclusive, prefill-only scratch contract");
        ensure!(intermediate > 0 && intermediate <= MAX_INTERMEDIATE,
            "FITQ WS A8 intermediate {intermediate} exceeds the certified K envelope");
        // Packed INT8 activations plus one F16 scale per K16 group, 16-byte rows.
        ensure!(self.activated_stride_bytes == (intermediate + intermediate / 16 + 15) & !15,
            "FITQ WS A8 activated stride {} differs from intermediate {intermediate}", self.activated_stride_bytes);
        let (bytes, zero, dtype) = workspace_bytes.ok_or_else(|| anyhow::anyhow!("FITQ WS A8 export lacks its workspace"))?;
        // `tok_exp_off` is the byte offset of the token/expert words past the accumulators.
        ensure!(zero && dtype == "torch.int32" && Some(bytes) == self.workspace_words.checked_mul(4)
            && (SUM_INPUT_OFFSET..bytes).contains(&self.tok_exp_off),
            "FITQ WS A8 workspace ({bytes} bytes) differs from its {}-word zeroed contract", self.workspace_words);
        let expected = if self.in_kernel_finalize { ("fc2", 0) } else { ("workspace", SUM_INPUT_OFFSET) };
        ensure!((self.sum_input.buffer.as_str(), self.sum_input.offset_bytes) == expected
            && self.sum_input.offset_bytes < bytes,
            "FITQ WS A8 finalize input {}+{} differs from the pinned runtime", self.sum_input.buffer, self.sum_input.offset_bytes);
        Ok(())
    }
}

/// A shared-FC1-rotation export reads one SUH (row 0 of `gate_suh`) for every route
/// and both projections: every row of the F16 `[experts, hidden]` gate and up tables
/// must equal it, bit for bit.
pub(super) fn shared_suh(gate: &[u16], up: &[u16], hidden: usize) -> Result<()> {
    ensure!(uniform_suh(gate, up, hidden)?,
        "FITQ WS A8 shared rotation needs one SUH for both projections, but up SUH row 0 differs from gate row 0");
    Ok(())
}

/// Validate a partial-residency `resident_mask` bitset for `experts` experts.
fn validate_resident_mask(mask: &[u64], experts: usize) -> Result<()> {
    let expected_words = cuteafd_core::expert_cache::resident_bitset_words(experts);
    ensure!(
        mask.len() == expected_words,
        "FITQ WS A8 partial-residency resident mask has {} words, expected {expected_words} for {experts} experts",
        mask.len()
    );
    let rem = experts % 64;
    if rem != 0 {
        let stray = mask[expected_words - 1] & !((1u64 << rem) - 1);
        ensure!(
            stray == 0,
            "FITQ WS A8 partial-residency resident mask has stray bits 0x{stray:016x} past experts = {experts}"
        );
    }
    ensure!(mask.iter().any(|&word| word != 0),
        "FITQ WS A8 partial-residency resident mask has no resident experts");
    Ok(())
}

/// Every resident row of a single F16 `[experts, hidden]` SUH table must equal row 0, the row
/// one-SUH programs read for every route, bit for bit. When `resident_mask` is `None` (complete
/// layer), every row `0..experts` is compared; when `Some(mask)` (partial-residency layer),
/// uncached zeroed slots are skipped, and row 0 counts even if expert 0 is not resident.
pub(in crate::shared::experts) fn uniform_single_suh_resident(
    name: &str,
    table: &[u16],
    hidden: usize,
    resident_mask: Option<&[u64]>,
) -> Result<()> {
    ensure!(
        hidden > 0 && !table.is_empty() && table.len() % hidden == 0,
        "FITQ WS A8 one-SUH programs need a nonempty [experts, {hidden}] {name} SUH table, got {}",
        table.len()
    );
    let experts = table.len() / hidden;
    if let Some(mask) = resident_mask {
        validate_resident_mask(mask, experts)?;
    }
    let first = &table[..hidden];
    for (row, slice) in table.chunks_exact(hidden).enumerate() {
        if let Some(mask) = resident_mask {
            if (mask[row / 64] >> (row % 64)) & 1 == 0 {
                continue;
            }
        }
        if slice != first {
            anyhow::bail!(
                "FITQ WS A8 one-SUH programs need one SUH for every expert, but {name} SUH row {row} differs \
                 from {name} row 0: the checkpoint stores per-expert gate / up input scales (the experts of this layer \
                 name different sign_in records, or it is a research PerExpertGU package); prefill it A16 with \
                 EXL3_PREFILL=exact"
            );
        }
    }
    Ok(())
}

/// Every row of a single F16 `[experts, hidden]` SUH table must equal its row 0, bit for bit.
/// Used for ungated FITQ WS A8 broadcast-SUH layers (`up` only) and each half of gated layers.
pub(super) fn uniform_single_suh(name: &str, table: &[u16], hidden: usize) -> Result<()> {
    uniform_single_suh_resident(name, table, hidden, None)
}

/// Resident-aware [`uniform_suh`].
pub(in crate::shared::experts) fn uniform_suh_resident(
    gate: &[u16],
    up: &[u16],
    hidden: usize,
    resident_mask: Option<&[u64]>,
) -> Result<bool> {
    ensure!(hidden > 0 && !gate.is_empty() && gate.len() % hidden == 0 && up.len() == gate.len(),
        "FITQ WS A8 one-SUH programs need equal [experts, {hidden}] gate and up SUH tables, got {} and {}",
        gate.len(), up.len());
    uniform_single_suh_resident("gate", gate, hidden, resident_mask)?;
    uniform_single_suh_resident("up", up, hidden, resident_mask)?;
    Ok(gate[..hidden] == up[..hidden])
}

/// A broadcast-SUH export reads row 0 of each projection's table for every route: every
/// row of the gate table must equal gate row 0 and every row of the up table up row 0,
/// bit for bit. Returns whether the two tables also share one row (what a shared FC1
/// rotation further needs).
pub(super) fn uniform_suh(gate: &[u16], up: &[u16], hidden: usize) -> Result<bool> {
    uniform_suh_resident(gate, up, hidden, None)
}

/// Centered code maximum times the FP32 output unit factor.
fn code_max_magnitude(bits: usize, factor: Option<f32>) -> Result<f64> {
    // Q fragments are centered at twice the code's centre. The resident header
    // carries fp32(unit)/2 for the canonical marker.
    if fitq_srow_header_bytes(bits) != 0 {
        let centre2 = match bits {
            FITQ_FQ2 | FITQ_Q3K2P5 => 45, FITQ_FQ3 => 38, FITQ_Q2K3P5 => 42, FITQ_Q3K4P5 => 57, FITQ_Q3K5 => 229,
            FITQ_Q3K5P5 => 195,
            // Codes below 2 bits (#1052): SparkInfer `FITQ_LOW_LAYOUTS[...].centre2`.
            FITQ_FQ0P5 => 3, FITQ_FQ0P75 => 2, FITQ_FQ1 => 15, FITQ_FQ1P25 | FITQ_FQ1P5 | FITQ_FQ1P75 => 30,
            _ => bail!("unknown FITQ Q code {bits}"),
        };
        let Some(half) = factor.filter(|v| v.is_finite() && *v > 0.0) else {
            bail!("FITQ Q tier {bits} has no positive finite package unit factor");
        };
        return Ok(f64::from(centre2) * f64::from(half));
    }
    ensure!(factor.is_none(), "unexpected Q unit factor for FITQ tier {bits}");
    Ok(match bits {
        4 => 57.0 * f64::from(f32::from_bits(0x3D76_2ACF)),
        FITQ_Q4K6 => 120.0 * f64::from(f32::from_bits(0x3d11_6618)),
        _ => bail!("FITQ WS A8 has no certified code bound for tier bits {bits}"),
    })
}

/// Read the same rows as the native FC2 pointer. An empty tier retains up to a
/// 16-byte addressable pad, which contains no scales and need not be initialized.
pub(super) fn w2_rows<'a>(bits: usize, spec: &cuteafd_loader_placement::V41Exl3ResidentBuffer,
    raw: &'a [u8], rows: usize, hidden: usize) -> Result<(&'a [u8], Option<f32>)> {
    super::execution::fitq_q_unit_header(bits, spec)?;
    ensure!(raw.len() == spec.bytes, "FITQ WS A8 row-scale read differs from residency");
    ensure!(hidden > 0, "FITQ WS A8 FC2 row-scale geometry must be positive");
    let bytes = rows.checked_mul(hidden).and_then(|n| n.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("FITQ FC2 row-scale extent overflow"))?;
    if fitq_srow_header_bytes(bits) == 0 {
        ensure!(
            if rows == 0 { matches!(raw.len(), 0 | 16) } else { raw.len() == bytes },
            "FITQ tier {bits} FC2 row-scale payload differs from {rows} rows of {hidden}"
        );
        return Ok((&raw[..bytes], None));
    }
    let (header, payload) = raw.split_at(FITQ_Q_SROW_HEADER_BYTES);
    ensure!(header.chunks_exact(4).zip(&spec.initial_words).all(|(word, expected)| word == expected.to_le_bytes()),
        "FITQ Q tier {bits} device unit header differs from the canonical marker");
    ensure!(payload.len() == if rows == 0 { 16 } else { bytes },
        "FITQ Q tier {bits} FC2 row-scale payload differs from {rows} rows of {hidden}");
    Ok((&payload[..bytes], Some(f32::from_bits(spec.initial_words[3] as u32))))
}

/// |f16| as an exact f32; `None` for Inf/NaN.
fn f16_magnitude(bits: u16) -> Option<f32> {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        31 => None,
        0 => Some(mantissa * f32::powi(2.0, -24)),
        _ => Some((1024.0 + mantissa) * f32::powi(2.0, exponent - 25)),
    }
}

trait Scale: Copy {
    fn magnitude(self) -> Option<f32>;
}

impl Scale for u16 {
    fn magnitude(self) -> Option<f32> { f16_magnitude(self) }
}

impl Scale for f32 {
    fn magnitude(self) -> Option<f32> { self.is_finite().then_some(self.abs()) }
}

/// Per-row, per-H128-block maxima of |x| over a native `[rows, hidden]` table. Only a tier's
/// FC2 table may be empty: a layer whose experts all sit in the other tier (Python skips it).
fn block_maxima(table: &[impl Scale], hidden: usize, what: &str, empty: bool) -> Result<(usize, Vec<f32>)> {
    ensure!((empty || !table.is_empty()) && table.len() % hidden == 0,
        "FITQ WS A8 {what} element count {} is not a positive multiple of {hidden}", table.len());
    let blocks = table.chunks_exact(128).map(|block| block.iter().try_fold(0f32, |max, &bits|
        bits.magnitude().map(|value| max.max(value))))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| anyhow::anyhow!("FITQ WS A8 requires finite w2 row scales and down_svh"))?;
    Ok((table.len() / hidden, blocks))
}

/// Host copies of one resident layer's FC2 scale tables, as bound to the kernel: the [`SLOTS`] slots of the
/// FITQ 2.0 slot ABI (#1053), absent slots with code [`ABSENT_CODE`], no unit factor and an empty table.
pub(super) struct ScaleTables<'s> {
    pub hidden: usize,
    pub bits: [usize; SLOTS],
    pub q_factors: [Option<f32>; SLOTS],
    /// Each slot's native `fitq_srow` FC2 table, `[fc2_experts, hidden]`.
    pub w2_srow: [&'s [f32]; SLOTS],
    /// F16 `down_svh`, `[svh_rows, hidden]`.
    pub down_svh: &'s [u16],
    /// The resident descriptor map's words.
    pub descriptor: &'s [i32],
    /// Combined experts (`sum(tier counts)`): descriptor row 2 is `[2T, 3T)`.
    pub total_experts: usize,
    pub descriptor_bits: u32,
}

/// Slots of the FITQ 2.0 slot ABI (SparkInfer `fitq2_slots_ws_a8.WS8S_SLOTS`).
pub(super) const SLOTS: usize = 4;
/// Code of an absent slot (`WS8S_ABSENT_CODE`).
pub(super) const ABSENT_CODE: usize = 0;

/// `B_eff = max_t(C_t * u_t * B_w2_t)`, the block-coupled FC2 weight-scale envelope on the slot ABI (SparkInfer
/// `compute_fitq_w2_scale_bound_slots`, #1053 (c)): `k` resident slots of distinct codes first, each with its own code
/// magnitude and FC2 table, then absent slots. A maximum over the experts the descriptor maps to each slot:
/// independent of slot order.
pub(super) fn effective_w2_bound_slots(tables: &ScaleTables<'_>) -> Result<f64> {
    let k = tables.bits.iter().take_while(|&&bits| bits != ABSENT_CODE).count();
    ensure!(k >= 1, "FITQ WS A8 slot ABI binds at least one resident slot");
    let mut magnitudes = [None; SLOTS];
    for slot in 0..SLOTS {
        let bits = tables.bits[slot];
        if slot >= k {
            ensure!(bits == ABSENT_CODE && tables.q_factors[slot].is_none() && tables.w2_srow[slot].is_empty(),
                "FITQ WS A8 slot {slot} follows an absent slot: absent slots are last, code 0, no unit, no table");
            continue;
        }
        ensure!(!tables.bits[..slot].contains(&bits), "FITQ WS A8 slot {slot} repeats code {bits}");
        magnitudes[slot] = Some(code_max_magnitude(bits, tables.q_factors[slot])?);
    }
    bound_of(tables, magnitudes)
}

/// The envelope over the tiers (slots) with a magnitude; a `None` tier must have no routed FC2 expert.
fn bound_of(tables: &ScaleTables<'_>, magnitudes: [Option<f64>; SLOTS]) -> Result<f64> {
    let hidden = tables.hidden;
    ensure!(hidden > 0 && hidden % 128 == 0, "FITQ WS A8 hidden {hidden} is not a multiple of 128");
    let units = hidden / 128;
    let (svh_rows, svh) = block_maxima(tables.down_svh, hidden, "down_svh", false)?;
    let mut srows = Vec::with_capacity(SLOTS);
    for (tier, table) in tables.w2_srow.iter().enumerate() {
        srows.push(block_maxima(table, hidden, &format!("tier{tier} w2 row scale"), true)?);
    }
    let total = tables.total_experts;
    let row2 = (total > 0).then(|| tables.descriptor.get(2 * total..3 * total)).flatten()
        .ok_or_else(|| anyhow::anyhow!("FITQ WS A8 descriptor map lacks row 2 of {total} experts"))?;
    let local_mask = (1i64 << tables.descriptor_bits) - 1;
    // Stricter than Python, which drops out-of-range words: every routed FC2 descriptor must
    // name a row of its tier's table, so an empty table is only accepted for an unused tier.
    for &word in row2.iter().filter(|&&word| word >= 0) {
        let (tier, local) = ((i64::from(word) >> tables.descriptor_bits) as usize, (i64::from(word) & local_mask) as usize);
        let rows = srows.get(tier).map(|(rows, _)| *rows);
        ensure!(rows.is_some_and(|rows| local < rows),
            "FITQ WS A8 descriptor names tier {tier} FC2 expert {local}, but that tier's w2 row-scale table has {} rows",
            rows.unwrap_or(0));
    }
    let mut bounds = [0f32; SLOTS];
    for (tier, (fc2_experts, srow)) in srows.iter().enumerate() {
        if *fc2_experts == 0 { continue; }
        let selected = row2.iter().enumerate().filter_map(|(combined, &word)| {
            let word = i64::from(word);
            let local = word & local_mask;
            (word >= 0 && word >> tables.descriptor_bits == tier as i64 && (local as usize) < *fc2_experts)
                .then_some((combined, local as usize))
        }).collect::<Vec<_>>();
        let Some(max_combined) = selected.iter().map(|&(combined, _)| combined).max() else { continue };
        // Python indexes the combined svh row when every selected expert has one,
        // else couples each block with the all-expert svh maximum.
        let svh_max = (max_combined >= svh_rows).then(|| (0..units).map(|unit|
            (0..svh_rows).map(|row| svh[row * units + unit]).fold(0f32, f32::max)).collect::<Vec<_>>());
        for &(combined, local) in &selected {
            for unit in 0..units {
                let v = match &svh_max { Some(max) => max[unit], None => svh[combined * units + unit] };
                bounds[tier] = bounds[tier].max(srow[local * units + unit] * v);
            }
        }
    }
    let mut effective = 0f64;
    for (tier, magnitude) in magnitudes.iter().enumerate() {
        match magnitude {
            Some(magnitude) => effective = effective.max(magnitude * f64::from(bounds[tier])),
            None => ensure!(bounds[tier] == 0.0, "FITQ WS A8 tier {tier} has no code but routed FC2 experts"),
        }
    }
    ensure!(effective.is_finite() && effective >= 0.0, "FITQ WS A8 invalid weight-scale bound {effective}");
    Ok(effective)
}

/// Host threads that read a layer's FC2 row scales.
const SCALE_READERS: usize = 8;

/// [`effective_w2_bound_slots`] over every expert of a layer of which this rank holds a part (#1645), from the
/// checkpoint. FITQ 2.0 output signs are +-1, so a block's envelope is its largest FC2 row scale. The shift it
/// certifies holds for every resident set and is the one of the complete layer.
pub(super) fn layer_wide_w2_bound(facts: &LayerWideFacts, hidden: usize) -> Result<f64> {
    ensure!(!facts.fc2_scales.is_empty(), "FITQ WS A8 layer names no FC2 row scales");
    let part = |scales: &[(u32, PhysicalPart)]| -> Result<f64> {
        let mut reader = Fitq2SourceReader::new(&facts.snapshot);
        scales.iter().try_fold(0f64, |bound, (marker, part)| {
            let raw = reader.read_whole(part)?;
            ensure!(raw.len() == hidden * 4, "{}: FC2 row scales hold {} bytes, expected {hidden} FP32", part.tensor_name, raw.len());
            let max = raw.chunks_exact(4).try_fold(0f32, |max, word| {
                let value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                value.is_finite().then(|| max.max(value.abs()))
            }).with_context(|| format!("{}: FITQ WS A8 requires finite w2 row scales", part.tensor_name))?;
            let code = *marker as usize;
            Ok(bound.max(code_max_magnitude(code, fitq_fixed_factor(code).map(f32::from_bits))? * f64::from(max)))
        })
    };
    std::thread::scope(|scope| {
        let readers = facts.fc2_scales.chunks(facts.fc2_scales.len().div_ceil(SCALE_READERS))
            .map(|scales| scope.spawn(move || part(scales))).collect::<Vec<_>>();
        readers.into_iter().try_fold(0f64, |bound, reader|
            Ok(bound.max(reader.join().map_err(|_| anyhow::anyhow!("a FITQ WS A8 row-scale reader panicked"))??)))
    })
}

/// Extract per-expert local 128-neuron block counts from the down row (row 2) of a
/// `ragged_map` (`int32[3 * E]`, `KERNEL-DESIGN.md` §2). Fails closed on length or negative words.
pub(super) fn expert_blocks_from_ragged_map(ragged_map: &[i32], experts: usize) -> Result<Vec<u32>> {
    ensure!(
        experts > 0 && ragged_map.len() == 3 * experts,
        "FITQ WS A8 ragged_map holds {} words, expected 3 x E = {}",
        ragged_map.len(),
        3 * experts
    );
    let mut blocks = Vec::with_capacity(experts);
    for (expert, &word) in ragged_map[2 * experts..3 * experts].iter().enumerate() {
        ensure!(
            word >= 0,
            "FITQ WS A8 ragged_map down entry for expert {expert} is negative ({word})"
        );
        blocks.push(((word as usize) & super::execution::RAGGED_MAX_BLOCKS) as u32);
    }
    Ok(blocks)
}

/// Ragged variant of [`effective_w2_bound_slots`] (`KERNEL-DESIGN.md` §3a, SparkInfer
/// `fitq2_slots_ws_a8_host.py::bind_fitq2_slots_ws_a8`): an expert with `n_blocks[e] == 0`
/// reads no weight or FC2 row scale on this rank and adds nothing to the fixed-point
/// accumulator, so it is excluded from `B_eff` (its down descriptor is masked to `-1` and
/// its FC2 row-scale slice is zeroed in a temporary copy before finite-value checks).
/// Uniform callers continue using [`effective_w2_bound_slots`] directly; `accum_shift` still
/// certifies with the layer's maximum width `I_max`, which bounds every `I_e <= I_max`.
pub(super) fn effective_w2_bound_slots_ragged(tables: &ScaleTables<'_>, n_blocks: &[u32]) -> Result<f64> {
    let total = tables.total_experts;
    ensure!(
        total > 0 && n_blocks.len() == total,
        "FITQ WS A8 ragged block counts length {} differs from total_experts {total}",
        n_blocks.len()
    );
    if !n_blocks.contains(&0) {
        return effective_w2_bound_slots(tables);
    }
    ensure!(
        tables.hidden > 0 && tables.hidden % 128 == 0,
        "FITQ WS A8 hidden {} is not a multiple of 128",
        tables.hidden
    );
    let Some(row2) = tables.descriptor.get(2 * total..3 * total) else {
        bail!("FITQ WS A8 descriptor map lacks row 2 of {total} experts");
    };
    let mut descriptor = tables.descriptor.to_vec();
    let mut w2_owned: [Vec<f32>; SLOTS] = std::array::from_fn(|s| tables.w2_srow[s].to_vec());
    let local_mask = (1i64 << tables.descriptor_bits) - 1;
    for (expert, &blocks) in n_blocks.iter().enumerate() {
        if blocks != 0 {
            continue;
        }
        let word = row2[expert];
        if word >= 0 {
            let slot = (i64::from(word) >> tables.descriptor_bits) as usize;
            let local = (i64::from(word) & local_mask) as usize;
            let srow = w2_owned
                .get_mut(slot)
                .ok_or_else(|| anyhow::anyhow!("FITQ WS A8 descriptor names out-of-range slot {slot} for zero-block expert {expert}"))?;
            let start = local
                .checked_mul(tables.hidden)
                .and_then(|start| start.checked_add(tables.hidden).map(|end| (start, end)))
                .ok_or_else(|| anyhow::anyhow!("FITQ WS A8 zero-block row-scale slice overflow"))?;
            ensure!(
                start.1 <= srow.len(),
                "FITQ WS A8 descriptor names slot {slot} FC2 expert {local}, but w2 row-scale table has {} rows",
                srow.len() / tables.hidden
            );
            srow[start.0..start.1].fill(0.0);
        }
        descriptor[2 * total + expert] = -1;
    }
    let masked = ScaleTables {
        hidden: tables.hidden,
        bits: tables.bits,
        q_factors: tables.q_factors,
        w2_srow: std::array::from_fn(|s| w2_owned[s].as_slice()),
        down_svh: tables.down_svh,
        descriptor: &descriptor,
        total_experts: tables.total_experts,
        descriptor_bits: tables.descriptor_bits,
    };
    effective_w2_bound_slots(&masked)
}

/// The certified fixed-point shift: the largest `s` with
/// `ldexp(top_k * 2 * sqrt(128) * I * 127 * B_eff * rho(I), s) + top_k` inside the
/// signed accumulator (`compute_fitq_ws_a8_accum_shift`).
pub(super) fn accum_shift(intermediate: usize, top_k: usize, effective: f64) -> Result<i32> {
    ensure!(intermediate > 0 && top_k > 0, "FITQ WS A8 accum_shift needs positive intermediate and top_k");
    ensure!(intermediate <= MAX_INTERMEDIATE, "FITQ WS A8 intermediate {intermediate} exceeds the certified K envelope");
    ensure!(effective.is_finite() && effective >= 0.0, "FITQ WS A8 effective weight bound {effective} is invalid");
    let limit = f64::from(i32::MAX);
    if effective == 0.0 { return Ok(0); }
    let (routes, inter) = (top_k as f64, intermediate as f64);
    let rho = FP32_SAFETY.max(1.0 + 4.0 * (inter + 64.0) * 2f64.powi(-24));
    let worst = routes * 2.0 * 128f64.sqrt() * inter * 127.0 * effective * rho;
    ensure!(worst.is_finite() && worst > 0.0, "FITQ WS A8 worst-case envelope overflowed");
    let budget = limit - routes;
    ensure!(budget > 0.0, "FITQ WS A8 top_k {top_k} exceeds the 32-bit budget");
    let mut shift = (budget / worst).log2().floor() as i32;
    while worst * 2f64.powi(shift) + routes > limit { shift -= 1; }
    ensure!(shift >= MIN_ACCUM_SHIFT, "FITQ WS A8 accum_shift {shift} below the lossless range for B_eff {effective}; \
        prefill it A16 with EXL3_PREFILL=exact");
    Ok(shift.min(MAX_ACCUM_SHIFT))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PINNED: &str = include_str!("../../../../../../../third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/fitq_ws_a8.py");
    const FITQ: &str = include_str!("../../../../../../../third_party/sparkinfer/b12x/gemm/trellis_linear/_fitq.py");
    const HOST: &str = include_str!("../../../../../../../third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/fitq2_slots_ws_a8_host.py");

    #[test]
    fn mixed_q_fc2_rows_use_each_tiers_own_unit_and_keep_the_last_columns() -> Result<()> {
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;
        let bits = [FITQ_Q3K2P5, FITQ_Q2K3P5];
        // Recorded H128 blocks of F16 down_proj scales and signs. Exercise each
        // canonical unit with the larger block in its own tier.
        let (high, low) = include_bytes!("../../../../tests/fixtures/fitqp_fc2_h128.bin").split_at(512);
        let halves = |bytes: &[u8]| bytes.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
        let decode = |tier: usize, block: &[u8]| -> Result<_> {
            let key = bits[tier];
            let spec = V41Exl3ResidentBuffer {
                name: format!("tier{tier}_w2_srow"), bytes: FITQ_Q_SROW_HEADER_BYTES + 512,
                initial_words: vec![0, 0, 0, fitq_fixed_factor(key).unwrap() as i32],
            };
            let mut raw: Vec<_> = spec.initial_words.iter().flat_map(|word| word.to_le_bytes()).collect();
            // The recorded reference stores magnitudes as halves. Exercise the FP32 device layout.
            for value in halves(&block[..256]) {
                raw.extend_from_slice(&f16_magnitude(value).unwrap().to_le_bytes());
            }
            let (rows, unit) = w2_rows(key, &spec, &raw, 1, 128)?;
            Ok((rows.chunks_exact(4).map(|word| f32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>(), unit))
        };
        for (blocks, expected) in [([high, low], 45.0 * 0.5 * f64::from(f32::from_bits(0x3e05_617a))),
                                   ([low, high], 42.0 * 0.5 * f64::from(f32::from_bits(0x3e14_f4b8)))] {
            let (k2, unit2) = decode(0, blocks[0])?;
            let (k3, unit3) = decode(1, blocks[1])?;
            let svh = halves(&[&blocks[0][256..], &blocks[1][256..]].concat());
            let bound = effective_w2_bound_slots(&ScaleTables {
                hidden: 128, bits: [bits[0], bits[1], 0, 0], q_factors: [unit2, unit3, None, None],
                w2_srow: [&k2, &k3, &[], &[]], down_svh: &svh,
                descriptor: &[0, 0, 0, 0, 0, 1 << 9], total_experts: 2, descriptor_bits: 9,
            })?;
            assert_eq!(bound, expected * 0.03033447265625);
        }
        Ok(())
    }

    #[test]
    fn q_code_bounds_use_the_canonical_unit_and_exclude_padding() -> Result<()> {
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;
        for (bits, centres) in [([FITQ_FQ2, FITQ_FQ3], [45., 38.]), ([FITQ_Q3K2P5, FITQ_Q2K3P5], [45., 42.]), ([FITQ_Q3K4P5, FITQ_Q3K5], [57., 229.])] {
            for (tier, key) in bits.into_iter().enumerate() {
                let factor = f32::from_bits(fitq_fixed_factor(key).unwrap());
                let spec = V41Exl3ResidentBuffer { name: format!("tier{tier}_w2_srow"), bytes: 32,
                    initial_words: vec![0, 0, 0, fitq_fixed_factor(key).unwrap() as i32] };
                let mut raw: Vec<_> = spec.initial_words.iter().flat_map(|word| word.to_le_bytes()).collect();
                raw.resize(32, 0xff); // A NaN if the unused addressable pad is read as F32.
                let (empty, unit) = w2_rows(key, &spec, &raw, 0, 128)?;
                assert!(empty.is_empty());
                assert_eq!(unit, Some(factor));
                let expected = centres[tier] * f64::from(factor);
                assert_eq!(code_max_magnitude(key, unit)?, expected);
                for invalid in [None, Some(0.0), Some(-factor), Some(f32::INFINITY), Some(f32::NAN)] {
                    assert!(code_max_magnitude(key, invalid).is_err());
                }
                assert!(w2_rows(key, &spec, &raw, 1, 128).is_err());
                assert!(w2_rows(key, &spec, &raw[..15], 0, 128).is_err());
                raw[12] ^= 1;
                assert!(w2_rows(key, &spec, &raw, 0, 128).is_err());
            }
        }
        let factor = f32::from_bits(fitq_fixed_factor(FITQ_Q3K5P5).unwrap());
        assert_eq!(code_max_magnitude(FITQ_Q3K5P5, Some(factor))?, 195.0 * f64::from(factor));
        Ok(())
    }

    #[test]
    fn pinned_constants_match_sparkinfer() {
        for needle in [
            &format!("WS_ABI_VERSION = {ABI_VERSION}"),
            &format!("FITQ_WS_A8_MAX_INTERMEDIATE_SIZE = {MAX_INTERMEDIATE}"),
            "FITQ_WS_A8_FP32_SAFETY = 1.001",
            &format!("FITQ_WS_A8_MIN_ACCUM_SHIFT = {MIN_ACCUM_SHIFT}"),
            &format!("FITQ_WS_A8_MAX_ACCUM_SHIFT = {MAX_ACCUM_SHIFT}"),
            "limit_f = float((1 << 31) - 1) if bits == 32 else math.nextafter(float(1 << 63), 0.0)",
            "fp32_safety = max(FITQ_WS_A8_FP32_SAFETY, 1.0 + 4.0 * float(inter + 64) * (2.0 ** -24))",
            &format!("WS_ACCUM_BASE_OFF = {SUM_INPUT_OFFSET} "),
        ] {
            assert!(PINNED.contains(needle), "pinned fitq_ws_a8.py lacks {needle:?}");
        }
        for needle in ["FITQ_T4: 57", "FITQ_T4: 0x3D762ACF", "FITQ_Q4K6_CENTRE = 120", "0x3D116618"] {
            assert!(FITQ.contains(needle), "pinned _fitq.py lacks {needle:?}");
        }
        for needle in [
            "d_row2 = descriptor_map.detach().reshape(-1)[2 * tot_e:3 * tot_e]",
            "fc2_src = (buffers.fc2.data_ptr() if launch.fitq_ws_a8_in_kernel_finalize\n               else buffers.workspace.data_ptr() + launch.kernel.WS_ACCUM_BASE_OFF)",
            "        Int32(launch.topk_sum.route_num_experts),\n        m,\n        stream,\n        Int32(accum_shift),\n",
        ] {
            assert!(HOST.contains(needle), "pinned fitq2_slots_ws_a8_host.py lacks {needle:?}");
        }
    }

    fn contract() -> Contract {
        Contract { abi_version: ABI_VERSION, schedule: "fused".into(), accum_bits: 32, workspace_words: 4_195_712,
            tok_exp_off: 16_778_752, in_kernel_finalize: false, activated_stride_bytes: 1088,
            sum_input: SumInput { buffer: "workspace".into(), offset_bytes: SUM_INPUT_OFFSET },
            zero_initialized: true, exclusive_owner: true, prefill_only: true, prerotate: true, shared_fc1_rotation: false,
            broadcast_suh: false }
    }

    #[test]
    fn shared_rotation_is_recorded_only_when_set_and_needs_one_suh() {
        let record = serde_json::json!({"abi_version": ABI_VERSION, "schedule": "fused", "accum_bits": 32,
            "workspace_words": 2_101_632, "tok_exp_off": 8_390_144, "in_kernel_finalize": true,
            "activated_stride_bytes": 1088, "sum_input": {"buffer": "fc2", "offset_bytes": 0},
            "zero_initialized": true, "exclusive_owner": true, "prefill_only": true, "prerotate": true});
        for (key, recorded) in [(None, (false, false)), (Some("shared_fc1_rotation"), (true, false)),
            (Some("broadcast_suh"), (false, true))] {
            let mut contract = record.clone();
            if let Some(key) = key { contract[key] = true.into(); }
            let contract = serde_json::from_value::<Contract>(contract).unwrap();
            assert_eq!((contract.shared_fc1_rotation, contract.broadcast_suh), recorded, "{key:?}");
        }

        let hidden = 4;
        let row = [0x3c00u16, 0xbc00, 0xbc00, 0x3c00];
        let table = row.repeat(3);
        shared_suh(&table, &table, hidden).unwrap();
        let mut other = table.clone();
        other[2 * hidden + 1] = 0x3c00;
        let refusal = shared_suh(&other, &table, hidden).unwrap_err().to_string();
        assert!(refusal.contains("gate SUH row 2") && refusal.contains("per-expert gate / up input scales")
            && refusal.contains("EXL3_PREFILL=exact"), "{refusal}");
        assert!(shared_suh(&table, &other, hidden).unwrap_err().to_string().contains("up SUH row 2"));
        assert!(shared_suh(&table, &table[..hidden], hidden).is_err());
        assert!(shared_suh(&[], &[], hidden).is_err());

        // Broadcast SUH (#750) checks each projection against its own row 0: uniform gate and
        // up tables with different rows bind it, but not a shared FC1 rotation.
        let up_row = [0xbc00u16, 0x3c00, 0x3c00, 0xbc00];
        let up = up_row.repeat(3);
        assert!(!uniform_suh(&table, &up, hidden).unwrap());
        assert!(uniform_suh(&table, &table, hidden).unwrap());
        assert!(shared_suh(&table, &up, hidden).unwrap_err().to_string().contains("up SUH row 0 differs from gate row 0"));
        let mut ragged = up.clone();
        ragged[hidden + 2] = 0xbc00;
        assert!(uniform_suh(&table, &ragged, hidden).unwrap_err().to_string().contains("up SUH row 1 differs from up row 0"));

        // Ungated broadcast SUH validates the single up SUH table alone.
        uniform_single_suh("up", &up, hidden).unwrap();
        let single_err = uniform_single_suh("up", &ragged, hidden).unwrap_err().to_string();
        assert!(
            single_err.contains("up SUH row 1 differs from up row 0")
                && single_err.contains("EXL3_PREFILL=exact"),
            "{single_err}"
        );
        assert!(uniform_single_suh("up", &[], hidden).is_err());
        assert!(uniform_single_suh("up", &up[..hidden - 1], hidden).is_err());
    }

    #[test]
    fn contract_requires_its_zeroed_exclusive_workspace_and_pinned_finalize_input() {
        // The GLM Flash rtx-tp2 m1024 export (#491 trial).
        let workspace = Some((4_195_712 * 4, true, "torch.int32"));
        contract().validate(1024, workspace).unwrap();
        assert!(contract().validate(1024, Some((4_195_712 * 4, false, "torch.int32"))).is_err());
        assert!(contract().validate(1024, Some((4_195_712 * 4 - 4, true, "torch.int32"))).is_err());
        assert!(contract().validate(1024, None).is_err());
        assert!(contract().validate(MAX_INTERMEDIATE + 128, workspace).is_err());
        assert!(contract().validate(2048, workspace).is_err());
        for broken in [Contract { exclusive_owner: false, ..contract() }, Contract { zero_initialized: false, ..contract() },
            Contract { prefill_only: false, ..contract() }, Contract { abi_version: ABI_VERSION + 1, ..contract() },
            Contract { schedule: "retrofit".into(), ..contract() }, Contract { accum_bits: 64, ..contract() },
            Contract { prerotate: false, ..contract() },
            Contract { in_kernel_finalize: true, ..contract() }, Contract { tok_exp_off: 4_195_712 * 4, ..contract() },
            Contract { sum_input: SumInput { buffer: "workspace".into(), offset_bytes: 0 }, ..contract() }] {
            assert!(broken.validate(1024, workspace).is_err(), "{broken:?}");
        }
        let finalized = Contract { in_kernel_finalize: true,
            sum_input: SumInput { buffer: "fc2".into(), offset_bytes: 0 }, ..contract() };
        finalized.validate(1024, workspace).unwrap();
        // The GLM Flash Spark tp2-width1024 m4096 export (SM121, #587): in-tile rotation,
        // in-kernel finalize, BF16 reply; 8 MiB of accumulators and token/expert words.
        let spark = Contract { workspace_words: 2_101_632, tok_exp_off: 8_390_144, ..finalized.clone() };
        spark.validate(1024, Some((2_101_632 * 4, true, "torch.int32"))).unwrap();
        assert!(spark.validate(512, Some((2_101_632 * 4, true, "torch.int32"))).is_err());
    }

    fn f16(value: f32) -> u16 {
        // Exact for the normal, power-of-two-scaled fixtures below.
        let bits = value.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..31).contains(&exponent));
        (((bits >> 16) & 0x8000) | ((exponent as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16
    }

    #[test]
    fn bound_couples_each_selected_expert_with_its_own_svh_block() {
        let hidden = 256;
        // Two combined experts per tier (T = 4); tier1's second expert is the outlier
        // in block 1, but only paired with a small svh block.
        let mut srow0 = vec![0.5; 2 * hidden];
        let mut srow1 = vec![0.25; 2 * hidden];
        srow1[hidden + 200] = -8.0;
        srow0[3] = 1.0;
        let mut svh = vec![f16(1.0); 4 * hidden];
        for value in &mut svh[3 * hidden + 128..4 * hidden] { *value = f16(0.125); }
        // Row 2 = FC2 descriptors: tier << 9 | local; -1 is an absent route.
        let mut descriptor = vec![0i32; 3 * 4];
        descriptor[8..12].copy_from_slice(&[0, 1, 1 << 9, (1 << 9) | 1]);
        let bound = |srow0: &[f32], descriptor: &[i32]| effective_w2_bound_slots(&ScaleTables { hidden, q_factors: [None; SLOTS],
            bits: [4, FITQ_Q4K6, 0, 0], w2_srow: [srow0, &srow1, &[], &[]], down_svh: &svh, descriptor, total_experts: 4,
            descriptor_bits: 9 });
        let c4 = 57.0 * f64::from(f32::from_bits(0x3D76_2ACF));
        let c6 = 120.0 * f64::from(f32::from_bits(0x3d11_6618));
        // tier1's -8.0 outlier meets svh 0.125 (1.0); tier0's 1.0 meets svh 1.0.
        assert_eq!(bound(&srow0, &descriptor).unwrap(), (c4 * 1.0).max(c6 * 1.0));
        // Excluding tier0's local 0 drops its 1.0 outlier.
        descriptor[8] = -1;
        assert_eq!(bound(&srow0, &descriptor).unwrap(), (c4 * 0.5).max(c6 * 1.0));
        let mut nan = srow0.clone();
        nan[0] = f32::NAN;
        assert!(bound(&nan, &descriptor).is_err());
        // A layer with every FC2 expert in tier1 has an empty tier0 table: that tier is skipped.
        descriptor[8..10].copy_from_slice(&[-1, -1]);
        assert_eq!(bound(&[], &descriptor).unwrap(), c6 * 1.0);
        assert!(bound(&srow0[..hidden - 1], &descriptor).is_err());
        // An empty table whose tier the descriptor still routes to is refused, as is a local
        // past the table's rows or a tier the layer does not have.
        descriptor[8] = 0;
        let err = bound(&[], &descriptor).unwrap_err().to_string();
        assert!(err.contains("tier 0 FC2 expert 0") && err.contains("has 0 rows"), "{err}");
        descriptor[8] = 2;
        assert!(bound(&srow0, &descriptor).unwrap_err().to_string().contains("tier 0 FC2 expert 2"));
        descriptor[8] = 2 << 9;
        assert!(bound(&srow0, &descriptor).unwrap_err().to_string().contains("tier 2"));
    }

    /// #1053 (c): the slot ABI envelope with per-slot code magnitudes (low codes included).
    #[test]
    fn slot_bound_is_order_free_and_refuses_bad_slots() -> Result<()> {

        let factor = |bits: usize| fitq_fixed_factor(bits).map(f32::from_bits);
        for (bits, centre2) in [(FITQ_FQ0P5, 3.0), (FITQ_FQ0P75, 2.0), (FITQ_FQ1, 15.0), (FITQ_FQ1P25, 30.0),
            (FITQ_FQ1P5, 30.0), (FITQ_FQ1P75, 30.0)] {
            assert_eq!(code_max_magnitude(bits, factor(bits))?, centre2 * f64::from(factor(bits).unwrap()));
        }
        let hidden = 256;
        let experts = 6;
        // Slot (tier) per FC2 expert, and each slot's FC2 rows in expert order.
        let slots = [0usize, 1, 2, 0, 2, 1];
        let rows = |k: usize, slot: usize| (0..experts).filter(|&e| slots[e] % k == slot).count();
        let table = |k: usize, slot: usize| -> Vec<f32> {
            (0..rows(k, slot) * hidden).map(|i| 0.25 + ((i * 7 + slot * 13) % 97) as f32 / 64.0).collect()
        };
        let descriptor = |k: usize, order: &[usize]| -> Vec<i32> {
            let mut seen = [0i32; SLOTS];
            let mut words = vec![0i32; 3 * experts];
            for e in 0..experts {
                let slot = order[slots[e] % k];
                words[2 * experts + e] = ((slot as i32) << 9) | seen[slot];
                seen[slot] += 1;
            }
            words
        };
        let mut svh = vec![f16(1.0); experts * hidden];
        svh[4 * hidden + 3] = f16(-2.0);
        // k = 3 (low codes): the same experts in reversed slot order give the same envelope.
        let codes = [FITQ_FQ0P5, FITQ_FQ1P25, FITQ_FQ2];
        let t = [table(3, 0), table(3, 1), table(3, 2)];
        let forward = effective_w2_bound_slots(&ScaleTables { hidden, bits: [codes[0], codes[1], codes[2], 0],
            q_factors: [factor(codes[0]), factor(codes[1]), factor(codes[2]), None],
            w2_srow: [&t[0], &t[1], &t[2], &[]], down_svh: &svh, descriptor: &descriptor(3, &[0, 1, 2]),
            total_experts: experts, descriptor_bits: 9 })?;
        let reversed = effective_w2_bound_slots(&ScaleTables { hidden, bits: [codes[2], codes[1], codes[0], 0],
            q_factors: [factor(codes[2]), factor(codes[1]), factor(codes[0]), None],
            w2_srow: [&t[2], &t[1], &t[0], &[]], down_svh: &svh, descriptor: &descriptor(3, &[2, 1, 0]),
            total_experts: experts, descriptor_bits: 9 })?;
        assert!(forward > 0.0 && forward == reversed, "{forward} != {reversed}");
        // Refusals: a repeated code, a resident slot after an absent one, an absent slot with a table, and a
        // descriptor routed into an absent slot.
        let tables = |bits: [usize; SLOTS], w2: [&[f32]; SLOTS], words: &[i32]| -> Result<f64> {
            effective_w2_bound_slots(&ScaleTables { hidden, bits, q_factors: bits.map(|b| (b != 0).then(|| factor(b)).flatten()),
                w2_srow: w2, down_svh: &svh, descriptor: words, total_experts: experts, descriptor_bits: 9 })
        };
        let d3 = descriptor(3, &[0, 1, 2]);
        assert!(tables([codes[0], codes[0], codes[2], 0], [&t[0], &t[1], &t[2], &[]], &d3).is_err());
        assert!(tables([codes[0], 0, codes[2], 0], [&t[0], &[], &t[2], &[]], &d3).is_err());
        assert!(tables([codes[0], codes[1], codes[2], 0], [&t[0], &t[1], &t[2], &t[0]], &d3).is_err());
        let mut into_absent = d3.clone();
        into_absent[2 * experts] = 3 << 9;
        assert!(tables([codes[0], codes[1], codes[2], 0], [&t[0], &t[1], &t[2], &[]], &into_absent).is_err());
        assert!(tables([0, 0, 0, 0], [&[], &[], &[], &[]], &d3).is_err());
        Ok(())
    }

    #[test]
    fn shift_is_the_largest_certified_power_of_two() {
        for (intermediate, top_k, effective) in [(1024, 8, 3.0), (2048, 8, 0.0173), (1024, 8, 41.5),
            (65536, 16, 1e-6), (512, 1, 1e-30)] {
            let shift = accum_shift(intermediate, top_k, effective).unwrap();
            let limit = f64::from(i32::MAX);
            let worst = top_k as f64 * 2.0 * 128f64.sqrt() * intermediate as f64 * 127.0 * effective
                * 1.001f64.max(1.0 + 4.0 * (intermediate as f64 + 64.0) * 2f64.powi(-24));
            assert!(worst * 2f64.powi(shift) + top_k as f64 <= limit);
            assert!(shift == MAX_ACCUM_SHIFT || worst * 2f64.powi(shift + 1) + top_k as f64 > limit);
        }
        assert_eq!(accum_shift(1024, 8, 0.0).unwrap(), 0);
        assert!(accum_shift(65537, 8, 1.0).is_err());
        assert!(accum_shift(1024, 8, 1e40).is_err());
    }

    #[test]
    fn w2_rows_handles_empty_tier_addressable_pad_and_refuses_mismatched_lengths() -> Result<()> {
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;

        let hidden = 128usize;

        // Non-Q tiers (`bits = 4`, `bits = 1046`): accept 0-byte legacy empty buffers and
        // 16-byte FITQ 2.0 addressable pads when `rows == 0`, return exact payload when `rows > 0`,
        // and refuse every mismatched length, residency mismatch, overflow, or zero geometry.
        for bits in [4usize, FITQ_Q4K6] {
            {
                let stride = 4;
                // FITQ 2.0 empty tier: 16-byte addressable pad filled with 0xff (NaN if read).
                let pad_spec = V41Exl3ResidentBuffer {
                    name: "tier1_w2_srow".into(),
                    bytes: 16,
                    initial_words: vec![],
                };
                let pad_raw = vec![0xffu8; 16];
                let (rows_slice, factor) = w2_rows(bits, &pad_spec, &pad_raw, 0, hidden)?;
                assert!(rows_slice.is_empty());
                assert!(factor.is_none());

                // Legacy EXL3/FITQ empty tier: 0-byte buffer.
                let zero_spec = V41Exl3ResidentBuffer {
                    name: "tier1_w2_srow".into(),
                    bytes: 0,
                    initial_words: vec![],
                };
                let (rows_slice, factor) = w2_rows(bits, &zero_spec, &[], 0, hidden)?;
                assert!(rows_slice.is_empty());
                assert!(factor.is_none());

                // Non-empty valid tier (`rows = 2`).
                let payload_bytes = 2 * hidden * stride;
                let valid_spec = V41Exl3ResidentBuffer {
                    name: "tier1_w2_srow".into(),
                    bytes: payload_bytes,
                    initial_words: vec![],
                };
                let valid_raw: Vec<u8> = (0..payload_bytes).map(|i| (i & 0xff) as u8).collect();
                let (rows_slice, factor) =
                    w2_rows(bits, &valid_spec, &valid_raw, 2, hidden)?;
                assert_eq!(rows_slice, valid_raw.as_slice());
                assert!(factor.is_none());

                // Fail-closed refusals on mismatched lengths, spec mismatch, overflow, zero geometry.
                for bad_empty_len in [4usize, 8, 15, 32] {
                    let bad_spec = V41Exl3ResidentBuffer {
                        name: "tier1_w2_srow".into(),
                        bytes: bad_empty_len,
                        initial_words: vec![],
                    };
                    assert!(
                        w2_rows(bits, &bad_spec, &vec![0u8; bad_empty_len], 0, hidden)
                            .is_err(),
                        "bits={bits} stride={stride} bad_empty_len={bad_empty_len}"
                    );
                }
                assert!(w2_rows(bits, &pad_spec, &pad_raw, 1, hidden).is_err());
                assert!(w2_rows(bits, &pad_spec, &pad_raw[..15], 0, hidden).is_err());
                assert!(w2_rows(bits, &valid_spec, &valid_raw, 1, hidden).is_err());
                assert!(w2_rows(bits, &valid_spec, &valid_raw, 3, hidden).is_err());
                assert!(w2_rows(bits, &valid_spec, &valid_raw, usize::MAX, hidden).is_err());
                assert!(w2_rows(bits, &pad_spec, &pad_raw, 0, 0).is_err());
            }
        }

        // Q tier (`bits = FITQ_Q2K3P5`): 16-byte unit header + 16-byte addressable pad when
        // `rows == 0`, exact payload when `rows > 0`, and fail-closed on mismatched lengths.
        let q_bits = FITQ_Q2K3P5;
        let q_factor_bits = fitq_fixed_factor(q_bits).unwrap();
        let q_factor = f32::from_bits(q_factor_bits);
        let q_header_words = vec![0, 0, 0, q_factor_bits as i32];
        let q_header_bytes: Vec<u8> = q_header_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        {
            let stride = 4;
            let empty_spec = V41Exl3ResidentBuffer {
                name: "tier0_w2_srow".into(),
                bytes: FITQ_Q_SROW_HEADER_BYTES + 16,
                initial_words: q_header_words.clone(),
            };
            let mut empty_raw = q_header_bytes.clone();
            empty_raw.extend_from_slice(&[0xffu8; 16]);
            let (rows_slice, factor) = w2_rows(q_bits, &empty_spec, &empty_raw, 0, hidden)?;
            assert!(rows_slice.is_empty());
            assert_eq!(factor, Some(q_factor));

            let payload_bytes = 2 * hidden * stride;
            let valid_spec = V41Exl3ResidentBuffer {
                name: "tier0_w2_srow".into(),
                bytes: FITQ_Q_SROW_HEADER_BYTES + payload_bytes,
                initial_words: q_header_words.clone(),
            };
            let mut valid_raw = q_header_bytes.clone();
            let payload: Vec<u8> = (0..payload_bytes).map(|i| (i & 0xff) as u8).collect();
            valid_raw.extend_from_slice(&payload);
            let (rows_slice, factor) = w2_rows(q_bits, &valid_spec, &valid_raw, 2, hidden)?;
            assert_eq!(rows_slice, payload.as_slice());
            assert_eq!(factor, Some(q_factor));

            for bad_payload_len in [0usize, 4, 8, 15, 32] {
                let bad_spec = V41Exl3ResidentBuffer {
                    name: "tier0_w2_srow".into(),
                    bytes: FITQ_Q_SROW_HEADER_BYTES + bad_payload_len,
                    initial_words: q_header_words.clone(),
                };
                let mut bad_raw = q_header_bytes.clone();
                bad_raw.resize(bad_spec.bytes, 0);
                assert!(
                    w2_rows(q_bits, &bad_spec, &bad_raw, 0, hidden).is_err(),
                    "q_bits={q_bits} stride={stride} bad_payload_len={bad_payload_len}"
                );
            }
            assert!(w2_rows(q_bits, &empty_spec, &empty_raw, 1, hidden).is_err());
            assert!(w2_rows(q_bits, &valid_spec, &valid_raw, 1, hidden).is_err());
            assert!(w2_rows(q_bits, &valid_spec, &valid_raw, usize::MAX, hidden).is_err());
            assert!(w2_rows(q_bits, &empty_spec, &empty_raw, 0, 0).is_err());
        }

        // `block_maxima` accepts empty `&[]` only when `empty == true`.
        assert_eq!(block_maxima(&[] as &[f32], 2048, "tier1 w2 row scale", true)?, (0, vec![]));
        assert!(block_maxima(&[] as &[f32], 2048, "down_svh", false).is_err());
        Ok(())
    }

    #[test]
    fn ragged_w2_bound_excludes_zero_block_experts_and_preserves_uniform() -> Result<()> {
        let hidden = 128usize;
        // Two experts in slot 0 (fq4, marker 4): expert 0 has row scale 1.0, expert 1 has
        // huge/non-finite row scales that would inflate or break B_eff if included.
        let svh = vec![0x3c00u16; 2 * hidden]; // +1.0 in F16
        let descriptor = [0i32, 1, 0, 1, 0, 1]; // gate/up/down -> slot 0, local 0 and 1
        let mut srow_finite = vec![1.0f32; hidden];
        srow_finite.extend(vec![100.0f32; hidden]);
        let tables_finite = ScaleTables {
            hidden,
            bits: [4, 0, 0, 0],
            q_factors: [None; SLOTS],
            w2_srow: [&srow_finite, &[], &[], &[]],
            down_svh: &svh,
            descriptor: &descriptor,
            total_experts: 2,
            descriptor_bits: 9,
        };
        let uniform_bound = effective_w2_bound_slots(&tables_finite)?;
        assert_eq!(effective_w2_bound_slots_ragged(&tables_finite, &[4, 2])?, uniform_bound);

        // When expert 1 has 0 blocks on this rank, its down row scale is excluded (KERNEL-DESIGN.md §3a).
        let live_only = effective_w2_bound_slots_ragged(&tables_finite, &[4, 0])?;
        assert!((uniform_bound / live_only - 100.0).abs() < 1e-6, "uniform={uniform_bound} live={live_only}");

        // Even NaN/Inf in an excluded zero-block expert's row scales must not taint B_eff.
        let mut srow_poison = vec![1.0f32; hidden];
        srow_poison.extend(vec![f32::NAN; hidden]);
        let tables_poison = ScaleTables {
            w2_srow: [&srow_poison, &[], &[], &[]],
            ..tables_finite
        };
        assert!(effective_w2_bound_slots(&tables_poison).is_err());
        assert_eq!(effective_w2_bound_slots_ragged(&tables_poison, &[4, 0])?, live_only);
        assert!(accum_shift(512, 8, live_only)? > accum_shift(512, 8, uniform_bound)?);

        // All experts at 0 blocks -> B_eff == 0.0 and shift == 0.
        let all_zero = effective_w2_bound_slots_ragged(&tables_poison, &[0, 0])?;
        assert_eq!(all_zero, 0.0);
        assert_eq!(accum_shift(512, 8, all_zero)?, 0);

        // `expert_blocks_from_ragged_map` parses row 2's low 12 bits and rejects invalid inputs.
        let map = [
            (0 << 12) | 4, (4 << 12) | 0, // gate
            (4 << 12) | 4, (8 << 12) | 0, // up
            (0 << 12) | 4, (4 << 12) | 0, // down
        ];
        assert_eq!(expert_blocks_from_ragged_map(&map, 2)?, vec![4, 0]);
        assert!(expert_blocks_from_ragged_map(&map[..5], 2).is_err());
        let mut neg_map = map;
        neg_map[5] = -1;
        assert!(expert_blocks_from_ragged_map(&neg_map, 2).is_err());
        assert!(effective_w2_bound_slots_ragged(&tables_finite, &[4]).is_err());
        Ok(())
    }

    #[test]
    fn partial_residency_suh_checks_only_resident_rows_and_fails_closed_on_resident_mismatch() -> Result<()> {
        use cuteafd_core::expert_cache::build_resident_bitset;
        let hidden = 4usize;
        let experts = 512usize;
        let gate_row = [0x3c00u16, 0xbc00, 0xbc00, 0x3c00];
        let up_row = [0xbc00u16, 0x3c00, 0x3c00, 0xbc00];

        // 1) Mirror Ling-3.3 Backbone(14): 0..60 resident sharing one SUH, 60..511 zeroed.
        let selected: Vec<usize> = (0..60).collect();
        let mask = build_resident_bitset(experts, &selected)?;
        let mut gate = vec![0u16; experts * hidden];
        let mut up = vec![0u16; experts * hidden];
        for &e in &selected {
            gate[e * hidden..(e + 1) * hidden].copy_from_slice(&gate_row);
            up[e * hidden..(e + 1) * hidden].copy_from_slice(&gate_row);
        }
        // Full-residency check MUST still reject uncached zeroed row 60.
        let full_err = uniform_suh(&gate, &up, hidden).unwrap_err().to_string();
        assert!(full_err.contains("gate SUH row 60 differs from gate row 0"), "{full_err}");
        // Resident-masked check accepts 0..60 uniform while 60..511 are zeroed.
        assert_eq!(uniform_suh_resident(&gate, &up, hidden, Some(&mask))?, true);
        uniform_single_suh_resident("up", &up, hidden, Some(&mask))?;

        // Distinct gate vs up SUH across resident rows -> uniform_suh_resident returns false.
        for &e in &selected {
            up[e * hidden..(e + 1) * hidden].copy_from_slice(&up_row);
        }
        assert_eq!(uniform_suh_resident(&gate, &up, hidden, Some(&mask))?, false);

        // 2) Negative fail-closed: two resident experts differ -> MUST fail closed with one-SUH error.
        let mut ragged_gate = gate.clone();
        ragged_gate[17 * hidden] = 0xbc00;
        let err = uniform_suh_resident(&ragged_gate, &up, hidden, Some(&mask))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("gate SUH row 17 differs from gate row 0")
                && err.contains("sign_in")
                && err.contains("EXL3_PREFILL=exact"),
            "{err}"
        );
        let mut ragged_up = up.clone();
        ragged_up[59 * hidden + 3] = 0x3c00;
        let err = uniform_suh_resident(&gate, &ragged_up, hidden, Some(&mask))
            .unwrap_err()
            .to_string();
        assert!(err.contains("up SUH row 59 differs from up row 0"), "{err}");

        // 3) Expert 0 cold: the programs read row 0 for every route, so resident subset [5, 17, 42]
        //    sharing one SUH fails while row 0 is zero and passes once it holds that SUH (#1645).
        let cold0_selected = [5usize, 17, 42];
        let cold0_mask = build_resident_bitset(experts, &cold0_selected)?;
        let mut cold0_gate = vec![0u16; experts * hidden];
        let mut cold0_up = vec![0u16; experts * hidden];
        for &e in &cold0_selected {
            cold0_gate[e * hidden..(e + 1) * hidden].copy_from_slice(&gate_row);
            cold0_up[e * hidden..(e + 1) * hidden].copy_from_slice(&gate_row);
        }
        let err = uniform_suh_resident(&cold0_gate, &cold0_up, hidden, Some(&cold0_mask))
            .unwrap_err()
            .to_string();
        assert!(err.contains("gate SUH row 5 differs from gate row 0"), "{err}");
        cold0_gate[..hidden].copy_from_slice(&gate_row);
        cold0_up[..hidden].copy_from_slice(&gate_row);
        assert_eq!(uniform_suh_resident(&cold0_gate, &cold0_up, hidden, Some(&cold0_mask))?, true);
        cold0_gate[42 * hidden + 1] = 0x3c00;
        let err = uniform_suh_resident(&cold0_gate, &cold0_up, hidden, Some(&cold0_mask))
            .unwrap_err()
            .to_string();
        assert!(err.contains("gate SUH row 42 differs from gate row 0"), "{err}");

        // 4) Malformed masks fail closed: empty mask, wrong word count, stray trailing bits.
        assert!(uniform_single_suh_resident("up", &up, hidden, Some(&vec![0u64; mask.len()])).is_err());
        assert!(uniform_single_suh_resident("up", &up, hidden, Some(&mask[..mask.len() - 1])).is_err());
        let odd_experts = 10usize;
        let odd_table = gate_row.repeat(odd_experts);
        let mut stray_mask = build_resident_bitset(odd_experts, &[0, 1])?;
        stray_mask[0] |= 1u64 << 10;
        let err = uniform_single_suh_resident("up", &odd_table, hidden, Some(&stray_mask))
            .unwrap_err()
            .to_string();
        assert!(err.contains("stray bits"), "{err}");
        Ok(())
    }

    /// Why INT8 prefill of a partial layer with online swaps needs whole-layer facts (#1645): a shift certified
    /// over the residents of the first bind admits a sum above `i32::MAX` once an expert with larger scales comes
    /// in. The shift over all experts holds for every resident set.
    #[test]
    fn a_shift_over_the_first_residents_does_not_certify_a_later_expert() -> Result<()> {
        let (hidden, inter, top_k) = (1536usize, 7168usize, 10usize);
        let factor = fitq_fixed_factor(FITQ_Q3K2P5).map(f32::from_bits);
        let svh = vec![0x3c00u16; 3 * hidden];
        let bound = |rows: &[f32], descriptor: [i32; 3]| {
            let srow: Vec<f32> = rows.iter().flat_map(|&row| std::iter::repeat_n(row, hidden)).collect();
            let map = [descriptor; 3].concat();
            effective_w2_bound_slots(&ScaleTables {
                hidden,
                bits: [FITQ_Q3K2P5, ABSENT_CODE, ABSENT_CODE, ABSENT_CODE],
                q_factors: [factor, None, None, None],
                w2_srow: [&srow, &[], &[], &[]],
                down_svh: &svh,
                descriptor: &map,
                total_experts: 3,
                descriptor_bits: 9,
            })
        };
        // The level of NemoChonk-Flash 2.75bpw (0.0085 to 0.0128), then an expert of twice that level.
        let residents = bound(&[0.0085, 0.0128], [0, 1, -1])?;
        let all = bound(&[0.0085, 0.0128, 0.0256], [0, 1, 2])?;
        let worst = |shift: i32| top_k as f64 * 2.0 * 128f64.sqrt() * inter as f64 * 127.0 * all * FP32_SAFETY * 2f64.powi(shift);
        let (first, whole) = (accum_shift(inter, top_k, residents)?, accum_shift(inter, top_k, all)?);
        assert_eq!((first, whole), (8, 7));
        assert!(worst(first) > f64::from(i32::MAX) && worst(whole) + top_k as f64 <= f64::from(i32::MAX));
        Ok(())
    }

    /// The row the resident check compares with is the one the kernel reads for every route.
    #[test]
    fn one_suh_programs_read_table_row_0() {
        assert!(include_str!("../../../../../../../third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/fitq2_slots_ws_a8.py")
            .contains("suh_rows = Int64(1) if cutlass.const_expr(self.broadcast_suh)"));
    }
}
