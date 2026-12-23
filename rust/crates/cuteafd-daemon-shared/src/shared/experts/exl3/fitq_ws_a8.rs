//! FITQ WS A8 routed-expert prefill (#490/#491): the fused direct-reduce FC2
//! accumulates each token's routes in a zeroed fixed-point workspace whose
//! runtime `accum_shift` is certified once per resident layer at bind time.
//! Ports SparkInfer `b12x/moe/_shared/kernels/w4a16/fitq_ws_a8.py`
//! (`compute_fitq_w2_scale_bound`, `compute_fitq_ws_a8_accum_shift`) at the
//! pinned revision; `pinned_constants_match_sparkinfer` guards drift.
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use cuteafd_loader_io::formats::exl3_storage::{fitq_srow_header_bytes, FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25,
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
/// does not finalize in-kernel (`run_bound_mixed_trellis`: workspace + 1536).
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
    #[serde(default)]
    pub prerotate: bool,
    /// One INT8 row per token for both FC1 projections, rotated with row 0 of
    /// `gate_suh` (#622): binds only over uniform resident SUH tables.
    #[serde(default)]
    pub shared_fc1_rotation: bool,
    /// One INT8 row per token and FC1 projection, rotated with row 0 of that
    /// projection's SUH table (#750): the same uniform-table contract.
    #[serde(default)]
    pub broadcast_suh: bool,
    /// Row-address (merged-wave) programs only (#659): above this many rows the
    /// FC2 runs two token-range passes over per-half route tables, which the
    /// worker never builds, so its merged waves stay at or below it. `0` means
    /// the program never splits (the pinned `_fitq_ws_a8_fc2_passes` takes its one
    /// merged pass `if not 0 < split_rows < m`), so it bounds no wave.
    #[serde(default)]
    pub fc2_split_rows: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct SumInput {
    pub buffer: String,
    pub offset_bytes: usize,
}

impl Contract {
    /// The SUH check a program needs before it binds: `Some(true)` when one table serves
    /// both projections (shared FC1 rotation: every gate and up row equals gate row 0),
    /// `Some(false)` when each projection reads its own row 0 (broadcast SUH: every row of
    /// a table equals that table's row 0), `None` for per-expert SUH.
    pub(super) fn suh_check(&self) -> Option<bool> {
        if self.shared_fc1_rotation { Some(true) } else if self.broadcast_suh { Some(false) } else { None }
    }

    /// Rows one merged wave of this program may hold: `None` when no row count
    /// reaches the FC2 token-range split (a singleton contract, or `fc2_split_rows`
    /// 0, which never splits), else the split point.
    pub(super) fn merged_rows_cap(&self) -> Option<usize> {
        match self.fc2_split_rows {
            None | Some(0) => None,
            Some(rows) => Some(rows as usize),
        }
    }

    /// The preconditions the native bind upholds: a zero-on-create workspace of
    /// exactly `workspace_words` int32 that only this execution owns, the
    /// fused (never retrofit) schedule, and a finalize input inside it.
    pub(super) fn validate(&self, intermediate: usize, workspace_bytes: Option<(usize, bool, &str)>) -> Result<()> {
        ensure!(self.abi_version == ABI_VERSION && self.schedule == "fused",
            "FITQ WS A8 export ABI {} / schedule {} differs from the bound {ABI_VERSION} fused schedule",
            self.abi_version, self.schedule);
        ensure!(matches!(self.accum_bits, 32 | 64), "FITQ WS A8 accum_bits {} unsupported", self.accum_bits);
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

/// Every row of a single F16 `[experts, hidden]` SUH table must equal its row 0, bit for bit.
/// Used for ungated FITQ WS A8 broadcast-SUH layers (`up` only) and each half of gated layers.
pub(super) fn uniform_single_suh(name: &str, table: &[u16], hidden: usize) -> Result<()> {
    ensure!(
        hidden > 0 && !table.is_empty() && table.len() % hidden == 0,
        "FITQ WS A8 one-SUH programs need a nonempty [experts, {hidden}] {name} SUH table, got {}",
        table.len()
    );
    let first = &table[..hidden];
    if let Some(row) = table.chunks_exact(hidden).position(|row| row != first) {
        anyhow::bail!(
            "FITQ WS A8 one-SUH programs need one SUH for every expert, but {name} SUH row {row} differs \
             from {name} row 0: the checkpoint stores per-expert gate / up input scales (a research PerExpertGU \
             package); prefill it A16 with EXL3_PREFILL=exact"
        );
    }
    Ok(())
}

/// A broadcast-SUH export reads row 0 of each projection's table for every route: every
/// row of the gate table must equal gate row 0 and every row of the up table up row 0,
/// bit for bit. Returns whether the two tables also share one row (what a shared FC1
/// rotation further needs).
pub(super) fn uniform_suh(gate: &[u16], up: &[u16], hidden: usize) -> Result<bool> {
    ensure!(hidden > 0 && !gate.is_empty() && gate.len() % hidden == 0 && up.len() == gate.len(),
        "FITQ WS A8 one-SUH programs need equal [experts, {hidden}] gate and up SUH tables, got {} and {}",
        gate.len(), up.len());
    uniform_single_suh("gate", gate, hidden)?;
    uniform_single_suh("up", up, hidden)?;
    Ok(gate[..hidden] == up[..hidden])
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

/// Even a uniform checkpoint ships a pair with the unused tier empty.
pub(super) fn check_tiers(bits: &[usize]) -> Result<()> {
    ensure!(cuteafd_ffi::FITQ_ROUTED_PAIRS.iter().any(|pair| bits == pair),
        "FITQ WS A8 export decodes tiers {bits:?}, which the pinned kernel cannot certify");
    Ok(())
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

/// Host copies of one resident layer's FC2 scale tables, as bound to the kernel: the two tiers of a paired
/// program (`N = 2`), or the [`SLOTS`] slots of the FITQ 2.0 slot ABI (#1053), absent slots with code
/// [`ABSENT_CODE`], no unit factor and an empty table.
pub(super) struct ScaleTables<'s, const N: usize = 2> {
    pub hidden: usize,
    pub bits: [usize; N],
    pub q_factors: [Option<f32>; N],
    /// Each tier's (slot's) native `fitq_srow` FC2 table, `[fc2_experts, hidden]`.
    pub w2_srow: [&'s [f32]; N],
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

/// `B_eff = max_t(C_t * u_t * B_w2_t)`, the block-coupled FC2 weight-scale envelope
/// (`compute_fitq_w2_scale_bound` with `broadcast_svh=False` and a descriptor map).
pub(super) fn effective_w2_bound(tables: &ScaleTables<'_>) -> Result<f64> {
    check_tiers(&tables.bits)?;
    let magnitudes = [Some(code_max_magnitude(tables.bits[0], tables.q_factors[0])?),
        Some(code_max_magnitude(tables.bits[1], tables.q_factors[1])?)];
    bound_of(tables, magnitudes)
}

/// [`effective_w2_bound`] on the slot ABI (SparkInfer `compute_fitq_w2_scale_bound_slots`, #1053 (c)): `k` resident
/// slots of distinct codes first, each with its own code magnitude and FC2 table, then absent slots. A maximum over
/// the experts the descriptor maps to each slot: independent of slot order, and equal to the paired bound of the same
/// experts for `k <= 2`.
pub(super) fn effective_w2_bound_slots(tables: &ScaleTables<'_, SLOTS>) -> Result<f64> {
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
fn bound_of<const N: usize>(tables: &ScaleTables<'_, N>, magnitudes: [Option<f64>; N]) -> Result<f64> {
    let hidden = tables.hidden;
    ensure!(hidden > 0 && hidden % 128 == 0, "FITQ WS A8 hidden {hidden} is not a multiple of 128");
    let units = hidden / 128;
    let (svh_rows, svh) = block_maxima(tables.down_svh, hidden, "down_svh", false)?;
    let mut srows = Vec::with_capacity(N);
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
    let mut bounds = [0f32; N];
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

/// The certified fixed-point shift: the largest `s` with
/// `ldexp(top_k * 2 * sqrt(128) * I * 127 * B_eff * rho(I), s) + top_k` inside the
/// signed accumulator (`compute_fitq_ws_a8_accum_shift`).
pub(super) fn accum_shift(intermediate: usize, top_k: usize, accum_bits: u32, effective: f64) -> Result<i32> {
    ensure!(intermediate > 0 && top_k > 0, "FITQ WS A8 accum_shift needs positive intermediate and top_k");
    ensure!(intermediate <= MAX_INTERMEDIATE, "FITQ WS A8 intermediate {intermediate} exceeds the certified K envelope");
    ensure!(effective.is_finite() && effective >= 0.0, "FITQ WS A8 effective weight bound {effective} is invalid");
    let limit = match accum_bits {
        32 => f64::from(i32::MAX),
        64 => f64::from_bits((2f64.powi(63)).to_bits() - 1),
        _ => bail!("FITQ WS A8 accum_bits {accum_bits} unsupported"),
    };
    if effective == 0.0 { return Ok(0); }
    let (routes, inter) = (top_k as f64, intermediate as f64);
    let rho = FP32_SAFETY.max(1.0 + 4.0 * (inter + 64.0) * 2f64.powi(-24));
    let worst = routes * 2.0 * 128f64.sqrt() * inter * 127.0 * effective * rho;
    ensure!(worst.is_finite() && worst > 0.0, "FITQ WS A8 worst-case envelope overflowed");
    let budget = limit - routes;
    ensure!(budget > 0.0, "FITQ WS A8 top_k {top_k} exceeds the {accum_bits}-bit budget");
    let mut shift = (budget / worst).log2().floor() as i32;
    while worst * 2f64.powi(shift) + routes > limit { shift -= 1; }
    ensure!(shift >= MIN_ACCUM_SHIFT, "FITQ WS A8 accum_shift {shift} below the lossless range for B_eff {effective}");
    Ok(shift.min(MAX_ACCUM_SHIFT))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PINNED: &str = include_str!("../../../../../../../third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/fitq_ws_a8.py");
    const FITQ: &str = include_str!("../../../../../../../third_party/sparkinfer/b12x/gemm/trellis_linear/_fitq.py");
    const MIXED: &str = include_str!("../../../../../../../third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/mixed_trellis.py");

    #[test]
    fn mixed_q_fc2_rows_use_each_tiers_own_unit_and_keep_the_last_columns() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor;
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
            let bound = effective_w2_bound(&ScaleTables {
                hidden: 128, bits, q_factors: [unit2, unit3],
                w2_srow: [&k2, &k3], down_svh: &svh,
                descriptor: &[0, 0, 0, 0, 0, 1 << 9], total_experts: 2, descriptor_bits: 9,
            })?;
            assert_eq!(bound, expected * 0.03033447265625);
        }
        Ok(())
    }

    #[test]
    fn q_code_bounds_use_the_canonical_unit_and_exclude_padding() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor;
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;
        for (bits, centres) in [([FITQ_FQ2, FITQ_FQ3], [45., 38.]), ([FITQ_Q3K2P5, FITQ_Q2K3P5], [45., 42.]), ([FITQ_Q3K4P5, FITQ_Q3K5], [57., 229.])] {
            check_tiers(&bits)?;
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
        // fq5p5 has a slot program only, whose bound takes the same table.
        let factor = f32::from_bits(fitq_fixed_factor(FITQ_Q3K5P5).unwrap());
        assert_eq!(code_max_magnitude(FITQ_Q3K5P5, Some(factor))?, 195.0 * f64::from(factor));
        assert!(check_tiers(&[4, FITQ_Q3K5P5]).is_err());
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
            "d_row2 = (\n            descriptor_map.detach()\n            .reshape(-1)[2 * tot_e : 3 * tot_e]",
        ] {
            assert!(PINNED.contains(needle), "pinned fitq_ws_a8.py lacks {needle:?}");
        }
        for needle in ["FITQ_T4: 57", "FITQ_T4: 0x3D762ACF", "FITQ_Q4K6_CENTRE = 120", "0x3D116618"] {
            assert!(FITQ.contains(needle), "pinned _fitq.py lacks {needle:?}");
        }
        assert!(MIXED.contains(&format!("buffers.workspace.data_ptr() + {SUM_INPUT_OFFSET}\n                if fitq_fused\n                and not getattr(launch, \"fitq_ws_a8_in_kernel_finalize\", False)")),
            "pinned run_bound_mixed_trellis moved the finalize input");
        assert!(MIXED.contains("topk_sum_extra_args = (Int32(fitq_accum_shift),) if fitq_fused else ()"));
    }

    fn contract() -> Contract {
        Contract { abi_version: ABI_VERSION, schedule: "fused".into(), accum_bits: 32, workspace_words: 4_195_712,
            tok_exp_off: 16_778_752, in_kernel_finalize: false, activated_stride_bytes: 1088,
            sum_input: SumInput { buffer: "workspace".into(), offset_bytes: SUM_INPUT_OFFSET },
            zero_initialized: true, exclusive_owner: true, prefill_only: true, prerotate: true, shared_fc1_rotation: false,
            broadcast_suh: false, fc2_split_rows: None }
    }

    #[test]
    fn only_a_nonzero_fc2_split_point_bounds_a_merged_wave() {
        assert_eq!(contract().merged_rows_cap(), None, "a singleton program has no split");
        // 0: the program's single FC2 pass covers every row count it compiles.
        assert_eq!(Contract { fc2_split_rows: Some(0), ..contract() }.merged_rows_cap(), None);
        assert_eq!(Contract { fc2_split_rows: Some(6144), ..contract() }.merged_rows_cap(), Some(6144));
        assert_eq!(Contract { fc2_split_rows: Some(1), ..contract() }.merged_rows_cap(), Some(1));
    }

    #[test]
    fn shared_rotation_is_recorded_only_when_set_and_needs_one_suh() {
        let record = serde_json::json!({"abi_version": ABI_VERSION, "schedule": "fused", "accum_bits": 32,
            "workspace_words": 2_101_632, "tok_exp_off": 8_390_144, "in_kernel_finalize": true,
            "activated_stride_bytes": 1088, "sum_input": {"buffer": "fc2", "offset_bytes": 0},
            "zero_initialized": true, "exclusive_owner": true, "prefill_only": true, "prerotate": true});
        assert_eq!(serde_json::from_value::<Contract>(record.clone()).unwrap().suh_check(), None);
        for (key, shared) in [("shared_fc1_rotation", true), ("broadcast_suh", false)] {
            let mut contract = record.clone();
            contract[key] = true.into();
            assert_eq!(serde_json::from_value::<Contract>(contract).unwrap().suh_check(), Some(shared), "{key}");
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
            Contract { schedule: "retrofit".into(), ..contract() }, Contract { accum_bits: 16, ..contract() },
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
        let bound = |srow0: &[f32], descriptor: &[i32]| effective_w2_bound(&ScaleTables { hidden, q_factors: [None; 2], bits: [4, FITQ_Q4K6],
            w2_srow: [srow0, &srow1], down_svh: &svh, descriptor, total_experts: 4, descriptor_bits: 9 });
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
    fn slot_bound_matches_paired_is_order_free_and_refuses_bad_slots() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor;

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
        // k = 2 equals the paired envelope of the same experts.
        let (t0, t1) = (table(2, 0), table(2, 1));
        let pair = [FITQ_FQ2, FITQ_FQ3];
        let paired = effective_w2_bound(&ScaleTables { hidden, bits: pair, q_factors: pair.map(factor),
            w2_srow: [&t0, &t1], down_svh: &svh, descriptor: &descriptor(2, &[0, 1]), total_experts: experts,
            descriptor_bits: 9 })?;
        let slotted = effective_w2_bound_slots(&ScaleTables { hidden, bits: [pair[0], pair[1], 0, 0],
            q_factors: [factor(pair[0]), factor(pair[1]), None, None], w2_srow: [&t0, &t1, &[], &[]], down_svh: &svh,
            descriptor: &descriptor(2, &[0, 1]), total_experts: experts, descriptor_bits: 9 })?;
        assert_eq!(slotted, paired);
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
    fn only_canonical_ordered_tiers_certify() {
        for tiers in cuteafd_ffi::FITQ_ROUTED_PAIRS {
            check_tiers(tiers).unwrap();
            assert!(check_tiers(&[tiers[1], tiers[0]]).is_err());
        }
        for tiers in [&[2, 3][..], &[4, 6], &[4, 4], &[4], &[4, 1046, 4], &[], &[25, 3], &[1032, 1033], &[1022, 1023]] {
            assert!(check_tiers(tiers).is_err());
        }
    }

    #[test]
    fn shift_is_the_largest_certified_power_of_two() {
        for (intermediate, top_k, bits, effective) in [(1024, 8, 32, 3.0), (2048, 8, 32, 0.0173), (1024, 8, 64, 41.5),
            (65536, 16, 32, 1e-6), (512, 1, 32, 1e-30)] {
            let shift = accum_shift(intermediate, top_k, bits, effective).unwrap();
            let limit = if bits == 32 { f64::from(i32::MAX) } else { f64::from_bits(2f64.powi(63).to_bits() - 1) };
            let worst = top_k as f64 * 2.0 * 128f64.sqrt() * intermediate as f64 * 127.0 * effective
                * 1.001f64.max(1.0 + 4.0 * (intermediate as f64 + 64.0) * 2f64.powi(-24));
            assert!(worst * 2f64.powi(shift) + top_k as f64 <= limit);
            assert!(shift == MAX_ACCUM_SHIFT || worst * 2f64.powi(shift + 1) + top_k as f64 > limit);
        }
        assert_eq!(accum_shift(1024, 8, 32, 0.0).unwrap(), 0);
        assert!(accum_shift(65537, 8, 32, 1.0).is_err());
        assert!(accum_shift(1024, 8, 32, 1e40).is_err());
        assert!(accum_shift(1024, 8, 16, 1.0).is_err());
    }

    /// #929: FITQ Format 3 (`f32` row scales, `stride == 4`) with an empty second tier covers
    /// all 4 flat half steps' canonical pairs (empty Q tier on `[10325, 2030]` and empty `t4`
    /// tier on `[10235, 4]`, `[4, 10345]`, `[4, 1035]`) plus `broadcast_suh` binding.
    #[test]
    fn f32_row_scales_empty_tier_and_broadcast_suh_cover_flat_half_steps() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor;
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;

        let hidden = 2048usize;
        let experts = 4usize;
        let svh = vec![f16(0.5); experts * hidden];
        let mut active_srow = vec![0.25f32; experts * hidden];
        active_srow[2 * hidden + 77] = -3.0f32;

        // (canonical_pair, active_tier_index)
        let cases: &[([usize; 2], usize)] = &[
            ([FITQ_Q3K2P5, FITQ_FQ3], 0), // flat 2.5: empty Q tier 1
            ([FITQ_Q2K3P5, 4], 0),        // flat 3.5: empty t4 tier 1
            ([4, FITQ_Q3K4P5], 1),        // flat 4.5: empty t4 tier 0
            ([4, FITQ_Q3K5], 1),          // flat 5.0: empty t4 tier 0
        ];

        let decode_tier = |tier: usize, key: usize, rows: usize| -> Result<(Vec<f32>, Option<f32>)> {
            let hdr = fitq_srow_header_bytes(key);
            let initial_words = if hdr != 0 {
                vec![0, 0, 0, fitq_fixed_factor(key).unwrap() as i32]
            } else {
                vec![]
            };
            let payload_bytes = if rows == 0 { if hdr != 0 { 16 } else { 0 } } else { rows * hidden * 4 };
            let spec = V41Exl3ResidentBuffer {
                name: format!("tier{tier}_w2_srow"),
                bytes: hdr + payload_bytes,
                initial_words,
            };
            let mut raw: Vec<u8> = spec.initial_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            if rows == 0 {
                // Fill unused Q pad with NaN bit pattern to verify it is never read as f32.
                raw.resize(spec.bytes, 0xff);
            } else {
                for &val in &active_srow {
                    raw.extend_from_slice(&val.to_le_bytes());
                }
            }
            let (slice, factor) = w2_rows(key, &spec, &raw, rows, hidden)?;
            let values: Vec<f32> = slice
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok((values, factor))
        };

        for &(bits, active_tier) in cases {
            check_tiers(&bits)?;
            let empty_tier = 1 - active_tier;
            let (t0, f0) = decode_tier(0, bits[0], if active_tier == 0 { experts } else { 0 })?;
            let (t1, f1) = decode_tier(1, bits[1], if active_tier == 1 { experts } else { 0 })?;
            assert!(if empty_tier == 0 { t0.is_empty() } else { t1.is_empty() });

            let mut descriptor = vec![0i32; 3 * experts];
            for e in 0..experts {
                descriptor[2 * experts + e] = ((active_tier << 9) | e) as i32;
            }
            let bound = effective_w2_bound(&ScaleTables {
                hidden,
                bits,
                q_factors: [f0, f1],
                w2_srow: [&t0, &t1],
                down_svh: &svh,
                descriptor: &descriptor,
                total_experts: experts,
                descriptor_bits: 9,
            })?;
            let expected = code_max_magnitude(bits[active_tier], if active_tier == 0 { f0 } else { f1 })? * 3.0 * 0.5;
            assert!((bound - expected).abs() <= 1e-12, "{bits:?}: {bound} != {expected}");

            // Certified accum_shift for Qwen4 TP1 (512) and TP2 (256), top_k=8, accum_bits=32.
            for inter in [512usize, 256] {
                let shift = accum_shift(inter, 8, 32, bound)?;
                assert!((MIN_ACCUM_SHIFT..=MAX_ACCUM_SHIFT).contains(&shift), "{bits:?} inter={inter}");
            }

            // A descriptor mistakenly routing into the empty tier must fail closed.
            let mut bad_desc = descriptor.clone();
            bad_desc[2 * experts] = (empty_tier << 9) as i32;
            let err = effective_w2_bound(&ScaleTables {
                hidden,
                bits,
                q_factors: [f0, f1],
                w2_srow: [&t0, &t1],
                down_svh: &svh,
                descriptor: &bad_desc,
                total_experts: experts,
                descriptor_bits: 9,
            })
            .unwrap_err()
            .to_string();
            assert!(err.contains(&format!("tier {empty_tier} FC2 expert 0")) && err.contains("has 0 rows"), "{err}");
        }

        // Qwen4 SM120 FITQ Q WS A8 contract uses `broadcast_suh: true, shared_fc1_rotation: false`.
        let qwen_a8 = Contract {
            broadcast_suh: true,
            shared_fc1_rotation: false,
            activated_stride_bytes: 544,
            ..contract()
        };
        assert_eq!(qwen_a8.suh_check(), Some(false));
        let gate_row = [0x3c00u16; 128];
        let up_row = [0xbc00u16; 128];
        assert!(!uniform_suh(&gate_row.repeat(4), &up_row.repeat(4), 128)?);
        let mut per_expert = up_row.repeat(4);
        per_expert[2 * 128 + 3] = 0x3c00;
        assert!(uniform_suh(&gate_row.repeat(4), &per_expert, 128).is_err());
        Ok(())
    }

    #[test]
    fn w2_rows_handles_empty_tier_addressable_pad_and_refuses_mismatched_lengths() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor;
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
    fn uniform_k3p5_fitq2_empty_tier1_pad_certifies_bound_and_accum_shift() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor;
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;

        // Exact Qwen4-35B-A3B FITQ 2.0 uniform K3.5 layout: canonical pair [10235, 4],
        // hidden=2048, f32 row scales (stride=4), tier 0 holds all experts, tier 1 (`bits=4`)
        // has 0 experts and a 16-byte addressable empty-tier pad (4 f32 words).
        let hidden = 2048usize;
        let experts = 4usize;
        let bits = [FITQ_Q2K3P5, 4];
        check_tiers(&bits)?;

        let factor_bits = fitq_fixed_factor(FITQ_Q2K3P5).unwrap();
        let t0_header = vec![0, 0, 0, factor_bits as i32];
        let mut t0_scales = vec![0.25f32; experts * hidden];
        t0_scales[hidden + 333] = -2.5f32;
        let t0_spec = V41Exl3ResidentBuffer {
            name: "tier0_w2_srow".into(),
            bytes: FITQ_Q_SROW_HEADER_BYTES + experts * hidden * 4,
            initial_words: t0_header.clone(),
        };
        let mut t0_raw: Vec<u8> = t0_header.iter().flat_map(|w| w.to_le_bytes()).collect();
        for &val in &t0_scales {
            t0_raw.extend_from_slice(&val.to_le_bytes());
        }
        let (t0_bytes, t0_factor) = w2_rows(bits[0], &t0_spec, &t0_raw, experts, hidden)?;
        let t0_vals: Vec<f32> = t0_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        // Tier 1 (bits=4, non-Q): 0 rows, 16-byte addressable pad filled with NaN bits.
        let t1_spec = V41Exl3ResidentBuffer {
            name: "tier1_w2_srow".into(),
            bytes: 16,
            initial_words: vec![],
        };
        let t1_raw = vec![0xffu8; 16];
        let (t1_bytes, t1_factor) = w2_rows(bits[1], &t1_spec, &t1_raw, 0, hidden)?;
        assert!(t1_bytes.is_empty());
        assert!(t1_factor.is_none());
        let t1_vals: Vec<f32> = t1_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        let svh = vec![f16(0.5); experts * hidden];
        let mut descriptor = vec![0i32; 3 * experts];
        for e in 0..experts {
            descriptor[2 * experts + e] = e as i32; // all routed to tier 0
        }
        let bound = effective_w2_bound(&ScaleTables {
            hidden,
            bits,
            q_factors: [t0_factor, t1_factor],
            w2_srow: [&t0_vals, &t1_vals],
            down_svh: &svh,
            descriptor: &descriptor,
            total_experts: experts,
            descriptor_bits: 9,
        })?;
        let expected = code_max_magnitude(FITQ_Q2K3P5, t0_factor)? * 2.5 * 0.5;
        assert!((bound - expected).abs() <= 1e-12, "{bound} != {expected}");
        let shift = accum_shift(512, 8, 32, bound)?;
        assert!((MIN_ACCUM_SHIFT..=MAX_ACCUM_SHIFT).contains(&shift));
        Ok(())
    }
}
