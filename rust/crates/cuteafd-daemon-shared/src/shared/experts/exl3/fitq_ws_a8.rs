//! FITQ WS A8 routed-expert prefill (#490/#491): the fused direct-reduce FC2
//! accumulates each token's routes in a zeroed fixed-point workspace whose
//! runtime `accum_shift` is certified once per resident layer at bind time.
//! Ports SparkInfer `b12x/moe/_shared/kernels/w4a16/fitq_ws_a8.py`
//! (`compute_fitq_w2_scale_bound`, `compute_fitq_ws_a8_accum_shift`) at the
//! pinned revision; `pinned_constants_match_sparkinfer` guards drift.
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use cuteafd_loader_io::formats::exl3_storage::{fitq_q, FITQ_Q2K2, FITQ_Q2K3, FITQ_Q3K2, FITQ_Q3K3,
    FITQ_Q2_TIERS, FITQ_Q3_TIERS, FITQ_Q_SROW_HEADER_BYTES};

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

/// A broadcast-SUH export reads row 0 of each projection's table for every route: every
/// row of the gate table must equal gate row 0 and every row of the up table up row 0,
/// bit for bit. Returns whether the two tables also share one row (what a shared FC1
/// rotation further needs).
pub(super) fn uniform_suh(gate: &[u16], up: &[u16], hidden: usize) -> Result<bool> {
    ensure!(hidden > 0 && !gate.is_empty() && gate.len() % hidden == 0 && up.len() == gate.len(),
        "FITQ WS A8 one-SUH programs need equal [experts, {hidden}] gate and up SUH tables, got {} and {}",
        gate.len(), up.len());
    for (name, table) in [("gate", gate), ("up", up)] {
        let first = &table[..hidden];
        if let Some(row) = table.chunks_exact(hidden).position(|row| row != first) {
            anyhow::bail!("FITQ WS A8 one-SUH programs need one SUH for every expert, but {name} SUH row {row} differs \
                from {name} row 0: the checkpoint stores per-expert gate / up input scales (a research PerExpertGU \
                package); prefill it A16 with EXL3_PREFILL=exact");
        }
    }
    Ok(gate[..hidden] == up[..hidden])
}

/// FITQ SyAv tiers (`FITQ_WS_A8_SYAV_BITS`, #629): INT8 `q - 128` fragments plus a zero
/// point of 421/256 per unit of `sum_k x`. One program decodes SyAv tiers only or split
/// (t4/t6) tiers only.
const SYAV_TIERS: [usize; 2] = [2, 3];
/// FITQ split tiers (t4/t6, #490).
const SPLIT_TIERS: [usize; 2] = [4, 6];
const SYAV_ZERO_POINT: f64 = 421.0 / 256.0;

/// `C_t * u_t`: the centered FITQ code maximum times the FP32 output unit factor
/// (`FITQ_WS_A8_CODE_MAX_MAG`); for SyAv, `(128 + 421/256) * u_t` bounds `|q - centre| * u_t`.
fn code_max_magnitude(bits: usize, factor: Option<f32>) -> Result<f64> {
    // Q fragments are centered at twice the code's centre. The resident header
    // carries fp32(unit)/2 from this package, never the reference's default.
    if fitq_q(bits) {
        let centre2 = match bits {
            FITQ_Q2K2 => 30, FITQ_Q2K3 => 36, FITQ_Q3K2 => 45, FITQ_Q3K3 => 53,
            _ => bail!("unknown FITQ Q code {bits}"),
        };
        let Some(half) = factor.filter(|v| v.is_finite() && *v > 0.0) else {
            bail!("FITQ Q tier {bits} has no positive finite package unit factor");
        };
        return Ok(f64::from(centre2) * f64::from(half));
    }
    ensure!(factor.is_none(), "unexpected Q unit factor for FITQ tier {bits}");
    Ok(match bits {
        2 => (128.0 + SYAV_ZERO_POINT) * f64::from(f32::from_bits(0x3C99_E99B)),
        3 => (128.0 + SYAV_ZERO_POINT) * f64::from(f32::from_bits(0x3CAB_35F1)),
        4 => 57.0 * f64::from(f32::from_bits(0x3D76_2ACF)),
        6 => 225.0 * f64::from(f32::from_bits(0x3C96_A4F8)),
        _ => bail!("FITQ WS A8 has no certified code bound for tier bits {bits}"),
    })
}

/// The decoder tiers an `a8` export records are ones the pinned kernel certifies: the two
/// distinct tiers of one family (split, SyAv, Q2 or Q3), in either order. The widths
/// come from the export; this only refuses what the bind cannot certify. A uniform
/// checkpoint still ships its family's pair (the other tier empty), so a duplicate or
/// single tier is a malformed export.
pub(super) fn check_tiers(bits: &[usize]) -> Result<()> {
    let mut sorted = bits.to_vec();
    sorted.sort_unstable();
    ensure!([SPLIT_TIERS, SYAV_TIERS, FITQ_Q2_TIERS, FITQ_Q3_TIERS].iter().any(|family| sorted == family),
        "FITQ WS A8 export decodes tiers {bits:?}, which the pinned FITQ WS A8 kernel cannot certify \
         (two tiers of one family: split t4/t6, SyAv t2/t3, Q2 or Q3); set EXL3_PREFILL=exact to run A16");
    Ok(())
}

/// Read the same rows as the native FC2 pointer. An empty Q tier retains a
/// 16-byte addressable pad, which contains no scales and need not be initialized.
pub(super) fn w2_rows<'a>(bits: usize, spec: &cuteafd_loader_placement::V41Exl3ResidentBuffer,
    raw: &'a [u8], rows: usize, hidden: usize) -> Result<(&'a [u8], Option<f32>)> {
    super::execution::fitq_q_unit_header(bits, spec)?;
    ensure!(raw.len() == spec.bytes, "FITQ WS A8 row-scale read differs from residency");
    if !fitq_q(bits) { return Ok((raw, None)); }
    let (header, payload) = raw.split_at(FITQ_Q_SROW_HEADER_BYTES);
    ensure!(header.chunks_exact(4).zip(&spec.initial_words).all(|(word, expected)| word == expected.to_le_bytes()),
        "FITQ Q tier {bits} device unit header differs from package codes.json");
    let bytes = rows.checked_mul(hidden).and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("FITQ Q FC2 row-scale extent overflow"))?;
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

/// Per-row, per-H128-block maxima of |x| over an F16 `[rows, hidden]` table. Only a tier's
/// FC2 table may be empty: a layer whose experts all sit in the other tier (Python skips it).
fn block_maxima(table: &[u16], hidden: usize, what: &str, empty: bool) -> Result<(usize, Vec<f32>)> {
    ensure!((empty || !table.is_empty()) && table.len() % hidden == 0,
        "FITQ WS A8 {what} element count {} is not a positive multiple of {hidden}", table.len());
    let blocks = table.chunks_exact(128).map(|block| block.iter().try_fold(0f32, |max, &bits|
        f16_magnitude(bits).map(|value| max.max(value))))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| anyhow::anyhow!("FITQ WS A8 requires finite w2 row scales and down_svh"))?;
    Ok((table.len() / hidden, blocks))
}

/// Host copies of one resident layer's FC2 scale tables, as bound to the kernel.
pub(super) struct ScaleTables<'s> {
    pub hidden: usize,
    pub bits: [usize; 2],
    pub q_factors: [Option<f32>; 2],
    /// Each tier's raw F16 `fitq_srow` FC2 table, `[fc2_experts, hidden]`.
    pub w2_srow: [&'s [u16]; 2],
    /// F16 `down_svh`, `[svh_rows, hidden]`.
    pub down_svh: &'s [u16],
    /// The resident descriptor map's words.
    pub descriptor: &'s [i32],
    /// Combined experts (`sum(tier counts)`): descriptor row 2 is `[2T, 3T)`.
    pub total_experts: usize,
    pub descriptor_bits: u32,
}

/// `B_eff = max_t(C_t * u_t * B_w2_t)`, the block-coupled FC2 weight-scale envelope
/// (`compute_fitq_w2_scale_bound` with `broadcast_svh=False` and a descriptor map).
pub(super) fn effective_w2_bound(tables: &ScaleTables<'_>) -> Result<f64> {
    let hidden = tables.hidden;
    ensure!(hidden > 0 && hidden % 128 == 0, "FITQ WS A8 hidden {hidden} is not a multiple of 128");
    check_tiers(&tables.bits)?;
    let magnitudes = [code_max_magnitude(tables.bits[0], tables.q_factors[0])?,
        code_max_magnitude(tables.bits[1], tables.q_factors[1])?];
    let units = hidden / 128;
    let (svh_rows, svh) = block_maxima(tables.down_svh, hidden, "down_svh", false)?;
    let srows = [block_maxima(tables.w2_srow[0], hidden, "tier0 w2 row scale", true)?,
        block_maxima(tables.w2_srow[1], hidden, "tier1 w2 row scale", true)?];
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
    let mut bounds = [0f32; 2];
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
    let effective = (magnitudes[0] * f64::from(bounds[0])).max(magnitudes[1] * f64::from(bounds[1]));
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
        use cuteafd_loader_io::formats::exl3_storage::fitq_q_unit_factors;
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;
        let factors = fitq_q_unit_factors("codes.json", include_bytes!("../../../../tests/fixtures/fitq_q3_codes.json"))?;
        // Layer 0 FITQp K2/K3 MC, K6 view. Each H128 block holds F16 down_proj
        // fitq_srow then svh. These blocks are identical in both snapshots.
        // Expert 24 block 8 peaks at column 125, expert 31 block 14 at 123.
        let (high, low) = include_bytes!("../../../../tests/fixtures/fitqp_fc2_h128.bin").split_at(512);
        let halves = |bytes: &[u8]| bytes.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
        let decode = |tier: usize, block: &[u8]| -> Result<_> {
            let key = FITQ_Q3_TIERS[tier];
            let spec = V41Exl3ResidentBuffer {
                name: format!("tier{tier}_w2_srow"), bytes: FITQ_Q_SROW_HEADER_BYTES + 256,
                initial_words: vec![0, 0, 0, factors[&key] as i32],
            };
            let mut raw: Vec<_> = spec.initial_words.iter().flat_map(|word| word.to_le_bytes()).collect();
            raw.extend_from_slice(&block[..256]);
            let (rows, unit) = w2_rows(key, &spec, &raw, 1, 128)?;
            Ok((halves(rows), unit))
        };
        for (blocks, expected) in [([high, low], 45.0 * f64::from(f32::from_bits(factors[&FITQ_Q3K2]))),
                                   ([low, high], 53.0 * f64::from(f32::from_bits(factors[&FITQ_Q3K3])))] {
            let (k2, unit2) = decode(0, blocks[0])?;
            let (k3, unit3) = decode(1, blocks[1])?;
            let svh = halves(&[&blocks[0][256..], &blocks[1][256..]].concat());
            let bound = effective_w2_bound(&ScaleTables {
                hidden: 128, bits: FITQ_Q3_TIERS, q_factors: [unit2, unit3],
                w2_srow: [&k2, &k3], down_svh: &svh,
                descriptor: &[0, 0, 0, 0, 0, 1 << 9], total_experts: 2, descriptor_bits: 9,
            })?;
            assert_eq!(bound, expected * 0.03033447265625);
        }
        Ok(())
    }

    #[test]
    fn q_code_bounds_use_the_resident_package_unit_and_exclude_padding() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::fitq_q_unit_factors;
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;
        for bad in [[1022, 1033], [1032, 1023], [2, 1023], [1032, 1032]] {
            assert!(check_tiers(&bad).is_err());
        }
        // Sealed #802 codes.json records. Keep independent of the reference's default units.
        for (bits, codes, centres) in [
            (FITQ_Q2_TIERS, include_bytes!("../../../../tests/fixtures/fitq_q2_codes.json").as_slice(), [30., 36.]),
            (FITQ_Q3_TIERS, include_bytes!("../../../../tests/fixtures/fitq_q3_codes.json").as_slice(), [45., 53.]),
        ] {
            check_tiers(&bits)?;
            let factors = fitq_q_unit_factors("codes.json", codes)?;
            for (tier, key) in bits.into_iter().enumerate() {
                let factor = f32::from_bits(factors[&key]);
                let spec = V41Exl3ResidentBuffer { name: format!("tier{tier}_w2_srow"), bytes: 32,
                    initial_words: vec![0, 0, 0, factors[&key] as i32] };
                let mut raw: Vec<_> = spec.initial_words.iter().flat_map(|word| word.to_le_bytes()).collect();
                raw.resize(32, 0xff); // A NaN if the unused addressable pad is read as F16.
                let (empty, unit) = w2_rows(key, &spec, &raw, 0, 128)?;
                assert!(empty.is_empty());
                assert_eq!(unit, Some(factor));
                let expected = centres[tier] * f64::from(factor);
                assert_eq!(code_max_magnitude(key, unit)?, expected);
                // Layer 0 FC2 maxima from all 256 experts of FITQQ2-K{2,3} and
                // FITQp-K{2,3} (expert 15, H128 block 2 in each snapshot).
                let (peak, shift) = match key {
                    FITQ_Q2K2 => (0.032806396484375, 11),
                    FITQ_Q2K3 => (0.032806396484375, 10),
                    _ => (0.032867431640625, 10),
                };
                for (width, acc, result) in [(512, 32, shift), (256, 32, shift + 1),
                    (512, 64, shift + 32), (256, 64, shift + 33)] {
                    assert_eq!(accum_shift(width, 8, acc, expected * peak)?, result);
                    let doubled = code_max_magnitude(key, Some(factor * 2.0))?;
                    assert_eq!(accum_shift(width, 8, acc, doubled * peak)?, result - 1);
                }
                for invalid in [None, Some(0.0), Some(-factor), Some(f32::INFINITY), Some(f32::NAN)] {
                    assert!(code_max_magnitude(key, invalid).is_err());
                }
                assert!(w2_rows(key, &spec, &raw, 1, 128).is_err());
                assert!(w2_rows(key, &spec, &raw[..15], 0, 128).is_err());
                raw[12] ^= 1;
                assert!(w2_rows(key, &spec, &raw, 0, 128).is_err());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires installed plain FITQp K2 and K3 and PerExpertGU K2 snapshots"]
    fn installed_fitqp_scales_bound_fc2_and_refuse_per_expert_gu() -> Result<()> {
        use cuteafd_loader_placement::{V41Exl3Layer, plan::checkpoint::{CheckpointView, CoreView}};
        let halves = |bytes: &[u8]| bytes.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
        for (var, active) in [("FITQP_K2", 0), ("FITQP_K3", 1), ("FITQP_PER_EXPERT_GU", 0)] {
            let path = std::path::PathBuf::from(std::env::var(var)?);
            let view = CheckpointView::select(&path, CoreView::K6Compact)?;
            let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
            let layout = catalog.exl3().unwrap().residency(V41Exl3Layer::Backbone(0), 1, 0)?;
            assert_eq!(layout.tiers, FITQ_Q3_TIERS);
            let hidden = 2048;
            // Stage only the real rotation and scale operands at their declared offsets.
            let stage = |name: &str| -> Result<Vec<u8>> {
                let index = layout.buffers.iter().position(|b| b.name == name).unwrap();
                let spec = &layout.buffers[index];
                let mut bytes: Vec<_> = spec.initial_words.iter().flat_map(|word| word.to_le_bytes()).collect();
                bytes.resize(spec.bytes, 0xff);
                for load in &layout.loads {
                    for &(buffer, offset) in &load.destinations {
                        if buffer == index {
                            assert_eq!(catalog.read_exl3_tensor_into(&load.tensor, 1, 0,
                                &mut bytes[offset..offset + load.bytes], &mut [])?, load.bytes);
                        }
                    }
                }
                Ok(bytes)
            };
            let rotation = shared_suh(&halves(&stage("gate_suh")?), &halves(&stage("up_suh")?), hidden);
            if var == "FITQP_PER_EXPERT_GU" {
                let err = rotation.unwrap_err();
                assert!(err.to_string().contains("PerExpertGU"), "{err}");
                eprintln!("{var}: {err}");
                continue;
            }
            rotation?;
            let mut rows = [Vec::new(), Vec::new()];
            let mut q_factors = [None; 2];
            for (tier, &key) in layout.tiers.iter().enumerate() {
                let name = format!("tier{tier}_w2_srow");
                let spec = layout.buffers.iter().find(|b| b.name == name).unwrap();
                let raw = stage(&name)?;
                let (payload, factor) = w2_rows(key, spec, &raw, layout.projection_counts[tier][2], hidden)?;
                rows[tier] = halves(payload);
                q_factors[tier] = factor;
            }
            let svh = halves(&stage("down_svh")?);
            let descriptor = &layout.buffers.iter().find(|b| b.name == "descriptor_map").unwrap().initial_words;
            let bound = effective_w2_bound(&ScaleTables { hidden, bits: FITQ_Q3_TIERS, q_factors,
                w2_srow: [&rows[0], &rows[1]], down_svh: &svh, descriptor,
                total_experts: layout.experts * 2, descriptor_bits: 9 })?;
            // Uniform K2/K3 snapshots bind FC2 rows in expert order. Independently
            // check the block maximum against the first copy of each down rotation.
            assert!(rows[1 - active].is_empty());
            assert_eq!(rows[active].len(), hidden * layout.experts);
            let peak = |x: &[u16]| x.iter().map(|&v| f16_magnitude(v).unwrap()).fold(0f32, f32::max);
            let scale = rows[active].chunks_exact(128).zip(svh.chunks_exact(128))
                .map(|(w, v)| peak(w) * peak(v)).fold(0f32, f32::max);
            assert_eq!(bound, f64::from(scale) * [45., 53.][active] * f64::from(q_factors[active].unwrap()));
            assert!(bound > 0.);
            eprintln!("{var} half_units={q_factors:?} B_eff={bound} shift32={} shift64={}",
                accum_shift(512, 8, 32, bound)?, accum_shift(512, 8, 64, bound)?);
        }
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
        for spec in ["(1022, False, 2, 0, 30)", "(1023, False, 3, 6, 36)",
            "(1032, True, 2, 0, 45)", "(1033, True, 3, 8, 53)"] {
            assert!(FITQ.contains(spec), "{spec}");
        }
        assert!(MIXED.contains("float(FITQ_Q_SPECS[code][4]) * fitq_q_unit_factor(unit)"));
        assert!(FITQ.contains("FITQ_CENTRE2 = {FITQ_T4: 57, FITQ_T6: 225}"));
        assert!(FITQ.contains("FITQ_OUTPUT_UNIT_BITS = {FITQ_T4: 0x3D762ACF, FITQ_T6: 0x3C96A4F8"));
        // SyAv t2/t3 (#629): output units, zero point, code bound and the one-family rule.
        assert!(FITQ.contains("FITQ_T2: 0x3C99E99B") && FITQ.contains("FITQ_T3: 0x3CAB35F1"));
        for needle in ["FITQ_WS_A8_SYAV_ZERO_POINT = 421.0 / 256.0", "FITQ_WS_A8_SYAV_BITS = (2, 3)",
            "bits: (128.0 + FITQ_WS_A8_SYAV_ZERO_POINT) * float(FITQ_WS_A8_OUTPUT_UNIT[bits])\n    for bits in FITQ_WS_A8_SYAV_BITS",
            "if not ({t0_b, t1_b} <= {4, 6} or syav_tiers):"] {
            assert!(PINNED.contains(needle), "pinned fitq_ws_a8.py lacks {needle:?}");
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
        let mut srow0 = vec![f16(0.5); 2 * hidden];
        let mut srow1 = vec![f16(0.25); 2 * hidden];
        srow1[hidden + 200] = f16(-8.0);
        srow0[3] = f16(1.0);
        let mut svh = vec![f16(1.0); 4 * hidden];
        for value in &mut svh[3 * hidden + 128..4 * hidden] { *value = f16(0.125); }
        // Row 2 = FC2 descriptors: tier << 9 | local; -1 is an absent route.
        let mut descriptor = vec![0i32; 3 * 4];
        descriptor[8..12].copy_from_slice(&[0, 1, 1 << 9, (1 << 9) | 1]);
        let bound = |srow0: &[u16], descriptor: &[i32]| effective_w2_bound(&ScaleTables { hidden, q_factors: [None; 2], bits: [4, 6],
            w2_srow: [srow0, &srow1], down_svh: &svh, descriptor, total_experts: 4, descriptor_bits: 9 });
        let c4 = 57.0 * f64::from(f32::from_bits(0x3D76_2ACF));
        let c6 = 225.0 * f64::from(f32::from_bits(0x3C96_A4F8));
        // tier1's -8.0 outlier meets svh 0.125 (1.0); tier0's 1.0 meets svh 1.0.
        assert_eq!(bound(&srow0, &descriptor).unwrap(), (c4 * 1.0).max(c6 * 1.0));
        // Excluding tier0's local 0 drops its 1.0 outlier.
        descriptor[8] = -1;
        assert_eq!(bound(&srow0, &descriptor).unwrap(), (c4 * 0.5).max(c6 * 1.0));
        let mut nan = srow0.clone();
        nan[0] = 0x7e00;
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

    /// A k23 (SyAv t2/t3, #629) export certifies like a k46 one, with SyAv's code bound;
    /// tiers without a bound or mixing families are refused before any bind.
    #[test]
    fn syav_and_split_tiers_certify_and_mixed_or_unknown_tiers_refuse() {
        for tiers in [[2, 3], [3, 2], [4, 6], [6, 4]] {
            check_tiers(&tiers).unwrap();
        }
        // Duplicate tiers (review #2292), single, mixed-family, unknown and extra tiers.
        for tiers in [&[2, 2][..], &[3, 3], &[4, 4], &[6, 6], &[2, 4], &[3, 6], &[2], &[4], &[2, 3, 4],
            &[4, 6, 6], &[], &[4, 5], &[3, 8], &[25, 3]] {
            let error = check_tiers(tiers).unwrap_err().to_string();
            assert!(error.contains(&format!("{tiers:?}")) && error.contains("EXL3_PREFILL=exact"), "{error}");
        }
        let hidden = 128;
        let srow = vec![f16(0.5); hidden];
        let svh = vec![f16(1.0); 2 * hidden];
        let descriptor = [0, 0, 0, 0, 0, 1 << 9];
        let bound = |bits| effective_w2_bound(&ScaleTables { hidden, bits, q_factors: [None; 2], w2_srow: [&srow, &srow], down_svh: &svh,
            descriptor: &descriptor, total_experts: 2, descriptor_bits: 9 });
        let syav = |unit: u32| (128.0 + 421.0 / 256.0) * f64::from(f32::from_bits(unit));
        assert_eq!(bound([2, 3]).unwrap(), 0.5 * syav(0x3C99_E99B).max(syav(0x3CAB_35F1)));
        assert_eq!(bound([4, 6]).unwrap(), 0.5 * (57.0 * f64::from(f32::from_bits(0x3D76_2ACF)))
            .max(225.0 * f64::from(f32::from_bits(0x3C96_A4F8))));
        assert!(bound([5, 6]).is_err());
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
}
