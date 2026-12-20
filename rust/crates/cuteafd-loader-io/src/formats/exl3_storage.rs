//! EXL3 storage maps, read from the checkpoint itself.
//!
//! exllamav3 stores a quantized linear `M` (`K` inputs, `N` outputs) as
//! `M.trellis` (I16 `[K/16, N/16, 16 * bits]`; half-rate K=2.5 for FITQ q3k2p5 or MUL1: `[K/16, N/16, 40]`), the unpacked input/output
//! sign-and-scale vectors `M.suh` (F16 `[K]`) and `M.svh` (F16 `[N]`; FITQ formats 2 and 3 store them as
//! `[K/R, R]` and `[N/R, R]`, `R` the width of the Hadamard blocks of that side, and its storage
//! record repeats both as `rotation: {"input": R, "output": R}`, see [`check_fitq_format`]; CuteAFD runs
//! `R = 128` on both sides and refuses any other width), and a
//! codebook marker whose presence selects the codebook: `M.mcg` (MCG; exllamav3
//! writes I32 `[]`, other exporters I32 `[1]`), `M.mul1` (MUL1), or none
//! (3INST). Releases before `suh`/`svh` stored packed sign bitfields `M.su` /
//! `M.sv` (I16). The marker's four bytes hold the codebook multiplier
//! (MCG 0xCBAC1FED), which exllamav3 has locked and no longer reads.
//!
//! `config.json` `quantization_config` carries only `quant_method`, `version`,
//! `bits` (the checkpoint-wide average), `head_bits`, `codebook`, `out_scales`
//! and `calibration`. For sharded checkpoints, `model.safetensors.index.json`
//! (`weight_map`) is the authoritative tensor inventory and visible shard
//! headers must agree with it without adding unindexed tensors; single-file
//! checkpoints without an index take their inventory from the sole
//! `model.safetensors` header. A storage map (`tensor_storage`) lists every
//! module's stored tensors with `quant_format`, `bits_per_weight` (the
//! trellis's last dimension / 16) and the marker multiplier: GPTQModel writes
//! one to `quantize_config.json` (`{shape, torch_dtype}` entries), exllamav3's
//! `create_quantization_config_json` to `quantization_config.json`
//! (`{dtype: "torch.*", n_bytes, shape}`). Tensor dtypes, shapes and widths
//! come from the validated safetensors headers, and any storage map that is
//! present must agree with that derivation. The multiplier payload is checked
//! where the payload is read (`V41Exl3Residency::read_into`).
use crate::SafetensorsTensorMetadata;
use cuteafd_core::DType;
use serde_json::Value;
use std::collections::BTreeMap;

pub mod fitq_package;

/// Marker multipliers implemented by the native trellis decoders.
pub const EXL3_MCG_MULTIPLIER: u64 = 0xcbac_1fed;
pub const EXL3_MUL1_MULTIPLIER: u64 = 0x83dc_d12d;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Exl3Codebook {
    Mcg, Mul1,
    /// FITQ packages carry the same marker and code ids at both row-scale widths.
    Fitq,
    FitqF32,
}
impl Exl3Codebook {
    /// Every codebook marker suffix; a module carries at most one.
    pub const MARKERS: [&'static str; 3] = ["mcg", "mul1", "fitq"];
    pub fn marker(self) -> &'static str { match self { Self::Mcg => "mcg", Self::Mul1 => "mul1", Self::Fitq | Self::FitqF32 => "fitq" } }
    pub fn from_marker(marker: &str) -> Option<Self> {
        match marker {
            "mcg" => Some(Self::Mcg),
            "mul1" => Some(Self::Mul1),
            "fitq" => Some(Self::Fitq),
            _ => None,
        }
    }
    /// The marker multiplier. FITQ has none (its marker holds the bit width,
    /// see [`Self::marker_value`]); zero never equals a FITQ marker payload.
    pub fn multiplier(self) -> u32 {
        match self { Self::Mcg => EXL3_MCG_MULTIPLIER as u32, Self::Mul1 => EXL3_MUL1_MULTIPLIER as u32, Self::Fitq | Self::FitqF32 => 0 }
    }
    /// The four marker bytes a `bits`-wide module of this codebook stores: FITQ's is the
    /// code id.
    pub fn marker_value(self, bits: usize) -> u32 {
        match self { Self::Fitq | Self::FitqF32 => bits as u32, _ => self.multiplier() }
    }
    /// The native trellis kernel codebook id of a `bits`-wide module. FITQ's
    /// code follows from the marker. No export carries the bare FITQ name.
    pub fn native_name(self, bits: usize) -> &'static str {
        match (self.marker_book(), bits) {
            (Self::Fitq, FITQ_FQ2) => "fitq_fq2",
            (Self::Fitq, FITQ_FQ3) => "fitq_fq3",
            (Self::Fitq, FITQ_Q3K2P5) => "fitq_q3k2p5",
            (Self::Fitq, FITQ_Q2K3P5) => "fitq_q2k3p5",
            (Self::Fitq, FITQ_Q3K4P5) => "fitq_q3k4p5",
            (Self::Fitq, FITQ_Q3K5) => "fitq_q3k5",
            (Self::Fitq, FITQ_Q3K5P5) => "fitq_q3k5p5",
            (Self::Fitq, 4) => "fitq_t4",
            (Self::Fitq, 8) => "fitq_plain8",
            (Self::Fitq, FITQ_Q4K6) => "fitq_q4k6",
            (Self::Fitq, FITQ_FQ0P5) => "fitq_fq0p5",
            (Self::Fitq, FITQ_FQ0P75) => "fitq_fq0p75",
            (Self::Fitq, FITQ_FQ1) => "fitq_fq1",
            (Self::Fitq, FITQ_FQ1P25) => "fitq_fq1p25",
            (Self::Fitq, FITQ_FQ1P5) => "fitq_fq1p5",
            (Self::Fitq, FITQ_FQ1P75) => "fitq_fq1p75",
            _ => self.marker(),
        }
    }
    pub fn is_fitq(self) -> bool { matches!(self, Self::Fitq | Self::FitqF32) }

    pub fn supports_routed_code(self, bits: usize) -> bool {
        if self.is_fitq() { return fitq_routed_code(bits); }
        (2..=6).contains(&bits) || (self == Self::Mul1 && bits == EXL3_K2P5)
    }

    /// For comparisons with marker-only declarations. Never erase the width at dispatch.
    pub fn marker_book(self) -> Self { if self.is_fitq() { Self::Fitq } else { self } }

    pub fn fitq_export(width: Option<u64>) -> anyhow::Result<Self> {
        match width {
            None | Some(2) => Ok(Self::Fitq),
            Some(4) => Ok(Self::FitqF32),
            Some(other) => anyhow::bail!("unsupported FITQ export fitq_srow_bytes={other}"),
        }
    }

    /// Bytes of the per-output FITQ row scale (`fitq_srow`) that follow
    /// the native tile payload of `outputs` output features; zero otherwise.
    pub fn row_scale_bytes(self, outputs: usize) -> usize {
        match self { Self::Fitq => 2 * outputs, Self::FitqF32 => 4 * outputs, _ => 0 }
    }
    pub fn package_suffix(self) -> &'static str { match self { Self::Mcg => "", Self::Mul1 => "-mul1", Self::Fitq | Self::FitqF32 => "-fitq" } }
    pub fn package_name(self, family: &str, tiers: &[usize]) -> String {
        format!("exl3-{family}-k{}{}", tier_tag(tiers), self.package_suffix())
    }
    pub fn check_aot_manifest(self, manifest: &Value) -> anyhow::Result<()> {
        let actual = match manifest.get("codebook") {
            None => Self::Mcg,
            Some(Value::String(s)) if s == "mul1" => Self::Mul1,
            Some(Value::String(s)) if s == "fitq" => Self::fitq_export(manifest.get("fitq_srow_bytes")
                .map(|v| v.as_u64().ok_or_else(|| anyhow::anyhow!("invalid fitq_srow_bytes {v}"))).transpose()?)?,
            Some(other) => anyhow::bail!("invalid EXL3 AOT manifest codebook {other}"),
        };
        anyhow::ensure!(
            actual == self,
            "EXL3 AOT manifest codebook ({actual:?}) differs from checkpoint ({self:?})"
        );
        Ok(())
    }
    pub fn missing_package_detail(
        self,
        family: &str,
        tiers: &[usize],
        layout: &str,
        exl3_roots: &[std::path::PathBuf],
    ) -> String {
        let stem = self.package_name(family, tiers);
        if self.is_fitq() {
            return format!(
                "EXL3 FITQ routed-expert programs are not exported ({stem}/{layout} missing; \
                 refusing fallback to MCG or MUL1; export and install {stem} with --codebook fitq)"
            );
        }
        if self == Self::Mul1 {
            let mcg_stem = Self::Mcg.package_name(family, tiers);
            let mcg_installed = exl3_roots.iter().any(|root| root.join(&mcg_stem).exists());
            if mcg_installed {
                return format!(
                    "EXL3 MUL1 routed-expert programs are not exported ({stem}/{layout} missing; \
                     only MCG package {mcg_stem} is installed — refusing fallback to MCG; \
                     export and install {stem} with --codebook mul1)"
                );
            }
            return format!(
                "EXL3 MUL1 routed-expert programs are not exported ({stem}/{layout} missing; \
                 export and install {stem} with --codebook mul1)"
            );
        }
        format!("missing {stem}/{layout} package")
    }
}

/// The routed-expert decoder tiers of FITQ's K4 package (t4, q4k6): one package
/// decodes both widths.
pub const FITQ_SPLIT_TIERS: [usize; 2] = [4, FITQ_Q4K6];
/// Width key for 2.5-bpw half-rate trellis tiles (`w = 40` int16 = 80 bytes/tile),
/// 10 x its 2.5 bits per weight (integer codes keep key = K <= 8, so keys never collide).
/// Byte sizes come from [`trellis_width`] / [`tile_bytes`], never `key / 8`.
pub const EXL3_K2P5: usize = 25;
/// The routed-expert decoder tiers of an ExLlamaV3 half-rate MUL1 K=2.5 checkpoint
/// (`exl3-<family>-k2p53-mul1`): K=2.5 (key 25) then K=3, ordered by effective rate.
pub const MUL1_K2P5_TIERS: [usize; 2] = [EXL3_K2P5, 3];
pub const FITQ_FQ2: usize = 2020;
pub const FITQ_FQ3: usize = 2030;
pub const FITQ_FQ_TIERS: [usize; 2] = [FITQ_FQ2, FITQ_FQ3];
pub const FITQ_Q3K2P5: usize = 10325;
/// Split 3.5-bit tiles have a fixed unit. No codes.json entry.
pub const FITQ_Q2K3P5: usize = 10235;
pub const FITQ_Q3K4P5: usize = 10345;
pub const FITQ_Q3K5: usize = 1035;
pub const FITQ_Q3K5P5: usize = 10355;
/// FITQ stream codes always carry explicit rotations.
pub(super) const FITQ_STREAMS: [usize; 7] =
    [FITQ_FQ2, FITQ_FQ3, FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5];
/// The 96-int16 tile code uses a constant unit in the kernel.
pub const FITQ_Q4K6: usize = 1046;
/// FITQ 2.0 codes below 2 bits (#1051/#1052): marker `20000 + 100K`, `16 K` int16 per tile,
/// planar coarse rings and the Q row-scale header like the half-step codes.
pub const FITQ_FQ0P5: usize = super::fitq2::FITQ2_FQ0P5_MARKER as usize;
pub const FITQ_FQ0P75: usize = super::fitq2::FITQ2_FQ0P75_MARKER as usize;
pub const FITQ_FQ1: usize = super::fitq2::FITQ2_FQ1_MARKER as usize;
pub const FITQ_FQ1P25: usize = super::fitq2::FITQ2_FQ1P25_MARKER as usize;
pub const FITQ_FQ1P5: usize = super::fitq2::FITQ2_FQ1P5_MARKER as usize;
pub const FITQ_FQ1P75: usize = super::fitq2::FITQ2_FQ1P75_MARKER as usize;
pub const FITQ_LOW_CODES: [usize; 6] =
    [FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75];

/// Whether `bits` is one of the six FITQ 2.0 codes below 2 bits.
pub const fn fitq_low_code(bits: usize) -> bool {
    matches!(bits, FITQ_FQ0P5 | FITQ_FQ0P75 | FITQ_FQ1 | FITQ_FQ1P25 | FITQ_FQ1P5 | FITQ_FQ1P75)
}
/// Mixed half-step FITQp pair (2.5 + 3.5 = 2.75 bpw effective, e.g. NemoChonk Flash FITQp-K2.75-MC).
pub const FITQ_Q3K2P5_Q2K3P5_TIERS: [usize; 2] = [FITQ_Q3K2P5, FITQ_Q2K3P5];

/// Whether a FITQ routed decoder tier set is eligible for Spark A8 prefill:
/// only shipped A8 pairs (`[4, FITQ_Q4K6]` and `[FITQ_FQ2, FITQ_FQ3]`) qualify;
/// half-step FITQ pairs including `2.5+3.5` (`[FITQ_Q3K2P5, FITQ_Q2K3P5]`) run Spark A16 under
/// `auto` and refuse forced `EXL3_PREFILL=int8`.
pub fn fitq_supports_spark_a8(tiers: &[usize]) -> bool {
    !tiers.is_empty()
        && [FITQ_SPLIT_TIERS, FITQ_FQ_TIERS]
            .into_iter()
            .any(|shipped| tiers.iter().all(|b| shipped.contains(b)))
}

/// Width keys distinct from a numeric bpw or shared across codebooks.
pub const fn fitq_shares_width(bits: usize) -> bool {
    matches!(bits, FITQ_FQ2 | FITQ_FQ3 | FITQ_Q4K6 | FITQ_Q3K2P5)
}

pub fn fitq_declared_key(code: &str) -> Option<usize> {
    match code {
        "fitq_fq2" => Some(FITQ_FQ2),
        "fitq_fq3" => Some(FITQ_FQ3),
        "fitq_q4k6" => Some(FITQ_Q4K6),
        "fitq_q3k2p5" => Some(FITQ_Q3K2P5),
        _ => None,
    }
}
/// Bytes of the header in front of a FITQ Q tier's row-scale table (SparkInfer
/// `fitq_q_bound_row_scales`): its last word holds the code's `fp32(unit) / 2`, which the routed
/// kernels read 4 bytes before the table's first row. Other codes bind their table as is.
pub const FITQ_Q_SROW_HEADER_BYTES: usize = 16;

pub const fn fitq_routed_code(bits: usize) -> bool {
    matches!(bits, 4 | FITQ_Q4K6) || fitq_fixed_factor(bits).is_some()
}

/// Fixed MC stream codes carry no unit on disk. The routed kernels consume
/// fp32(unit) / 2 at byte -4.
/// Unit words are the encoder's StreamCode values in exl3_lib/fitq.py.
pub const fn fitq_fixed_factor(bits: usize) -> Option<u32> {
    let unit = match bits {
        FITQ_FQ2 => 0x3e00_4030,
        FITQ_FQ3 => 0x3e18_a01c,
        FITQ_Q3K2P5 => 0x3e05_617a,
        FITQ_Q2K3P5 => 0x3e14_f4b8,
        FITQ_Q3K4P5 => 0x3dfc_e181,
        FITQ_Q3K5 => 0x3d07_3d59,
        // Codes below 2 bits (#1052): SparkInfer `fitq_q_default_unit`.
        FITQ_FQ0P5 => 0x3f40_bff2,
        FITQ_FQ0P75 => 0x3fa4_3882,
        FITQ_FQ1 => 0x3e56_958a,
        FITQ_FQ1P25 => 0x3e18_ad25,
        FITQ_FQ1P5 => 0x3e19_eed5,
        FITQ_FQ1P75 => 0x3e24_ed9b,
        _ => return None,
    };
    Some((f32::from_bits(unit) * 0.5).to_bits())
}

/// Physical prefix for a routed tier. This never contributes to stored bytes.
pub const fn fitq_srow_header_bytes(bits: usize) -> usize {
    if fitq_fixed_factor(bits).is_some() { FITQ_Q_SROW_HEADER_BYTES } else { 0 }
}

/// The int16 values per 16x16 trellis tile of a `bits`-keyed module (the trellis's last
/// dimension, 16 times the effective bits per weight).
pub const fn trellis_width(bits: usize) -> usize {
    match bits {
        FITQ_FQ2 => 32,
        FITQ_FQ3 => 48,
        EXL3_K2P5 | FITQ_Q3K2P5 => 40,
        FITQ_Q2K3P5 => 56,
        FITQ_Q3K4P5 => 72,
        FITQ_Q3K5 => 80,
        FITQ_Q3K5P5 => 88,
        // 16 x K for marker 20000 + 100K: 8, 12, 16, 20, 24, 28 (16 to 56 bytes a tile).
        _ if fitq_low_code(bits) => 16 * (bits - 20_000) / 100,
        _ if fitq_shares_width(bits) => 16 * (bits % 10),
        _ => 16 * bits,
    }
}

/// The stored bytes of one 16x16 trellis tile of a `bits`-keyed module.
pub const fn tile_bytes(bits: usize) -> usize { 2 * trellis_width(bits) }

/// The trellis bytes of a `k` x `n` (multiples of 16) `bits`-keyed module.
pub const fn trellis_bytes(k: usize, n: usize, bits: usize) -> usize {
    (k / 16) * (n / 16) * tile_bytes(bits)
}

/// Dense AOT program selector. Fractional Q3 streams (including q3k5)
/// use their marker id. K4, q4k6, plain8 and integer EXL3 use their rate.
/// Compute storage from tile_bytes, never from this selector.
pub const fn core_width(bits: usize) -> usize {
    match bits {
        FITQ_Q3K4P5 | FITQ_Q3K5 | FITQ_Q3K5P5 => bits,
        FITQ_Q4K6 => 6,
        EXL3_K2P5 | FITQ_FQ2 | FITQ_FQ3 | FITQ_Q3K2P5 | FITQ_Q2K3P5 => 0,
        _ => bits,
    }
}

pub const fn fitq_dense_code(bits: usize) -> bool {
    matches!(bits, 4 | FITQ_Q3K4P5 | FITQ_Q3K5 | FITQ_Q3K5P5 | FITQ_Q4K6 | 8)
}

pub const fn dense_program_width(bits: usize) -> bool {
    matches!(bits, 3 | 4 | 5 | 6 | 8 | FITQ_Q3K4P5 | FITQ_Q3K5 | FITQ_Q3K5P5)
}

/// A width key's bits per weight as written to JSON (`bits_per_weight`, base `bits`):
/// fractional widths retain their half bit.
pub fn bits_per_weight(bits: usize) -> f64 {
    trellis_width(bits) as f64 / 16.0
}

/// A width key as a package and label tag: `2p5` for half-rate K=2.5, `fq2` for FITQ marker 2020,
/// `q4k6` for the second 6-bit code, the integer otherwise.
pub fn bits_tag(bits: usize) -> String {
    if FITQ_STREAMS.contains(&bits) || fitq_low_code(bits) {
        Exl3Codebook::Fitq.native_name(bits).trim_start_matches("fitq_").into()
    }
    else if bits == EXL3_K2P5 { "2p5".into() }
    else if fitq_shares_width(bits) { format!("q{}k{}", bits / 10 % 10, bits % 10) }
    else { bits.to_string() }
}

/// Whether a JSON `bits_per_weight` (or base `bits`) declares the width key `bits`: the
/// numeric rate, independent of the code id.
pub fn declares_bits(value: &Value, bits: usize) -> bool {
    if FITQ_STREAMS.contains(&bits) || fitq_low_code(bits) || bits == EXL3_K2P5 {
        value.as_f64() == Some(bits_per_weight(bits))
    }
    else if fitq_shares_width(bits) { value.as_u64() == Some((bits % 10) as u64) }
    else { value.as_u64() == Some(bits as u64) }
}

/// Package tags concatenate width labels in kernel tier order.
pub fn tier_tag(tiers: &[usize]) -> String {
    tiers.iter().map(|&bits| bits_tag(bits)).collect()
}

/// Tensor suffixes that belong to an EXL3 module (`bias` aside).
pub const EXL3_SUFFIXES: [&str; 9] = ["trellis", "suh", "svh", "mcg", "mul1", "fitq", "fitq_srow", "su", "sv"];

/// Reject FITQ in families without an explicit FITQ routed-expert path.
pub fn refuse_routed_fitq(family: &str, codebook: Option<Exl3Codebook>) -> anyhow::Result<Option<Exl3Codebook>> {
    anyhow::ensure!(!codebook.is_some_and(Exl3Codebook::is_fitq),
        "unsupported {family} routed EXL3 FITQ codebook");
    Ok(codebook)
}

/// Where a checkpoint's EXL3 storage map came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Exl3StorageSource {
    /// GPTQModel's `quantize_config.json`, checked against the headers.
    GptqModel,
    /// exllamav3's `quantization_config.json`, checked against the headers.
    Exllamav3,
    /// No storage map: derived from `config.json` and the headers alone.
    Headers,
}

impl Exl3StorageSource {
    pub fn describe(self) -> &'static str {
        match self {
            Self::GptqModel => "quantize_config.json (GPTQModel), agrees with the tensor headers",
            Self::Exllamav3 => "quantization_config.json (exllamav3), agrees with the tensor headers",
            Self::Headers => "derived from config.json and the tensor headers (standard exllamav3, no storage map)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3StoredTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// One EXL3 module as stored: marker-selected codebook, unpacked rotations.
/// A FITQ module also stores `fitq_srow`, its per-output rotated-basis scale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Module {
    pub codebook: Exl3Codebook,
    pub bits: usize,
    pub input_features: usize,
    pub output_features: usize,
    /// `trellis`, `suh`, `svh` and the selected codebook marker, by suffix.
    pub tensors: BTreeMap<String, Exl3StoredTensor>,
}

/// The width of the Hadamard blocks every rotation uses: the layout implies it (MCG, MUL1), and a FITQ
/// sign record must state it (CuteAFD runs no other width).
pub const ROTATION_BLOCK: usize = 128;

/// The quantization metadata's FITQ format key. Every FITQ package declares it (FITQ format 1.0, without
/// the key and with flat sign records, is retired: #874).
pub const FITQ_FORMAT_KEY: &str = "fitq_format";
/// Explicit rotations with F16 scales (2) or F32 scales (3).
pub const FITQ_FORMAT_ROTATION: u64 = 2;
pub const FITQ_FORMAT_F32: u64 = 3;

pub fn stated_fitq_format(value: &Value) -> bool {
    matches!(value.as_u64(), Some(FITQ_FORMAT_ROTATION | FITQ_FORMAT_F32))
}

/// Checks every FITQ module of `modules` against the format its package declares in `metadata`.
/// Formats 2 and 3 state the widths of every matrix in the sign shapes, which the storage records repeat
/// (`check_entry_rotation`). A FITQ package without [`FITQ_FORMAT_KEY`] (format 1.0, retired) or naming
/// another format is refused.
pub fn check_fitq_format<'a>(metadata: &Value, modules: impl IntoIterator<Item = (&'a String, &'a Exl3Module)>)
    -> Result<(), String> {
    let f32_rows = metadata[FITQ_FORMAT_KEY] == FITQ_FORMAT_F32;
    let stated = match metadata.get(FITQ_FORMAT_KEY) {
        None => false,
        Some(value) if stated_fitq_format(value) => true,
        Some(value) => return Err(format!("{FITQ_FORMAT_KEY} {value} is not a format this build reads \
            (2: F16 rows, 3: F32 rows, both with stated rotations)")),
    };
    let mut book = None;
    for (name, module) in modules.into_iter().filter(|(_, module)| module.codebook.is_fitq()) {
        if *book.get_or_insert(module.codebook) != module.codebook {
            return Err(format!("{name}: mixed FITQ fitq_srow dtypes in one package"));
        }
        if !stated {
            return Err(format!("{name}: the package declares no {FITQ_FORMAT_KEY}; FITQ format 1.0 is retired \
                (this build reads 2 or 3)"));
        }
        if (module.codebook == Exl3Codebook::FitqF32) != f32_rows {
            let expected = if f32_rows { "F32" } else { "F16" };
            return Err(format!("{name}: {FITQ_FORMAT_KEY} requires {expected} fitq_srow"));
        }
    }
    Ok(())
}

/// The rotation block width of a FITQ sign record of `features` signs: the `R` of `[features / R, R]`, a
/// power of two. Flat FITQ signs were format 1.0 (retired).
fn stated_rotation(shape: &[usize], features: usize) -> Result<usize, String> {
    match *shape {
        [blocks, width] if width.is_power_of_two() && blocks > 0 && blocks.checked_mul(width) == Some(features) => Ok(width),
        _ => Err(format!("FITQ signs of shape {shape:?} (expected [{features} / R, R] with R a power of two; \
            flat FITQ signs are format 1.0, which is retired)")),
    }
}

impl Exl3Module {
    /// Whether both sign records state a rotation width by their shape (FITQ formats 2 and 3), which
    /// `exl3_module` checked is 128 on both sides.
    fn states_rotation(&self) -> bool {
        ["suh", "svh"].iter().all(|suffix| self.tensors.get(*suffix).is_some_and(|t| t.shape.len() == 2))
    }
}

/// EXL3 modules by name (the tensor names without their suffix).
pub type Exl3StorageMap = BTreeMap<String, Exl3Module>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Exl3StorageError {
    /// A tensor whose header no EXL3 reader accepts.
    #[error("{tensor}: {reason}")]
    Malformed { tensor: String, reason: String },
    /// A well-formed exllamav3 variant this build has no kernels for.
    #[error("{tensor}: {variant} (expected MCG/MUL1 with unpacked suh/svh)")]
    Unsupported { tensor: String, variant: String },
    /// `config.json` declares a contract this build does not run.
    #[error("config.json quantization_config.{key}={value}: {reason}")]
    Config { key: String, value: String, reason: String },
    /// A storage map entry that cannot be read.
    #[error("{file}: {module}: {reason}")]
    Map { file: String, module: String, reason: String },
    /// A storage map that disagrees with the checkpoint's headers.
    #[error("{file} disagrees with the safetensors headers at {module}: {detail}")]
    Mismatch { file: String, module: String, detail: String },
}

/// Whether `shape` is an MCG marker shape: exllamav3 writes a scalar, other
/// exporters a one-element vector. Both hold the same four bytes.
pub fn mcg_marker_shape(shape: &[usize]) -> bool {
    shape.is_empty() || shape == [1]
}

fn dtype_label(dtype: &DType) -> String {
    format!("{dtype:?}").to_ascii_lowercase()
}

/// Validates one module's members (`member(suffix)`, plus the full suffix
/// list) against the EXL3 storage contract.
pub fn exl3_module<'a>(
    stem: &str,
    suffixes: &[&str],
    member: impl Fn(&str) -> Option<&'a SafetensorsTensorMetadata>,
) -> Result<Exl3Module, Exl3StorageError> {
    let name = |suffix: &str| format!("{stem}.{suffix}");
    let malformed = |suffix: &str, reason: String| Exl3StorageError::Malformed { tensor: name(suffix), reason };
    let unsupported = |suffix: &str, variant: &str| Exl3StorageError::Unsupported {
        tensor: name(suffix),
        variant: variant.to_owned(),
    };
    let mut markers = Exl3Codebook::MARKERS.into_iter().filter(|m| member(m).is_some());
    let codebook = match (markers.next(), markers.next()) {
        (Some(marker), None) => Exl3Codebook::from_marker(marker).expect("listed marker"),
        (Some(_), Some(second)) => return Err(malformed(second, "multiple EXL3 codebook markers".into())),
        (None, _) => Exl3Codebook::Mcg, // Missing marker gets a named 3INST error below.
    };
    let marker = codebook.marker();
    let fitq = codebook == Exl3Codebook::Fitq;
    if let Some(suffix) = ["su", "sv"].into_iter().find(|s| member(s).is_some()) {
        return Err(unsupported(suffix, "packed EXL3 sign bitfield (su/sv, written by exllamav3 before suh/svh)"));
    }
    let Some(trellis) = member("trellis") else {
        let present = suffixes.iter().copied().find(|s| EXL3_SUFFIXES.contains(s)).unwrap_or("trellis");
        return Err(malformed(present, "EXL3 companion without a trellis".into()));
    };
    let [k16, n16, packed] = trellis.shape.as_slice() else {
        return Err(malformed("trellis", format!("trellis of rank {} {:?} (expected [K/16, N/16, 16 x bits])",
            trellis.shape.len(), trellis.shape)));
    };
    if trellis.dtype != DType::I16 {
        return Err(malformed("trellis", format!("trellis dtype {} (expected i16)", dtype_label(&trellis.dtype))));
    }
    // A 40-word FITQ tile is q3k2p5. MUL1 keeps its independent K2.5 key.
    let half_rate_codebook = codebook == Exl3Codebook::Mul1;
    let stream = FITQ_STREAMS.into_iter().find(|&key| fitq && trellis_width(key) == *packed);
    let bits = if half_rate_codebook && *packed == trellis_width(EXL3_K2P5) {
        EXL3_K2P5
    } else if fitq && *packed == trellis_width(FITQ_Q4K6) {
        FITQ_Q4K6
    } else if let Some(key) = stream {
        key
    } else if *packed == 0 || packed % 16 != 0 || !(1..=8).contains(&(packed / 16)) {
        return Err(malformed("trellis", format!(
            "trellis last dim {packed} is not 16 x bits for 1..=8 bits (or 40 for FITQ / MUL1 or 56/72/88 for FITQ)")));
    } else {
        packed / 16
    };
    let overflow = || malformed("trellis", "invalid or overflowing tile extent".into());
    let dimension = |tiles: usize| tiles.checked_mul(16).filter(|&n| n > 0 && n <= usize::MAX / 2).ok_or_else(overflow);
    let (k, n) = (dimension(*k16)?, dimension(*n16)?);
    let expected = k16.checked_mul(*n16).and_then(|v| v.checked_mul(tile_bytes(bits))).ok_or_else(overflow)? as u64;
    let label = bits_tag(bits);
    if trellis.byte_length != expected {
        return Err(malformed("trellis", format!("{} bytes for {k} x {n} at K{label} (expected {expected})",
            trellis.byte_length)));
    }
    if fitq && stream.is_none() && !matches!(bits, 4 | FITQ_Q4K6 | 8) {
        return Err(unsupported("fitq", &format!("EXL3 FITQ codebook at K{bits} (unsupported FITQ rate)")));
    }
    // Keep routed-only codes out of the dense core loader.
    if fitq && !fitq_dense_code(bits) && !super::exl3_contract::routed(stem) {
        return Err(unsupported("fitq", &format!(
            "EXL3 FITQ codebook at K{label} outside routed experts (unsupported dense FITQ code)")));
    }
    // Half-rate MUL1 K=2.5 decodes in routed-expert kernels only: dense MUL1 supports K3/K4/K5/K6/K8.
    if codebook == Exl3Codebook::Mul1 && bits == EXL3_K2P5 && !super::exl3_contract::routed(stem) {
        return Err(unsupported("mul1",
            "EXL3 MUL1 codebook at K2p5 outside routed experts (dense MUL1 supports K3/K4/K5/K6/K8)"));
    }
    let mut tensors = BTreeMap::new();
    tensors.insert("trellis".to_owned(), Exl3StoredTensor { dtype: DType::I16, shape: trellis.shape.clone() });
    let mut expected = vec![
        ("suh", DType::F16, vec![k], 2 * k as u64),
        ("svh", DType::F16, vec![n], 2 * n as u64),
        (marker, DType::I32, vec![], 4),
    ];
    let mut codebook = codebook;
    if fitq {
        let dtype = if member("fitq_srow").is_some_and(|t| t.dtype == DType::F32) {
            codebook = Exl3Codebook::FitqF32;
            DType::F32
        } else { DType::F16 };
        let bytes = n.checked_mul(codebook.row_scale_bytes(1)).ok_or_else(overflow)?;
        expected.push(("fitq_srow", dtype, vec![n], bytes as u64));
    }
    for (suffix, dtype, shape, bytes) in expected {
        let Some(tensor) = member(suffix) else {
            return Err(if suffix == marker {
                unsupported("trellis", "EXL3 3INST codebook (no .mcg, .mul1 or .fitq marker)")
            } else if suffix == "fitq_srow" {
                malformed(suffix, "missing FITQ row scale (a .fitq trellis needs fitq_srow)".into())
            } else {
                malformed(suffix, "missing EXL3 companion (a trellis needs suh, svh and a codebook marker)".into())
            });
        };
        // FITQ signs carry their rotation width in their shape (formats 2 and 3, [`check_fitq_format`]).
        let signs = fitq && matches!(suffix, "suh" | "svh");
        if signs {
            let features = if suffix == "suh" { k } else { n };
            let width = stated_rotation(&tensor.shape, features).map_err(|reason| malformed(suffix, reason))?;
            if width != ROTATION_BLOCK {
                let side = if suffix == "suh" { "input" } else { "output" };
                return Err(unsupported(suffix, &format!(
                    "FITQ {side} rotation of {width}: CuteAFD runs {ROTATION_BLOCK}-wide {side} rotations only (technical limit)")));
            }
        }
        let shape_ok = if suffix == marker { mcg_marker_shape(&tensor.shape) } else { signs || tensor.shape == shape };
        if tensor.dtype != dtype || !shape_ok || tensor.byte_length != bytes {
            let expected = if suffix == marker { "i32 [] or [1]".to_owned() } else {
                format!("{} {shape:?}", dtype_label(&dtype))
            };
            return Err(malformed(suffix, format!("{} {:?} {} bytes (expected {expected}, {bytes} bytes)",
                dtype_label(&tensor.dtype), tensor.shape, tensor.byte_length)));
        }
        tensors.insert(suffix.to_owned(), Exl3StoredTensor { dtype, shape: tensor.shape.clone() });
    }
    if let Some(extra) = suffixes.iter().find(|s| !(["trellis", "suh", "svh", marker].contains(s) || (fitq && **s == "fitq_srow"))) {
        return Err(if *extra == "bias" {
            unsupported("bias", "EXL3 projection bias")
        } else {
            malformed(extra, format!("unexpected member .{extra} beside an EXL3 trellis"))
        });
    }
    Ok(Exl3Module { codebook, bits, input_features: k, output_features: n, tensors })
}

/// The storage map of every EXL3 module in `headers`: each stem with an EXL3
/// member (`trellis`, `suh`, `svh`, `mcg`, `mul1`, `su`, `sv`) must be a
/// complete MCG or MUL1 module.
pub fn derive_storage_map<'a>(
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
) -> Result<Exl3StorageMap, Exl3StorageError> {
    let mut groups: BTreeMap<&str, BTreeMap<&str, &SafetensorsTensorMetadata>> = BTreeMap::new();
    for tensor in headers {
        if let Some((stem, suffix)) = tensor.name.rsplit_once('.') {
            groups.entry(stem).or_default().insert(suffix, tensor);
        }
    }
    let mut map = BTreeMap::new();
    for (stem, members) in groups {
        if !members.keys().any(|suffix| EXL3_SUFFIXES.contains(suffix)) {
            continue;
        }
        let suffixes: Vec<&str> = members.keys().copied().collect();
        map.insert(stem.to_owned(), exl3_module(stem, &suffixes, |suffix| members.get(suffix).copied())?);
    }
    Ok(map)
}

/// Keep compact fields, decoding storage entries into typed metadata when cross-checking.
/// The safetensors headers remain authoritative; no per-module JSON tree is built.
pub fn read_storage_metadata(path: &std::path::Path, limit: u64,
    derived: Option<&Exl3StorageMap>) -> anyhow::Result<Value> {
    use anyhow::{ensure, Context};
    use std::io::Read;
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let size = file.metadata()?.len();
    ensure!(size <= limit, "{} exceeds metadata size limit", path.display());
    let mut bytes = Vec::with_capacity(usize::try_from(size)?.checked_add(1).context("metadata size overflow")?);
    file.take(limit.checked_add(1).context("metadata limit overflow")?).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= limit, "{} exceeds metadata size limit", path.display());
    parse_storage_metadata(path, &bytes, derived)
}

pub fn parse_storage_metadata(path: &std::path::Path, bytes: &[u8],
    derived: Option<&Exl3StorageMap>) -> anyhow::Result<Value> {
    parse_storage_metadata_for_role(path, bytes, derived, false)
}

pub fn parse_routed_storage_metadata(path: &std::path::Path, bytes: &[u8],
    derived: &Exl3StorageMap) -> anyhow::Result<Value> {
    parse_storage_metadata_for_role(path, bytes, Some(derived), true)
}

fn parse_storage_metadata_for_role(path: &std::path::Path, bytes: &[u8],
    derived: Option<&Exl3StorageMap>, routed_only: bool) -> anyhow::Result<Value> {
    use anyhow::{ensure, Context};
    use serde::de::{MapAccess, Visitor, Error};
    // Missing optional fields are allowed, but explicit null still needs validation.
    fn present<'de, D, T>(de: D) -> Result<Option<T>, D::Error>
    where D: serde::Deserializer<'de>, T: serde::Deserialize<'de> {
        T::deserialize(de).map(Some)
    }
    #[derive(serde::Deserialize)]
    struct StoredTensor {
        #[serde(default, deserialize_with = "present")] torch_dtype: Option<String>,
        #[serde(default)] dtype: Option<String>,
        shape: Vec<usize>,
        #[serde(default, deserialize_with = "present")] n_bytes: Option<u64>,
    }
    #[derive(serde::Deserialize)]
    struct StorageEntry {
        #[serde(default, deserialize_with = "present")] quant_format: Option<Value>,
        #[serde(default)] bits_per_weight: Option<Value>,
        #[serde(default, deserialize_with = "present")] in_features: Option<Value>,
        #[serde(default, deserialize_with = "present")] out_features: Option<Value>,
        #[serde(default, deserialize_with = "present")] stored_out_features: Option<Value>,
        #[serde(default, deserialize_with = "present")] mcg_multiplier: Option<Value>,
        #[serde(default, deserialize_with = "present")] mul1_multiplier: Option<Value>,
        #[serde(default, deserialize_with = "present")] codebook: Option<Value>,
        #[serde(default, deserialize_with = "present")] rotation: Option<Value>,
        #[serde(default)] stored_tensors: Option<std::collections::HashMap<String, StoredTensor>>,
    }
    /// An entry of the metadata-only pass (no headers to check): its code name, every other field skipped
    /// without being built.
    #[derive(serde::Deserialize)]
    struct CodeEntry { #[serde(default, deserialize_with = "present")] codebook: Option<Value> }
    trait Coded { fn codebook(&self) -> Option<&Value>; }
    impl Coded for StorageEntry { fn codebook(&self) -> Option<&Value> { self.codebook.as_ref() } }
    impl Coded for CodeEntry { fn codebook(&self) -> Option<&Value> { self.codebook.as_ref() } }
    struct Storage<E>(std::collections::HashMap<String, E>);
    impl<'de, E: serde::Deserialize<'de>> serde::Deserialize<'de> for Storage<E> {
        fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
            struct Entries<E>(std::marker::PhantomData<E>);
            impl<'de, E: serde::Deserialize<'de>> Visitor<'de> for Entries<E> {
                type Value = Storage<E>;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("EXL3 tensor_storage map") }
                fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Storage<E>, M::Error> {
                    let mut entries = std::collections::HashMap::new();
                    while let Some((name, entry)) = map.next_entry::<String, E>()? {
                        if entries.insert(name.clone(), entry).is_some() {
                            return Err(M::Error::custom(format!("duplicate EXL3 module {name}")));
                        }
                    }
                    Ok(Storage(entries))
                }
            }
            de.deserialize_map(Entries(std::marker::PhantomData))
        }
    }
    /// Keep code identities for later validation against selected shard headers.
    fn declared_codes<E: Coded>(storage: &Storage<E>) -> serde_json::Map<String, Value> {
        storage.0.iter().filter_map(|(name, entry)| entry.codebook().and_then(Value::as_str)
            .filter(|code| code.starts_with("fitq_"))
            .map(|code| (name.clone(), serde_json::json!({"codebook": code})))).collect()
    }
    /// `tensor_storage` as the parsed metadata keeps it: `true`, or the FITQ codes only it names
    /// ([`adopt_declared_codes`]).
    fn kept(codes: serde_json::Map<String, Value>) -> Value {
        if codes.is_empty() { Value::Bool(true) } else { Value::Object(codes) }
    }
    fn check_storage(file: &str, storage: Storage<StorageEntry>, derived: &Exl3StorageMap, routed_only: bool) -> anyhow::Result<()> {
        ensure!(!storage.0.is_empty(), "tensor_storage missing or empty");
        let actual: std::collections::HashMap<&str, &Exl3Module> = derived.iter().map(|(name, module)| (name.as_str(), module)).collect();
        let mut seen = std::collections::HashSet::with_capacity(actual.len());
        let mut entries = storage.0.into_iter().collect::<Vec<_>>();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (name, entry) in entries {
            if let Some(format) = entry.quant_format {
                ensure!(format == "exl3", "{file} at {name}: quant_format {format} (expected exl3)");
            } else if !actual.contains_key(name.as_str()) && !entry.stored_tensors.as_ref()
                .is_some_and(|tensors| tensors.contains_key(&format!("{name}.trellis"))) {
                continue;
            }
            if routed_only && !actual.contains_key(name.as_str()) && !crate::formats::exl3_contract::routed(&name) {
                continue;
            }
            let module = actual.get(name.as_str()).with_context(|| format!("{file} disagrees with the safetensors headers at {name}: the map lists this module; the checkpoint has no such EXL3 tensors"))?;
            if let Some(multiplier) = &entry.mcg_multiplier {
                ensure!(multiplier.as_u64() == Some(EXL3_MCG_MULTIPLIER), "{name}.mcg: MCG multiplier {multiplier} (the decoders implement 0xCBAC1FED)");
                ensure!(module.codebook == Exl3Codebook::Mcg, "{file} at {name}: declared multiplier disagrees with header codebook marker");
            }
            if let Some(multiplier) = &entry.mul1_multiplier {
                ensure!(multiplier.as_u64() == Some(EXL3_MUL1_MULTIPLIER), "{file} at {name}: unsupported MUL1 multiplier {multiplier}");
                ensure!(module.codebook == Exl3Codebook::Mul1, "{file} at {name}: declared multiplier disagrees with header codebook marker");
            }
            check_entry_code(module, entry.codebook.as_ref()).map_err(|reason| anyhow::anyhow!("{file} at {name}: {reason}"))?;
            check_fitq_extent(module, entry.in_features.as_ref(), entry.out_features.as_ref(), entry.stored_out_features.as_ref())
                .map_err(|reason| anyhow::anyhow!("{file} at {name}: {reason}"))?;
            check_entry_rotation(module, entry.rotation.as_ref()).map_err(|reason| anyhow::anyhow!("{file} at {name}: {reason}"))?;
            ensure!(entry.bits_per_weight.as_ref().is_some_and(|value| declares_bits(value, module.bits)),
                "{file} disagrees with the safetensors headers at {name}: map K{} (bits_per_weight {}) headers K{}",
                entry.bits_per_weight.as_ref().unwrap_or(&Value::Null), entry.bits_per_weight.as_ref().unwrap_or(&Value::Null), bits_tag(module.bits));
            let tensors = entry.stored_tensors.with_context(|| format!("{file} at {name}: no stored_tensors"))?;
            ensure!(tensors.len() == module.tensors.len(), "{file} disagrees with the safetensors headers at {name}: stored tensor count");
            for (tensor_name, tensor) in tensors {
                let suffix = tensor_name.strip_prefix(&name).and_then(|rest| rest.strip_prefix('.'))
                    .with_context(|| format!("{file} at {name}: stored tensor {tensor_name} belongs to another module"))?;
                let header = module.tensors.get(suffix).with_context(|| format!("{file} at {name}: unexpected tensor {tensor_name}"))?;
                let dtype_text = tensor.torch_dtype.or(tensor.dtype).with_context(|| format!("{tensor_name} has no dtype"))?;
                let dtype = dtype_from_map(&dtype_text).with_context(|| format!("{tensor_name} has unknown dtype {dtype_text}"))?;
                let bytes = tensor.shape.iter().try_fold(dtype_bytes(&dtype), |bytes, dim| bytes.checked_mul(*dim as u64)).context("stored tensor bytes overflow")?;
                ensure!(tensor.n_bytes.is_none_or(|declared| declared == bytes), "{tensor_name}: n_bytes disagrees with dtype/shape");
                ensure!(dtype == header.dtype && tensor.shape == header.shape,
                    "{file} disagrees with the safetensors headers at {name}: map {suffix} {} {:?}, headers {suffix} {} {:?}", dtype_label(&dtype), tensor.shape, dtype_label(&header.dtype), header.shape);
            }
            seen.insert(name);
        }
        if let Some(name) = derived.keys().find(|name| !seen.contains(name.as_str())) {
            anyhow::bail!("{file} disagrees with the safetensors headers at {name}: the checkpoint stores this EXL3 module; the map does not list it");
        }
        Ok(())
    }
    struct Metadata<'a> { file: &'a str, derived: Option<&'a Exl3StorageMap>, routed_only: bool }
    impl<'de> Visitor<'de> for Metadata<'_> {
        type Value = Value;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("quantization metadata object") }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
            let mut fields = serde_json::Map::new();
            let mut storage = false;
            while let Some(key) = map.next_key::<String>()? {
                if key == "tensor_storage" {
                    if storage { return Err(M::Error::custom("duplicate tensor_storage")); }
                    storage = true;
                    if let Some(derived) = self.derived {
                        let storage = map.next_value::<Storage<StorageEntry>>()?;
                        let codes = declared_codes(&storage);
                        check_storage(self.file, storage, derived, self.routed_only).map_err(M::Error::custom)?;
                        fields.insert(key, kept(codes));
                    } else {
                        let codes = declared_codes(&map.next_value::<Storage<CodeEntry>>()?);
                        if !codes.is_empty() { fields.insert(key, kept(codes)); }
                    }
                } else {
                    let value = map.next_value()?;
                    if fields.insert(key.clone(), value).is_some() {
                        return Err(M::Error::custom(format!("duplicate metadata key {key}")));
                    }
                }
            }
            if self.derived.is_some() && !storage { return Err(M::Error::custom("missing tensor_storage")); }
            let fields = Value::Object(fields);
            if let Some(derived) = self.derived { check_fitq_format(&fields, derived).map_err(M::Error::custom)?; }
            Ok(fields)
        }
    }
    let mut de = serde_json::Deserializer::from_slice(&bytes);
    let label = path.file_name().and_then(|s| s.to_str()).unwrap_or("metadata");
    let result = serde::Deserializer::deserialize_map(&mut de, Metadata { file: label, derived, routed_only })
        .with_context(|| format!("parsing {}", path.display()))?;
    de.end()?;
    Ok(result)
}

fn dtype_from_map(value: &str) -> Option<DType> {
    Some(match value.strip_prefix("torch.").unwrap_or(value) {
        "int16" => DType::I16,
        "int32" => DType::I32,
        "float16" | "half" => DType::F16,
        "bfloat16" => DType::Bf16,
        "float32" | "float" => DType::F32,
        _ => return None,
    })
}

fn dtype_bytes(dtype: &DType) -> u64 {
    match dtype {
        DType::I16 | DType::F16 | DType::Bf16 => 2,
        DType::I32 | DType::F32 => 4,
        _ => 0,
    }
}

/// Reads a storage map's EXL3 entries, recognizing trellis tensors when the
/// optional format label is absent. Native modules without trellises are skipped.
pub fn parse_storage_map(file: &str, storage: &Value) -> Result<Exl3StorageMap, Exl3StorageError> {
    let map_error = |module: &str, reason: String| Exl3StorageError::Map {
        file: file.to_owned(),
        module: module.to_owned(),
        reason,
    };
    let entries = storage.as_object().filter(|entries| !entries.is_empty())
        .ok_or_else(|| map_error("tensor_storage", "missing or empty".into()))?;
    let mut map = BTreeMap::new();
    for (module, entry) in entries {
        if let Some(format) = entry.get("quant_format") {
            if format != "exl3" {
                return Err(map_error(module, format!("quant_format {format} (expected exl3)")));
            }
        } else if !entry.get("stored_tensors").and_then(Value::as_object)
            .is_some_and(|tensors| tensors.contains_key(&format!("{module}.trellis"))) {
            continue;
        }
        if let Some(multiplier) = entry.get("mcg_multiplier") {
            if multiplier.as_u64() != Some(EXL3_MCG_MULTIPLIER) {
                return Err(Exl3StorageError::Unsupported {
                    tensor: format!("{module}.mcg"),
                    variant: format!("MCG multiplier {multiplier} (the decoders implement 0xCBAC1FED)"),
                });
            }
        }
        if let Some(multiplier) = entry.get("mul1_multiplier") {
            if multiplier.as_u64() != Some(EXL3_MUL1_MULTIPLIER) {
                return Err(map_error(module, format!("unsupported MUL1 multiplier {multiplier}")));
            }
        }
        let stored = entry.get("stored_tensors").and_then(Value::as_object)
            .ok_or_else(|| map_error(module, "no stored_tensors".into()))?;
        let mut headers = BTreeMap::new();
        for (name, tensor) in stored {
            let suffix = name.strip_prefix(module.as_str()).and_then(|rest| rest.strip_prefix('.'))
                .ok_or_else(|| map_error(module, format!("stored tensor {name} belongs to another module")))?;
            let dtype_text = tensor.get("torch_dtype").or_else(|| tensor.get("dtype")).and_then(Value::as_str)
                .ok_or_else(|| map_error(module, format!("{name} has no dtype")))?;
            let dtype = dtype_from_map(dtype_text)
                .ok_or_else(|| map_error(module, format!("{name} has unknown dtype {dtype_text}")))?;
            let shape = tensor.get("shape").and_then(Value::as_array)
                .and_then(|dims| dims.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>())
                .ok_or_else(|| map_error(module, format!("{name} has no integer shape")))?;
            let bytes = shape.iter().try_fold(dtype_bytes(&dtype), |bytes, &n| bytes.checked_mul(n as u64))
                .ok_or_else(|| map_error(module, format!("{name} byte extent overflow")))?;
            if let Some(declared) = tensor.get("n_bytes") {
                if declared.as_u64() != Some(bytes) {
                    return Err(map_error(module, format!("{name} n_bytes {declared} for {dtype_text} {shape:?}")));
                }
            }
            headers.insert(suffix.to_owned(), SafetensorsTensorMetadata {
                name: name.clone(),
                dtype,
                shape,
                byte_offset: 0,
                byte_length: bytes,
            });
        }
        let suffixes: Vec<&str> = headers.keys().map(String::as_str).collect();
        let parsed = exl3_module(module, &suffixes, |suffix| headers.get(suffix))?;
        if (entry.get("mcg_multiplier").is_some() && parsed.codebook != Exl3Codebook::Mcg)
            || (entry.get("mul1_multiplier").is_some() && parsed.codebook != Exl3Codebook::Mul1) {
            return Err(map_error(module, "declared multiplier disagrees with header codebook marker".into()));
        }
        check_entry_code(&parsed, entry.get("codebook")).map_err(|reason| map_error(module, reason))?;
        check_fitq_extent(&parsed, entry.get("in_features"), entry.get("out_features"), entry.get("stored_out_features"))
            .map_err(|reason| map_error(module, reason))?;
        check_entry_rotation(&parsed, entry.get("rotation")).map_err(|reason| map_error(module, reason))?;
        if !entry.get("bits_per_weight").is_some_and(|value| declares_bits(value, parsed.bits)) {
            return Err(map_error(module, format!("bits_per_weight {} but its trellis is K{}",
                entry.get("bits_per_weight").unwrap_or(&Value::Null), bits_tag(parsed.bits))));
        }
        map.insert(module.clone(), parsed);
    }
    Ok(map)
}

/// FITQ storage entries must name the code selected by the headers.
fn check_entry_code(module: &Exl3Module, declared: Option<&Value>) -> Result<(), String> {
    let code = module.codebook.native_name(module.bits);
    match (module.codebook.marker_book(), declared) {
        (Exl3Codebook::Fitq, Some(value)) if value.as_str() == Some(code) => Ok(()),
        (Exl3Codebook::Fitq, Some(value)) => Err(format!("storage codebook {value} disagrees with the K{} FITQ headers ({code})", bits_tag(module.bits))),
        (Exl3Codebook::Fitq, None) => Err(format!("FITQ storage entry lacks its code (codebook {code})")),
        (_, Some(value)) => Err(format!("storage codebook {value} on a {} module (only FITQ entries name a code)",
            module.codebook.marker().to_ascii_uppercase())),
        (_, None) => Ok(()),
    }
}

/// Logical outputs can be shorter than the stored axis. Only the last
/// rotation block may be padded, and every stored row contributes bytes.
fn check_fitq_extent(module: &Exl3Module, input: Option<&Value>, logical: Option<&Value>,
    stored: Option<&Value>) -> Result<(), String> {
    if !module.codebook.is_fitq() || !module.states_rotation() { return Ok(()); }
    let output = module.output_features as u64;
    if input.is_some_and(|v| v.as_u64() != Some(module.input_features as u64))
        || stored.is_some_and(|v| v.as_u64() != Some(output))
        || logical.is_some_and(|v| !v.as_u64().is_some_and(|n| n > 0 && n <= output && output - n < ROTATION_BLOCK as u64)) {
        return Err(format!("FITQ feature counts disagree with stored {} x {output}", module.input_features));
    }
    Ok(())
}

/// The storage entry of a FITQ matrix whose sign records state rotation widths repeats them as
/// `{"input": 128, "output": 128}`, the only widths `exl3_module` admits. No other entry has a rotation.
fn check_entry_rotation(module: &Exl3Module, declared: Option<&Value>) -> Result<(), String> {
    match (module.codebook.is_fitq() && module.states_rotation(), declared) {
        (true, Some(value)) if *value == serde_json::json!({"input": ROTATION_BLOCK, "output": ROTATION_BLOCK}) => Ok(()),
        (true, Some(value)) => Err(format!(
            "storage rotation {value} disagrees with the sign records ({ROTATION_BLOCK} x {ROTATION_BLOCK})")),
        (true, None) => Err("FITQ storage entry states no rotation; no width is implied".into()),
        (false, Some(value)) => Err(format!("storage rotation {value} on a {} module whose sign records state none",
            module.codebook.marker().to_ascii_uppercase())),
        (false, None) => Ok(()),
    }
}

/// Check the compact storage metadata against the physical tile identity.
pub fn adopt_declared_codes(derived: &mut Exl3StorageMap, metadata: &Value) -> anyhow::Result<()> {
    let Some(storage) = metadata.get("tensor_storage").and_then(Value::as_object) else { return Ok(()) };
    for (name, module) in derived.iter_mut() {
        let declared = storage.get(name).and_then(|entry| entry.get("codebook"));
        if declared.is_some() {
            check_entry_code(module, declared).map_err(|reason| anyhow::anyhow!("{name}: {reason}"))?;
        }
    }
    Ok(())
}

fn describe_module(module: &Exl3Module) -> String {
    let tensors: Vec<String> = module.tensors.iter()
        .map(|(suffix, t)| format!("{suffix} {} {:?}", dtype_label(&t.dtype), t.shape))
        .collect();
    format!("K{} [{}]", bits_tag(module.bits), tensors.join(", "))
}

/// Checks a declared storage map against the one derived from the headers:
/// the same modules, each with the same bits and stored tensors.
pub fn verify_storage_map(
    file: &str,
    declared: &Exl3StorageMap,
    derived: &Exl3StorageMap,
) -> Result<(), Exl3StorageError> {
    let mismatch = |module: &str, detail: String| Exl3StorageError::Mismatch {
        file: file.to_owned(),
        module: module.to_owned(),
        detail,
    };
    if let Some(module) = derived.keys().find(|module| !declared.contains_key(*module)) {
        return Err(mismatch(module, "the checkpoint stores this EXL3 module; the map does not list it".into()));
    }
    for (module, entry) in declared {
        let Some(actual) = derived.get(module) else {
            return Err(mismatch(module, "the map lists this module; the checkpoint has no such EXL3 tensors".into()));
        };
        if entry != actual {
            return Err(mismatch(module, format!("map {}, headers {}", describe_module(entry), describe_module(actual))));
        }
    }
    Ok(())
}

/// Extracts the checkpoint-wide EXL3 rate from `"bits"` and/or `"avg_bits"` (exllamav3 v1.7.1
/// writes `"avg_bits"` in `config.json` and `"bits"` in `quantization_config.json`), failing
/// closed if missing, `null`, non-numeric, outside `1..=8`, or if both keys are present and
/// disagree. `source` names the owning metadata source for error messages.
pub fn declared_exl3_rate(
    source: &str,
    object: &serde_json::Map<String, Value>,
) -> Result<f64, String> {
    declared_exl3_rate_parts(object)
        .map_err(|(key, value, reason)| format!("{source}.{key}={value}: {reason}"))
}

fn declared_exl3_rate_parts(
    object: &serde_json::Map<String, Value>,
) -> Result<f64, (&'static str, String, &'static str)> {
    let valid_rate = |key: &'static str, value: &Value| {
        value
            .as_f64()
            .filter(|v| v.is_finite() && (1.0..=8.0).contains(v))
            .ok_or_else(|| (key, value.to_string(), "EXL3 bits must be a number in 1..=8"))
    };
    match (object.get("bits"), object.get("avg_bits")) {
        (Some(bits), Some(avg)) => {
            let b = valid_rate("bits", bits)?;
            let a = valid_rate("avg_bits", avg)?;
            if b != a {
                return Err(("avg_bits", avg.to_string(), "EXL3 avg_bits disagrees with bits"));
            }
            Ok(b)
        }
        (Some(bits), None) => valid_rate("bits", bits),
        (None, Some(avg)) => valid_rate("avg_bits", avg),
        (None, None) => Err(("bits", Value::Null.to_string(), "EXL3 bits must be a number in 1..=8")),
    }
}

/// Checks the `config.json` `quantization_config` of an EXL3 checkpoint
/// without a storage map: the keys exllamav3 (and GPTQModel) define must name
/// the layout this build runs. Unknown keys are publisher annotations
/// (exllamav3 ignores them too); the per-tensor contract is the headers'.
pub fn check_quantization_config(quant: &Value) -> Result<(), Exl3StorageError> {
    let config = |key: &str, value: &Value, reason: &str| Exl3StorageError::Config {
        key: key.to_owned(),
        value: value.to_string(),
        reason: reason.to_owned(),
    };
    let object = quant.as_object().ok_or_else(|| config("", quant, "not an object"))?;
    let method = object.get("quant_method").unwrap_or(&Value::Null);
    if method != "exl3" {
        return Err(config("quant_method", method, "not an EXL3 checkpoint"));
    }
    declared_exl3_rate_parts(object).map_err(|(key, value, reason)| Exl3StorageError::Config {
        key: key.to_owned(),
        value,
        reason: reason.to_owned(),
    })?;
    for (key, value) in object {
        let ok = match key.as_str() {
            "method" | "format" | "checkpoint_format" => value == "exl3",
            "codebook" => matches!(value.as_str(), Some("mcg" | "mul1" | "fitq")),
            FITQ_FORMAT_KEY => stated_fitq_format(value) && object.get("codebook").is_some_and(|book| book == "fitq"),
            // Whether the quantizer folded output scales into svh; the
            // kernels apply svh per channel either way.
            "out_scales" => matches!(value.as_str(), Some("auto" | "never")),
            "group_size" => value == -1,
            "desc_act" => value == false,
            "lm_head" => value.is_boolean(),
            "sym" => value == true,
            "per_module_metadata" => matches!(value.as_str(), Some("quantize_config.json:tensor_storage" | "quantize_config.k6.json:tensor_storage" | "quantize_config.k8.json:tensor_storage")),
            "pack_dtype" => value == "int32",
            "head_bits" => value.as_f64().is_some_and(|bits| bits > 0.0),
            "original_quantization_config" => value.is_object(),
            "tensor_storage" => false,
            _ => true,
        };
        if !ok {
            let reason = match key.as_str() {
                "codebook" => "this build runs the MCG, MUL1 or FITQ codebook",
                "tensor_storage" => "an inline storage map belongs in quantize_config.json",
                "original_quantization_config" => "original_quantization_config must be an object",
                FITQ_FORMAT_KEY => "this build reads format 2 or 3 of codebook fitq",
                _ => "unsupported EXL3 storage contract",
            };
            return Err(config(key, value, reason));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(name: &str, dtype: DType, shape: &[usize]) -> SafetensorsTensorMetadata {
        let bytes = dtype_bytes(&dtype) * shape.iter().product::<usize>() as u64;
        SafetensorsTensorMetadata { name: name.into(), dtype, shape: shape.to_vec(), byte_offset: 0, byte_length: bytes }
    }

    /// One exllamav3 projection `[n, k]` at `bits` with the given marker shape.
    fn projection(stem: &str, n: usize, k: usize, bits: usize, mcg: &[usize]) -> Vec<SafetensorsTensorMetadata> {
        vec![
            header(&format!("{stem}.trellis"), DType::I16, &[k / 16, n / 16, trellis_width(bits)]),
            header(&format!("{stem}.suh"), DType::F16, &[k]),
            header(&format!("{stem}.svh"), DType::F16, &[n]),
            header(&format!("{stem}.mcg"), DType::I32, mcg),
        ]
    }

    /// The six FITQ 2.0 codes below 2 bits (#1052) size, name and header like SparkInfer's
    /// `FITQ_LOW_LAYOUTS` / `fitq_q_default_unit`: 8 x K words a tile, a 16-byte Q row-scale header.
    #[test]
    fn fitq_low_codes_have_tile_bytes_tags_and_a_unit_header() {
        let expected = [(FITQ_FQ0P5, "fq0p5", 0.5, 16usize, 0x3f40_bff2u32), (FITQ_FQ0P75, "fq0p75", 0.75, 24, 0x3fa4_3882),
            (FITQ_FQ1, "fq1", 1.0, 32, 0x3e56_958a), (FITQ_FQ1P25, "fq1p25", 1.25, 40, 0x3e18_ad25),
            (FITQ_FQ1P5, "fq1p5", 1.5, 48, 0x3e19_eed5), (FITQ_FQ1P75, "fq1p75", 1.75, 56, 0x3e24_ed9b)];
        assert_eq!(expected.map(|row| row.0), FITQ_LOW_CODES);
        for (marker, tag, bpw, bytes, unit) in expected {
            assert!(fitq_low_code(marker) && fitq_routed_code(marker) && Exl3Codebook::FitqF32.supports_routed_code(marker));
            assert_eq!(tile_bytes(marker), bytes, "{tag}");
            assert_eq!(Some(bytes), super::super::fitq2::fitq2_marker_tile_bytes(marker as u32), "{tag}");
            assert_eq!(trellis_bytes(256, 128, marker), 16 * 8 * bytes, "{tag}");
            assert_eq!(bits_per_weight(marker), bpw, "{tag}");
            assert_eq!(bits_tag(marker), tag);
            assert_eq!(Exl3Codebook::Fitq.native_name(marker), format!("fitq_{tag}"));
            assert!(declares_bits(&serde_json::json!(bpw), marker) && !declares_bits(&serde_json::json!(2.0), marker));
            assert_eq!(fitq_srow_header_bytes(marker), FITQ_Q_SROW_HEADER_BYTES, "{tag}");
            assert_eq!(fitq_fixed_factor(marker), Some((f32::from_bits(unit) * 0.5).to_bits()), "{tag}");
        }
        assert_eq!(tier_tag(&[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2]), "fq1p25fq1p75fq2");
        // Integer EXL3 keys and the K2.5 key keep their meaning.
        assert!(!fitq_low_code(1) && !fitq_low_code(EXL3_K2P5) && !fitq_low_code(FITQ_FQ2));
        assert_eq!((tile_bytes(1), tile_bytes(2), bits_tag(3)), (32, 64, "3".into()));
    }

    #[test]
    fn streaming_metadata_checks_each_module_and_keeps_only_compact_fields() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("quantize_config.json");
        let derived = derive_storage_map(&projection("m.up_proj", 256, 512, 4, &[1])).unwrap();
        let document = serde_json::json!({"quant_method": "exl3", "bits": 4,
            "tensor_storage": {"m.up_proj": gptqmodel_entry("m.up_proj", 4, 512, 256, serde_json::json!([1]))}});
        std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let compact = read_storage_metadata(&path, 1 << 20, None).unwrap();
        assert_eq!(compact, serde_json::json!({"quant_method": "exl3", "bits": 4}));
        let checked = read_storage_metadata(&path, 1 << 20, Some(&derived)).unwrap();
        assert_eq!(checked["tensor_storage"], true);
        assert!(read_storage_metadata(&path, 4, None).is_err());
        for bad in [
            serde_json::json!({"tensor_storage": {}}),
            serde_json::json!({"quant_method": "exl3"}),
            serde_json::json!({"tensor_storage": {"m.up_proj": gptqmodel_entry("m.up_proj", 3, 512, 256, serde_json::json!([1]))}}),
            serde_json::json!({"tensor_storage": {"m.extra": gptqmodel_entry("m.extra", 4, 512, 256, serde_json::json!([1]))}}),
        ] {
            std::fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(read_storage_metadata(&path, 1 << 20, Some(&derived)).is_err());
        }
        for bad in ["{\"bits\":4,\"bits\":3}", "{\"tensor_storage\":{},\"tensor_storage\":{}}", "{} trailing"] {
            std::fs::write(&path, bad).unwrap();
            assert!(read_storage_metadata(&path, 1 << 20, None).is_err());
        }
    }

    #[test]
    fn streaming_metadata_distinguishes_missing_optional_fields_from_null() {
        let path = std::path::Path::new("quantize_config.json");
        let derived = derive_storage_map(&projection("m.up_proj", 256, 512, 4, &[1])).unwrap();
        let mut document = serde_json::json!({"tensor_storage": {
            "m.up_proj": gptqmodel_entry("m.up_proj", 4, 512, 256, serde_json::json!([1])),
            "m.norm": {}}});
        document["tensor_storage"]["m.up_proj"].as_object_mut().unwrap().remove("mcg_multiplier");
        let check = |value: &Value| parse_storage_metadata(path, &serde_json::to_vec(value).unwrap(), Some(&derived));
        check(&document).unwrap();
        let mut declared = document.clone();
        declared["tensor_storage"]["m.up_proj"]["mcg_multiplier"] = serde_json::json!(EXL3_MCG_MULTIPLIER);
        declared["tensor_storage"]["m.up_proj"]["stored_tensors"]["m.up_proj.trellis"]["n_bytes"] = serde_json::json!(65536);
        check(&declared).unwrap();
        for pointer in [
            "/tensor_storage/m.up_proj/quant_format",
            "/tensor_storage/m.norm/quant_format",
            "/tensor_storage/m.up_proj/mcg_multiplier",
            "/tensor_storage/m.up_proj/mul1_multiplier",
            "/tensor_storage/m.up_proj/stored_tensors/m.up_proj.trellis/n_bytes",
            "/tensor_storage/m.up_proj/stored_tensors/m.up_proj.trellis/torch_dtype",
        ] {
            let mut corrupt = document.clone();
            let (parent, field) = pointer.rsplit_once('/').unwrap();
            corrupt.pointer_mut(parent).unwrap().as_object_mut().unwrap().insert(field.into(), Value::Null);
            if field == "torch_dtype" {
                corrupt.pointer_mut(parent).unwrap()["dtype"] = serde_json::json!("int16");
            }
            assert!(check(&corrupt).is_err(), "accepted explicit null at {pointer}");
            assert!(parse_storage_map("quantize_config.json", &corrupt["tensor_storage"]).is_err(),
                "legacy parser accepted explicit null at {pointer}");
        }
    }

    #[test]
    fn scalar_and_vector_markers_derive_the_same_module() {
        let scalar = derive_storage_map(&projection("e.gate_proj", 256, 512, 4, &[])).unwrap();
        let vector = derive_storage_map(&projection("e.gate_proj", 256, 512, 4, &[1])).unwrap();
        let (a, b) = (&scalar["e.gate_proj"], &vector["e.gate_proj"]);
        assert_eq!((a.bits, a.input_features, a.output_features), (4, 512, 256));
        assert_eq!((b.bits, b.input_features, b.output_features), (4, 512, 256));
        assert_eq!(b.tensors["mcg"].shape, [1]);
        // Native tensors are not EXL3 modules.
        let mut headers = projection("e.up_proj", 256, 512, 3, &[1]);
        headers.push(header("e.norm.weight", DType::Bf16, &[512]));
        assert_eq!(derive_storage_map(&headers).unwrap().keys().collect::<Vec<_>>(), ["e.up_proj"]);
    }

    #[test]
    fn unsupported_variants_name_the_tensor() {
        let mut mul1 = projection("p", 32, 64, 3, &[]);
        mul1[3].name = "p.mul1".into();
        let mut packed = projection("p", 32, 64, 3, &[]);
        packed[1] = header("p.su", DType::I16, &[4]);
        let three_inst: Vec<_> = projection("p", 32, 64, 3, &[]).into_iter().take(3).collect();
        let mut wide = projection("p", 32, 64, 3, &[]);
        wide[3] = header("p.mcg", DType::I32, &[2]);
        let mut bias = projection("p", 32, 64, 3, &[]);
        bias.push(header("p.bias", DType::F16, &[32]));
        let orphan = vec![header("p.svh", DType::F16, &[32])];
        for (headers, tensor, text) in [
            ({ mul1.push(header("p.mcg", DType::I32, &[])); mul1 }, "p.mul1", "multiple EXL3 codebook markers"),
            (packed, "p.su", "packed EXL3 sign bitfield"),
            (three_inst, "p.trellis", "3INST codebook"),
            (wide, "p.mcg", "expected i32 [] or [1]"),
            (bias, "p.bias", "projection bias"),
            (orphan, "p.svh", "without a trellis"),
        ] {
            let error = derive_storage_map(&headers).unwrap_err();
            let (Exl3StorageError::Malformed { tensor: named, .. } | Exl3StorageError::Unsupported { tensor: named, .. }) =
                &error else { panic!("{error}") };
            assert_eq!(named, tensor, "{error}");
            assert!(error.to_string().contains(text), "{error}");
        }
    }

    /// A storage entry names a code only on a FITQ module.
    #[test]
    fn only_fitq_storage_entries_name_a_code() {
        let mut entry = gptqmodel_entry("m.up_proj", 4, 512, 256, serde_json::json!([]));
        entry["codebook"] = serde_json::json!("mcg");
        assert!(parse_storage_map("q", &serde_json::json!({"m.up_proj": entry})).unwrap_err().to_string()
            .contains("only FITQ entries name a code"));
    }

    #[test]
    fn fitq_storage_codes_require_a_fitq_marker() {
        for marker in ["mcg", "mul1"] {
            let mut headers = projection("p", 256, 512, 4, &[]);
            headers[3].name = format!("p.{marker}");
            let mut modules = derive_storage_map(&headers).unwrap();
            for code in ["fitq_t4", "fitq_plain8", "fitq_q3k4p5", "fitq_q3k5", "fitq_q3k5p5", "fitq_t6", "fitq_fq2"] {
                let metadata = serde_json::json!({"tensor_storage":{"p":{"codebook":code}}});
                let error = adopt_declared_codes(&mut modules, &metadata).unwrap_err().to_string();
                assert!(error.contains("only FITQ entries name a code"), "{error}");
            }
        }
    }

    /// One MC-FITQ projection: the EXL3 members, a `.fitq` marker and `fitq_srow`.
    /// A FITQ projection as formats 2 and 3 store it: sign records in rows of 128.
    fn fitq_projection(stem: &str, n: usize, k: usize, bits: usize) -> Vec<SafetensorsTensorMetadata> {
        let mut headers = projection(stem, n, k, bits, &[]);
        headers[3].name = format!("{stem}.fitq");
        for h in headers.iter_mut().filter(|h| h.name.ends_with(".suh") || h.name.ends_with(".svh")) {
            h.shape = vec![h.shape[0] / 128, 128];
        }
        headers.push(header(&format!("{stem}.fitq_srow"), DType::F16, &[n]));
        headers
    }

    #[test]
    fn fitq_srow_width_comes_from_the_headers_and_must_match_the_export() {
        let mut headers = fitq_projection("core.q_proj", 256, 512, 4);
        let row = headers.iter_mut().find(|t| t.name.ends_with(".fitq_srow")).unwrap();
        row.dtype = DType::F32;
        assert!(derive_storage_map(&headers).is_err());
        headers.iter_mut().find(|t| t.name.ends_with(".fitq_srow")).unwrap().byte_length = 4 * 256;
        let modules = derive_storage_map(&headers).unwrap();
        let book = modules["core.q_proj"].codebook;
        assert_eq!(book, Exl3Codebook::FitqF32);
        assert_eq!(book.native_name(4), "fitq_t4");
        assert_eq!(book.row_scale_bytes(256), 1024);
        let legacy = serde_json::json!({"codebook":"fitq"});
        let native = serde_json::json!({"codebook":"fitq","fitq_srow_bytes":4});
        book.check_aot_manifest(&native).unwrap();
        assert!(book.check_aot_manifest(&legacy).is_err());
        assert!(Exl3Codebook::Fitq.check_aot_manifest(&native).is_err());
        let second = derive_storage_map(&fitq_projection("core.v_proj", 256, 512, 4)).unwrap();
        let stated = serde_json::json!({"fitq_format":3});
        assert!(check_fitq_format(&stated, modules.iter().chain(&second)).unwrap_err().contains("mixed FITQ"));
        assert!(check_fitq_format(&legacy, &modules).unwrap_err().contains("declares no fitq_format"));
        check_fitq_format(&serde_json::json!({"fitq_format":3}), &modules).unwrap();
        assert!(check_fitq_format(&serde_json::json!({"fitq_format":2}), &modules).is_err());
        let mut flat = fitq_projection("core.q_proj", 256, 512, 4);
        flat.iter_mut().find(|t| t.name.ends_with(".suh")).unwrap().shape = vec![512];
        assert!(derive_storage_map(&flat).unwrap_err().to_string().contains("flat FITQ signs"));
    }

    #[test]
    fn fitq_modules_carry_their_row_scale_and_fail_closed() {
        for (bits, code) in [(4, "fitq_t4"), (FITQ_Q4K6, "fitq_q4k6"), (8, "fitq_plain8")] {
            let stem = "core.q_proj";
            let headers = fitq_projection(stem, 256, 512, bits);
            assert_eq!(headers[0].shape, [512 / 16, 256 / 16, trellis_width(bits)]);
            let map = derive_storage_map(&headers).unwrap();
            let module = &map[stem];
            assert_eq!((module.codebook, module.bits), (Exl3Codebook::Fitq, bits));
            assert_eq!(module.tensors.keys().map(String::as_str).collect::<Vec<_>>(),
                ["fitq", "fitq_srow", "suh", "svh", "trellis"]);
            assert_eq!(module.tensors["fitq_srow"], Exl3StoredTensor { dtype: DType::F16, shape: vec![256] });
            assert_eq!(module.codebook.native_name(bits), code);
            assert_eq!(module.codebook.marker_value(bits), bits as u32);
            assert_eq!(module.codebook.row_scale_bytes(256), 512);
        }
        // MCG and MUL1 keep their names, marker payloads and extents.
        for (codebook, name) in [(Exl3Codebook::Mcg, "mcg"), (Exl3Codebook::Mul1, "mul1")] {
            for bits in 1..=8 {
                assert_eq!(codebook.native_name(bits), name);
                assert_eq!(codebook.marker_value(bits), codebook.multiplier());
            }
            assert_eq!(codebook.row_scale_bytes(4096), 0);
        }
        assert_eq!(Exl3Codebook::Fitq.native_name(5), "fitq");
        assert_eq!(Exl3Codebook::Fitq.package_name("glm", &[3, 4]), "exl3-glm-k34-fitq");
        let detail = Exl3Codebook::Fitq.missing_package_detail("glmf", &FITQ_SPLIT_TIERS, "rtx-tp2", &[]);
        assert!(detail.ends_with("export and install exl3-glmf-k4q4k6-fitq with --codebook fitq)"), "{detail}");
        assert!(!detail.contains("decode"), "{detail}");
        assert!(Exl3Codebook::Fitq.check_aot_manifest(&serde_json::json!({"codebook": "mul1"})).is_err());
        assert!(Exl3Codebook::Mul1.check_aot_manifest(&serde_json::json!({"codebook": "fitq"})).is_err());

        let missing_scale: Vec<_> = fitq_projection("p", 256, 512, 6).into_iter().take(4).collect();
        let mut both = fitq_projection("p", 256, 512, 6);
        both.push(header("p.mul1", DType::I32, &[]));
        let undefined_width = fitq_projection("p", 256, 512, 7);
        for bits in [2, 3] {
            for stem in ["p", "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj",
                "model.layers.0.mlp.shared_expert.up_proj", "model.layers.0.mlp.experts.gate_up_proj"] {
                let error = derive_storage_map(&fitq_projection(stem, 256, 512, bits)).unwrap_err();
                let Exl3StorageError::Unsupported { tensor, .. } = &error else { panic!("{error}") };
                assert_eq!(tensor, &format!("{stem}.fitq"), "{error}");
                assert!(error.to_string().contains(&format!("Kfq{bits} outside routed experts")), "{error}");
            }
        }
        let mut wrong_scale = fitq_projection("p", 256, 512, 6);
        wrong_scale[4] = header("p.fitq_srow", DType::F16, &[512]);
        let mut stray_scale = projection("p", 256, 512, 6, &[]);
        stray_scale.push(header("p.fitq_srow", DType::F16, &[256]));
        for (headers, tensor, text) in [
            (missing_scale, "p.fitq_srow", "missing FITQ row scale"),
            (both, "p.fitq", "multiple EXL3 codebook markers"),
            (undefined_width, "p.fitq", "FITQ codebook at K7"),
            (wrong_scale, "p.fitq_srow", "expected f16 [256]"),
            (stray_scale, "p.fitq_srow", "unexpected member"),
        ] {
            let error = derive_storage_map(&headers).unwrap_err();
            let (Exl3StorageError::Malformed { tensor: named, .. } | Exl3StorageError::Unsupported { tensor: named, .. }) =
                &error else { panic!("{error}") };
            assert_eq!(named, tensor, "{error}");
            assert!(error.to_string().contains(text), "{error}");
        }
    }

    #[test]
    fn fitq_q4k6_comes_from_the_storage_map_in_the_dense_core() {
        let code = Exl3Codebook::Fitq.native_name(FITQ_Q4K6);
        assert_eq!(fitq_declared_key(code), Some(FITQ_Q4K6));
        assert_eq!(fitq_srow_header_bytes(FITQ_Q4K6), 0);
        assert_eq!((trellis_width(FITQ_Q4K6), core_width(FITQ_Q4K6), trellis_bytes(512, 256, FITQ_Q4K6)), (96, 6, 512 * 256 * 6 / 8));
        assert_eq!(bits_tag(FITQ_Q4K6), "q4k6");
        assert!(declares_bits(&serde_json::json!(6), FITQ_Q4K6) && !declares_bits(&serde_json::json!(1046), FITQ_Q4K6));
        let path = std::path::Path::new("quantize_config.json");
        for stem in ["model.layers.0.self_attn.q_proj", "lm_head", "model.layers.0.mlp.experts.7.down_proj"] {
            let mut map = derive_storage_map(&fitq_projection(stem, 256, 512, 6)).unwrap();
            assert_eq!(map[stem].bits, FITQ_Q4K6);
            let entry = |code: &str| serde_json::json!({"quant_format": "exl3", "bits_per_weight": 6, "codebook": code,
                "stored_tensors": {
                    format!("{stem}.trellis"): {"torch_dtype": "int16", "shape": [32, 16, 96]},
                    format!("{stem}.suh"): {"torch_dtype": "float16", "shape": [4, 128]},
                    format!("{stem}.svh"): {"torch_dtype": "float16", "shape": [2, 128]},
                    format!("{stem}.fitq"): {"torch_dtype": "int32", "shape": []},
                    format!("{stem}.fitq_srow"): {"torch_dtype": "float16", "shape": [256]}},
                "rotation": {"input": 128, "output": 128}});
            let parse = |code: &str, derived: Option<&Exl3StorageMap>| parse_storage_metadata(path,
                &serde_json::to_vec(&serde_json::json!({"bits": 6, (FITQ_FORMAT_KEY): 2, "tensor_storage": {stem: entry(code)}}))
                    .unwrap(), derived);
            for derived in [None, Some(&map)] {
                assert_eq!(parse(code, derived).unwrap()["tensor_storage"], serde_json::json!({stem: {"codebook": code}}));
            }
            assert!(parse("fitq_t6", Some(&map)).is_err());
            let error = format!("{:#}", parse("fitq_q5k6", Some(&map)).unwrap_err());
            assert!(error.contains("fitq_q5k6") && error.contains("disagrees with the Kq4k6 FITQ headers"), "{error}");
            let declared = parse_storage_map("quantize_config.json", &serde_json::json!({stem: entry(code)})).unwrap();
            assert_eq!(declared[stem].bits, FITQ_Q4K6);
            verify_storage_map("quantize_config.json", &declared, &map).unwrap();
            let parsed = parse(code, Some(&map)).unwrap();
            adopt_declared_codes(&mut map, &parsed).unwrap();
            assert_eq!(map[stem].bits, FITQ_Q4K6);
        }
        // The name on another tile width, or on a module of another codebook, fails closed.
        let declared = serde_json::json!({"tensor_storage": {"p": {"codebook": code}}});
        for bits in [4, 8] {
            let mut other = derive_storage_map(&fitq_projection("p", 256, 512, bits)).unwrap();
            let error = adopt_declared_codes(&mut other, &declared).unwrap_err().to_string();
            assert!(error.contains(&format!("disagrees with the K{bits}")), "{error}");
        }
        let mut mcg = derive_storage_map(&projection("p", 256, 512, 6, &[])).unwrap();
        assert!(adopt_declared_codes(&mut mcg, &declared).is_err());
    }

    fn gptqmodel_entry(stem: &str, bits: usize, k: usize, n: usize, mcg: Value) -> Value {
        serde_json::json!({"quant_format": "exl3", "bits_per_weight": bits, "mcg_multiplier": 3417055213u64,
            "stored_tensors": {
                format!("{stem}.trellis"): {"torch_dtype": "int16", "shape": [k / 16, n / 16, 16 * bits]},
                format!("{stem}.suh"): {"torch_dtype": "float16", "shape": [k]},
                format!("{stem}.svh"): {"torch_dtype": "float16", "shape": [n]},
                format!("{stem}.mcg"): {"torch_dtype": "int32", "shape": mcg}}})
    }

    #[test]
    fn unlabeled_trellis_maps_cross_check_headers_without_skipping_modules() {
        let derived = derive_storage_map(&projection("m.up_proj", 256, 512, 4, &[])).unwrap();
        let mut entry = gptqmodel_entry("m.up_proj", 4, 512, 256, serde_json::json!([]));
        entry.as_object_mut().unwrap().remove("quant_format");
        let document = serde_json::json!({"tensor_storage": {"m.up_proj": entry, "m.norm": {}}});
        let check = |document: &Value| parse_storage_metadata(std::path::Path::new("quantize_config.json"),
            &serde_json::to_vec(document).unwrap(), Some(&derived));
        check(&document).unwrap();
        let parsed = parse_storage_map("quantize_config.json", &document["tensor_storage"]).unwrap();
        verify_storage_map("quantize_config.json", &parsed, &derived).unwrap();
        assert_eq!(parsed.len(), 1);
        for pointer in ["/stored_tensors/m.up_proj.trellis/shape/2", "/bits_per_weight"] {
            let mut corrupt = document.clone();
            *corrupt["tensor_storage"]["m.up_proj"].pointer_mut(pointer).unwrap() = serde_json::json!(3);
            let error = format!("{:#}", check(&corrupt).unwrap_err());
            assert!(error.contains("m.up_proj"), "{error}");
            assert!(parse_storage_map("quantize_config.json", &corrupt["tensor_storage"])
                .and_then(|map| verify_storage_map("quantize_config.json", &map, &derived)).is_err());
        }
        let mut missing = document;
        missing["tensor_storage"]["m.up_proj"]["stored_tensors"].as_object_mut().unwrap().remove("m.up_proj.trellis");
        let error = format!("{:#}", check(&missing).unwrap_err());
        assert!(error.contains("m.up_proj"), "{error}");
    }

    /// Sign shapes, storage records and the declared format must agree: formats 2 and 3 state both widths in the
    /// shapes and the records, which must be 128 (a wider FITQ rotation is a technical limit of this build); flat FITQ
    /// signs (format 1.0, retired) and anything in between are refused.
    #[test]
    fn fitq_rotation_widths_come_from_the_declared_format_shapes_and_records() {
        let stem = "model.layers.0.self_attn.q_a_proj";
        let path = std::path::Path::new("quantize_config.json");
        // (suh, svh) shapes of a K 4096 x N 256 matrix, its record, and the package's format key.
        let load = |suh: &[usize], svh: &[usize], record: Option<Value>, format: Option<Value>| -> Result<(), String> {
            let mut headers = fitq_projection(stem, 256, 4096, 8);
            for (suffix, shape) in [("suh", suh), ("svh", svh)] {
                headers.iter_mut().find(|h| h.name == format!("{stem}.{suffix}")).unwrap().shape = shape.to_vec();
            }
            let derived = derive_storage_map(&headers).map_err(|e| e.to_string())?;
            let mut entry = serde_json::json!({"quant_format": "exl3", "bits_per_weight": 8, "codebook": "fitq_plain8",
                "stored_tensors": {
                    format!("{stem}.trellis"): {"torch_dtype": "int16", "shape": [256, 16, 128]},
                    format!("{stem}.suh"): {"torch_dtype": "float16", "shape": suh},
                    format!("{stem}.svh"): {"torch_dtype": "float16", "shape": svh},
                    format!("{stem}.fitq"): {"torch_dtype": "int32", "shape": []},
                    format!("{stem}.fitq_srow"): {"torch_dtype": "float16", "shape": [256]}}});
            if let Some(record) = record { entry["rotation"] = record; }
            let mut document = serde_json::json!({"bits": 8, "tensor_storage": {stem: entry.clone()}});
            if let Some(format) = format { document[FITQ_FORMAT_KEY] = format; }
            parse_storage_metadata(path, &serde_json::to_vec(&document).unwrap(), Some(&derived)).map_err(|e| format!("{e:#}"))?;
            assert_eq!(parse_storage_map("q", &serde_json::json!({stem: entry})).unwrap(), derived);
            Ok(())
        };
        let record = |input: usize, output: usize| Some(serde_json::json!({"input": input, "output": output}));
        let two = || Some(serde_json::json!(2));
        assert!(load(&[4096], &[256], None, None).unwrap_err().contains("flat FITQ signs"), "format 1.0");
        assert_eq!(load(&[32, 128], &[2, 128], record(128, 128), two()), Ok(()));
        for width in [256, 512, 2048, 4096] {
            let error = load(&[4096 / width, width], &[2, 128], record(width, 128), two()).unwrap_err();
            assert!(error.contains(&format!("FITQ input rotation of {width}: CuteAFD runs 128-wide input rotations only \
                (technical limit)")), "{width}: {error}");
        }
        for (case, result, reason) in [
            ("no record", load(&[32, 128], &[2, 128], None, two()), "states no rotation"),
            ("another record", load(&[32, 128], &[2, 128], record(4096, 128), two()), "disagrees with the sign records"),
            ("half a record", load(&[32, 128], &[2, 128], Some(serde_json::json!({"input": 128})), two()), "disagrees"),
            ("a lost format key", load(&[32, 128], &[2, 128], record(128, 128), None), "declares no fitq_format"),
            ("flat signs in format 2", load(&[4096], &[256], None, two()), "flat FITQ signs"),
            ("a record on flat signs", load(&[4096], &[256], record(128, 128), two()), "flat FITQ signs"),
            ("a flat output", load(&[32, 128], &[256], None, two()), "flat FITQ signs"),
            ("a flat input", load(&[4096], &[2, 128], None, two()), "flat FITQ signs"),
            ("another format", load(&[32, 128], &[2, 128], record(128, 128), Some(serde_json::json!(4))),
                "is not a format this build reads"),
            ("F16 in format 3", load(&[32, 128], &[2, 128], record(128, 128), Some(serde_json::json!(3))), "requires F32"),
            ("a wide output", load(&[32, 128], &[1, 256], record(128, 256), two()),
                "FITQ output rotation of 256: CuteAFD runs 128-wide output rotations only (technical limit)"),
            ("no power of two", load(&[4, 1024 + 512], &[2, 128], None, two()), "FITQ signs of shape"),
            ("a width below 128", load(&[64, 64], &[2, 128], record(64, 128), two()), "FITQ input rotation of 64"),
        ] {
            let error = result.expect_err(case);
            assert!(error.contains(reason), "{case}: {error}");
        }
    }

    /// A checkpoint without a storage map declares its format in `config.json` alone: only formats 2 and 3, and only
    /// beside the FITQ codebook.
    #[test]
    fn a_config_alone_declares_fitq_formats_beside_codebook_fitq_only() {
        let check = |codebook: Option<&str>, format: Value| {
            let mut config = serde_json::json!({"quant_method": "exl3", "bits": 4, FITQ_FORMAT_KEY: format});
            if let Some(codebook) = codebook { config["codebook"] = codebook.into(); }
            check_quantization_config(&config)
        };
        check(Some("fitq"), serde_json::json!(2)).unwrap();
        check(Some("fitq"), serde_json::json!(3)).unwrap();
        for (codebook, format) in [(Some("fitq"), serde_json::json!(1)), (Some("fitq"), serde_json::json!(4)), (Some("fitq"), serde_json::json!("2")),
            (Some("mcg"), serde_json::json!(2)), (Some("mul1"), serde_json::json!(2)), (None, serde_json::json!(2))] {
            let error = check(codebook, format.clone()).expect_err(&format!("{codebook:?} {format}")).to_string();
            assert!(error.contains(FITQ_FORMAT_KEY) && error.contains("format 2 or 3 of codebook fitq"), "{error}");
        }
    }

    #[test]
    fn mul1_headers_and_declared_multiplier_agree() {
        let mut headers = projection("core.q_proj", 256, 128, 6, &[]);
        headers[3].name = "core.q_proj.mul1".into();
        let derived = derive_storage_map(&headers).unwrap();
        assert_eq!(derived["core.q_proj"].codebook, Exl3Codebook::Mul1);
        let mut entry = gptqmodel_entry("core.q_proj", 6, 128, 256, serde_json::json!([]));
        let object = entry.as_object_mut().unwrap();
        object.remove("mcg_multiplier");
        object.insert("mul1_multiplier".into(), serde_json::json!(EXL3_MUL1_MULTIPLIER));
        let tensors = object["stored_tensors"].as_object().unwrap().clone();
        let mut tensors = tensors;
        let marker = tensors.remove("core.q_proj.mcg").unwrap();
        tensors.insert("core.q_proj.mul1".into(), marker);
        object.insert("stored_tensors".into(), Value::Object(tensors));
        let map = serde_json::json!({"core.q_proj": entry});
        let declared = parse_storage_map("q", &map).unwrap();
        verify_storage_map("q", &declared, &derived).unwrap();
        let mut corrupt = map.clone();
        corrupt["core.q_proj"]["mul1_multiplier"] = serde_json::json!(1);
        assert!(parse_storage_map("q", &corrupt).unwrap_err().to_string().contains("MUL1 multiplier"));
        let mut wrong_book = map;
        wrong_book["core.q_proj"].as_object_mut().unwrap().remove("mul1_multiplier");
        wrong_book["core.q_proj"]["mcg_multiplier"] = serde_json::json!(EXL3_MCG_MULTIPLIER);
        assert!(parse_storage_map("q", &wrong_book).unwrap_err().to_string().contains("disagrees"));
    }

    #[test]
    fn declared_maps_agree_with_headers_or_name_the_module() {
        let derived = derive_storage_map(&projection("m.up_proj", 256, 512, 4, &[1])).unwrap();
        // exllamav3's own spelling, with n_bytes and an unquantized module.
        let exllamav3 = serde_json::json!({
            "m.up_proj": {"quant_format": "exl3", "bits_per_weight": 4, "mcg_multiplier": 3417055213u64,
                "stored_tensors": {
                    "m.up_proj.trellis": {"dtype": "torch.int16", "n_bytes": 65536, "shape": [32, 16, 64]},
                    "m.up_proj.suh": {"dtype": "torch.float16", "n_bytes": 1024, "shape": [512]},
                    "m.up_proj.svh": {"dtype": "torch.float16", "n_bytes": 512, "shape": [256]},
                    "m.up_proj.mcg": {"dtype": "torch.int32", "n_bytes": 4, "shape": [1]}}},
            "m.norm": {"stored_tensors": {"m.norm.weight": {"dtype": "torch.bfloat16", "n_bytes": 1024, "shape": [512]}}},
        });
        let declared = parse_storage_map("quantization_config.json", &exllamav3).unwrap();
        verify_storage_map("quantization_config.json", &declared, &derived).unwrap();
        // GPTQModel's spelling, but the map says the marker is a scalar.
        let gptq = serde_json::json!({"m.up_proj": gptqmodel_entry("m.up_proj", 4, 512, 256, serde_json::json!([]))});
        let declared = parse_storage_map("quantize_config.json", &gptq).unwrap();
        let error = verify_storage_map("quantize_config.json", &declared, &derived).unwrap_err();
        assert!(matches!(&error, Exl3StorageError::Mismatch { module, .. } if module == "m.up_proj"), "{error}");
        assert!(error.to_string().contains("mcg i32 []") && error.to_string().contains("mcg i32 [1]"), "{error}");
        // A different tier, a module the map lacks, a module the checkpoint lacks.
        let k3 = serde_json::json!({"m.up_proj": gptqmodel_entry("m.up_proj", 3, 512, 256, serde_json::json!([1]))});
        let error = parse_storage_map("quantize_config.json", &k3).and_then(|declared| {
            verify_storage_map("quantize_config.json", &declared, &derived)
        }).unwrap_err();
        assert!(error.to_string().contains("map K3") && error.to_string().contains("headers K4"), "{error}");
        let mut both = projection("m.up_proj", 256, 512, 4, &[1]);
        both.extend(projection("m.down_proj", 512, 256, 4, &[1]));
        let error = verify_storage_map("x", &derive_storage_map(&projection("m.up_proj", 256, 512, 4, &[1])).unwrap(),
            &derive_storage_map(&both).unwrap()).unwrap_err();
        assert!(matches!(&error, Exl3StorageError::Mismatch { module, detail, .. }
            if module == "m.down_proj" && detail.contains("does not list")), "{error}");
        let error = verify_storage_map("x", &derive_storage_map(&both).unwrap(), &derived).unwrap_err();
        assert!(error.to_string().contains("no such EXL3 tensors"), "{error}");
        // Map entries that disagree with themselves.
        let mut lying = gptqmodel_entry("m.up_proj", 3, 512, 256, serde_json::json!([1]));
        lying["bits_per_weight"] = serde_json::json!(4);
        let error = parse_storage_map("q", &serde_json::json!({"m.up_proj": lying})).unwrap_err();
        assert!(error.to_string().contains("bits_per_weight 4 but its trellis is K3"), "{error}");
        let mut multiplier = gptqmodel_entry("m.up_proj", 4, 512, 256, serde_json::json!([1]));
        multiplier["mcg_multiplier"] = serde_json::json!(1);
        let error = parse_storage_map("q", &serde_json::json!({"m.up_proj": multiplier})).unwrap_err();
        assert!(error.to_string().contains("MCG multiplier 1"), "{error}");
    }

    #[test]
    fn quantization_config_keys_name_the_unsupported_value() {
        let standard = serde_json::json!({"quant_method": "exl3", "version": "0.0.43", "bits": 4, "head_bits": 16,
            "codebook": "mcg", "calibration": {"rows": 250, "cols": 2048}, "out_scales": "auto",
            "scope": "routed_experts_only"});
        check_quantization_config(&standard).unwrap();
        let mut mul1 = standard.clone();
        mul1["codebook"] = serde_json::json!("mul1");
        check_quantization_config(&mul1).unwrap();
        assert_eq!(Exl3Codebook::Mcg.package_name("glm", &[4, 5]), "exl3-glm-k45");
        assert_eq!(Exl3Codebook::Mul1.package_name("glm", &[4, 5]), "exl3-glm-k45-mul1");
        for (key, value, text) in [
            ("codebook", serde_json::json!("3inst"), "MCG, MUL1 or FITQ codebook"),
            ("out_scales", serde_json::json!("always"), "storage contract"),
            ("bits", serde_json::json!(12), "1..=8"),
            ("quant_method", serde_json::json!("gptq"), "not an EXL3"),
            ("group_size", serde_json::json!(128), "storage contract"),
        ] {
            let mut config = standard.clone();
            config[key] = value;
            let error = check_quantization_config(&config).unwrap_err();
            assert!(matches!(&error, Exl3StorageError::Config { key: named, .. } if named == key), "{error}");
            assert!(error.to_string().contains(text), "{error}");
        }
    }

    #[test]
    fn mul1_k2p5_is_keyed_25_with_forty_int16_tiles_on_routed_experts_only() {
        let stem = "layers.18.ffn.experts.0.w3";
        let headers = vec![
            header(&format!("{stem}.trellis"), DType::I16, &[320, 144, 40]),
            header(&format!("{stem}.suh"), DType::F16, &[5120]),
            header(&format!("{stem}.svh"), DType::F16, &[2304]),
            header(&format!("{stem}.mul1"), DType::I32, &[]),
        ];
        let derived = derive_storage_map(&headers).unwrap();
        let module = &derived[stem];
        assert_eq!(module.codebook, Exl3Codebook::Mul1);
        assert_eq!(module.bits, EXL3_K2P5);
        assert_eq!((module.input_features, module.output_features), (5120, 2304));
        assert_eq!(trellis_width(EXL3_K2P5), 40);
        assert_eq!(tile_bytes(EXL3_K2P5), 80);
        assert_eq!(trellis_bytes(5120, 2304, EXL3_K2P5), 3_686_400);
        assert_eq!(core_width(EXL3_K2P5), 0);
        assert_eq!(bits_tag(EXL3_K2P5), "2p5");
        assert!(declares_bits(&serde_json::json!(2.5), EXL3_K2P5));
        assert!(!declares_bits(&serde_json::json!(25), EXL3_K2P5));
        assert!(!declares_bits(&serde_json::json!(3), EXL3_K2P5));
        assert_eq!(Exl3Codebook::Mul1.native_name(EXL3_K2P5), "mul1");
        assert_eq!(Exl3Codebook::Mul1.marker_value(EXL3_K2P5), EXL3_MUL1_MULTIPLIER as u32);
        assert_eq!(Exl3Codebook::Mul1.package_name("v41", &MUL1_K2P5_TIERS), "exl3-v41-k2p53-mul1");

        // Verbatim Mia DS4.1 tensor_storage entry shape for a K=2.5 MUL1 expert.
        let entry = serde_json::json!({
            "quant_format": "exl3",
            "bits_per_weight": 2.5,
            "mul1_multiplier": EXL3_MUL1_MULTIPLIER,
            "stored_tensors": {
                format!("{stem}.suh"): {"shape": [5120], "n_bytes": 10240, "dtype": "torch.float16", "torch_dtype": "float16"},
                format!("{stem}.svh"): {"shape": [2304], "n_bytes": 4608, "dtype": "torch.float16", "torch_dtype": "float16"},
                format!("{stem}.mul1"): {"shape": [], "n_bytes": 4, "dtype": "torch.int32", "torch_dtype": "int32"},
                format!("{stem}.trellis"): {"shape": [320, 144, 40], "n_bytes": 3686400, "dtype": "torch.int16", "torch_dtype": "int16"},
            }
        });
        let declared = parse_storage_map("quantization_config.json", &serde_json::json!({stem: entry.clone()})).unwrap();
        verify_storage_map("quantization_config.json", &declared, &derived).unwrap();
        let meta_doc = serde_json::json!({
            "quant_method": "exl3", "version": "1.7.1", "bits": 2.92, "codebook": "mul1",
            "tensor_storage": {stem: entry.clone()},
        });
        let parsed = parse_storage_metadata(
            std::path::Path::new("quantization_config.json"),
            &serde_json::to_vec(&meta_doc).unwrap(),
            Some(&derived),
        ).unwrap();
        assert_eq!(parsed["bits"], serde_json::json!(2.92));

        // Mismatched declared bits_per_weight fails closed.
        let mut wrong_bpw = entry;
        wrong_bpw["bits_per_weight"] = serde_json::json!(3);
        assert!(parse_storage_map("quantization_config.json", &serde_json::json!({stem: wrong_bpw}))
            .unwrap_err().to_string().contains("bits_per_weight 3 but its trellis is K2p5"));

        // Non-routed MUL1 w=40 fails closed.
        for dense in ["layers.0.attn.wq_a", "layers.0.ffn.shared_experts.w1", "head"] {
            let dense_headers = vec![
                header(&format!("{dense}.trellis"), DType::I16, &[320, 80, 40]),
                header(&format!("{dense}.suh"), DType::F16, &[5120]),
                header(&format!("{dense}.svh"), DType::F16, &[1280]),
                header(&format!("{dense}.mul1"), DType::I32, &[]),
            ];
            let err = derive_storage_map(&dense_headers).unwrap_err().to_string();
            assert!(err.contains("outside routed experts"), "{dense}: {err}");
        }

        // MCG w=40 stays refused even on a routed expert.
        let mut mcg_headers = headers;
        mcg_headers[3].name = format!("{stem}.mcg");
        let err = derive_storage_map(&mcg_headers).unwrap_err().to_string();
        assert!(err.contains("last dim 40"), "{err}");
    }

    #[test]
    fn exllamav3_v171_avg_bits_and_original_quantization_config_validate() {
        let mia_min = serde_json::json!({
            "quant_method": "exl3",
            "version": "1.7.1",
            "head_bits": 6,
            "calibration": {"rows": 283, "cols": 4096},
            "out_scales": "auto",
            "codebook": "mul1",
            "original_quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "mtp_bits": 4,
            "avg_bits": 2.92
        });
        check_quantization_config(&mia_min).unwrap();
        let mut mia_max = mia_min.clone();
        mia_max["mtp_bits"] = serde_json::json!(3);
        mia_max["avg_bits"] = serde_json::json!(2.53);
        check_quantization_config(&mia_max).unwrap();

        // Both bits and avg_bits agreeing is valid; disagreeing fails closed.
        let mut both_equal = mia_min.clone();
        both_equal["bits"] = serde_json::json!(2.92);
        check_quantization_config(&both_equal).unwrap();

        let mut conflict = mia_min.clone();
        conflict["bits"] = serde_json::json!(3.0);
        let err = check_quantization_config(&conflict).unwrap_err().to_string();
        assert!(err.contains("avg_bits") && err.contains("disagrees"), "{err}");

        // Missing both bits and avg_bits fails closed.
        let mut missing = mia_min.clone();
        missing.as_object_mut().unwrap().remove("avg_bits");
        assert!(check_quantization_config(&missing).is_err());

        // Out-of-range avg_bits and non-object original_quantization_config fail closed.
        let mut bad_rate = mia_min.clone();
        bad_rate["avg_bits"] = serde_json::json!(0.5);
        assert!(check_quantization_config(&bad_rate).is_err());
        let mut bad_orig = mia_min;
        bad_orig["original_quantization_config"] = serde_json::json!("fp8");
        let err = check_quantization_config(&bad_orig).unwrap_err().to_string();
        assert!(err.contains("original_quantization_config"), "{err}");
    }
}
