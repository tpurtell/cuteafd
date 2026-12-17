//! Shared SM120 adaptive fused MUL1 dense decode contract (`W4A16FusedMul1Decode`, ABI v16).
//!
//! Mirrors `third_party/sparkinfer/b12x/integration/cuteafd/v41_mul1_decode.py` and
//! `b12x/gemm/trellis_linear/_v41_mul1_fused.py` in pure Rust so planner admission,
//! `programs-check`, and runtime loaders validate `families.dense_trellis_k6.mul1_programs`
//! identically and fail closed on any ABI, policy, geometry, or scratch drift.
use crate::programs::Programs;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Package prefix shared by every `dense_trellis_k6` program; `mul1_programs` omits it.
pub const PREFIX: &str = "dense_trellis_k6_";
/// Full-name prefix reserved for non-V4.1 fused MUL1 dense decode programs.
pub const MUL1_PROGRAM_PREFIX: &str = "dense_trellis_k6_mul1_";
/// ABI version exported by `v41_mul1_decode.compile_v41_mul1_fused_aot`.
pub const FUSED_DECODE_ABI_VERSION: u64 = 16;
/// Row capacity of each compiled SM120 fused MUL1 decode program (`exact_row_cap = 128`).
pub const FUSED_DECODE_ROWS: usize = 128;
/// Required 64 KiB alignment of `x_rot` and `partial` planes.
pub const FUSED_DECODE_SCRATCH_ALIGN: usize = 65_536;
/// Required alignment of the `partial` plane inside the scratch backing.
pub const FUSED_DECODE_PARTIAL_ALIGN: usize = 256;
/// Padded counter stride (64 int32s = 256 bytes) preventing L2 partition false sharing.
pub const FUSED_DECODE_COUNTER_STRIDE_BYTES: usize = 256;

/// Exact operand order for `bf16` / `f32` fused MUL1 decode (`svh` present).
pub const FUSED_DECODE_POINTERS: [&str; 8] = [
    "x",
    "suh",
    "x_rot",
    "payload",
    "svh",
    "partial",
    "counters",
    "output",
];
/// Exact operand order for `raw_f32` fused MUL1 decode (`svh` omitted).
pub const FUSED_DECODE_RAW_POINTERS: [&str; 7] = [
    "x",
    "suh",
    "x_rot",
    "payload",
    "partial",
    "counters",
    "output",
];
/// Exact operand order for `bf16` / `f32` live-row fused MUL1 decode.
pub const FUSED_DECODE_LIVE_POINTERS: [&str; 9] = [
    "x",
    "suh",
    "x_rot",
    "payload",
    "svh",
    "partial",
    "counters",
    "output",
    "live_rows_ptr",
];
/// Exact operand order for `raw_f32` live-row fused MUL1 decode.
pub const FUSED_DECODE_RAW_LIVE_POINTERS: [&str; 8] = [
    "x",
    "suh",
    "x_rot",
    "payload",
    "partial",
    "counters",
    "output",
    "live_rows_ptr",
];
/// Exact scalar order for every ABI v16 fused MUL1 decode program.
pub const FUSED_DECODE_SCALARS: [&str; 2] = ["rows", "cta_limit"];

/// Output dtype / egress mode supported by ABI v16 fused MUL1 decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mul1Output {
    /// Post-egress BF16 (`H128 + svh` fused into output store).
    Bf16,
    /// Post-egress F32 (`H128 + svh` fused into F32 logits store, e.g. LM heads).
    F32,
    /// Pre-egress unrotated F32 partial (`svh` omitted, for TP2 reduce + external `trellis_output`).
    RawF32,
}

impl Mul1Output {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::RawF32 => "raw_f32",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bf16" => Some(Self::Bf16),
            "f32" => Some(Self::F32),
            "raw_f32" => Some(Self::RawF32),
            _ => None,
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 | Self::RawF32 => 4,
        }
    }

    pub fn has_svh(self) -> bool {
        !matches!(self, Self::RawF32)
    }

    pub fn pointers(self, live: bool) -> &'static [&'static str] {
        match (self.has_svh(), live) {
            (true, false) => &FUSED_DECODE_POINTERS,
            (true, true) => &FUSED_DECODE_LIVE_POINTERS,
            (false, false) => &FUSED_DECODE_RAW_POINTERS,
            (false, true) => &FUSED_DECODE_RAW_LIVE_POINTERS,
        }
    }
}

/// Parsed identity of one `mul1_programs` stem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mul1DecodeKey {
    pub k: usize,
    pub n: usize,
    pub bits: usize,
    pub side: usize,
    pub output: Mul1Output,
    pub live: bool,
}

impl Mul1DecodeKey {
    pub fn stem(self) -> String {
        let base = mul1_decode_stem(self.k, self.n, self.bits, self.side, self.output);
        if self.live {
            format!("{base}_live")
        } else {
            base
        }
    }

    pub fn full_name(self) -> String {
        format!("{PREFIX}{}", self.stem())
    }
}

/// Canonical stem (without `dense_trellis_k6_` prefix) for a non-V4.1 fused MUL1 decode program.
pub fn mul1_decode_stem(
    k: usize,
    n: usize,
    bits: usize,
    side: usize,
    output: Mul1Output,
) -> String {
    format!("mul1_decode_k{bits}_s{side}_i{k}_o{n}_{}", output.as_str())
}

/// Full manifest/runtime symbol name for a non-V4.1 fused MUL1 decode program.
pub fn mul1_decode_full_name(
    k: usize,
    n: usize,
    bits: usize,
    side: usize,
    output: Mul1Output,
) -> String {
    format!("{PREFIX}{}", mul1_decode_stem(k, n, bits, side, output))
}

/// Parse a `mul1_programs` stem (`mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}[_live]`).
pub fn parse_mul1_decode_stem(stem: &str) -> Option<Mul1DecodeKey> {
    let (core, live) = match stem.strip_suffix("_live") {
        Some(prefix) => (prefix, true),
        None => (stem, false),
    };
    let rest = core.strip_prefix("mul1_decode_k")?;
    let (bits_str, rest) = rest.split_once("_s")?;
    let (side_str, rest) = rest.split_once("_i")?;
    let (k_str, rest) = rest.split_once("_o")?;
    let (n_str, dtype_str) = rest.split_once('_')?;
    let bits: usize = bits_str.parse().ok()?;
    let side: usize = side_str.parse().ok()?;
    let k: usize = k_str.parse().ok()?;
    let n: usize = n_str.parse().ok()?;
    let output = Mul1Output::from_name(dtype_str)?;
    if !matches!(bits, 3 | 4 | 5 | 6 | 8)
        || !matches!(side, 1 | 2)
        || k == 0
        || k % 128 != 0
        || n == 0
        || n % 128 != 0
    {
        return None;
    }
    let key = Mul1DecodeKey {
        k,
        n,
        bits,
        side,
        output,
        live,
    };
    (key.stem() == stem).then_some(key)
}

/// Static per-shape SM120 decode policy (pure-Rust mirror of `v41_mul1_decode.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mul1FusedDecodePolicy {
    pub splits: usize,
    pub k_granularity: usize,
    pub pre_rot_thresh: usize,
    pub par_red_thresh: usize,
    pub mma_mode: &'static str,
}

impl Mul1FusedDecodePolicy {
    /// Element dtype of the `x_rot` scratch plane.
    pub fn x_rot_dtype(&self) -> &'static str {
        if self.mma_mode == "bf16_f32" {
            "bfloat16"
        } else {
            "float16"
        }
    }

    /// Exact `x_rot` plane bytes at capacity `cap` (`v41_fused_xrot_elems(cap, k, pre_rot_thresh) * 2`).
    pub fn x_rot_bytes(&self, cap: usize, k: usize) -> Result<usize> {
        ensure!(k > 0 && k % 128 == 0, "MUL1 fused decode k={k} must be a positive multiple of 128");
        if self.pre_rot_thresh >= cap {
            Ok(2)
        } else {
            cap.checked_mul(k)
                .and_then(|elems| elems.checked_mul(2))
                .with_context(|| format!("MUL1 fused decode x_rot_bytes overflow for cap={cap}, k={k}"))
        }
    }

    /// Exact `partial` plane bytes at capacity `cap` (`v41_fused_partial_floats(cap, n, splits, 8, 8) * 4`).
    pub fn partial_bytes(&self, cap: usize, n: usize) -> Result<usize> {
        ensure!(n > 0 && n % 128 == 0, "MUL1 fused decode n={n} must be a positive multiple of 128");
        if self.splits <= 1 {
            Ok(4)
        } else {
            (n / 128)
                .checked_mul(cap)
                .and_then(|v| v.checked_mul(self.splits))
                .and_then(|v| v.checked_mul(128 * 4))
                .with_context(|| {
                    format!(
                        "MUL1 fused decode partial_bytes overflow for cap={cap}, n={n}, splits={}",
                        self.splits
                    )
                })
        }
    }

    /// Maximum M-split multiplier (`max_ms` in `v41_mul1_decode.py:165`).
    pub fn max_m_split(&self, cap: usize) -> usize {
        if cap > 64 && self.par_red_thresh >= 65 {
            2
        } else {
            1
        }
    }

    /// Exact `counters` plane bytes at capacity `cap` (`v41_fused_counter_ints(n, splits, 8, 8, max_ms) * 4`).
    /// Strictly non-aliased and zero-initialized on creation (`counters_zero_on_create=true`).
    pub fn counter_bytes(&self, cap: usize, n: usize) -> Result<usize> {
        ensure!(n > 0 && n % 128 == 0, "MUL1 fused decode n={n} must be a positive multiple of 128");
        if self.splits <= 1 {
            Ok(4)
        } else {
            (n / 128)
                .checked_mul(self.max_m_split(cap))
                .and_then(|v| v.checked_mul(FUSED_DECODE_COUNTER_STRIDE_BYTES))
                .with_context(|| {
                    format!(
                        "MUL1 fused decode counter_bytes overflow for cap={cap}, n={n}, splits={}",
                        self.splits
                    )
                })
        }
    }
}

/// Mirror of `_v41_mul1_fused.default_v41_splits`.
pub fn default_splits(k: usize, n: usize) -> usize {
    let k128 = k / 128;
    let n128 = n / 128;
    if k128 == 0 || n128 == 0 || n128 >= 200 {
        return 1;
    }
    let max_s = k128.min(376 / n128);
    let mut best_s = 1;
    for s in 1..=max_s {
        if k128 % s == 0 {
            best_s = s;
        }
    }
    best_s
}

/// Mirror of `_v41_mul1_fused.default_pre_rot_thresh`.
pub fn default_pre_rot_thresh(n: usize) -> usize {
    let n128 = n / 128;
    if n128 >= 400 {
        2
    } else if n128 >= 40 {
        8
    } else {
        64
    }
}

/// Mirror of `_v41_mul1_fused.default_par_red_thresh`.
pub fn default_par_red_thresh(n: usize, splits: usize) -> usize {
    if splits <= 1 {
        return 64;
    }
    let n128 = n / 128;
    if n128 <= 20 {
        1
    } else if n128 <= 64 {
        8
    } else {
        64
    }
}

/// Static SM120 fused MUL1 decode policy for non-V4.1 projections (`mul1_programs`).
///
/// Vocabulary LM heads (`output == Mul1Output::F32`) use `mma_mode = "bf16_f32"` (matching
/// `v41_head` and eliminating FP16 dynamic-range overflow on large head activations with zero
/// weight-bandwidth penalty on memory-bound heads); other outputs use `"f16_f16_k128"`.
pub fn fused_decode_policy(
    k: usize,
    n: usize,
    bits: usize,
    side: usize,
    output: Mul1Output,
) -> Option<Mul1FusedDecodePolicy> {
    if !matches!(bits, 3 | 4 | 5 | 6 | 8)
        || !matches!(side, 1 | 2)
        || k == 0
        || k % 128 != 0
        || n == 0
        || n % 128 != 0
    {
        return None;
    }
    let splits = default_splits(k, n);
    let mma_mode = match output {
        Mul1Output::F32 => "bf16_f32",
        Mul1Output::Bf16 | Mul1Output::RawF32 => "f16_f16_k128",
    };
    Some(Mul1FusedDecodePolicy {
        splits,
        k_granularity: 128,
        pre_rot_thresh: default_pre_rot_thresh(n),
        par_red_thresh: default_par_red_thresh(n, splits),
        mma_mode,
    })
}

/// The non-V4.1 fused MUL1 dense decode programs listed in `core` (`families.dense_trellis_k6`),
/// returned as full program names (`dense_trellis_k6_<stem>`).
pub fn only_mul1(core: &Value) -> Result<BTreeSet<String>> {
    let Some(stated) = core.get("mul1_programs") else {
        return Ok(BTreeSet::new());
    };
    if stated.is_null() {
        return Ok(BTreeSet::new());
    }
    stated
        .as_array()
        .context("mul1_programs")?
        .iter()
        .map(|name| Ok(format!("{PREFIX}{}", name.as_str().context("mul1_programs name")?)))
        .collect()
}

fn scalar_kind_name(kind: u8) -> String {
    match kind {
        b'i' => "int32".into(),
        b'l' => "int64".into(),
        b'f' => "float32".into(),
        other => format!("unknown(0x{other:02x})"),
    }
}

fn validate_operands(full: &str, expected: &[&str], actual: &[&str]) -> Result<()> {
    if actual == expected {
        return Ok(());
    }
    if actual.len() == expected.len() {
        if let Some((idx, (&exp, &got))) = expected
            .iter()
            .zip(actual)
            .enumerate()
            .find(|(_, (e, g))| e != g)
        {
            bail!(
                "{full}: operand #{idx} mismatch: expected {exp}, got {got} (expected {expected:?}, got {actual:?})",
            );
        }
    }
    let missing: Vec<&str> = expected
        .iter()
        .copied()
        .filter(|name| !actual.contains(name))
        .collect();
    let unexpected: Vec<&str> = actual
        .iter()
        .copied()
        .filter(|name| !expected.contains(name))
        .collect();
    bail!(
        "{full}: operand count/name mismatch: expected {expected:?}, got {actual:?} (missing {missing:?}, unexpected {unexpected:?})",
    );
}

fn validate_scalars(
    full: &str,
    expected: &[&str],
    scalar_kinds: &[u8],
    scalar_names: Option<&[&str]>,
) -> Result<()> {
    if let Some(actual_names) = scalar_names {
        ensure!(
            actual_names.len() == scalar_kinds.len(),
            "{full}: scalar names ({}) and types ({}) length mismatch",
            actual_names.len(),
            scalar_kinds.len(),
        );
        for (&name, &kind) in actual_names.iter().zip(scalar_kinds) {
            ensure!(
                kind == b'i',
                "{full}: scalar {name} has type {}, expected int32",
                scalar_kind_name(kind),
            );
        }
        if actual_names.len() == expected.len() {
            if let Some((idx, (&exp, &got))) = expected
                .iter()
                .zip(actual_names)
                .enumerate()
                .find(|(_, (e, g))| e != g)
            {
                bail!(
                    "{full}: scalar #{idx} mismatch: expected {exp}, got {got} (expected {expected:?}, got {actual_names:?})",
                );
            }
        } else {
            let missing: Vec<&str> = expected
                .iter()
                .copied()
                .filter(|name| !actual_names.contains(name))
                .collect();
            let unexpected: Vec<&str> = actual_names
                .iter()
                .copied()
                .filter(|name| !expected.contains(name))
                .collect();
            bail!(
                "{full}: scalar count/name mismatch: expected {expected:?}, got {actual_names:?} (missing {missing:?}, unexpected {unexpected:?})",
            );
        }
    }
    ensure!(
        scalar_kinds.len() == expected.len() && scalar_kinds.iter().all(|&k| k == b'i'),
        "{full}: expected {} int32 scalars ({}), got {:?}",
        expected.len(),
        expected.join(", "),
        scalar_kinds,
    );
    Ok(())
}

/// Fail-closed validation of one ABI v16 fused MUL1 decode entry against its pure-Rust policy.
/// Returns the required non-aliased `counters` byte size.
#[allow(clippy::too_many_arguments)]
pub fn validate_fused_decode_contract(
    key: Mul1DecodeKey,
    full: &str,
    geometry: &Value,
    capacity_rows: u32,
    pointers: &[&str],
    scalar_kinds: &[u8],
    scalar_names: Option<&[&str]>,
    scratch: &HashMap<String, u64>,
) -> Result<usize> {
    let policy = fused_decode_policy(key.k, key.n, key.bits, key.side, key.output)
        .with_context(|| format!("{full}: invalid fused MUL1 decode geometry {key:?}"))?;
    let g = geometry;
    ensure!(
        g["abi_version"].as_u64() == Some(FUSED_DECODE_ABI_VERSION),
        "{full}: expected fused-decode abi_version={FUSED_DECODE_ABI_VERSION}, got {}",
        g["abi_version"]
    );
    ensure!(
        g["v41_mul1_fused"].as_bool() == Some(true),
        "{full}: expected v41_mul1_fused=true, got {}",
        g["v41_mul1_fused"]
    );
    ensure!(
        capacity_rows == FUSED_DECODE_ROWS as u32,
        "{full}: expected fused-decode capacity_rows={FUSED_DECODE_ROWS}, got {capacity_rows}"
    );
    ensure!(
        g["exact_row_cap"].as_u64() == Some(FUSED_DECODE_ROWS as u64),
        "{full}: expected exact_row_cap={FUSED_DECODE_ROWS}, got {}",
        g["exact_row_cap"]
    );
    ensure!(
        g["input_features"].as_u64() == Some(key.k as u64)
            && g["output_features"].as_u64() == Some(key.n as u64)
            && g["bits"].as_u64() == Some(key.bits as u64)
            && g["sharded_side"].as_u64() == Some(key.side as u64)
            && g["codebook"].as_str() == Some("mul1")
            && g["output_dtype"].as_str() == Some(key.output.as_str()),
        "{full}: fused-decode geometry mismatch for {key:?}: {g}"
    );
    let manifest_live = g.get("live_rows").and_then(Value::as_bool).unwrap_or(false);
    ensure!(
        manifest_live == key.live,
        "{full}: expected live_rows={}, got {}",
        key.live,
        g["live_rows"]
    );
    ensure!(
        g["splits"].as_u64() == Some(policy.splits as u64),
        "{full}: expected splits={}, got {}",
        policy.splits,
        g["splits"]
    );
    ensure!(
        g["k_granularity"].as_u64() == Some(policy.k_granularity as u64),
        "{full}: expected k_granularity={}, got {}",
        policy.k_granularity,
        g["k_granularity"]
    );
    ensure!(
        g["pre_rot_thresh"].as_u64() == Some(policy.pre_rot_thresh as u64),
        "{full}: expected pre_rot_thresh={}, got {}",
        policy.pre_rot_thresh,
        g["pre_rot_thresh"]
    );
    ensure!(
        g["par_red_thresh"].as_u64() == Some(policy.par_red_thresh as u64),
        "{full}: expected par_red_thresh={}, got {}",
        policy.par_red_thresh,
        g["par_red_thresh"]
    );
    ensure!(
        g["mma_mode"].as_str() == Some(policy.mma_mode),
        "{full}: expected mma_mode={}, got {}",
        policy.mma_mode,
        g["mma_mode"]
    );
    ensure!(
        g["x_rot_dtype"].as_str() == Some(policy.x_rot_dtype()),
        "{full}: expected x_rot_dtype={}, got {}",
        policy.x_rot_dtype(),
        g["x_rot_dtype"]
    );
    ensure!(
        g["counters_zero_on_create"].as_bool() == Some(true),
        "{full}: fused decode requires counters_zero_on_create=true, got {}",
        g["counters_zero_on_create"]
    );
    validate_operands(full, key.output.pointers(key.live), pointers)?;
    validate_scalars(full, &FUSED_DECODE_SCALARS, scalar_kinds, scalar_names)?;
    let need_counters = policy.counter_bytes(FUSED_DECODE_ROWS, key.n)?;
    let manifest_counters = scratch
        .get("counters")
        .copied()
        .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.counters"))?;
    ensure!(
        manifest_counters == need_counters as u64,
        "{full}: manifest counters ({manifest_counters} B) disagrees with planned {need_counters} B"
    );
    let manifest_xrot = scratch
        .get("x_rot")
        .copied()
        .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.x_rot"))?;
    let planned_xrot = policy.x_rot_bytes(FUSED_DECODE_ROWS, key.k)? as u64;
    ensure!(
        manifest_xrot == planned_xrot,
        "{full}: manifest x_rot ({manifest_xrot} B) differs from planned {planned_xrot} B"
    );
    let manifest_partial = scratch
        .get("partial")
        .copied()
        .with_context(|| format!("{full}: fused-decode ABI v16 missing scratch_bytes_at_capacity.partial"))?;
    let planned_partial = policy.partial_bytes(FUSED_DECODE_ROWS, key.n)? as u64;
    ensure!(
        manifest_partial == planned_partial,
        "{full}: manifest partial ({manifest_partial} B) differs from planned {planned_partial} B"
    );
    Ok(need_counters)
}

fn parse_manifest_entry_abi<'a>(full: &str, entry: &'a Value) -> Result<(Vec<&'a str>, Vec<&'a str>, Vec<u8>)> {
    let pointers = entry["pointers"]
        .as_array()
        .with_context(|| format!("{full}: missing or non-array pointers"))?
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p["name"]
                .as_str()
                .with_context(|| format!("{full}: pointer #{i} missing string name"))
        })
        .collect::<Result<Vec<_>>>()?;
    let scalars_arr = entry["scalars"]
        .as_array()
        .with_context(|| format!("{full}: missing or non-array scalars"))?;
    let mut scalar_names = Vec::with_capacity(scalars_arr.len());
    let mut scalar_kinds = Vec::with_capacity(scalars_arr.len());
    for (i, s) in scalars_arr.iter().enumerate() {
        let name = s["name"]
            .as_str()
            .with_context(|| format!("{full}: scalar #{i} missing string name"))?;
        let kind = match s["type"].as_str() {
            Some("int32") => b'i',
            Some("int64") => b'l',
            Some("float32") => b'f',
            other => bail!("{full}: scalar {name} has unsupported type {other:?}"),
        };
        scalar_names.push(name);
        scalar_kinds.push(kind);
    }
    Ok((pointers, scalar_names, scalar_kinds))
}

fn parse_manifest_scratch(full: &str, entry: &Value) -> Result<HashMap<String, u64>> {
    let map = entry["scratch_bytes_at_capacity"]
        .as_object()
        .with_context(|| format!("{full}: missing or non-object scratch_bytes_at_capacity"))?;
    map.iter()
        .map(|(k, v)| {
            let bytes = v
                .as_u64()
                .with_context(|| format!("{full}: scratch_bytes_at_capacity.{k} must be an unsigned integer"))?;
            Ok((k.clone(), bytes))
        })
        .collect()
}

fn validate_manifest_entry(key: Mul1DecodeKey, full: &str, entry: &Value) -> Result<usize> {
    let (pointers, scalar_names, scalar_kinds) = parse_manifest_entry_abi(full, entry)?;
    let capacity_rows = entry["capacity_rows"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .with_context(|| format!("{full}: missing or invalid capacity_rows"))?;
    let scratch = parse_manifest_scratch(full, entry)?;
    let need_counters = validate_fused_decode_contract(
        key,
        full,
        &entry["geometry"],
        capacity_rows,
        &pointers,
        &scalar_kinds,
        Some(&scalar_names),
        &scratch,
    )?;
    if let Some(plans) = entry.get("card_plans") {
        let plans = plans
            .as_array()
            .with_context(|| format!("{full}: card_plans must be an array"))?;
        ensure!(
            plans.len() == 2,
            "{full}: expected 2 card_plans (170 and 188 SM), got {}",
            plans.len(),
        );
        for expected_sms in [170u64, 188] {
            let plan = plans
                .iter()
                .find(|p| p["sm_count"].as_u64() == Some(expected_sms))
                .with_context(|| format!("{full}: missing {expected_sms}-SM entry in card_plans"))?;
            let plan_scratch = parse_manifest_scratch(full, plan)?;
            validate_fused_decode_contract(
                key,
                full,
                &plan["geometry"],
                capacity_rows,
                &pointers,
                &scalar_kinds,
                Some(&scalar_names),
                &plan_scratch,
            )?;
        }
    }
    Ok(need_counters)
}

/// Validate every non-V4.1 fused MUL1 dense decode entry (`families.dense_trellis_k6.mul1_programs`)
/// in a packaged `PROGRAMS.json`.
///
/// Manifests without `mul1_programs` (and with no `dense_trellis_k6_mul1_*` entries) pass cleanly;
/// any present entry fails closed on missing entries, unknown stems, duplicates, or ABI/policy/scratch drift.
pub fn validate_manifest_mul1_programs(manifest: &Value) -> Result<()> {
    validate_mul1_programs_inner(manifest, None)
}

/// Like [`validate_manifest_mul1_programs`], and additionally verifies every listed program's
/// linked native [`crate::programs::ProgramSpec`] for explicit SM count `sms` via
/// [`Programs::spec_for_sms`] (never querying the current GPU device).
pub fn validate_loaded_mul1_programs(manifest: &Value, programs: &Programs<'_>, sms: usize) -> Result<()> {
    validate_mul1_programs_inner(manifest, Some((programs, sms)))
}

fn validate_mul1_programs_inner(manifest: &Value, loaded: Option<(&Programs<'_>, usize)>) -> Result<()> {
    let core = &manifest["families"]["dense_trellis_k6"];
    let stated = only_mul1(core)?;
    if let Some(raw_list) = core.get("mul1_programs").and_then(Value::as_array) {
        if raw_list.len() != stated.len() {
            let mut seen = BTreeSet::new();
            for item in raw_list {
                let stem = item.as_str().context("mul1_programs name")?;
                ensure!(seen.insert(stem), "duplicate mul1_programs entry {stem}");
            }
        }
    }
    if stated.is_empty() {
        if let Some(entries) = manifest.get("programs").and_then(Value::as_array) {
            for entry in entries {
                if let Some(name) = entry["name"].as_str() {
                    ensure!(
                        !name.starts_with(MUL1_PROGRAM_PREFIX),
                        "{name}: fused MUL1 dense program present in manifest programs but missing from families.dense_trellis_k6.mul1_programs",
                    );
                }
            }
        }
        return Ok(());
    }
    let entries = manifest["programs"].as_array().context("manifest programs")?;
    let mut by_name: BTreeMap<&str, &Value> = BTreeMap::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str() else { continue };
        if name.starts_with(MUL1_PROGRAM_PREFIX) && !stated.contains(name) {
            bail!(
                "{name}: fused MUL1 dense program present in manifest programs but missing from families.dense_trellis_k6.mul1_programs",
            );
        }
        if stated.contains(name) {
            ensure!(
                by_name.insert(name, entry).is_none(),
                "{name}: duplicate manifest program entry"
            );
        }
    }
    for full in &stated {
        let stem = full
            .strip_prefix(PREFIX)
            .with_context(|| format!("{full}: missing {PREFIX} prefix"))?;
        let key = parse_mul1_decode_stem(stem)
            .with_context(|| format!("{full}: unknown mul1_programs stem `{stem}`"))?;
        let entry = by_name
            .get(full.as_str())
            .copied()
            .with_context(|| format!("{full}: listed in families.dense_trellis_k6.mul1_programs but missing from manifest programs"))?;
        validate_manifest_entry(key, full, entry)?;
        if let Some((programs, sms)) = loaded {
            let spec = programs.spec_for_sms(full, sms)?;
            let spec_ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
            validate_fused_decode_contract(
                key,
                full,
                &spec.geometry,
                spec.capacity_rows,
                &spec_ptrs,
                &spec.scalar_kinds,
                None,
                &spec.scratch,
            )?;
        }
    }
    Ok(())
}

/// Check whether a packaged `PROGRAMS.json` advertises and validly exports the SM120 fused MUL1
/// decode program for `(k, n, bits, side, output)`.
///
/// - Returns `Ok(None)` when `families.dense_trellis_k6.mul1_programs` does not list the stem
///   (and the stem is not undeclared in `manifest["programs"]`), e.g. SM121 or pre-Stage-2 manifests.
/// - Fails closed (`Err`) if the stem is undeclared in `manifest["programs"]`, listed in
///   `mul1_programs` but missing/duplicated in `manifest["programs"]`, or fails ABI v16 validation.
pub fn manifest_has_mul1_decode(
    manifest: &Value,
    k: usize,
    n: usize,
    bits: usize,
    side: usize,
    output: Mul1Output,
) -> Result<Option<String>> {
    let key = Mul1DecodeKey {
        k,
        n,
        bits,
        side,
        output,
        live: false,
    };
    let full = key.full_name();
    let stated = only_mul1(&manifest["families"]["dense_trellis_k6"])?;
    let entries = manifest.get("programs").and_then(Value::as_array);
    let matches: Vec<&Value> = entries
        .into_iter()
        .flatten()
        .filter(|entry| entry["name"].as_str() == Some(full.as_str()))
        .collect();
    if !stated.contains(&full) {
        ensure!(
            matches.is_empty(),
            "{full}: fused MUL1 dense program present in manifest programs but missing from families.dense_trellis_k6.mul1_programs",
        );
        return Ok(None);
    }
    ensure!(
        matches.len() == 1,
        "{full}: listed in families.dense_trellis_k6.mul1_programs but found {} manifest program entries",
        matches.len(),
    );
    validate_manifest_entry(key, &full, matches[0])?;
    Ok(Some(full))
}

/// Runtime counterpart of [`manifest_has_mul1_decode`] over a loaded [`Programs`] table.
/// Fails closed if the stem is undeclared, missing, or drifts from ABI v16.
pub fn programs_has_mul1_decode(
    programs: &Programs<'_>,
    k: usize,
    n: usize,
    bits: usize,
    side: usize,
    output: Mul1Output,
) -> Result<Option<String>> {
    let key = Mul1DecodeKey {
        k,
        n,
        bits,
        side,
        output,
        live: false,
    };
    let full = key.full_name();
    let stated = match programs.family_metadata("dense_trellis_k6") {
        Ok(core) => only_mul1(core)?,
        Err(_) => BTreeSet::new(),
    };
    if !stated.contains(&full) {
        ensure!(
            !programs.contains(&full),
            "{full}: fused MUL1 dense program is loaded in runtime inventory but missing from families.dense_trellis_k6.mul1_programs",
        );
        return Ok(None);
    }
    let spec = programs
        .spec(&full)
        .with_context(|| format!("{full}: listed in families.dense_trellis_k6.mul1_programs but missing from runtime programs"))?;
    let spec_ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
    validate_fused_decode_contract(
        key,
        &full,
        &spec.geometry,
        spec.capacity_rows,
        &spec_ptrs,
        &spec.scalar_kinds,
        None,
        &spec.scratch,
    )?;
    Ok(Some(full))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const STAGE2_LM_HEADS: [(usize, usize); 6] = [
        (4096, 154880), // glmf_lm_head
        (2048, 248320), // qwen4moe_lm_head
        (3072, 120832), // hy4f_lm_head
        (3072, 60416),  // hy4f_lm_head_tp2
        (6144, 120832), // hy4_lm_head
        (6144, 60416),  // hy4_lm_head_tp2
    ];

    fn sample_entry(key: Mul1DecodeKey) -> Value {
        let policy = fused_decode_policy(key.k, key.n, key.bits, key.side, key.output).unwrap();
        let mut g = json!({
            "abi_version": FUSED_DECODE_ABI_VERSION,
            "v41_mul1_fused": true,
            "input_features": key.k,
            "output_features": key.n,
            "bits": key.bits,
            "codebook": "mul1",
            "sharded_side": key.side,
            "output_dtype": key.output.as_str(),
            "max_rows": FUSED_DECODE_ROWS,
            "exact_row_cap": FUSED_DECODE_ROWS,
            "splits": policy.splits,
            "k_granularity": policy.k_granularity,
            "pre_rot_thresh": policy.pre_rot_thresh,
            "par_red_thresh": policy.par_red_thresh,
            "mma_mode": policy.mma_mode,
            "x_rot_dtype": policy.x_rot_dtype(),
            "counters_zero_on_create": true,
            "decode_route_thresholds": [],
            "neighbour_fusion": null,
        });
        if key.live {
            g["live_rows"] = json!(true);
        }
        let scratch = json!({
            "x_rot": policy.x_rot_bytes(FUSED_DECODE_ROWS, key.k).unwrap(),
            "partial": policy.partial_bytes(FUSED_DECODE_ROWS, key.n).unwrap(),
            "counters": policy.counter_bytes(FUSED_DECODE_ROWS, key.n).unwrap(),
        });
        json!({
            "name": key.full_name(),
            "capacity_rows": FUSED_DECODE_ROWS,
            "geometry": g,
            "pointers": key.output.pointers(key.live).iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
            "scalars": FUSED_DECODE_SCALARS.iter().map(|s| json!({"name": s, "type": "int32"})).collect::<Vec<_>>(),
            "scratch_bytes_at_capacity": scratch,
        })
    }

    #[test]
    fn stem_parsing_round_trips_all_stage2_lm_heads_and_rejects_malformed() {
        for &(k, n) in &STAGE2_LM_HEADS {
            for bits in [6usize, 8] {
                for live in [false, true] {
                    let key = Mul1DecodeKey { k, n, bits, side: 1, output: Mul1Output::F32, live };
                    let stem = key.stem();
                    assert_eq!(parse_mul1_decode_stem(&stem), Some(key), "{stem}");
                    assert!(key.full_name().starts_with(MUL1_PROGRAM_PREFIX));
                    assert!(!stem.contains("_trellis_"));
                    assert!(key.full_name().len() < 128);
                }
            }
        }
        for output in [Mul1Output::Bf16, Mul1Output::F32, Mul1Output::RawF32] {
            let key = Mul1DecodeKey { k: 4096, n: 1024, bits: 6, side: 2, output, live: false };
            assert_eq!(parse_mul1_decode_stem(&key.stem()), Some(key));
        }
        for bad in [
            "v41_head_decode",
            "mul1_decode_k7_s1_i4096_o154880_f32",
            "mul1_decode_k6_s3_i4096_o154880_f32",
            "mul1_decode_k6_s1_i4090_o154880_f32",
            "mul1_decode_k6_s1_i04096_o154880_f32",
            "mul1_decode_k6_s1_i4096_o154880_fp16",
            "mul1_decode_k6_s1_i4096_o154880_f32_extra",
        ] {
            assert_eq!(parse_mul1_decode_stem(bad), None, "{bad}");
        }
    }

    #[test]
    fn stage2_lm_head_policies_match_sparkinfer_bf16_f32_contract() {
        for &(k, n) in &STAGE2_LM_HEADS {
            for bits in [6usize, 8] {
                let policy = fused_decode_policy(k, n, bits, 1, Mul1Output::F32).unwrap();
                assert_eq!(
                    policy,
                    Mul1FusedDecodePolicy {
                        splits: 1,
                        k_granularity: 128,
                        pre_rot_thresh: 2,
                        par_red_thresh: 64,
                        mma_mode: "bf16_f32",
                    },
                    "K={k} N={n} bits={bits}"
                );
                assert_eq!(policy.x_rot_dtype(), "bfloat16");
                assert_eq!(policy.x_rot_bytes(64, k).unwrap(), 64 * k * 2);
                assert_eq!(policy.x_rot_bytes(128, k).unwrap(), 128 * k * 2);
                assert_eq!(policy.partial_bytes(128, n).unwrap(), 4);
                assert_eq!(policy.counter_bytes(128, n).unwrap(), 4);
            }
        }
        // Small-N BF16 body shapes use split-K + f16_f16_k128 + padded counters.
        let body = fused_decode_policy(4096, 1024, 6, 1, Mul1Output::Bf16).unwrap();
        assert_eq!(body.splits, 32);
        assert_eq!(body.mma_mode, "f16_f16_k128");
        assert_eq!(body.x_rot_dtype(), "float16");
        assert_eq!(
            body.counter_bytes(128, 1024).unwrap(),
            (1024 / 128) * FUSED_DECODE_COUNTER_STRIDE_BYTES
        );
        // Huge package-provided dimensions fail closed on overflow instead of wrapping,
        // and default_splits stays O(1) without overflowing even near usize::MAX
        // (for 64-bit usize, (usize::MAX & !127) / 128 = 2^57 - 1, divisible by 7).
        let huge = usize::MAX & !127;
        assert!((1..=376).contains(&default_splits(huge, 128)));
        assert_eq!(default_splits(huge, huge), 1);
        assert!(body.x_rot_bytes(128, huge).is_err());
        assert!(body.partial_bytes(128, huge).is_err());
        assert!(body.counter_bytes(128, huge).is_err());
        assert!(body.x_rot_bytes(128, 129).is_err());
        assert!(body.partial_bytes(128, 129).is_err());
        assert!(body.counter_bytes(128, 129).is_err());
    }

    #[test]
    fn manifest_validation_accepts_all_12_heads_and_fails_closed_on_drift() -> Result<()> {
        // Pre-Stage-2 manifest without mul1_programs passes cleanly and returns None.
        let empty = json!({"families": {"dense_trellis_k6": {}}, "programs": []});
        validate_manifest_mul1_programs(&empty)?;
        assert_eq!(manifest_has_mul1_decode(&empty, 4096, 154880, 6, 1, Mul1Output::F32)?, None);

        let mut stems = Vec::new();
        let mut entries = Vec::new();
        for &(k, n) in &STAGE2_LM_HEADS {
            for bits in [6usize, 8] {
                let key = Mul1DecodeKey { k, n, bits, side: 1, output: Mul1Output::F32, live: false };
                stems.push(key.stem());
                entries.push(sample_entry(key));
            }
        }
        assert_eq!(stems.len(), 12);
        let manifest = json!({
            "families": {"dense_trellis_k6": {"mul1_programs": stems}},
            "programs": entries,
        });
        validate_manifest_mul1_programs(&manifest)?;
        for &(k, n) in &STAGE2_LM_HEADS {
            for bits in [6usize, 8] {
                let got = manifest_has_mul1_decode(&manifest, k, n, bits, 1, Mul1Output::F32)?;
                assert_eq!(got, Some(mul1_decode_full_name(k, n, bits, 1, Mul1Output::F32)));
            }
        }
        // Unlisted shape returns None cleanly.
        assert_eq!(manifest_has_mul1_decode(&manifest, 4096, 4096, 6, 1, Mul1Output::Bf16)?, None);

        // Undeclared dense_trellis_k6_mul1_* entry in manifest["programs"] fails closed.
        let undeclared = json!({
            "families": {"dense_trellis_k6": {}},
            "programs": [entries[0].clone()],
        });
        assert!(validate_manifest_mul1_programs(&undeclared).is_err());
        assert!(manifest_has_mul1_decode(&undeclared, 4096, 154880, 6, 1, Mul1Output::F32).is_err());

        // Drift in mma_mode, abi_version, counters_zero_on_create, x_rot bytes, pointers, or scalars fails closed.
        for mutate in [
            |e: &mut Value| { e["geometry"]["mma_mode"] = json!("f16_f16_k128"); },
            |e: &mut Value| { e["geometry"]["abi_version"] = json!(15); },
            |e: &mut Value| { e["geometry"]["counters_zero_on_create"] = json!(false); },
            |e: &mut Value| { e["scratch_bytes_at_capacity"]["x_rot"] = json!(1024); },
            |e: &mut Value| { e["scratch_bytes_at_capacity"]["counters"] = json!(0); },
            |e: &mut Value| { e["pointers"].as_array_mut().unwrap().pop(); },
            |e: &mut Value| { e["scalars"][1]["type"] = json!("int64"); },
            |e: &mut Value| { e["capacity_rows"] = json!(64); },
        ] {
            let mut bad = manifest.clone();
            mutate(&mut bad["programs"][0]);
            assert!(validate_manifest_mul1_programs(&bad).is_err());
            assert!(manifest_has_mul1_decode(&bad, 4096, 154880, 6, 1, Mul1Output::F32).is_err());
        }

        // Duplicate mul1_programs entry fails closed.
        let mut dup = manifest.clone();
        dup["families"]["dense_trellis_k6"]["mul1_programs"]
            .as_array_mut()
            .unwrap()
            .push(json!(stems[0]));
        assert!(validate_manifest_mul1_programs(&dup).is_err());

        // Missing program body for declared stem fails closed.
        let mut missing_body = manifest.clone();
        missing_body["programs"].as_array_mut().unwrap().remove(0);
        assert!(validate_manifest_mul1_programs(&missing_body).is_err());
        assert!(manifest_has_mul1_decode(&missing_body, 4096, 154880, 6, 1, Mul1Output::F32).is_err());
        Ok(())
    }
}
