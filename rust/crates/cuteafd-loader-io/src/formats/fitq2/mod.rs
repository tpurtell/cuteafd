//! FITQ 2.0 metadata and on-load layout transforms.
mod integrity;
pub use integrity::parse as unique_json;
mod rows;
pub use rows::{
    is_valid_fitq2_table_f16_scale, packedrow_fq6_row_bytes, packedrow_fq6_row_words,
    validate_fitq2_table_f16_scale, Bf16Rows, RotatedRows, DECODE_ROWS, DECODE_THREADS,
    FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
};
#[cfg(any(test, feature = "test-support"))]
pub use rows::{
    decode_int8row_row, decode_packedrow_fq6_piece, decode_packedrow_fq6_qvalues,
    decode_packedrow_fq6_row,
};
pub mod plain8_rot64;
pub use plain8_rot64::{
    plain8_rot64_decode_program_name, plain8_rot64_decode_scratch_bytes,
    plain8_rot64_decode_splits, plain8_rot64_payload_bytes, plain8_rot64_prefill_program_name,
    plain8_rot64_prefill_scratch_bytes, plain8_rot64_suh_bytes, plain8_rot64_svh_bytes,
    plain8_rot64_tiles_bytes, stage_plain8_n64_payload_into, stage_plain8_n64_strip_into,
    stage_plain8_n64_tiles_into, unstage_plain8_n64_tiles_into, validate_plain8_rot64_geometry,
    validate_plain8_s_row_f32, PLAIN8_ROT64_DECODE_MAX_ROWS_A16, PLAIN8_ROT64_DECODE_MAX_ROWS_A8,
    PLAIN8_ROT64_PREFILL_SK_MAX_ROWS, PLAIN8_ROT64_STRIP_ROWS,
};
pub mod slots;
mod storage;
pub mod transform;
pub mod vision_fq6;
pub use vision_fq6::{
    fq6_vision_payload_bytes, fq6_vision_program_name, fq6_vision_program_name_with_dtype,
    fq6_vision_region_bytes, fq6_vision_scratch_bytes, fq6_vision_suh_bytes, fq6_vision_suh_offset,
    fq6_vision_tiles_bytes, glm54_vision_fq6_scratch_bytes, hy4_flash_vision_fq6_scratch_bytes,
    ling33_vision_fq6_scratch_bytes, stage_fq6_vision_payload_into, validate_fq6_vision_geometry,
};
pub use transform::{
    check_n64_major_geometry, check_plain8_geometry, fitq2_code_tile_bytes, fitq2_low_code_marker,
    fitq2_marker_tile_bytes, is_low_fitq2_marker, is_packed_fitq2_marker, pack_signs_f16_into,
    restage_expert_k16_row_n64_major_into, restage_expert_n64_major_into,
    restage_expert_n64_major_to_input_major_into, retile_plain8_into, retile_plain8_tile_from_rows,
    sign_bitset_bytes, stage_dense_packed_shard_into, stage_dense_plain8_shard_into,
    stage_fq4_tile_bytes, stage_fq4_tiles_into, stage_fq6_tile_bytes, stage_fq6_tiles_into,
    stage_tile_words_into, tile_needs_fq4_interleave, tile_needs_fq6_interleave,
    tile_word_transform, unpack_signs_f16, unpack_signs_f16_into, unpack_signs_f16_range_into,
    unstage_fq4_tile_bytes, unstage_fq4_tiles_into, unstage_fq6_tile_bytes, unstage_fq6_tiles_into,
    untile_plain8_into, validate_sign_bitset, Fitq2TransformError,
    TileWordTransform, FITQ2_FQ0P5_MARKER, FITQ2_FQ0P75_MARKER, FITQ2_FQ1P25_MARKER,
    FITQ2_FQ1P5_MARKER, FITQ2_FQ1P75_MARKER, FITQ2_FQ1_MARKER, FITQ2_FQ4_STAGED_ORDER,
    FITQ2_FQ4_TILE_BYTES, FITQ2_FQ4_TILE_WORDS, FITQ2_FQ6_STAGED_ORDER, FITQ2_FQ6_TILE_BYTES,
    FITQ2_FQ6_TILE_WORDS, FITQ2_PLAIN8_TILE_BYTES, N64_TILES_PER_GROUP, SIGN_NEG_F16_BITS,
    SIGN_POS_F16_BITS,
};
use crate::SafetensorsTensorMetadata;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::{BTreeMap, BTreeSet}, path::Path};

pub const MANIFEST: &str = "fitq_manifest.json";
pub const ADDENDUM: &str = "cuteafd.json";
pub const INDEX: &str = "model.safetensors.index.json";
/// Dense-only byte weights have their own manifest kind outside the routed code ladder.
pub const FITQ2_PLAIN8_KIND: &str = "plain8";
pub const FITQ2_PLAIN8_MARKER: u32 = 8;

pub fn detected(config: &Value) -> bool {
    config["quantization_config"]["quant_method"] == "fitq"
}

pub fn check_config(config: &Value) -> Result<()> {
    let q = &config["quantization_config"];
    ensure!(
        detected(config)
            && q["version"].is_string()
            && q["tile_order"] == "input_major"
            && q["manifest"] == MANIFEST,
        "expected FITQ 2.0 input_major with {MANIFEST}"
    );
    if let Some(nested) = config.pointer("/text_config/quantization_config") {
        for field in ["quant_method", "tile_order", "manifest"] {
            ensure!(
                nested[field] == q[field],
                "conflicting FITQ text config {field}"
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A8Block {
    Default,
    WholeToken,
    Block(u64),
}
impl A8Block {
    fn parse(meta: &Value) -> Result<Self> {
        Ok(match meta.get("a8_block_size") {
            None => Self::Default,
            Some(Value::Null) => Self::WholeToken,
            Some(v) => Self::Block(
                v.as_u64()
                    .filter(|n| *n >= 16 && n.is_power_of_two())
                    .context("invalid a8_block_size")?,
            ),
        })
    }
    pub fn require_a8(self) -> Result<()> {
        ensure!(
            matches!(self, Self::Default | Self::Block(128)),
            "A8 requires a8_block_size=128"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Exact,
    Signs,
    Linear { marker: u32, sign_in: String },
    /// A head without output rotation (`rot_out` 1). No program runs it: [`Bf16Rows`] decodes it.
    InputRotated { marker: u32, sign_in: String },
    /// A matrix that the family names in [`Forms::decoded`], with input blocks of 16 or 128 and output blocks of 64, or
    /// of 1 for no output rotation. No program runs it: [`Bf16Rows`] decodes it.
    Decoded { marker: u32, rot_in: usize, rot_out: usize, sign_in: String },
    /// An embedding or mapped lookup table (`role: "table"`) of 8 bits per value and one F16 scale per row.
    Int8Row,
    /// A mapped lookup table (`role: "table"`) packed row-by-row with a FITQ 2.0 trellis code
    /// (currently `fq6`, marker `1046`) and one F16 scale per row. Stores the validated manifest
    /// FP32 `unit` bit pattern (`unit_bits`). Never eagerly loaded into host RAM.
    PackedRow { marker: u32, unit_bits: u32 },
    /// Native `#1405` packed `fq6` vision linear (`role: "vision"`, `rot_in in {16, 128}`, `rot_out=1`,
    /// 16-aligned `[N, K]` with `K % rot_in == 0`). Staged directly as packed `fq6` tiles + trailing
    /// FP32 `s_row` and F16 `suh` (zero BF16 weight cache); [`Kind::encoding`] intentionally returns `None`.
    NativeVisionFq6 { marker: u32, rot_in: usize, sign_in: String },
    /// Native `#1405` packed `plain8` linear with `rot_in=128, rot_out=64` (`K % 128 == 0`, `N % 64 == 0`,
    /// e.g. `kv_a_proj_with_mqa`). Staged directly as N64-major lane-order `u8` tiles + trailing FP32
    /// `s_row` + F16 `suh`/`svh` (zero BF16 weight cache); [`Kind::encoding`] intentionally returns `None`.
    Plain8Rot64 { sign_in: String },
    /// Stored, but never read: an encoded matrix of a part the engine takes from another checkpoint, or
    /// the input signs that only such matrices use.
    Unused,
}

/// How an encoded matrix is stored that is decoded to BF16 while loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Encoding<'a> {
    pub marker: u32,
    pub rot_in: usize,
    pub rot_out: usize,
    /// The record of the input signs.
    pub sign_in: &'a str,
}

impl Kind {
    /// The encoding of a matrix that [`Bf16Rows`] and [`RotatedRows`] decode.
    pub fn encoding(&self) -> Option<Encoding<'_>> {
        match self {
            Self::InputRotated { marker, sign_in } =>
                Some(Encoding { marker: *marker, rot_in: 128, rot_out: 1, sign_in }),
            Self::Decoded { marker, rot_in, rot_out, sign_in } =>
                Some(Encoding { marker: *marker, rot_in: *rot_in, rot_out: *rot_out, sign_in }),
            _ => None,
        }
    }
}

/// The forms an engine takes beyond [`Kind::Exact`] and [`Kind::Linear`]. A package that holds any other is
/// refused by name, so the default refuses all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Forms {
    /// The embedding as `int8row`, read as [`Kind::Int8Row`].
    pub int8row_embedding: bool,
    /// An encoded head without output rotation, read as [`Kind::InputRotated`].
    pub input_rotated_head: bool,
    /// Page-cache-backed lookup tables (`role: "table"`, e.g. DeepSeek V4.1 Engram) stored as
    /// `int8row` ([`Kind::Int8Row`]) or `packedrow` (`fq6`, [`Kind::PackedRow`]).
    pub mapped_tables: bool,
    /// Native `#1405` packed `fq6` (`rot_in in {16, 128}, rot_out=1`) vision matrices (`role: "vision"`),
    /// read as [`Kind::NativeVisionFq6`] and never expanded to a persistent BF16 cache.
    pub native_fq6_vision: bool,
    /// Native `#1405` packed `plain8` (`rot_in=128, rot_out=64`, e.g. `kv_a_proj_with_mqa`),
    /// read as [`Kind::Plain8Rot64`] and never expanded to a persistent BF16 cache.
    pub native_plain8_rot64: bool,
    /// Name prefix of a part whose encoded matrices the engine never reads: [`Kind::Unused`].
    /// When paired with `native_fq6_vision`, packed `fq6` `rot_out=1` vision matrices still take
    /// the native `fq6` path while non-`fq6` (e.g. `fq4`, `plain8`) or legacy `rot_out > 1`
    /// encodings stay [`Kind::Unused`].
    pub unused: Option<&'static str>,
    /// Names of the encoded matrices that are decoded to BF16 while loading, read as [`Kind::Decoded`]; a `*` between
    /// two dots stands for a number: `model.layers.*.attention.kv_a_proj_with_mqa.weight`. They may have rotations that
    /// no program runs. FITQ stores one it could not encode well enough as it is: such a matrix stays [`Kind::Exact`], so
    /// ask each record for its [`Kind::encoding`]. This is an exception to running matrices as they are stored, which the operator allowed for
    /// `kv_a` and the vision tower of Ling-3.3-flash (Ask #425), until #1405 brings programs for them. Name no others.
    pub decoded: &'static [&'static str],
}

impl Forms {
    fn unused(self, name: &str) -> bool {
        self.unused.is_some_and(|prefix| name.starts_with(prefix))
    }

    fn decoded(self, name: &str) -> bool {
        self.decoded.iter().any(|pattern| {
            pattern.split('.').count() == name.split('.').count()
                && pattern.split('.').zip(name.split('.')).all(|(want, part)| want == part
                    || want == "*" && !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        })
    }
}

/// The records of a package that its own specs depend on.
struct Package<'a> {
    tensors: &'a Value,
    embedding: &'a str,
    head: &'a str,
    forms: Forms,
    /// Input signs that only unused matrices link to.
    unused_signs: BTreeSet<&'a str>,
    /// Input signs that a decoded matrix or non-128 native vision matrix (`rot_in=16`) links to.
    /// An H128-encoded matrix that shares them still validates `block == 128`.
    decoded_signs: BTreeSet<&'a str>,
}

fn is_native_vision_candidate(name: &str, record: &Value, head: &str) -> bool {
    name != head
        && record["kind"] == "packed"
        && record["code"] == "fq6"
        && record["rot_out"] == 1
        && (record["role"] == "vision"
            || name.starts_with("model.visual.")
            || name.starts_with("linear_proj.")
            || name.starts_with("visual.")
            || name.starts_with("vit."))
}

impl<'a> Package<'a> {
    fn new(root: &'a Value, forms: Forms) -> Self {
        let tensors = &root["tensors"];
        let name = |key: &str| root["meta"]["names"][key].as_str().unwrap_or_default();
        let head = name("head");
        let (mut unused_signs, mut used, mut decoded_signs) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for (tensor_name, record) in tensors.as_object().into_iter().flatten() {
            if let Some(link) = record["sign_in"].as_str() {
                let is_native_vision =
                    forms.native_fq6_vision && is_native_vision_candidate(tensor_name, record, head);
                if forms.unused(tensor_name) && !is_native_vision {
                    &mut unused_signs
                } else {
                    &mut used
                }
                .insert(link);
                if forms.decoded(tensor_name) || is_native_vision {
                    decoded_signs.insert(link);
                }
            }
        }
        unused_signs.retain(|link| !used.contains(link));
        Self { tensors, embedding: name("embedding"), head, forms, unused_signs, decoded_signs }
    }
}
#[derive(Debug, Clone)]
pub struct Record {
    pub kind: Kind,
    pub shape: Vec<usize>,
    pub layer: i64,
    pub role: String,
    pub shard: String,
    pub parts: BTreeMap<String, SafetensorsTensorMetadata>,
}
#[derive(Debug, Clone)]
pub struct Manifest {
    pub records: BTreeMap<String, Record>,
    /// Physical shard filenames validated by [`Manifest::read`] in manifest order.
    pub shards: Vec<String>,
    pub a8: A8Block,
    pub weights_sha256: String,
    pub addendum: Option<Value>,
}

#[derive(Deserialize)]
struct Descriptor<'a> {
    shape: Vec<usize>,
    layer: i64,
    role: String,
    shard: usize,
    #[serde(borrow)]
    parts: BTreeMap<&'a str, &'a str>,
}

// (internal kernel marker, words per 16x16 tile, normative FP32 unit)
// SparkInfer program markers. The tile_bytes test checks the EXL3 storage mapping.
fn code(name: &str) -> Result<(u32, usize, u32)> {
    Ok(match name {
        // Codes below 2 bits (#1051/#1052): planar coarse rings, 8 x bits words per tile, units from
        // SparkInfer `fitq2_lowbit.FITQ2_LOW_CODES` (FORMAT_2_DEV section 2).
        "fq0p5" => (FITQ2_FQ0P5_MARKER, 4, 0x3f40bff2),
        "fq0p75" => (FITQ2_FQ0P75_MARKER, 6, 0x3fa43882),
        "fq1" => (FITQ2_FQ1_MARKER, 8, 0x3e56958a),
        "fq1p25" => (FITQ2_FQ1P25_MARKER, 10, 0x3e18ad25),
        "fq1p5" => (FITQ2_FQ1P5_MARKER, 12, 0x3e19eed5),
        "fq1p75" => (FITQ2_FQ1P75_MARKER, 14, 0x3e24ed9b),
        "fq2" => (2020, 16, 0x3e004030),
        "fq2p5" => (10325, 20, 0x3e05617a),
        "fq3" => (2030, 24, 0x3e18a01c),
        "fq3p5" => (10235, 28, 0x3e14f4b8),
        "fq4" => (4, 32, 0x3df62acf),
        "fq4p5" => (10345, 36, 0x3dfce181),
        "fq5" => (1035, 40, 0x3d073d59),
        "fq5p5" => (10355, 44, 0x3d1ddc2b),
        "fq6" => (1046, 48, 0x3d116618),
        _ => bail!("code {name} has no FITQ 2.0 kernel"),
    })
}

pub fn check_slice(n: usize, k: usize) -> Result<()> {
    for (axis, size) in [("N", n), ("K", k)] {
        ensure!(
            size > 0 && size % 128 == 0,
            "{axis} = {size} must be a positive multiple of 128"
        );
    }
    Ok(())
}

/// The width of a rotation of `size` values: a power of two that divides it, 1 for none.
fn rotation(r: &Value, field: &str, size: usize) -> Result<usize> {
    r[field].as_u64().map(|n| n as usize).filter(|n| n.is_power_of_two() && size % n == 0)
        .with_context(|| format!("invalid {field} for {size} values"))
}

type Specs<'a> = Vec<(&'static str, &'a str, Vec<usize>)>;
fn specs<'a>(name: &str, r: &'a Value, shape: &[usize], package: &Package<'_>) -> Result<(Kind, Specs<'a>)> {
    let kind = r["kind"].as_str().context("missing kind")?;
    let vision_candidate = package.forms.native_fq6_vision
        && is_native_vision_candidate(name, r, package.head);
    let unused = package.forms.unused(name) && !vision_candidate;
    let decoded = !unused && package.forms.decoded(name);
    let fields = r.as_object().context("expected tensor record")?;
    let (extra, kind, parts): (&[&str], _, _) = match kind {
        "exact" => (
            &["dtype"],
            Kind::Exact,
            vec![(
                "data",
                r["dtype"].as_str().context("missing dtype")?,
                shape.to_vec(),
            )],
        ),
        "signs" => {
            let [n] = shape else {
                bail!("invalid signs shape")
            };
            let unused = package.unused_signs.contains(name);
            ensure!(*n > 0 && r["n"] == *n, "invalid signs length");
            if unused || package.decoded_signs.contains(name) {
                rotation(r, "block", *n)?;
            } else {
                ensure!(n % 128 == 0 && r["block"] == 128, "invalid signs block or length");
            }
            (
                &["block", "n"],
                if unused { Kind::Unused } else { Kind::Signs },
                vec![("bits", "U32", vec![n.div_ceil(32)])],
            )
        }
        "packed" | FITQ2_PLAIN8_KIND => {
            let [n, k] = shape else {
                bail!("invalid linear shape")
            };
            let head = package.forms.input_rotated_head && name == package.head && r["rot_out"] == 1;
            let plain8_r64 = !unused
                && package.forms.native_plain8_rot64
                && !head
                && !vision_candidate
                && kind == FITQ2_PLAIN8_KIND
                && r["rot_in"] == 128
                && r["rot_out"] == 64;
            let (rot_in, rot_out, native_vision, native_plain8_rot64) = if plain8_r64 {
                validate_plain8_rot64_geometry(*k, *n)?;
                (128, 64, false, true)
            } else if unused || decoded {
                ensure!(*n > 0 && *k > 0 && n % 16 == 0 && k % 16 == 0, "invalid linear shape {shape:?}");
                let blocks = (rotation(r, "rot_in", *k)?, rotation(r, "rot_out", *n)?);
                ensure!(unused || rows::rotates([blocks.0, blocks.1]),
                    "no decoder for rot_in={} rot_out={}", blocks.0, blocks.1);
                (blocks.0, blocks.1, false, false)
            } else {
                if vision_candidate {
                    let ri = r["rot_in"]
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(0);
                    validate_fq6_vision_geometry(*k, *n, ri)?;
                    (ri, 1, true, false)
                } else {
                    check_slice(*n, *k)?;
                    ensure!(
                        r["rot_in"] == 128 && (r["rot_out"] == 128 || head),
                        "FITQ requires rot_in=rot_out=128, found rot_in={} rot_out={}", r["rot_in"], r["rot_out"]
                    );
                    (128, if head { 1 } else { 128 }, false, false)
                }
            };
            let link = if rot_in == 1 {
                ensure!(r["sign_in"].is_null(), "input signs without an input rotation");
                ""
            } else {
                let link = r["sign_in"].as_str().context("missing sign_in")?;
                let sign = &package.tensors[link];
                ensure!(
                    sign["kind"] == "signs" && sign["block"] == rot_in && sign["n"] == *k,
                    "invalid sign_in {link}"
                );
                link
            };
            let mut parts = vec![("s_row", "F32", vec![*n])];
            if rot_out > 1 {
                parts.push(("out_signs", "U32", vec![n.div_ceil(32)]));
            }
            let (extra, marker): (&[&str], _) = if kind == "packed" {
                ensure!(
                    r["tile_order"] == "input_major" && r["effort"].is_string(),
                    "invalid packed tile_order or effort"
                );
                let (marker, w, unit) = code(r["code"].as_str().context("missing code")?)?;
                ensure!(
                    (r["unit"].as_f64().context("missing unit")? as f32).to_bits() == unit,
                    "non-default unit"
                );
                parts.push(("streams", "U32", vec![k / 16, n / 16, w]));
                (
                    &[
                        "rot_in",
                        "rot_out",
                        "sign_in",
                        "tile_order",
                        "effort",
                        "code",
                        "unit",
                    ],
                    marker,
                )
            } else {
                parts.push(("u8", "U8", shape.to_vec()));
                (&["rot_in", "rot_out", "sign_in"], FITQ2_PLAIN8_MARKER)
            };
            let sign_in = link.to_owned();
            let kind = if unused {
                Kind::Unused
            } else if native_plain8_rot64 {
                Kind::Plain8Rot64 { sign_in }
            } else if decoded {
                ensure!(rows::decodes(marker), "no decoder for code {}", r["code"]);
                Kind::Decoded { marker, rot_in, rot_out, sign_in }
            } else if native_vision {
                ensure!(
                    marker == FITQ2_FQ6_MARKER,
                    "native vision requires fq6 (marker {FITQ2_FQ6_MARKER}), found {}",
                    r["code"]
                );
                Kind::NativeVisionFq6 { marker, rot_in, sign_in }
            } else if rot_out == 1 {
                ensure!(rows::decodes(marker), "a head without output rotation has no decoder for code {}", r["code"]);
                Kind::InputRotated { marker, sign_in }
            } else {
                Kind::Linear { marker, sign_in }
            };
            (extra, kind, parts)
        }
        "int8row"
            if (package.forms.int8row_embedding && name == package.embedding)
                || (package.forms.mapped_tables && name != package.embedding && r["role"] == "table") =>
        {
            let &[rows, cols] = shape else { bail!("invalid int8row shape") };
            ensure!(rows > 0 && cols > 0, "invalid int8row shape {shape:?}");
            (&[], Kind::Int8Row, vec![("scale", "F16", vec![rows]), ("u8", "U8", shape.to_vec())])
        }
        "packedrow" if package.forms.mapped_tables && name != package.embedding && r["role"] == "table" => {
            let &[rows, cols] = shape else { bail!("invalid packedrow shape") };
            ensure!(
                rows > 0 && cols > 0 && cols % 32 == 0,
                "invalid packedrow shape {shape:?}"
            );
            ensure!(r["effort"].is_string(), "invalid packedrow effort");
            let code_name = r["code"].as_str().context("missing code")?;
            let (marker, _tile_words, unit) = code(code_name)?;
            ensure!(
                marker == FITQ2_FQ6_MARKER,
                "packedrow code {code_name} is not supported (expected fq6)"
            );
            let unit_bits = (r["unit"].as_f64().context("missing unit")? as f32).to_bits();
            ensure!(unit_bits == unit, "non-default unit");
            let row_words = packedrow_fq6_row_words(cols)?;
            (
                &["code", "effort", "unit"],
                Kind::PackedRow { marker, unit_bits },
                vec![
                    ("scale", "F16", vec![rows]),
                    ("streams", "U32", vec![rows, row_words]),
                ],
            )
        }
        _ => bail!("storage kind {kind} is not supported by this engine"),
    };
    ensure!(
        fields.len() == 6 + extra.len() && extra.iter().all(|k| fields.contains_key(*k)),
        "unexpected tensor record fields"
    );
    Ok((kind, parts))
}

fn features(meta: &Value) -> Result<()> {
    if let Some(v) = meta.get("required_features") {
        ensure!(
            v.as_array().is_some_and(Vec::is_empty),
            "unsupported required_features {v}"
        );
    }
    Ok(())
}

fn check_addendum(bytes: &[u8], weights: &str) -> Result<Value> {
    let v = unique_json(bytes)?;
    let base = &v["base"];
    ensure!(
        v["schema"] == "cuteafd-fitq-v1" && base["weights_sha256"] == weights,
        "invalid FITQ addendum or base identity"
    );
    features(&v)?;
    let source = &v["source"];
    for k in ["repo", "revision"] {
        ensure!(
            source[k].as_str().is_some_and(|s| !s.is_empty()),
            "missing source.{k}"
        );
    }
    if !v["reply_ref"].is_null() {
        ensure!(
            v["reply_ref"]["source"] == *source,
            "reply_ref source mismatch"
        );
    }
    Ok(v)
}

fn parse_manifest_header(
    manifest: &[u8],
    addendum: Option<&[u8]>,
) -> Result<(Value, A8Block, String, Option<Value>)> {
    let root = unique_json(manifest)?;
    let meta = &root["meta"];
    ensure!(
        root["format"] == "FITQ"
            && root["version"] == 2
            && root["tile_order"] == "input_major"
            && meta["snapshot"].is_string(),
        "invalid FITQ 2.0 manifest"
    );
    features(meta)?;
    ensure!(
        meta.get("partial") == Some(&Value::Null) && meta["trim"].is_null(),
        "partial or trimmed FITQ checkpoint"
    );
    ensure!(
        meta.get("sizes").is_none() && meta.get("stats").is_none(),
        "forbidden sizes/stats"
    );
    let names = meta["names"].as_object().context("missing names")?;
    ensure!(
        names.len() == 4
            && ["embedding", "experts", "head", "layers"]
                .iter()
                .all(|k| names
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())),
        "invalid meta.names"
    );
    let a8 = A8Block::parse(meta)?;
    let weights_sha256 = meta["weights_sha256"]
        .as_str()
        .context("missing weights_sha256")?
        .to_owned();
    let addendum = addendum
        .map(|b| check_addendum(b, &weights_sha256))
        .transpose()?;
    Ok((root, a8, weights_sha256, addendum))
}

impl Manifest {
    /// The caller binds the same metadata buffers to the checkpoint identity. `forms` is what the
    /// engine of this package's model takes.
    pub fn read(
        snapshot: &Path,
        forms: Forms,
        manifest: &[u8],
        index: &[u8],
        addendum: Option<&[u8]>,
    ) -> Result<Self> {
        let (root, a8, weights_sha256, addendum) = parse_manifest_header(manifest, addendum)?;
        let (records, shards) = storage::read(snapshot, &root, &unique_json(index)?, forms)?;
        Ok(Self {
            records,
            shards,
            a8,
            weights_sha256,
            addendum,
        })
    }

    /// Validate the full manifest and index JSON, then open and validate only the physical shards
    /// containing records matched by `needed` (plus their referenced `sign_in` records). Allows a
    /// role worker (e.g. a Spark hosting only the vision or Engram shard) to open its subset
    /// without requiring absent shards from other roles.
    pub fn read_role(
        snapshot: &Path,
        forms: Forms,
        manifest: &[u8],
        index: &[u8],
        addendum: Option<&[u8]>,
        needed: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let (root, a8, weights_sha256, addendum) = parse_manifest_header(manifest, addendum)?;
        let (records, shards) =
            storage::read_role(snapshot, &root, &unique_json(index)?, forms, needed)?;
        Ok(Self {
            records,
            shards,
            a8,
            weights_sha256,
            addendum,
        })
    }

    /// The shard and header of each tensor under `prefix`, by its logical name. All must be stored unquantized.
    pub fn exact_tensors(&self, prefix: &str) -> Result<BTreeMap<&str, (&str, &SafetensorsTensorMetadata)>> {
        self.records.iter().filter(|(name, _)| name.starts_with(prefix)).map(|(name, record)| {
            ensure!(record.kind == Kind::Exact, "{name} needs an exact tensor");
            let data = record.parts.get("data").with_context(|| format!("{name} missing exact data"))?;
            Ok((name.as_str(), (record.shard.as_str(), data)))
        }).collect()
    }
}

pub fn unpack_signs(bits: &[u8], n: usize) -> Result<Vec<i8>> {
    ensure!(
        n > 0 && n % 128 == 0 && bits.len() == n / 8,
        "invalid sign extent"
    );
    Ok((0..n)
        .map(|i| {
            if bits[i / 8] & (1 << (i % 8)) == 0 {
                1
            } else {
                -1
            }
        })
        .collect())
}

/// Row-major `[N, K]` unsigned bytes to K-major 16x16 Option-C lane-order tiles.
/// Requires positive `N % 16 == 0`, `K % 16 == 0`, and `rows.len() == N * K`.
/// Validates geometry and input extent before allocating the output buffer.
pub fn retile_plain8(rows: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    let expected = transform::check_plain8_geometry(n, k)?;
    if rows.len() != expected {
        return Err(Fitq2TransformError::ExtentMismatch {
            what: "plain8 row-major input",
            expected,
            actual: rows.len(),
        }
        .into());
    }
    let mut out = vec![0u8; expected];
    transform::retile_plain8_into(rows, n, k, &mut out)?;
    Ok(out)
}
#[cfg(any(test, feature = "test-support"))]
pub mod fixture;
#[cfg(test)]
mod tests;
