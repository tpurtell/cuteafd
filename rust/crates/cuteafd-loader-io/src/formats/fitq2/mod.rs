//! FITQ 2.0 metadata and on-load layout transforms.
mod integrity;
pub use integrity::{parse as unique_json, unique_weight_map};
mod manifest;
mod rows;
pub use rows::{
    is_valid_fitq2_table_f16_scale, packedrow_fq6_row_bytes, packedrow_fq6_row_words,
    validate_fitq2_table_f16_scale, Bf16Rows, RotatedRows, DECODE_ROWS, DECODE_THREADS,
    FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
};
#[cfg(any(test, feature = "test-support"))]
pub use rows::{
    decode_int8row_row, decode_packedrow_fq6_piece, decode_packedrow_fq6_qvalues,
    decode_packedrow_fq6_row, tile_steps,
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
/// Feature flag required in `meta.required_features` iff `meta.ragged_expert_intermediate` is present (`FORMAT-3b.md` §1).
pub const RAGGED_FEATURE: &str = "ragged_expert_intermediate";
/// Feature flag in `meta.required_features` if and only if an exact record has the key `block_float` ([`Kind::BlockFloat`]).
pub const BLOCK_FLOAT_FEATURE: &str = "exact_block_float";
/// Rows and columns that share a scale of a [`Kind::BlockFloat`] matrix. The last block of a side may be smaller.
pub const BLOCK_FLOAT_BLOCK: [usize; 2] = [128, 128];
/// Kernel `ragged_map` 12-bit block-count ceiling (`n_e <= 4095`).
pub const RAGGED_MAX_BLOCKS: usize = 4095;
/// Kernel `ragged_map` 19-bit prefix-sum block-offset ceiling (`offset <= 2^19 - 1`, `KERNEL-DESIGN.md` §2).
pub const RAGGED_MAX_OFFSET: usize = (1 << 19) - 1;
/// Minimum kept-width percentage (`sum(blocks) / (E * full_blocks) >= 95%`) at which a ragged
/// routed layer stays `ZeroFilledFull` on uniform Program A (`ragged=False`); layers strictly
/// below this threshold dispatch through ragged programs (`ragged=True`) (`#1537`, Claude `#53306`).
pub const RAGGED_FILLED_THRESHOLD_PCT: usize = 95;

/// Storage and dispatch mode for one routed layer listed in `meta.ragged_expert_intermediate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaggedLayerMode {
    /// Layer keeps `>= RAGGED_FILLED_THRESHOLD_PCT`% of its full width: split-first, trailing
    /// zero-filled full width (MUST 1 + MUST 2) on uniform (`ragged=False`) Program A.
    ZeroFilledFull,
    /// Layer keeps `< RAGGED_FILLED_THRESHOLD_PCT`% of its full width: compact prefix-sum
    /// ragged storage + `ragged_map` dispatched through ragged (`ragged=True`) programs.
    Ragged,
}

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
    /// A matrix as its FP8 source has it: `F8_E4M3` values, times one FP32 scale per [`BLOCK_FLOAT_BLOCK`]. `scale` is the
    /// record of the scales, an [`Kind::Exact`] one of its own.
    BlockFloat { scale: String },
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
    /// Native packed fq6 tiles, FP32 row scales and H128 input / H64 output signs.
    Fq6Rot64 { sign_in: String },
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
    /// Allow H128/H64 fq6 matrices only at these family-selected paths.
    pub native_fq6_rot64: &'static [&'static str],
    /// Per-expert ragged intermediate widths (`meta.required_features` includes
    /// `"ragged_expert_intermediate"` and `meta.ragged_expert_intermediate` summary, `FORMAT-3b.md` §1).
    /// Fail-closed (`false`) for every family that has not opted in.
    pub ragged_experts: bool,
    /// Exact matrices in FP8 with block scales, read as [`Kind::BlockFloat`]. The catalog of the family says which ones.
    pub block_float: bool,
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
        Self::matches(self.decoded, name)
    }

    fn matches(patterns: &[&str], name: &str) -> bool {
        patterns.iter().any(|pattern| {
            pattern.split('.').count() == name.split('.').count()
                && pattern.split('.').zip(name.split('.')).all(|(want, part)| want == part
                    || want == "*" && !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        })
    }
}

/// The records of a package that its own specs depend on.
struct Package<'a> {
    tensors: &'a manifest::RawTensors,
    embedding: &'a str,
    head: &'a str,
    forms: Forms,
    /// Input signs that only unused matrices link to.
    unused_signs: BTreeSet<&'a str>,
    /// Input signs that a decoded matrix or non-128 native vision matrix (`rot_in=16`) links to.
    /// An H128-encoded matrix that shares them still validates `block == 128`.
    decoded_signs: BTreeSet<&'a str>,
    /// Whether `meta.required_features` announces [`BLOCK_FLOAT_FEATURE`].
    block_float: bool,
}

fn is_native_vision_candidate(name: &str, record: &manifest::RawTensor, head: &str) -> bool {
    name != head
        && record.kind == Some(manifest::RawKind::Packed)
        && record.code_str() == Some("fq6")
        && record.rot_out_u64() == Some(1)
        && (record.role_str() == Some("vision")
            || name.starts_with("model.visual.")
            || name.starts_with("linear_proj.")
            || name.starts_with("visual.")
            || name.starts_with("vit."))
}

impl<'a> Package<'a> {
    fn new(meta: &'a Value, tensors: &'a manifest::RawTensors, forms: Forms) -> Self {
        let name = |key: &str| meta["names"][key].as_str().unwrap_or_default();
        let head = name("head");
        let (mut unused_signs, mut used, mut decoded_signs) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for (tensor_name, record) in tensors.iter_unordered() {
            if let Some(link) = record.sign_in_str() {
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
        let block_float = meta["required_features"].as_array()
            .is_some_and(|features| features.iter().any(|feature| feature == BLOCK_FLOAT_FEATURE));
        Self { tensors, embedding: name("embedding"), head, forms, unused_signs, decoded_signs, block_float }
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
/// Validated `meta.ragged_expert_intermediate.layers.<key>` summary (`FORMAT-3b.md` §1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaggedLayerSummary {
    /// Full (config) intermediate width in 128-neuron blocks (`1..=RAGGED_MAX_BLOCKS`).
    pub full_blocks: usize,
    /// Kept 128-neuron block count `n_e` per expert `0..E` (`1 <= n_e <= full_blocks`).
    pub blocks: Vec<usize>,
}

impl RaggedLayerSummary {
    pub const fn full_intermediate(&self) -> usize {
        self.full_blocks * 128
    }

    pub fn expert_blocks(&self, expert: usize) -> Option<usize> {
        self.blocks.get(expert).copied()
    }

    pub fn expert_intermediate(&self, expert: usize) -> Option<usize> {
        self.expert_blocks(expert).map(|n| n * 128)
    }

    /// Total kept 128-neuron blocks across all experts in this layer (`sum(blocks)`).
    pub fn kept_blocks(&self) -> usize {
        self.blocks.iter().copied().sum()
    }

    /// Total full-width 128-neuron blocks across all experts in this layer (`E * full_blocks`).
    pub fn total_blocks(&self) -> usize {
        self.blocks.len().saturating_mul(self.full_blocks)
    }

    /// Kept-width fraction (`sum(blocks) / (E * full_blocks)`).
    pub fn kept_ratio(&self) -> f64 {
        let total = self.total_blocks();
        if total == 0 {
            1.0
        } else {
            self.kept_blocks() as f64 / total as f64
        }
    }

    /// Hybrid dispatch decision using exact integer comparison against [`RAGGED_FILLED_THRESHOLD_PCT`]:
    /// `sum(blocks) * 100 >= E * full_blocks * RAGGED_FILLED_THRESHOLD_PCT` -> `ZeroFilledFull`,
    /// strictly below -> `Ragged`.
    pub fn dispatch_mode(&self) -> RaggedLayerMode {
        let kept = self.kept_blocks() as u128;
        let total = self.total_blocks() as u128;
        if kept * 100 >= total * (RAGGED_FILLED_THRESHOLD_PCT as u128) {
            RaggedLayerMode::ZeroFilledFull
        } else {
            RaggedLayerMode::Ragged
        }
    }

    /// True iff this layer dispatches through compact ragged storage + ragged programs (`< 95%` kept width).
    pub fn uses_ragged_storage(&self) -> bool {
        self.dispatch_mode() == RaggedLayerMode::Ragged
    }
}

/// Validated `meta.ragged_expert_intermediate` header summary (`FORMAT-3b.md` §1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaggedExpertIntermediate {
    pub block: usize,
    pub align_blocks: usize,
    pub layers: BTreeMap<String, RaggedLayerSummary>,
}

impl RaggedExpertIntermediate {
    /// True iff at least one listed layer falls strictly below [`RAGGED_FILLED_THRESHOLD_PCT`]%
    /// and therefore requires compact ragged storage and ragged programs.
    pub fn has_ragged_layers(&self) -> bool {
        self.layers.values().any(RaggedLayerSummary::uses_ragged_storage)
    }
}

/// Per-rank contiguous 128-neuron block slice of one ragged expert (`FORMAT-3b.md` §4, MUST 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaggedExpertShard {
    pub start_blocks: usize,
    pub count_blocks: usize,
}

impl RaggedExpertShard {
    /// Compute rank `rank`'s contiguous 128-neuron block slice of expert `global_e` (original
    /// expert index in the layer, before EP/cache/slot remapping) with `n_e` total blocks across
    /// `world` TP ranks:
    ///
    /// `q = n_e / world`, `m = n_e % world`,
    /// `count(e, r) = q + usize::from((r + world - (e % world)) % world < m)`,
    /// `start(e, r) = sum_{s < r} count(e, s)`.
    pub fn for_expert(n_e: usize, global_e: usize, world: usize, rank: usize) -> Result<Self> {
        ensure!(
            world > 0 && rank < world,
            "invalid ragged TP rank {rank} for world {world}"
        );
        ensure!(n_e > 0, "ragged expert {global_e} has zero intermediate blocks");
        let q = n_e / world;
        let m = n_e % world;
        let e_mod = global_e % world;
        let count_at = |r: usize| -> usize {
            let rotated = (r + world - e_mod) % world;
            q + usize::from(rotated < m)
        };
        let mut start_blocks = 0usize;
        for s in 0..rank {
            start_blocks += count_at(s);
        }
        let count_blocks = count_at(rank);
        Ok(Self {
            start_blocks,
            count_blocks,
        })
    }

    pub const fn start_neurons(self) -> usize {
        self.start_blocks * 128
    }

    pub const fn count_neurons(self) -> usize {
        self.count_blocks * 128
    }

    pub const fn neuron_range(self) -> std::ops::Range<usize> {
        let start = self.start_neurons();
        start..start + self.count_neurons()
    }

    pub const fn tile_range(self) -> std::ops::Range<usize> {
        let start = self.start_blocks * 8;
        start..start + self.count_blocks * 8
    }
}

#[derive(Debug, Clone)]
pub struct Manifest {
    pub records: BTreeMap<String, Record>,
    /// Physical shard filenames validated by [`Manifest::read`] in manifest order.
    pub shards: Vec<String>,
    pub a8: A8Block,
    pub weights_sha256: String,
    pub addendum: Option<Value>,
    /// Validated `meta.names.layers` prefix (e.g. `"layers."`, `"model.layers."`).
    pub names_layers: String,
    /// Validated `meta.names.experts` segment (e.g. `"experts"`, `"mlp.experts"`).
    pub names_experts: String,
    /// Validated `meta.ragged_expert_intermediate` summary when `"ragged_expert_intermediate"`
    /// is declared in `meta.required_features`.
    pub ragged: Option<RaggedExpertIntermediate>,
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
fn rotation(val: Option<&manifest::RawU64>, field: &str, size: usize) -> Result<usize> {
    val.and_then(manifest::RawU64::as_u64)
        .map(|n| n as usize)
        .filter(|n| n.is_power_of_two() && size % n == 0)
        .with_context(|| format!("invalid {field} for {size} values"))
}

/// The record of the scales of the exact matrix `r`, which has the key `block_float`. The only place that reads its keys.
fn block_float_scale(r: &manifest::RawTensor, shape: &[usize], package: &Package<'_>) -> Result<String> {
    ensure!(package.block_float, "block_float without \"{BLOCK_FLOAT_FEATURE}\" in required_features");
    let form = r
        .block_float
        .as_ref()
        .and_then(Value::as_object)
        .context("block_float must be a JSON object")?;
    ensure!(form.len() == 3 && ["format", "block", "scale"].iter().all(|key| form.contains_key(*key)),
        "block_float must have exact keys [\"format\", \"block\", \"scale\"]");
    ensure!(r.dtype_str() == Some("F8_E4M3") && form["format"] == "fp8" && form["block"] == serde_json::json!(BLOCK_FLOAT_BLOCK),
        "no program for {} in block_float format {} with blocks of {}",
        r.dtype.as_ref().map_or_else(|| "null".into(), manifest::RawString::display_json),
        form["format"], form["block"]);
    let &[n, k] = shape else { bail!("invalid block_float shape {shape:?}") };
    ensure!(n > 0 && k > 0, "invalid block_float shape {shape:?}");
    let name = form["scale"].as_str().context("block_float.scale must name a record")?;
    let [rows, columns] = BLOCK_FLOAT_BLOCK;
    let Some(scale) = package.tensors.get(name) else {
        bail!("block_float.scale {name} is no exact F32 record with one scale per block");
    };
    // The scales lie row by row, whatever shape their record has.
    let count = scale.shape_product();
    ensure!(scale.kind == Some(manifest::RawKind::Exact) && scale.dtype_str() == Some("F32") && scale.block_float.is_none()
        && count == Some((n.div_ceil(rows) * k.div_ceil(columns)) as u64),
        "block_float.scale {name} is no exact F32 record with one scale per block");
    ensure!(scale.role == r.role && scale.layer == r.layer, "block_float.scale {name} has another role or layer");
    Ok(name.to_owned())
}

type Specs<'a> = Vec<(&'static str, &'a str, Vec<usize>)>;
fn specs<'a>(name: &str, r: &'a manifest::RawTensor, shape: &[usize], package: &Package<'_>) -> Result<(Kind, Specs<'a>)> {
    let kind = r.kind.as_ref().and_then(manifest::RawKind::as_str).context("missing kind")?;
    let vision_candidate = package.forms.native_fq6_vision
        && is_native_vision_candidate(name, r, package.head);
    let unused = package.forms.unused(name) && !vision_candidate;
    let decoded = !unused && package.forms.decoded(name);
    ensure!(!r.not_object, "expected tensor record");
    let (extra_count, has_required_extra, kind, parts) = match kind {
        "exact" => {
            let has_bf = r.block_float.is_some();
            (
                1 + usize::from(has_bf),
                r.dtype.is_some(),
                if has_bf {
                    Kind::BlockFloat { scale: block_float_scale(r, shape, package)? }
                } else {
                    Kind::Exact
                },
                vec![(
                    "data",
                    r.dtype_str().context("missing dtype")?,
                    shape.to_vec(),
                )],
            )
        }
        "signs" => {
            let [n] = shape else {
                bail!("invalid signs shape")
            };
            let unused = package.unused_signs.contains(name);
            ensure!(*n > 0 && r.n_u64() == Some(*n as u64), "invalid signs length");
            if unused || package.decoded_signs.contains(name) {
                rotation(r.block.as_ref(), "block", *n)?;
            } else {
                ensure!(n % 128 == 0 && r.block_u64() == Some(128), "invalid signs block or length");
            }
            (
                2,
                r.block.is_some() && r.n.is_some(),
                if unused { Kind::Unused } else { Kind::Signs },
                vec![("bits", "U32", vec![n.div_ceil(32)])],
            )
        }
        "packed" | FITQ2_PLAIN8_KIND => {
            let [n, k] = shape else {
                bail!("invalid linear shape")
            };
            let head = package.forms.input_rotated_head && name == package.head && r.rot_out_u64() == Some(1);
            let plain8_r64 = !unused
                && package.forms.native_plain8_rot64
                && !head
                && !vision_candidate
                && kind == FITQ2_PLAIN8_KIND
                && r.rot_in_u64() == Some(128)
                && r.rot_out_u64() == Some(64);
            let fq6_r64 = !unused && !head && !vision_candidate
                && kind == "packed" && r.code_str() == Some("fq6")
                && r.rot_in_u64() == Some(128) && r.rot_out_u64() == Some(64)
                && Forms::matches(package.forms.native_fq6_rot64, name);
            let (rot_in, rot_out, native_vision, native_plain8_rot64) = if fq6_r64 {
                ensure!(*k > 0 && *n > 0 && k % 128 == 0 && n % 64 == 0,
                    "native fq6 H128/H64 shape mismatch {shape:?}");
                (128, 64, false, false)
            } else if plain8_r64 {
                validate_plain8_rot64_geometry(*k, *n)?;
                (128, 64, false, true)
            } else if unused || decoded {
                ensure!(*n > 0 && *k > 0 && n % 16 == 0 && k % 16 == 0, "invalid linear shape {shape:?}");
                let blocks = (rotation(r.rot_in.as_ref(), "rot_in", *k)?, rotation(r.rot_out.as_ref(), "rot_out", *n)?);
                ensure!(unused || rows::rotates([blocks.0, blocks.1]),
                    "no decoder for rot_in={} rot_out={}", blocks.0, blocks.1);
                (blocks.0, blocks.1, false, false)
            } else {
                if vision_candidate {
                    let ri = r.rot_in_u64().and_then(|v| usize::try_from(v).ok()).unwrap_or(0);
                    validate_fq6_vision_geometry(*k, *n, ri)?;
                    (ri, 1, true, false)
                } else {
                    check_slice(*n, *k)?;
                    let fmt_rot = |v: Option<&manifest::RawU64>| v.map_or_else(|| "null".into(), ToString::to_string);
                    ensure!(
                        r.rot_in_u64() == Some(128) && (r.rot_out_u64() == Some(128) || head),
                        "FITQ requires rot_in=rot_out=128, found rot_in={} rot_out={}",
                        fmt_rot(r.rot_in.as_ref()), fmt_rot(r.rot_out.as_ref())
                    );
                    (128, if head { 1 } else { 128 }, false, false)
                }
            };
            let link = if rot_in == 1 {
                ensure!(
                    r.sign_in.as_ref().is_none_or(manifest::RawSignIn::is_null),
                    "input signs without an input rotation"
                );
                ""
            } else {
                let link = r.sign_in_str().context("missing sign_in")?;
                let sign = package.tensors.get(link);
                ensure!(
                    sign.is_some_and(|s| s.is_signs_with(rot_in as u64, *k as u64)),
                    "invalid sign_in {link}"
                );
                link
            };
            let mut parts = vec![("s_row", "F32", vec![*n])];
            if rot_out > 1 {
                parts.push(("out_signs", "U32", vec![n.div_ceil(32)]));
            }
            let (extra_count, has_extra, marker) = if kind == "packed" {
                ensure!(
                    r.tile_order == Some(true) && r.effort == Some(true),
                    "invalid packed tile_order or effort"
                );
                let code_name = r.code_str().context("missing code")?;
                let (marker, w, unit) = code(code_name)?;
                ensure!(
                    (r.unit.and_then(manifest::RawF64::as_f64).context("missing unit")? as f32).to_bits() == unit,
                    "non-default unit"
                );
                parts.push(("streams", "U32", vec![k / 16, n / 16, w]));
                (
                    7,
                    r.rot_in.is_some()
                        && r.rot_out.is_some()
                        && r.sign_in.is_some()
                        && r.tile_order.is_some()
                        && r.effort.is_some()
                        && r.code.is_some()
                        && r.unit.is_some(),
                    marker,
                )
            } else {
                parts.push(("u8", "U8", shape.to_vec()));
                (
                    3,
                    r.rot_in.is_some() && r.rot_out.is_some() && r.sign_in.is_some(),
                    FITQ2_PLAIN8_MARKER,
                )
            };
            let sign_in = link.to_owned();
            let code_disp = || r.code_str().map_or_else(|| "null".into(), |s| format!("{s:?}"));
            let kind = if unused {
                Kind::Unused
            } else if fq6_r64 {
                Kind::Fq6Rot64 { sign_in }
            } else if native_plain8_rot64 {
                Kind::Plain8Rot64 { sign_in }
            } else if decoded {
                ensure!(rows::decodes(marker), "no decoder for code {}", code_disp());
                Kind::Decoded { marker, rot_in, rot_out, sign_in }
            } else if native_vision {
                ensure!(
                    marker == FITQ2_FQ6_MARKER,
                    "native vision requires fq6 (marker {FITQ2_FQ6_MARKER}), found {}",
                    code_disp()
                );
                Kind::NativeVisionFq6 { marker, rot_in, sign_in }
            } else if rot_out == 1 {
                ensure!(rows::decodes(marker), "a head without output rotation has no decoder for code {}", code_disp());
                Kind::InputRotated { marker, sign_in }
            } else {
                Kind::Linear { marker, sign_in }
            };
            (extra_count, has_extra, kind, parts)
        }
        "int8row"
            if (package.forms.int8row_embedding && name == package.embedding)
                || (package.forms.mapped_tables && name != package.embedding && r.role_str() == Some("table")) =>
        {
            let &[rows, cols] = shape else { bail!("invalid int8row shape") };
            ensure!(rows > 0 && cols > 0, "invalid int8row shape {shape:?}");
            (0, true, Kind::Int8Row, vec![("scale", "F16", vec![rows]), ("u8", "U8", shape.to_vec())])
        }
        "packedrow" if package.forms.mapped_tables && name != package.embedding && r.role_str() == Some("table") => {
            let &[rows, cols] = shape else { bail!("invalid packedrow shape") };
            ensure!(
                rows > 0 && cols > 0 && cols % 32 == 0,
                "invalid packedrow shape {shape:?}"
            );
            ensure!(r.effort == Some(true), "invalid packedrow effort");
            let code_name = r.code_str().context("missing code")?;
            let (marker, _tile_words, unit) = code(code_name)?;
            ensure!(
                marker == FITQ2_FQ6_MARKER,
                "packedrow code {code_name} is not supported (expected fq6)"
            );
            let unit_bits = (r.unit.and_then(manifest::RawF64::as_f64).context("missing unit")? as f32).to_bits();
            ensure!(unit_bits == unit, "non-default unit");
            let row_words = packedrow_fq6_row_words(cols)?;
            (
                3,
                r.code.is_some() && r.effort.is_some() && r.unit.is_some(),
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
        !r.has_unknown && has_required_extra && r.field_count == 6 + extra_count,
        "unexpected tensor record fields"
    );
    Ok((kind, parts))
}

fn is_canonical_decimal(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'))
}

fn is_valid_ragged_layer_key(key: &str) -> bool {
    if is_canonical_decimal(key) {
        return true;
    }
    key.strip_prefix("mtp.")
        .is_some_and(is_canonical_decimal)
}

fn parse_ragged_summary(val: &Value) -> Result<RaggedExpertIntermediate> {
    let obj = val
        .as_object()
        .with_context(|| format!("meta.{RAGGED_FEATURE} must be a JSON object"))?;
    ensure!(
        obj.len() == 3
            && obj.contains_key("block")
            && obj.contains_key("align_blocks")
            && obj.contains_key("layers"),
        "meta.{RAGGED_FEATURE} must have exact keys [\"block\", \"align_blocks\", \"layers\"]"
    );
    let block = obj["block"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("meta.{RAGGED_FEATURE}.block must be an integer"))?;
    ensure!(
        block == 128,
        "meta.{RAGGED_FEATURE}.block must be 128, found {block}"
    );
    let align_blocks = obj["align_blocks"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("meta.{RAGGED_FEATURE}.align_blocks must be an integer"))?;
    ensure!(
        align_blocks >= 1,
        "meta.{RAGGED_FEATURE}.align_blocks must be >= 1, found {align_blocks}"
    );
    let raw_layers = obj["layers"]
        .as_object()
        .with_context(|| format!("meta.{RAGGED_FEATURE}.layers must be a JSON object"))?;
    ensure!(
        !raw_layers.is_empty(),
        "meta.{RAGGED_FEATURE}.layers must be non-empty"
    );
    let mut layers = BTreeMap::new();
    for (key, entry) in raw_layers {
        ensure!(
            is_valid_ragged_layer_key(key),
            "meta.{RAGGED_FEATURE}.layers key {key:?} must be canonical \"<l>\" or \"mtp.<i>\""
        );
        let lobj = entry.as_object().with_context(|| {
            format!("meta.{RAGGED_FEATURE}.layers.{key} must be a JSON object")
        })?;
        ensure!(
            lobj.len() == 2 && lobj.contains_key("full_blocks") && lobj.contains_key("blocks"),
            "meta.{RAGGED_FEATURE}.layers.{key} must have exact keys [\"full_blocks\", \"blocks\"]"
        );
        let full_blocks = lobj["full_blocks"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .with_context(|| {
                format!("meta.{RAGGED_FEATURE}.layers.{key}.full_blocks must be an integer")
            })?;
        ensure!(
            (1..=RAGGED_MAX_BLOCKS).contains(&full_blocks),
            "meta.{RAGGED_FEATURE}.layers.{key}.full_blocks={full_blocks} outside 1..={RAGGED_MAX_BLOCKS}"
        );
        let raw_blocks = lobj["blocks"].as_array().with_context(|| {
            format!("meta.{RAGGED_FEATURE}.layers.{key}.blocks must be an array")
        })?;
        ensure!(
            !raw_blocks.is_empty(),
            "meta.{RAGGED_FEATURE}.layers.{key}.blocks must be non-empty"
        );
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        let mut has_shrunk = false;
        for (e, v) in raw_blocks.iter().enumerate() {
            let n_e = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .with_context(|| {
                    format!(
                        "meta.{RAGGED_FEATURE}.layers.{key}.blocks[{e}] must be a non-negative integer"
                    )
                })?;
            ensure!(
                (1..=RAGGED_MAX_BLOCKS).contains(&n_e) && n_e <= full_blocks,
                "meta.{RAGGED_FEATURE}.layers.{key}.blocks[{e}]={n_e} outside 1..=min(full_blocks={full_blocks}, {RAGGED_MAX_BLOCKS})"
            );
            ensure!(
                n_e % align_blocks == 0,
                "meta.{RAGGED_FEATURE}.layers.{key}.blocks[{e}]={n_e} is not a multiple of align_blocks={align_blocks}"
            );
            if n_e < full_blocks {
                has_shrunk = true;
            }
            blocks.push(n_e);
        }
        ensure!(
            has_shrunk,
            "meta.{RAGGED_FEATURE}.layers.{key} has no expert narrower than full_blocks={full_blocks}"
        );
        layers.insert(key.clone(), RaggedLayerSummary { full_blocks, blocks });
    }
    Ok(RaggedExpertIntermediate {
        block,
        align_blocks,
        layers,
    })
}

fn features(meta: &Value, forms: Forms) -> Result<bool> {
    let Some(v) = meta.get("required_features") else {
        return Ok(false);
    };
    let arr = v
        .as_array()
        .with_context(|| format!("unsupported required_features {v}"))?;
    let mut seen = BTreeSet::new();
    let mut has_ragged = false;
    for item in arr {
        let Some(name) = item.as_str() else {
            bail!("unsupported required_features {v}");
        };
        ensure!(
            seen.insert(name),
            "duplicate entry {name:?} in required_features"
        );
        match name {
            RAGGED_FEATURE => {
                ensure!(
                    forms.ragged_experts,
                    "unsupported required_features {v}"
                );
                has_ragged = true;
            }
            BLOCK_FLOAT_FEATURE => ensure!(forms.block_float, "unsupported required_features {v}"),
            _ => bail!("unsupported required_features {v}"),
        }
    }
    Ok(has_ragged)
}

fn check_addendum(bytes: &[u8], weights: &str) -> Result<Value> {
    let v = unique_json(bytes)?;
    let base = &v["base"];
    ensure!(
        v["schema"] == "cuteafd-fitq-v1" && base["weights_sha256"] == weights,
        "invalid FITQ addendum or base identity"
    );
    let _ = features(&v, Forms::default())?;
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

struct ParsedManifestHeader {
    parsed: manifest::ParsedManifest,
    a8: A8Block,
    weights_sha256: String,
    addendum: Option<Value>,
    names_layers: String,
    names_experts: String,
    ragged: Option<RaggedExpertIntermediate>,
}

fn parse_manifest_header(
    manifest_bytes: &[u8],
    addendum: Option<&[u8]>,
    forms: Forms,
) -> Result<ParsedManifestHeader> {
    let parsed = manifest::parse(manifest_bytes)?;
    let meta = &parsed.meta;
    ensure!(
        parsed.format == "FITQ"
            && parsed.version == 2
            && parsed.tile_order == "input_major"
            && meta["snapshot"].is_string(),
        "invalid FITQ 2.0 manifest"
    );
    let has_ragged_feature = features(meta, forms)?;
    let ragged = match (has_ragged_feature, meta.get(RAGGED_FEATURE)) {
        (true, Some(val)) if !val.is_null() => Some(parse_ragged_summary(val)?),
        (true, _) => bail!(
            "required_features includes \"{RAGGED_FEATURE}\" but meta.{RAGGED_FEATURE} is missing"
        ),
        (false, Some(_)) => bail!(
            "meta.{RAGGED_FEATURE} is present without \"{RAGGED_FEATURE}\" in required_features"
        ),
        (false, None) => None,
    };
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
    let names_layers = names["layers"].as_str().unwrap().to_owned();
    let names_experts = names["experts"].as_str().unwrap().to_owned();
    let a8 = A8Block::parse(meta)?;
    let weights_sha256 = meta["weights_sha256"]
        .as_str()
        .context("missing weights_sha256")?
        .to_owned();
    let addendum = addendum
        .map(|b| check_addendum(b, &weights_sha256))
        .transpose()?;
    Ok(ParsedManifestHeader {
        parsed,
        a8,
        weights_sha256,
        addendum,
        names_layers,
        names_experts,
        ragged,
    })
}

fn strip_layers_prefix<'a>(s: &'a str, names_layers: &str) -> Option<(&'a str, usize)> {
    let base = names_layers.trim_end_matches('.');
    let rest = s.strip_prefix(base)?.strip_prefix('.')?;
    Some((rest, base.len() + 1))
}

fn match_experts_segment<'a>(after_idx: &'a str, names_experts: &str) -> Option<&'a str> {
    let exact_prefix = format!("{names_experts}.");
    if let Some(rest) = after_idx.strip_prefix(&exact_prefix) {
        return Some(rest);
    }
    if names_experts == "experts" {
        for mid in ["mlp.experts.", "ffn.experts.", "block_sparse_moe.experts."] {
            if let Some(rest) = after_idx.strip_prefix(mid) {
                return Some(rest);
            }
        }
    }
    None
}

/// Extract `(summary_key, record_layer_prefix, expert_index, projection_stem)` from a routed
/// expert record name using the manifest's `meta.names.{layers,experts}` grammar (`FORMAT-3b.md` §1).
///
/// Accepts:
/// - `<names_layers><l>.<names_experts>.<e>.<proj>[.weight]` -> key `"<l>"`
/// - `mtp.layers.<i>.<names_experts>.<e>.<proj>[.weight]` -> key `"mtp.<i>"`
/// - `mtp_layers.<i>.<names_experts>.<e>.<proj>[.weight]` -> key `"mtp.<i>"`
pub(super) fn parse_routed_record_key<'a>(
    name: &'a str,
    names_layers: &str,
    names_experts: &str,
) -> Option<(String, &'a str, usize, &'a str)> {
    let parse_rest =
        |rest: &'a str, is_mtp: bool, head_len: usize| -> Option<(String, &'a str, usize, &'a str)> {
            let (idx_str, after_idx) = rest.split_once('.')?;
            if !is_canonical_decimal(idx_str) {
                return None;
            }
            let after_experts = match_experts_segment(after_idx, names_experts)?;
            let (exp_str, proj_raw) = after_experts.split_once('.')?;
            if !is_canonical_decimal(exp_str) {
                return None;
            }
            let expert: usize = exp_str.parse().ok()?;
            let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
            if !matches!(
                proj,
                "gate_up"
                    | "gate_up_proj"
                    | "gate"
                    | "gate_proj"
                    | "up"
                    | "up_proj"
                    | "w1"
                    | "w3"
                    | "down"
                    | "down_proj"
                    | "w2"
            ) {
                return None;
            }
            let key = if is_mtp {
                format!("mtp.{idx_str}")
            } else {
                idx_str.to_owned()
            };
            let layer_prefix_len = head_len + idx_str.len();
            Some((key, &name[..layer_prefix_len], expert, proj))
        };
    if let Some((rest, head_len)) = strip_layers_prefix(name, names_layers) {
        return parse_rest(rest, false, head_len);
    }
    if let Some(rest) = name.strip_prefix("mtp.layers.") {
        return parse_rest(rest, true, "mtp.layers.".len());
    }
    if let Some(rest) = name.strip_prefix("mtp_layers.") {
        return parse_rest(rest, true, "mtp_layers.".len());
    }
    None
}

impl Manifest {
    /// Resolve a routed layer prefix (the prefix before `.experts.`, e.g. `"layers.5"`,
    /// `"model.layers.5.mlp"`, `"mtp_layers.0"`, `"mtp.layers.0"`) to its `FORMAT-3b.md` §1
    /// summary key (`"<l>"` or `"mtp.<i>"`).
    pub fn ragged_summary_key(&self, layer_prefix: &str) -> Option<String> {
        let check_suffix = |suffix: Option<&str>| -> bool {
            match suffix {
                None => self.names_experts == "experts",
                Some(s) => {
                    format!("{s}.experts") == self.names_experts
                        || (self.names_experts == "experts"
                            && matches!(s, "mlp" | "ffn" | "block_sparse_moe"))
                }
            }
        };
        if let Some((rest, _)) = strip_layers_prefix(layer_prefix, &self.names_layers) {
            let (idx, suffix) = match rest.split_once('.') {
                Some((i, s)) => (i, Some(s)),
                None => (rest, None),
            };
            if is_canonical_decimal(idx) && check_suffix(suffix) {
                return Some(idx.to_owned());
            }
        }
        for mtp_head in ["mtp.layers.", "mtp_layers."] {
            if let Some(rest) = layer_prefix.strip_prefix(mtp_head) {
                let (idx, suffix) = match rest.split_once('.') {
                    Some((i, s)) => (i, Some(s)),
                    None => (rest, None),
                };
                if is_canonical_decimal(idx) && check_suffix(suffix) {
                    return Some(format!("mtp.{idx}"));
                }
            }
        }
        None
    }

    /// Look up the validated `FORMAT-3b.md` §1 ragged summary for routed layer `layer_prefix`, if listed.
    pub fn ragged_layer(&self, layer_prefix: &str) -> Option<&RaggedLayerSummary> {
        let ragged = self.ragged.as_ref()?;
        let key = self.ragged_summary_key(layer_prefix)?;
        ragged.layers.get(&key)
    }

    /// The caller binds the same metadata buffers to the checkpoint identity. `forms` is what the
    /// engine of this package's model takes.
    pub fn read(
        snapshot: &Path,
        forms: Forms,
        manifest: &[u8],
        index: &[u8],
        addendum: Option<&[u8]>,
    ) -> Result<Self> {
        let hdr = parse_manifest_header(manifest, addendum, forms)?;
        let weights = integrity::parse_index(index)?;
        let (records, shards) = storage::read(
            snapshot,
            &hdr.parsed,
            &weights,
            forms,
            &hdr.names_layers,
            &hdr.names_experts,
            hdr.ragged.as_ref(),
        )?;
        Ok(Self {
            records,
            shards,
            a8: hdr.a8,
            weights_sha256: hdr.weights_sha256,
            addendum: hdr.addendum,
            names_layers: hdr.names_layers,
            names_experts: hdr.names_experts,
            ragged: hdr.ragged,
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
        let hdr = parse_manifest_header(manifest, addendum, forms)?;
        let weights = integrity::parse_index(index)?;
        let (records, shards) = storage::read_role(
            snapshot,
            &hdr.parsed,
            &weights,
            forms,
            &hdr.names_layers,
            &hdr.names_experts,
            hdr.ragged.as_ref(),
            needed,
        )?;
        Ok(Self {
            records,
            shards,
            a8: hdr.a8,
            weights_sha256: hdr.weights_sha256,
            addendum: hdr.addendum,
            names_layers: hdr.names_layers,
            names_experts: hdr.names_experts,
            ragged: hdr.ragged,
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
