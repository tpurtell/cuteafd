//! Native FITQ 2.0 catalog, Spark (`1, 2, 4, 8`) & RTX (`1, 2`) memory table,
//! prefill policy (`#31367` + three-state `a8_block_size`), and program-bank
//! verification for Qwen4-35B-A3B (`qwen4_moe`, #930).
//!
//! Normative contracts enforced fail-closed:
//! - Single quantized dense core (`fq6` default; `plain8` allowed if present on the
//!   keep-list), `rot_in = rot_out = 128`, NO MC views (`CORE_VIEW != original` and
//!   `cuteafd-mc.json` are refused).
//! - Exact per-pair routed expert pricing (all 12 native pairs in `FITQ_ROUTED_PAIRS`
//!   plus flat half-steps and integer codes, including Ask #333 `fq2p5+fq3p5` (3 bpw),
//!   `fq3p5+fq4p5` (4 bpw), `fq3+fq3p5` (3.25), flat `fq3p5` (3.5), `fq3p5+fq4` (3.75))
//!   with zero K4 conflation. A checkpoint no exported pair decodes (3+ routed codes, low codes,
//!   unexported pairs) binds the `#1053` slot-class programs, each layer staging its own codes.
//! - Three-state `a8_block_size`: `Default` and `Block(128)` permit A8; `WholeToken`
//!   (`null`) and any other `Block(n != 128)` refuse forced A8 and downgrade `auto`
//!   to A16.
//! - `#31367` / `#1194` Spark routed prefill policy: `auto` selects Spark INT8 for all 12
//!   native gated FITQ pairs (`FITQ_ROUTED_PAIRS`, including `fq2p5+fq3p5`, `fq3p5+fq4p5`,
//!   `fq3+fq3p5`, flat `fq3p5`, `fq3p5+fq4`, `fq2+fq3`, and `[4, 1046]`) and slot packages
//!   when shipped and permitted by `a8_block_size`, falls back to Spark A16 when an installed
//!   Spark layout lacks A8 programs, and refuses forced A8 wherever unsupported.
//! - Spark worlds `1, 2, 4, 8`:
//!   - `1`: `ep=1, tp=1, width=512, experts=256` (`tp1-rank0`)
//!   - `2`: `ep=1, tp=2, width=256, experts=256` (`tp2-rank{0..1}`)
//!   - `4`: `ep=1, tp=4, width=128, experts=256` (`tp4-rank{0..3}`)
//!   - `8`: `ep=2, tp=4, width=128, experts=128` (`tp8-rank{0..7}` — EP2 x TP4 because
//!     pure intermediate TP8 would produce `512 / 8 = 64`, violating `rot_in=rot_out=128`)
//!   Uneven Spark worlds (`3, 5, 6, 7`) and `> 8` are refused fail-closed.
//! - Zero `"other"` memory bucket on every RTX and Spark rank, strict batch-invariant
//!   decode (`decode_rows == 64`, decode capacities `<= 128` strictly A16).

#[path = "fitq2_plan.rs"]
mod plan;
#[path = "fitq2_mtp.rs"]
mod mtp;
#[path = "fitq2_expert_cache.rs"]
mod expert_cache;
pub use expert_cache::*;
pub use mtp::{MtpQuantized, MtpNative, MtpNativeFormat};
pub use plan::*;

use super::{
    core::{compact_core_shape, expected as keep_list_expected},
    core_admission::{CoreCharges, CoreStageLayout, SplitCore},
    moe_fp8::{Publication, Qwen4MoeFp8},
    Qwen4Config,
};
use crate::placement::families::qwen4::moe_plan::{
    self, MountMode, DECODE_ROWS, PUSH_RING_STAGING_BYTES,
};
use anyhow::{bail, ensure, Context, Result};
#[cfg(any(test, feature = "test-support"))]
use cuteafd_loader_io::formats::exl3_storage::FITQ_FQ2;
use cuteafd_core::{
    memory_layout::{
        spark_arena_driver_overhead_bytes, Basis, Category, Item as MemoryItem, ItemLifetime,
        DRIVER_PAGE_TABLES_GROUP, SPARK_WORKER_PROCESS_RESIDENT_BYTES,
        SPARK_WORKER_PROCESS_RESIDENT_GROUP,
    },
    Exl3RowPolicy, ExecutionOwner, ExpertGeometry, SparkEndpoint, SparkIngress, SparkReplyFormat,
};
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    exl3_storage::{
        bits_tag, fitq_routed_code, fitq_srow_header_bytes, tier_tag, tile_bytes, trellis_bytes, trellis_width,
        Exl3Codebook, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6,
    },
    fitq2::{check_config, check_slice, slots::SlotKernel, A8Block, Kind, Record},
};
use cuteafd_loader_placement::{
    formats::{fitq2::{Fitq2RoutedAbi, Fitq2RoutedPrograms, RtxWorkspace}, trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout}},
    placement::{SparkIoBytes, SparkWorkingSet},
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill::{self, CorePrecision, Mode, Policy, Request, ROUTED_DECODE_ROWS},
        fitq_programs::Int8Programs,
    },
    serving_capacity::{
        exl3_rtx_output_bytes, exl3_workspace_bytes, Exl3Epilogue, Exl3WorkspaceAlign,
        Exl3WorkspaceLayout, PackedWeightRegions, WeightArenaLayout,
    },
};
use cuteafd_loader_plan::plan::fitq_bank::{
    self, bank_ships_a8, load_installed_manifests, package_root_beside, pkg_root_has_spark_layouts, OfflineRecipe,
    RoutedLayout, TileOrder,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

/// Mandatory Hadamard rotation width on both input and output axes for FITQ 2.0.
pub const FITQ2_ROTATION_WIDTH: usize = 128;

/// Fixed batch-invariant decode/verify capacity for Qwen4 MoE.
pub const FITQ2_DECODE_ROWS: usize = DECODE_ROWS;

/// Supported Spark world sizes for Qwen4 MoE native FITQ 2.0 (`1, 2, 4` pure TP;
/// `8` = EP2 x TP4 so every rank stays H128-aligned at width 128).
pub const FITQ2_SPARK_WORLDS: &[usize] = &[1, 2, 4, 8];

/// Supported RTX coordinator world sizes.
pub const FITQ2_RTX_WORLDS: &[usize] = &[1, 2];

/// Dense codes with native Qwen4 programs. Each projection still needs its exact bank entry.
pub const FITQ2_DENSE_CORE_CODES: &[usize] = &[FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6, 8];

/// Native FITQ target widths for placement, mounted staging and push. Only fq6 uses a different storage marker.
pub const FITQ2_DENSE_WIDTHS: &[usize] = &[FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, 6, 8];

/// Decode/verify capacity specializations (strictly A16).
pub const FITQ2_DECODE_CAPACITIES: &[u32] = &[1, 16, 80, 128];

/// Ask #333 Qwen4 FITQ 2.0 canonical 3 bpw routed pair (`fq2p5+fq3p5`).
pub const QWEN4_FITQ2_3BPW_PAIR: [usize; 2] = [FITQ_Q3K2P5, FITQ_Q2K3P5];

/// Ask #333 Qwen4 FITQ 2.0 canonical 4 bpw routed pair (`fq3p5+fq4p5`).
pub const QWEN4_FITQ2_4BPW_PAIR: [usize; 2] = [FITQ_Q2K3P5, FITQ_Q3K4P5];

/// Ask #333 Qwen4 FITQ 2.0 flat `K3.5` canonical pair (`fq3p5` active + empty `fq4`).
pub const QWEN4_FITQ2_FLAT_3P5_PAIR: [usize; 2] = [FITQ_Q2K3P5, 4];

/// Qwen4 FITQ 2.0 3.25 bpw pair (`fq3+fq3p5`).
pub const QWEN4_FITQ2_3P25_PAIR: [usize; 2] = [FITQ_FQ3, FITQ_Q2K3P5];

/// Qwen4 FITQ 2.0 3.75 bpw pair (`fq3p5+fq4`).
pub const QWEN4_FITQ2_3P75_PAIR: [usize; 2] = [FITQ_Q2K3P5, 4];

/// Effective bits per weight of a FITQ 2.0 code marker.
pub fn code_bits_per_weight(code: usize) -> Result<f64> {
    if code == 8 {
        return Ok(8.0);
    }
    ensure!(
        fitq_routed_code(code),
        "code marker {code} is not a supported FITQ 2.0 routed/core code"
    );
    Ok(trellis_width(code) as f64 / 16.0)
}

/// Resolve the checkpoint's active routed-expert code set into its canonical
/// two-tier decoder pair (`cuteafd_ffi::FITQ_ROUTED_PAIRS`).
///
/// - Fails closed on 0 codes, non-routed codes (`plain8`, etc.),
///   unsupported 2-code combinations, and 3+ routed codes (those take the `#1053` slot programs,
///   [`Qwen4Fitq2Catalog::routed`]).
/// - Maps every flat uniform code (integer or half-step, including Ask #333 flat
///   `fq3p5` -> `[10235, 4]`) to its canonical exported pair with an empty sibling tier.
pub fn resolve_routed_pair(codes: &BTreeSet<usize>) -> Result<[usize; 2]> {
    ensure!(
        !codes.is_empty(),
        "Qwen4 MoE FITQ 2.0 checkpoint has no active routed-expert codes"
    );
    for &code in codes {
        ensure!(
            fitq_routed_code(code),
            "Qwen4 MoE FITQ 2.0 routed expert uses unsupported code marker {code} ({})",
            bits_tag(code)
        );
    }
    ensure!(
        codes.len() <= 2,
        "Qwen4 MoE FITQ 2.0 checkpoint uses {} routed codes ({}); an exported pair program decodes \
         at most 2 codes per checkpoint (3+ codes take the #1053 slot programs)",
        codes.len(),
        {
            let mut by_width: Vec<usize> = codes.iter().copied().collect();
            by_width.sort_by_key(|&code| (tile_bytes(code), code));
            by_width.into_iter().map(bits_tag).collect::<Vec<_>>().join(" + ")
        }
    );
    cuteafd_loader_placement::fitq_decoder_pair(codes, Exl3Codebook::FitqF32)
        .with_context(|| format!("Qwen4 MoE FITQ 2.0 unsupported routed code set {codes:?}"))
}

/// The routed tier with the largest 16x16 tile, which sizes the largest single trellis read.
/// Code markers are not ordered by size (`fq2p5` = 10325 is narrower than `fq3p5` = 10235, and
/// `fq4` = 4 is wider than `fq3` = 2030), so compare tile bytes, never marker numbers.
pub fn widest_routed_code(tiers: &[usize]) -> Result<usize> {
    tiers
        .iter()
        .copied()
        .max_by_key(|&code| tile_bytes(code))
        .context("Qwen4 MoE FITQ 2.0 routed layer has no tiers")
}

/// On-disk EXL3 routed package directory name (`exl3-qwen4moe-k<tag>-fitq`) of the routed
/// exports recording `bits` (a pair, or a slot class menu).
pub fn package_name(bits: &[usize]) -> String {
    Exl3Codebook::FitqF32.package_name("qwen4moe", bits)
}

/// Planner package identifier (`qwen4moe:exl3-k<tag>-fitq`).
pub fn planner_package_key(bits: &[usize]) -> String {
    format!("qwen4moe:exl3-k{}-fitq", tier_tag(bits))
}

/// Per-layer routed expert projection codes (`[gate, up, down]` for every expert `0..E`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRoutedCodes {
    pub layer: usize,
    pub experts: Vec<[usize; 3]>,
}

impl LayerRoutedCodes {
    /// The layer's distinct routed codes.
    pub fn codes(&self) -> BTreeSet<usize> {
        self.experts.iter().flatten().copied().collect()
    }
}

/// One validated dense keep-list projection of a Qwen4 MoE native FITQ 2.0 checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2CoreProjection {
    pub stem: String,
    pub shape: [usize; 2],
    pub marker: u32,
    pub sign_in: String,
    pub stored_payload_bytes: u64,
    pub stored_srow_bytes: u64,
    pub stored_out_signs_bytes: u64,
}

impl Qwen4Fitq2CoreProjection {
    /// Convert a native dense projection into the shared `CoreProjection` descriptor
    /// consumed by `CoreWeightLayout` and `CoreCharges::from_package`.
    pub fn as_trellis_core_projection(&self) -> Result<CoreProjection> {
        let bits = self.marker as usize;
        ensure!(
            FITQ2_DENSE_CORE_CODES.contains(&bits),
            "{}: dense core marker {} unsupported; Qwen4 MoE FITQ 2.0 dense storage requires fq4p5, fq5, fq5p5, fq6 or plain8",
            self.stem,
            self.marker
        );
        let source_bytes = self
            .stored_payload_bytes
            .checked_add(self.stored_srow_bytes)
            .and_then(|v| v.checked_add(self.stored_out_signs_bytes))
            .context("dense core source bytes overflow")?;
        Ok(CoreProjection {
            stem: self.stem.clone(),
            bits,
            codebook: Exl3Codebook::FitqF32,
            shape: self.shape,
            stored_outputs: self.shape[0],
            split: CoreSplit::Whole,
            source_bytes,
        })
    }

    /// Exact 3-view arena region list (`{stem}.trellis`, `{stem}.suh`, `{stem}.svh`) matching
    /// `#1061`'s `DenseProjectionStaging::arena_regions()` byte-for-byte.
    pub fn arena_regions(&self) -> Result<Vec<(String, usize)>> {
        let proj = self.as_trellis_core_projection()?;
        let layout = CoreWeightLayout::new(&proj, TrellisSide::Output, 0, 1)?;
        let [payload, suh, svh] = layout.allocation_extents();
        Ok(vec![
            (
                format!("{}.trellis", self.stem),
                usize::try_from(payload).context("dense core payload extent overflow")?,
            ),
            (
                format!("{}.suh", self.stem),
                usize::try_from(suh).context("dense core suh extent overflow")?,
            ),
            (
                format!("{}.svh", self.stem),
                usize::try_from(svh).context("dense core svh extent overflow")?,
            ),
        ])
    }

    /// Exact resident device weight bytes for this dense keep-list projection
    /// (`tiles/u8 + F32 s_row + unpacked F16 suh + unpacked F16 svh`), matching
    /// `CoreWeightLayout::new` and `#1061` `DenseProjectionStaging::resident_bytes`.
    pub fn resident_bytes(&self) -> Result<usize> {
        let proj = self.as_trellis_core_projection()?;
        let layout = CoreWeightLayout::new(&proj, TrellisSide::Output, 0, 1)?;
        Ok(layout.bytes)
    }
}

/// Compute a deterministic SHA-256 digest over a validated FITQ 2.0 [`Manifest`]'s
/// declared metadata and safetensors shard-header inventory (`record_name`, `kind`,
/// `shape`, `layer`, `role`, `shard`, and every part's `field`, `tensor_name`, `dtype`,
/// `shape`, `byte_offset`, `byte_length`).
///
/// Metadata-only (zero tensor payload I/O): binds every physical shard header extent
/// and offset read during staging without hashing multi-GiB shard payloads.
pub fn manifest_shard_inventory_sha256(
    manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
) -> [u8; 32] {
    use cuteafd_core::DType;
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    let hash_str = |h: &mut Sha256, s: &str| {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    };
    let hash_usize = |h: &mut Sha256, v: usize| {
        h.update((v as u64).to_le_bytes());
    };
    hasher.update(b"cuteafd-qwen4-fitq2-inventory-v1\0");
    hash_str(&mut hasher, &manifest.weights_sha256);
    match manifest.a8 {
        A8Block::Default => hasher.update([0u8]),
        A8Block::WholeToken => hasher.update([1u8]),
        A8Block::Block(n) => {
            hasher.update([2u8]);
            hasher.update(n.to_le_bytes());
        }
    }
    hash_usize(&mut hasher, manifest.records.len());
    for (name, rec) in &manifest.records {
        hash_str(&mut hasher, name);
        match &rec.kind {
            Kind::Exact => hasher.update([0u8]),
            Kind::Signs => hasher.update([1u8]),
            Kind::Linear { marker, sign_in } => {
                hasher.update([2u8]);
                hasher.update(marker.to_le_bytes());
                hash_str(&mut hasher, sign_in);
            }
            Kind::InputRotated { marker, sign_in } => {
                hasher.update([3u8]);
                hasher.update(marker.to_le_bytes());
                hash_str(&mut hasher, sign_in);
            }
            Kind::Int8Row => hasher.update([4u8]),
            Kind::Unused => hasher.update([5u8]),
            Kind::Decoded { marker, rot_in, rot_out, sign_in } => {
                hasher.update([6u8]);
                hasher.update(marker.to_le_bytes());
                hash_usize(&mut hasher, *rot_in);
                hash_usize(&mut hasher, *rot_out);
                hash_str(&mut hasher, sign_in);
            }
            Kind::PackedRow { marker, unit_bits } => {
                hasher.update([7u8]);
                hasher.update(marker.to_le_bytes());
                hasher.update(unit_bits.to_le_bytes());
            }
            Kind::NativeVisionFq6 { marker, sign_in } => {
                hasher.update([8u8]);
                hasher.update(marker.to_le_bytes());
                hash_str(&mut hasher, sign_in);
            }
        }
        hasher.update(rec.layer.to_le_bytes());
        hash_str(&mut hasher, &rec.role);
        hash_str(&mut hasher, &rec.shard);
        hash_usize(&mut hasher, rec.shape.len());
        for &dim in &rec.shape {
            hash_usize(&mut hasher, dim);
        }
        hash_usize(&mut hasher, rec.parts.len());
        for (field, meta) in &rec.parts {
            hash_str(&mut hasher, field);
            hash_str(&mut hasher, &meta.name);
            match &meta.dtype {
                DType::Bf16 => hasher.update([0u8]),
                DType::F16 => hasher.update([1u8]),
                DType::F32 => hasher.update([2u8]),
                DType::F8E4M3 => hasher.update([3u8]),
                DType::F8E5M2 => hasher.update([4u8]),
                DType::F8E8M0 => hasher.update([5u8]),
                DType::I8 => hasher.update([6u8]),
                DType::I16 => hasher.update([7u8]),
                DType::I32 => hasher.update([8u8]),
                DType::I64 => hasher.update([9u8]),
                DType::U8 => hasher.update([10u8]),
                DType::F4 => hasher.update([11u8]),
                DType::Unknown(s) => {
                    hasher.update([255u8]);
                    hash_str(&mut hasher, s);
                }
            }
            hash_usize(&mut hasher, meta.shape.len());
            for &dim in &meta.shape {
                hash_usize(&mut hasher, dim);
            }
            hasher.update(meta.byte_offset.to_le_bytes());
            hasher.update(meta.byte_length.to_le_bytes());
        }
    }
    hasher.finalize().into()
}

/// Complete, header-validated native FITQ 2.0 catalog for Qwen4-35B-A3B.
#[derive(Debug, Clone)]
pub struct Qwen4Fitq2Catalog {
    pub geometry: Qwen4Config,
    pub a8_block: A8Block,
    /// Declared manifest identity string (`fitq_manifest.json` `meta.weights_sha256`).
    pub weights_sha256: String,
    /// Cryptographic fingerprint of the selected `CheckpointView` metadata files
    /// (`config.json`, `fitq_manifest.json`, `model.safetensors.index.json`, optional `cuteafd.json`).
    pub view_fingerprint: String,
    /// SHA-256 digest of the validated safetensors shard-header inventory
    /// (`manifest_shard_inventory_sha256`).
    pub shard_inventory_sha256: [u8; 32],
    /// The routed programs the backbone binds: the exported pair when one decodes every routed
    /// code, otherwise the `#1053` slot class holding them all.
    pub routed: Fitq2RoutedPrograms,
    pub routed_codes_present: BTreeSet<usize>,
    pub core_codes_present: BTreeSet<usize>,
    pub effective_routed_bpw: f64,
    pub routed_layers: BTreeMap<usize, LayerRoutedCodes>,
    pub core_projections: BTreeMap<String, Qwen4Fitq2CoreProjection>,
    /// Deduplicated `sign_in` tensors on disk -> logical feature length.
    pub unique_input_signs: BTreeMap<String, usize>,
    pub stored_routed_bytes: u64,
    pub stored_dense_bytes: u64,
    pub stored_exact_bytes: u64,
    /// Non-layer `Kind::Exact` checkpoint tensor bytes (e.g., embeddings, final HC mixer,
    /// unmounted vision weights) in the manifest inventory.
    pub exact_non_layer_bytes: u64,
    /// Per-layer `Kind::Exact` checkpoint tensor bytes (`len == geometry.layers`, including
    /// host-mapped PLE shards) in the manifest inventory.
    pub exact_layer_bytes: Vec<u64>,
    pub stored_sign_bytes: u64,
    pub stored_inactive_bytes: u64,
    /// Maximum model context from `config.json` (`max_position_embeddings`, default 262_144).
    pub max_position_embeddings: u64,
    /// Validated mapped PLE row byte width (`128` for FP8 E4M3, `256` for BF16, `0` when no PLE layers).
    pub ple_row_bytes: u64,
    /// Validated total mapped PLE shard extent across `ngram_embedding.shard_{0..}.weight` (`0` when no PLE layers).
    pub ple_table_bytes: u64,
    /// Validated GPU-resident exact coordinator region specification (`plan_fitq2_exact_coordinator_arenas`).
    exact_coordinator: Qwen4Fitq2ExactCoordinatorSpec,
}

const FITQ2_PLE_PREFIX: &str = "model.language_model.";

fn validate_fitq2_ple_shards<'a>(
    cfg: &Qwen4Config,
    mut lookup: impl FnMut(&str) -> Option<(&'a cuteafd_core::DType, &'a [usize], u64)>,
) -> Result<Option<(u64, u64)>> {
    let Some(&layer) = cfg.ple_layers.first().filter(|&&layer| layer < cfg.layers) else {
        return Ok(None);
    };
    let prefix = format!(
        "{FITQ2_PLE_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_"
    );
    let mut expected_header: Option<(cuteafd_core::DType, usize, u64)> = None;
    let mut total_bytes = 0u64;
    let mut total_rows = 0u64;
    for shard in 0.. {
        let name = format!("{prefix}{shard}.weight");
        let Some((dtype, shape, byte_length)) = lookup(&name) else {
            break;
        };
        let elem_bytes: u64 = match dtype {
            cuteafd_core::DType::Bf16 => 2,
            cuteafd_core::DType::F8E4M3 => 1,
            other => bail!(
                "Qwen4 MoE FITQ 2.0 PLE table {name} dtype {other:?} is not BF16 or E4M3"
            ),
        };
        ensure!(
            shape.len() == 2,
            "Qwen4 MoE FITQ 2.0 PLE table {name} requires rank-2 shards, got {shape:?}"
        );
        let rows = u64::try_from(shape[0])?;
        let width = shape[1];
        ensure!(rows > 0, "Qwen4 MoE FITQ 2.0 PLE table {name} has zero rows");
        ensure!(
            width * cfg.ple_rows() == cfg.ple_dim,
            "Qwen4 MoE FITQ 2.0 PLE table {name} width {width} does not tile ple_dim {}",
            cfg.ple_dim
        );
        let row_bytes = u64::try_from(width)?
            .checked_mul(elem_bytes)
            .context("Qwen4 MoE FITQ 2.0 PLE row bytes overflow")?;
        let expected_len = rows
            .checked_mul(row_bytes)
            .context("Qwen4 MoE FITQ 2.0 PLE shard byte length overflow")?;
        ensure!(
            byte_length == expected_len,
            "Qwen4 MoE FITQ 2.0 PLE table {name} byte_length {byte_length} != expected {expected_len}"
        );
        if let Some((ref first_dtype, first_width, _)) = expected_header {
            ensure!(
                *dtype == *first_dtype && width == first_width,
                "Qwen4 MoE FITQ 2.0 PLE shard {name} ({dtype:?}, width {width}) disagrees with shard_0 ({first_dtype:?}, width {first_width})"
            );
        } else {
            expected_header = Some((dtype.clone(), width, row_bytes));
        }
        total_rows = total_rows
            .checked_add(rows)
            .context("Qwen4 MoE FITQ 2.0 PLE row count overflow")?;
        total_bytes = total_bytes
            .checked_add(expected_len)
            .context("Qwen4 MoE FITQ 2.0 PLE table byte sum overflow")?;
    }
    let (_, _, row_bytes) = expected_header.with_context(|| {
        format!("Qwen4 MoE FITQ 2.0 mapped PLE layer {layer} missing {prefix}0.weight")
    })?;
    ensure!(
        total_rows > 0 && total_bytes > 0,
        "Qwen4 MoE FITQ 2.0 mapped PLE layer {layer} has empty table extent"
    );
    Ok(Some((row_bytes, total_bytes)))
}

/// Inspect exact mapped PLE shard headers (`ngram_embedding.shard_{0..}.weight`) on a
/// native FITQ 2.0 [`Checkpoint`] without touching payload bytes, returning
/// `Ok(Some((row_bytes, total_table_bytes)))` when an active PLE layer is configured.
pub fn fitq2_ple_table_info_from_checkpoint(
    checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint,
    cfg: &Qwen4Config,
) -> Result<Option<(u64, u64)>> {
    validate_fitq2_ple_shards(cfg, |name| {
        checkpoint
            .tensors
            .iter()
            .find(|t| t.meta.name == name)
            .map(|t| (&t.meta.dtype, t.meta.shape.as_slice(), t.meta.byte_length))
    })
}

/// Inspect exact mapped PLE shard headers (`ngram_embedding.shard_{0..}.weight`) directly
/// from a validated FITQ 2.0 manifest, returning `Ok(Some((row_bytes, total_table_bytes)))`
/// when an active PLE layer is configured.
pub fn fitq2_ple_table_info_from_manifest(
    manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
    cfg: &Qwen4Config,
) -> Result<Option<(u64, u64)>> {
    validate_fitq2_ple_shards(cfg, |name| {
        let rec = manifest.records.get(name)?;
        if rec.kind != Kind::Exact {
            return None;
        }
        let part = rec.parts.get("data")?;
        Some((&part.dtype, part.shape.as_slice(), part.byte_length))
    })
}

fn exact_name_layer(name: &str) -> Result<Option<usize>> {
    let Some(rest) = name
        .strip_prefix("model.language_model.layers.")
        .or_else(|| name.strip_prefix("model.layers."))
        .or_else(|| name.strip_prefix("layers."))
    else {
        return Ok(None);
    };
    let Some(token) = rest.split('.').next() else {
        return Ok(None);
    };
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }
    let layer = token
        .parse::<usize>()
        .with_context(|| format!("{name}: FITQ 2.0 exact tensor name layer index {token} overflows usize"))?;
    Ok(Some(layer))
}

pub(super) fn resolve_exact_tensor_layer(
    name: &str,
    rec_layer: i64,
    num_hidden_layers: usize,
) -> Result<Option<usize>> {
    let declared_layer = if rec_layer == -1 {
        None
    } else if rec_layer >= 0 {
        let layer = usize::try_from(rec_layer)
            .with_context(|| format!("{name}: invalid FITQ 2.0 exact record layer {rec_layer}"))?;
        ensure!(
            layer < num_hidden_layers,
            "{name}: FITQ 2.0 exact record layer {layer} is out of range \
             (num_hidden_layers={num_hidden_layers})"
        );
        Some(layer)
    } else {
        bail!(
            "{name}: invalid negative FITQ 2.0 exact record layer {rec_layer} \
             (expected -1 for non-layer tensors or 0..{num_hidden_layers})"
        );
    };

    if let Some(name_layer) = exact_name_layer(name)? {
        match declared_layer {
            Some(layer) => ensure!(
                layer == name_layer,
                "{name}: FITQ 2.0 exact record layer conflict (name encodes layer {name_layer}, \
                 metadata declares layer {layer})"
            ),
            None => bail!(
                "{name}: FITQ 2.0 exact record layer conflict (name encodes layer {name_layer}, \
                 metadata declares non-layer {rec_layer})"
            ),
        }
    }

    Ok(declared_layer)
}

fn record_total_bytes(record: &Record) -> Result<u64> {
    record.parts.values().try_fold(0u64, |acc, part| {
        acc.checked_add(part.byte_length)
            .context("FITQ 2.0 record byte sum overflow")
    })
}

enum RoutedProjectionRef {
    Gate,
    Up,
    Down,
    FusedGateUp,
}

fn parse_routed_expert_record(name: &str) -> Option<(usize, usize, RoutedProjectionRef)> {
    let rest = name
        .strip_prefix("model.language_model.layers.")
        .or_else(|| name.strip_prefix("model.layers."))?;
    let (layer_str, after_layer) = rest.split_once(".mlp.experts.")?;
    let layer = layer_str.parse::<usize>().ok()?;
    let (expert_str, tail) = after_layer.split_once('.')?;
    let expert = expert_str.parse::<usize>().ok()?;
    let proj = match tail {
        "gate_proj.weight" | "gate_proj" => RoutedProjectionRef::Gate,
        "up_proj.weight" | "up_proj" => RoutedProjectionRef::Up,
        "down_proj.weight" | "down_proj" => RoutedProjectionRef::Down,
        "gate_up_proj.weight" | "gate_up_proj" | "gate_up.weight" | "gate_up" => {
            RoutedProjectionRef::FusedGateUp
        }
        _ => return None,
    };
    Some((layer, expert, proj))
}

impl Qwen4Fitq2Catalog {
    /// Open and validate a full Qwen4-35B-A3B native FITQ 2.0 checkpoint.
    ///
    /// Enforces `Qwen4MoeFp8::geometry`, `Publication::Fitq2`, `CoreView::Original`
    /// (refusing any `CORE_VIEW` override or MC view), `rot_in = rot_out = 128`,
    /// a quantized dense core, and routed codes supported by a paired export
    /// or a slot class with up to four codes per layer.
    pub fn open(view: &CheckpointView) -> Result<Self> {
        let config = view.config()?;
        let cfg = Qwen4MoeFp8::geometry(&config)
            .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 geometry: {e}"))?;
        Self::open_with_config(view, cfg)
    }

    /// Open and validate against an explicit `Qwen4Config` (used by [`Self::open`]
    /// for full 40-layer Qwen4-35B-A3B and by tests exercising synthetic layer counts).
    pub fn open_with_config(view: &CheckpointView, cfg: Qwen4Config) -> Result<Self> {
        ensure!(
            view.mode() == CoreView::Original,
            "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted (no MC views)",
            view.mode().name()
        );
        ensure!(
            !view.snapshot().join("cuteafd-mc.json").exists(),
            "FITQ 2.0 checkpoints have no MC views (unexpected cuteafd-mc.json)"
        );
        let config = view.config()?;
        check_config(&config)?;
        let pub_kind = Qwen4MoeFp8::publication(&config)
            .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 publication: {e}"))?;
        ensure!(
            pub_kind == Publication::Fitq2,
            "expected native FITQ 2.0 publication (quant_method: fitq), got {pub_kind:?}"
        );
        let manifest = view
            .fitq2()
            .context("expected a native FITQ 2.0 checkpoint with fitq_manifest.json")?;

        let mut unique_input_signs = BTreeMap::new();
        let mut stored_sign_bytes = 0u64;
        for (name, rec) in &manifest.records {
            if rec.kind == Kind::Signs {
                let &[n] = rec.shape.as_slice() else {
                    bail!("{name}: invalid FITQ 2.0 signs shape {:?}", rec.shape);
                };
                ensure!(
                    n > 0 && n % FITQ2_ROTATION_WIDTH == 0,
                    "{name}: signs length {n} is not a positive multiple of {FITQ2_ROTATION_WIDTH}"
                );
                unique_input_signs.insert(name.clone(), n);
                stored_sign_bytes = stored_sign_bytes
                    .checked_add(record_total_bytes(rec)?)
                    .context("FITQ 2.0 sign bytes overflow")?;
            }
        }

        let mut routed_slots: BTreeMap<(usize, usize, usize), (usize, String)> = BTreeMap::new();
        let mut core_projections = BTreeMap::new();
        let mut routed_codes_present = BTreeSet::new();
        let mut core_codes_present = BTreeSet::new();
        let mut stored_routed_bytes = 0u64;
        let mut stored_dense_bytes = 0u64;
        let mut stored_exact_bytes = 0u64;
        let mut exact_non_layer_bytes = 0u64;
        let mut exact_layer_bytes = vec![0u64; cfg.layers];
        let mut stored_inactive_bytes = 0u64;

        let expected_core = keep_list_expected(&cfg);
        let h = cfg.hidden;
        let inter = cfg.moe_intermediate;

        for (name, rec) in &manifest.records {
            if name.starts_with("mtp.") {
                stored_inactive_bytes = stored_inactive_bytes
                    .checked_add(record_total_bytes(rec)?)
                    .context("FITQ 2.0 inactive MTP bytes overflow")?;
                continue;
            }
            match &rec.kind {
                Kind::Signs => {}
                Kind::Exact => {
                    let rec_bytes = record_total_bytes(rec)?;
                    stored_exact_bytes = stored_exact_bytes
                        .checked_add(rec_bytes)
                        .context("FITQ 2.0 exact bytes overflow")?;
                    if let Some(layer) = resolve_exact_tensor_layer(name, rec.layer, cfg.layers)? {
                        exact_layer_bytes[layer] = exact_layer_bytes[layer]
                            .checked_add(rec_bytes)
                            .context("FITQ 2.0 layer exact bytes overflow")?;
                    } else {
                        exact_non_layer_bytes = exact_non_layer_bytes
                            .checked_add(rec_bytes)
                            .context("FITQ 2.0 non-layer exact bytes overflow")?;
                    }
                }
                Kind::Linear { marker, sign_in } => {
                    let &[n, k] = rec.shape.as_slice() else {
                        bail!("{name}: expected 2D linear shape [N, K], got {:?}", rec.shape);
                    };
                    check_slice(n, k).with_context(|| format!("{name}: FITQ 2.0 alignment"))?;
                    let sign_len = unique_input_signs
                        .get(sign_in)
                        .copied()
                        .with_context(|| format!("{name}: missing sign_in record {sign_in}"))?;
                    ensure!(
                        sign_len == k,
                        "{name}: sign_in {sign_in} has length {sign_len}, expected K={k}"
                    );
                    let rec_bytes = record_total_bytes(rec)?;
                    if let Some((layer, expert, proj_ref)) = parse_routed_expert_record(name) {
                        ensure!(
                            layer < cfg.layers && expert < cfg.experts,
                            "{name}: routed expert ({layer}, {expert}) outside geometry ({}, {})",
                            cfg.layers,
                            cfg.experts
                        );
                        let code = *marker as usize;
                        ensure!(
                            fitq_routed_code(code),
                            "{name}: unsupported FITQ 2.0 routed code marker {code} ({})",
                            bits_tag(code)
                        );
                        routed_codes_present.insert(code);
                        stored_routed_bytes = stored_routed_bytes
                            .checked_add(rec_bytes)
                            .context("FITQ 2.0 routed bytes overflow")?;
                        match proj_ref {
                            RoutedProjectionRef::Gate => {
                                ensure!(
                                    [n, k] == [inter, h],
                                    "{name}: gate_proj shape [{n}, {k}] != [{inter}, {h}]"
                                );
                                ensure!(
                                    routed_slots
                                        .insert((layer, expert, 0), (code, sign_in.clone()))
                                        .is_none(),
                                    "{name}: duplicate routed gate_proj"
                                );
                            }
                            RoutedProjectionRef::Up => {
                                ensure!(
                                    [n, k] == [inter, h],
                                    "{name}: up_proj shape [{n}, {k}] != [{inter}, {h}]"
                                );
                                ensure!(
                                    routed_slots
                                        .insert((layer, expert, 1), (code, sign_in.clone()))
                                        .is_none(),
                                    "{name}: duplicate routed up_proj"
                                );
                            }
                            RoutedProjectionRef::Down => {
                                ensure!(
                                    [n, k] == [h, inter],
                                    "{name}: down_proj shape [{n}, {k}] != [{h}, {inter}]"
                                );
                                ensure!(
                                    routed_slots
                                        .insert((layer, expert, 2), (code, sign_in.clone()))
                                        .is_none(),
                                    "{name}: duplicate routed down_proj"
                                );
                            }
                            RoutedProjectionRef::FusedGateUp => {
                                ensure!(
                                    [n, k] == [2 * inter, h],
                                    "{name}: fused gate_up shape [{n}, {k}] != [{}, {h}]",
                                    2 * inter
                                );
                                check_slice(inter, h)
                                    .with_context(|| format!("{name}: fused gate_up half"))?;
                                ensure!(
                                    routed_slots
                                        .insert((layer, expert, 0), (code, sign_in.clone()))
                                        .is_none()
                                        && routed_slots
                                            .insert((layer, expert, 1), (code, sign_in.clone()))
                                            .is_none(),
                                    "{name}: duplicate fused gate_up_proj"
                                );
                            }
                        }
                    } else {
                        let stem = name.strip_suffix(".weight").unwrap_or(name);
                        let expected_shape = compact_core_shape(&cfg, stem).ok_or_else(|| {
                            anyhow::anyhow!(
                                "{name}: quantized FITQ 2.0 linear projection lies outside both routed \
                                 experts and the Qwen4 MoE dense core keep-list"
                            )
                        })?;
                        ensure!(
                            [n, k] == expected_shape,
                            "{name}: dense core shape [{n}, {k}] differs from expected {expected_shape:?}"
                        );
                        let code = *marker as usize;
                        ensure!(
                            FITQ2_DENSE_CORE_CODES.contains(&code),
                            "{name}: dense core code marker {code} ({}) unsupported; Qwen4 MoE FITQ 2.0 \
                             dense storage requires fq4p5, fq5, fq5p5, fq6 or plain8",
                            bits_tag(code)
                        );
                        core_codes_present.insert(code);
                        let payload_bytes = rec
                            .parts
                            .get("streams")
                            .or_else(|| rec.parts.get("u8"))
                            .map(|p| p.byte_length)
                            .context("missing linear payload part")?;
                        let srow_bytes = rec
                            .parts
                            .get("s_row")
                            .map(|p| p.byte_length)
                            .context("missing linear s_row part")?;
                        let out_signs_bytes = rec
                            .parts
                            .get("out_signs")
                            .map(|p| p.byte_length)
                            .context("missing linear out_signs part")?;
                        ensure!(
                            srow_bytes == (n as u64) * 4,
                            "{name}: FITQ 2.0 requires FP32 row scales ({} bytes), found {srow_bytes}",
                            (n as u64) * 4
                        );
                        stored_dense_bytes = stored_dense_bytes
                            .checked_add(rec_bytes)
                            .context("FITQ 2.0 dense core bytes overflow")?;
                        ensure!(
                            core_projections
                                .insert(
                                    stem.to_owned(),
                                    Qwen4Fitq2CoreProjection {
                                        stem: stem.to_owned(),
                                        shape: [n, k],
                                        marker: *marker,
                                        sign_in: sign_in.clone(),
                                        stored_payload_bytes: payload_bytes,
                                        stored_srow_bytes: srow_bytes,
                                        stored_out_signs_bytes: out_signs_bytes,
                                    },
                                )
                                .is_none(),
                            "{name}: duplicate dense core projection"
                        );
                    }
                }
                kind => bail!("{name}: Qwen4 MoE FITQ 2.0 does not take {kind:?} records"),
            }
        }

        // Verify dense core keep-list completeness.
        for key in expected_core.keys() {
            let stem = key.strip_suffix(".weight").unwrap_or(key);
            ensure!(
                core_projections.contains_key(stem),
                "Qwen4 MoE FITQ 2.0 checkpoint is missing dense core keep-list projection {stem}"
            );
        }

        // Verify routed-expert completeness and matching (code, sign_in) for gate/up pairs.
        let mut routed_layers = BTreeMap::new();
        let mut total_bits_sum = 0.0f64;
        let mut total_projections = 0usize;
        for layer in 0..cfg.layers {
            let mut experts = Vec::with_capacity(cfg.experts);
            for expert in 0..cfg.experts {
                let (gate_code, gate_sign) = routed_slots
                    .get(&(layer, expert, 0))
                    .with_context(|| format!("missing layer {layer} expert {expert} gate_proj"))?;
                let (up_code, up_sign) = routed_slots
                    .get(&(layer, expert, 1))
                    .with_context(|| format!("missing layer {layer} expert {expert} up_proj"))?;
                let (down_code, _) = routed_slots
                    .get(&(layer, expert, 2))
                    .with_context(|| format!("missing layer {layer} expert {expert} down_proj"))?;
                ensure!(
                    gate_code == up_code && gate_sign == up_sign,
                    "layer {layer} expert {expert}: gate_proj ({gate_code}, {gate_sign}) and \
                     up_proj ({up_code}, {up_sign}) must share code and sign_in"
                );
                for &code in &[*gate_code, *up_code, *down_code] {
                    total_bits_sum += code_bits_per_weight(code)?;
                    total_projections += 1;
                }
                experts.push([*gate_code, *up_code, *down_code]);
            }
            routed_layers.insert(layer, LayerRoutedCodes { layer, experts });
        }

        let layer_codes = routed_layers
            .values()
            .map(|layer| (layer.layer, layer.codes()))
            .collect::<Vec<_>>();
        let routed = Fitq2RoutedPrograms::resolve(
            resolve_routed_pair(&routed_codes_present),
            layer_codes.iter().map(|(layer, codes)| (format!("Qwen4 MoE FITQ 2.0 routed layer {layer}"), codes)),
            true,
        )?
        .for_family("qwen4_moe")?;
        let effective_routed_bpw = if total_projections == 0 {
            0.0
        } else {
            total_bits_sum / total_projections as f64
        };

        let max_position_embeddings = config
            .get("text_config")
            .unwrap_or(&config)
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .unwrap_or(262_144);
        let (ple_row_bytes, ple_table_bytes) =
            fitq2_ple_table_info_from_manifest(manifest, &cfg)?.unwrap_or((0, 0));
        let exact_coordinator = collect_fitq2_exact_coordinator_spec(view, &cfg)?;

        let shard_inventory_sha256 = manifest_shard_inventory_sha256(manifest);
        Ok(Self {
            geometry: cfg,
            a8_block: manifest.a8,
            weights_sha256: manifest.weights_sha256.clone(),
            view_fingerprint: view.fingerprint().to_owned(),
            shard_inventory_sha256,
            routed,
            routed_codes_present,
            core_codes_present,
            effective_routed_bpw,
            routed_layers,
            core_projections,
            unique_input_signs,
            stored_routed_bytes,
            stored_dense_bytes,
            stored_exact_bytes,
            exact_non_layer_bytes,
            exact_layer_bytes,
            stored_sign_bytes,
            stored_inactive_bytes,
            max_position_embeddings,
            ple_row_bytes,
            ple_table_bytes,
            exact_coordinator,
        })
    }

    pub fn exact_coordinator_spec(&self) -> &Qwen4Fitq2ExactCoordinatorSpec {
        &self.exact_coordinator
    }

    pub fn exact_coordinator_arenas(
        &self,
        owners: &[usize],
        rtx_ranks: usize,
        include_gpu_embedding: bool,
    ) -> Result<(Vec<WeightArenaLayout>, usize)> {
        self.exact_coordinator
            .arenas(owners, rtx_ranks, include_gpu_embedding)
    }

    pub fn package_name(&self) -> String {
        package_name(self.routed.bits())
    }

    pub fn planner_package_key(&self) -> String {
        planner_package_key(self.routed.bits())
    }

    /// The routed tiers `part` stages for `layer`: the pair on the paired layout, or the codes of
    /// the partition's own experts in the slot ABI.
    pub fn layer_tiers(&self, layer: usize, part: &Qwen4Fitq2RankPartition) -> Result<Vec<usize>> {
        let codes = self
            .routed_layers
            .get(&layer)
            .with_context(|| format!("missing FITQ 2.0 routed layer {layer}"))?;
        let end = part.expert_start + part.expert_count;
        ensure!(
            end <= codes.experts.len(),
            "partition experts {}..{end} exceed layer {layer} expert count {}",
            part.expert_start,
            codes.experts.len()
        );
        let local = codes.experts[part.expert_start..end].iter().flatten().copied().collect();
        self.routed
            .layer_tiers(&local)
            .with_context(|| format!("Qwen4 MoE FITQ 2.0 layer {layer} on {}", part.layout_name))
    }

    pub(super) fn core_format_label(&self) -> String {
        if self.core_codes_present.len() == 1 {
            let marker = *self.core_codes_present.first().unwrap();
            if marker == 8 {
                return "fitq2-plain8".into();
            }
            if let Some(code) = cuteafd_loader_io::formats::fitq2::slots::code_kind(marker) {
                return format!("fitq2-{code}");
            }
        }
        "fitq2-dense".into()
    }

    /// True when the entire dense keep-list uses `fq6` (`FITQ_Q4K6`), ready for
    /// `CoreCharges::from_package` and `dense_trellis_k6` validation.
    pub fn is_uniform_fq6_core(&self) -> bool {
        self.core_codes_present.len() == 1 && self.core_codes_present.contains(&FITQ_Q4K6)
    }

    /// Build the shared `CoreProjection` map for a native dense core, ready to hand
    /// directly to `core_admission::CoreCharges::from_package` / `CompactCore`.
    pub fn dense_core_projections(&self) -> Result<BTreeMap<String, CoreProjection>> {
        self.core_projections
            .iter()
            .map(|(stem, proj)| Ok((stem.clone(), proj.as_trellis_core_projection()?)))
            .collect()
    }
}

/// Physical partition owned by one RTX or Spark rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2RankPartition {
    pub rank: usize,
    pub ep_world: usize,
    pub tp_world: usize,
    pub ep_rank: usize,
    pub tp_rank: usize,
    pub expert_start: usize,
    pub expert_count: usize,
    pub intermediate_start: usize,
    pub width: usize,
    pub layout_name: String,
}

/// Validated Qwen4 MoE native FITQ 2.0 cluster topology (`1, 2` RTX; `0, 1, 2, 4, 8` Sparks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2Topology {
    pub rtx_ranks: usize,
    pub spark_ranks: usize,
    pub onboard_layers: usize,
    pub total_layers: usize,
    pub prefill_rows: usize,
    pub prefill_waves: usize,
    pub decode_rows: usize,
    pub mount_mode: MountMode,
    /// `EXL3_DECODE` resolved ([`resolve_decode`]): what decode and verify steps run.
    pub decode: fitq_decode::Decode,
}

impl Qwen4Fitq2Topology {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rtx_ranks: usize,
        spark_ranks: usize,
        onboard_layers: usize,
        total_layers: usize,
        prefill_rows: usize,
        prefill_waves: usize,
        decode_rows: usize,
        mount_mode: MountMode,
    ) -> Result<Self> {
        ensure!(
            FITQ2_RTX_WORLDS.contains(&rtx_ranks),
            "Qwen4 MoE FITQ 2.0 supports 1 or 2 RTX coordinator ranks, got {rtx_ranks}"
        );
        ensure!(
            spark_ranks == 0 || FITQ2_SPARK_WORLDS.contains(&spark_ranks),
            "Qwen4 MoE FITQ 2.0 supports 0, 1, 2, 4 or 8 Spark ranks (even H128 / EP2xTP4 only; \
             no compact FITQ storage), got {spark_ranks}"
        );
        ensure!(total_layers > 0, "total_layers must be positive");
        ensure!(
            onboard_layers <= total_layers,
            "onboard_layers ({onboard_layers}) exceeds total_layers ({total_layers})"
        );
        ensure!(
            spark_ranks > 0 || onboard_layers == total_layers,
            "all-local RTX topology (sparks=0) must onboard all {total_layers} layers, got {onboard_layers}"
        );
        ensure!(
            decode_rows == FITQ2_DECODE_ROWS,
            "Qwen4 MoE FITQ 2.0 batch-invariant decode requires decode_rows={FITQ2_DECODE_ROWS}, got {decode_rows}"
        );
        ensure!(
            crate::plan::families::qwen4_moe::CAPACITIES
                .contains(&u32::try_from(prefill_rows).unwrap_or(0)),
            "Qwen4 MoE FITQ 2.0 unsupported prefill_rows={prefill_rows} (supported: {:?})",
            crate::plan::families::qwen4_moe::CAPACITIES
        );
        ensure!(
            (1..=4).contains(&prefill_waves) && (spark_ranks > 0 || prefill_waves == 1),
            "Qwen4 MoE FITQ 2.0 prefill_waves={prefill_waves} invalid for spark_ranks={spark_ranks}"
        );
        Ok(Self {
            rtx_ranks,
            spark_ranks,
            onboard_layers,
            total_layers,
            prefill_rows,
            prefill_waves,
            decode_rows,
            mount_mode,
            decode: fitq_decode::Decode::EXACT,
        })
    }

    /// This topology running `decode`, refused where the launch or `catalog` has no int8 decode.
    pub fn with_decode(mut self, catalog: &Qwen4Fitq2Catalog, decode: fitq_decode::Decode) -> Result<Self> {
        if decode.int8() {
            decode.check_one_launch(self.decode_rows)?;
            // A slot package's `bits` are its class menu, so ask about the checkpoint's own codes.
            let codes = catalog.routed_codes_present.iter().copied().collect::<Vec<_>>();
            decode.check_tiers(if catalog.routed.abi() == Fitq2RoutedAbi::Slots { &codes } else { catalog.routed.bits() })?;
            // Either part: the dense kernel quantizes activations per (row, K128) like the routed one, and INT8
            // prefill of the core has the same condition. A checkpoint that declares no block size has 128.
            catalog.a8_block.require_a8().map_err(|error| fitq_decode::NoInt8(format!("the checkpoint's activation \
                blocks rule it out ({error:#})")))?;
            if decode.core == Policy::Int8 {
                let matrices = catalog.core_projections.values().map(|p| Ok((CoreWeightLayout::new(
                    &p.as_trellis_core_projection()?, TrellisSide::Output, 0, 1)?, p.sign_in.as_str()))).collect::<Result<Vec<_>>>()?;
                super::core_admission::check_stack_signs(&matrices)?;
            }
        }
        self.decode = decode;
        Ok(self)
    }

    /// The programs of the RTX ranks over a `routed` package, by row count, over a resolved prefill.
    pub fn routed_programs(&self, routed: Fitq2RoutedPrograms, prefill: Policy) -> RoutedPrograms {
        routed.rtx(prefill, self.decode.routed)
    }

    /// The programs of the Sparks, by row count. C6 has programs for the cards only.
    pub fn spark_programs(&self, prefill: Policy) -> RoutedPrograms {
        RoutedPrograms { prefill, decode: self.decode.routed, c6_decode: false }
    }

    /// The capacities the Sparks' executions are chosen from.
    pub fn spark_exports(&self) -> Result<Vec<u32>> {
        self.spark_programs(Policy::Exact).capacities(Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE), 4096)
    }

    /// Coordinator whole-layer ownership map (`0..total_layers` -> rank in `0..rtx_ranks`).
    pub fn layer_owners(&self, split_cut: Option<usize>) -> Result<Vec<usize>> {
        if self.rtx_ranks == 1 {
            ensure!(split_cut.is_none(), "single-RTX layout does not take a layer split cut");
            return Ok(vec![0; self.total_layers]);
        }
        let cut = split_cut.unwrap_or(self.total_layers / 2);
        ensure!(
            (1..self.total_layers).contains(&cut),
            "2-RTX contiguous layer cut {cut} outside 1..{}",
            self.total_layers
        );
        Ok((0..self.total_layers).map(|l| usize::from(l >= cut)).collect())
    }

    pub fn rtx_partition(&self, cfg: &Qwen4Config, rank: usize) -> Result<Qwen4Fitq2RankPartition> {
        ensure!(rank < self.rtx_ranks, "RTX rank {rank} >= {}", self.rtx_ranks);
        let width = cfg.moe_intermediate / self.rtx_ranks;
        ensure!(
            width >= FITQ2_ROTATION_WIDTH
                && width % FITQ2_ROTATION_WIDTH == 0
                && width * self.rtx_ranks == cfg.moe_intermediate,
            "RTX TP{} intermediate width {width} violates rot_in=rot_out={FITQ2_ROTATION_WIDTH}",
            self.rtx_ranks
        );
        Ok(Qwen4Fitq2RankPartition {
            rank,
            ep_world: 1,
            tp_world: self.rtx_ranks,
            ep_rank: 0,
            tp_rank: rank,
            expert_start: 0,
            expert_count: cfg.experts,
            intermediate_start: rank * width,
            width,
            layout_name: format!("rtx-tp{}", self.rtx_ranks),
        })
    }

    /// Spark partition for rank `0..spark_ranks`:
    /// - `1, 2, 4` Sparks: pure intermediate TP (`ep=1, tp=spark_ranks, experts=256, width=512/tp`)
    /// - `8` Sparks: EP2 x TP4 (`ep=2, tp=4, experts=128, width=128`) so every rank preserves
    ///   `rot_in = rot_out = 128` without splitting below 128.
    pub fn spark_partition(&self, cfg: &Qwen4Config, rank: usize) -> Result<Qwen4Fitq2RankPartition> {
        ensure!(
            self.spark_ranks > 0 && rank < self.spark_ranks,
            "Spark rank {rank} invalid for spark_ranks={}",
            self.spark_ranks
        );
        let (ep_world, tp_world) = match self.spark_ranks {
            1 => (1, 1),
            2 => (1, 2),
            4 => (1, 4),
            8 => (2, 4),
            other => bail!("unsupported Qwen4 MoE FITQ 2.0 Spark world {other}"),
        };
        ensure!(
            cfg.experts % ep_world == 0,
            "experts ({}) not divisible by ep_world ({ep_world})",
            cfg.experts
        );
        let width = cfg.moe_intermediate / tp_world;
        ensure!(
            width >= FITQ2_ROTATION_WIDTH
                && width % FITQ2_ROTATION_WIDTH == 0
                && width * tp_world == cfg.moe_intermediate,
            "Spark world {} (ep={ep_world}, tp={tp_world}) width {width} violates H128 alignment",
            self.spark_ranks
        );
        let expert_count = cfg.experts / ep_world;
        let ep_rank = rank / tp_world;
        let tp_rank = rank % tp_world;
        Ok(Qwen4Fitq2RankPartition {
            rank,
            ep_world,
            tp_world,
            ep_rank,
            tp_rank,
            expert_start: ep_rank * expert_count,
            expert_count,
            intermediate_start: tp_rank * width,
            width,
            layout_name: format!("tp{}-rank{rank}", self.spark_ranks),
        })
    }

    pub fn has_spark_layers(&self) -> bool {
        self.spark_ranks > 0 && self.onboard_layers < self.total_layers
    }

    pub fn bound_rows(&self) -> usize {
        self.prefill_rows.max(self.decode_rows)
    }

    /// The EXL3 ladder up to the widest routed program this launch binds: the programs its package must have, and
    /// those that decide whether routed prefill can run INT8. The widest does not depend on the prefill mode.
    pub fn bound_capacities(&self) -> Result<Vec<u32>> {
        let ladder = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE);
        let programs = RoutedPrograms { decode: self.decode.routed, ..Policy::Exact.into() }
            .capacities(ladder, self.bound_rows())?;
        Ok(ladder.capacities(*programs.last().context("no routed capacity")? as usize)?)
    }
}

/// Exact 16-buffer per-layer resident EXL3/FITQ arena layout for one rank partition,
/// matching `V41Exl3Residency::build_residency` + `V41Exl3Residency::device_arena_layout`
/// byte-for-byte (256-byte aligned buffers, 16-byte minimum per buffer, FP32 row scales
/// + 16-byte Q header, exact per-pair trellis tile bytes with zero K4 conflation).
pub fn layer_routed_arena_layout(
    catalog: &Qwen4Fitq2Catalog,
    layer: usize,
    part: &Qwen4Fitq2RankPartition,
) -> Result<(Vec<(String, usize, usize)>, usize)> {
    let layer_codes = catalog
        .routed_layers
        .get(&layer)
        .with_context(|| format!("missing FITQ 2.0 routed layer {layer}"))?;
    let tiers = catalog.layer_tiers(layer, part)?;
    // Descriptor and rotation copies: E x T on the paired layout, one E-row set in the slot ABI.
    let copies = match catalog.routed.abi() {
        Fitq2RoutedAbi::Paired => tiers.len(),
        Fitq2RoutedAbi::Slots => 1,
    };
    let hidden = catalog.geometry.hidden;
    let width = part.width;
    let experts = part.expert_count;
    let end_expert = part.expert_start + experts;
    ensure!(
        end_expert <= layer_codes.experts.len(),
        "partition experts {}..{} exceed layer {layer} expert count {}",
        part.expert_start,
        end_expert,
        layer_codes.experts.len()
    );

    let mut counts = vec![[0usize; 3]; tiers.len()];
    for expert_codes in &layer_codes.experts[part.expert_start..end_expert] {
        for (proj, &code) in expert_codes.iter().enumerate() {
            let tier = tiers
                .iter()
                .position(|&p| p == code)
                .with_context(|| format!("layer {layer} code {code} absent from tiers {tiers:?}"))?;
            counts[tier][proj] += 1;
        }
    }

    let stride = experts * copies;
    let mut raw: Vec<(String, usize)> = Vec::with_capacity(16);
    for (tier, &bit) in tiers.iter().enumerate() {
        let one = trellis_bytes(hidden, width, bit);
        raw.push((
            format!("tier{tier}_w13"),
            ((counts[tier][0] + counts[tier][1]) * one).max(16),
        ));
        raw.push((format!("tier{tier}_w2"), (counts[tier][2] * one).max(16)));
    }
    raw.push(("gate_suh".into(), stride * hidden * 2));
    raw.push(("up_suh".into(), stride * hidden * 2));
    raw.push(("down_svh".into(), stride * hidden * 2));
    raw.push(("intermediate_rotations".into(), stride * width * 3 * 2));
    raw.push(("descriptor_map".into(), 3 * stride * 4));
    raw.push(("global_to_combined".into(), experts * 4));
    raw.push(("dummy_scales".into(), 4));
    raw.push(("unit_scales".into(), experts * 4));
    for (tier, &bit) in tiers.iter().enumerate() {
        let header = fitq_srow_header_bytes(bit);
        let table = |rows: usize| if rows == 0 { header + 16 } else { header + rows };
        raw.push((
            format!("tier{tier}_w13_srow"),
            table((counts[tier][0] + counts[tier][1]) * width * 4),
        ));
        raw.push((
            format!("tier{tier}_w2_srow"),
            table(counts[tier][2] * hidden * 4),
        ));
    }

    let mut layout = Vec::with_capacity(raw.len());
    let mut offset = 0usize;
    for (name, bytes) in raw {
        offset = offset.next_multiple_of(256);
        layout.push((name, offset, bytes));
        offset = offset
            .checked_add(bytes.max(16))
            .context("FITQ 2.0 routed arena layout overflow")?;
    }
    let page = 2 * 1024 * 1024;
    let total = offset
        .checked_add(page - 1)
        .context("FITQ 2.0 routed arena page rounding overflow")?
        / page
        * page;
    Ok((layout, total))
}

/// Resolved prefill policies across dense core, RTX routed experts, and Spark routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedFitq2Prefill {
    pub core: Policy,
    pub rtx_routed: Policy,
    pub spark_routed: Option<Policy>,
}

/// Resolve `EXL3_PREFILL` under FITQ 2.0 three-state `a8_block_size`, `#31367` Spark pair
/// eligibility, and `SPARK_PREFILL_REPLY_FORMAT` checks.
pub fn resolve_prefill_policy(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    request: Request,
    rtx_ships_a8: bool,
    spark_ships_a8: bool,
    spark_reply: SparkReplyFormat,
) -> Result<ResolvedFitq2Prefill> {
    let request = request.for_decode_rows(u32::try_from(topology.decode_rows)?)?;
    let a8_allowed = catalog.a8_block.require_a8().is_ok();
    let wants_forced_core_a8 = matches!(request, Request::Parts { core: Mode::Int8, .. })
        || matches!(request, Request::Int8);
    let wants_forced_routed_a8 = request.routed() == Request::Int8;

    if !a8_allowed {
        ensure!(
            !wants_forced_core_a8 && !wants_forced_routed_a8,
            "Qwen4 MoE FITQ 2.0 EXL3_PREFILL={request} refused: A8 requires a8_block_size=128 \
             (checkpoint declares {:?}); use EXL3_PREFILL=auto or exact",
            catalog.a8_block
        );
        if topology.has_spark_layers() {
            fitq_prefill::check_spark_replies(
                request,
                Some(Exl3Codebook::FitqF32),
                true,
                spark_reply,
            )?;
        }
        return Ok(ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: topology.has_spark_layers().then_some(Policy::Exact),
        });
    }

    let core = request.fitq_core();
    let rtx_routed = if topology.onboard_layers > 0 {
        request.routed_for(Some(Exl3Codebook::FitqF32), rtx_ships_a8)?
    } else {
        Policy::Exact
    };
    let spark_routed = if topology.has_spark_layers() {
        fitq_prefill::check_spark_replies(
            request,
            Some(Exl3Codebook::FitqF32),
            true,
            spark_reply,
        )?;
        Some(match catalog.routed {
            Fitq2RoutedPrograms::Slots(_) => request.routed_for_spark_slots(true, spark_ships_a8)?,
            Fitq2RoutedPrograms::Paired(_) => request.routed_for_spark_tiers(
                Some(Exl3Codebook::FitqF32),
                catalog.routed.bits(),
                true,
                spark_ships_a8,
            )?,
        })
    } else {
        None
    };

    Ok(ResolvedFitq2Prefill {
        core,
        rtx_routed,
        spark_routed,
    })
}

/// Dense core memory accounting for one RTX coordinator rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2CoreRankMemory {
    pub format: String,
    pub rank: usize,
    pub projection_count: usize,
    pub weight_arena: WeightArenaLayout,
    pub decode_stage_bytes: u64,
    pub prefill_stage_bytes: u64,
}

/// Aggregate dense core accounting across all RTX coordinator ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2CoreMemory {
    pub ranks: Vec<Qwen4Fitq2CoreRankMemory>,
    pub total_weight_arena_bytes: u64,
    /// Stored deduplicated `sign_in` bitset bytes on disk.
    pub stored_sign_bytes: u64,
    /// Total unpacked 16-bit `suh` sign bytes staged inside coordinator projection layouts.
    pub staged_input_sign_bytes: u64,
}

impl Qwen4Fitq2CoreMemory {
    pub fn compute(
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        owners: &[usize],
    ) -> Result<Self> {
        ensure!(
            owners.len() == catalog.geometry.layers
                && owners.iter().all(|&r| r < topology.rtx_ranks),
            "invalid Qwen4 MoE FITQ 2.0 layer ownership vector"
        );
        let mut per_rank_regions: Vec<Vec<(String, usize)>> = vec![Vec::new(); topology.rtx_ranks];
        let mut projection_counts = vec![0usize; topology.rtx_ranks];
        let mut staged_input_sign_bytes = 0u64;
        for (stem, proj) in &catalog.core_projections {
            let owner = match super::core_admission::stem_layer(stem) {
                Some(layer) => owners[layer],
                None => {
                    ensure!(stem == "lm_head", "unexpected non-layer core stem {stem}");
                    0
                }
            };
            let regions = proj.arena_regions()?;
            staged_input_sign_bytes = staged_input_sign_bytes
                .checked_add((proj.shape[1] as u64) * 2)
                .context("staged input sign bytes overflow")?;
            per_rank_regions[owner].extend(regions);
            projection_counts[owner] += 1;
        }

        let decode_stage = CoreStageLayout::new(&catalog.geometry, topology.decode_rows)?.bytes()? as u64;
        let prefill_stage = CoreStageLayout::new(&catalog.geometry, topology.prefill_rows)?.bytes()? as u64;

        let mut ranks = Vec::with_capacity(topology.rtx_ranks);
        let mut total_weight_arena_bytes = 0u64;
        for (rank, regions) in per_rank_regions.into_iter().enumerate() {
            ensure!(!regions.is_empty(), "RTX rank {rank} owns zero dense core projections");
            let projection_count = projection_counts[rank];
            let weight_arena = WeightArenaLayout::new(
                format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
                regions,
            )?;
            total_weight_arena_bytes = total_weight_arena_bytes
                .checked_add(u64::try_from(weight_arena.bytes())?)
                .context("dense core arena total overflow")?;
            ranks.push(Qwen4Fitq2CoreRankMemory {
                format: catalog.core_format_label(),
                rank,
                projection_count,
                weight_arena,
                decode_stage_bytes: decode_stage,
                prefill_stage_bytes: prefill_stage,
            });
        }
        Ok(Self {
            ranks,
            total_weight_arena_bytes,
            stored_sign_bytes: catalog.stored_sign_bytes,
            staged_input_sign_bytes,
        })
    }
}

/// Priced Spark execution owner (`decode` or `prefill`) for one FITQ 2.0 Spark rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2SparkExecutionOwner {
    pub label: String,
    pub capacity: u32,
    pub scratch_bytes: u64,
    pub io_bytes: u64,
    pub route_staging_bytes: u64,
}

/// Exact named memory breakdown for one Spark rank (zero `"other"` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2SparkRankMemory {
    pub partition: Qwen4Fitq2RankPartition,
    pub layers: Vec<usize>,
    pub per_layer_arena_bytes: Vec<usize>,
    pub weight_arena: WeightArenaLayout,
    pub driver_page_table_bytes: u64,
    pub owners: Vec<Fitq2SparkExecutionOwner>,
    pub io: SparkIoBytes,
    pub load_staging_bytes: u64,
    pub process_resident_bytes: u64,
    pub prefill_policy: Policy,
}

impl Qwen4Fitq2SparkRankMemory {
    pub fn memory_items(&self) -> Vec<MemoryItem> {
        let mut items = Vec::new();
        let arena_bytes = self.weight_arena.bytes() as u64;
        items.push(MemoryItem {
            category: Category::Experts,
            group: "weight arena".into(),
            format: format!("fitq2-{}", self.partition.layout_name),
            bytes: arena_bytes,
            basis: Basis::Exact,
            lifetime: ItemLifetime::ReadyResident,
        });
        items.push(MemoryItem {
            category: Category::Runtime,
            group: DRIVER_PAGE_TABLES_GROUP.into(),
            format: self.weight_arena.id().to_owned(),
            bytes: self.driver_page_table_bytes,
            basis: Basis::Exact,
            lifetime: ItemLifetime::ReadyResident,
        });
        for owner in &self.owners {
            items.push(MemoryItem {
                category: Category::Workspace,
                group: "EXL3 Spark execution workspace".into(),
                format: owner.label.clone(),
                bytes: owner.scratch_bytes,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            });
            items.push(MemoryItem {
                category: Category::Transport,
                group: "EXL3 Spark execution I/O".into(),
                format: owner.label.clone(),
                bytes: owner.io_bytes,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            });
            items.push(MemoryItem {
                category: Category::Staging,
                group: "EXL3 Spark route staging".into(),
                format: owner.label.clone(),
                bytes: owner.route_staging_bytes,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            });
        }
        for (group, bytes) in [
            ("EXL3 Spark RDMA rings", self.io.mapped_rings),
            ("EXL3 Spark host exchange", self.io.host_exchange),
            ("EXL3 Spark row indices", self.io.row_indices),
            ("EXL3 Spark endpoint staging", self.io.endpoint_staging),
        ] {
            if bytes > 0 {
                items.push(MemoryItem {
                    category: Category::Transport,
                    group: group.into(),
                    format: String::new(),
                    bytes,
                    basis: Basis::Exact,
                    lifetime: ItemLifetime::ReadyResident,
                });
            }
        }
        items.push(MemoryItem {
            category: Category::Runtime,
            group: SPARK_WORKER_PROCESS_RESIDENT_GROUP.into(),
            format: "sm_121".into(),
            bytes: self.process_resident_bytes,
            basis: Basis::Calibrated,
            lifetime: ItemLifetime::ReadyResident,
        });
        items
    }

    pub fn serving_bytes(&self) -> u64 {
        self.memory_items().iter().map(|i| i.bytes).sum()
    }

    pub fn load_peak_bytes(&self) -> u64 {
        (self.weight_arena.bytes() as u64)
            + self.driver_page_table_bytes
            + self.load_staging_bytes
            + self.process_resident_bytes
    }

    pub fn other_bytes(&self) -> u64 {
        self.memory_items()
            .iter()
            .filter(|i| i.group.eq_ignore_ascii_case("other"))
            .map(|i| i.bytes)
            .sum()
    }
}

/// Named weight-and-workspace lower-bound memory breakdown for one RTX coordinator rank
/// (zero `"other"` bytes).
///
/// Covers the quantized dense core arena, `Kind::Exact` checkpoint tensors owned by this
/// rank, compact-core decode/prefill stage workspaces, and any onboarded RTX routed arena
/// and workspace. Explicitly excludes KV-cache capacity and other coordinator serving
/// overhead, which require full coordinator physical admission (`#1061`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2RtxRankMemory {
    pub partition: Qwen4Fitq2RankPartition,
    pub core: Qwen4Fitq2CoreRankMemory,
    /// Preplanned GPU-resident exact coordinator arena (`plan_fitq2_exact_coordinator_arenas`),
    /// excluding host-mapped PLE table shards, unmounted vision weights, and CPU hasher tables.
    pub exact_arena: WeightArenaLayout,
    /// Resident GPU bytes of [`Self::exact_arena`] (`exact_arena.bytes() as u64`).
    pub exact_weight_bytes: u64,
    pub onboard_layers: Vec<usize>,
    pub per_layer_routed_bytes: Vec<usize>,
    pub routed_arena: Option<WeightArenaLayout>,
    pub routed_workspace: Option<RtxWorkspace>,
    /// Individual physical `cudaMalloc` request sizes inside `routed_workspace` scratch/LUTs
    /// (for exact SM120 allocation granularity forecasting).
    pub routed_workspace_requests: Vec<u64>,
}

impl Qwen4Fitq2RtxRankMemory {
    pub fn memory_items(&self) -> Vec<MemoryItem> {
        let mut items = vec![
            MemoryItem {
                category: Category::Weights,
                group: "FITQ2 dense core weight arena".into(),
                format: self.core.format.clone(),
                bytes: self.core.weight_arena.bytes() as u64,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            },
        ];
        if self.exact_weight_bytes > 0 {
            items.push(MemoryItem {
                category: Category::Weights,
                group: "FITQ2 exact checkpoint tensors".into(),
                format: "exact".into(),
                bytes: self.exact_weight_bytes,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            });
        }
        items.push(MemoryItem {
            category: Category::Workspace,
            group: "FITQ2 compact-core decode stages".into(),
            format: "bf16".into(),
            bytes: self.core.decode_stage_bytes,
            basis: Basis::Exact,
            lifetime: ItemLifetime::ReadyResident,
        });
        items.push(MemoryItem {
            category: Category::Workspace,
            group: "FITQ2 compact-core prefill stages".into(),
            format: "bf16".into(),
            bytes: self.core.prefill_stage_bytes,
            basis: Basis::Exact,
            lifetime: ItemLifetime::ReadyResident,
        });
        self.append_routed_items(&mut items);
        items
    }

    pub(super) fn append_routed_items(&self, items: &mut Vec<MemoryItem>) {
        if let Some(arena) = &self.routed_arena {
            items.push(MemoryItem::new(
                Category::Experts,
                "FITQ2 RTX routed weight arena",
                format!("fitq2-{}", self.partition.layout_name),
                arena.bytes() as u64,
                Basis::Exact,
            ));
        }
        if let Some(workspace) = self.routed_workspace {
            let [scratch, output] = workspace.requests;
            items.push(MemoryItem::new(
                Category::Experts, "FITQ2 RTX routed scratch",
                workspace.policy.label(), scratch as u64, Basis::Exact,
            ));
            items.push(MemoryItem::new(
                Category::Experts, "FITQ2 RTX routed output", "fp32", output as u64, Basis::Exact,
            ));
        }
    }

    pub fn routed_budget_bytes(&self) -> Result<usize> {
        match (&self.routed_arena, self.routed_workspace) {
            (None, None) => Ok(0),
            (Some(arena), Some(workspace)) => arena.bytes()
                .checked_add(workspace.requests[0])
                .and_then(|bytes| bytes.checked_add(workspace.requests[1]))
                .context("Qwen4 FITQ 2.0 RTX routed budget overflow"),
            _ => anyhow::bail!("Qwen4 FITQ 2.0 routed arena and workspace must be admitted together"),
        }
    }

    /// Arena/weight-and-workspace lower-bound estimate for this RTX coordinator rank
    /// (quantized core arena + exact checkpoint tensors + compact-core stage workspaces +
    /// any onboarded RTX routed arena/workspace). Does NOT include KV-cache capacity or
    /// coordinator serving runtime overhead (gated on `#1061`).
    pub fn weight_and_workspace_lower_bound_bytes(&self) -> u64 {
        self.memory_items().iter().map(|i| i.bytes).sum()
    }

    pub fn other_bytes(&self) -> u64 {
        self.memory_items()
            .iter()
            .filter(|i| i.group.eq_ignore_ascii_case("other"))
            .map(|i| i.bytes)
            .sum()
    }
}

/// Complete cluster memory table for Qwen4 MoE native FITQ 2.0 across `1, 2` RTX
/// and `0, 1, 2, 4, 8` Sparks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2MemoryTable {
    pub routed: Fitq2RoutedPrograms,
    pub package_name: String,
    pub topology: Qwen4Fitq2Topology,
    pub resolved_prefill: ResolvedFitq2Prefill,
    pub core: Qwen4Fitq2CoreMemory,
    pub rtx_ranks: Vec<Qwen4Fitq2RtxRankMemory>,
    pub spark_ranks: Vec<Qwen4Fitq2SparkRankMemory>,
}

fn owner_label(owner: ExecutionOwner) -> String {
    match owner {
        ExecutionOwner::Decode(0) => "decode".into(),
        ExecutionOwner::Decode(lane) => format!("decode{lane}"),
        ExecutionOwner::Prefill => "prefill".into(),
    }
}

/// The packager's recipe of a routed program, for offline pricing.
fn rtx_capacity_manifest(width: usize, k4: bool, capacity: u32, policy: Policy) -> Value {
    offline_capacity_manifest(OfflineRecipe::RtxPair { k4 }, width, ExpertGeometry::QWEN4_MOE.experts as usize,
        capacity, policy.routed_a8(capacity))
}

/// [`fitq_bank::offline_capacity_manifest`] for Qwen4 MoE.
fn offline_capacity_manifest(recipe: OfflineRecipe, width: usize, experts: usize, capacity: u32, a8: bool) -> Value {
    fitq_bank::offline_capacity_manifest(ExpertGeometry::QWEN4_MOE, recipe, width, experts, capacity, a8)
}

/// The Spark programs of `routed` at `capacities`, without an installed SM121 layout: a pair's from the
/// census, a slot package's from its recipe.
fn spark_offline_manifests(
    routed: Fitq2RoutedPrograms,
    part: &Qwen4Fitq2RankPartition,
    capacities: &[u32],
    policy: Policy,
) -> Result<Vec<Value>> {
    match routed {
        Fitq2RoutedPrograms::Paired(pair) => {
            find_census_manifests(part.width, capacities, policy, part.expert_count, pair)
        }
        Fitq2RoutedPrograms::Slots(_) => Ok(capacities.iter().map(|&capacity| offline_capacity_manifest(
            OfflineRecipe::Slots { spark: true }, part.width, part.expert_count, capacity, policy.routed_a8(capacity),
        )).collect()),
    }
}

fn find_census_manifests(
    width: usize,
    capacities: &[u32],
    policy: Policy,
    experts: usize,
    spark_pair: [usize; 2],
) -> Result<Vec<Value>> {
    use cuteafd_loader_plan::plan::layout::spark_slots::{exl3_census, select_recorded_exl3_manifests};
    let requested = match policy { Policy::Int8 => Request::Int8, Policy::Exact => Request::Exact };
    let (mut manifests, _) = select_recorded_exl3_manifests(
        exl3_census(), "qwen4_moe", ExpertGeometry::QWEN4_MOE, width.try_into()?, false,
        Some(cuteafd_loader_io::Exl3Codebook::FitqF32), Some(&spark_pair), capacities, requested,
    )?;
    for m in &mut manifests {
        // For 8 Sparks (EP2 x TP4: experts=128, width=128), adjust exact expert table extents
        // when pricing offline from the width=128 census template.
        if experts != 256 {
            if let Some(bufs) = m.get_mut("buffers").and_then(Value::as_object_mut) {
                if let Some(off) = bufs.get_mut("expert_offsets").and_then(Value::as_object_mut) {
                    off.insert("bytes".into(), serde_json::json!((experts + 1) * 4));
                }
                if let Some(cnt) = bufs.get_mut("expert_counts").and_then(Value::as_object_mut) {
                    cnt.insert("bytes".into(), serde_json::json!(experts * 4));
                }
            }
        }
    }
    Ok(manifests)
}

/// Compute the SM121 offline workspace bound for one Spark rank partition when
/// the coordinator runs from an SM120-only build without local `tp{world}-rank{rank}`
/// directories.
pub fn spark_census_workspace_bound(
    routed: Fitq2RoutedPrograms,
    part: &Qwen4Fitq2RankPartition,
    executions: &cuteafd_core::SparkExecutions,
    programs: impl Into<RoutedPrograms>,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    let programs = programs.into();
    if programs.decode.routed() {
        match routed {
            Fitq2RoutedPrograms::Paired(pair) => programs.check_decode_tiers(&pair)?,
            // Qwen4 has no packages of class X.
            Fitq2RoutedPrograms::Slots(slots) => ensure!(slots.class != cuteafd_loader_io::formats::fitq2::slots::SlotClass::X
                && SlotKernel::A8Decode.serves(slots.class),
                fitq_decode::NoInt8(format!("Spark slot class {} has no INT8 decode program", slots.class.name()))),
        }
    }
    fitq_bank::spark_program_workspace_bound(ExpertGeometry::QWEN4_MOE, executions, programs,
        |caps| spark_program_manifests(routed, part, caps, programs))
}

/// The manifests of what a Spark runs at `caps`, without an installed SM121 layout.
fn spark_program_manifests(routed: Fitq2RoutedPrograms, part: &Qwen4Fitq2RankPartition, caps: &[u32],
    programs: RoutedPrograms) -> Result<Vec<Value>> {
    // The paired A16 census has m80, not m64. INT8 decode uses the packed
    // buffer recipe at its own capacities, including the EP-local expert count.
    let split = caps.partition_point(|&cap| programs.a8_decode(cap));
    let recipe = match routed {
        Fitq2RoutedPrograms::Paired(_) => OfflineRecipe::SparkPair,
        Fitq2RoutedPrograms::Slots(_) => OfflineRecipe::Slots { spark: true },
    };
    let mut manifests: Vec<_> = caps[..split].iter().map(|&cap|
        offline_capacity_manifest(recipe, part.width, part.expert_count, cap, false)).collect();
    if split < caps.len() {
        manifests.extend(spark_offline_manifests(routed, part, &caps[split..], programs.prefill)?);
    }
    Ok(manifests)
}

/// Check the INT8 decode programs of one rank layout, and count those it lacks.
fn check_int8_decode(layout: &RoutedLayout, dir: &Path, int8: &mut Int8Programs, order: &mut TileOrder) -> Result<()> {
    for cap in fitq_decode::ROUTED_CAPACITIES {
        let path = dir.join(RoutedPrograms::int8_decode_export(cap)).join("v41_exl3.json");
        let bytes = match fs::read(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                int8.missing(format!("this build has no routed int8 decode program {}", path.display()));
                continue;
            }
            read => read.with_context(|| path.display().to_string())?,
        };
        let value: Value = serde_json::from_slice(&bytes).with_context(|| path.display().to_string())?;
        order.record(layout.check_manifest(&value, &path, cap, SlotKernel::A8Decode)?, &path)?;
        int8.found();
    }
    Ok(())
}

/// Verification and memory sizing use the same installed programs. Offline
/// census and coordinator-only packages retain the expected remote capabilities.
pub(super) fn resolve_bank_prefill_policy(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    pkg_root: Option<&Path>,
    capacities: &[u32],
    request: Request,
    spark_reply: SparkReplyFormat,
) -> Result<ResolvedFitq2Prefill> {
    // Only inspect programs the launch can use. This also handles explicit
    // rtx:exact, wide decode and checkpoint activation restrictions.
    let eligible = resolve_prefill_policy(catalog, topology, request, true, true, spark_reply)?;
    let Some(root) = pkg_root.filter(|root| root.is_dir()) else {
        return Ok(eligible);
    };

    // RTX ranks share one layout. Spark ranks each have their own.
    let rtx_ships_a8 = !eligible.rtx_routed.is_int8()
        || bank_ships_a8(
            request,
            std::iter::once(root.join(topology.rtx_partition(&catalog.geometry, 0)?.layout_name)),
            capacities,
        )?;
    let spark_ships_a8 = eligible.spark_routed != Some(Policy::Int8)
        || !pkg_root_has_spark_layouts(root, topology.spark_ranks)?
        || bank_ships_a8(
            request,
            (0..topology.spark_ranks)
                .map(|rank| Ok(root.join(topology.spark_partition(&catalog.geometry, rank)?.layout_name)))
                .collect::<Result<Vec<_>>>()?
                .into_iter(),
            capacities,
        )?;

    resolve_prefill_policy(
        catalog,
        topology,
        request,
        rtx_ships_a8,
        spark_ships_a8,
        spark_reply,
    )
}

impl Qwen4Fitq2MemoryTable {
    /// Compute the complete RTX + Spark memory table for `catalog` and `topology`.
    ///
    /// When `manifest_path` is provided and `exl3/<package>/<layout>` exists on disk,
    /// execution scratch is sized directly from the installed `v41_exl3.json` manifests;
    /// otherwise RTX scratch follows the SM120 exporter and Spark scratch uses the SM121
    /// FITQ slot census for `width in {512, 256, 128}`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        split_cut: Option<usize>,
        request: Request,
        manifest_path: Option<&Path>,
        spark_reply: SparkReplyFormat,
    ) -> Result<Self> {
        ensure!(
            topology.total_layers == catalog.geometry.layers,
            "topology total_layers ({}) differs from catalog layers ({})",
            topology.total_layers,
            catalog.geometry.layers
        );
        let owners = topology.layer_owners(split_cut)?;
        let core = Qwen4Fitq2CoreMemory::compute(catalog, topology, &owners)?;
        let pkg_name = catalog.package_name();
        let pkg_root = manifest_path
            .map(|p| package_root_beside(p, &pkg_name))
            .transpose()?;

        let geometry = ExpertGeometry::QWEN4_MOE;
        let bound_rows = topology.bound_rows();
        let bound_caps = topology.bound_capacities()?;

        let resolved_prefill = resolve_bank_prefill_policy(
            catalog,
            topology,
            pkg_root.as_deref(),
            &bound_caps,
            request,
            spark_reply,
        )?;

        // Plan GPU-resident exact coordinator arenas via the single shared planner
        // (`plan_fitq2_exact_coordinator_arenas`), charging ONLY GPU-resident coordinator
        // operands (excluding host-mapped PLE shards, unmounted vision weights, and CPU tables).
        let (exact_arenas, _) = catalog.exact_coordinator_arenas(&owners, topology.rtx_ranks, true)?;

        // Price RTX coordinator ranks.
        let mut rtx_ranks = Vec::with_capacity(topology.rtx_ranks);
        for rank in 0..topology.rtx_ranks {
            let part = topology.rtx_partition(&catalog.geometry, rank)?;
            let rtx_layout_root = pkg_root
                .as_ref()
                .map(|root| root.join(&part.layout_name))
                .filter(|p| p.is_dir());
            let onboard_layers: Vec<usize> = (0..topology.onboard_layers).collect();
            let mut per_layer_routed_bytes = Vec::with_capacity(onboard_layers.len());
            let mut regions = Vec::with_capacity(onboard_layers.len());
            for &layer in &onboard_layers {
                let (buffers, bytes) = layer_routed_arena_layout(catalog, layer, &part)?;
                per_layer_routed_bytes.push(bytes);
                // The mount packs all layer views into one arena. Per-layer page rounding
                // is only for standalone layer parity and must not fund runtime workspace.
                regions.extend(buffers.into_iter().map(|(name, _, size)| {
                    (format!("layers.{layer}.{name}"), size)
                }));
            }
            let routed_arena = if regions.is_empty() {
                None
            } else {
                Some(WeightArenaLayout::new(
                    format!("qwen4moe:fitq2.exl3.rtx{rank}.weights"),
                    regions,
                )?)
            };
            let (routed_workspace, routed_workspace_requests) = if onboard_layers.is_empty() {
                (None, Vec::new())
            } else {
                let prefill = resolved_prefill.rtx_routed;
                let programs = topology.routed_programs(catalog.routed, prefill);
                let manifests = if let Some(root) = &rtx_layout_root {
                    let caps = programs.capacities(Exl3RowPolicy::for_geometry(geometry), bound_rows)?;
                    load_installed_manifests(root, &caps, programs)?
                } else if catalog.routed.abi() == Fitq2RoutedAbi::Slots {
                    programs.capacities(Exl3RowPolicy::for_geometry(geometry), bound_rows)?.into_iter()
                        .map(|cap| offline_capacity_manifest(OfflineRecipe::Slots { spark: false }, part.width,
                            part.expert_count, cap, prefill.routed_a8(cap)))
                        .collect()
                } else {
                    ensure!(
                        programs.decode == Policy::Exact,
                        "{}={} needs an installed routed package to size its int8 decode programs",
                        fitq_decode::KEY,
                        topology.decode
                    );
                    let k4 = catalog.routed.pair() == Some([4, FITQ_Q4K6]);
                    bound_caps.iter()
                        .map(|&cap| rtx_capacity_manifest(part.width, k4, cap, prefill))
                        .collect()
                };
                let ws_layout = Exl3WorkspaceLayout::from_manifests_with_align(
                    &manifests,
                    false,
                    Exl3Epilogue::Sum,
                    Exl3WorkspaceAlign::for_rtx_geometry(geometry),
                )
                .map_err(|e| anyhow::anyhow!("RTX workspace layout: {e}"))?;
                let scratch = ws_layout
                    .bytes()
                    .map_err(|e| anyhow::anyhow!("RTX workspace layout: {e}"))?;
                let requests: Vec<u64> = ws_layout.owners.iter().map(|o| o.bytes).collect();
                let output = exl3_rtx_output_bytes(bound_rows as u64, catalog.geometry.hidden as u64)?;
                (
                    Some(RtxWorkspace {
                        rows: bound_rows,
                        policy: programs,
                        requests: [usize::try_from(scratch)?, usize::try_from(output)?],
                    }),
                    requests,
                )
            };
            let exact_arena = exact_arenas[rank].clone();
            let exact_weight_bytes = u64::try_from(exact_arena.bytes())?;
            rtx_ranks.push(Qwen4Fitq2RtxRankMemory {
                partition: part,
                core: core.ranks[rank].clone(),
                exact_arena,
                exact_weight_bytes,
                onboard_layers,
                per_layer_routed_bytes,
                routed_arena,
                routed_workspace,
                routed_workspace_requests,
            });
        }

        // Price Spark ranks when suffix layers remain past `onboard_layers`.
        let mut spark_ranks = Vec::new();
        if topology.has_spark_layers() {
            let spark_prefill = resolved_prefill
                .spark_routed
                .context("Spark topology missing resolved prefill policy")?;
            let programs = topology.spark_programs(spark_prefill);
            let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
                "qwen4_moe",
                &topology.spark_exports()?,
                Some(u32::try_from(topology.decode_rows)?),
                u64::try_from(bound_rows)?,
                u64::try_from(topology.prefill_waves)?,
            )?;
            let endpoint = SparkEndpoint {
                ring_depth: None,
                capacity: u32::try_from(bound_rows)?,
                ingress: SparkIngress::Bf16,
                partial_reply_bytes: None,
            };
            let core_rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
            let probe_working = SparkWorkingSet {
                rtx_layers: (0..topology.onboard_layers).collect(),
                spark_layers: (topology.onboard_layers..topology.total_layers).collect(),
                spark_ranks: topology.spark_ranks,
                prefill_lanes: 1,
            };
            let io = probe_working.rank_endpoints_io(0, geometry, &[endpoint], core_rings)?;

            for rank in 0..topology.spark_ranks {
                let part = topology.spark_partition(&catalog.geometry, rank)?;
                let layers: Vec<usize> = (topology.onboard_layers..topology.total_layers).collect();
                let mut per_layer_arena_bytes = Vec::with_capacity(layers.len());
                let mut regions = Vec::with_capacity(layers.len());
                let mut max_layer_stream_bytes = 0u64;
                for &layer in &layers {
                    let (_, arena_bytes) = layer_routed_arena_layout(catalog, layer, &part)?;
                    per_layer_arena_bytes.push(arena_bytes);
                    let name = if topology.spark_ranks == 1 {
                        format!("BackboneFull {{ layer: {layer} }}.0")
                    } else {
                        format!("BackboneTp{} {{ layer: {layer}, rank: {rank} }}.0", topology.spark_ranks)
                    };
                    regions.push((name, arena_bytes));
                    // Largest single trellis slice read during direct mount staging.
                    let max_code = widest_routed_code(&catalog.layer_tiers(layer, &part)?)?;
                    let one_proj = trellis_bytes(catalog.geometry.hidden, part.width, max_code) as u64;
                    max_layer_stream_bytes = max_layer_stream_bytes.max(one_proj);
                }
                let weight_arena = WeightArenaLayout::new(
                    format!("qwen4moe:fitq2.exl3.spark{rank}.weights"),
                    regions,
                )?;
                let packed = PackedWeightRegions::new(per_layer_arena_bytes.clone())?;
                ensure!(
                    packed.bytes == weight_arena.bytes(),
                    "Spark weight arena bytes mismatch against PackedWeightRegions"
                );
                let arena_bytes = u64::try_from(weight_arena.bytes())?;
                let driver_page_table_bytes = spark_arena_driver_overhead_bytes(arena_bytes);

                let installed_dir = pkg_root
                    .as_ref()
                    .map(|root| root.join(&part.layout_name))
                    .filter(|p| p.is_dir());

                let mut exec_owners = Vec::new();
                executions.workspace_bytes(|extent| -> Result<cuteafd_core::OwnerBytes> {
                    let caps = programs.capacities(Exl3RowPolicy::for_geometry(geometry), extent.capacity as usize)?;
                    let manifests = if let Some(dir) = &installed_dir {
                        load_installed_manifests(dir, &caps, programs)?
                    } else {
                        spark_program_manifests(catalog.routed, &part, &caps, programs)?
                    };
                    let scratch = exl3_workspace_bytes(&manifests, false, Exl3Epilogue::Sum)
                        .map_err(|e| anyhow::anyhow!("Spark workspace layout: {e}"))?;
                    let owner_bytes =
                        cuteafd_loader_plan::plan::layout::spark_slots::exl3_singleton_owner_bytes(
                            scratch, geometry, extent,
                        )?;
                    let route_staging_bytes = owner_bytes
                        .pinned_staging
                        .checked_mul(u64::from(extent.buffered_units))
                        .context("FITQ 2.0 Spark route staging overflow")?;
                    exec_owners.push(Fitq2SparkExecutionOwner {
                        label: owner_label(extent.owner),
                        capacity: extent.capacity,
                        scratch_bytes: owner_bytes.scratch,
                        io_bytes: owner_bytes.io,
                        route_staging_bytes,
                    });
                    Ok(owner_bytes)
                })?;

                let load_staging_bytes = match topology.mount_mode {
                    MountMode::DirectMount => {
                        // One pinned staging buffer + one host read scratch for the widest slice.
                        max_layer_stream_bytes
                            .checked_mul(2)
                            .context("FITQ 2.0 direct mount staging overflow")?
                    }
                    MountMode::PushGroup => {
                        // Push ring staging + 4 bytes validation per owned projection across suffix.
                        let validation = u64::try_from(layers.len() * part.expert_count * 3)?
                            .checked_mul(4)
                            .context("FITQ 2.0 push validation overflow")?;
                        PUSH_RING_STAGING_BYTES
                            .checked_add(validation)
                            .context("FITQ 2.0 push staging overflow")?
                    }
                };

                spark_ranks.push(Qwen4Fitq2SparkRankMemory {
                    partition: part,
                    layers,
                    per_layer_arena_bytes,
                    weight_arena,
                    driver_page_table_bytes,
                    owners: exec_owners,
                    io,
                    load_staging_bytes,
                    process_resident_bytes: SPARK_WORKER_PROCESS_RESIDENT_BYTES,
                    prefill_policy: spark_prefill,
                });
            }
        }

        let table = Self {
            routed: catalog.routed,
            package_name: pkg_name,
            topology: topology.clone(),
            resolved_prefill,
            core,
            rtx_ranks,
            spark_ranks,
        };
        // Invariant: zero `"other"` bytes on every RTX and Spark rank.
        for r in &table.rtx_ranks {
            ensure!(
                r.other_bytes() == 0,
                "RTX rank {} carries non-zero 'other' bytes ({})",
                r.partition.rank,
                r.other_bytes()
            );
        }
        for s in &table.spark_ranks {
            ensure!(
                s.other_bytes() == 0,
                "Spark rank {} carries non-zero 'other' bytes ({})",
                s.partition.rank,
                s.other_bytes()
            );
        }
        Ok(table)
    }

    /// Check every RTX and Spark rank against an **arena/weight-and-workspace lower-bound
    /// estimate** (not full physical KV-cache + coordinator serving admission, which awaits
    /// `#1061` and coordinator KV-pool admission).
    ///
    /// RTX lower bounds include the quantized dense core arena, `Kind::Exact` checkpoint
    /// tensors, compact-core stage workspaces, and any onboarded routed arena/workspace.
    /// Spark lower bounds include the weight arena, driver page tables, execution owners,
    /// transport I/O, load staging, and worker process resident bytes.
    pub fn check_weight_and_workspace_lower_bound_budgets(
        &self,
        rtx_budgets: &[u64],
        spark_budgets: &[u64],
    ) -> Result<()> {
        ensure!(
            rtx_budgets.len() == self.rtx_ranks.len(),
            "expected {} RTX budgets, got {}",
            self.rtx_ranks.len(),
            rtx_budgets.len()
        );
        ensure!(
            spark_budgets.len() == self.spark_ranks.len(),
            "expected {} Spark budgets, got {}",
            self.spark_ranks.len(),
            spark_budgets.len()
        );
        for (rank, &budget) in self.rtx_ranks.iter().zip(rtx_budgets) {
            let need = rank.weight_and_workspace_lower_bound_bytes();
            ensure!(
                need <= budget,
                "Qwen4 MoE FITQ 2.0 RTX rank {} weight-and-workspace lower-bound estimate requires \
                 {} bytes (includes {} exact checkpoint tensor bytes; excludes KV cache and \
                 coordinator serving overhead pending #1061) > budget {} bytes",
                rank.partition.rank,
                need,
                rank.exact_weight_bytes,
                budget
            );
        }
        for (rank, &budget) in self.spark_ranks.iter().zip(spark_budgets) {
            let need = rank.serving_bytes().max(rank.load_peak_bytes());
            ensure!(
                need <= budget,
                "Qwen4 MoE FITQ 2.0 Spark rank {} ({}) weight-and-workspace lower-bound estimate \
                 requires {} bytes (> budget {} bytes)",
                rank.partition.rank,
                rank.partition.layout_name,
                need,
                budget
            );
        }
        Ok(())
    }
}

/// Verified program bank summary for Qwen4 MoE native FITQ 2.0 startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramBankVerification {
    pub package_name: String,
    pub rtx_layouts: Vec<String>,
    pub spark_layouts: Vec<String>,
    /// True when SM121 `tp{world}-rank{rank}` manifests were present beside `PROGRAMS.json`
    /// and verified directly; false on separated SM120-only coordinator builds where Spark
    /// workers verify their own local SM121 packages in `cuteafd serve-experts`.
    pub spark_bank_verified_locally: bool,
    pub dense_core_programs: Vec<String>,
    pub compact_stage_programs: Vec<String>,
    /// Verified external DFlash2 BF16 projection programs (`draft_bf16_*`) on rank 0
    /// (empty when no external DFlash2 drafter is attached).
    pub draft_programs: Vec<String>,
    pub resolved_prefill: ResolvedFitq2Prefill,
    /// Option-C routed expert tile storage order declared by every verified RTX/Spark manifest.
    pub tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    /// Verified dense-core projection/head scratch and stage charges from `PROGRAMS.json`.
    pub core_charges: CoreCharges,
}

/// Optional external DFlash2 drafter descriptor validated alongside the target FITQ 2.0
/// program bank (`draft_bf16_*` projection programs on rank 0 + trellis `lm_head` draft
/// scratch at `block_size * sequences` rows).
#[derive(Debug, Clone, Copy)]
pub struct Fitq2ExternalDraftBank<'a> {
    pub parsed: &'a super::draft_prefix::ParsedDrafter,
    pub sequences: usize,
}

/// Fail-closed verification of all installed program keys for a Qwen4 MoE native FITQ 2.0 launch:
/// 1. All 7 Qwen4 MoE compact-core stage programs (`EXPECTED_COMPACT_CORE_NAMES`) in `PROGRAMS.json`.
/// 2. Dense core programs (exact codebook and marker, `fitq_abi == 1`) via `CoreCharges::from_package`.
/// 3. Installed RTX (`rtx-tp1`/`rtx-tp2`) and Spark (`tp1-rank0`, `tp2-rank0..1`, `tp4-rank0..3`,
///    `tp8-rank0..7`) EXL3 routed-expert program banks, enforcing `#31367`, three-state
///    `a8_block_size`, `fitq_abi == 1`, and decode in A16 or its opt-in INT8 programs (`EXL3_DECODE`).
#[allow(clippy::too_many_arguments)]
pub fn verify_program_bank(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    request: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
) -> Result<ProgramBankVerification> {
    verify_program_bank_with_draft(
        catalog,
        topology,
        manifest_path,
        request,
        spark_reply,
        rank_sms,
        None,
    )
}

/// `EXL3_DECODE` resolved for one launch ([`fitq_decode::Request::resolve`]): `topology` with the decode it runs, the
/// program bank verified for that, and why an `auto` part runs at 16 bits. Plan and engine both decide here, so
/// `auto` runs int8 exactly where an explicit `int8` would start.
#[allow(clippy::too_many_arguments)]
pub fn resolve_decode(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    decode: fitq_decode::Request,
    prefill: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    external_draft: Option<Fitq2ExternalDraftBank<'_>>,
) -> Result<(Qwen4Fitq2Topology, ProgramBankVerification, Option<String>)> {
    let ((topology, bank, ()), why_exact) = resolve_decode_and(
        catalog, topology, manifest_path, decode, prefill, spark_reply, rank_sms, external_draft,
        |_, _, _| Ok(()),
    )?;
    Ok((topology, bank, why_exact))
}

// Before CUDA inventory use the same coordinator estimate for target and draft.
fn coordinator_sms(sms: &[usize], ranks: usize) -> std::borrow::Cow<'_, [usize]> {
    if sms.is_empty() { vec![188; ranks].into() } else { sms.into() }
}

/// Keep the draft inside the same auto-decode decision as the target. A
/// missing INT8 draft export alongside installed target exports is a partial build.
#[allow(clippy::too_many_arguments)]
pub fn resolve_decode_and<T>(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    decode: fitq_decode::Request,
    prefill: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    external_draft: Option<Fitq2ExternalDraftBank<'_>>,
    bind: impl Fn(&Qwen4Fitq2Topology, &mut ProgramBankVerification, &[usize]) -> Result<T>,
) -> Result<((Qwen4Fitq2Topology, ProgramBankVerification, T), Option<String>)> {
    resolve_decode_and_swap(
        catalog,
        topology,
        manifest_path,
        decode,
        prefill,
        spark_reply,
        rank_sms,
        external_draft,
        false,
        bind,
    )
}

/// Variant of [`resolve_decode_and`] that also forces `rtx-tp1` routed program bank verification
/// when `require_rtx_routed` is `true` (e.g. `EXPERT_SWAP_BOUNDARY=static|on` with
/// `onboard_layers == 0`, where GPU 0 mounts partial experts at decode capacity).
#[allow(clippy::too_many_arguments)]
pub fn resolve_decode_and_swap<T>(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    decode: fitq_decode::Request,
    prefill: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    external_draft: Option<Fitq2ExternalDraftBank<'_>>,
    require_rtx_routed: bool,
    bind: impl Fn(&Qwen4Fitq2Topology, &mut ProgramBankVerification, &[usize]) -> Result<T>,
) -> Result<((Qwen4Fitq2Topology, ProgramBankVerification, T), Option<String>)> {
    let rank_sms = coordinator_sms(rank_sms, topology.rtx_ranks);
    decode.resolve(|decode| {
        let topology = topology.clone().with_decode(catalog, decode)?;
        let mut bank = verify_program_bank_with_draft_and_swap(
            catalog,
            &topology,
            manifest_path,
            prefill,
            spark_reply,
            &rank_sms,
            external_draft,
            require_rtx_routed,
        )?;
        let draft = bind(&topology, &mut bank, &rank_sms)?;
        Ok((topology, bank, draft))
    })
}

/// Variant of [`verify_program_bank`] that also validates an optional external DFlash2 drafter's
/// `draft_bf16_*` projection programs (ordered-K16 ABI and row capacity) and trellis `lm_head`
/// draft head scratch (`block_size * sequences` rows) in `PROGRAMS.json`.
#[allow(clippy::too_many_arguments)]
pub fn verify_program_bank_with_draft(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    request: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    external_draft: Option<Fitq2ExternalDraftBank<'_>>,
) -> Result<ProgramBankVerification> {
    verify_program_bank_with_draft_and_swap(
        catalog,
        topology,
        manifest_path,
        request,
        spark_reply,
        rank_sms,
        external_draft,
        false,
    )
}

/// Variant of [`verify_program_bank_with_draft`] that additionally requires `rtx-tp1` routed
/// program bank verification when `require_rtx_routed` is `true` (used by `#1576`
/// `EXPERT_SWAP_BOUNDARY=static|on` when `onboard_layers == 0`).
#[allow(clippy::too_many_arguments)]
pub fn verify_program_bank_with_draft_and_swap(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    manifest_path: &Path,
    request: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    external_draft: Option<Fitq2ExternalDraftBank<'_>>,
    require_rtx_routed: bool,
) -> Result<ProgramBankVerification> {
    ensure!(
        manifest_path.is_file(),
        "missing PROGRAMS.json at {}",
        manifest_path.display()
    );
    let manifest_bytes = fs::read(manifest_path)
        .with_context(|| format!("read PROGRAMS.json {}", manifest_path.display()))?;
    let manifest: Value = serde_json::from_slice(&manifest_bytes)
        .with_context(|| format!("parse PROGRAMS.json {}", manifest_path.display()))?;

    // 1. Verify the 7 Qwen4 MoE compact-core stage programs are exported in PROGRAMS.json.
    let program_names: BTreeSet<String> = manifest["programs"]
        .as_array()
        .context("PROGRAMS.json missing programs array")?
        .iter()
        .filter_map(|p| p["name"].as_str().map(str::to_owned))
        .collect();
    let mut compact_stage_programs = Vec::new();
    for &stage in &moe_plan::EXPECTED_COMPACT_CORE_NAMES {
        ensure!(
            program_names.contains(stage),
            "PROGRAMS.json at {} is missing required Qwen4 MoE FITQ 2.0 compact-core stage program {stage}",
            manifest_path.display()
        );
        compact_stage_programs.push(stage.to_owned());
    }

    // 1b. When external DFlash2 drafting is requested, verify target compatibility, tap
    //     successors, ordered-K16 `draft_bf16_*` projection programs, and trellis draft head rows.
    let (draft_head_rows, draft_programs) = if let Some(Fitq2ExternalDraftBank {
        parsed,
        sequences,
    }) = external_draft
    {
        ensure!(
            sequences > 0,
            "Qwen4 MoE FITQ 2.0 external DFlash2 requires positive sequence slots"
        );
        let draft_cfg = parsed.config();
        moe_plan::MoeDrafter::check_tap_successors(&catalog.geometry, draft_cfg)?;
        let seq_u32 = u32::try_from(sequences)
            .context("Qwen4 MoE FITQ 2.0 external DFlash2 sequences overflow")?;
        let head_rows = moe_plan::draft_head_rows(draft_cfg.block, seq_u32)?;
        let batch_rows = cuteafd_ffi::draft_projection::batch_rows(
            cuteafd_loader_plan::draft_physical::TAP_ROWS,
            draft_cfg.block,
            sequences,
            topology.decode_rows,
        );
        let mut validated = BTreeSet::new();
        for (k, n) in draft_cfg.projection_shapes() {
            let name = cuteafd_ffi::draft_projection::validate_package_geometry(
                &manifest, k, n, batch_rows,
            )
            .with_context(|| {
                format!(
                    "PROGRAMS.json at {} missing or invalid Qwen4 MoE DFlash2 projection \
                     draft_bf16_k{k}_n{n} for {batch_rows} rows",
                    manifest_path.display()
                )
            })?;
            validated.insert(name);
        }
        let expected = moe_plan::MoeDrafter::program_names(parsed);
        let validated_vec: Vec<String> = validated.into_iter().collect();
        ensure!(
            validated_vec == expected,
            "Qwen4 MoE FITQ 2.0 validated DFlash2 programs ({validated_vec:?}) differ from \
             MoeDrafter::program_names ({expected:?})"
        );
        (Some(head_rows), expected)
    } else {
        (None, Vec::new())
    };

    // 2. Locate EXL3 routed package beside PROGRAMS.json and check A8 availability.
    let pkg_name = catalog.package_name();
    let pkg_root = package_root_beside(manifest_path, &pkg_name)?;
    ensure!(
        pkg_root.is_dir(),
        "missing Qwen4 MoE FITQ 2.0 routed-expert package directory {}",
        pkg_root.display()
    );

    let capacities = topology.bound_capacities()?;
    let rtx_part0 = topology.rtx_partition(&catalog.geometry, 0)?;
    let rtx_dir = pkg_root.join(&rtx_part0.layout_name);

    let resolved_prefill = resolve_bank_prefill_policy(
        catalog,
        topology,
        Some(&pkg_root),
        &capacities,
        request,
        spark_reply,
    )?;

    // 3. Verify RTX routed program bank when any layers are onboarded OR when
    //    EXPERT_SWAP_BOUNDARY=static|on will mount partial experts on GPU 0.
    let mut int8 = Int8Programs::default();
    let mut resolved_tile_order = TileOrder::default();
    let layout = |part: &Qwen4Fitq2RankPartition, spark| RoutedLayout {
        geometry: ExpertGeometry::QWEN4_MOE,
        width: part.width,
        experts: part.expert_count,
        routed: catalog.routed,
        spark,
    };
    let rtx_layout = layout(&rtx_part0, false);
    let mut rtx_layouts = Vec::new();
    let check_rtx_routed = topology.onboard_layers > 0 || require_rtx_routed;
    let rtx_rows = if topology.onboard_layers > 0 {
        topology.bound_rows()
    } else {
        topology.decode_rows
    };
    let rtx_prefill = if topology.onboard_layers > 0 {
        resolved_prefill.rtx_routed
    } else {
        Policy::Exact
    };
    let rtx_programs = topology.routed_programs(catalog.routed, rtx_prefill);
    let rtx_bank_caps = if topology.onboard_layers > 0 {
        capacities.clone()
    } else {
        let ladder = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE);
        let prog_caps = rtx_programs.capacities(ladder, rtx_rows)?;
        ladder.capacities(*prog_caps.last().context("no RTX routed capacity")? as usize)?
    };
    if check_rtx_routed {
        ensure!(
            rtx_dir.is_dir(),
            "missing Qwen4 MoE FITQ 2.0 RTX layout directory {}",
            rtx_dir.display()
        );
        rtx_layout.check_bank(&rtx_dir, &rtx_bank_caps, rtx_prefill, &mut resolved_tile_order)?;
        if topology.decode.routed == Policy::Int8 {
            check_int8_decode(&rtx_layout, &rtx_dir, &mut int8, &mut resolved_tile_order)?;
        }
    }

    // 4. Verify Spark routed program bank for every rank in 1, 2, 4, or 8 Sparks.
    // On combined/test banks (any `tp{spark_ranks}-rank*` present beside `PROGRAMS.json`),
    // verify EVERY active Spark rank fail-closed. On separated SM120-only coordinator builds
    // (no local `tp{spark_ranks}-rank*` beside coordinator `PROGRAMS.json`), verify the
    // coordinator's SM120 Option-C package and SM121 census coverage here, leaving per-rank
    // SM121 artifact verification to each Spark worker's own `cuteafd serve-experts` startup.
    let mut spark_layouts = Vec::new();
    let mut spark_bank_verified_locally = false;
    if topology.has_spark_layers() {
        let local_spark_bank = pkg_root_has_spark_layouts(&pkg_root, topology.spark_ranks)?;
        let spark_prefill = resolved_prefill
            .spark_routed
            .context("Spark topology missing resolved prefill policy")?;
        if local_spark_bank {
            for rank in 0..topology.spark_ranks {
                let part = topology.spark_partition(&catalog.geometry, rank)?;
                let dir = pkg_root.join(&part.layout_name);
                ensure!(
                    dir.is_dir(),
                    "missing Qwen4 MoE FITQ 2.0 Spark program bank layout {}",
                    dir.display()
                );
                let spark_layout = layout(&part, true);
                spark_layout.check_bank(&dir, &capacities, spark_prefill, &mut resolved_tile_order)?;
                if topology.decode.routed == Policy::Int8 {
                    check_int8_decode(&spark_layout, &dir, &mut int8, &mut resolved_tile_order)?;
                }
                spark_layouts.push(part.layout_name);
            }
            spark_bank_verified_locally = true;
        } else {
            if topology.onboard_layers == 0 {
                ensure!(
                    rtx_dir.is_dir(),
                    "missing Qwen4 MoE FITQ 2.0 coordinator RTX layout {} (and no local SM121 Spark layouts in {})",
                    rtx_dir.display(),
                    pkg_root.display()
                );
                rtx_layout.check_bank(&rtx_dir, &capacities, Policy::Exact, &mut resolved_tile_order)
                    .context("coordinator RTX layout")?;
                // The Sparks' half comes from the same build: without INT8 experts here it has none either.
                if !check_rtx_routed && topology.decode.routed == Policy::Int8 {
                    check_int8_decode(&rtx_layout, &rtx_dir, &mut int8, &mut resolved_tile_order)?;
                }
            }
            for rank in 0..topology.spark_ranks {
                let part = topology.spark_partition(&catalog.geometry, rank)?;
                let _ = spark_offline_manifests(catalog.routed, &part, &capacities, spark_prefill)
                .with_context(|| {
                    format!(
                        "Qwen4 MoE FITQ 2.0 Spark rank {rank} ({}) lacks SM121 census coverage",
                        part.layout_name
                    )
                })?;
                spark_layouts.push(part.layout_name);
            }
        }
    }

    // 5. Verify dense core programs in `PROGRAMS.json` (including `fitq_abi == 1`).
    let core_charges = {
        ensure!(
            !catalog.core_codes_present.is_empty()
                && catalog
                    .core_codes_present
                    .iter()
                    .all(|code| FITQ2_DENSE_CORE_CODES.contains(code)),
            "Qwen4 MoE FITQ 2.0 dense core program verification requires a supported core \
             (found codes {:?})",
            catalog.core_codes_present
        );
        let core_projs = catalog.dense_core_projections()?;
        let owners = topology.layer_owners(None)?;
        let sms = coordinator_sms(rank_sms, topology.rtx_ranks);
        CoreCharges::from_package_with_routed(
            &catalog.geometry,
            SplitCore::Trellis(&core_projs),
            &owners,
            topology.rtx_ranks,
            topology.decode_rows,
            topology.prefill_rows,
            draft_head_rows,
            CorePrecision {
                fitq: resolved_prefill.core,
                mul1: Policy::Exact,
                fitq_decode: topology.decode.core,
            },
            &sms,
            &manifest,
            int8,
        )
        .with_context(|| format!("Qwen4 MoE FITQ 2.0 dense core program verification ({})", manifest_path.display()))?
    };
    if let Some(head_rows) = draft_head_rows {
        ensure!(
            core_charges
                .draft_head
                .as_ref()
                .is_some_and(|head| head.rows == head_rows),
            "Qwen4 MoE FITQ 2.0 dense core failed to admit trellis draft head scratch for {head_rows} rows"
        );
    }
    let dense_core_programs = core_charges.programs.clone();

    if check_rtx_routed {
        // A slot package: every program this launch binds is the kernel its capacity needs.
        if catalog.routed.abi() == Fitq2RoutedAbi::Slots {
            for cap in rtx_programs.capacities(Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE), rtx_rows)? {
                let export = rtx_programs.export(cap);
                let value = rtx_layout.check_installed(&rtx_dir, &export, cap, rtx_programs.slot_kernel(cap), &mut resolved_tile_order)?;
                rtx_programs.check_export(cap, &value).with_context(|| rtx_dir.join(export).display().to_string())?;
            }
        }
        rtx_layouts.push(rtx_part0.layout_name);
    }

    let tile_order = resolved_tile_order.get().context(
        "Qwen4 MoE FITQ 2.0 program bank verified zero RTX/Spark routed manifests",
    )?;

    Ok(ProgramBankVerification {
        package_name: pkg_name,
        rtx_layouts,
        spark_layouts,
        spark_bank_verified_locally,
        dense_core_programs,
        compact_stage_programs,
        draft_programs,
        resolved_prefill,
        tile_order,
        core_charges,
    })
}

/// Pure-CPU synthetic Qwen4 MoE native FITQ 2.0 fixture and program-bank builders
/// shared by `cuteafd-loader-qwen4` and `cuteafd-family-qwen4` unit tests.
/// Sparse files provide exact extents only, never numeric references.
#[cfg(any(test, feature = "test-support"))]
pub mod test_fixture {
    use super::*;
    use cuteafd_core::PhysicalKvLayout;
    use cuteafd_loader_io::formats::fitq2::{slots::{SlotClass, SlotKernel, SlotPrograms, C6_MAX_ROWS}, INDEX, MANIFEST};
    use serde_json::json;
    use std::io::{BufWriter, Write};

    /// Options for building a synthetic native FITQ 2.0 Qwen4-35B-A3B checkpoint.
    #[derive(Debug, Clone)]
    pub struct Qwen4Fitq2FixtureSpec {
        /// Active routed-expert codes assigned cyclically across experts (`[c]` for flat,
        /// `[c0, c1]` for a 50/50 mixed pair, `[c0, c1, c2]` for a `#1053` slot package).
        pub routed_codes: Vec<usize>,
        /// Per-layer code lists replacing `routed_codes` in those layers (`#1053` slot packages
        /// whose layers use different code sets).
        pub layer_routed_codes: BTreeMap<usize, Vec<usize>>,
        /// Each expert's FC2 code is the one `down_code_shift` places after its FC1 code in the
        /// layer's list (0: FC2 shares the FC1 code).
        pub down_code_shift: usize,
        /// Dense keep-list code (defaults to `"fq6"`).
        pub core_code: &'static str,
        /// Three-state `a8_block_size`: `None` omits field (`Default`),
        /// `Some(None)` sets `null` (`WholeToken`), `Some(Some(n))` sets integer `n`.
        pub a8_block_size: Option<Option<u64>>,
        /// A core matrix (stem) with a `sign_in` record of its own, apart from the matrices that read the same input.
        pub own_sign: Option<&'static str>,
        /// Emit fused `gate_up_proj` `[2*I, H]` instead of separate `gate_proj`/`up_proj`.
        pub fused_gate_up: bool,
        /// Include an inactive `mtp.layers.0.mlp.experts.0.down_proj.weight` record.
        pub include_mtp: bool,
        /// When true, assign the routed codes to contiguous expert blocks (`routed_codes[0]` to
        /// `0..E/n`, ...) instead of alternating `expert % n`: with 2 codes each EP2 group holds
        /// one, with 4 each holds its own 2 (for testing asymmetric EP group pricing).
        pub routed_codes_by_contiguous_ep_half: bool,
        /// Emit a minimal valid mapped PLE `ngram_embedding.shard_0.weight` (`[16, width]`,
        /// `F8_E4M3`) on each active PLE layer (set `false` only when attaching a custom
        /// multi-shard PLE table immediately after writing the snapshot).
        pub include_default_ple_shard: bool,
        /// How many tensors of the vision tower the package holds (all: `vision_tensors`).
        pub vision_tensors: usize,
    }

    impl Qwen4Fitq2FixtureSpec {
        pub fn for_pair(pair: [usize; 2]) -> Self {
            Self {
                routed_codes: vec![pair[0], pair[1]],
                layer_routed_codes: BTreeMap::new(),
                down_code_shift: 0,
                core_code: "fq6",
                a8_block_size: None,
                own_sign: None,
                fused_gate_up: false,
                include_mtp: true,
                routed_codes_by_contiguous_ep_half: false,
                include_default_ple_shard: true,
                vision_tensors: 0,
            }
        }

        pub fn for_flat(code: usize) -> Self {
            Self {
                routed_codes: vec![code],
                layer_routed_codes: BTreeMap::new(),
                down_code_shift: 0,
                core_code: "fq6",
                a8_block_size: None,
                own_sign: None,
                fused_gate_up: false,
                include_mtp: true,
                routed_codes_by_contiguous_ep_half: false,
                include_default_ple_shard: true,
                vision_tensors: 0,
            }
        }
    }

    fn dense_spec(name: &str) -> Result<(usize, u32)> {
        if name == "plain8" {
            return Ok((0, 0));
        }
        let marker = FITQ2_DENSE_CORE_CODES.iter().copied()
            .find(|&m| cuteafd_loader_io::formats::fitq2::slots::code_kind(m) == Some(name))
            .with_context(|| format!("unsupported fixture core_code {name}"))?;
        let (_, words, unit) = code_spec(marker)?;
        Ok((words, unit))
    }

    fn code_spec(code: usize) -> Result<(&'static str, usize, u32)> {
        use cuteafd_loader_io::formats::exl3_storage::{
            FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75,
        };
        Ok(match code {
            // Units from `cuteafd_loader_io::formats::fitq2` (SparkInfer `FITQ2_LOW_CODES`).
            FITQ_FQ0P5 => ("fq0p5", 4, 0x3f40_bff2),
            FITQ_FQ0P75 => ("fq0p75", 6, 0x3fa4_3882),
            FITQ_FQ1 => ("fq1", 8, 0x3e56_958a),
            FITQ_FQ1P25 => ("fq1p25", 10, 0x3e18_ad25),
            FITQ_FQ1P5 => ("fq1p5", 12, 0x3e19_eed5),
            FITQ_FQ1P75 => ("fq1p75", 14, 0x3e24_ed9b),
            FITQ_FQ2 => ("fq2", 16, 0x3e00_4030),
            FITQ_Q3K2P5 => ("fq2p5", 20, 0x3e05_617a),
            FITQ_FQ3 => ("fq3", 24, 0x3e18_a01c),
            FITQ_Q2K3P5 => ("fq3p5", 28, 0x3e14_f4b8),
            4 => ("fq4", 32, 0x3df6_2acf),
            FITQ_Q3K4P5 => ("fq4p5", 36, 0x3dfc_e181),
            FITQ_Q3K5 => ("fq5", 40, 0x3d07_3d59),
            FITQ_Q3K5P5 => ("fq5p5", 44, 0x3d1d_dc2b),
            FITQ_Q4K6 => ("fq6", 48, 0x3d11_6618),
            other => bail!("unsupported test fixture FITQ code {other}"),
        })
    }

    /// Official Qwen4-35B-A3B `config.json` rewritten with native FITQ 2.0 `quantization_config`.
    pub fn qwen4_moe_fitq2_config() -> Value {
        let mut config: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))
        .expect("qwen4_moe_text_config.json");
        let excerpt: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"
        ))
        .expect("qwen4_moe_fp8_first_expert.json");
        config["vision_config"] = excerpt["vision_config"].clone();
        config["quantization_config"] = json!({
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": MANIFEST,
        });
        config
    }

    struct ShardBuilder {
        file: String,
        cursor: u64,
        pad_seq: usize,
        entries: Vec<(String, &'static str, Vec<usize>, u64, u64)>,
    }

    impl ShardBuilder {
        fn new(index: usize, total_shards: usize) -> Self {
            let file = if total_shards == 1 {
                "model.safetensors".into()
            } else {
                format!("model-{:05}-of-{:05}.safetensors", index + 1, total_shards)
            };
            Self {
                file,
                cursor: 0,
                pad_seq: 0,
                entries: Vec::new(),
            }
        }

        fn push(
            &mut self,
            key: String,
            dtype: &'static str,
            shape: Vec<usize>,
            len: u64,
            align_256: bool,
            weight_map: &mut serde_json::Map<String, Value>,
        ) {
            if (align_256 || len >= 256) && self.cursor % 256 != 0 {
                let pad = 256 - (self.cursor % 256);
                let pad_name = format!("__fitq_pad_{}", self.pad_seq);
                self.pad_seq += 1;
                self.entries.push((
                    pad_name,
                    "U8",
                    vec![pad as usize],
                    self.cursor,
                    self.cursor + pad,
                ));
                self.cursor += pad;
            }
            let start = self.cursor;
            let end = start + len;
            self.entries.push((key.clone(), dtype, shape, start, end));
            self.cursor = end;
            weight_map.insert(key, Value::String(self.file.clone()));
        }

        fn finish(self, dir: &Path) -> Result<Value> {
            // Serialize header entries once to compute aligned `data_offset` and final 16 KiB pad.
            let mut body = String::with_capacity(self.entries.len() * 72 + 256);
            body.push_str(
                r#"{"__metadata__":{"format":"fitq","version":"2.0","tile_order":"input_major","manifest":"fitq_manifest.json"}"#,
            );
            for (key, dtype, shape, start, end) in &self.entries {
                body.push(',');
                body.push_str(&serde_json::to_string(key)?);
                body.push_str(&format!(
                    r#":{{"dtype":"{dtype}","shape":{:?},"data_offsets":[{start},{end}]}}"#,
                    shape
                ));
            }
            // Reserve space for optional `__fitq_shard_pad` to compute exact `data_offset`.
            let probe_extra = format!(
                r#","__fitq_shard_pad":{{"dtype":"U8","shape":[16383],"data_offsets":[{},{}]}}}}"#,
                self.cursor,
                self.cursor + 16383
            );
            let mut data_offset = ((body.len() + probe_extra.len() + 8) as u64).next_multiple_of(256);
            loop {
                let total_bytes = (data_offset + self.cursor).next_multiple_of(16384);
                let pad = total_bytes - (data_offset + self.cursor);
                let mut json_str = body.clone();
                if pad > 0 {
                    json_str.push_str(&format!(
                        r#","__fitq_shard_pad":{{"dtype":"U8","shape":[{pad}],"data_offsets":[{},{}]}}"#,
                        self.cursor,
                        self.cursor + pad
                    ));
                }
                json_str.push('}');
                let raw_len = json_str.len() as u64;
                if raw_len + 8 <= data_offset && (data_offset - 8 - raw_len) < 256 {
                    let header_len = (data_offset - 8) as usize;
                    let file = fs::File::create(dir.join(&self.file))?;
                    {
                        let mut writer = BufWriter::new(&file);
                        writer.write_all(&(header_len as u64).to_le_bytes())?;
                        writer.write_all(json_str.as_bytes())?;
                        let spaces = header_len - json_str.len();
                        if spaces > 0 {
                            writer.write_all(&vec![b' '; spaces])?;
                        }
                        writer.flush()?;
                    }
                    file.set_len(total_bytes)?;
                    return Ok(json!({
                        "file": self.file,
                        "bytes": total_bytes,
                        "data_offset": data_offset,
                        "sha256": "0".repeat(64),
                    }));
                }
                data_offset = (raw_len + 8).next_multiple_of(256);
            }
        }
    }

    /// Write a complete, spec-valid 40-layer Qwen4-35B-A3B native FITQ 2.0 checkpoint
    /// snapshot (`config.json`, `fitq_manifest.json`, `model.safetensors.index.json`, and
    /// sparse 16 KiB-aligned safetensors shards) under `dir`.
    pub fn write_qwen4_fitq2_snapshot(dir: &Path, spec: &Qwen4Fitq2FixtureSpec) -> Result<()> {
        write_qwen4_fitq2_snapshot_with_mtp(dir, spec, None)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MtpFixtureCore {
        Bf16,
        Fq6WithBf16Feedback,
        Fq6,
    }

    /// Extend the same checkpoint with a whole draft and its independent expert allocation.
    pub fn write_qwen4_fitq2_snapshot_with_mtp(
        dir: &Path,
        spec: &Qwen4Fitq2FixtureSpec,
        draft: Option<(MtpFixtureCore, &[usize])>,
    ) -> Result<()> {
        fs::create_dir_all(dir)?;
        let config = qwen4_moe_fitq2_config();
        let cfg = Qwen4MoeFp8::geometry(&config)
            .map_err(|e| anyhow::anyhow!("qwen4 geometry: {e}"))?;
        ensure!(
            !spec.routed_codes.is_empty(),
            "Qwen4Fitq2FixtureSpec.routed_codes must be non-empty"
        );
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
        if spec.vision_tensors > 0 {
            fs::write(dir.join("preprocessor_config.json"), serde_json::to_vec(&json!({
                "size": {"longest_edge": 16_777_216, "shortest_edge": 65_536},
                "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            }))?)?;
        }

        let total_shards = 4usize; // 10 layers per shard keeps each shard header compact and fast.
        let mut shards: Vec<ShardBuilder> = (0..total_shards)
            .map(|i| ShardBuilder::new(i, total_shards))
            .collect();
        let mut weight_map = serde_json::Map::new();
        let mut tensors = serde_json::Map::new();
        let mut part_id = 0usize;

        let add_signs = |part_id: &mut usize,
                         shard_idx: usize,
                         name: &str,
                         n: usize,
                         layer: i64,
                         shards: &mut [ShardBuilder],
                         weight_map: &mut serde_json::Map<String, Value>,
                         tensors: &mut serde_json::Map<String, Value>| {
            let key = format!("p{}", *part_id);
            *part_id += 1;
            let len = (n / 8) as u64;
            shards[shard_idx].push(key.clone(), "U32", vec![n / 32], len, false, weight_map);
            tensors.insert(
                name.to_owned(),
                json!({
                    "kind": "signs",
                    "n": n,
                    "block": 128,
                    "shape": [n],
                    "layer": layer,
                    "role": "signs",
                    "shard": shard_idx,
                    "parts": {"bits": key},
                }),
            );
        };

        let add_packed = |part_id: &mut usize,
                          shard_idx: usize,
                          name: String,
                          n: usize,
                          k: usize,
                          layer: i64,
                          role: &str,
                          sign_in: &str,
                          code_name: &str,
                          words_per_tile: usize,
                          unit_bits: u32,
                          shards: &mut [ShardBuilder],
                          weight_map: &mut serde_json::Map<String, Value>,
                          tensors: &mut serde_json::Map<String, Value>| {
            let k_streams = format!("p{}", *part_id);
            *part_id += 1;
            let k_srow = format!("p{}", *part_id);
            *part_id += 1;
            let k_out = format!("p{}", *part_id);
            *part_id += 1;
            let streams_len = ((k / 16) * (n / 16) * words_per_tile * 4) as u64;
            let srow_len = (n * 4) as u64;
            let out_len = (n / 8) as u64;
            shards[shard_idx].push(
                k_streams.clone(),
                "U32",
                vec![k / 16, n / 16, words_per_tile],
                streams_len,
                true,
                weight_map,
            );
            shards[shard_idx].push(k_srow.clone(), "F32", vec![n], srow_len, true, weight_map);
            shards[shard_idx].push(k_out.clone(), "U32", vec![n / 32], out_len, false, weight_map);
            tensors.insert(
                name,
                json!({
                    "kind": "packed",
                    "layer": layer,
                    "role": role,
                    "shape": [n, k],
                    "shard": shard_idx,
                    "parts": {"streams": k_streams, "s_row": k_srow, "out_signs": k_out},
                    "rot_in": 128,
                    "rot_out": 128,
                    "sign_in": sign_in,
                    "tile_order": "input_major",
                    "code": code_name,
                    "effort": "default",
                    "unit": f32::from_bits(unit_bits) as f64,
                }),
            );
        };

        let add_plain8 = |part_id: &mut usize,
                          shard_idx: usize,
                          name: String,
                          n: usize,
                          k: usize,
                          layer: i64,
                          role: &str,
                          sign_in: &str,
                          shards: &mut [ShardBuilder],
                          weight_map: &mut serde_json::Map<String, Value>,
                          tensors: &mut serde_json::Map<String, Value>| {
            let k_u8 = format!("p{}", *part_id);
            *part_id += 1;
            let k_srow = format!("p{}", *part_id);
            *part_id += 1;
            let k_out = format!("p{}", *part_id);
            *part_id += 1;
            shards[shard_idx].push(
                k_u8.clone(),
                "U8",
                vec![n, k],
                (n * k) as u64,
                true,
                weight_map,
            );
            shards[shard_idx].push(
                k_srow.clone(),
                "F32",
                vec![n],
                (n * 4) as u64,
                true,
                weight_map,
            );
            shards[shard_idx].push(
                k_out.clone(),
                "U32",
                vec![n / 32],
                (n / 8) as u64,
                false,
                weight_map,
            );
            tensors.insert(
                name,
                json!({
                    "kind": "plain8",
                    "layer": layer,
                    "role": role,
                    "shape": [n, k],
                    "shard": shard_idx,
                    "parts": {"u8": k_u8, "s_row": k_srow, "out_signs": k_out},
                    "rot_in": 128,
                    "rot_out": 128,
                    "sign_in": sign_in,
                }),
            );
        };

        // Shared deduplicated input sign vectors (K = 2048, 4096, 512).
        add_signs(&mut part_id, 0, "signs.hidden.2048", cfg.hidden, -1, &mut shards, &mut weight_map, &mut tensors);
        if spec.own_sign.is_some() {
            add_signs(&mut part_id, 0, "signs.own.2048", cfg.hidden, -1, &mut shards, &mut weight_map, &mut tensors);
        }
        add_signs(&mut part_id, 0, "signs.value.4096", 4096, -1, &mut shards, &mut weight_map, &mut tensors);
        add_signs(&mut part_id, 0, "signs.inter.512", cfg.moe_intermediate, -1, &mut shards, &mut weight_map, &mut tensors);

        let mut draft_dense = BTreeMap::new();
        // Real Qwen4 MoE exact coordinator tensors matching `plan_fitq2_exact_coordinator_arenas`
        // (1,799,231,232 B GPU-resident arena on 1x RTX for 40-layer Qwen4-35B-A3B).
        {
            let mut add_exact_typed = |shard_idx: usize,
                                       name: String,
                                       dtype: &'static str,
                                       elem_bytes: usize,
                                       shape: Vec<usize>,
                                       layer: i64,
                                       role: &str| {
                let key = format!("p{part_id}");
                part_id += 1;
                let elems: usize = shape.iter().product();
                let len = (elems * elem_bytes) as u64;
                shards[shard_idx].push(key.clone(), dtype, shape.clone(), len, true, &mut weight_map);
                tensors.insert(
                    name,
                    json!({
                        "kind": "exact",
                        "dtype": dtype,
                        "shape": shape,
                        "layer": layer,
                        "role": role,
                        "shard": shard_idx,
                        "parts": {"data": key},
                    }),
                );
            };
            let mut add_exact = |shard_idx: usize, name: String, shape: Vec<usize>, layer: i64, role: &str| {
                add_exact_typed(shard_idx, name, "BF16", 2, shape, layer, role);
            };

            let h = cfg.hidden;
            let hc = cfg.hc_width();
            let hc_lowrank = cfg.hc_lowrank;
            add_exact(
                0,
                "model.language_model.embed_tokens.weight".into(),
                vec![cfg.vocab_size, h],
                -1,
                "embedding",
            );
            for (suffix, shape) in [
                ("hc_norm.weight", vec![hc]),
                ("input_mix_weight_down.weight", vec![hc_lowrank, hc]),
                ("input_mix_weight_up.weight", vec![hc, hc_lowrank]),
            ] {
                add_exact(
                    0,
                    format!("model.language_model.hyper_connection_mixer.{suffix}"),
                    shape,
                    -1,
                    "native",
                );
            }

            for (name, shape) in super::super::moe_fp8::vision_tensors(h).into_iter().take(spec.vision_tensors) {
                add_exact(0, name, shape, -1, "native");
            }

            if let Some((core, codes)) = draft {
                ensure!(!codes.is_empty() && spec.core_code == "fq6", "expected draft codes and an fq6 target");
                let layer = cfg.layers as i64;
                for (name, shape) in super::super::core::mtp_expected(&cfg) {
                    if core == MtpFixtureCore::Bf16
                        || (core == MtpFixtureCore::Fq6WithBf16Feedback && name.starts_with("mtp.fc_"))
                    {
                        add_exact(0, name, shape, layer, "native");
                    } else {
                        draft_dense.insert(name, shape);
                    }
                }
                for stem in ["mtp.pre_fc_norm_hidden", "mtp.pre_fc_norm_embedding",
                    "mtp.hyper_connection_mixer.hc_norm", "mtp.hyper_connection_mixer.input_mix_weight_down",
                    "mtp.hyper_connection_mixer.input_mix_weight_up"] {
                    let shape = crate::plan::families::qwen4_moe::mtp_dense_shape(&cfg, stem).context("MTP shape")?;
                    add_exact(0, format!("{stem}.weight"), shape, layer, "native");
                }
            }

            let draft_attention = draft.map(|_| super::super::Qwen4Attention::Full);
            for (layer, attention) in cfg.attention.iter().copied().chain(draft_attention).enumerate() {
                let shard_idx = (layer / 10).min(total_shards - 1);
                let l = layer as i64;
                let p = if layer == cfg.layers {
                    "mtp.layers.0".into()
                } else {
                    format!("model.language_model.layers.{layer}")
                };
                for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
                    let sp = format!("{p}.{site}");
                    for (suffix, shape) in [
                        ("hc_norm.weight", vec![hc]),
                        ("input_mix_weight_down.weight", vec![hc_lowrank, hc]),
                        ("block_inject_weight.weight", vec![cfg.hc_count, hc]),
                        ("input_mix_weight_up.weight", vec![hc, hc_lowrank]),
                    ] {
                        add_exact(shard_idx, format!("{sp}.{suffix}"), shape, l, "native");
                    }
                }
                match attention {
                    super::super::Qwen4Attention::Gdn => {
                        for (leaf, shape) in [
                            ("in_proj_b.weight", vec![cfg.gdn_value_heads, h]),
                            ("in_proj_a.weight", vec![cfg.gdn_value_heads, h]),
                            ("conv1d.weight", vec![cfg.gdn_conv_width(), 1, cfg.conv_kernel]),
                            ("A_log", vec![cfg.gdn_value_heads]),
                            ("dt_bias", vec![cfg.gdn_value_heads]),
                            ("norm.weight", vec![cfg.gdn_head_dim]),
                        ] {
                            add_exact(shard_idx, format!("{p}.linear_attn.{leaf}"), shape, l, "native");
                        }
                    }
                    super::super::Qwen4Attention::Full => {
                        for (leaf, dim) in [
                            ("q_norm.weight", cfg.head_dim),
                            ("k_norm.weight", cfg.head_dim),
                            ("indexer.q_layernorm.weight", cfg.index_head_dim),
                            ("indexer.k_layernorm.weight", cfg.index_head_dim),
                        ] {
                            add_exact(shard_idx, format!("{p}.self_attn.{leaf}"), vec![dim], l, "native");
                        }
                    }
                }
                add_exact(shard_idx, format!("{p}.mlp.gate.weight"), vec![cfg.experts, h], l, "native");
                add_exact(
                    shard_idx,
                    format!("{p}.mlp.shared_expert_gate.weight"),
                    vec![1, h],
                    l,
                    "native",
                );
                if cfg.ple_layers.contains(&layer) {
                    for (leaf, shape) in [
                        ("key_proj.weight", vec![hc, cfg.ple_dim]),
                        ("value_proj.weight", vec![h, cfg.ple_dim]),
                        ("norm_key.weight", vec![hc]),
                        ("norm_query.weight", vec![hc]),
                        ("norm_conv.weight", vec![hc]),
                        ("conv1d.weight", vec![hc, 1, cfg.ple_conv]),
                        ("ple_embedding.ngram_embedding.weight_scale", vec![1]),
                    ] {
                        add_exact(shard_idx, format!("{p}.ple.{leaf}"), shape, l, "native");
                    }
                }
            }
            drop(add_exact);
            if spec.include_default_ple_shard {
                let ple_width = cfg.ple_dim / cfg.ple_rows();
                let ple_rows = 16usize;
                for &layer in &cfg.ple_layers {
                    if layer < cfg.layers {
                        let shard_idx = (layer / 10).min(total_shards - 1);
                        add_exact_typed(
                            shard_idx,
                            format!(
                                "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
                            ),
                            "F8_E4M3",
                            1,
                            vec![ple_rows, ple_width],
                            layer as i64,
                            "native",
                        );
                    }
                }
            }
        }

        // Dense core keep-list (lm_head + 40 layers) and any fq6 draft projections.
        let (core_w, core_unit) = dense_spec(spec.core_code)?;
        for (name, shape) in keep_list_expected(&cfg).into_iter().chain(draft_dense) {
            let [n, k] = [shape[0], shape[1]];
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let layer = if name.starts_with("mtp.") { cfg.layers as i64 } else {
                super::super::core_admission::stem_layer(stem).map_or(-1, |l| l as i64)
            };
            let shard_idx = if layer < 0 { 0 } else { (layer as usize / 10).min(total_shards - 1) };
            let sign_in = match k {
                2048 if spec.own_sign == Some(stem) => "signs.own.2048",
                2048 => "signs.hidden.2048",
                4096 => "signs.value.4096",
                512 => "signs.inter.512",
                other => bail!("unexpected dense keep-list K={other}"),
            };
            if spec.core_code == "plain8" {
                add_plain8(&mut part_id, shard_idx, name, n, k, layer, "dense_core", sign_in, &mut shards, &mut weight_map, &mut tensors);
            } else {
                add_packed(
                    &mut part_id, shard_idx, name, n, k, layer, "dense_core", sign_in, spec.core_code, core_w,
                    core_unit, &mut shards, &mut weight_map, &mut tensors,
                );
            }
        }

        // Routed experts across the target layers and optional draft.
        let target_layers = (0..cfg.layers).map(|layer| {
            let codes = spec.layer_routed_codes.get(&layer).unwrap_or(&spec.routed_codes);
            (format!("model.language_model.layers.{layer}"), codes.as_slice())
        });
        let draft_layer = draft.map(|(_, codes)| ("mtp.layers.0".into(), codes));
        for (layer, (prefix, codes)) in target_layers.chain(draft_layer).enumerate() {
            let shard_idx = (layer / 10).min(total_shards - 1);
            let routed_specs: Vec<(&'static str, usize, u32)> = codes.iter()
                .map(|&c| code_spec(c))
                .collect::<Result<_>>()?;
            for expert in 0..cfg.experts {
                let code_idx = if spec.routed_codes_by_contiguous_ep_half {
                    expert * routed_specs.len() / cfg.experts
                } else {
                    expert % routed_specs.len()
                };
                let (cname, words, unit) = routed_specs[code_idx];
                let (down_name, down_words, down_unit) =
                    routed_specs[(code_idx + spec.down_code_shift) % routed_specs.len()];
                let base = format!("{prefix}.mlp.experts.{expert}");
                if spec.fused_gate_up {
                    add_packed(
                        &mut part_id,
                        shard_idx,
                        format!("{base}.gate_up_proj.weight"),
                        2 * cfg.moe_intermediate,
                        cfg.hidden,
                        layer as i64,
                        "gate_up_proj",
                        "signs.hidden.2048",
                        cname,
                        words,
                        unit,
                        &mut shards,
                        &mut weight_map,
                        &mut tensors,
                    );
                } else {
                    add_packed(
                        &mut part_id,
                        shard_idx,
                        format!("{base}.gate_proj.weight"),
                        cfg.moe_intermediate,
                        cfg.hidden,
                        layer as i64,
                        "gate_proj",
                        "signs.hidden.2048",
                        cname,
                        words,
                        unit,
                        &mut shards,
                        &mut weight_map,
                        &mut tensors,
                    );
                    add_packed(
                        &mut part_id,
                        shard_idx,
                        format!("{base}.up_proj.weight"),
                        cfg.moe_intermediate,
                        cfg.hidden,
                        layer as i64,
                        "up_proj",
                        "signs.hidden.2048",
                        cname,
                        words,
                        unit,
                        &mut shards,
                        &mut weight_map,
                        &mut tensors,
                    );
                }
                add_packed(
                    &mut part_id,
                    shard_idx,
                    format!("{base}.down_proj.weight"),
                    cfg.hidden,
                    cfg.moe_intermediate,
                    layer as i64,
                    "down_proj",
                    "signs.inter.512",
                    down_name,
                    down_words,
                    down_unit,
                    &mut shards,
                    &mut weight_map,
                    &mut tensors,
                );
            }
        }

        // Optional inactive MTP record (ignored for target arenas).
        if draft.is_none() && spec.include_mtp {
            let (cname, words, unit) = code_spec(spec.routed_codes[0])?;
            add_packed(
                &mut part_id,
                0,
                "mtp.layers.0.mlp.experts.0.down_proj.weight".into(),
                cfg.hidden,
                cfg.moe_intermediate,
                0,
                "down_proj",
                "signs.inter.512",
                cname,
                words,
                unit,
                &mut shards,
                &mut weight_map,
                &mut tensors,
            );
        }

        let shard_meta: Vec<Value> = shards
            .into_iter()
            .map(|builder| builder.finish(dir))
            .collect::<Result<_>>()?;

        let mut meta = serde_json::Map::new();
        meta.insert("snapshot".into(), json!("2.0"));
        meta.insert("partial".into(), Value::Null);
        meta.insert(
            "names".into(),
            json!({
                "embedding": "model.language_model.embed_tokens",
                "head": "lm_head",
                "layers": "model.language_model.layers",
                "experts": "experts",
            }),
        );
        meta.insert("shards".into(), Value::Array(shard_meta));
        meta.insert("weights_sha256".into(), json!("qwen4-fitq2-fixture-identity"));
        if let Some(a8_opt) = spec.a8_block_size {
            meta.insert(
                "a8_block_size".into(),
                match a8_opt {
                    None => Value::Null,
                    Some(n) => json!(n),
                },
            );
        }

        let manifest_doc = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": Value::Object(meta),
            "tensors": Value::Object(tensors),
        });
        {
            let file = fs::File::create(dir.join(MANIFEST))?;
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, &manifest_doc)?;
            writer.flush()?;
        }
        {
            let file = fs::File::create(dir.join(INDEX))?;
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, &json!({"metadata": {}, "weight_map": Value::Object(weight_map)}))?;
            writer.flush()?;
        }
        Ok(())
    }

    /// Install a complete synthetic `PROGRAMS.json` (7 compact-core stages + dense `fq6`
    /// `fitq_abi=1` trellis programs + optional A8 dense prefill bundles) AND
    /// `exl3/exl3-qwen4moe-k<tag>-fitq/` for `rtx-tp1`, `rtx-tp2`, and `1, 2, 4, 8` Sparks.
    pub fn install_fitq2_program_bank(
        root: &Path,
        pair: [usize; 2],
        rtx_ship_a8: bool,
        spark_ship_a8: bool,
        dense_abi: u64,
        dense_ship_a8: bool,
    ) -> Result<PathBuf> {
        install_fitq2_program_bank_for_core(
            root,
            pair,
            "fq6",
            rtx_ship_a8,
            spark_ship_a8,
            dense_abi,
            dense_ship_a8,
        )
    }

    /// Install a complete synthetic `PROGRAMS.json` for the requested dense core, plus `exl3/exl3-qwen4moe-k<tag>-fitq/`
    /// across `rtx-tp1`, `rtx-tp2`, and `1, 2, 4, 8` Sparks (`option_c_input_major`).
    pub fn install_fitq2_program_bank_for_core(
        root: &Path,
        pair: [usize; 2],
        core_code: &str,
        rtx_ship_a8: bool,
        spark_ship_a8: bool,
        dense_abi: u64,
        dense_ship_a8: bool,
    ) -> Result<PathBuf> {
        install_fitq2_program_bank_with_tile_order(
            root,
            pair,
            core_code,
            rtx_ship_a8,
            spark_ship_a8,
            dense_abi,
            dense_ship_a8,
            cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
        )
    }

    /// Install a complete synthetic Option-C `PROGRAMS.json` + `exl3/exl3-qwen4moe-k<tag>-fitq/`
    /// program bank for an explicit [`ExpertTileOrder`].
    #[allow(clippy::too_many_arguments)]
    pub fn install_fitq2_program_bank_with_tile_order(
        root: &Path,
        pair: [usize; 2],
        core_code: &str,
        rtx_ship_a8: bool,
        spark_ship_a8: bool,
        dense_abi: u64,
        dense_ship_a8: bool,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<PathBuf> {
        install_fitq2_routed_program_bank(
            root,
            Fitq2RoutedPrograms::Paired(pair),
            core_code,
            rtx_ship_a8,
            spark_ship_a8,
            dense_abi,
            dense_ship_a8,
            tile_order,
        )
    }

    /// Install a complete synthetic `fq6` program bank whose routed package holds the `#1053`
    /// slot-class binaries of `class` (`exl3-qwen4moe-k<class menu>-fitq/`) at every capacity of
    /// the ladder, across `rtx-tp1`, `rtx-tp2` and `1, 2, 4, 8` Sparks: a complete slot bank, with both
    /// 16-bit decodes on the coordinator, and the INT8 decode and both prefills everywhere.
    pub fn install_fitq2_slot_program_bank(
        root: &Path,
        class: SlotClass,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<PathBuf> {
        install_fitq2_routed_program_bank(root, Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode: false }), "fq6", true, true, 1, true,
            tile_order)
    }

    #[allow(clippy::too_many_arguments)]
    fn install_fitq2_routed_program_bank(
        root: &Path,
        routed: Fitq2RoutedPrograms,
        core_code: &str,
        rtx_ship_a8: bool,
        spark_ship_a8: bool,
        dense_abi: u64,
        dense_ship_a8: bool,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<PathBuf> {
        fs::create_dir_all(root)?;
        let manifest_path = root.join("PROGRAMS.json");
        let (core_bits, core_book) = match core_code {
            "fq4p5" => (10345, "fitq_q3k4p5"),
            "fq5" => (1035, "fitq_q3k5"),
            "fq5p5" => (10355, "fitq_q3k5p5"),
            "fq6" => (6usize, "fitq_q4k6"),
            "plain8" => (8usize, "fitq_plain8"),
            other => bail!("unsupported synthetic program bank core_code {other}"),
        };

        // Unique (shape_name, K, N, out_dt, is_head) geometries for Qwen4-35B-A3B keep-list.
        let dense_shapes = [
            ("qwen4moe_lm_head", 2048usize, 248_320usize, "f32", true),
            ("qwen4moe_gdn_qkv", 2048, 8192, "bf16", false),
            ("qwen4moe_gdn_z", 2048, 4096, "bf16", false),
            ("qwen4moe_gdn_out", 4096, 2048, "bf16", false),
            ("qwen4moe_attn_kv", 2048, 512, "bf16", false),
            ("qwen4moe_attn_index_qk", 2048, 640, "bf16", false),
            ("qwen4moe_shared_down", 512, 2048, "bf16", false),
            ("qwen4moe_mtp_fc", 2048, 2048, "bf16", false),
        ];

        let ptrs = |ps: &[&str]| ps.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
        let mut progs: Vec<Value> = moe_plan::EXPECTED_COMPACT_CORE_NAMES
            .iter()
            .chain(["qwen4moe_mtp_norm"].iter())
            .map(|&name| {
                let (cap, scratch) = match name {
                    "qwen4moe_gdn_projected_m64" => (64u64, json!({"scratch": 3_678_208u64})),
                    "qwen4moe_gdn_projected_m128" => (128, json!({"scratch": 7_356_416u64})),
                    "qwen4moe_gdn_projected_m4096" => (4096, json!({"scratch": 310_230_016u64})),
                    "qwen4moe_shared_act" => (4096, json!({"scratch": 8_388_608u64})),
                    _ => (4096, json!({})),
                };
                json!({
                    "name": name,
                    "family": "qwen4moe",
                    "op": name.trim_start_matches("qwen4moe_"),
                    "capacity_rows": cap,
                    "geometry": {},
                    "pointers": [{"name": "x", "dtype": "bfloat16", "shape": "[rows,2048]", "role": "in"}],
                    "scalars": [{"name": "rows", "type": "int32"}],
                    "scratch_bytes_at_capacity": scratch,
                })
            })
            .collect();

        // Required Qwen4 MoE step workspace programs (matching `workspace_scratch_programs` +
        // `workspace_index_topk_program` with measured SM120 `#30877` scratch extents).
        let step_programs: &[(&str, u64, Option<u64>)] = &[
            ("qwen4moe_hc_pre", 4096, Some(139_493_376)),
            ("qwen4moe_hc_post_pre", 4096, Some(139_493_376)),
            ("qwen4moe_hc_normed", 4096, Some(139_493_376)),
            ("qwen4moe_head", 4096, Some(138_412_032)),
            ("qwen4moe_shared", 4096, Some(96_550_912)),
            ("qwen4moe_mtp_feedback", 4096, Some(83_886_080)),
            ("qwen4moe_router_scores", 4096, Some(16_777_216)),
            ("qwen4moe_router_partials", 4096, Some(16_777_216)),
            ("qwen4moe_ple_fp8", 4096, Some(234_881_024)),
            ("qwen4moe_gdn_m64", 64, Some(3_678_208)),
            ("qwen4moe_gdn_m128", 128, Some(7_356_416)),
            ("qwen4moe_gdn_m4096", 4096, Some(310_230_016)),
            ("qwen4moe_attn_projection_m64", 64, Some(1_261_568)),
            ("qwen4moe_attn_projection_m128", 128, Some(2_523_136)),
            ("qwen4moe_attn_projection_m4096", 4096, Some(80_740_352)),
            ("qwen4moe_attn_o_m64", 64, Some(524_288)),
            ("qwen4moe_attn_o_m128", 128, Some(1_048_576)),
            ("qwen4moe_attn_o_m4096", 4096, Some(33_554_432)),
            ("qwen4moe_index_topk_m64", 64, Some(67_112_960)),
            ("qwen4moe_index_topk_m128", 128, Some(134_221_824)),
            ("qwen4moe_index_topk_m4096", 4096, Some(268_470_272)),
        ];
        for &(name, cap, scratch) in step_programs {
            let scratch_obj = match scratch {
                Some(bytes) => json!({"scratch": bytes}),
                None => json!({}),
            };
            progs.push(json!({
                "name": name,
                "family": "qwen4moe",
                "op": name.trim_start_matches("qwen4moe_"),
                "capacity_rows": cap,
                "geometry": {},
                "pointers": [],
                "scalars": [],
                "scratch_bytes_at_capacity": scratch_obj,
            }));
        }
        let mut emitted_gqa = BTreeSet::new();
        for kv_layout in cuteafd_core::GqaRowServingLayout::ALL
            .iter()
            .copied()
            .chain([
                cuteafd_core::GqaRowServingLayout::I4m,
                cuteafd_core::GqaRowServingLayout::I8I4m,
                cuteafd_core::GqaRowServingLayout::I4mr,
            ])
        {
            let suffix = kv_layout.program_suffix();
            if !emitted_gqa.insert(suffix) {
                continue;
            }
            for (cap, scratch) in [(64u64, 2_048u64), (128, 2_048), (4096, 32_768)] {
                let name = format!("qwen4moe_sparse_gqa{suffix}_m{cap}");
                progs.push(json!({
                    "name": name,
                    "family": "qwen4moe",
                    "op": format!("sparse_gqa{suffix}_m{cap}"),
                    "capacity_rows": cap,
                    "geometry": {},
                    "pointers": [],
                    "scalars": [],
                    "scratch_bytes_at_capacity": {"scratch": scratch},
                }));
            }
        }

        // External Qwen4-35B-A3B DFlash2 BF16 projection programs (`draft_bf16_*`, ordered-K16 ABI).
        let dflash_shapes: &[(usize, usize)] = &[
            (2048, 256),
            (2048, 512),
            (2048, 2048),
            (2048, 2560),
            (2048, 12288),
            (6144, 2048),
            (10240, 2048),
        ];
        for &(k, n) in dflash_shapes {
            progs.push(json!({
                "name": format!("draft_bf16_k{k}_n{n}"),
                "family": "draft_bf16",
                "capacity_rows": 4096,
                "geometry": {
                    "width": k,
                    "outputs": n,
                    "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16",
                    "tiles_by_rows": [[16, 1, 4, 16, 64, 6]],
                },
                "pointers": ptrs(&["x", "w", "out"]),
                "scalars": [json!({"name": "rows", "type": "int32"})],
                "scratch_bytes_at_capacity": {},
            }));
        }

        let mut row_policies = Vec::new();
        let mut emitted_io = BTreeSet::new();
        for (shape, k, n, out_dt, is_head) in dense_shapes {
            if shape == "qwen4moe_mtp_fc" && core_code != "fq6" { continue; }
            let core_name = format!("trellis_{shape}_{core_book}");
            let in_name = format!("trellis_input_k{k}_bf16_fitq2");
            let out_name = format!("trellis_output_n{n}_{out_dt}");
            let mut policy = json!({
                "shape": shape,
                "input_features": k,
                "output_features": n,
                "sharded_side": 1,
                "bits": core_bits,
                "codebook": core_book,
                "native_program": core_name,
                "native_input": in_name,
                "output_program": out_name,
            });
            progs.push(json!({
                "name": format!("dense_trellis_k6_{core_name}"),
                "capacity_rows": 4096,
                "geometry": {
                    "abi_version": 1,
                    "input_features": k,
                    "output_features": n,
                    "bits": core_bits,
                    "codebook": core_book,
                    "sharded_side": 1,
                    "rotation_count": 1,
                    "max_rows": 4096,
                    "split_k_blocks": 8,
                    "splits": k.div_ceil(1024),
                    "ctas_per_sm": 4,
                    "fitq_abi": dense_abi,
                },
                "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                "scalars": [json!({"type": "int32"}), json!({"type": "int32"}), json!({"type": "int32"})],
                "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
            }));
            if emitted_io.insert(in_name.clone()) {
                progs.push(json!({
                    "name": format!("dense_trellis_k6_{in_name}"),
                    "capacity_rows": 4096,
                    "geometry": {"features": k, "input_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"},
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {},
                }));
            }
            if emitted_io.insert(out_name.clone()) {
                progs.push(json!({
                    "name": format!("dense_trellis_k6_{out_name}"),
                    "capacity_rows": 4096,
                    "geometry": {"features": n, "output_dtype": out_dt, "max_rows": 4096},
                    "pointers": ptrs(&["input", "svh", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {},
                }));
            }
            if dense_ship_a8 && !is_head {
                let a8_name = format!("trellis_{shape}_{core_book}_a8");
                policy["a8_program"] = json!(a8_name);
                let a8_scratch = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, k)?;
                progs.push(json!({
                    "name": format!("dense_trellis_k6_{a8_name}"),
                    "capacity_rows": 4096,
                    "geometry": {
                        "abi_version": 1,
                        "activation_precision": "int8_k128",
                        "fused_h128_ingress": true,
                        "input_dtype": "bf16",
                        "input_features": k,
                        "output_features": n,
                        "bits": core_bits,
                        "codebook": core_book,
                        "sharded_side": 1,
                        "rotation_count": 1,
                        "max_rows": 4096,
                        "exact_row_cap": 4096,
                        "fitq_abi": dense_abi,
                    },
                    "pointers": ptrs(&["x", "suh", "payload", "scratch", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {"scratch": a8_scratch},
                }));
            }
            row_policies.push(policy);
        }

        let programs_json = json!({
            "schema": 1,
            "families": {
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "fitq_abi": dense_abi,
                    "row_policies": row_policies,
                },
            },
            "programs": progs,
        });
        fs::write(&manifest_path, serde_json::to_vec_pretty(&programs_json)?)?;

        let pkg = package_name(routed.bits());
        let pkg_root = root.join("exl3").join(&pkg);
        let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE).capacities(4096)?;

        // Install RTX layouts (`rtx-tp1`, `rtx-tp2`).
        for (layout, width) in [("rtx-tp1", 512usize), ("rtx-tp2", 256)] {
            install_layout_manifests(
                &pkg_root.join(layout),
                &caps,
                [12, 0],
                None,
                width,
                256,
                routed,
                "fp32",
                rtx_ship_a8,
                false,
                tile_order,
            )?;
        }

        // Install Spark layouts (`1, 2, 4, 8` Sparks).
        for (layout, width, experts) in spark_layouts() {
            install_layout_manifests(
                &pkg_root.join(layout),
                &caps,
                [12, 1],
                Some(48),
                width,
                experts,
                routed,
                "bf16",
                spark_ship_a8,
                true,
                tile_order,
            )?;
        }

        Ok(manifest_path)
    }

    /// Every Spark layout with its width and experts.
    fn spark_layouts() -> impl Iterator<Item = (String, usize, usize)> {
        FITQ2_SPARK_WORLDS.iter().flat_map(|&world| (0..world).map(move |rank|
            (format!("tp{world}-rank{rank}"), 512 / world.min(4), if world == 8 { 128 } else { 256 })))
    }

    /// Add what an export with `--fitq-a8-decode` adds to an installed bank: the dense INT8 decode core of every
    /// projection but the head, their input step per input width, and the routed `m<capacity>-a8-decode` siblings of
    /// every RTX and Spark layout.
    pub fn add_int8_decode_programs(manifest_path: &Path, pair: [usize; 2]) -> Result<()> {
        add_int8_decode_cores(manifest_path)?;
        add_int8_decode_experts(manifest_path, pair)
    }

    pub fn add_int8_decode_cores(manifest_path: &Path) -> Result<()> {
        let mut manifest: Value = serde_json::from_slice(&fs::read(manifest_path)?)?;
        let mut cores = Vec::new();
        let mut owners = BTreeMap::<usize, (usize, Value)>::new();
        let policies = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().context("row policies")?;
        for policy in policies.iter().filter(|policy| policy["shape"] != "qwen4moe_lm_head") {
            let [k, n] = ["input_features", "output_features"].map(|key| policy[key].as_u64().unwrap_or(0) as usize);
            let owner = owners.entry(k).or_insert((n, policy["codebook"].clone()));
            owner.0 = owner.0.max(n);
        }
        for (&k, (n, codebook)) in &owners {
            let pointers = ["x", "suh", "scratch"].map(|p| json!({"name": p}));
            cores.push(json!({
                "name": format!("dense_trellis_k6_trellis_input_k{k}_a8_decode"),
                "capacity_rows": 64,
                "geometry": {"activation_precision": "int8_k128", "input_features": k, "output_features": n,
                    "codebook": codebook, "max_rows": 64, "exact_row_cap": 64},
                "pointers": pointers,
                "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, k, *n)?},
            }));
        }
        for policy in policies {
            if policy["shape"] == "qwen4moe_lm_head" { continue; }
            let core = policy["native_program"].as_str().context("native program")?.to_owned();
            let [k, n] = ["input_features", "output_features"].map(|key| policy[key].as_u64().unwrap_or(0) as usize);
            policy["a8_decode_program"] = json!(format!("{core}_a8_decode"));
            policy["a8_decode_input"] = json!(format!("trellis_input_k{k}_a8_decode"));
            let pointers = ["payload", "scratch", "output"].map(|p| json!({"name": p}));
            cores.push(json!({
                "name": format!("dense_trellis_k6_{core}_a8_decode"),
                "capacity_rows": 64,
                "geometry": {"abi_version": 1, "activation_precision": "int8_k128", "input_dtype": "bf16",
                    "input_features": k, "output_features": n, "bits": policy["bits"], "codebook": policy["codebook"],
                    "sharded_side": 1, "rotation_count": 1, "max_rows": 64, "exact_row_cap": 64, "fitq_abi": 1,
                    "prequant_input": true, "counter_owner": owners[&k].0 == n},
                "pointers": pointers,
                "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fitq_a8_decode_core_scratch_bytes(
                    64, k, n, owners[&k].0 == n)?},
            }));
        }
        // One launch for the shared expert's gate and up, and one for the attention's four input projections.
        let mut stacks = Vec::new();
        for (stem, widths, counters) in [("shared_gate_up", vec![512usize, 512], false), ("qkv_index", vec![8192, 512, 512, 640], true)] {
            let (k, n) = (2048usize, widths.iter().sum::<usize>());
            let (owner, codebook) = (if counters { n } else { owners[&k].0 }, &owners[&k].1);
            let bits = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array().context("row policies")?.iter()
                .find(|p| p["codebook"] == *codebook).context("codebook")?["bits"].clone();
            let step = if counters { format!("trellis_input_{stem}_a8_decode") } else { format!("trellis_input_k{k}_a8_decode") };
            stacks.push(json!({"stack": stem, "input_features": k, "output_widths": widths, "bits": bits, "codebook": codebook,
                "input_program": step, "input_owner": owner, "core_program": format!("trellis_{stem}_a8_decode"),
                "output_program": format!("trellis_output_{stem}")}));
            let mut record = |name: String, pointers: Vec<String>, scratch: Value, geometry: Value| cores.push(json!({
                "name": format!("dense_trellis_k6_{name}"), "capacity_rows": 64, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [json!({"type": "int32"}), json!({"type": "int32"})], "scratch_bytes_at_capacity": scratch}));
            let numbered = |name: &str| (0..widths.len()).map(|i| format!("{name}_{i}")).collect::<Vec<_>>();
            let named = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
            if counters {
                record(step, named(&["x", "suh", "scratch"]),
                    json!({"scratch": cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, k, n)?}),
                    json!({"activation_precision": "int8_k128", "input_features": k, "output_features": n,
                        "codebook": codebook, "max_rows": 64, "exact_row_cap": 64}));
            }
            record(format!("trellis_{stem}_a8_decode"), [numbered("payload"), named(&["scratch", "output"])].concat(),
                json!({"scratch": cuteafd_ffi::dense_trellis::fitq_a8_decode_core_scratch_bytes(64, k, n, counters)?}),
                json!({"abi_version": 1, "activation_precision": "int8_k128", "input_dtype": "bf16", "input_features": k,
                    "output_features": n, "output_widths": widths, "bits": bits, "codebook": codebook, "sharded_side": 1,
                    "rotation_count": 1, "max_rows": 64, "exact_row_cap": 64, "fitq_abi": 1, "prequant_input": true,
                    "counter_owner": counters}));
            record(format!("trellis_output_{stem}"), [named(&["input"]), numbered("svh"), named(&["output"])].concat(), json!({}),
                json!({"features": n, "widths": widths, "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64}));
        }
        cores.push(json!({"name": super::super::core_admission::A8_JOINED_ACT, "capacity_rows": 4096,
            "geometry": {"hidden": 2048, "inter": 512}, "scalars": [json!({"type": "int32"})], "scratch_bytes_at_capacity": {},
            "pointers": [{"name": "x"}, {"name": "gate_up"}, {"name": "w_gate"}, {"name": "hidden"}, {"name": "logit"}]}));
        manifest["families"]["dense_trellis_k6"]["a8_decode_stacks"] = json!(stacks);
        manifest["programs"].as_array_mut().context("programs")?.extend(cores);
        Ok(fs::write(manifest_path, serde_json::to_vec_pretty(&manifest)?)?)
    }

    pub fn add_int8_decode_experts(manifest_path: &Path, pair: [usize; 2]) -> Result<()> {
        let package = package_root_beside(manifest_path, &package_name(&pair))?;
        let cards = [("rtx-tp1", 512usize), ("rtx-tp2", 256)].map(|(layout, width)| (layout.to_owned(), width, 256, false));
        for (layout, width, experts, spark) in cards.into_iter()
            .chain(spark_layouts().map(|(layout, width, experts)| (layout, width, experts, true))) {
            let staged = package.join(&layout).join("staged");
            install_layout_manifests(&staged, &fitq_decode::ROUTED_CAPACITIES, [12, u64::from(spark)], spark.then_some(48),
                width, experts, Fitq2RoutedPrograms::Paired(pair), if spark { "bf16" } else { "fp32" }, false, spark,
                cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor)?;
            for cap in fitq_decode::ROUTED_CAPACITIES {
                let mut doc: Value = serde_json::from_slice(&fs::read(staged.join(format!("m{cap}/v41_exl3.json")))?)?;
                doc["activations"] = json!("a8");
                doc["a8_decode"] = json!(true);
                doc.as_object_mut().context("export manifest")?.remove("route_block");
                let path = package.join(&layout).join(format!("m{cap}-a8-decode"));
                fs::create_dir_all(&path)?;
                fs::write(path.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
            }
            fs::remove_dir_all(staged)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn install_layout_manifests(
        dir: &Path,
        caps: &[u32],
        compute: [u64; 2],
        sms: Option<u64>,
        width: usize,
        experts: usize,
        programs: Fitq2RoutedPrograms,
        output_dtype: &str,
        ship_a8: bool,
        is_spark: bool,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<()> {
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        let layout_tag = match tile_order {
            ExpertTileOrder::InputMajor => "option_c_input_major",
            ExpertTileOrder::N64Major => "option_c_n64_major",
        };
        let sms_val = sms.unwrap_or(188);
        for &cap in caps {
            let slots = matches!(programs, Fitq2RoutedPrograms::Slots(_));
            let prefill = cap > ROUTED_DECODE_ROWS;
            let mut variants = vec![(format!("m{cap}"), cap,
                slots.then_some(if prefill { SlotKernel::A16Prefill } else { SlotKernel::A16Decode }))];
            if ship_a8 && prefill {
                variants.push((format!("m{cap}-a8"), cap, slots.then_some(SlotKernel::A8Prefill)));
            }
            if slots && !prefill {
                if cap <= C6_MAX_ROWS && !is_spark { variants.push((format!("m{cap}-c6"), cap, Some(SlotKernel::C6Decode))); }
                let int8 = cap.min(fitq_decode::MAX_ROWS);
                if fitq_decode::ROUTED_CAPACITIES.contains(&int8) {
                    variants.push((format!("m{int8}-a8-decode"), int8, Some(SlotKernel::A8Decode)));
                }
            }
            for (subdir, cap, kernel) in variants {
                let is_a8 = subdir.ends_with("-a8");
                let path = dir.join(subdir);
                fs::create_dir_all(&path)?;
                let routed = cap as usize * 8;
                let (ws_bytes, tok_exp_off) = if is_a8 {
                    match cap {
                        0..=256 => (2_099_712usize, 1_572_864usize),
                        257..=1024 => (8_394_240, 6_291_456),
                        1025..=2048 => (16_786_944, 12_582_912),
                        2049..=2752 => (22_556_928, 16_778_752),
                        _ => (33_572_352, 16_778_752),
                    }
                } else {
                    (sms_val as usize * 16 + 8, 0)
                };
                let ws_words = ws_bytes / 4;
                let out_elem_bytes = if output_dtype == "fp32" { 4usize } else { 2usize };
                let out_torch_dtype = if output_dtype == "fp32" {
                    "torch.float32"
                } else {
                    "torch.bfloat16"
                };
                let packed_route_indices = if is_a8 {
                    if cap >= 4096 { 195_584 } else { (routed + 64 * experts) * 4 }
                } else {
                    (routed + 8 * experts) * 4
                };
                let block_expert_ids = if is_a8 {
                    packed_route_indices / 64
                } else {
                    packed_route_indices / 8
                };
                let mut buffers = serde_json::Map::new();
                let mut push_buf = |name: &str, bytes: usize, dtype: &str, alloc: &str, zero: bool| {
                    buffers.insert(
                        name.into(),
                        json!({
                            "bytes": bytes,
                            "dtype": dtype,
                            "allocation": alloc,
                            "zero_on_create": zero,
                        }),
                    );
                };
                push_buf(
                    "activated",
                    if is_a8 { cap as usize * 4352 } else { routed * width * 2 },
                    "torch.float16",
                    "activated",
                    false,
                );
                push_buf("block_expert_ids", block_expert_ids, "torch.int32", "block_expert_ids", false);
                push_buf("expert_counts", experts * 4, "torch.int32", "expert_counts", false);
                push_buf("expert_offsets", (experts + 1) * 4, "torch.int32", "expert_offsets", false);
                push_buf(
                    "fc1",
                    if is_a8 { cap as usize * 128 } else { routed * width * 4 },
                    "torch.float16",
                    "fc1",
                    false,
                );
                push_buf(
                    "fc1_scratch",
                    if is_a8 { 16 } else { sms_val as usize * 65_536 },
                    "torch.float32",
                    "fc1_scratch",
                    false,
                );
                push_buf(
                    "fc2",
                    if is_a8 { 16 } else { routed * 2048 * 2 },
                    "torch.float16",
                    if is_a8 { "fc2" } else { "rotation_gate" },
                    false,
                );
                push_buf(
                    "fc2_scratch",
                    if is_a8 { 16 } else { sms_val as usize * 65_536 },
                    "torch.float32",
                    "fc2_scratch",
                    false,
                );
                push_buf("output", cap as usize * 2048 * out_elem_bytes, out_torch_dtype, "output", false);
                push_buf("packed_route_count", 4, "torch.int32", "packed_route_count", false);
                push_buf("packed_route_indices", packed_route_indices, "torch.int32", "packed_route_indices", false);
                push_buf(
                    "rotation_gate",
                    if is_a8 { cap as usize * 4096 } else { routed * 2048 * 2 },
                    "torch.float16",
                    "rotation_gate",
                    false,
                );
                push_buf(
                    "rotation_up",
                    if is_a8 { cap as usize * 4096 } else { routed * 2048 * 2 },
                    "torch.float16",
                    if is_a8 { "rotation_gate" } else { "rotation_up" },
                    false,
                );
                push_buf("workspace", ws_bytes, "torch.int32", "workspace", true);
                let mut doc = json!({
                    "schema": "cuteafd.v41-exl3-aot.v1",
                    "sparkinfer_revision": "fitq2-test-rev",
                    "compute": compute,
                    "sms": sms_val,
                    "capacity": cap,
                    "decode_capacity": cap <= ROUTED_DECODE_ROWS,
                    "hidden": 2048,
                    "intermediate": width,
                    "experts": experts,
                    "top_k": 8,
                    "activation": "silu",
                    "swiglu_limit": Value::Null,
                    "codebook": "fitq",
                    "fitq_abi": 1,
                    "fitq2_routed_layout": layout_tag,
                    "bits": programs.bits(),
                    "output_dtype": output_dtype,
                    "input_format": "bf16",
                    "direct": false,
                    "route_block": if is_a8 || (prefill && (slots || is_spark || cap >= 1024)) {
                        64
                    } else if prefill {
                        32
                    } else {
                        8
                    },
                    "warp_specialized": prefill,
                    "tile": [64, 256, 64, 256],
                    "blocks_per_sm": 1,
                    "descriptor_rows": 3,
                    "trellis_lut": {"file": "trellis_lut.bin", "bytes": 4096, "sha256": "00"},
                    "objects": [
                        {
                            "label": "v41_exl3_core",
                            "pointer_slots": if is_a8 {
                                vec!["up_suh_ptr", "down_svh_ptr", "output_ptr"]
                            } else {
                                vec!["up_suh_ptr"]
                            },
                            "scalar_slots": if is_a8 {
                                vec!["active_m", "accum_shift"]
                            } else {
                                vec!["active_m"]
                            },
                        },
                        {
                            "label": "v41_exl3_sum",
                            "pointer_slots": ["fc2_ptr", "output_ptr"],
                            "scalar_slots": ["active_m"],
                        }
                    ],
                    "buffers": Value::Object(buffers),
                });
                if let Some(s) = sms {
                    doc["physical_sms"] = json!(s);
                }
                if let (Fitq2RoutedPrograms::Slots(SlotPrograms { class, .. }), Some(kernel)) = (programs, kernel) {
                    // The exporter's slot-class record and slot names (native info version 4).
                    let mut pointers: Vec<String> =
                        ["rotation_input_ptr", "rotation_gate", "rotation_up"].map(Into::into).into();
                    for slot in 0..4 {
                        for field in ["w13", "w2", "w13_scales", "w2_scales", "w13_global", "w2_global"] {
                            pointers.push(format!("t{slot}_{field}_ptr"));
                        }
                    }
                    pointers.extend(["fc1", "activated", "fc2", "packed_route_indices", "raw_topk_ids",
                        "block_expert_ids", "packed_route_count", "descriptor_map_ptr", "global_to_combined_ptr",
                        "topk_weights_ptr", "fc1_scratch", "fc2_scratch", "workspace", "intermediate_rotations_ptr",
                        "gate_suh_ptr", "up_suh_ptr", "trellis_lut_ptr"].map(String::from));
                    let mut scalars: Vec<String> = ["total_experts", "active_m", "grid_x"].map(Into::into).into();
                    for name in ["code", "gate_experts", "up_experts", "fc2_experts"] {
                        scalars.extend((0..4).map(|slot| format!("tier{slot}_{name}")));
                    }
                    scalars.push("route_num_experts".into());
                    if is_a8 {
                        pointers.extend(["down_svh_ptr", "output_ptr"].map(String::from));
                        scalars.push("accum_shift".into());
                    }
                    if kernel.a8() { doc["activations"] = json!("a8"); }
                    if kernel == SlotKernel::A8Decode {
                        doc["a8_decode"] = json!(true);
                        doc.as_object_mut().context("export manifest")?.remove("route_block");
                    }
                    doc["native_info_version"] = json!(4);
                    doc["fitq2_slots"] = json!({
                        "abi_version": 1, "slot_count": 4, "slot_class": class.name(), "menu": kernel.menu(class),
                        "fitq_code_menu": kernel.menu_mask(class), "tile_order": tile_order, "path": kernel.path(),
                    });
                    if let Some(name) = kernel.kernel() { doc["fitq2_slots"]["kernel"] = json!(name); }
                    doc["objects"] = json!([
                        {"label": "v41_exl3_core", "pointer_slots": pointers, "scalar_slots": scalars},
                        {"label": "v41_exl3_sum", "pointer_slots": ["fc2_ptr", "output_ptr", "topk_weights_ptr",
                            "route_expert_ids_ptr", "expert_map_ptr", "svh_ptr"],
                            "scalar_slots": ["weight_num_experts", "route_num_experts", "active_m"]},
                    ]);
                }
                if is_a8 {
                    let act_stride = (width + width / 16 + 15) & !15;
                    doc["activations"] = json!("a8");
                    doc["fitq_ws_a8"] = json!({
                        "abi_version": 315,
                        "schedule": "fused",
                        "accum_bits": 32,
                        "workspace_words": ws_words,
                        "tok_exp_off": tok_exp_off,
                        "in_kernel_finalize": false,
                        "activated_stride_bytes": act_stride,
                        "sum_input": { "buffer": "workspace", "offset_bytes": 1536 },
                        "zero_initialized": true,
                        "exclusive_owner": true,
                        "prefill_only": true,
                        "prerotate": true,
                        "broadcast_suh": !is_spark,
                        "shared_fc1_rotation": is_spark,
                    });
                }
                fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
            }
        }
        Ok(())
    }

    /// Compact `qwen4_moe` `config.json` preserving H128 alignment across all dense keep-list
    /// projections and across `1/2` RTX + `1/2/4/8` Sparks (`moe_intermediate = 512`,
    /// `hidden = 256`, `experts` divisible by 2 for EP2 x TP4).
    pub fn compact_qwen4_fitq2_config_json(layers: usize, experts: usize) -> Result<Value> {
        ensure!(layers >= 2, "compact Qwen4 FITQ 2.0 config requires >= 2 layers (GDN + Full)");
        ensure!(
            experts >= 2 && experts % 2 == 0,
            "compact Qwen4 FITQ 2.0 config requires even experts >= 2 (for 8-Spark EP2 x TP4)"
        );
        let mut config = qwen4_moe_fitq2_config();
        let text = config["text_config"]
            .as_object_mut()
            .context("qwen4_moe config missing text_config")?;
        text.insert("num_hidden_layers".into(), json!(layers));
        text.insert("hidden_size".into(), json!(256));
        text.insert("vocab_size".into(), json!(256));
        text.insert("num_experts".into(), json!(experts));
        text.insert("num_experts_per_tok".into(), json!(experts.min(2)));
        text.insert("moe_intermediate_size".into(), json!(512));
        text.insert("shared_expert_intermediate_size".into(), json!(128));
        text.insert("num_attention_heads".into(), json!(2));
        text.insert("num_key_value_heads".into(), json!(1));
        text.insert("head_dim".into(), json!(128));
        text.insert("linear_num_key_heads".into(), json!(1));
        text.insert("linear_num_value_heads".into(), json!(2));
        text.insert("linear_key_head_dim".into(), json!(128));
        text.insert("linear_value_head_dim".into(), json!(128));
        text.insert("index_n_heads".into(), json!(1));
        text.insert("index_head_dim".into(), json!(128));
        let layer_types: Vec<Value> = (0..layers)
            .map(|l| {
                json!(if l % 2 == 0 {
                    "linear_attention"
                } else {
                    "full_attention"
                })
            })
            .collect();
        text.insert("layer_types".into(), Value::Array(layer_types));
        Ok(config)
    }

    /// Write a compact, multi-shard Qwen4 MoE native FITQ 2.0 snapshot populated with real,
    /// deterministic non-zero patterned bytes (including negative FP32 `s_row` scales per R8),
    /// returning `(Qwen4Config, physical_part_name -> raw_bytes)`.
    pub fn write_compact_qwen4_fitq2_patterned_snapshot(
        dir: &Path,
        layers: usize,
        experts: usize,
        total_shards: usize,
        spec: &Qwen4Fitq2FixtureSpec,
    ) -> Result<(Qwen4Config, BTreeMap<String, Vec<u8>>)> {
        fs::create_dir_all(dir)?;
        ensure!(total_shards >= 1, "total_shards must be >= 1");
        ensure!(
            !spec.routed_codes.is_empty(),
            "Qwen4Fitq2FixtureSpec.routed_codes must be non-empty"
        );
        let config = compact_qwen4_fitq2_config_json(layers, experts)?;
        let cfg = Qwen4Config::from_moe_hf(&config)?;
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;

        let mut shards: Vec<ShardBuilder> = (0..total_shards)
            .map(|i| ShardBuilder::new(i, total_shards))
            .collect();
        let mut weight_map = serde_json::Map::new();
        let mut tensors = serde_json::Map::new();
        let mut part_id = 0usize;

        let add_signs = |part_id: &mut usize,
                         shard_idx: usize,
                         name: &str,
                         n: usize,
                         layer: i64,
                         shards: &mut [ShardBuilder],
                         weight_map: &mut serde_json::Map<String, Value>,
                         tensors: &mut serde_json::Map<String, Value>| {
            let key = format!("p{}", *part_id);
            *part_id += 1;
            let len = (n / 8) as u64;
            shards[shard_idx].push(key.clone(), "U32", vec![n / 32], len, false, weight_map);
            tensors.insert(
                name.to_owned(),
                json!({
                    "kind": "signs",
                    "n": n,
                    "block": 128,
                    "shape": [n],
                    "layer": layer,
                    "role": "signs",
                    "shard": shard_idx,
                    "parts": {"bits": key},
                }),
            );
        };

        let add_packed = |part_id: &mut usize,
                          shard_idx: usize,
                          name: String,
                          n: usize,
                          k: usize,
                          layer: i64,
                          role: &str,
                          sign_in: &str,
                          code_name: &str,
                          words_per_tile: usize,
                          unit_bits: u32,
                          shards: &mut [ShardBuilder],
                          weight_map: &mut serde_json::Map<String, Value>,
                          tensors: &mut serde_json::Map<String, Value>| {
            let k_streams = format!("p{}", *part_id);
            *part_id += 1;
            let k_srow = format!("p{}", *part_id);
            *part_id += 1;
            let k_out = format!("p{}", *part_id);
            *part_id += 1;
            let streams_len = ((k / 16) * (n / 16) * words_per_tile * 4) as u64;
            let srow_len = (n * 4) as u64;
            let out_len = (n / 8) as u64;
            shards[shard_idx].push(
                k_streams.clone(),
                "U32",
                vec![k / 16, n / 16, words_per_tile],
                streams_len,
                true,
                weight_map,
            );
            shards[shard_idx].push(k_srow.clone(), "F32", vec![n], srow_len, true, weight_map);
            shards[shard_idx].push(k_out.clone(), "U32", vec![n / 32], out_len, false, weight_map);
            tensors.insert(
                name,
                json!({
                    "kind": "packed",
                    "layer": layer,
                    "role": role,
                    "shape": [n, k],
                    "shard": shard_idx,
                    "parts": {"streams": k_streams, "s_row": k_srow, "out_signs": k_out},
                    "rot_in": 128,
                    "rot_out": 128,
                    "sign_in": sign_in,
                    "tile_order": "input_major",
                    "code": code_name,
                    "effort": "default",
                    "unit": f32::from_bits(unit_bits) as f64,
                }),
            );
        };

        let add_plain8 = |part_id: &mut usize,
                          shard_idx: usize,
                          name: String,
                          n: usize,
                          k: usize,
                          layer: i64,
                          role: &str,
                          sign_in: &str,
                          shards: &mut [ShardBuilder],
                          weight_map: &mut serde_json::Map<String, Value>,
                          tensors: &mut serde_json::Map<String, Value>| {
            let k_u8 = format!("p{}", *part_id);
            *part_id += 1;
            let k_srow = format!("p{}", *part_id);
            *part_id += 1;
            let k_out = format!("p{}", *part_id);
            *part_id += 1;
            shards[shard_idx].push(k_u8.clone(), "U8", vec![n, k], (n * k) as u64, true, weight_map);
            shards[shard_idx].push(k_srow.clone(), "F32", vec![n], (n * 4) as u64, true, weight_map);
            shards[shard_idx].push(k_out.clone(), "U32", vec![n / 32], (n / 8) as u64, false, weight_map);
            tensors.insert(
                name,
                json!({
                    "kind": "plain8",
                    "layer": layer,
                    "role": role,
                    "shape": [n, k],
                    "shard": shard_idx,
                    "parts": {"u8": k_u8, "s_row": k_srow, "out_signs": k_out},
                    "rot_in": 128,
                    "rot_out": 128,
                    "sign_in": sign_in,
                }),
            );
        };

        // Shared deduplicated input sign vectors for compact config:
        // K = 256 (hidden, gdn_value_width, attention width), K = 128 (shared_intermediate), K = 512 (moe_intermediate).
        add_signs(&mut part_id, 0, "signs.hidden.256", cfg.hidden, -1, &mut shards, &mut weight_map, &mut tensors);
        add_signs(&mut part_id, 0, "signs.shared.128", cfg.shared_intermediate, -1, &mut shards, &mut weight_map, &mut tensors);
        add_signs(&mut part_id, total_shards - 1, "signs.inter.512", cfg.moe_intermediate, -1, &mut shards, &mut weight_map, &mut tensors);

        // Real Qwen4 MoE exact coordinator tensors + valid mapped PLE shard_0 matching
        // `plan_fitq2_exact_coordinator_arenas` and `fitq2_ple_table_info_from_manifest`.
        {
            let mut add_exact = |shard_idx: usize, name: String, dtype: &'static str, shape: Vec<usize>, layer: i64, role: &str| {
                let key = format!("p{part_id}");
                part_id += 1;
                let elem_bytes: usize = match dtype {
                    "BF16" => 2,
                    "F32" => 4,
                    "F8_E4M3" => 1,
                    other => panic!("unsupported exact fixture dtype {other}"),
                };
                let elems: usize = shape.iter().product();
                let len = (elems * elem_bytes) as u64;
                shards[shard_idx].push(key.clone(), dtype, shape.clone(), len, true, &mut weight_map);
                tensors.insert(
                    name,
                    json!({
                        "kind": "exact",
                        "dtype": dtype,
                        "shape": shape,
                        "layer": layer,
                        "role": role,
                        "shard": shard_idx,
                        "parts": {"data": key},
                    }),
                );
            };

            let h = cfg.hidden;
            let hc = cfg.hc_width();
            let hc_lowrank = cfg.hc_lowrank;
            add_exact(
                0,
                "model.language_model.embed_tokens.weight".into(),
                "BF16",
                vec![cfg.vocab_size, h],
                -1,
                "embedding",
            );
            for (suffix, shape) in [
                ("hc_norm.weight", vec![hc]),
                ("input_mix_weight_down.weight", vec![hc_lowrank, hc]),
                ("input_mix_weight_up.weight", vec![hc, hc_lowrank]),
            ] {
                add_exact(
                    0,
                    format!("model.language_model.hyper_connection_mixer.{suffix}"),
                    "BF16",
                    shape,
                    -1,
                    "native",
                );
            }

            for layer in 0..cfg.layers {
                let shard_idx = layer % total_shards;
                let l = layer as i64;
                let p = format!("model.language_model.layers.{layer}");
                for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
                    let sp = format!("{p}.{site}");
                    for (suffix, shape) in [
                        ("hc_norm.weight", vec![hc]),
                        ("input_mix_weight_down.weight", vec![hc_lowrank, hc]),
                        ("block_inject_weight.weight", vec![cfg.hc_count, hc]),
                        ("input_mix_weight_up.weight", vec![hc, hc_lowrank]),
                    ] {
                        add_exact(shard_idx, format!("{sp}.{suffix}"), "BF16", shape, l, "native");
                    }
                }
                match cfg.attention[layer] {
                    super::super::Qwen4Attention::Gdn => {
                        for (leaf, shape) in [
                            ("in_proj_b.weight", vec![cfg.gdn_value_heads, h]),
                            ("in_proj_a.weight", vec![cfg.gdn_value_heads, h]),
                            ("conv1d.weight", vec![cfg.gdn_conv_width(), 1, cfg.conv_kernel]),
                            ("A_log", vec![cfg.gdn_value_heads]),
                            ("dt_bias", vec![cfg.gdn_value_heads]),
                            ("norm.weight", vec![cfg.gdn_head_dim]),
                        ] {
                            add_exact(shard_idx, format!("{p}.linear_attn.{leaf}"), "BF16", shape, l, "native");
                        }
                    }
                    super::super::Qwen4Attention::Full => {
                        for (leaf, dim) in [
                            ("q_norm.weight", cfg.head_dim),
                            ("k_norm.weight", cfg.head_dim),
                            ("indexer.q_layernorm.weight", cfg.index_head_dim),
                            ("indexer.k_layernorm.weight", cfg.index_head_dim),
                        ] {
                            add_exact(shard_idx, format!("{p}.self_attn.{leaf}"), "BF16", vec![dim], l, "native");
                        }
                    }
                }
                add_exact(shard_idx, format!("{p}.mlp.gate.weight"), "BF16", vec![cfg.experts, h], l, "router");
                add_exact(
                    shard_idx,
                    format!("{p}.mlp.shared_expert_gate.weight"),
                    "BF16",
                    vec![1, h],
                    l,
                    "native",
                );
                if cfg.ple_layers.contains(&layer) {
                    for (leaf, shape) in [
                        ("key_proj.weight", vec![hc, cfg.ple_dim]),
                        ("value_proj.weight", vec![h, cfg.ple_dim]),
                        ("norm_key.weight", vec![hc]),
                        ("norm_query.weight", vec![hc]),
                        ("norm_conv.weight", vec![hc]),
                        ("conv1d.weight", vec![hc, 1, cfg.ple_conv]),
                        ("ple_embedding.ngram_embedding.weight_scale", vec![1]),
                    ] {
                        add_exact(shard_idx, format!("{p}.ple.{leaf}"), "BF16", shape, l, "native");
                    }
                    if spec.include_default_ple_shard {
                        let ple_width = cfg.ple_dim / cfg.ple_rows();
                        add_exact(
                            shard_idx,
                            format!("{p}.ple.ple_embedding.ngram_embedding.shard_0.weight"),
                            "F8_E4M3",
                            vec![16, ple_width],
                            l,
                            "native",
                        );
                    }
                }
            }
        }

        // Dense core keep-list.
        let (core_w, core_unit) = dense_spec(spec.core_code)?;
        for (name, shape) in keep_list_expected(&cfg) {
            let [n, k] = [shape[0], shape[1]];
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let layer = super::super::core_admission::stem_layer(stem)
                .map(|l| l as i64)
                .unwrap_or(-1);
            let shard_idx = if layer < 0 { 0 } else { (layer as usize) % total_shards };
            let sign_in = match k {
                256 => "signs.hidden.256",
                128 => "signs.shared.128",
                512 => "signs.inter.512",
                other => bail!("unexpected compact dense keep-list K={other}"),
            };
            if spec.core_code == "plain8" {
                add_plain8(&mut part_id, shard_idx, name, n, k, layer, "dense_core", sign_in, &mut shards, &mut weight_map, &mut tensors);
            } else {
                add_packed(
                    &mut part_id, shard_idx, name, n, k, layer, "dense_core", sign_in, spec.core_code,
                    core_w, core_unit, &mut shards, &mut weight_map, &mut tensors,
                );
            }
        }

        // Routed experts across all layers x experts.
        let routed_specs: Vec<(&'static str, usize, u32)> = spec
            .routed_codes
            .iter()
            .map(|&c| code_spec(c))
            .collect::<Result<_>>()?;
        for layer in 0..cfg.layers {
            for expert in 0..cfg.experts {
                let shard_idx = (layer + expert) % total_shards;
                let code_idx = if spec.routed_codes_by_contiguous_ep_half {
                    expert * routed_specs.len() / cfg.experts
                } else {
                    expert % routed_specs.len()
                };
                let (cname, words, unit) = routed_specs[code_idx];
                let base = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
                if spec.fused_gate_up {
                    add_packed(
                        &mut part_id,
                        shard_idx,
                        format!("{base}.gate_up_proj.weight"),
                        2 * cfg.moe_intermediate,
                        cfg.hidden,
                        layer as i64,
                        "gate_up_proj",
                        "signs.hidden.256",
                        cname,
                        words,
                        unit,
                        &mut shards,
                        &mut weight_map,
                        &mut tensors,
                    );
                } else {
                    add_packed(
                        &mut part_id,
                        shard_idx,
                        format!("{base}.gate_proj.weight"),
                        cfg.moe_intermediate,
                        cfg.hidden,
                        layer as i64,
                        "gate_proj",
                        "signs.hidden.256",
                        cname,
                        words,
                        unit,
                        &mut shards,
                        &mut weight_map,
                        &mut tensors,
                    );
                    add_packed(
                        &mut part_id,
                        shard_idx,
                        format!("{base}.up_proj.weight"),
                        cfg.moe_intermediate,
                        cfg.hidden,
                        layer as i64,
                        "up_proj",
                        "signs.hidden.256",
                        cname,
                        words,
                        unit,
                        &mut shards,
                        &mut weight_map,
                        &mut tensors,
                    );
                }
                add_packed(
                    &mut part_id,
                    (shard_idx + 1) % total_shards,
                    format!("{base}.down_proj.weight"),
                    cfg.hidden,
                    cfg.moe_intermediate,
                    layer as i64,
                    "down_proj",
                    "signs.inter.512",
                    cname,
                    words,
                    unit,
                    &mut shards,
                    &mut weight_map,
                    &mut tensors,
                );
            }
        }

        if spec.include_mtp {
            let (cname, words, unit) = routed_specs[0];
            add_packed(
                &mut part_id,
                0,
                "mtp.layers.0.mlp.experts.0.down_proj.weight".into(),
                cfg.hidden,
                cfg.moe_intermediate,
                0,
                "down_proj",
                "signs.inter.512",
                cname,
                words,
                unit,
                &mut shards,
                &mut weight_map,
                &mut tensors,
            );
        }

        let shard_meta: Vec<Value> = shards
            .into_iter()
            .map(|builder| builder.finish(dir))
            .collect::<Result<_>>()?;
        let mut meta = serde_json::Map::new();
        meta.insert("snapshot".into(), json!("2.0"));
        meta.insert("partial".into(), Value::Null);
        meta.insert(
            "names".into(),
            json!({
                "embedding": "model.language_model.embed_tokens",
                "head": "lm_head",
                "layers": "model.language_model.layers",
                "experts": "experts",
            }),
        );
        meta.insert("shards".into(), Value::Array(shard_meta));
        meta.insert("weights_sha256".into(), json!("qwen4-fitq2-compact-patterned"));
        if let Some(a8_opt) = spec.a8_block_size {
            meta.insert(
                "a8_block_size".into(),
                match a8_opt {
                    None => Value::Null,
                    Some(n) => json!(n),
                },
            );
        }
        let manifest_doc = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": Value::Object(meta),
            "tensors": Value::Object(tensors),
        });
        {
            let file = fs::File::create(dir.join(MANIFEST))?;
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, &manifest_doc)?;
            writer.flush()?;
        }
        {
            let file = fs::File::create(dir.join(INDEX))?;
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(&mut writer, &json!({"metadata": {}, "weight_map": Value::Object(weight_map)}))?;
            writer.flush()?;
        }
        let raw_parts = cuteafd_loader_io::formats::fitq2::fixture::populate_patterned_fixture(dir);
        Ok((cfg, raw_parts))
    }
}

#[cfg(test)]
mod tests {
    use super::test_fixture::*;
    use super::*;
    use cuteafd_loader_io::formats::{exl3_storage::FITQ_Q3K5P5, fitq2::slots::{SlotClass, SlotPrograms}};

    /// Match WIP's package for each flat manifest code against placement, including
    /// the low codes served by slots and the ordered pairs with one empty tier.
    #[test]
    fn resolve_routed_pair_matches_native_wip_uniform_exports() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::code_kind;

        let output = std::process::Command::new("python3")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts/lib"))
            .args(["-B", "-c", r#"
import json, wip_aot_scopes as wip
registry = wip._load_fitq_aot_registry()
uniform = wip._FITQ2_UNIFORM_PAIRS
assert set(uniform) == set(registry.FITQ_Q_CODES)
exports = [(code, marker, uniform.get(marker),
            wip._fitq2_bank_scope("qwen4_moe", "fitq_manifest.json", {"layer": {code}}, registry))
           for code, marker in wip._FITQ2_ROUTED_MARKERS.items() if code != "fq5p5"]
menus = registry.fitq_slot_classes("qwen4moe").values()
print(json.dumps([exports, [(menu, registry.FITQ_SLOT_TAGS[menu]) for menu in menus]]))
"#])
            .output()?;
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        type Export = (String, usize, Option<[usize; 2]>, String);
        type Slot = (Vec<usize>, String);
        let (exports, slots): (Vec<Export>, Vec<Slot>) = serde_json::from_slice(&output.stdout)?;
        let classes = SlotClass::ALL.into_iter().filter(|class| class.check_family("qwen4_moe").is_ok()).collect::<Vec<_>>();
        assert_eq!((slots.len(), &classes[..]), (3, &[SlotClass::L, SlotClass::M, SlotClass::H][..]));
        for (class, (menu, tag)) in classes.into_iter().zip(slots) {
            assert_eq!(class.menu(), menu);
            assert_eq!(planner_package_key(class.menu()), format!("qwen4moe:exl3-k{tag}-fitq"));
        }
        let markers: BTreeSet<_> = cuteafd_ffi::FITQ_ROUTED_PAIRS.iter().flatten().copied().collect();
        let routed: BTreeSet<_> = markers.iter().chain(SlotClass::H.codes()).copied().collect();
        assert_eq!(exports.iter().map(|row| row.1).collect::<BTreeSet<_>>(), routed);
        for (code, marker, pair, scope) in exports {
            assert_eq!(code_kind(marker), Some(code.as_str()));
            let resolved = resolve_routed_pair(&BTreeSet::from([marker]));
            let expected = if markers.contains(&marker) {
                let resolved = resolved?;
                assert!(resolved.contains(&marker), "flat marker {marker} absent from {resolved:?}");
                assert_eq!(pair, Some(resolved), "flat FITQ 2.0 code {code}");
                planner_package_key(&resolved)
            } else {
                assert!(resolved.is_err(), "unexpected flat export for {code}");
                assert_eq!(pair, None, "slot-only FITQ 2.0 code {code}");
                planner_package_key(SlotClass::for_codes([marker])?.menu())
            };
            assert_eq!(expected, format!("qwen4moe{scope}"), "flat FITQ 2.0 code {code}");
        }
        Ok(())
    }

    #[test]
    fn resolve_routed_pair_covers_ask333_all_12_pairs_flat_half_steps_and_refuses_3_plus_codes() -> Result<()> {
        // Ask #333 + key half-step Qwen4 FITQ 2.0 pairs.
        for (codes, expected, expected_tag) in [
            (vec![FITQ_Q3K2P5, FITQ_Q2K3P5], QWEN4_FITQ2_3BPW_PAIR, "q3k2p5q2k3p5"),
            (vec![FITQ_Q2K3P5, FITQ_Q3K4P5], QWEN4_FITQ2_4BPW_PAIR, "q2k3p5q3k4p5"),
            (vec![FITQ_FQ3, FITQ_Q2K3P5], QWEN4_FITQ2_3P25_PAIR, "fq3q2k3p5"),
            (vec![FITQ_Q2K3P5], QWEN4_FITQ2_FLAT_3P5_PAIR, "q2k3p54"),
            (vec![FITQ_Q2K3P5, 4], QWEN4_FITQ2_3P75_PAIR, "q2k3p54"),
            (vec![FITQ_FQ2, FITQ_FQ3], [FITQ_FQ2, FITQ_FQ3], "fq2fq3"),
            (vec![4, FITQ_Q4K6], [4, FITQ_Q4K6], "4q4k6"),
            // Flat half-steps and integers.
            (vec![FITQ_Q3K2P5], [FITQ_Q3K2P5, FITQ_FQ3], "q3k2p5fq3"),
            (vec![FITQ_Q3K4P5], [4, FITQ_Q3K4P5], "4q3k4p5"),
            (vec![FITQ_Q3K5], [4, FITQ_Q3K5], "4q3k5"),
            (vec![FITQ_FQ2], [FITQ_FQ2, FITQ_FQ3], "fq2fq3"),
            (vec![FITQ_FQ3], [FITQ_FQ2, FITQ_FQ3], "fq2fq3"),
            (vec![4], [4, FITQ_Q4K6], "4q4k6"),
            (vec![FITQ_Q4K6], [4, FITQ_Q4K6], "4q4k6"),
        ] {
            let set: BTreeSet<usize> = codes.into_iter().collect();
            let resolved = resolve_routed_pair(&set)?;
            assert_eq!(resolved, expected);
            assert_eq!(tier_tag(&resolved), expected_tag);
            assert_eq!(package_name(&resolved), format!("exl3-qwen4moe-k{expected_tag}-fitq"));
            assert_eq!(planner_package_key(&resolved), format!("qwen4moe:exl3-k{expected_tag}-fitq"));
        }

        // All 12 canonical pairs in FITQ_ROUTED_PAIRS resolve symmetrically regardless of order.
        for &pair in cuteafd_ffi::FITQ_ROUTED_PAIRS {
            let set: BTreeSet<usize> = pair.into_iter().collect();
            assert_eq!(resolve_routed_pair(&set)?, pair);
        }

        // Empty set fails closed.
        assert!(resolve_routed_pair(&BTreeSet::new()).is_err());

        // Unsupported 2-code combo fails closed.
        let bad_pair: BTreeSet<usize> = [FITQ_FQ2, FITQ_Q4K6].into_iter().collect();
        assert!(resolve_routed_pair(&bad_pair).is_err());

        // plain8 has no routed kernel, and fq5p5 no pair program.
        for bad in [8usize, FITQ_Q3K5P5] {
            let set: BTreeSet<usize> = [bad].into_iter().collect();
            assert!(resolve_routed_pair(&set).is_err());
        }

        // 3+ routed codes fail closed with explicit #1053 citation.
        let three: BTreeSet<usize> = [FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5].into_iter().collect();
        let err = resolve_routed_pair(&three).unwrap_err().to_string();
        assert!(err.contains("#1053"), "{err}");
        // Run 2's 1.5 bpw layer names its low codes; low flats and low pairs have no exported program yet.
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ0P5, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P75};
        let run2: BTreeSet<usize> = [FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2].into_iter().collect();
        let err = resolve_routed_pair(&run2).unwrap_err().to_string();
        assert!(err.contains("#1053") && err.contains("fq1p25 + fq1p75 + fq2"), "{err}");
        for low in [vec![FITQ_FQ1P25], vec![FITQ_FQ0P5], vec![FITQ_FQ0P5, FITQ_FQ1]] {
            assert!(resolve_routed_pair(&low.into_iter().collect()).is_err());
        }
        Ok(())
    }

    /// The largest trellis read is the widest tile, not the largest marker number (the bug was
    /// `routed_pair[0].max(routed_pair[1])`, which picked fq2p5 = 10325 over fq3p5 = 10235).
    #[test]
    fn widest_routed_code_compares_tile_bytes_not_markers() -> Result<()> {
        assert_eq!(widest_routed_code(&QWEN4_FITQ2_3BPW_PAIR)?, FITQ_Q2K3P5);
        assert_eq!(widest_routed_code(&[FITQ_Q3K2P5, FITQ_Q2K3P5])?, FITQ_Q2K3P5);
        assert_eq!(widest_routed_code(&[FITQ_FQ3, 4])?, 4);
        assert_eq!(widest_routed_code(&[4, FITQ_Q3K5])?, FITQ_Q3K5);
        assert_eq!(widest_routed_code(&[4, FITQ_Q4K6])?, FITQ_Q4K6);
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75};
        assert_eq!(widest_routed_code(&[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2])?, FITQ_FQ2);
        for pair in cuteafd_ffi::FITQ_ROUTED_PAIRS {
            let widest = widest_routed_code(pair)?;
            assert!(pair.iter().all(|&code| tile_bytes(code) <= tile_bytes(widest)), "{pair:?}");
        }
        assert!(widest_routed_code(&[]).is_err());
        Ok(())
    }

    #[test]
    fn layer_routed_arena_prices_native_trellis_bytes_without_k4_conflation() -> Result<()> {
        let cases: &[([usize; 2], f64)] = &[
            (QWEN4_FITQ2_3BPW_PAIR, 3.0),
            (QWEN4_FITQ2_3P25_PAIR, 3.25),
            ([FITQ_Q2K3P5, FITQ_Q2K3P5], 3.5),
            (QWEN4_FITQ2_3P75_PAIR, 3.75),
            (QWEN4_FITQ2_4BPW_PAIR, 4.0),
            ([4, FITQ_Q4K6], 5.0),
        ];

        let mut spark1_layer_bytes = Vec::new();
        for &(stored, rate) in cases {
            let f2_dir = tempfile::tempdir()?;
            let spec = if stored[0] == stored[1] {
                Qwen4Fitq2FixtureSpec::for_flat(stored[0])
            } else {
                Qwen4Fitq2FixtureSpec::for_pair(stored)
            };
            write_qwen4_fitq2_snapshot(f2_dir.path(), &spec)?;
            let f2_view = CheckpointView::select(f2_dir.path(), CoreView::Original)?;
            let f2_cat = Qwen4Fitq2Catalog::open(&f2_view)?;
            assert!((f2_cat.effective_routed_bpw - rate).abs() < 1e-6, "{stored:?}");
            for (rtx, sparks) in [(1usize, 0usize), (2, 0), (1, 1), (1, 2), (1, 4)] {
                let onboard = if sparks == 0 { 40 } else { 0 };
                let topo = Qwen4Fitq2Topology::new(rtx, sparks, onboard, 40, 2048, 1, 64, MountMode::DirectMount)?;
                for rank in 0..if sparks == 0 { rtx } else { sparks } {
                    let part = if sparks == 0 {
                        topo.rtx_partition(&f2_cat.geometry, rank)?
                    } else {
                        topo.spark_partition(&f2_cat.geometry, rank)?
                    };
                    let (buffers, bytes) = layer_routed_arena_layout(&f2_cat, 0, &part)?;
                    let mut end = 0usize;
                    let mut payload = 0;
                    for (name, offset, size) in buffers {
                        assert_eq!(offset, end.next_multiple_of(256), "{stored:?} rank={rank} {name}");
                        end = offset + size.max(16);
                        // Empty tiers reserve one 16-byte placeholder per buffer.
                        if (name.ends_with("_w13") || name.ends_with("_w2")) && size > 16 {
                            payload += size;
                        }
                    }
                    let weights = part.expert_count * 3 * part.width * f2_cat.geometry.hidden;
                    assert_eq!(payload, (weights as f64 * rate / 8.0) as usize, "{stored:?} rank={rank}");
                    assert_eq!(bytes, end.next_multiple_of(2 * 1024 * 1024));
                    if sparks == 1 {
                        spark1_layer_bytes.push((rate, bytes));
                    }
                }
            }
        }

        // Strict monotonicity across pairs proves exact per-pair pricing (zero K4 conflation!).
        for win in spark1_layer_bytes.windows(2) {
            assert!(
                win[0].1 < win[1].1,
                "expected strict byte growth from {:.2} bpw ({} B) to {:.2} bpw ({} B)",
                win[0].0,
                win[0].1,
                win[1].0,
                win[1].1
            );
        }
        Ok(())
    }

    #[test]
    fn spark_int8_decode_census_checks_ep_partitions_and_program_support() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&qwen4_moe_fitq2_config())?;
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() };
        let exec = cuteafd_core::SparkExecutions::admit(&[16, 64], 128, 128, 1, &[1, 16, 64, 256])?;
        let slots = |class| Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode: false });
        // Recounted from SparkInfer 12dfcc9d0666 SM121 qwen4moe-L/tp2-rank1
        // v41_exl3.json files in m{1,16,64}-a8-decode and m256 (manifest SHA-256 prefix 1c476401735e4af0).
        // Each owner takes the maximum per shared allocation through its covering export.
        // Each export adds zero-on-create storage, a private LUT and a slot sentinel.
        const PRIVATE_PER_EXPORT: u64 = 776 + 4_096 + 64;
        const ROUTES_PER_ROW: u64 = 8 * 8; // top-8 index/weight pairs, also staged on host
        const IO_PER_ROW: u64 = 2_048 * 2 + ROUTES_PER_ROW; // BF16 hidden input plus routes
        const DECODE_16: u64 = 7_608_852 + 2 * PRIVATE_PER_EXPORT + 16 * IO_PER_ROW;
        const DECODE_64: u64 = 11_546_772 + 3 * PRIVATE_PER_EXPORT + 64 * IO_PER_ROW;
        // The 128-row prefill owner uses m256 scratch but only stages 128 rows.
        const PREFILL_128: u64 = 39_921_812 + 4 * PRIVATE_PER_EXPORT + 128 * IO_PER_ROW;
        const PINNED: u64 = (16 + 64 + 128) * ROUTES_PER_ROW;
        let tp2 = Qwen4Fitq2Topology::new(1, 2, 0, cfg.layers, 128, 1, 64, MountMode::DirectMount)?;
        let part = tp2.spark_partition(&cfg, 1)?;
        let price = |plan: &cuteafd_core::SparkExecutions| spark_census_workspace_bound(slots(SlotClass::L), &part, plan, programs);
        let recorded = price(&exec)?;
        let source = "SparkInfer 12dfcc9d0666 SM121 TP2 rank 1 class L";
        // Removing one lane isolates its charge without changing the prefill owner.
        for (lane, expected) in [(0, DECODE_16), (1, DECODE_64)] {
            let mut single = exec.clone();
            single.decode.remove(lane);
            assert_eq!(recorded.device_bytes.checked_sub(price(&single)?.device_bytes),
                Some(expected), "{source} decode lane {lane}");
        }
        assert_eq!(recorded.device_bytes, DECODE_16 + DECODE_64 + PREFILL_128, "{source} including prefill");
        assert_eq!(recorded.pinned_bytes, PINNED, "{source} route staging");
        for world in [4, 8] {
            let topology = Qwen4Fitq2Topology::new(1, world, 0, cfg.layers, 128, 1, 64, MountMode::DirectMount)?;
            let part = topology.spark_partition(&cfg, world - 1)?;
            assert_eq!((part.width, part.expert_count), (128, 256 / (world / 4)));
            let quote = |routed| spark_census_workspace_bound(routed, &part, &exec, programs);
            for (routed, recipe) in [
                (Fitq2RoutedPrograms::Paired(QWEN4_FITQ2_3BPW_PAIR), OfflineRecipe::SparkPair),
                (slots(SlotClass::H), OfflineRecipe::Slots { spark: true }),
            ] {
                // Price the explicit exports independently of the selected program ladder.
                let expected = exec.workspace_bytes(|extent| -> Result<cuteafd_core::OwnerBytes> {
                    let mut manifests: Vec<_> = [1, 16, 64].into_iter().filter(|&cap| cap <= extent.compiled)
                        .map(|cap| offline_capacity_manifest(recipe, 128, part.expert_count, cap, false)).collect();
                    if extent.owner == ExecutionOwner::Prefill {
                        assert_eq!(extent.compiled, 256);
                        manifests.extend(spark_offline_manifests(routed, &part, &[256], Policy::Exact)?);
                    }
                    let scratch = exl3_workspace_bytes(&manifests, false, Exl3Epilogue::Sum)?;
                    cuteafd_loader_plan::plan::layout::spark_slots::exl3_singleton_owner_bytes(
                        scratch, ExpertGeometry::QWEN4_MOE, extent)
                })?.context("workspace overflow")?;
                assert_eq!(quote(routed)?, expected);
            }
            for unsupported in [Fitq2RoutedPrograms::Paired([4, FITQ_Q3K5]),
                Fitq2RoutedPrograms::Paired([4, FITQ_Q3K5P5]), slots(SlotClass::X)] {
                assert!(quote(unsupported).unwrap_err().is::<fitq_decode::NoInt8>());
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_spark_census_excludes_k4_arrive_counters() -> Result<()> {
        let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE).capacities(4096)?;
        for width in [512, 256, 128] {
            let k4 = find_census_manifests(width, &caps, Policy::Exact, 256, [4, FITQ_Q4K6])?;
            let fused_bytes: u64 = k4.iter()
                .map(|m| m["buffers"]["workspace"]["bytes"].as_u64().unwrap() - 776)
                .sum();
            assert!(fused_bytes > 0);
            for pair in [QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_4BPW_PAIR] {
                let mixed = find_census_manifests(width, &caps, Policy::Exact, 256, pair)?;
                assert!(mixed.iter().all(|m| m["buffers"]["workspace"]["bytes"] == 776));
                assert_eq!(
                    exl3_workspace_bytes(&mixed, false, Exl3Epilogue::Sum)? + fused_bytes,
                    exl3_workspace_bytes(&k4, false, Exl3Epilogue::Sum)?,
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both published FITQ2 snapshots and coordinator PROGRAMS.json"]
    fn published_mixed_fq6_packages_admit_rtx_and_remote_sparks() -> Result<()> {
        let bank = PathBuf::from(std::env::var("QWEN4_FITQ2_BANK")?);
        for (snapshot, pair) in [
            ("QWEN4_FITQ2_3BPW", QWEN4_FITQ2_3BPW_PAIR),
            ("QWEN4_FITQ2_4BPW", QWEN4_FITQ2_4BPW_PAIR),
        ] {
            let root = PathBuf::from(std::env::var(snapshot)?);
            let view = CheckpointView::select(&root, CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            assert!(catalog.is_uniform_fq6_core());
            assert_eq!(catalog.routed, Fitq2RoutedPrograms::Paired(pair));
            assert_eq!(catalog.routed_codes_present, BTreeSet::from(pair));
            assert_eq!(catalog.routed_layers.len(), 40);
            for rtx in [1, 2] {
                for sparks in [0, 1, 2, 4] {
                    let onboard = if sparks == 0 { 40 } else { 1 };
                    let topo = Qwen4Fitq2Topology::new(
                        rtx, sparks, onboard, 40, 4096, 1, 64, MountMode::DirectMount,
                    )?;
                    let verified = verify_program_bank(
                        &catalog, &topo, &bank, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx],
                    )?;
                    assert_eq!(verified.package_name, package_name(&pair));
                    let table = Qwen4Fitq2MemoryTable::build(
                        &catalog, &topo, None, Request::Auto, Some(&bank), SparkReplyFormat::Bf16,
                    )?;
                    assert_eq!(table.resolved_prefill.spark_routed, (sparks > 0).then_some(Policy::Int8));
                    assert_eq!(table.spark_ranks.len(), sparks);
                    assert_eq!(table.rtx_ranks.len(), rtx);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_rtx_offline_matches_retained_export_bytes() -> Result<()> {
        // package_exl3_aot.py, SM120 f856dc33 (#1099, #1114), srow=4. Each column retains
        // the full prefix through m1/16/80/128/256/1024/2048/2752/4096.
        let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE).capacities(4096)?;
        for (width, k4, policy, expected) in [
            (512, true, Policy::Exact,
                [1_680_636, 22_303_140, 32_541_932, 37_267_636, 74_527_868, 199_372_980, 266_522_236, 312_733_252, 400_820_748]),
            (512, true, Policy::Int8,
                [1_680_636, 22_303_140, 32_541_932, 37_267_636, 44_708_548, 62_798_132, 92_467_508, 126_809_652, 182_750_260]),
            (256, true, Policy::Exact,
                [1_406_204, 17_912_228, 29_199_596, 34_908_340, 67_187_836, 186_790_068, 274_910_844, 335_539_780, 451_152_396]),
            (256, true, Policy::Int8,
                [1_406_204, 17_912_228, 29_199_596, 34_908_340, 42_316_484, 84_949_300, 148_042_036, 202_479_156, 296_782_900]),
            (512, false, Policy::Exact,
                [1_680_636, 22_303_140, 32_541_932, 37_267_636, 74_527_868, 199_372_980, 266_522_236, 312_733_252, 400_820_748]),
            (512, false, Policy::Int8,
                [1_680_636, 22_303_140, 32_541_932, 37_267_636, 40_547_012, 58_603_828, 92_467_508, 126_809_652, 182_750_260]),
            (256, false, Policy::Exact,
                [1_406_204, 17_912_228, 29_199_596, 34_908_340, 67_187_836, 186_790_068, 274_910_844, 312_471_108, 384_043_532]),
            (256, false, Policy::Int8,
                [1_406_204, 17_912_228, 29_199_596, 34_908_340, 38_154_948, 54_540_596, 86_176_052, 118_986_292, 172_002_356]),
        ] {
            let mut retained = Vec::new();
            for (&cap, bytes) in caps.iter().zip(expected) {
                retained.push(rtx_capacity_manifest(width, k4, cap, policy));
                assert_eq!(exl3_workspace_bytes(&retained, false, Exl3Epilogue::Sum)?, bytes,
                    "width={width} k4={k4} {policy} m{cap}");
            }
        }
        // #1114: Q-pair A16 prefill aliases rotation_up onto rotation_gate at in-tile capacities
        // (width=512 from m2048; width=256 from m2752), while [4, q4k6] only does so at width=512.
        for (width, k4, cap, aliased) in [
            (512, false, 1024, false), (512, false, 2048, true), (512, false, 2752, true), (512, false, 4096, true),
            (256, false, 1024, false), (256, false, 2048, false), (256, false, 2752, true), (256, false, 4096, true),
            (256, true, 2048, false), (256, true, 2752, false), (256, true, 4096, false),
        ] {
            let m = rtx_capacity_manifest(width, k4, cap, Policy::Exact);
            assert_eq!(m["buffers"]["rotation_up"]["allocation"] == "rotation_gate", aliased,
                "width={width} k4={k4} m{cap}");
        }
        Ok(())
    }

    /// #1053 (g): offline slot pricing equals the exporter's buffers. `fitq2_slot_buffers.json` records them from
    /// real Qwen4 slot packages (SparkInfer e140ae55, every RTX and Spark layout and path; class H has L's).
    #[test]
    fn slot_programs_price_offline_as_exported_on_both_chips() -> Result<()> {
        let recorded: Value = serde_json::from_str(include_str!("fitq2_slot_buffers.json"))?;
        let names: Vec<String> = serde_json::from_value(recorded["buffers"].clone())?;
        let rows = recorded["programs"].as_array().context("programs")?;
        assert_eq!(rows.len(), 82);
        for row in rows {
            let n = |key: &str| row[key].as_u64().map(|n| n as usize).with_context(|| format!("{key}"));
            let spark = row["compute"] == serde_json::json!([12, 1]);
            let offline = offline_capacity_manifest(OfflineRecipe::Slots { spark }, n("width")?, n("experts")?,
                n("capacity")? as u32, row["path"] == "a8_prefill");
            let bytes: Vec<u64> = names.iter().map(|name| offline["buffers"][name]["bytes"].as_u64().unwrap()).collect();
            assert_eq!(offline["buffers"].as_object().unwrap().len(), names.len());
            assert_eq!(serde_json::json!(bytes), row["bytes"], "{row}");
            // The aliases decide what is allocated.
            let shared: Vec<&String> = names.iter().filter(|name| offline["buffers"][*name]["allocation"] != **name).collect();
            assert_eq!(serde_json::json!(shared), row["aliased"], "{row}");
            assert_eq!(offline["fitq2_slots"], true);
        }
        Ok(())
    }

    /// #1377: the plan prices the Sparks' INT8 decode programs, which have the buffers of the 16-bit ones, as SM121
    /// exports have them: pairs on 1 and 2 Sparks (SparkInfer bf3347ba, 64483e64) and class L on 2 (12dfcc9d).
    #[test]
    fn spark_int8_decode_prices_offline_as_exported() -> Result<()> {
        let recorded: Value = serde_json::from_str(include_str!("fitq2_slot_buffers.json"))?;
        let names: Vec<String> = serde_json::from_value(recorded["buffers"].clone())?;
        let rows = recorded["spark_int8_decode"].as_array().context("programs")?;
        assert_eq!(rows.len(), 9);
        let programs = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: false };
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let cfg = Qwen4Config::read(dir.path())?;
        for row in rows {
            let n = |key: &str| row[key].as_u64().map(|n| n as usize).with_context(|| key.to_string());
            let (width, experts, cap) = (n("width")?, n("experts")?, n("capacity")? as u32);
            let (routed, recipe) = if row["routed"] == "pair" {
                (Fitq2RoutedPrograms::Paired(QWEN4_FITQ2_3BPW_PAIR), OfflineRecipe::SparkPair)
            } else {
                (Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::L, c6_decode: false }), OfflineRecipe::Slots { spark: true })
            };
            let part = Qwen4Fitq2Topology::new(1, 512 / width, 0, 40, 2752, 3, 64, MountMode::DirectMount)?.spark_partition(&cfg, 0)?;
            assert_eq!((part.width, part.expert_count), (width, experts));
            let offline = spark_program_manifests(routed, &part, &[cap], programs)?;
            let [offline] = offline.as_slice() else { bail!("one manifest per capacity") };
            let bytes: Vec<u64> = names.iter().map(|name| offline["buffers"][name]["bytes"].as_u64().unwrap()).collect();
            assert_eq!(offline["buffers"].as_object().unwrap().len(), names.len());
            assert_eq!(serde_json::json!(bytes), row["bytes"], "{row}");
            // Which buffer shares whose memory.
            let shared: BTreeMap<&String, &Value> = names.iter().map(|name| (name, &offline["buffers"][name]["allocation"]))
                .filter(|(name, allocation)| **allocation != **name).collect();
            assert_eq!(serde_json::json!(shared), row["aliased"], "{row}");
            // The INT8 prefill recipe would charge less than the program allocates.
            let layout = |manifest: &Value| Exl3WorkspaceLayout::from_manifests(std::slice::from_ref(manifest), false, Exl3Epilogue::Sum)?.bytes();
            let prefill = offline_capacity_manifest(recipe, width, experts, cap, true);
            println!("{} width {width} m{cap}: {} bytes, INT8 prefill recipe {}", row["routed"], layout(offline)?, layout(&prefill)?);
            assert!(layout(&prefill)? < layout(offline)?, "{row}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires SM120 package_exl3_aot exports for both Q and K4"]
    fn fitq2_rtx_offline_matches_exported_owners_and_aliases() -> Result<()> {
        let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE).capacities(4096)?;
        for (k4, var) in [(false, "QWEN4_FITQ2_Q_PACKAGE"), (true, "QWEN4_FITQ2_K4_PACKAGE")] {
            let root = PathBuf::from(std::env::var(var)?);
            for tp in [1, 2] {
                let dir = root.join(format!("rtx-tp{tp}"));
                for policy in [Policy::Exact, Policy::Int8] {
                    let installed = load_installed_manifests(&dir, &caps, policy)?;
                    let mut offline = Vec::new();
                    for (i, &cap) in caps.iter().enumerate() {
                        offline.push(rtx_capacity_manifest(512 / tp, k4, cap, policy));
                        let layout = |m: &[Value]| Exl3WorkspaceLayout::from_manifests(m, false, Exl3Epilogue::Sum);
                        let actual = layout(&offline)?;
                        assert_eq!(actual, layout(&installed[..=i])?, "{var} TP{tp} {policy} m{cap}");
                        println!("{var} TP{tp} {policy} m{cap} {} bytes, delta 0", actual.bytes()?);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_rtx_offline_charges_fp32_sum_and_live_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        for (ranks, rows, request) in [
            (1, 64, Request::Exact), (1, 2048, Request::Exact), (2, 4096, Request::Auto),
        ] {
            let topo = Qwen4Fitq2Topology::new(ranks, 0, 40, 40, rows, 1, 64, MountMode::DirectMount)?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog, &topo, None, request, None, SparkReplyFormat::Bf16,
            )?;
            let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE).capacities(rows)?;
            for rank in &table.rtx_ranks {
                let workspace = rank.routed_workspace.context("missing offline RTX workspace")?;
                let manifests: Vec<_> = caps.iter().map(|&cap|
                    rtx_capacity_manifest(rank.partition.width, false, cap, workspace.policy.prefill)
                ).collect();
                let scratch = exl3_workspace_bytes(&manifests, false, Exl3Epilogue::Sum)?;
                assert_eq!(workspace.requests, [usize::try_from(scratch)?, rows * catalog.geometry.hidden * 4]);
            }
        }
        Ok(())
    }

    #[test]
    fn half_step_core_preserves_slot_routing_and_requires_its_own_program() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75};
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

        let bank = tempfile::tempdir()?;
        let manifest = install_fitq2_slot_program_bank(bank.path(), SlotClass::L, ExpertTileOrder::InputMajor)?;
        let topo = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let codes = [FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        let price = |core_code: &'static str, marker, tile: usize| -> Result<Qwen4Fitq2MemoryTable> {
            let dir = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ2);
            spec.core_code = core_code;
            spec.layer_routed_codes.insert(0, codes.to_vec());
            spec.down_code_shift = 1;
            write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            assert_eq!(catalog.core_codes_present, BTreeSet::from([marker]));
            assert_eq!(catalog.routed_codes_present, BTreeSet::from(codes));
            assert_eq!(catalog.routed, Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::L, c6_decode: true }));
            let table = Qwen4Fitq2MemoryTable::build(&catalog, &topo, None, Request::Auto,
                Some(&manifest), SparkReplyFormat::Bf16)?;
            assert_eq!(table.routed.abi(), Fitq2RoutedAbi::Slots);
            let rank = &table.rtx_ranks[0];
            assert_eq!(catalog.layer_tiers(0, &rank.partition)?, codes);
            assert_eq!(catalog.layer_tiers(1, &rank.partition)?, [FITQ_FQ2]);
            assert_eq!(rank.core.format, format!("fitq2-{core_code}"));
            let expected = catalog.core_projections.values().map(|projection| {
                let [n, k] = projection.shape;
                n / 16 * (k / 16) * tile + 4 * n + 2 * (n + k)
            }).sum::<usize>();
            assert_eq!(rank.core.weight_arena.payload_bytes(), expected);
            let verification = verify_program_bank(&catalog, &topo, &manifest, Request::Auto,
                SparkReplyFormat::Bf16, &[188]);
            if core_code == "fq6" {
                verification?;
            } else {
                let err = verification.unwrap_err();
                assert!(err.to_string().contains("dense core program verification"), "{err:#}");
            }
            Ok(table)
        };
        let baseline = price("fq6", FITQ_Q4K6, 192)?;
        let half = price("fq4p5", FITQ_Q3K4P5, 144)?;
        assert_eq!(half.package_name, baseline.package_name);
        assert_eq!(half.rtx_ranks[0].routed_arena, baseline.rtx_ranks[0].routed_arena);
        Ok(())
    }

    /// `EXL3_DECODE=int8` (#1057): the plan charges one more scratch owner per decode slot and nothing else changes;
    /// a package without the programs, an unsupported code and a Spark are refused; and an exact launch reads
    /// nothing of the programs a package may carry.
    #[test]
    fn int8_decode_charges_its_programs_and_refuses_what_has_none() -> Result<()> {
        use fitq_decode::Decode;
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let catalog = Qwen4Fitq2Catalog::open(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(bank_dir.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?;
        let build = |topology: &Qwen4Fitq2Topology, manifest: Option<&Path>| Qwen4Fitq2MemoryTable::build(&catalog, topology,
            None, Request::Auto, manifest, SparkReplyFormat::Bf16);
        let verify = |topology: &Qwen4Fitq2Topology| verify_program_bank(&catalog, topology, &manifest, Request::Auto,
            SparkReplyFormat::Bf16, &vec![188; topology.rtx_ranks]);
        let topology = |rtx| Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount);
        let request = |text: &str| text.parse::<fitq_decode::Request>().map(|asked| asked.with_auto(Policy::Exact))
            .map_err(anyhow::Error::msg);
        let plain = [1, 2].map(|rtx| topology(rtx).and_then(|t| Ok((verify(&t)?, build(&t, Some(&manifest))?))).unwrap());
        for (part, named) in [("core:int8", "no int8 decode program for"), ("rtx:int8", "m1-a8-decode"),
            ("int8", "no int8 decode program for")] {
            let asked = topology(1)?.with_decode(&catalog, request(part)?)?;
            let error = format!("{:#}", verify(&asked).unwrap_err());
            assert!(error.contains(named) && error.contains("EXL3_DECODE=exact"), "{part}: {error}");
        }
        add_int8_decode_programs(&manifest, QWEN4_FITQ2_3BPW_PAIR)?;
        for (rtx, (bank, table)) in [1usize, 2].into_iter().zip(&plain) {
            let exact = topology(rtx)?.with_decode(&catalog, Decode::EXACT)?;
            assert_eq!(exact, topology(rtx)?);
            assert_eq!((&verify(&exact)?, &build(&exact, Some(&manifest))?), (bank, table), "an exact launch");
            let int8 = topology(rtx)?.with_decode(&catalog, request("int8")?)?;
            let (verified, priced) = (verify(&int8)?, build(&int8, Some(&manifest))?);
            let added = verified.dense_core_programs.iter().filter(|p| !bank.dense_core_programs.contains(p)).collect::<Vec<_>>();
            let stacked = ["trellis_input_qkv_index_a8_decode", "trellis_qkv_index_a8_decode", "trellis_output_qkv_index",
                "trellis_shared_gate_up_a8_decode", "trellis_output_shared_gate_up", "qwen4moe_shared_act_joined"]
                .map(|name| format!("dense_trellis_k6_{name}"));
            assert!(stacked.iter().all(|name| added.contains(&name)), "{added:?}");
            let added = added.into_iter().filter(|p| !stacked.contains(p)).collect::<Vec<_>>();
            assert!(!added.is_empty() && added.iter().all(|p| p.ends_with("_a8_decode")), "{added:?}");
            assert!(!added.iter().any(|p| p.contains("lm_head")), "the head decodes at 16 bits");
            let widths = verified.core_charges.ranks.iter().flat_map(|rank| &rank.body).map(|w| w.shape()[1])
                .collect::<BTreeSet<_>>();
            assert_eq!(added.iter().filter(|p| p.contains("trellis_input_")).count(), widths.len(),
                "one input step per input width: {added:?}");
            for (rank, (int8, exact)) in verified.core_charges.ranks.iter().zip(&bank.core_charges.ranks).enumerate() {
                assert_eq!((&int8.projections[1], &int8.stages, &int8.target_head),
                    (&exact.projections[1], &exact.stages, &exact.target_head));
                let widest = int8.body.iter().map(|w| cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64,
                    w.shape()[1], w.shape()[0]).unwrap()).max().unwrap();
                assert_eq!(int8.a8_stacks.iter().map(|s| s.widths().to_vec()).collect::<Vec<_>>(),
                    [vec![512, 512], vec![8192, 512, 512, 640]], "rank {rank}");
                assert!(exact.a8_stacks.is_empty());
                // q, k, v and index_qk side by side are the widest INT8 launch of K2048.
                let widest = widest.max(cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, 2048, 9856).unwrap());
                let mut expected = exact.projections[0].chain().unwrap().clone();
                expected.extents.insert("a8", widest);
                let accumulator = expected.extents.insert("accumulator", 64 * 9856 * 4).unwrap();
                assert_eq!(int8.projections[0].chain().unwrap(), &expected, "rank {rank}");
                let sum = |layout: &super::super::core_admission::CoreRankLayout| layout.requests().unwrap().iter()
                    .map(|(_, bytes)| bytes).sum::<u64>();
                assert_eq!(sum(int8), sum(exact) + (widest + 64 * 9856 * 4 - accumulator) as u64, "rank {rank}");
            }
            for (int8, exact) in priced.rtx_ranks.iter().zip(&table.rtx_ranks) {
                let (int8_ws, exact_ws) = (int8.routed_workspace.unwrap(), exact.routed_workspace.unwrap());
                // The replies' plane is the same; the scratch is shared with the prefill programs and holds fewer
                // capacities' owners, as m80 and m128 are not loaded.
                assert_eq!(int8_ws.requests[1], exact_ws.requests[1]);
                assert!(int8_ws.requests[0] <= exact_ws.requests[0], "{int8_ws:?} against {exact_ws:?}");
                assert_eq!((int8_ws.policy.decode, int8_ws.policy.prefill), (Policy::Int8, exact_ws.policy.prefill));
            }
            // One part alone changes only its own programs.
            let core = topology(rtx)?.with_decode(&catalog, request("core:int8")?)?;
            assert_eq!(build(&core, Some(&manifest))?.rtx_ranks[0].routed_workspace, table.rtx_ranks[0].routed_workspace);
            let routed = topology(rtx)?.with_decode(&catalog, request("rtx:int8")?)?;
            assert_eq!(verify(&routed)?.core_charges, bank.core_charges);
        }
        let int8 = topology(1)?.with_decode(&catalog, request("int8")?)?;
        assert!(build(&int8, None).unwrap_err().to_string().contains("needs an installed routed package"));
        // Prefill units of 128 rows run m256 beside INT8 decode, and prefill in INT8 when the package can.
        for (rows, exact_prefill, prefill) in [(128, Policy::Exact, Policy::Int8), (64, Policy::Exact, Policy::Exact)] {
            let units = |text| Qwen4Fitq2Topology::new(1, 0, 40, 40, rows, 1, 64, MountMode::DirectMount)?
                .with_decode(&catalog, request(text)?);
            let policy = |topology: &Qwen4Fitq2Topology| -> Result<Policy> {
                let resolved = verify(topology)?.resolved_prefill.rtx_routed;
                assert_eq!(build(topology, Some(&manifest))?.rtx_ranks[0].routed_workspace.unwrap().policy,
                    topology.routed_programs(catalog.routed, resolved), "plan and bank agree at {rows} rows");
                Ok(resolved)
            };
            assert_eq!((policy(&units("exact")?)?, policy(&units("int8")?)?), (exact_prefill, prefill), "{rows} rows");
        }
        let narrow = Qwen4Fitq2Topology::new(1, 0, 40, 40, 128, 1, 64, MountMode::DirectMount)?
            .with_decode(&catalog, request("int8")?)?;
        let wide = package_root_beside(&manifest, &catalog.package_name())?.join("rtx-tp1/m256");
        fs::rename(&wide, wide.with_extension("away"))?;
        assert!(format!("{:#}", verify(&narrow).unwrap_err()).contains("m256"), "the bank check covers the program it runs");
        fs::rename(wide.with_extension("away"), &wide)?;
        // The m64 program is one of the three the ladder needs.
        let package = package_root_beside(&manifest, &catalog.package_name())?.join("rtx-tp1");
        for (dir, key, value) in [("m64-a8-decode", "a8_decode", Value::Null), ("m16-a8-decode", "activations", serde_json::json!("a16")),
            ("m1-a8-decode", "bits", serde_json::json!(QWEN4_FITQ2_4BPW_PAIR))] {
            let path = package.join(dir).join("v41_exl3.json");
            let original = fs::read(&path)?;
            let mut broken: Value = serde_json::from_slice(&original)?;
            if value.is_null() { broken.as_object_mut().unwrap().remove(key); } else { broken[key] = value; }
            fs::write(&path, serde_json::to_vec(&broken)?)?;
            assert!(verify(&int8).is_err(), "{dir} {key}");
            fs::write(&path, original)?;
        }
        // The memory table reads the files itself: a file of another capacity is never priced under a name.
        for (dir, other) in [("m16-a8-decode", "m1-a8-decode"), ("m1024", "m256")] {
            let path = package.join(dir).join("v41_exl3.json");
            let original = fs::read(&path)?;
            fs::copy(package.join(other).join("v41_exl3.json"), &path)?;
            let table = Qwen4Fitq2MemoryTable::build(&catalog, &int8, None, Request::Exact, Some(&manifest), SparkReplyFormat::Bf16);
            let error = format!("{:#}", table.expect_err(dir));
            assert!(error.contains(dir) && error.contains("capacity"), "{error}");
            fs::write(&path, original)?;
        }
        verify(&int8)?;
        let partial = |part: &str, name: &str| -> Result<()> {
            let err = resolve_decode(&catalog, &topology(1)?, &manifest, part.parse().map_err(anyhow::Error::msg)?,
                Request::Auto, SparkReplyFormat::Bf16, &[188], None).unwrap_err();
            let message = format!("{err:#}");
            assert!(message.contains("only some of the INT8 decode programs") && message.contains(name), "{message}");
            Ok(())
        };
        let original = fs::read(&manifest)?;
        for name in ["no int8 decode program for", "N[512, 512]", super::super::core_admission::A8_JOINED_ACT] {
            let mut broken: Value = serde_json::from_slice(&original)?;
            let dense = &mut broken["families"]["dense_trellis_k6"];
            match name {
                "no int8 decode program for" => {
                    let matrix = dense["row_policies"].as_array_mut().unwrap().iter_mut()
                        .find(|row| row["a8_decode_program"].is_string()).unwrap();
                    matrix.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode"));
                }
                "N[512, 512]" => dense["a8_decode_stacks"].as_array_mut().unwrap()
                    .retain(|stack| stack["stack"] != "shared_gate_up"),
                _ => broken["programs"].as_array_mut().unwrap().retain(|p| p["name"] != name),
            }
            fs::write(&manifest, serde_json::to_vec(&broken)?)?;
            partial("core:auto", name)?;
            fs::write(&manifest, &original)?;
        }
        fs::remove_dir_all(package.join("m64-a8-decode"))?;
        partial("rtx:auto", "m64-a8-decode")?;
        // Experts on Sparks alone need nothing of the cards' routed programs.
        let sparks = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        verify(&sparks.with_decode(&catalog, request("int8")?)?)?;
        Ok(())
    }

    /// INT8 decode of experts on Sparks (#1377). A Spark that lacks one of its programs is refused by name, whatever
    /// the cards have. Without the Sparks' layouts the plan charges what the installed ones record, and an exact launch
    /// reads nothing of the INT8 programs.
    #[test]
    fn spark_int8_decode_checks_and_prices_every_rank() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let catalog = Qwen4Fitq2Catalog::open(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(bank_dir.path(), QWEN4_FITQ2_3BPW_PAIR, true, true, 1, true)?;
        let package = package_root_beside(&manifest, &catalog.package_name())?;
        let topology = |sparks, onboard| Qwen4Fitq2Topology::new(1, sparks, onboard, 40, 2752, 3, 64, MountMode::DirectMount);
        let resolve = |topology: &Qwen4Fitq2Topology, asked: &str| resolve_decode(&catalog, topology, &manifest,
            asked.parse().map_err(anyhow::Error::msg)?, Request::Auto, SparkReplyFormat::Bf16, &[188], None);
        let price = |topology: &Qwen4Fitq2Topology| Ok::<_, anyhow::Error>(Qwen4Fitq2MemoryTable::build(&catalog, topology, None,
            Request::Auto, Some(&manifest), SparkReplyFormat::Bf16)?.spark_ranks);
        let exact = [1, 2, 4, 8].map(|sparks| topology(sparks, 0).and_then(|t| Ok((resolve(&t, "exact")?.1, price(&t)?))).unwrap());
        // No INT8 decode program anywhere: `auto` runs 16 bits and says what is missing.
        let (decode, _, why) = resolve(&topology(2, 0)?, "auto")?;
        assert_eq!(decode.decode, fitq_decode::Decode::EXACT);
        assert!(why.is_some_and(|why| why.contains("tp2-rank1") && why.contains("m64-a8-decode")));

        add_int8_decode_programs(&manifest, QWEN4_FITQ2_3BPW_PAIR)?;
        for (sparks, (bank, ranks)) in [1, 2, 4, 8].into_iter().zip(&exact) {
            for onboard in [0, 10] {
                let (int8, _, why) = resolve(&topology(sparks, onboard)?, "auto")?;
                assert_eq!((int8.decode, why), (fitq_decode::Decode::INT8, None), "{sparks} Sparks, {onboard} layers on the card");
            }
            let same = resolve(&topology(sparks, 0)?, "exact")?;
            assert_eq!((&same.1, &price(&same.0)?), (bank, ranks), "{sparks} Sparks at 16 bits");
            let (int8, _, _) = resolve(&topology(sparks, 0)?, "int8")?;
            let priced = price(&int8)?;
            for (int8, exact) in priced.iter().zip(ranks) {
                assert_eq!(int8.weight_arena, exact.weight_arena);
                assert_ne!(int8.owners[0].scratch_bytes, exact.owners[0].scratch_bytes, "m64 replaces m80");
            }
            // One rank without one program.
            let export = package.join(format!("tp{sparks}-rank{}/m16-a8-decode", sparks - 1));
            fs::rename(&export, export.with_extension("away"))?;
            for asked in ["auto", "int8", "rtx:int8"] {
                let error = format!("{:#}", resolve(&topology(sparks, 0)?, asked).err().context("partial build started")?);
                assert!(error.contains("only some of the INT8 decode programs")
                    && error.contains(&format!("tp{sparks}-rank{}/m16-a8-decode", sparks - 1)), "{asked}: {error}");
            }
            resolve(&topology(sparks, 0)?, "core:int8")?;
            assert_eq!(resolve(&topology(sparks, 0)?, "exact")?.0.decode, fitq_decode::Decode::EXACT);
            fs::rename(export.with_extension("away"), &export)?;
            // A coordinator's build has no Spark layouts.
            for rank in 0..sparks { fs::remove_dir_all(package.join(format!("tp{sparks}-rank{rank}")))?; }
            let (remote, bank, _) = resolve(&topology(sparks, 0)?, "auto")?;
            assert!(!bank.spark_bank_verified_locally && remote.decode == fitq_decode::Decode::INT8);
            // The fixture's buffer sizes are no real export's; `spark_int8_decode_census_..` counts those.
            let offline = price(&remote)?;
            assert_eq!(offline.len(), sparks);
            for (offline, installed) in offline.iter().zip(&priced) {
                assert_eq!(offline.owners[0].label, "decode");
                assert_eq!(offline.owners[0].capacity, installed.owners[0].capacity);
                assert_eq!(offline.owners[0].io_bytes, installed.owners[0].io_bytes);
            }
        }
        Ok(())
    }

    /// The dense INT8 kernel quantizes activations per (row, K128) like the routed ones, so `a8_block_size` covers both
    /// parts, for decode as for prefill. A checkpoint that declares nothing has the default of 128.
    #[test]
    fn int8_decode_of_either_part_needs_activation_blocks_of_128() -> Result<()> {
        for (declared, admitted) in [(None, true), (Some(Some(128)), true), (Some(None), false), (Some(Some(64)), false)] {
            let dir = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
            spec.a8_block_size = declared;
            write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
            let catalog = Qwen4Fitq2Catalog::open(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
            for part in ["core:int8", "rtx:int8", "int8"] {
                let asked = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?
                    .with_decode(&catalog, part.parse::<fitq_decode::Request>().map_err(anyhow::Error::msg)?
                        .with_auto(Policy::Exact));
                assert_eq!(asked.is_ok(), admitted, "{part} with a8_block_size {declared:?}");
                if let Err(error) = asked { assert!(format!("{error:#}").contains("a8_block_size=128"), "{error:#}"); }
            }
        }
        Ok(())
    }

    /// Planner and engine both ask here, so a checkpoint whose stacked matrices have different signs is refused before
    /// anything is priced; without an INT8 core it is as good as any other.
    #[test]
    fn int8_core_decode_refuses_a_stack_with_two_sign_records() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let mut catalog = Qwen4Fitq2Catalog::open(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let ask = |catalog: &Qwen4Fitq2Catalog, part: &str| Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?
            .with_decode(catalog, part.parse::<fitq_decode::Request>().map_err(anyhow::Error::msg)?.with_auto(Policy::Exact));
        for part in ["core:int8", "int8"] { ask(&catalog, part)?; }
        let up = catalog.core_projections.values_mut().find(|p| p.stem.ends_with("layers.5.mlp.shared_expert.up_proj"))
            .context("no shared up_proj")?;
        up.sign_in = "signs.other.2048".into();
        for part in ["core:int8", "int8"] {
            let error = format!("{:#}", ask(&catalog, part).unwrap_err());
            assert!(error.contains("layers.5.mlp.shared_expert.up_proj (signs.other.2048)") && error.contains("EXL3_DECODE=exact"), "{error}");
        }
        for part in ["rtx:int8", "exact"] { ask(&catalog, part)?; }
        // In another code than its gate it runs a launch of its own, with its own signs.
        let up = catalog.core_projections.values_mut().find(|p| p.sign_in == "signs.other.2048").context("no shared up_proj")?;
        up.marker = 8;
        for part in ["core:int8", "int8"] { ask(&catalog, part)?; }
        Ok(())
    }

    fn check_half_step_core_banks(fq6_bank: &Path) -> Result<()> {
        for (code, marker, tile) in [
            ("fq4p5", FITQ_Q3K4P5, 144usize),
            ("fq5", FITQ_Q3K5, 160),
            ("fq5p5", FITQ_Q3K5P5, 176),
        ] {
            let dir = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
            spec.core_code = code;
            write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            assert_eq!(catalog.core_codes_present, BTreeSet::from([marker]));
            let bank = install_fitq2_program_bank_for_core(
                &dir.path().join("programs"), QWEN4_FITQ2_3BPW_PAIR, code, true, false, 1, true,
            )?;
            for projection in catalog.core_projections.values() {
                let [n, k] = projection.shape;
                let tiles = n / 16 * (k / 16) * tile;
                assert_eq!(projection.resident_bytes()?, tiles + 4 * n + 2 * (n + k));
            }
            for rtx in [1, 2] {
                let topo = Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
                let memory = Qwen4Fitq2CoreMemory::compute(&catalog, &topo, &topo.layer_owners(None)?)?;
                assert_eq!(memory.ranks.len(), rtx);
                assert!(memory.ranks.iter().all(|rank| rank.format == format!("fitq2-{code}")));
                let (all, by_rank) = Qwen4Fitq2StagingPlan::dense_by_owner(&view, &catalog, &topo, None)?;
                assert_eq!(by_rank.len(), rtx);
                assert_eq!(all.len(), by_rank.iter().map(Vec::len).sum::<usize>());
                assert!(all.iter().all(|p| p.marker as usize == marker));
                for (request, expected) in [(Request::Exact, Policy::Exact), (Request::Auto, Policy::Int8)] {
                    let verified = verify_program_bank(&catalog, &topo, &bank, request,
                        SparkReplyFormat::Bf16, &vec![188; rtx])?;
                    assert_eq!(verified.resolved_prefill.core, expected);
                }
                let err = verify_program_bank(&catalog, &topo, fq6_bank, Request::Auto,
                    SparkReplyFormat::Bf16, &vec![188; rtx]).unwrap_err();
                assert!(err.to_string().contains("dense core program verification"), "{err:#}");
            }
        }
        Ok(())
    }

    #[test]
    fn spark_1_2_4_8_and_rtx_1_2_memory_table_zero_other_and_uneven_refusal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            true,
            1,
            true,
        )?;

        // Uneven Spark worlds (3, 5, 6, 7) and > 8 fail closed.
        for bad_sparks in [3usize, 5, 6, 7, 9] {
            assert!(
                Qwen4Fitq2Topology::new(1, bad_sparks, 0, 40, 2752, 1, 64, MountMode::DirectMount).is_err(),
                "sparks={bad_sparks} must fail closed"
            );
        }

        // 1, 2 RTX local (0 Sparks).
        for rtx in [1usize, 2] {
            let topo = Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 2048, 1, 64, MountMode::DirectMount)?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            assert_eq!(table.rtx_ranks.len(), rtx);
            assert!(table.spark_ranks.is_empty());
            assert_eq!(table.resolved_prefill.core, Policy::Int8);
            assert_eq!(table.resolved_prefill.rtx_routed, Policy::Int8);
            assert_eq!(table.resolved_prefill.spark_routed, None);
            assert!(table.core.stored_sign_bytes < table.core.staged_input_sign_bytes);
            for r in &table.rtx_ranks {
                assert_eq!(r.other_bytes(), 0);
                assert!(r.routed_arena.is_some());
                assert!(r.weight_and_workspace_lower_bound_bytes() > 0);
            }
            let verified = verify_program_bank(
                &catalog,
                &topo,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &vec![188; rtx],
            )?;
            assert_eq!(verified.rtx_layouts, vec![format!("rtx-tp{rtx}")]);
            assert!(verified.spark_layouts.is_empty());
            assert_eq!(verified.compact_stage_programs.len(), 7);
            assert!(!verified.dense_core_programs.is_empty());
        }

        // 1, 2, 4, 8 Sparks (verifying 8 Sparks = EP2 x TP4 halves per-rank arena vs 4 Sparks!).
        let mut spark_arena_by_world = BTreeMap::new();
        for sparks in [1usize, 2, 4, 8] {
            let topo = Qwen4Fitq2Topology::new(1, sparks, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            assert_eq!(table.spark_ranks.len(), sparks);
            // #1194: gated native Q-pairs (including fq2p5+fq3p5) auto-select Spark INT8 when shipped.
            assert_eq!(table.resolved_prefill.spark_routed, Some(Policy::Int8));
            let expected_width = if sparks == 8 { 128 } else { 512 / sparks };
            let expected_experts = if sparks == 8 { 128 } else { 256 };
            for (rank, s) in table.spark_ranks.iter().enumerate() {
                assert_eq!(s.partition.rank, rank);
                assert_eq!(s.partition.width, expected_width);
                assert_eq!(s.partition.expert_count, expected_experts);
                assert_eq!(s.partition.layout_name, format!("tp{sparks}-rank{rank}"));
                assert_eq!(s.other_bytes(), 0);
                assert!(s.driver_page_table_bytes > 0);
                assert!(s.serving_bytes() > s.weight_arena.bytes() as u64);
            }
            spark_arena_by_world.insert(sparks, table.spark_ranks[0].weight_arena.bytes());

            let verified = verify_program_bank(
                &catalog,
                &topo,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188],
            )?;
            assert_eq!(verified.spark_layouts.len(), sparks);
            assert_eq!(verified.resolved_prefill.spark_routed, Some(Policy::Int8));
            let exact_verified = verify_program_bank(
                &catalog,
                &topo,
                &manifest,
                Request::Exact,
                SparkReplyFormat::Bf16,
                &[188],
            )?;
            assert_eq!(exact_verified.resolved_prefill.spark_routed, Some(Policy::Exact));
            table.check_weight_and_workspace_lower_bound_budgets(&[96 << 30], &vec![128 << 30; sparks])?;
        }

        // Strict monotonic arena reduction across 1 -> 2 -> 4 -> 8 Sparks (8 Sparks ~ half of 4 Sparks!).
        assert!(spark_arena_by_world[&1] > spark_arena_by_world[&2]);
        assert!(spark_arena_by_world[&2] > spark_arena_by_world[&4]);
        assert!(spark_arena_by_world[&4] > spark_arena_by_world[&8]);
        let ratio_4_to_8 = spark_arena_by_world[&4] as f64 / spark_arena_by_world[&8] as f64;
        assert!((1.9..=2.1).contains(&ratio_4_to_8), "expected ~2x reduction 4->8 Sparks, got {ratio_4_to_8:.3}");

        // Use the same verified fq6 bank with identical routed experts.
        check_half_step_core_banks(&manifest)
    }

    #[test]
    fn fused_gate_up_a8_block_size_core_view_and_31367_policy_contracts() -> Result<()> {
        // 1. Fused gate_up_proj produces identical catalog & arena bytes to separate gate/up.
        let sep_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(sep_dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR))?;
        let sep_cat = Qwen4Fitq2Catalog::open(&CheckpointView::select(sep_dir.path(), CoreView::Original)?)?;

        let fused_dir = tempfile::tempdir()?;
        let mut fused_spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR);
        fused_spec.fused_gate_up = true;
        write_qwen4_fitq2_snapshot(fused_dir.path(), &fused_spec)?;
        let fused_cat = Qwen4Fitq2Catalog::open(&CheckpointView::select(fused_dir.path(), CoreView::Original)?)?;
        assert_eq!(sep_cat.routed, fused_cat.routed);
        assert_eq!(sep_cat.routed_layers, fused_cat.routed_layers);

        // 2. Non-original CORE_VIEW refuses fail-closed (no MC views).
        for view_kind in [CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
            let err = CheckpointView::select(sep_dir.path(), view_kind).unwrap_err().to_string();
            assert!(err.contains("CORE_VIEW") || err.contains("FITQ"), "{view_kind:?}: {err}");
        }

        // 3. #1194: all gated native FITQ pairs (including 3 bpw, 4 bpw, flat 3.5) run Spark INT8
        //    on auto/int8 when Spark A8 is shipped, fall back to A16 on auto when unshipped, and
        //    refuse forced A8 when unshipped.
        let topo_sparks = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        assert_eq!(
            resolve_prefill_policy(&sep_cat, &topo_sparks, Request::Auto, true, true, SparkReplyFormat::Bf16)?
                .spark_routed,
            Some(Policy::Int8)
        );
        assert_eq!(
            resolve_prefill_policy(&sep_cat, &topo_sparks, Request::Int8, true, true, SparkReplyFormat::Bf16)?
                .spark_routed,
            Some(Policy::Int8)
        );
        assert_eq!(
            resolve_prefill_policy(&sep_cat, &topo_sparks, Request::Exact, true, true, SparkReplyFormat::Bf16)?
                .spark_routed,
            Some(Policy::Exact)
        );
        assert_eq!(
            resolve_prefill_policy(&sep_cat, &topo_sparks, Request::Auto, true, false, SparkReplyFormat::Bf16)?
                .spark_routed,
            Some(Policy::Exact)
        );
        assert!(
            resolve_prefill_policy(&sep_cat, &topo_sparks, Request::Int8, true, false, SparkReplyFormat::Bf16).is_err()
        );
        // Compressed Spark prefill replies refused for FITQ 2.0.
        assert!(
            resolve_prefill_policy(&sep_cat, &topo_sparks, Request::Auto, true, false, SparkReplyFormat::Fp8).is_err()
        );

        // 4. Legacy Q pair `fq2+fq3` preserves Spark A8 when shipped & a8_block_size permits,
        //    and refuses forced A8 when a8_block_size is null (WholeToken) or Block(64).
        let legacy_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(legacy_dir.path(), &Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]))?;
        let legacy_cat = Qwen4Fitq2Catalog::open(&CheckpointView::select(legacy_dir.path(), CoreView::Original)?)?;
        let legacy_auto = resolve_prefill_policy(&legacy_cat, &topo_sparks, Request::Auto, true, true, SparkReplyFormat::Bf16)?;
        assert_eq!(legacy_auto.spark_routed, Some(Policy::Int8));
        assert_eq!(legacy_auto.core, Policy::Int8);
        assert!(resolve_prefill_policy(&legacy_cat, &topo_sparks, Request::Int8, true, false, SparkReplyFormat::Bf16).is_err());

        for disallowed in [None, Some(64u64)] {
            let no_a8_dir = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]);
            spec.a8_block_size = Some(disallowed);
            write_qwen4_fitq2_snapshot(no_a8_dir.path(), &spec)?;
            let cat = Qwen4Fitq2Catalog::open(&CheckpointView::select(no_a8_dir.path(), CoreView::Original)?)?;
            let auto_pol = resolve_prefill_policy(&cat, &topo_sparks, Request::Auto, true, true, SparkReplyFormat::Bf16)?;
            assert_eq!(auto_pol.core, Policy::Exact);
            assert_eq!(auto_pol.spark_routed, Some(Policy::Exact));
            assert!(resolve_prefill_policy(&cat, &topo_sparks, Request::Int8, true, true, SparkReplyFormat::Bf16).is_err());
            assert!(
                resolve_prefill_policy(
                    &cat,
                    &topo_sparks,
                    "core:int8,rtx:exact".parse().unwrap(),
                    true,
                    true,
                    SparkReplyFormat::Bf16,
                )
                .is_err()
            );
        }

        // 5. 3+ routed codes bind the #1053 slot programs of the smallest class holding them. fq5 has every body
        //    but the INT8 decode's, and fq5p5's class has no Qwen4 packages, so it is refused by name.
        let three_dir = tempfile::tempdir()?;
        let mut three_spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        three_spec.routed_codes = vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5];
        write_qwen4_fitq2_snapshot(three_dir.path(), &three_spec)?;
        let three = Qwen4Fitq2Catalog::open(&CheckpointView::select(three_dir.path(), CoreView::Original)?)?;
        assert_eq!(three.routed, Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::H, c6_decode: false }));
        let fq5_dir = tempfile::tempdir()?;
        three_spec.routed_codes = vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K5];
        write_qwen4_fitq2_snapshot(fq5_dir.path(), &three_spec)?;
        let fq5 = Qwen4Fitq2Catalog::open(&CheckpointView::select(fq5_dir.path(), CoreView::Original)?)?;
        assert_eq!(fq5.routed, three.routed);
        let local = Qwen4Fitq2Topology::new(1, 0, 40, 40, 2752, 1, 64, MountMode::DirectMount)?;
        let int8 = fitq_decode::Decode { routed: Policy::Int8, ..fitq_decode::Decode::EXACT };
        local.clone().with_decode(&three, int8)?;
        let err = format!("{:#}", local.with_decode(&fq5, int8).unwrap_err());
        assert!(err.contains("no fq5 or fq5p5 form"), "{err}");
        let fq5p5_dir = tempfile::tempdir()?;
        three_spec.routed_codes = vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K5P5];
        write_qwen4_fitq2_snapshot(fq5p5_dir.path(), &three_spec)?;
        let err = format!("{:#}", Qwen4Fitq2Catalog::open(&CheckpointView::select(fq5p5_dir.path(), CoreView::Original)?)
            .unwrap_err());
        assert!(err.contains("slot class X (for fq5p5) has no qwen4_moe packages"), "{err}");
        Ok(())
    }

    #[test]
    fn verify_program_bank_fails_closed_on_missing_or_drifted_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5))?;
        let cat = Qwen4Fitq2Catalog::open(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        assert_eq!(cat.routed, Fitq2RoutedPrograms::Paired(QWEN4_FITQ2_FLAT_3P5_PAIR));

        let bank = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(bank.path(), QWEN4_FITQ2_FLAT_3P5_PAIR, true, false, 1, true)?;
        let topo8 = Qwen4Fitq2Topology::new(1, 8, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        verify_program_bank(&cat, &topo8, &manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])?;

        // Missing tp8-rank7 fails closed.
        let pkg_root = bank.path().join("exl3").join(cat.package_name());
        fs::remove_dir_all(pkg_root.join("tp8-rank7"))?;
        assert!(verify_program_bank(&cat, &topo8, &manifest, Request::Auto, SparkReplyFormat::Bf16, &[188]).is_err());

        // Wrong dense core fitq_abi=2 fails closed.
        let bad_abi = tempfile::tempdir()?;
        let bad_manifest = install_fitq2_program_bank(bad_abi.path(), QWEN4_FITQ2_FLAT_3P5_PAIR, true, false, 2, true)?;
        let topo1 = Qwen4Fitq2Topology::new(1, 1, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        assert!(verify_program_bank(&cat, &topo1, &bad_manifest, Request::Auto, SparkReplyFormat::Bf16, &[188]).is_err());

        // Missing compact-core stage program fails closed.
        let missing_stage = tempfile::tempdir()?;
        let ms_manifest = install_fitq2_program_bank(missing_stage.path(), QWEN4_FITQ2_FLAT_3P5_PAIR, true, false, 1, true)?;
        let mut doc: Value = serde_json::from_slice(&fs::read(&ms_manifest)?)?;
        doc["programs"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["name"] != "qwen4moe_shared_gate");
        fs::write(&ms_manifest, serde_json::to_vec(&doc)?)?;
        let err = verify_program_bank(&cat, &topo1, &ms_manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])
            .unwrap_err()
            .to_string();
        assert!(err.contains("qwen4moe_shared_gate"), "{err}");

        // Decode capacity stamped as A8 fails closed (violates batch-invariant decode A16).
        let bad_dec = tempfile::tempdir()?;
        let dec_manifest = install_fitq2_program_bank(bad_dec.path(), QWEN4_FITQ2_FLAT_3P5_PAIR, true, false, 1, true)?;
        let m64_path = bad_dec
            .path()
            .join("exl3")
            .join(cat.package_name())
            .join("tp1-rank0/m16/v41_exl3.json");
        let mut m64: Value = serde_json::from_slice(&fs::read(&m64_path)?)?;
        m64["activations"] = serde_json::json!("a8");
        fs::write(&m64_path, serde_json::to_vec(&m64)?)?;
        let err = verify_program_bank(&cat, &topo1, &dec_manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])
            .unwrap_err()
            .to_string();
        assert!(err.contains("never A8 prefill"), "{err}");

        // Natural-order native_input (missing geometry.k_order == "fitq2") fails closed.
        let bad_korder = tempfile::tempdir()?;
        let ko_manifest = install_fitq2_program_bank(bad_korder.path(), QWEN4_FITQ2_FLAT_3P5_PAIR, true, false, 1, true)?;
        let mut ko_doc: Value = serde_json::from_slice(&fs::read(&ko_manifest)?)?;
        for prog in ko_doc["programs"].as_array_mut().unwrap() {
            if prog["name"].as_str().is_some_and(|n| n.contains("trellis_input_")) {
                prog["geometry"].as_object_mut().unwrap().remove("k_order");
            }
        }
        fs::write(&ko_manifest, serde_json::to_vec(&ko_doc)?)?;
        let ko_err = format!(
            "{:#}",
            verify_program_bank(&cat, &topo1, &ko_manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])
                .unwrap_err()
        );
        assert!(ko_err.contains("k_order"), "{ko_err}");
        Ok(())
    }

    #[test]
    fn asymmetric_spark_a8_ranks_name_the_missing_program() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
        )?;
        let catalog =
            Qwen4Fitq2Catalog::open(&CheckpointView::select(snap_dir.path(), CoreView::Original)?)?;

        for (sparks, stripped_rank) in [(2usize, 0usize), (4usize, 3usize)] {
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                [FITQ_FQ2, FITQ_FQ3],
                true,
                true,
                1,
                true,
            )?;

            // Strip all `m*-a8` directories from `stripped_rank` only.
            let pkg_root = bank_dir.path().join("exl3").join(catalog.package_name());
            let rank_dir = pkg_root.join(format!("tp{sparks}-rank{stripped_rank}"));
            for entry in fs::read_dir(&rank_dir)? {
                let entry = entry?;
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.ends_with("-a8"))
                {
                    fs::remove_dir_all(entry.path())?;
                }
            }

            let topo =
                Qwen4Fitq2Topology::new(1, sparks, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;

            for request in [Request::Auto, Request::Int8, Request::Exact] {
                let verified = verify_program_bank(
                    &catalog, &topo, &manifest, request, SparkReplyFormat::Bf16, &[188],
                ).map(|v| v.resolved_prefill);
                let table = Qwen4Fitq2MemoryTable::build(
                    &catalog, &topo, None, request, Some(&manifest), SparkReplyFormat::Bf16,
                ).map(|t| t.resolved_prefill);
                for result in [verified, table] {
                    if request == Request::Exact {
                        assert_eq!(result?.spark_routed, Some(Policy::Exact));
                    } else {
                        let error = format!("{:#}", result.unwrap_err());
                        assert!(error.contains(&format!("tp{sparks}-rank{stripped_rank}/m"))
                            && error.contains("-a8/v41_exl3.json")
                            && error.contains("EXL3_PREFILL=exact"), "{error}");
                    }
                }
            }
        }
        Ok(())
    }

    /// Review #3727 Finding 4 & Review #3737 R1: RTX memory accounting includes `Kind::Exact`
    /// checkpoint tensors (asserted per rank across 1 and 2 RTX, not only in aggregate) and
    /// enforces the budget check explicitly as a weight-and-workspace lower-bound estimate
    /// (not full KV+serving admission).
    #[test]
    fn rtx_exact_checkpoint_tensors_charged_and_lower_bound_budget_enforced() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        // Pin real concrete byte totals instead of a tautological field-sum identity:
        // - `embed_tokens` (`1,017,118,720 B`) + final `hyper_connection_mixer` (`8,404,992 B`)
        //   = `1,025,523,712 B` non-layer exact bytes.
        // - 631 GPU-consumed exact records (`1,797,187,842 B` raw on disk -> `1,799,231,232 B`
        //   in GPU exact arena after F32 widening + 256-byte alignment, matching live `#30877`)
        //   + default off-GPU E4M3 PLE shard_0 (`[16, 128]` = `2,048 B`) = `1,797,189,890 B`.
        assert_eq!(catalog.exact_non_layer_bytes, 1_025_523_712);
        assert_eq!(catalog.ple_row_bytes, 128);
        assert_eq!(catalog.ple_table_bytes, 2_048);
        assert_eq!(catalog.stored_exact_bytes, 1_797_189_890);
        assert_eq!(catalog.exact_layer_bytes.len(), 40);
        assert!(catalog.exact_layer_bytes.iter().all(|&b| b > 0));

        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            true,
            1,
            true,
        )?;

        for rtx in [1usize, 2] {
            let topo =
                Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 2048, 1, 64, MountMode::DirectMount)?;
            let owners = topo.layer_owners(None)?;
            let (expected_arenas, _) =
                plan_fitq2_exact_coordinator_arenas(&view, &catalog.geometry, &owners, rtx, true)?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            if rtx == 1 {
                assert_eq!(
                    table.rtx_ranks[0].exact_weight_bytes, 1_799_231_232,
                    "1-RTX rank 0 GPU exact coordinator arena bytes"
                );
            }
            for (rank, r) in table.rtx_ranks.iter().enumerate() {
                assert_eq!(r.exact_arena, expected_arenas[rank], "rtx={rtx} rank={rank}");
                assert_eq!(
                    r.exact_weight_bytes,
                    expected_arenas[rank].bytes() as u64,
                    "rtx={rtx} rank={rank} exact_weight_bytes"
                );
                assert!(r.exact_weight_bytes > 0, "rtx={rtx} rank {}", r.partition.rank);
                assert_eq!(r.other_bytes(), 0);
                assert!(
                    r.memory_items()
                        .iter()
                        .any(|i| i.group == "FITQ2 exact checkpoint tensors" && i.bytes == r.exact_weight_bytes),
                    "missing exact checkpoint tensors item on rtx={rtx} rank {}",
                    r.partition.rank
                );
            }

            // Budget equal ONLY to quantized arenas + workspaces (omitting exact tensors)
            // on ANY rank MUST fail!
            for rank in 0..rtx {
                let r = &table.rtx_ranks[rank];
                let quantized_only =
                    r.weight_and_workspace_lower_bound_bytes() - r.exact_weight_bytes;
                let mut tight_budgets: Vec<u64> = table
                    .rtx_ranks
                    .iter()
                    .map(|r| r.weight_and_workspace_lower_bound_bytes())
                    .collect();
                tight_budgets[rank] = quantized_only;
                let err = table
                    .check_weight_and_workspace_lower_bound_budgets(&tight_budgets, &[])
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains("weight-and-workspace lower-bound estimate")
                        && err.contains("exact checkpoint tensor bytes")
                        && err.contains("excludes KV cache")
                        && err.contains("#1061"),
                    "rtx={rtx} rank={rank}: expected explicit lower-bound diagnostic, got: {err}"
                );
            }

            // Budget matching full weight-and-workspace lower bound passes.
            let exact_budgets: Vec<u64> = table
                .rtx_ranks
                .iter()
                .map(|r| r.weight_and_workspace_lower_bound_bytes())
                .collect();
            table.check_weight_and_workspace_lower_bound_budgets(&exact_budgets, &[])?;
        }
        Ok(())
    }

    /// Review #3737 R1: `Kind::Exact` records honor declared `record.layer` (including
    /// non-`model.layers.<idx>` names assigned to a rank-1 layer) in manifest inventory while
    /// keeping unmounted exact records off GPU VRAM, reject name-vs-metadata layer conflicts
    /// (including missing `-1` metadata when the name encodes a layer), and fail closed on
    /// out-of-range (`>= num_hidden_layers`) or invalid negative (`< -1`) layers.
    #[test]
    fn exact_tensor_declared_layer_routing_and_conflict_validation() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            true,
            1,
            true,
        )?;
        let manifest_file = snap_dir.path().join(cuteafd_loader_io::formats::fitq2::MANIFEST);
        let index_file = snap_dir.path().join(cuteafd_loader_io::formats::fitq2::INDEX);
        let original_manifest: Value = serde_json::from_slice(&fs::read(&manifest_file)?)?;
        let base_view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let base_catalog = Qwen4Fitq2Catalog::open(&base_view)?;
        let topo2 = Qwen4Fitq2Topology::new(2, 0, 40, 40, 2048, 1, 64, MountMode::DirectMount)?;
        let base_table2 = Qwen4Fitq2MemoryTable::build(
            &base_catalog,
            &topo2,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;

        // Add one dedicated unaliased safetensors part (`p_aux_test`) on shard 5/5 so
        // mutations can insert new exact records without aliasing any existing part key.
        let aux_bytes = 2048u64; // 1024 BF16 elements
        let mut base_manifest = original_manifest.clone();
        let old_total = base_manifest["meta"]["shards"].as_array().unwrap().len();
        let new_total = old_total + 1;
        let aux_shard_idx = old_total;
        let aux_shard_file = format!("model-{:05}-of-{:05}.safetensors", new_total, new_total);
        {
            use std::io::Write;
            let mut renames = BTreeMap::new();
            for (idx, shard_meta) in base_manifest["meta"]["shards"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                let old_name = shard_meta["file"].as_str().unwrap().to_owned();
                let new_name = format!("model-{:05}-of-{:05}.safetensors", idx + 1, new_total);
                fs::rename(snap_dir.path().join(&old_name), snap_dir.path().join(&new_name))?;
                shard_meta["file"] = serde_json::json!(new_name);
                renames.insert(old_name, new_name);
            }
            let mut idx: Value = serde_json::from_slice(&fs::read(&index_file)?)?;
            for val in idx["weight_map"].as_object_mut().unwrap().values_mut() {
                if let Some(old) = val.as_str() {
                    if let Some(new_name) = renames.get(old) {
                        *val = serde_json::json!(new_name);
                    }
                }
            }
            let data_offset = 512u64;
            let total_bytes = 16384u64;
            let pad = total_bytes - data_offset - aux_bytes;
            let header = format!(
                r#"{{"__metadata__":{{"format":"fitq","version":"2.0","tile_order":"input_major","manifest":"fitq_manifest.json"}},"p_aux_test":{{"dtype":"BF16","shape":[1024],"data_offsets":[0,{aux_bytes}]}},"__fitq_shard_pad":{{"dtype":"U8","shape":[{pad}],"data_offsets":[{aux_bytes},{}]}}}}"#,
                aux_bytes + pad
            );
            let header_len = (data_offset - 8) as usize;
            let file = fs::File::create(snap_dir.path().join(&aux_shard_file))?;
            {
                let mut w = std::io::BufWriter::new(&file);
                w.write_all(&(header_len as u64).to_le_bytes())?;
                w.write_all(header.as_bytes())?;
                w.write_all(&vec![b' '; header_len - header.len()])?;
                w.flush()?;
            }
            file.set_len(total_bytes)?;
            idx["weight_map"]
                .as_object_mut()
                .unwrap()
                .insert("p_aux_test".into(), serde_json::json!(aux_shard_file));
            fs::write(&index_file, serde_json::to_vec(&idx)?)?;
            base_manifest["meta"]["shards"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "file": aux_shard_file,
                    "bytes": total_bytes,
                    "data_offset": data_offset,
                    "sha256": "0".repeat(64),
                }));
        }
        let aux_record = |layer: i64| {
            serde_json::json!({
                "kind": "exact",
                "dtype": "BF16",
                "shape": [1024],
                "layer": layer,
                "role": "native",
                "shard": aux_shard_idx,
                "parts": {"data": "p_aux_test"},
            })
        };
        let aux_base_name = "aux.unmounted_test.weight";
        base_manifest["tensors"]
            .as_object_mut()
            .unwrap()
            .insert(aux_base_name.into(), aux_record(-1));

        let write_mutated_manifest = |edit: &dyn Fn(&mut Value)| -> Result<()> {
            let mut doc = base_manifest.clone();
            edit(&mut doc);
            fs::write(&manifest_file, serde_json::to_vec(&doc)?)?;
            Ok(())
        };

        let layer25_norm = "model.language_model.layers.25.attn_hyper_connection.hc_norm.weight";
        let hc_norm_bytes = (base_catalog.geometry.hc_width() * 2) as u64;

        // 1. Extra unmounted exact record without `model.layers.<idx>` in its name whose declared
        //    `layer: 25` assigns it to layer 25 is routed into `exact_layer_bytes[25]` in the
        //    manifest inventory while staying OFF GPU VRAM (`table2.rtx_ranks[*].exact_weight_bytes`
        //    unchanged from `plan_fitq2_exact_coordinator_arenas`).
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            let mut rec = tensors.remove(aux_base_name).unwrap();
            rec["layer"] = serde_json::json!(25);
            tensors.insert("custom.rank1_layer_aux.weight".into(), rec);
        })?;
        let catalog =
            Qwen4Fitq2Catalog::open(&CheckpointView::select(snap_dir.path(), CoreView::Original)?)?;
        assert_eq!(catalog.exact_non_layer_bytes, base_catalog.exact_non_layer_bytes);
        assert_eq!(catalog.exact_layer_bytes[1], base_catalog.exact_layer_bytes[1]);
        assert_eq!(
            catalog.exact_layer_bytes[25],
            base_catalog.exact_layer_bytes[25] + aux_bytes
        );
        assert_eq!(
            catalog.stored_exact_bytes,
            base_catalog.stored_exact_bytes + aux_bytes
        );

        let table2 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo2,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        assert_eq!(
            table2.rtx_ranks[0].exact_weight_bytes,
            base_table2.rtx_ranks[0].exact_weight_bytes,
            "unmounted custom exact record must not inflate rank 0 GPU exact arena"
        );
        assert_eq!(
            table2.rtx_ranks[1].exact_weight_bytes,
            base_table2.rtx_ranks[1].exact_weight_bytes,
            "unmounted custom exact record must not inflate rank 1 GPU exact arena"
        );

        // An understated rank-1 budget (below GPU exact coordinator arena) still fails closed.
        let understated_budgets = [
            table2.rtx_ranks[0].weight_and_workspace_lower_bound_bytes(),
            table2.rtx_ranks[1].weight_and_workspace_lower_bound_bytes() - hc_norm_bytes,
        ];
        assert!(
            table2
                .check_weight_and_workspace_lower_bound_budgets(&understated_budgets, &[])
                .is_err(),
            "understated rank-1 budget must fail closed"
        );

        // 2. Inactive `mtp.*` exact record with drafter `layer: 40` stays separated in
        //    `stored_inactive_bytes` and does not trip backbone range validation.
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            let mut rec = tensors.remove(aux_base_name).unwrap();
            rec["layer"] = serde_json::json!(40);
            tensors.insert(
                "mtp.layers.0.attn_hyper_connection.hc_norm.weight".into(),
                rec,
            );
        })?;
        let mtp_catalog =
            Qwen4Fitq2Catalog::open(&CheckpointView::select(snap_dir.path(), CoreView::Original)?)?;
        assert_eq!(
            mtp_catalog.exact_non_layer_bytes,
            base_catalog.exact_non_layer_bytes
        );
        assert_eq!(
            mtp_catalog.stored_inactive_bytes,
            base_catalog.stored_inactive_bytes + aux_bytes
        );

        // 3. Conflicting `record.layer` vs `model.layers.<idx>.*` name -> rejected fail-closed.
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            let mut rec = tensors
                .remove(layer25_norm)
                .expect("layer 25 exact record");
            rec["layer"] = serde_json::json!(5);
            tensors.insert("model.layers.25.attn_hyper_connection.hc_norm.weight".into(), rec);
        })?;
        let err = Qwen4Fitq2Catalog::open(&CheckpointView::select(
            snap_dir.path(),
            CoreView::Original,
        )?)
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("layer conflict") && err.contains("25") && err.contains('5'),
            "expected layer conflict error for model.layers.25 vs layer=5, got: {err}"
        );

        // 4. Conflicting `record.layer` vs `model.language_model.layers.<idx>.*` name -> rejected.
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            tensors[layer25_norm]["layer"] = serde_json::json!(5);
        })?;
        let err = Qwen4Fitq2Catalog::open(&CheckpointView::select(
            snap_dir.path(),
            CoreView::Original,
        )?)
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("layer conflict") && err.contains("25") && err.contains('5'),
            "expected layer conflict error for model.language_model.layers.25 vs layer=5, got: {err}"
        );

        // 5. Missing `record.layer` (`-1`) when name encodes a layer -> rejected fail-closed.
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            let mut rec = tensors
                .remove(layer25_norm)
                .expect("layer 25 exact record");
            rec["layer"] = serde_json::json!(-1);
            tensors.insert("model.layers.25.attn_hyper_connection.hc_norm.weight".into(), rec);
        })?;
        let err = Qwen4Fitq2Catalog::open(&CheckpointView::select(
            snap_dir.path(),
            CoreView::Original,
        )?)
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("layer conflict") && err.contains("25") && err.contains("-1"),
            "expected layer conflict error for model.layers.25 vs layer=-1, got: {err}"
        );

        // 6. Out-of-range `record.layer >= num_hidden_layers` -> rejected fail-closed.
        for (tensor_name, bad_layer) in [
            ("custom.out_of_range.weight", 40i64),
            ("model.layers.40.attn_hyper_connection.hc_norm.weight", 40i64),
            ("custom.out_of_range.weight", 99i64),
        ] {
            write_mutated_manifest(&|doc| {
                let tensors = doc["tensors"].as_object_mut().unwrap();
                let mut rec = tensors.remove(aux_base_name).unwrap();
                rec["layer"] = serde_json::json!(bad_layer);
                tensors.insert(tensor_name.into(), rec);
            })?;
            let err = Qwen4Fitq2Catalog::open(&CheckpointView::select(
                snap_dir.path(),
                CoreView::Original,
            )?)
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("out of range") && err.contains(&bad_layer.to_string()),
                "{tensor_name} layer={bad_layer}: expected out-of-range error, got: {err}"
            );
        }

        // 7. Invalid negative `record.layer < -1` -> rejected fail-closed.
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            tensors[layer25_norm]["layer"] = serde_json::json!(-2);
        })?;
        let err = Qwen4Fitq2Catalog::open(&CheckpointView::select(
            snap_dir.path(),
            CoreView::Original,
        )?)
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("invalid negative") && err.contains("-2"),
            "expected invalid negative layer error, got: {err}"
        );

        // 8. Overflowing decimal layer index in recognized layer prefix -> rejected fail-closed.
        write_mutated_manifest(&|doc| {
            let tensors = doc["tensors"].as_object_mut().unwrap();
            let mut rec = tensors.remove(aux_base_name).unwrap();
            rec["layer"] = serde_json::json!(-1);
            tensors.insert(
                "model.layers.99999999999999999999999999999.attn_hyper_connection.hc_norm.weight"
                    .into(),
                rec,
            );
        })?;
        let err = Qwen4Fitq2Catalog::open(&CheckpointView::select(
            snap_dir.path(),
            CoreView::Original,
        )?)
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("overflows usize") && err.contains("99999999999999999999999999999"),
            "expected usize overflow error for overflowing name layer index, got: {err}"
        );

        Ok(())
    }
}
