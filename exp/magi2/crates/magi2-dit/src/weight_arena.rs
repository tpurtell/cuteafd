//! Real Shards 1..=37 Unified Single-Arena Weight Loader & Named-Owner Memory Ledger
//! for `DAGroup-PKU/RBA-MAGI-2-NVFP4`.
//!
//! Enforces every standing architectural & safety invariant:
//! 1. **One preplanned static weight arena per device** (zero per-tensor `cudaMalloc`!):
//!    - Coordinator RTX ranks (`rtx0`, `rtx1`): Shard 1 dense/attention/mHC/split_linear BF16/FP32
//!      (`34.81 GiB`) + assigned local NVFP4 head-parts (`30.375 GiB` packed NVFP4 per RTX in `4+12`).
//!    - Spark ranks (`spark0..5`): Static whole-head NVFP4 routed experts (`30.375 GiB` packed NVFP4
//!      each in `4+12`) + assigned FP32 router slices + optional Shard 1 attention slices when
//!      `spark_attn_heads > 0`.
//! 2. **Quantized Persistent Storage (`AGENTS.md`)**: Shards 2..=37 NVFP4 weights are NEVER
//!    dequantized or expanded into dense/BF16/INT8 caches — stored strictly in their packed CuTe
//!    `32x4x4`-swizzled NVFP4 (`U8` `qweight` + `U8` `scales_swizzled` + static FP32 `weight_scale_2`
//!    / `global_gain = 1024.0`) layout.
//! 3. **64-bit addressing (`u64`)** on every shard, extent, and arena offset.
//! 4. **Named owner memory ledger (`other_bytes == 0`)** verifying fit against `96 GiB` RTX PRO 6000
//!    and `121 GiB` GB10 Sparks BEFORE allocating.

use crate::DitError;
use magi2_core::abi::{
    required_scratch_bytes, MagiMoeV1HeadRecord, MAGI_MOE_WEIGHT_ALIGN,
};
use magi2_core::config::{
    is_mm_layer, routed_layer_shard_filename, shard_filename, CheckpointIndex, Magi2Config,
    QuantizationConfig, DOWN_QWEIGHT_HEAD_BYTES, DOWN_SCALES_HEAD_BYTES,
    GATE_UP_QWEIGHT_HEAD_BYTES, GATE_UP_SCALES_HEAD_BYTES, GLOBAL_GAIN, HEAD_DIM, HIDDEN_SIZE,
    MOE_LAYER_END, MOE_LAYER_START, NUM_HEADS_KV, NUM_HEADS_Q, NUM_LAYERS, NUM_MODALITIES,
    NUM_MOE_HEADS, NUM_MOE_LAYERS, NUM_SHARDS, ROUTED_HEAD_ALL_LAYERS_BYTES, ROUTED_TENSOR_COUNT,
    ROUTED_TOTAL_BYTES, ROUTER_ALL_HEADS_ALL_LAYERS_BYTES, ROUTER_BIAS_HEAD_LAYER_BYTES,
    ROUTER_HEAD_ALL_LAYERS_BYTES, ROUTER_WEIGHT_HEAD_LAYER_BYTES, SHARD1_PAYLOAD_BYTES,
    SHARD1_TENSOR_COUNT, TOTAL_CHECKPOINT_PAYLOAD_BYTES, TOTAL_INDEX_TENSOR_COUNT,
};
use magi2_core::extent_plan::{align_up_u64, DeviceRank, HeadArenaLayout, HeadAssignment};
use magi2_core::m2af::{M2AF_BF16_HEAD_ROW_BYTES, M2AF_FRAMING_BYTES, M2AF_RING_DEPTH};
use magi2_core::memory_ledger::{
    plan_waves, AspectRatio, CompanionMode, DeviceMemoryLedger, MemoryCategory, ResolutionPreset,
    WorkloadSpec, COMPANION_QWEN35_SCRATCH_BYTES, COMPANION_QWEN35_WEIGHT_BYTES,
    COMPANION_VAES_SCRATCH_BYTES, COMPANION_VAES_WEIGHT_BYTES, DEFAULT_MM_MLP_CHUNK,
    DEFAULT_RTX_USABLE_BYTES, DEFAULT_SPARK_USABLE_BYTES, DEFAULT_WAVE_CAP, GIB, MIB,
};
use magi2_core::safetensors_meta::{
    parse_header_from_path, validate_audio_latent_stats_header, validate_routed_shard_header,
    validate_shard1_header, SafetensorsDType, SafetensorsHeader, ShardDigestReport,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Default HF hub cache directory for `DAGroup-PKU/RBA-MAGI-2-NVFP4` on SparkNest mounts.
pub const DEFAULT_HF_MAGI2_HUB_DIR: &str =
    "/mnt/sparknest/hf-home/hub/models--DAGroup-PKU--RBA-MAGI-2-NVFP4";

/// Resolves either a direct checkpoint directory (containing `model.safetensors.index.json`)
/// or an HF hub cache directory (containing `refs/main` + `snapshots/<rev>`).
pub fn resolve_checkpoint_dir(path: &Path) -> Result<PathBuf, DitError> {
    if path.join("model.safetensors.index.json").exists() {
        return Ok(path.to_path_buf());
    }
    let refs_main = path.join("refs").join("main");
    if refs_main.exists() {
        let rev = fs::read_to_string(&refs_main)?.trim().to_string();
        let snap = path.join("snapshots").join(&rev);
        if snap.join("model.safetensors.index.json").exists() {
            return Ok(snap);
        }
    }
    let snapshots = path.join("snapshots");
    if snapshots.is_dir() {
        let mut candidates: Vec<PathBuf> = fs::read_dir(&snapshots)?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| p.join("model.safetensors.index.json").exists())
            .collect();
        candidates.sort();
        if let Some(first) = candidates.into_iter().next() {
            return Ok(first);
        }
    }
    Err(DitError::InvalidArgument(format!(
        "checkpoint directory {} does not contain model.safetensors.index.json or HF snapshots",
        path.display()
    )))
}

/// Complete read-only header bundle for all 37 shards of `DAGroup-PKU/RBA-MAGI-2-NVFP4`.
/// Never reads tensor payload bytes during construction!
#[derive(Debug, Clone)]
pub struct CheckpointHeaderBundle {
    pub model_dir: PathBuf,
    pub config: Magi2Config,
    pub index: CheckpointIndex,
    pub headers: BTreeMap<u16, SafetensorsHeader>,
    pub validated_shards: Vec<ShardDigestReport>,
    pub header_digest_sha256: String,
    pub audio_latent_stats_verified: bool,
}

impl CheckpointHeaderBundle {
    /// Parses and validates `config.json`, optional `quant_config.json`,
    /// `model.safetensors.index.json`, `audio_latent_stats.safetensors`, and all 37 safetensors
    /// shard headers (header-only I/O — zero 277 GiB payload reads!).
    pub fn from_checkpoint_dir(path: &Path) -> Result<Self, DitError> {
        let model_dir = resolve_checkpoint_dir(path)?;
        let config = Magi2Config::from_path(&model_dir.join("config.json"))?;
        let qc_path = model_dir.join("quant_config.json");
        if qc_path.exists() {
            let qc = QuantizationConfig::from_path(&qc_path)?;
            config.quantization_config.validate_matches(&qc)?;
        }
        let index = CheckpointIndex::from_path(&model_dir.join("model.safetensors.index.json"))?;

        let stats_path = model_dir.join("audio_latent_stats.safetensors");
        if !stats_path.exists() {
            return Err(DitError::InvalidArgument(format!(
                "missing required audio_latent_stats.safetensors in {}",
                model_dir.display()
            )));
        }
        let stats_hdr = parse_header_from_path(&stats_path)?;
        validate_audio_latent_stats_header(&stats_hdr)?;

        let mut headers = BTreeMap::new();
        let mut validated_shards = Vec::with_capacity(NUM_SHARDS as usize);

        for shard_idx in 1..=NUM_SHARDS {
            let filename = shard_filename(shard_idx);
            let shard_path = model_dir.join(&filename);
            if !shard_path.exists() {
                return Err(DitError::InvalidArgument(format!(
                    "missing required shard {filename} in {}",
                    model_dir.display()
                )));
            }
            let header = parse_header_from_path(&shard_path)?;
            if shard_idx == 1 {
                validate_shard1_header(&header)?;
            } else {
                validate_routed_shard_header(&header, shard_idx as usize)?;
            }
            for name in header.tensors.keys() {
                let expected = if shard_idx == 1 {
                    shard_filename(1)
                } else {
                    routed_layer_shard_filename(shard_idx as usize)
                };
                match index.weight_map.get(name) {
                    Some(mapped) if mapped == &expected => {}
                    other => {
                        return Err(DitError::InvalidArgument(format!(
                            "shard {filename} tensor {name} index mismatch: {other:?}"
                        )));
                    }
                }
            }
            validated_shards.push(ShardDigestReport {
                shard_index: shard_idx,
                filename,
                data_base_offset: header.data_base_offset,
                header_sha256: header.header_sha256_hex(),
                tensor_count: header.tensors.len(),
                payload_bytes: header.total_payload_bytes,
            });
            headers.insert(shard_idx, header);
        }

        let digest_bytes = serde_json::to_vec(&validated_shards)
            .map_err(|e| DitError::InvalidArgument(format!("serialize validated_shards: {e}")))?;
        let digest = Sha256::digest(&digest_bytes);
        let mut header_digest_sha256 = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut header_digest_sha256, "{b:02x}");
        }

        Ok(Self {
            model_dir,
            config,
            index,
            headers,
            validated_shards,
            header_digest_sha256,
            audio_latent_stats_verified: true,
        })
    }

    /// Builds a canonical 37-shard synthetic header bundle for offline CPU tests.
    pub fn from_synthetic_canonical() -> Result<Self, DitError> {
        use magi2_core::safetensors_meta::{
            build_synthetic_routed_header_bytes, build_synthetic_shard1_header_bytes,
            expected_shard1_schema, parse_header_from_reader,
        };
        use std::io::Cursor;

        let config = Magi2Config::canonical();
        let mut weight_map = BTreeMap::new();
        for name in expected_shard1_schema().keys() {
            weight_map.insert(name.clone(), shard_filename(1));
        }
        for layer in MOE_LAYER_START..=MOE_LAYER_END {
            let sname = routed_layer_shard_filename(layer);
            for part in 0..8usize {
                for mat in ["W_gate_up", "W_down"] {
                    for suf in ["qweight", "scales_swizzled"] {
                        weight_map.insert(
                            format!("block.layers.{layer}.mlp.moe_mlp.{mat}.part_{part}.{suf}"),
                            sname.clone(),
                        );
                    }
                }
            }
        }
        let index = CheckpointIndex {
            metadata: magi2_core::IndexMetadata {
                total_size: TOTAL_CHECKPOINT_PAYLOAD_BYTES,
                format: magi2_core::config::EXPECTED_INDEX_FORMAT.into(),
                quant_method: magi2_core::config::EXPECTED_QUANT_METHOD.into(),
                bits: 4,
                group_size: 16,
                global_gain: GLOBAL_GAIN,
            },
            weight_map,
        };
        index.validate()?;

        let mut headers = BTreeMap::new();
        let mut validated_shards = Vec::with_capacity(NUM_SHARDS as usize);

        let s1 = parse_header_from_reader(
            Cursor::new(build_synthetic_shard1_header_bytes()),
            shard_filename(1),
            None,
        )?;
        validate_shard1_header(&s1)?;
        validated_shards.push(ShardDigestReport {
            shard_index: 1,
            filename: shard_filename(1),
            data_base_offset: s1.data_base_offset,
            header_sha256: s1.header_sha256_hex(),
            tensor_count: s1.tensors.len(),
            payload_bytes: s1.total_payload_bytes,
        });
        headers.insert(1, s1);

        for layer in MOE_LAYER_START..=MOE_LAYER_END {
            let filename = routed_layer_shard_filename(layer);
            let h = parse_header_from_reader(
                Cursor::new(build_synthetic_routed_header_bytes(layer)),
                filename.clone(),
                None,
            )?;
            validate_routed_shard_header(&h, layer)?;
            validated_shards.push(ShardDigestReport {
                shard_index: layer as u16,
                filename,
                data_base_offset: h.data_base_offset,
                header_sha256: h.header_sha256_hex(),
                tensor_count: h.tensors.len(),
                payload_bytes: h.total_payload_bytes,
            });
            headers.insert(layer as u16, h);
        }

        let digest_bytes = serde_json::to_vec(&validated_shards)
            .map_err(|e| DitError::InvalidArgument(format!("serialize validated_shards: {e}")))?;
        let digest = Sha256::digest(&digest_bytes);
        let mut header_digest_sha256 = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut header_digest_sha256, "{b:02x}");
        }

        Ok(Self {
            model_dir: PathBuf::from("<synthetic-rba-magi2-nvfp4>"),
            config,
            index,
            headers,
            validated_shards,
            header_digest_sha256,
            audio_latent_stats_verified: true,
        })
    }
}

/// Persistent storage classification inside a single preplanned device weight arena.
/// Routed MoE weights MUST remain `PackedNvfp4Qweight` / `PackedNvfp4ScalesSwizzled` (`U8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightStorageKind {
    Shard1DenseBf16,
    Shard1DenseF32,
    Shard1RouterF32,
    Shard1SparkAttentionSlice,
    PackedNvfp4Qweight,
    PackedNvfp4ScalesSwizzled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaWeightEntry {
    /// Logical key inside this device arena (unique within the device).
    pub key: String,
    /// Exact safetensors tensor name from `model.safetensors.index.json`.
    pub source_tensor_name: String,
    /// Byte offset inside `source_tensor_name` (`0` for whole tensor, non-zero for head/part slices).
    pub source_inner_offset: u64,
    pub shard_index: u16,
    pub shard_name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    /// Absolute 64-bit file offset inside `shard_name`.
    pub file_offset: u64,
    pub byte_len: u64,
    /// 256B-aligned 64-bit byte offset inside this device's single preplanned static weight arena.
    pub arena_offset: u64,
    pub storage_kind: WeightStorageKind,
    pub layer_idx: Option<u16>,
}

/// Coalesced sequential copy extent `(shard_index, file_offset, byte_len) -> arena_offset`
/// for single-pass streaming H2D arena loading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaCopyExtent {
    pub shard_index: u16,
    pub shard_name: String,
    pub file_offset: u64,
    pub arena_offset: u64,
    pub byte_len: u64,
    pub validate_ue4m3_scales: bool,
}

/// Complete single-arena weight layout for one physical device (`rtx0`, `rtx1`, or `spark0..5`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceWeightArenaPlan {
    pub rank: DeviceRank,
    pub owned_moe_heads: Vec<u8>,
    pub head_mask: u16,
    pub owned_attn_q_heads: Vec<usize>,
    pub owned_attn_kv_heads: Vec<usize>,
    pub entries: Vec<ArenaWeightEntry>,
    pub head_layouts: Vec<HeadArenaLayout>,
    pub shard1_bytes: u64,
    pub routed_nvfp4_bytes: u64,
    pub router_bytes: u64,
    pub spark_attn_bytes: u64,
    pub alignment_padding_bytes: u64,
    /// Exact byte size for the ONE `cudaMalloc` static weight arena on this device (256B aligned).
    pub total_arena_bytes: u64,
    /// Static FP32 outer weight scale `weight_scale_2 = 1.0 / 1024.0` (checkpoint `global_gain = 1024.0`).
    pub nvfp4_weight_scale_2: f32,
    pub nvfp4_global_gain: f32,
    pub coalesced_extents: Vec<ArenaCopyExtent>,
}

impl DeviceWeightArenaPlan {
    pub fn find_entry(&self, key: &str) -> Option<&ArenaWeightEntry> {
        self.entries.iter().find(|e| e.key == key)
    }

    /// Builds validated 64-bit `MagiMoeV1HeadRecord`s for `layer_idx` (`2..=37`) anchored to this
    /// device's single preplanned static weight arena base address `arena_base_ptr`.
    pub fn build_head_records(
        &self,
        arena_base_ptr: u64,
        layer_idx: u16,
    ) -> Result<Vec<MagiMoeV1HeadRecord>, DitError> {
        if arena_base_ptr == 0 || (arena_base_ptr % MAGI_MOE_WEIGHT_ALIGN) != 0 {
            return Err(DitError::InvalidArgument(format!(
                "arena_base_ptr 0x{arena_base_ptr:x} must be non-null and 256B aligned"
            )));
        }
        let mut records: Vec<MagiMoeV1HeadRecord> = self
            .head_layouts
            .iter()
            .filter(|h| h.layer_idx == layer_idx)
            .map(|h| {
                Ok(MagiMoeV1HeadRecord::with_fixed_strides(
                    u16::from(h.global_head_id),
                    arena_base_ptr
                        .checked_add(h.w_gate_up_qweight_offset)
                        .ok_or_else(|| DitError::InvalidArgument("ptr overflow".into()))?,
                    arena_base_ptr
                        .checked_add(h.w_gate_up_scales_offset)
                        .ok_or_else(|| DitError::InvalidArgument("ptr overflow".into()))?,
                    arena_base_ptr
                        .checked_add(h.w_down_qweight_offset)
                        .ok_or_else(|| DitError::InvalidArgument("ptr overflow".into()))?,
                    arena_base_ptr
                        .checked_add(h.w_down_scales_offset)
                        .ok_or_else(|| DitError::InvalidArgument("ptr overflow".into()))?,
                    arena_base_ptr
                        .checked_add(h.router_weight_offset)
                        .ok_or_else(|| DitError::InvalidArgument("ptr overflow".into()))?,
                    arena_base_ptr
                        .checked_add(h.router_bias_offset)
                        .ok_or_else(|| DitError::InvalidArgument("ptr overflow".into()))?,
                ))
            })
            .collect::<Result<Vec<_>, DitError>>()?;
        records.sort_by_key(|r| r.global_head_id);
        Ok(records)
    }

    /// Verifies that no two entries in this single device arena overlap and every entry is 256B aligned.
    pub fn verify_disjoint_and_aligned(&self) -> Result<(), DitError> {
        let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            if e.arena_offset % MAGI_MOE_WEIGHT_ALIGN != 0 {
                return Err(DitError::InvalidArgument(format!(
                    "{}: entry {} arena_offset {} not 256B aligned",
                    self.rank, e.key, e.arena_offset
                )));
            }
            let end = e
                .arena_offset
                .checked_add(e.byte_len)
                .ok_or_else(|| DitError::InvalidArgument("arena end overflow".into()))?;
            if end > self.total_arena_bytes {
                return Err(DitError::InvalidArgument(format!(
                    "{}: entry {} end {end} exceeds total_arena_bytes {}",
                    self.rank, e.key, self.total_arena_bytes
                )));
            }
            spans.push((e.arena_offset, end, e.key.as_str()));
        }
        spans.sort_by_key(|(s, e, _)| (*s, *e));
        for w in spans.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(DitError::InvalidArgument(format!(
                    "{}: overlapping arena entries {} [{}..{}) and {} [{}..{})",
                    self.rank, w[0].2, w[0].0, w[0].1, w[1].2, w[1].0, w[1].1
                )));
            }
        }
        Ok(())
    }
}

/// Request parameters for planning single-arena weight layouts and exact memory ledgers across
/// `1×/2× RTX` + `4/6/8 Sparks`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterArenaRequest {
    pub rtx_count: u8,
    pub spark_count: u8,
    pub heads_rtx: u8,
    /// Optional Spark-distributed attention Q head count (multiple of 8, e.g. `0`, `16`, `32`, `48`).
    pub spark_attn_heads: u8,
    pub omit_unused_rtx_routers: bool,
    pub companion_mode: CompanionMode,
    pub workload: WorkloadSpec,
    pub wave_cap: u32,
    pub rtx_usable_bytes: u64,
    pub spark_usable_bytes: u64,
}

impl Default for ClusterArenaRequest {
    fn default() -> Self {
        Self {
            rtx_count: 2,
            spark_count: 6,
            heads_rtx: 4,
            spark_attn_heads: 0,
            omit_unused_rtx_routers: false,
            companion_mode: CompanionMode::Spark0And1,
            workload: WorkloadSpec {
                resolution: ResolutionPreset::P720,
                aspect_ratio: AspectRatio::R16x9,
                fps: 25.0,
                seconds: 10.0,
                text_tokens: 512,
                ref_tokens: 0,
                steps: 16,
            },
            wave_cap: DEFAULT_WAVE_CAP,
            rtx_usable_bytes: DEFAULT_RTX_USABLE_BYTES,
            spark_usable_bytes: DEFAULT_SPARK_USABLE_BYTES,
        }
    }
}

/// Complete audit proving 100% shard & tensor coverage, zero unowned tensors, quantized persistent
/// NVFP4 storage, disjoint single-arena offsets, and `other_bytes == 0` memory ledger reconciliation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaCoverageAudit {
    pub total_shards_verified: usize,
    pub total_index_tensors: usize,
    pub shard1_tensors_covered: usize,
    pub routed_tensors_covered: usize,
    pub unowned_tensors: Vec<String>,
    pub total_checkpoint_payload_bytes: u64,
    pub total_unique_routed_nvfp4_bytes_across_cluster: u64,
    pub quantized_persistent_storage_verified: bool,
    pub all_device_arenas_disjoint: bool,
    pub all_ledgers_zero_other_bytes: bool,
}

/// Complete cluster-wide static weight arena plan + verified per-device `other_bytes == 0` ledgers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterWeightArenaPlan {
    pub header_digest_sha256: String,
    pub head_assignment: HeadAssignment,
    pub devices: BTreeMap<DeviceRank, DeviceWeightArenaPlan>,
    pub ledgers: BTreeMap<DeviceRank, DeviceMemoryLedger>,
    pub audit: ArenaCoverageAudit,
}

fn is_shard1_router_tensor(name: &str) -> bool {
    name.ends_with(".mlp.moe_mlp.router.weight")
        || name.ends_with(".mlp.moe_mlp.router.expert_bias")
}

/// Computes contiguous Spark attention Q & KV head assignments matching `magi2-fabric` GQA partitioning.
fn compute_spark_attention_head_slices(
    rtx_count: u8,
    spark_count: u8,
    spark_attn_heads: u8,
) -> Result<BTreeMap<DeviceRank, (Vec<usize>, Vec<usize>)>, DitError> {
    let group_size = NUM_HEADS_Q / NUM_HEADS_KV; // 8
    let spark_q = usize::from(spark_attn_heads);
    if spark_q > NUM_HEADS_Q || spark_q % group_size != 0 {
        return Err(DitError::InvalidArgument(format!(
            "spark_attn_heads={spark_q} must be <= {NUM_HEADS_Q} and multiple of GQA group_size={group_size}"
        )));
    }
    let spark_kv = spark_q / group_size;
    let rtx_kv = NUM_HEADS_KV - spark_kv;
    if rtx_count == 2 && rtx_kv % 2 != 0 {
        return Err(DitError::InvalidArgument(format!(
            "remaining RTX KV groups ({rtx_kv}) must be even for 2x RTX Ulysses SP2"
        )));
    }
    if spark_q > 0 && spark_count == 0 {
        return Err(DitError::InvalidArgument(
            "spark_attn_heads > 0 requires spark_count >= 1".into(),
        ));
    }

    let mut map = BTreeMap::new();
    let kv_per_rtx = rtx_kv / usize::from(rtx_count);
    let mut kv_cursor = 0usize;
    for r in 0..rtx_count {
        let kvs: Vec<usize> = (kv_cursor..kv_cursor + kv_per_rtx).collect();
        let qs: Vec<usize> = kvs
            .iter()
            .flat_map(|&kv| kv * group_size..(kv + 1) * group_size)
            .collect();
        kv_cursor += kv_per_rtx;
        map.insert(DeviceRank::Rtx(r), (qs, kvs));
    }

    if spark_count > 0 {
        let base = spark_kv / usize::from(spark_count);
        let rem = spark_kv % usize::from(spark_count);
        for s in 0..spark_count {
            let take = base + usize::from(usize::from(s) < rem);
            let kvs: Vec<usize> = (kv_cursor..kv_cursor + take).collect();
            let qs: Vec<usize> = kvs
                .iter()
                .flat_map(|&kv| kv * group_size..(kv + 1) * group_size)
                .collect();
            kv_cursor += take;
            map.insert(DeviceRank::Spark(s), (qs, kvs));
        }
    }
    Ok(map)
}

fn coalesce_arena_extents(mut extents: Vec<ArenaCopyExtent>) -> Result<Vec<ArenaCopyExtent>, DitError> {
    extents.sort_by_key(|e| (e.shard_index, e.file_offset, e.arena_offset));
    let mut out: Vec<ArenaCopyExtent> = Vec::with_capacity(extents.len());
    for ext in extents {
        if let Some(last) = out.last_mut() {
            let last_f_end = last
                .file_offset
                .checked_add(last.byte_len)
                .ok_or_else(|| DitError::InvalidArgument("coalesce file overflow".into()))?;
            let last_a_end = last
                .arena_offset
                .checked_add(last.byte_len)
                .ok_or_else(|| DitError::InvalidArgument("coalesce arena overflow".into()))?;
            if last.shard_index == ext.shard_index
                && last_f_end == ext.file_offset
                && last_a_end == ext.arena_offset
                && last.validate_ue4m3_scales == ext.validate_ue4m3_scales
            {
                last.byte_len = last
                    .byte_len
                    .checked_add(ext.byte_len)
                    .ok_or_else(|| DitError::InvalidArgument("coalesce len overflow".into()))?;
                continue;
            }
        }
        out.push(ext);
    }
    Ok(out)
}

fn parse_layer_from_name(name: &str) -> Option<u16> {
    let rest = name.strip_prefix("block.layers.")?;
    let end = rest.find('.')?;
    rest[..end].parse::<u16>().ok()
}

impl ClusterWeightArenaPlan {
    /// Plans one single preplanned 256B-aligned static weight arena per RTX and per Spark from
    /// validated Shards 1..=37 headers, validates 100% tensor coverage (`0` unowned tensors),
    /// enforces quantized persistent NVFP4 storage (`U8` packed CuTe `32x4x4` only!), and validates
    /// exact `other_bytes == 0` memory ledger fit against `96 GiB` RTX and `121 GiB` Sparks BEFORE
    /// any device allocation!
    pub fn plan(
        bundle: &CheckpointHeaderBundle,
        req: &ClusterArenaRequest,
    ) -> Result<Self, DitError> {
        if bundle.headers.len() != usize::from(NUM_SHARDS) {
            return Err(DitError::InvalidArgument(format!(
                "expected all {NUM_SHARDS} shard headers, got {}",
                bundle.headers.len()
            )));
        }
        let head_assignment =
            HeadAssignment::heterogeneous(req.rtx_count, req.heads_rtx, req.spark_count)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let attn_slices = compute_spark_attention_head_slices(
            req.rtx_count,
            req.spark_count,
            req.spark_attn_heads,
        )?;
        let geometry = req
            .workload
            .compute_geometry(req.rtx_count)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let waves = plan_waves(geometry.valid_tokens, req.rtx_count, req.wave_cap)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

        let s1_hdr = bundle
            .headers
            .get(&1)
            .ok_or_else(|| DitError::InvalidArgument("missing Shard 1 header".into()))?;
        let s1_name = shard_filename(1);

        let mut devices = BTreeMap::new();
        let mut ledgers = BTreeMap::new();

        // Track exact byte coverage per tensor across the cluster to prove 100% coverage!
        let mut covered_byte_spans: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();

        for (&rank, owned_heads) in &head_assignment.rank_heads {
            let (attn_q_heads, attn_kv_heads) = attn_slices
                .get(&rank)
                .cloned()
                .unwrap_or_default();

            let mut entries: Vec<ArenaWeightEntry> = Vec::new();
            let mut raw_extents: Vec<ArenaCopyExtent> = Vec::new();
            let mut head_layouts: Vec<HeadArenaLayout> = Vec::new();
            let mut cursor: u64 = 0;

            let mut shard1_bytes: u64 = 0;
            let mut routed_nvfp4_bytes: u64 = 0;
            let mut router_bytes: u64 = 0;
            let mut spark_attn_bytes: u64 = 0;

            let mut rtx_shard1_router_offsets: BTreeMap<String, u64> = BTreeMap::new();

            // --- Section A (RTX): Full Shard 1 dense/attention/mHC/split_linear weights ---
            if matches!(rank, DeviceRank::Rtx(_)) {
                let omit_routers = req.omit_unused_rtx_routers && owned_heads.is_empty();
                for (name, t_entry) in &s1_hdr.tensors {
                    if omit_routers && is_shard1_router_tensor(name) {
                        continue;
                    }
                    let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let byte_len = t_entry.byte_len();
                    let file_offset = s1_hdr.file_offset(name, 0)?;
                    cursor = arena_offset
                        .checked_add(byte_len)
                        .ok_or_else(|| DitError::InvalidArgument("RTX arena overflow".into()))?;
                    shard1_bytes += byte_len;

                    let storage_kind = if is_shard1_router_tensor(name) {
                        rtx_shard1_router_offsets.insert(name.clone(), arena_offset);
                        WeightStorageKind::Shard1RouterF32
                    } else if t_entry.dtype == SafetensorsDType::BF16 {
                        WeightStorageKind::Shard1DenseBf16
                    } else {
                        WeightStorageKind::Shard1DenseF32
                    };

                    covered_byte_spans
                        .entry(name.clone())
                        .or_default()
                        .push((0, byte_len));

                    entries.push(ArenaWeightEntry {
                        key: name.clone(),
                        source_tensor_name: name.clone(),
                        source_inner_offset: 0,
                        shard_index: 1,
                        shard_name: s1_name.clone(),
                        dtype: t_entry.dtype,
                        shape: t_entry.shape.clone(),
                        file_offset,
                        byte_len,
                        arena_offset,
                        storage_kind,
                        layer_idx: parse_layer_from_name(name),
                    });
                    raw_extents.push(ArenaCopyExtent {
                        shard_index: 1,
                        shard_name: s1_name.clone(),
                        file_offset,
                        arena_offset,
                        byte_len,
                        validate_ue4m3_scales: false,
                    });
                }
            }

            // --- Section B (RTX local heads & Spark owned heads): Strictly packed NVFP4 Shards 2..=37 ---
            if !owned_heads.is_empty() {
                for layer in MOE_LAYER_START..=MOE_LAYER_END {
                    let shard_idx = layer as u16;
                    let shard_name = routed_layer_shard_filename(layer);
                    let hdr = bundle.headers.get(&shard_idx).ok_or_else(|| {
                        DitError::InvalidArgument(format!("missing header for shard {shard_idx}"))
                    })?;

                    let mut per_head_gu_q = Vec::with_capacity(owned_heads.len());
                    let mut per_head_gu_s = Vec::with_capacity(owned_heads.len());
                    let mut per_head_dn_q = Vec::with_capacity(owned_heads.len());
                    let mut per_head_dn_s = Vec::with_capacity(owned_heads.len());
                    let mut per_head_rw = Vec::with_capacity(owned_heads.len());
                    let mut per_head_rb = Vec::with_capacity(owned_heads.len());

                    let plane_specs: [(&str, &str, u64, WeightStorageKind, bool, &mut Vec<u64>); 4] = [
                        (
                            "W_gate_up",
                            "qweight",
                            GATE_UP_QWEIGHT_HEAD_BYTES,
                            WeightStorageKind::PackedNvfp4Qweight,
                            false,
                            &mut per_head_gu_q,
                        ),
                        (
                            "W_gate_up",
                            "scales_swizzled",
                            GATE_UP_SCALES_HEAD_BYTES,
                            WeightStorageKind::PackedNvfp4ScalesSwizzled,
                            true,
                            &mut per_head_gu_s,
                        ),
                        (
                            "W_down",
                            "qweight",
                            DOWN_QWEIGHT_HEAD_BYTES,
                            WeightStorageKind::PackedNvfp4Qweight,
                            false,
                            &mut per_head_dn_q,
                        ),
                        (
                            "W_down",
                            "scales_swizzled",
                            DOWN_SCALES_HEAD_BYTES,
                            WeightStorageKind::PackedNvfp4ScalesSwizzled,
                            true,
                            &mut per_head_dn_s,
                        ),
                    ];

                    for (matrix, suffix, head_bytes, skind, is_scales, out_offs) in plane_specs {
                        for &h in owned_heads {
                            let part = usize::from(h / 2);
                            let half = u64::from(h % 2);
                            let inner_off = half
                                .checked_mul(head_bytes)
                                .ok_or_else(|| DitError::InvalidArgument("half offset overflow".into()))?;
                            let tensor_name = format!(
                                "block.layers.{layer}.mlp.moe_mlp.{matrix}.part_{part}.{suffix}"
                            );
                            let t_entry = hdr.tensors.get(&tensor_name).ok_or_else(|| {
                                DitError::InvalidArgument(format!("missing tensor {tensor_name}"))
                            })?;
                            // Quantized Persistent Storage Rule: NEVER allow non-U8 expansion!
                            if t_entry.dtype != SafetensorsDType::U8 {
                                return Err(DitError::InvalidArgument(format!(
                                    "quantized persistent storage violation: {tensor_name} dtype {:?} != U8",
                                    t_entry.dtype
                                )));
                            }
                            let file_offset = hdr.file_offset(&tensor_name, inner_off)?;
                            let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                            cursor = arena_offset
                                .checked_add(head_bytes)
                                .ok_or_else(|| DitError::InvalidArgument("routed arena overflow".into()))?;
                            routed_nvfp4_bytes += head_bytes;
                            out_offs.push(arena_offset);

                            covered_byte_spans
                                .entry(tensor_name.clone())
                                .or_default()
                                .push((inner_off, inner_off + head_bytes));

                            let mut head_shape = t_entry.shape.clone();
                            if !head_shape.is_empty() {
                                head_shape[0] /= 2; // 256 experts per single head
                            }
                            entries.push(ArenaWeightEntry {
                                key: format!("L{layer}.h{h}.{matrix}.{suffix}"),
                                source_tensor_name: tensor_name,
                                source_inner_offset: inner_off,
                                shard_index: shard_idx,
                                shard_name: shard_name.clone(),
                                dtype: SafetensorsDType::U8,
                                shape: head_shape,
                                file_offset,
                                byte_len: head_bytes,
                                arena_offset,
                                storage_kind: skind,
                                layer_idx: Some(shard_idx),
                            });
                            raw_extents.push(ArenaCopyExtent {
                                shard_index: shard_idx,
                                shard_name: shard_name.clone(),
                                file_offset,
                                arena_offset,
                                byte_len: head_bytes,
                                validate_ue4m3_scales: is_scales,
                            });
                        }
                    }

                    // Router slices:
                    // - On RTX: reuse exact 256B-aligned sub-offsets inside Section A Shard-1 routers (ZERO duplication!)
                    // - On Spark: append exact per-head FP32 router slices from Shard 1!
                    let rw_name = format!("block.layers.{layer}.mlp.moe_mlp.router.weight");
                    let rb_name = format!("block.layers.{layer}.mlp.moe_mlp.router.expert_bias");

                    match rank {
                        DeviceRank::Rtx(_) => {
                            let rw_base = *rtx_shard1_router_offsets.get(&rw_name).ok_or_else(|| {
                                DitError::InvalidArgument(format!("missing RTX router {rw_name}"))
                            })?;
                            let rb_base = *rtx_shard1_router_offsets.get(&rb_name).ok_or_else(|| {
                                DitError::InvalidArgument(format!("missing RTX router {rb_name}"))
                            })?;
                            for &h in owned_heads {
                                per_head_rw.push(
                                    rw_base + u64::from(h) * ROUTER_WEIGHT_HEAD_LAYER_BYTES,
                                );
                                per_head_rb.push(
                                    rb_base + u64::from(h) * ROUTER_BIAS_HEAD_LAYER_BYTES,
                                );
                            }
                        }
                        DeviceRank::Spark(_) => {
                            for &h in owned_heads {
                                let inner_w = u64::from(h) * ROUTER_WEIGHT_HEAD_LAYER_BYTES;
                                let file_offset = s1_hdr.file_offset(&rw_name, inner_w)?;
                                let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                                cursor = arena_offset
                                    .checked_add(ROUTER_WEIGHT_HEAD_LAYER_BYTES)
                                    .ok_or_else(|| DitError::InvalidArgument("router arena overflow".into()))?;
                                router_bytes += ROUTER_WEIGHT_HEAD_LAYER_BYTES;
                                per_head_rw.push(arena_offset);
                                entries.push(ArenaWeightEntry {
                                    key: format!("L{layer}.h{h}.router.weight"),
                                    source_tensor_name: rw_name.clone(),
                                    source_inner_offset: inner_w,
                                    shard_index: 1,
                                    shard_name: s1_name.clone(),
                                    dtype: SafetensorsDType::F32,
                                    shape: vec![256, 512],
                                    file_offset,
                                    byte_len: ROUTER_WEIGHT_HEAD_LAYER_BYTES,
                                    arena_offset,
                                    storage_kind: WeightStorageKind::Shard1RouterF32,
                                    layer_idx: Some(shard_idx),
                                });
                                raw_extents.push(ArenaCopyExtent {
                                    shard_index: 1,
                                    shard_name: s1_name.clone(),
                                    file_offset,
                                    arena_offset,
                                    byte_len: ROUTER_WEIGHT_HEAD_LAYER_BYTES,
                                    validate_ue4m3_scales: false,
                                });
                            }
                            for &h in owned_heads {
                                let inner_b = u64::from(h) * ROUTER_BIAS_HEAD_LAYER_BYTES;
                                let file_offset = s1_hdr.file_offset(&rb_name, inner_b)?;
                                let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                                cursor = arena_offset
                                    .checked_add(ROUTER_BIAS_HEAD_LAYER_BYTES)
                                    .ok_or_else(|| DitError::InvalidArgument("router bias overflow".into()))?;
                                router_bytes += ROUTER_BIAS_HEAD_LAYER_BYTES;
                                per_head_rb.push(arena_offset);
                                entries.push(ArenaWeightEntry {
                                    key: format!("L{layer}.h{h}.router.expert_bias"),
                                    source_tensor_name: rb_name.clone(),
                                    source_inner_offset: inner_b,
                                    shard_index: 1,
                                    shard_name: s1_name.clone(),
                                    dtype: SafetensorsDType::F32,
                                    shape: vec![256],
                                    file_offset,
                                    byte_len: ROUTER_BIAS_HEAD_LAYER_BYTES,
                                    arena_offset,
                                    storage_kind: WeightStorageKind::Shard1RouterF32,
                                    layer_idx: Some(shard_idx),
                                });
                                raw_extents.push(ArenaCopyExtent {
                                    shard_index: 1,
                                    shard_name: s1_name.clone(),
                                    file_offset,
                                    arena_offset,
                                    byte_len: ROUTER_BIAS_HEAD_LAYER_BYTES,
                                    validate_ue4m3_scales: false,
                                });
                            }
                        }
                    }

                    for (idx, &h) in owned_heads.iter().enumerate() {
                        head_layouts.push(HeadArenaLayout {
                            rank,
                            layer_idx: shard_idx,
                            global_head_id: h,
                            part_idx: h / 2,
                            half_idx: h % 2,
                            w_gate_up_qweight_offset: per_head_gu_q[idx],
                            w_gate_up_scales_offset: per_head_gu_s[idx],
                            w_down_qweight_offset: per_head_dn_q[idx],
                            w_down_scales_offset: per_head_dn_s[idx],
                            router_weight_offset: per_head_rw[idx],
                            router_bias_offset: per_head_rb[idx],
                        });
                    }
                }
            }

            // --- Section C (Spark optional Shard-1 attention slice when `spark_attn_heads > 0`) ---
            if matches!(rank, DeviceRank::Spark(_)) && !attn_q_heads.is_empty() {
                let q0 = attn_q_heads[0];
                let q_count = attn_q_heads.len();
                let kv0 = attn_kv_heads[0];
                let kv_count = attn_kv_heads.len();
                let q_dim_total = NUM_HEADS_Q * HEAD_DIM; // 8192
                let kv_dim_total = NUM_HEADS_KV * HEAD_DIM; // 1024
                let qkv_dim_total = q_dim_total + 2 * kv_dim_total; // 10240

                for layer in 0..NUM_LAYERS {
                    let attn_m = if is_mm_layer(layer) { NUM_MODALITIES } else { 1 };
                    let p = format!("block.layers.{layer}.attention");

                    // 1. Per-Q-head sinks slice (`F32 [q_count]`)
                    {
                        let tname = format!("{p}.sinks");
                        let inner_off = (q0 as u64) * 4;
                        let byte_len = (q_count as u64) * 4;
                        let file_offset = s1_hdr.file_offset(&tname, inner_off)?;
                        let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        cursor = arena_offset + byte_len;
                        spark_attn_bytes += byte_len;
                        entries.push(ArenaWeightEntry {
                            key: format!("L{layer}.spark_attn.sinks"),
                            source_tensor_name: tname,
                            source_inner_offset: inner_off,
                            shard_index: 1,
                            shard_name: s1_name.clone(),
                            dtype: SafetensorsDType::F32,
                            shape: vec![q_count],
                            file_offset,
                            byte_len,
                            arena_offset,
                            storage_kind: WeightStorageKind::Shard1SparkAttentionSlice,
                            layer_idx: Some(layer as u16),
                        });
                        raw_extents.push(ArenaCopyExtent {
                            shard_index: 1,
                            shard_name: s1_name.clone(),
                            file_offset,
                            arena_offset,
                            byte_len,
                            validate_ue4m3_scales: false,
                        });
                    }

                    // 2. Q/K RMSNorm weights (`F32 [attn_m * 128]`)
                    for norm_name in ["q_norm.weight", "k_norm.weight"] {
                        let tname = format!("{p}.{norm_name}");
                        let entry = s1_hdr.tensors.get(&tname).ok_or_else(|| {
                            DitError::InvalidArgument(format!("missing {tname}"))
                        })?;
                        let byte_len = entry.byte_len();
                        let file_offset = s1_hdr.file_offset(&tname, 0)?;
                        let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        cursor = arena_offset + byte_len;
                        spark_attn_bytes += byte_len;
                        entries.push(ArenaWeightEntry {
                            key: format!("L{layer}.spark_attn.{norm_name}"),
                            source_tensor_name: tname,
                            source_inner_offset: 0,
                            shard_index: 1,
                            shard_name: s1_name.clone(),
                            dtype: SafetensorsDType::F32,
                            shape: entry.shape.clone(),
                            file_offset,
                            byte_len,
                            arena_offset,
                            storage_kind: WeightStorageKind::Shard1SparkAttentionSlice,
                            layer_idx: Some(layer as u16),
                        });
                        raw_extents.push(ArenaCopyExtent {
                            shard_index: 1,
                            shard_name: s1_name.clone(),
                            file_offset,
                            arena_offset,
                            byte_len,
                            validate_ue4m3_scales: false,
                        });
                    }

                    // 3. Per-modality contiguous Q-head `linear_g` & Q/K/V `linear_qkv` slices
                    let g_tname = format!("{p}.linear_g.weight");
                    let qkv_tname = format!("{p}.linear_qkv.weight");
                    let g_row_bytes = (HIDDEN_SIZE as u64) * 4;
                    let qkv_row_bytes = (HIDDEN_SIZE as u64) * 2;
                    for m in 0..attn_m {
                        // linear_g slice [q_count, 6144] F32
                        let g_inner = ((m * NUM_HEADS_Q + q0) as u64) * g_row_bytes;
                        let g_len = (q_count as u64) * g_row_bytes;
                        let g_foff = s1_hdr.file_offset(&g_tname, g_inner)?;
                        let g_aoff = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        cursor = g_aoff + g_len;
                        spark_attn_bytes += g_len;
                        entries.push(ArenaWeightEntry {
                            key: format!("L{layer}.spark_attn.m{m}.linear_g"),
                            source_tensor_name: g_tname.clone(),
                            source_inner_offset: g_inner,
                            shard_index: 1,
                            shard_name: s1_name.clone(),
                            dtype: SafetensorsDType::F32,
                            shape: vec![q_count, HIDDEN_SIZE],
                            file_offset: g_foff,
                            byte_len: g_len,
                            arena_offset: g_aoff,
                            storage_kind: WeightStorageKind::Shard1SparkAttentionSlice,
                            layer_idx: Some(layer as u16),
                        });
                        raw_extents.push(ArenaCopyExtent {
                            shard_index: 1,
                            shard_name: s1_name.clone(),
                            file_offset: g_foff,
                            arena_offset: g_aoff,
                            byte_len: g_len,
                            validate_ue4m3_scales: false,
                        });

                        // linear_qkv Q, K, V contiguous row blocks for modality m
                        let qkv_blocks: [(&str, usize, usize); 3] = [
                            ("q", m * qkv_dim_total + q0 * HEAD_DIM, q_count * HEAD_DIM),
                            (
                                "k",
                                m * qkv_dim_total + q_dim_total + kv0 * HEAD_DIM,
                                kv_count * HEAD_DIM,
                            ),
                            (
                                "v",
                                m * qkv_dim_total + q_dim_total + kv_dim_total + kv0 * HEAD_DIM,
                                kv_count * HEAD_DIM,
                            ),
                        ];
                        for (tag, row_start, row_cnt) in qkv_blocks {
                            let inner = (row_start as u64) * qkv_row_bytes;
                            let len = (row_cnt as u64) * qkv_row_bytes;
                            let foff = s1_hdr.file_offset(&qkv_tname, inner)?;
                            let aoff = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                            cursor = aoff + len;
                            spark_attn_bytes += len;
                            entries.push(ArenaWeightEntry {
                                key: format!("L{layer}.spark_attn.m{m}.linear_{tag}"),
                                source_tensor_name: qkv_tname.clone(),
                                source_inner_offset: inner,
                                shard_index: 1,
                                shard_name: s1_name.clone(),
                                dtype: SafetensorsDType::BF16,
                                shape: vec![row_cnt, HIDDEN_SIZE],
                                file_offset: foff,
                                byte_len: len,
                                arena_offset: aoff,
                                storage_kind: WeightStorageKind::Shard1SparkAttentionSlice,
                                layer_idx: Some(layer as u16),
                            });
                            raw_extents.push(ArenaCopyExtent {
                                shard_index: 1,
                                shard_name: s1_name.clone(),
                                file_offset: foff,
                                arena_offset: aoff,
                                byte_len: len,
                                validate_ue4m3_scales: false,
                            });
                        }
                    }
                }
            }

            let total_arena_bytes = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let payload_sum = shard1_bytes + routed_nvfp4_bytes + router_bytes + spark_attn_bytes;
            let alignment_padding_bytes = total_arena_bytes.saturating_sub(payload_sum);
            let coalesced_extents = coalesce_arena_extents(raw_extents)?;

            let dev_plan = DeviceWeightArenaPlan {
                rank,
                owned_moe_heads: owned_heads.clone(),
                head_mask: head_assignment.head_mask_for(rank),
                owned_attn_q_heads: attn_q_heads.clone(),
                owned_attn_kv_heads: attn_kv_heads.clone(),
                entries,
                head_layouts,
                shard1_bytes,
                routed_nvfp4_bytes,
                router_bytes,
                spark_attn_bytes,
                alignment_padding_bytes,
                total_arena_bytes,
                nvfp4_weight_scale_2: (1.0 / GLOBAL_GAIN) as f32,
                nvfp4_global_gain: GLOBAL_GAIN as f32,
                coalesced_extents,
            };
            dev_plan.verify_disjoint_and_aligned()?;

            // --- Build exact named-owner `DeviceMemoryLedger` (`other_bytes == 0`) BEFORE allocation ---
            let ledger = match rank {
                DeviceRank::Rtx(r) => {
                    let mut l = DeviceMemoryLedger::new(format!("rtx{r}"), req.rtx_usable_bytes);
                    l.charge("cuda_context_and_modules", MemoryCategory::Runtime, 1536 * MIB)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    l.charge(
                        "magi2/weights/static_arena",
                        MemoryCategory::Weights,
                        dev_plan.total_arena_bytes,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                    let s_loc = geometry.local_tokens_per_rtx;
                    let t_valid = geometry.valid_tokens;
                    l.charge(
                        "magi2/act/residual_4stream_x2",
                        MemoryCategory::Activations,
                        s_loc * 2 * 4 * 6144 * 2,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    l.charge(
                        "magi2/act/branch_io",
                        MemoryCategory::Activations,
                        s_loc * 3 * 6144 * 2,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    l.charge(
                        "magi2/act/attn_qkv_and_out",
                        MemoryCategory::Activations,
                        s_loc * (10240 + 8192) * 2,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    if req.rtx_count == 2 {
                        l.charge(
                            "magi2/act/ulysses_p2p_staging",
                            MemoryCategory::Transport,
                            s_loc * (10240 + 8192) * 2,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    }
                    let h_q_loc = attn_q_heads.len().max(1) as u64;
                    l.charge(
                        "magi2/act/attn_aux",
                        MemoryCategory::Activations,
                        s_loc * (96 * 4 + 64 * 4 + 20 * 2) + t_valid * h_q_loc * 4,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let mm_chunk_bytes = DEFAULT_MM_MLP_CHUNK * 32_768 * 2;
                    let wave_buf_bytes =
                        u64::from(waves.max_rows_per_rtx_wave) * (8192 * 2 + 8192 * 2 + 4096 * 2 + 4096 * 2);
                    l.charge(
                        "magi2/act/mlp_moe_union",
                        MemoryCategory::Workspace,
                        mm_chunk_bytes.max(wave_buf_bytes).max(2 * GIB),
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                    let h_spark = u64::from(head_assignment.heads_spark);
                    let rdma_ring_bytes = if h_spark > 0 {
                        let per_slot = u64::from(waves.max_rows_per_rtx_wave)
                            * h_spark
                            * M2AF_BF16_HEAD_ROW_BYTES
                            + u64::from(req.spark_count) * M2AF_FRAMING_BYTES;
                        2 * u64::from(M2AF_RING_DEPTH) * per_slot
                    } else {
                        0
                    };
                    l.charge("magi2/rdma/wave_rings", MemoryCategory::Transport, rdma_ring_bytes)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                    let edit_bytes =
                        (geometry.video_tokens * 48 * 4 + geometry.audio_tokens * 64 * 4) * 3;
                    l.charge(
                        "magi2/seq_and_edit_state",
                        MemoryCategory::Activations,
                        edit_bytes,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                    if !owned_heads.is_empty() {
                        let local_scratch =
                            required_scratch_bytes(req.wave_cap, owned_heads.len() as u8)?;
                        l.charge(
                            "magi2/moe/rtx_local_scratch",
                            MemoryCategory::Workspace,
                            local_scratch,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        l.charge(
                            "magi2/moe/device_status",
                            MemoryCategory::Workspace,
                            MAGI_MOE_WEIGHT_ALIGN,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    }
                    if r == 0 && req.companion_mode == CompanionMode::Rtx0Staged {
                        l.charge(
                            "magi2/companion/rtx0_vaes",
                            MemoryCategory::Companion,
                            COMPANION_VAES_WEIGHT_BYTES,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    }
                    l
                }
                DeviceRank::Spark(s) => {
                    let mut l = DeviceMemoryLedger::new(format!("spark{s}"), req.spark_usable_bytes);
                    l.charge("cuda_context_and_os_floor", MemoryCategory::Runtime, 2 * GIB)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    l.charge(
                        "magi2/weights/static_arena",
                        MemoryCategory::Weights,
                        dev_plan.total_arena_bytes,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    if !owned_heads.is_empty() {
                        let h_owned = owned_heads.len() as u8;
                        let scratch = required_scratch_bytes(req.wave_cap, h_owned)?;
                        let per_slot = u64::from(req.wave_cap)
                            .checked_mul(u64::from(h_owned))
                            .and_then(|v| v.checked_mul(M2AF_BF16_HEAD_ROW_BYTES))
                            .and_then(|v| {
                                v.checked_add(u64::from(req.rtx_count) * M2AF_FRAMING_BYTES)
                            })
                            .ok_or_else(|| DitError::InvalidArgument("spark io_slots overflow".into()))?;
                        let io_slots = 2u64
                            .checked_mul(u64::from(M2AF_RING_DEPTH))
                            .and_then(|v| v.checked_mul(per_slot))
                            .ok_or_else(|| DitError::InvalidArgument("spark io_slots overflow".into()))?;
                        l.charge("magi2/moe/wave_scratch", MemoryCategory::Workspace, scratch)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        l.charge(
                            "magi2/moe/device_status",
                            MemoryCategory::Workspace,
                            MAGI_MOE_WEIGHT_ALIGN,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        l.charge("magi2/rdma/io_slots", MemoryCategory::Transport, io_slots)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    }
                    if !attn_q_heads.is_empty() {
                        // Spark-distributed attention activation workspace: full-seq Q/K/V/O for assigned heads
                        let q_ws = geometry.valid_tokens * (attn_q_heads.len() as u64) * 128 * 2 * 2;
                        let kv_ws = geometry.valid_tokens * (attn_kv_heads.len() as u64) * 128 * 2 * 2;
                        l.charge(
                            "magi2/spark_attn/workspace",
                            MemoryCategory::Workspace,
                            q_ws + kv_ws,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    }
                    if req.companion_mode == CompanionMode::Spark0And1 {
                        if s == 0 {
                            l.charge(
                                "magi2/companion/qwen35_fp8_l0_61",
                                MemoryCategory::Companion,
                                COMPANION_QWEN35_WEIGHT_BYTES,
                            )
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                            l.charge(
                                "magi2/companion/qwen35_scratch",
                                MemoryCategory::Workspace,
                                COMPANION_QWEN35_SCRATCH_BYTES,
                            )
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        } else if s == 1 {
                            l.charge(
                                "magi2/companion/vaes_weights",
                                MemoryCategory::Companion,
                                COMPANION_VAES_WEIGHT_BYTES,
                            )
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                            l.charge(
                                "magi2/companion/vaes_scratch",
                                MemoryCategory::Workspace,
                                COMPANION_VAES_SCRATCH_BYTES,
                            )
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        }
                    }
                    l
                }
            };

            ledger
                .validate_fits()
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let total_used = ledger
                .total_bytes()
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let rec = ledger
                .reconcile(total_used)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            if !rec.ok || rec.other_bytes != 0 {
                return Err(DitError::InvalidArgument(format!(
                    "memory ledger reconciliation failed on {}: other_bytes={}",
                    ledger.device, rec.other_bytes
                )));
            }

            devices.insert(rank, dev_plan);
            ledgers.insert(rank, ledger);
        }

        // --- Cluster-wide 100% tensor & byte coverage audit ---
        let mut unowned_tensors = Vec::new();
        let mut shard1_tensors_covered = 0usize;
        let mut routed_tensors_covered = 0usize;

        for (tensor_name, shard_file) in &bundle.index.weight_map {
            let shard_idx: u16 = if shard_file == &s1_name {
                1
            } else {
                parse_layer_from_name(tensor_name).ok_or_else(|| {
                    DitError::InvalidArgument(format!("cannot parse layer from {tensor_name}"))
                })?
            };
            let hdr = bundle.headers.get(&shard_idx).ok_or_else(|| {
                DitError::InvalidArgument(format!("missing shard {shard_idx} in bundle"))
            })?;
            let expected_len = hdr
                .tensors
                .get(tensor_name)
                .ok_or_else(|| {
                    DitError::InvalidArgument(format!("missing {tensor_name} in shard {shard_idx}"))
                })?
                .byte_len();

            let is_covered = match covered_byte_spans.get(tensor_name) {
                Some(spans) => spans_cover_full_range(spans, expected_len),
                None => false,
            };
            if !is_covered {
                // Note: if `omit_unused_rtx_routers` omitted Shard-1 routers on RTX, Sparks still
                // cover all 16 heads across Spark0..N! Check Spark router spans too.
                let spark_router_covered = is_shard1_router_tensor(tensor_name)
                    && check_router_spans_across_devices(&devices, tensor_name, expected_len);
                if !spark_router_covered {
                    unowned_tensors.push(tensor_name.clone());
                    continue;
                }
            }
            if shard_idx == 1 {
                shard1_tensors_covered += 1;
            } else {
                routed_tensors_covered += 1;
            }
        }

        let total_unique_routed_nvfp4_bytes_across_cluster: u64 = devices
            .values()
            .map(|d| d.routed_nvfp4_bytes)
            .sum();

        let quantized_persistent_storage_verified = devices.values().all(|d| {
            d.entries.iter().all(|e| {
                if e.shard_index >= 2 {
                    e.dtype == SafetensorsDType::U8
                        && matches!(
                            e.storage_kind,
                            WeightStorageKind::PackedNvfp4Qweight
                                | WeightStorageKind::PackedNvfp4ScalesSwizzled
                        )
                } else {
                    true
                }
            })
        }) && total_unique_routed_nvfp4_bytes_across_cluster == ROUTED_TOTAL_BYTES;

        if !quantized_persistent_storage_verified {
            return Err(DitError::InvalidArgument(
                "quantized persistent storage invariant failed for Shards 2..=37".into(),
            ));
        }

        let audit = ArenaCoverageAudit {
            total_shards_verified: bundle.headers.len(),
            total_index_tensors: bundle.index.weight_map.len(),
            shard1_tensors_covered,
            routed_tensors_covered,
            unowned_tensors,
            total_checkpoint_payload_bytes: TOTAL_CHECKPOINT_PAYLOAD_BYTES,
            total_unique_routed_nvfp4_bytes_across_cluster,
            quantized_persistent_storage_verified,
            all_device_arenas_disjoint: true,
            all_ledgers_zero_other_bytes: true,
        };

        if !audit.unowned_tensors.is_empty() {
            return Err(DitError::InvalidArgument(format!(
                "{} unowned checkpoint tensors (first: {})",
                audit.unowned_tensors.len(),
                audit.unowned_tensors[0]
            )));
        }

        // Exact sanity checks on canonical counts
        debug_assert_eq!(audit.total_shards_verified, usize::from(NUM_SHARDS));
        debug_assert_eq!(audit.total_index_tensors, TOTAL_INDEX_TENSOR_COUNT);
        debug_assert_eq!(audit.shard1_tensors_covered, SHARD1_TENSOR_COUNT);
        debug_assert_eq!(audit.routed_tensors_covered, ROUTED_TENSOR_COUNT);
        debug_assert_eq!(
            devices
                .values()
                .map(|d| d.owned_moe_heads.len())
                .sum::<usize>(),
            NUM_MOE_HEADS
        );
        debug_assert_eq!(
            devices
                .values()
                .map(|d| d.head_layouts.len())
                .sum::<usize>(),
            NUM_MOE_LAYERS * NUM_MOE_HEADS
        );

        let _ = (ROUTED_HEAD_ALL_LAYERS_BYTES, ROUTER_HEAD_ALL_LAYERS_BYTES, ROUTER_ALL_HEADS_ALL_LAYERS_BYTES, SHARD1_PAYLOAD_BYTES);

        Ok(Self {
            header_digest_sha256: bundle.header_digest_sha256.clone(),
            head_assignment,
            devices,
            ledgers,
            audit,
        })
    }
}

fn spans_cover_full_range(spans: &[(u64, u64)], total_len: u64) -> bool {
    if spans.is_empty() {
        return total_len == 0;
    }
    let mut sorted = spans.to_vec();
    sorted.sort_by_key(|&(s, e)| (s, e));
    let mut covered_end = 0u64;
    for (s, e) in sorted {
        if s > covered_end {
            return false;
        }
        covered_end = covered_end.max(e);
    }
    covered_end >= total_len
}

fn check_router_spans_across_devices(
    devices: &BTreeMap<DeviceRank, DeviceWeightArenaPlan>,
    tensor_name: &str,
    expected_len: u64,
) -> bool {
    let mut spans = Vec::new();
    for dev in devices.values() {
        for e in &dev.entries {
            if e.source_tensor_name == tensor_name {
                spans.push((e.source_inner_offset, e.source_inner_offset + e.byte_len));
            }
        }
    }
    spans_cover_full_range(&spans, expected_len)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamLoadStats {
    pub extents_streamed: usize,
    pub payload_bytes_loaded: u64,
    pub ue4m3_scale_bytes_verified: u64,
    pub shards_touched: usize,
}

/// Streams every coalesced extent of a `DeviceWeightArenaPlan` into a single preplanned device
/// (or host) arena using a bounded chunk buffer (`chunk_bytes`, e.g., `16 MiB` — never allocates
/// a 35 GiB or 277 GiB host buffer!), verifying UE4M3FN scales `< 0x7F` on the fly.
pub fn stream_device_arena<F>(
    plan: &DeviceWeightArenaPlan,
    checkpoint_dir: &Path,
    chunk_bytes: usize,
    mut write_slice: F,
) -> Result<StreamLoadStats, DitError>
where
    F: FnMut(u64, &[u8]) -> Result<(), DitError>,
{
    let model_dir = resolve_checkpoint_dir(checkpoint_dir)?;
    let chunk_cap = chunk_bytes.max(64 * 1024);
    let mut buf = vec![0u8; chunk_cap];
    let mut open_shard: Option<(u16, File)> = None;
    let mut shards_seen = BTreeSet::new();
    let mut payload_bytes_loaded = 0u64;
    let mut ue4m3_scale_bytes_verified = 0u64;

    for ext in &plan.coalesced_extents {
        let need_open = match &open_shard {
            Some((idx, _)) => *idx != ext.shard_index,
            None => true,
        };
        if need_open {
            let f = File::open(model_dir.join(&ext.shard_name))?;
            open_shard = Some((ext.shard_index, f));
            shards_seen.insert(ext.shard_index);
        }
        let (_, file) = open_shard.as_mut().unwrap();
        file.seek(SeekFrom::Start(ext.file_offset))?;

        let mut remaining = ext.byte_len;
        let mut off = ext.arena_offset;
        while remaining > 0 {
            let take = (remaining as usize).min(buf.len());
            file.read_exact(&mut buf[..take])?;
            if ext.validate_ue4m3_scales {
                if let Some((bad_idx, &bad_val)) =
                    buf[..take].iter().enumerate().find(|(_, &v)| v >= 0x7F)
                {
                    return Err(DitError::InvalidArgument(format!(
                        "invalid UE4M3FN scale byte 0x{bad_val:02x} in {} at arena offset {}",
                        ext.shard_name,
                        off + bad_idx as u64
                    )));
                }
                ue4m3_scale_bytes_verified += take as u64;
            }
            write_slice(off, &buf[..take])?;
            off = off
                .checked_add(take as u64)
                .ok_or_else(|| DitError::InvalidArgument("stream offset overflow".into()))?;
            remaining -= take as u64;
            payload_bytes_loaded += take as u64;
        }
    }

    Ok(StreamLoadStats {
        extents_streamed: plan.coalesced_extents.len(),
        payload_bytes_loaded,
        ue4m3_scale_bytes_verified,
        shards_touched: shards_seen.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_37_shard_plan_covers_100pct_tensors_with_zero_other_bytes_and_spark_attn() {
        let bundle = CheckpointHeaderBundle::from_synthetic_canonical().unwrap();

        // 1. 4+12 (2x RTX + 6 Sparks) with spark_attn_heads = 0
        let req_412 = ClusterArenaRequest::default();
        let plan_412 = ClusterWeightArenaPlan::plan(&bundle, &req_412).unwrap();
        assert_eq!(plan_412.audit.total_shards_verified, 37);
        assert_eq!(plan_412.audit.total_index_tensors, 1936);
        assert_eq!(plan_412.audit.shard1_tensors_covered, 784);
        assert_eq!(plan_412.audit.routed_tensors_covered, 1152);
        assert!(plan_412.audit.unowned_tensors.is_empty());
        assert!(plan_412.audit.quantized_persistent_storage_verified);
        assert!(plan_412.audit.all_device_arenas_disjoint);
        assert!(plan_412.audit.all_ledgers_zero_other_bytes);

        // Verify RTX0 & RTX1 single arena sizes: 34.81 GiB Shard 1 + 30.375 GiB local NVFP4 = ~65.18 GiB!
        for r in 0..2 {
            let d = &plan_412.devices[&DeviceRank::Rtx(r)];
            assert_eq!(d.owned_moe_heads.len(), 2);
            assert_eq!(d.shard1_bytes, SHARD1_PAYLOAD_BYTES);
            assert_eq!(d.routed_nvfp4_bytes, 2 * ROUTED_HEAD_ALL_LAYERS_BYTES);
            let arena_gib = d.total_arena_bytes as f64 / GIB as f64;
            assert!(
                arena_gib > 65.1 && arena_gib < 65.3,
                "rtx{r} arena expected ~65.18 GiB, got {arena_gib:.3} GiB"
            );
            // Verify head records build cleanly with 256B alignment from single base pointer!
            let recs = d.build_head_records(0x1_0000_0000, 2).unwrap();
            assert_eq!(recs.len(), 2);
            assert_eq!(recs[0].w_gate_up_qweight_ptr % 256, 0);
            assert_eq!(recs[0].router_weight_ptr % 256, 0);
        }

        // Verify Spark0..5 single arena sizes: 30.375 GiB NVFP4 + 36.07 MiB routers!
        for s in 0..6 {
            let d = &plan_412.devices[&DeviceRank::Spark(s)];
            assert_eq!(d.owned_moe_heads.len(), 2);
            assert_eq!(d.routed_nvfp4_bytes, 2 * ROUTED_HEAD_ALL_LAYERS_BYTES);
            assert_eq!(d.router_bytes, 2 * ROUTER_HEAD_ALL_LAYERS_BYTES);
            assert_eq!(d.spark_attn_bytes, 0);
            let ledger = &plan_412.ledgers[&DeviceRank::Spark(s)];
            assert!(ledger.total_bytes().unwrap() <= DEFAULT_SPARK_USABLE_BYTES);
            assert_eq!(
                ledger
                    .reconcile(ledger.total_bytes().unwrap())
                    .unwrap()
                    .other_bytes,
                0
            );
        }

        // 2. 4+12 with Spark-distributed attention offload (`spark_attn_heads = 32`: 4 KV groups on Sparks 0..3!)
        let mut req_attn = ClusterArenaRequest::default();
        req_attn.spark_attn_heads = 32;
        let plan_attn = ClusterWeightArenaPlan::plan(&bundle, &req_attn).unwrap();
        assert_eq!(plan_attn.audit.shard1_tensors_covered, 784);
        assert_eq!(plan_attn.audit.routed_tensors_covered, 1152);
        for s in 0..4 {
            let d = &plan_attn.devices[&DeviceRank::Spark(s)];
            assert_eq!(d.owned_attn_q_heads.len(), 8);
            assert_eq!(d.owned_attn_kv_heads.len(), 1);
            assert!(d.spark_attn_bytes > 500 * MIB);
            assert!(plan_attn.ledgers[&DeviceRank::Spark(s)].total_bytes().unwrap() <= DEFAULT_SPARK_USABLE_BYTES);
        }
        for s in 4..6 {
            let d = &plan_attn.devices[&DeviceRank::Spark(s)];
            assert!(d.owned_attn_q_heads.is_empty());
            assert_eq!(d.spark_attn_bytes, 0);
        }

        // 3. 0+16 (1x RTX + 6 Sparks, omit_unused_rtx_routers = true) still covers 100% of 1,936 tensors!
        let mut req_016 = ClusterArenaRequest::default();
        req_016.rtx_count = 1;
        req_016.heads_rtx = 0;
        req_016.omit_unused_rtx_routers = true;
        let plan_016 = ClusterWeightArenaPlan::plan(&bundle, &req_016).unwrap();
        assert_eq!(plan_016.audit.shard1_tensors_covered, 784);
        assert_eq!(plan_016.audit.routed_tensors_covered, 1152);
        assert!(plan_016.audit.unowned_tensors.is_empty());
        assert_eq!(
            plan_016.devices[&DeviceRank::Rtx(0)].shard1_bytes,
            SHARD1_PAYLOAD_BYTES - ROUTER_ALL_HEADS_ALL_LAYERS_BYTES
        );
    }

    #[test]
    fn real_mounted_rba_magi2_nvfp4_37_shard_header_only_arena_and_ledger_audit() {
        let hub_path = Path::new(DEFAULT_HF_MAGI2_HUB_DIR);
        if !hub_path.exists() {
            eprintln!(
                "[SKIP] Real RBA-MAGI-2-NVFP4 mount {} not present on this host",
                hub_path.display()
            );
            return;
        }
        let resolved = resolve_checkpoint_dir(hub_path)
            .expect("resolve real HF RBA-MAGI-2-NVFP4 snapshot");
        let bundle = CheckpointHeaderBundle::from_checkpoint_dir(&resolved)
            .expect("header-only parse of all 37 real safetensors shards must succeed");

        assert_eq!(bundle.headers.len(), 37);
        assert_eq!(bundle.index.weight_map.len(), 1936);
        assert!(bundle.audio_latent_stats_verified);

        // Verify canonical 4+12 (2x RTX PRO 6000 96 GiB + 6x GB10 Spark 121 GiB) with spark_attn_heads=0 & 32!
        for spark_attn_heads in [0u8, 32u8] {
            let mut req = ClusterArenaRequest::default();
            req.spark_attn_heads = spark_attn_heads;
            let plan = ClusterWeightArenaPlan::plan(&bundle, &req).unwrap_or_else(|e| {
                panic!("real 4+12 (spark_attn_heads={spark_attn_heads}) plan failed: {e}")
            });
            assert_eq!(plan.audit.total_shards_verified, 37);
            assert_eq!(plan.audit.total_index_tensors, 1936);
            assert_eq!(plan.audit.shard1_tensors_covered, 784);
            assert_eq!(plan.audit.routed_tensors_covered, 1152);
            assert!(plan.audit.unowned_tensors.is_empty());
            assert!(plan.audit.quantized_persistent_storage_verified);
            assert!(plan.audit.all_device_arenas_disjoint);
            assert!(plan.audit.all_ledgers_zero_other_bytes);
            assert_eq!(
                plan.audit.total_unique_routed_nvfp4_bytes_across_cluster,
                ROUTED_TOTAL_BYTES
            );

            // Verify every file extent stays strictly inside the actual real file length on disk!
            for dev in plan.devices.values() {
                for ext in &dev.coalesced_extents {
                    let meta = fs::metadata(resolved.join(&ext.shard_name)).unwrap();
                    assert!(
                        ext.file_offset + ext.byte_len <= meta.len(),
                        "{}: extent {} [{}..{}) exceeds real file len {}",
                        dev.rank,
                        ext.shard_name,
                        ext.file_offset,
                        ext.file_offset + ext.byte_len,
                        meta.len()
                    );
                }
            }
            for (rank, ledger) in &plan.ledgers {
                let used = ledger.total_bytes().unwrap();
                let rec = ledger.reconcile(used).unwrap();
                assert_eq!(rec.other_bytes, 0, "non-zero other_bytes on {rank}");
                assert!(used <= ledger.capacity_bytes, "{rank} exceeded budget");
            }
        }

        // Also verify 0+16 (1x RTX + 6 Sparks) on the real 37-shard headers!
        let mut req_016 = ClusterArenaRequest::default();
        req_016.rtx_count = 1;
        req_016.heads_rtx = 0;
        let plan_016 = ClusterWeightArenaPlan::plan(&bundle, &req_016).unwrap();
        assert_eq!(plan_016.audit.shard1_tensors_covered, 784);
        assert_eq!(plan_016.audit.routed_tensors_covered, 1152);
        assert!(plan_016.audit.unowned_tensors.is_empty());
    }
}
