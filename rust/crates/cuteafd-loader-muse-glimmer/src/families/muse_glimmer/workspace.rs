//! Exact per-rank Stage B workspace sizing and SparkInfer AOT program naming
//! for Muse-Glimmer-1.5-30B. Shared between offline/startup admission
//! (`plan/admission.rs`) and runtime allocation (`cuteafd-family-muse-glimmer`)
//! so `other_bytes == 0` holds by construction across TP1/TP2 and every KV format.
use super::{Config, KvLayout, Layer, MuseKvFormats, PAGE_ROWS};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{
    BmsLaunchRows, BmsPreparedSealBanks, BmsStaging, GqaRowServingLayout as Format,
};

/// Compiled per-row split-K ceiling for full-attention decode/verify kernels.
pub const DECODE_MAX_SPLITS: usize = 32;
/// Key tokens per split-K chunk in full & SWA decode/verify kernels.
pub const DECODE_SPLIT_CHUNK: usize = 1024;
/// Compiled per-row split-K ceiling for SWA decode/verify (`ceil(2048 / 1024) = 2`).
pub const SWA_DECODE_MAX_SPLITS: usize = 2;
/// Compiled max decode row capacity of `attention_full_decode`.
pub const DEFAULT_DECODE_MAX_ROWS: usize = 512;
/// Head dimension (D=128) and split-half RoPE frequency pairs (64).
pub const HEAD_DIM: usize = 128;
pub const ROPE_HALF_DIM: usize = 64;
/// `size_of::<cuteafd_ffi::muse_glimmer::Row>()` (16 B: token, slot, media ptr).
pub const ROW_DESCRIPTOR_BYTES: usize = 16;
/// `size_of::<cuteafd_ffi::decode_step::DecodeStepHeader>()` (16 B for `<= 128` decode rows).
pub const STEP_HEADER_BYTES: usize = 16;
/// `size_of::<cuteafd_ffi::decode_step::DecodeStepStripeHeader>()` (48 B for `129..=512` decode rows).
pub const EXTENDED_STEP_HEADER_BYTES: usize = cuteafd_ffi::DECODE_STEP_EXTENDED_HEADER_BYTES;

/// Exact SparkInfer split-K attention scratch bytes for `heads` query heads,
/// `rows` decode rows, and `max_splits` splits. Matches
/// `b12x.integration.cuteafd.muse_glimmer.attention_scratch_bytes` byte-for-byte.
pub fn attention_scratch_bytes(heads: usize, rows: usize, max_splits: usize) -> Result<usize> {
    if max_splits <= 1 || rows == 0 {
        return Ok(1024);
    }
    let align1024 = |n: usize| -> Result<usize> {
        n.checked_add(1023)
            .map(|v| (v / 1024) * 1024)
            .context("Glimmer attention scratch alignment overflow")
    };
    let partial = rows
        .checked_mul(max_splits)
        .and_then(|n| n.checked_mul(heads))
        .and_then(|n| n.checked_mul(HEAD_DIM))
        .and_then(|n| n.checked_mul(4))
        .context("Glimmer attention partial scratch overflow")?;
    let lse = rows
        .checked_mul(max_splits)
        .and_then(|n| n.checked_mul(heads))
        .and_then(|n| n.checked_mul(4))
        .context("Glimmer attention lse scratch overflow")?;
    let total = align1024(partial)?
        .checked_add(align1024(lse)?)
        .context("Glimmer attention total scratch overflow")?;
    Ok(total.max(1024))
}

/// BMS-only per-rank workspace extents (present iff `kv.open_page.is_some()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsWorkspace {
    pub staging: BmsStaging,
    pub launch_rows_bytes: usize,
    pub seal_banks: BmsPreparedSealBanks,
    pub staging_slots_bytes: usize,
}

/// Complete per-rank non-KV, non-weight device + ordered-upload workspace extents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankWorkspace {
    pub lane_bytes: usize,
    pub attn_scratch_bytes: usize,
    pub kv_step_bytes: usize,
    pub rope_cos_bytes: usize,
    pub rope_sin_bytes: usize,
    pub metadata_bytes: usize,
    pub positions_bytes: usize,
    pub full_slots_bytes: usize,
    pub ring_slots_bytes: usize,
    pub step_slots_bytes: usize,
    pub seq_first_bytes: usize,
    pub pages_bytes: usize,
    pub step_header_bytes: usize,
    pub media_upload_bytes: usize,
    pub bms: Option<BmsWorkspace>,
}

impl RankWorkspace {
    pub fn new(
        cfg: &Config,
        kv: &KvLayout,
        world: usize,
        decode_rows: usize,
        capacity: usize,
        slots: usize,
        max_context: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2)
                && cfg.head_dim == HEAD_DIM
                && cfg.num_attention_heads % world == 0
                && cfg.intermediate_size % world == 0
                && (1..=DEFAULT_DECODE_MAX_ROWS).contains(&decode_rows)
                && capacity >= decode_rows
                && slots > 0
                && max_context > 0,
            "invalid Glimmer rank workspace parameters"
        );
        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads / world;
        let ffn = 2 * cfg.intermediate_size;
        let qkv = (3 * cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim;
        let lane_bytes = 2usize
            .checked_mul(capacity)
            .and_then(|n| n.checked_mul(3 * h + ffn.max(qkv) / world))
            .context("Glimmer lane workspace overflow")?;
        let attn_scratch_bytes = attention_scratch_bytes(heads, decode_rows, DECODE_MAX_SPLITS)?;
        let kv_step_bytes = capacity
            .checked_mul(usize::try_from(kv.sliding_record_bytes)?)
            .context("Glimmer SWA step KV workspace overflow")?;
        let rope_half_bytes = capacity
            .checked_mul(ROPE_HALF_DIM * 2)
            .context("Glimmer rotary table workspace overflow")?;
        let metadata_bytes = capacity
            .checked_mul(ROW_DESCRIPTOR_BYTES)
            .context("Glimmer metadata workspace overflow")?;
        let i64_rows = capacity
            .checked_mul(8)
            .context("Glimmer i64 step vector overflow")?;
        let i32_rows = capacity
            .checked_mul(4)
            .context("Glimmer i32 step vector overflow")?;
        let max_pages = max_context.div_ceil(PAGE_ROWS as usize);
        let pages_bytes = decode_rows
            .max(slots)
            .checked_mul(max_pages)
            .and_then(|n| n.checked_mul(4))
            .context("Glimmer page table workspace overflow")?;
        let media_upload_bytes = 2usize
            .checked_mul(capacity)
            .and_then(|n| n.checked_mul(h))
            .context("Glimmer media upload staging overflow")?;
        let full_layers = cfg
            .layer_types
            .iter()
            .filter(|&&kind| kind == Layer::FullAttention)
            .count();
        let bms = match kv.open_page {
            Some(segment) => {
                ensure!(
                    segment.layers == full_layers,
                    "Glimmer BMS open_page layer count mismatch"
                );
                let staging = BmsStaging {
                    slots,
                    layers: full_layers,
                    channels: segment.channels,
                };
                ensure!(
                    staging.bytes()? == (slots * segment.bytes()) as u64,
                    "Glimmer BMS staging total_bytes differs from open_page segment"
                );
                let launch_rows_bytes = usize::try_from(
                    BmsLaunchRows {
                        rows: capacity,
                        channels: segment.channels,
                    }
                    .bytes()?,
                )?;
                let seal_banks = BmsPreparedSealBanks::new(slots, capacity)?;
                Some(BmsWorkspace {
                    staging,
                    launch_rows_bytes,
                    seal_banks,
                    staging_slots_bytes: i32_rows,
                })
            }
            None => None,
        };
        Ok(Self {
            lane_bytes,
            attn_scratch_bytes,
            kv_step_bytes,
            rope_cos_bytes: rope_half_bytes,
            rope_sin_bytes: rope_half_bytes,
            metadata_bytes,
            positions_bytes: i64_rows,
            full_slots_bytes: i64_rows,
            ring_slots_bytes: i64_rows,
            step_slots_bytes: i64_rows,
            seq_first_bytes: i32_rows,
            pages_bytes,
            step_header_bytes: if decode_rows > 128 {
                EXTENDED_STEP_HEADER_BYTES
            } else {
                STEP_HEADER_BYTES
            },
            media_upload_bytes,
            bms,
        })
    }

    /// Total non-logits, non-trellis device workspace bytes for one rank.
    pub fn total_device_bytes(&self) -> usize {
        let base = self.lane_bytes
            + self.attn_scratch_bytes
            + self.kv_step_bytes
            + self.rope_cos_bytes
            + self.rope_sin_bytes
            + self.metadata_bytes
            + self.positions_bytes
            + self.full_slots_bytes
            + self.ring_slots_bytes
            + self.step_slots_bytes
            + self.seq_first_bytes
            + self.pages_bytes
            + self.step_header_bytes;
        let bms = self.bms.map_or(0, |b| {
            b.launch_rows_bytes
                + (b.seal_banks.prefill_bytes + b.seal_banks.commit_bytes) as usize
                + b.staging_slots_bytes
        });
        base + bms
    }

    /// Total pinned ordered-upload staging bytes for one rank.
    pub fn total_pinned_upload_bytes(&self) -> usize {
        let base = self.metadata_bytes
            + self.media_upload_bytes
            + self.rope_cos_bytes
            + self.rope_sin_bytes
            + self.positions_bytes
            + self.full_slots_bytes
            + self.ring_slots_bytes
            + self.step_slots_bytes
            + self.seq_first_bytes
            + self.pages_bytes
            + self.step_header_bytes;
        let bms = self.bms.map_or(0, |b| {
            (b.seal_banks.prefill_bytes + b.seal_banks.commit_bytes) as usize
                + b.staging_slots_bytes
        });
        base + bms
    }
}

/// Program prefix for one Muse-Glimmer TP world (`"glimmer"` TP1, `"glimmer2"` TP2).
pub fn program_prefix(world: usize) -> Result<&'static str> {
    match world {
        1 => Ok("glimmer"),
        2 => Ok("glimmer2"),
        _ => bail!("Muse-Glimmer supports TP1 or TP2, got world={world}"),
    }
}

/// Explicit KV format stem suffix matching `export_b12x_muse_glimmer_aot.py`.
pub const fn kv_program_suffix(format: Format) -> &'static str {
    match format {
        Format::Bf16 => "_kv_bf16",
        Format::Fp8 => "_kv_fp8",
        Format::I8 => "_kv_i8",
        Format::I8I4 => "_kv_i8_i4",
        Format::I4 => "_kv_i4",
        Format::I8I4m => "_kv_i8_i4m",
        Format::I4m => "_kv_i4m",
        Format::I8I4mr => "_kv_i8_i4mr",
        Format::I4mr => "_kv_i4mr",
    }
}

/// Ring-rows stem suffix (`""` for 2112, `"_r2176"` for 2176, `"_r2560"` for 2560).
pub fn ring_program_suffix(ring_rows: u64) -> Result<&'static str> {
    match ring_rows {
        2112 => Ok(""),
        2176 => Ok("_r2176"),
        2560 => Ok("_r2560"),
        _ => bail!("Muse-Glimmer supports SWA ring_rows 2112, 2176 or 2560, got {ring_rows}"),
    }
}

/// Exact set of SparkInfer AOT program names required for a Muse-Glimmer rank
/// configuration (`world`, `formats`, `ring_rows`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionProgramNames {
    pub prefix: &'static str,
    pub attn_gate: String,
    pub qk_norm_nope_full: String,
    pub qk_norm_rope_swa: String,
    pub attention_full_prefill: String,
    pub attention_full_decode: String,
    pub attention_swa_prefill: String,
    pub attention_swa_decode: String,
    pub swa_commit: String,
    pub bms_seal: Option<String>,
    pub bms_seal_from: Option<String>,
}

impl AttentionProgramNames {
    pub fn for_config(world: usize, formats: MuseKvFormats, ring_rows: u64) -> Result<Self> {
        let prefix = program_prefix(world)?;
        let full = kv_program_suffix(formats.full);
        let swa = kv_program_suffix(formats.sliding);
        let ring = ring_program_suffix(ring_rows)?;
        let (bms_seal, bms_seal_from) = match formats.full.bms_layout() {
            Some(layout) => {
                let base = layout.unrotated_sealer_base().program_suffix();
                (
                    Some(format!("{prefix}_bms_seal{base}")),
                    Some(format!("{prefix}_bms_seal_from{base}")),
                )
            }
            None => (None, None),
        };
        Ok(Self {
            prefix,
            attn_gate: format!("{prefix}_attn_gate"),
            qk_norm_nope_full: format!("{prefix}_qk_norm_nope_full{full}"),
            qk_norm_rope_swa: format!("{prefix}_qk_norm_rope_swa{swa}"),
            attention_full_prefill: format!("{prefix}_attention_full_prefill{full}"),
            attention_full_decode: format!("{prefix}_attention_full_decode{full}"),
            attention_swa_prefill: format!("{prefix}_attention_swa_prefill{swa}{ring}"),
            attention_swa_decode: format!("{prefix}_attention_swa_decode{swa}{ring}"),
            swa_commit: format!("{prefix}_swa_commit{swa}{ring}"),
            bms_seal,
            bms_seal_from,
        })
    }

    /// Exact-row programs required for every launch of this rank configuration.
    pub fn exact_names(&self) -> Vec<&str> {
        let mut out = vec![
            self.attn_gate.as_str(),
            self.qk_norm_nope_full.as_str(),
            self.qk_norm_rope_swa.as_str(),
            self.attention_full_prefill.as_str(),
            self.attention_full_decode.as_str(),
            self.attention_swa_prefill.as_str(),
            self.attention_swa_decode.as_str(),
            self.swa_commit.as_str(),
        ];
        if let Some(s) = &self.bms_seal {
            out.push(s.as_str());
        }
        if let Some(s) = &self.bms_seal_from {
            out.push(s.as_str());
        }
        out
    }

    /// Exact-row programs that have `*_live` decode twins for bucketed graphs.
    pub fn live_base_names(&self) -> [&str; 6] {
        [
            self.attn_gate.as_str(),
            self.qk_norm_nope_full.as_str(),
            self.qk_norm_rope_swa.as_str(),
            self.attention_full_decode.as_str(),
            self.attention_swa_decode.as_str(),
            self.swa_commit.as_str(),
        ]
    }

    /// All `*_live` twin names for bucketed decode/verify graphs.
    pub fn live_names(&self) -> Vec<String> {
        self.live_base_names()
            .into_iter()
            .map(cuteafd_ffi::live_program_name)
            .collect()
    }

    /// Verify that a parsed `PROGRAMS.json` manifest contains every required exact
    /// Muse-Glimmer Stage B attention/QK-norm/SWA-commit/attn-gate/BMS-seal program
    /// for this rank configuration (and, when `require_live` is true, every `*_live`
    /// twin).
    pub fn validate_manifest(
        &self,
        manifest: &serde_json::Value,
        require_live: bool,
    ) -> Result<()> {
        let programs = manifest["programs"]
            .as_array()
            .context("Glimmer manifest lacks programs array")?;
        let present: std::collections::HashSet<&str> = programs
            .iter()
            .filter_map(|p| p.get("name").and_then(serde_json::Value::as_str))
            .collect();
        let mut missing = Vec::new();
        for name in self.exact_names() {
            if !present.contains(name) {
                missing.push(name.to_owned());
            }
        }
        if require_live {
            for name in self.live_names() {
                if !present.contains(name.as_str()) {
                    missing.push(name);
                }
            }
        }
        ensure!(
            missing.is_empty(),
            "Muse-Glimmer Stage B manifest lacks required SparkInfer attention programs: {}",
            missing.join(", ")
        );
        Ok(())
    }
}
