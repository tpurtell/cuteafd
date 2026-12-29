//! GLM 5.3 Flash (glm5_next) coordinator over the exported glmf_* programs.
//!
//! Four mHC streams (BF16 `[rows, 4, H]`) run through every layer: the
//! attention site's collapse and input norm (`mhc_pre`, or the previous
//! layer's fused `mhc_post_pre`), the attention sublayer, `mhc_post_pre`
//! back into the streams and onto the FFN site, the FFN, and the next fused
//! post/pre (`mhc_post` after the last layer, then the stream-mean head).
//!
//! Attention: KDA layers keep per-sequence recurrent state (FP32, or BF16 with
//! `--kda-state bf16`, `[64, 128, 128]`) and short-conv state (the last three q/k/v inputs) in
//! slot pools, one slot per sequence shared by every KDA layer (every KDA
//! layer's pool back to back, so `glmf_kda_commit` reaches all of them in one
//! launch). A speculative verify step (`verify_spec`) leaves that state alone
//! and records each row's replay inputs; `commit` then applies the accepted
//! rows with the recurrent step's own arithmetic. MLA layers
//! keep NoPE latent records (FP8: 528 bytes) in 64-row pages, and their DSA indexer
//! keeps one FP8 key per completed 4-token pool in pool pages (64 pools per
//! page). The pooled keys are computed from the pool's BF16 keys and gates:
//! with `--index-cache keys` every token's key | gate row is kept beside its
//! record (512 B per token and MLA layer); with `--index-cache compact` only
//! the rows of each sequence's open pool are (at most three, in a per-slot
//! tail that the KDA slot regions carry, so marks and slot copies include it),
//! and a speculative step records its rows for `commit` to rebuild the tails.
//! Both give the same pooled keys bit for bit. The indexer selects every
//! earlier token up to 2051 tokens; past that the top 512 pools
//! (glmf_index_topk) expand to tokens plus the open tail pool.
//!
//! FFN: dense SwiGLU (clamped at 10), or the MoE: FP32 router logits, the
//! native sigmoid top-8 select, the shared expert, and routed experts from
//! the checkpoint's FP8/NVFP4 on this GPU (the TP1 package, all routed layers
//! resident by default; a paging window only when explicitly requested for
//! diagnostics) or on the Sparks.
//!
//! Two-GPU head split ([`GlmfEngine::attach_peer`], `--split-device`): each GPU runs half
//! the KDA and MLA heads (its KDA state, its MLA queries, a partial o_proj) and half the
//! dense / shared-expert intermediate (a partial sum); the mHC streams, the MLA latent
//! records and the DSA indexer are computed on both (identical bits), and the partials meet
//! over peer memory (`shared::peer_split`): each GPU pushes its partial, waits for the
//! other's and adds the two (the same bits in either order), so both residual streams stay
//! identical. Routers are resident on both ranks; routed experts follow admitted local/TP2/Spark
//! homes. The LM head stays on rank 0; the drafter follows its admitted movable placement.
//! Explicit per-layer placement keeps KDA/FFNs split and assigns each MLA layer
//! (complete operands, KV and index state) to one owner with BF16 residual handoff.
use crate::shared::decode_graph::{
    BucketedTailCapturePolicy, DecodeGraphBuckets, GraphBank, GraphOwner, LiveDecodeRequirements,
    ProjectionThreshold, check_bucket_thresholds, padded_to,
    resolve_live_program, zero_waste_row_bucket, zero_waste_row_buckets,
};
use cuteafd_ffi::{DecodeStepHeader, LiveDecodeAbiRequirements};
use super::packing;
use super::weights::{GlmfLayer, GlmfWeights};
use crate::shared::peer_split::{PeerExchange, RankDevice, DIRECT};
use super::head::GlmfHead;
use crate::shared::target_head::TargetHead as TargetHeadRoute;
use crate::shared::speculation::dflash::TargetHead;
use crate::shared::experts::fp8::{Fp8Experts, Fp8Layer};
use crate::shared::launch_grid::Fp8QuantizeGrid;
use crate::shared::memory::{DeviceAllocation, HostAllocation, Tag};
use crate::shared::token_io::{DeviceLogits, TokenEmbedding, TokenSelector};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Programs, Scalar, VocabularyHead};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors;
use cuteafd_loader_glm5_flash::{families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig};
use cuteafd_loader_glm5_flash::{serving_capacity::glmf_graphs, serving_capacity::glmf_lane_bytes, serving_capacity::glmf_core_step_scratch, serving_capacity::GlmfCoreScratch, serving_capacity::glmf_step_workspaces, serving_capacity::glmf_table_pages, serving_capacity::glmf_temporary_bytes, serving_capacity::GlmfScratchOptions, serving_capacity::GlmfStepShape};
use cuteafd_loader_placement::family_options::KdaStateStorage;
use crate::shared::spark_intake::SparkLink;
use cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
use cuteafd_transport::{
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
};
use std::cell::{Cell, RefCell};
use crate::shared::experts::rtx::{ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard, prime_programs,
    ExchangeDtype, FusedCombine, RouteCheck, RouteIdentity, RouteSource};
use std::ffi::c_void;
use std::rc::Rc;

/// A retained device allocation or a disjoint view of the prefill slot arena.
struct Dev<'a> {
    buffer: cuteafd_ffi::CuteafdDeviceBuffer,
    _owner: Rc<DeviceAllocation<'a>>,
}
impl<'a> Dev<'a> {
    fn new(library: &'a NativeLibrary, bytes: usize, tag: Tag) -> Result<Self> {
        let owner = Rc::new(DeviceAllocation::new(library, bytes, tag)?);
        Ok(Self { buffer: owner.buffer, _owner: owner })
    }
    fn view(owner: Rc<DeviceAllocation<'a>>, offset: usize, bytes: usize) -> Result<Self> {
        ensure!(offset.checked_add(bytes).is_some_and(|end| end <= owner.buffer.bytes),
            "prefill slot view exceeds arena");
        let buffer = cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: owner.buffer.ptr.wrapping_byte_add(offset), bytes, ..owner.buffer };
        Ok(Self { buffer, _owner: owner })
    }
}

#[path = "engine/context.rs"]
mod context;
mod core;
#[path = "engine/layers.rs"]
mod layers;
#[path = "engine/local_graph.rs"]
mod local_graph;
#[path = "engine/units.rs"]
mod units;
pub use cuteafd_loader_glm5_flash::placement::families::glm5_flash::GlmfAttention;

pub(super) const HC: usize = 4;

fn decode_peer_bytes(rows: usize, hidden: usize) -> usize { rows * HC * hidden * 2 }

/// The exchange between the two cards of a head split, in the slots and sizes the planner charges
/// ([`glmf_graphs::peer_exchange_requests`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn peer_exchange<'a>(library: &'a NativeLibrary, ranks: [RankDevice; 2], waves: usize, rows: usize, hidden: usize,
    value_bytes: u64, output_shard: bool, decode_rows: usize) -> Result<PeerExchange<'a>> {
    PeerExchange::new_abortable_sized(library, ranks,
        &glmf_graphs::peer_receive_slots(waves as u64, rows as u64, hidden as u64, value_bytes, output_shard)?,
        decode_peer_bytes(decode_rows, hidden))
}

pub const PAGE_ROWS: usize = 64;
/// Rows of the decode-route programs (`_m64`).
pub const DECODE_ROWS: usize = 64;
/// Rows of the wide decode-route programs (`_m128`): with `--decode-rows 128`, a decode or verify
/// step of more than [`DECODE_ROWS`] rows runs them (fewer rows keep the `_m64` programs).
pub const WIDE_DECODE_ROWS: usize = 128;
/// The prefill programs' capacity.
const PREFILL_CAP: &str = "m4096";
/// Selected-slot row width of the sparse MLA programs (2048 + 3, padded to 64).
pub const SPARSE_TOPK: usize = 2112;
/// Most rows every FP8 decode projection is canonical to (the fork's
/// `FP8_DECODE_ROWS`): one thin 16-row GEMV tile and a multi-tile GEMV over the
/// same `(warps, groups)`, so a row's K reduction does not move with the batch
/// width. Rows past it take the TMA GEMM, whose K order differs -- for the `_m64`
/// programs that is the prefill route, for the `_m128` programs rows 65 to 128.
const FP8_DECODE_ROWS: i32 = 64;
/// Canonical GEMV cap for wide `_m128` FP8 decode programs (no width-64 crossover cliff).
const FP8_WIDE_DECODE_ROWS: i32 = 128;
fn fp8_decode_rows(cap: &str) -> i32 {
    if cap == "m128" { FP8_WIDE_DECODE_ROWS } else { FP8_DECODE_ROWS }
}
/// The decode program capacity a step of `rows` rows runs: `m64`, or the wide `m128` past
/// [`DECODE_ROWS`] rows.
pub fn decode_cap(rows: usize) -> &'static str {
    if rows > DECODE_ROWS { "m128" } else { "m64" }
}

/// Whether `cap` is a decode program capacity (`m64`, `m128`), not the prefill programs'.
fn is_decode(cap: &str) -> bool {
    cap != PREFILL_CAP
}

/// Rows a speculative step of decode capacity `cap` records per layer: `REPLAY_ROWS` of the fork's
/// `_glmf_kernels.py` for the `_m64` programs, the wide programs' 128 rows for `_m128`.
fn replay_rows_of(cap: &str) -> usize {
    if cap == "m128" { WIDE_DECODE_ROWS } else { DECODE_ROWS }
}

/// Bytes of one KDA layer's replay record of `rows` rows (`kda_replay_layout`): k | decay | v
/// FP32 per row and head, beta FP32, the q/k/v in-projection row BF16.
pub fn replay_bytes(heads: usize, channels: usize, rows: usize) -> usize {
    rows * heads * 3 * 128 * 4 + rows * heads * 4 + rows * channels * 2
}

/// The replay commit `name` for records of `rows` rows: itself at the `_m64` programs' 64, its wide
/// `_m128` variant past them.
fn commit_for(name: &str, rows: usize) -> String {
    if rows > DECODE_ROWS { format!("{name}_m{WIDE_DECODE_ROWS}") } else { name.to_string() }
}

/// Waves the sparse MLA decode's split planner allows (SparkInfer's `_CEIL_WAVES_MAX`), and the
/// decode kernel's CTAs per row at one split (64 heads in blocks of 16).
const SPARSE_MLA_WAVES: usize = 3;
const SPARSE_MLA_HEAD_BLOCKS: usize = 4;

/// The most rows a verify step schedules, up to `decode_rows`: the drafts' budget. Past the `_m64`
/// programs it is the largest row count whose one-split sparse MLA launch (4 CTAs a row, one CTA
/// per SM) fits three waves of the GPU's `sms` multiprocessors, read from the device: one row more
/// starts a nearly empty fourth wave. On an RTX 5090 (170 SMs) the wide sparse MLA takes 313 us a
/// layer at 127 rows (508 CTAs) and 407 us at 128 (512 CTAs). So 127 rows on 170 SMs, 128 on 188,
/// 99 on 132; never fewer than the `_m64` programs' 64, and `decode_rows` itself at 64. The wide
/// sparse MLA plans its 128-row bucket at one split (`full_launch_splits=1` at export; at 188 SMs
/// the planner's own plan), so an object exported on either card keeps 4 CTAs a row.
pub fn verify_budget(decode_rows: usize, sms: usize) -> usize {
    cuteafd_loader_glm5_flash::serving_capacity::glmf_graphs::verify_budget(decode_rows, sms)
}

/// Hands the rows an even share of `verify_rows` leaves over to the first sequences, one each.
/// `limits` are the drafts each sequence may add after its next token, `room` the even share's:
/// 127 rows at 16 sequences give 6 each and leave 15 rows, so 15 sequences may draft 7. A
/// sequence takes one only with the full `room` and `more(i)` (it speculates, and its tokens and
/// capacity allow another draft). A share that leaves nothing over changes nothing (64 or 128
/// rows at 16 sequences).
pub fn hand_out_remainder(limits: &mut [usize], room: usize, verify_rows: usize, more: impl Fn(usize) -> bool) {
    let mut left = verify_rows.saturating_sub(limits.len() * (room + 1));
    for (i, limit) in limits.iter_mut().enumerate() {
        if left == 0 {
            break;
        }
        if *limit == room && more(i) {
            *limit += 1;
            left -= 1;
        }
    }
}

/// Bytes per KDA layer over `kda_heads` heads, as [`Caches::new`] allocates them: one sequence's
/// recurrent state `[heads, 128, 128]` (FP32, or BF16 with `--kda-state bf16`) and BF16 conv window
/// (the last three q/k/v inputs), the two regions `slot_regions_on` hands out per layer and a prefix
/// mark copies, and the layer's speculative replay record of `decode_rows` rows (`--decode-rows`).
pub fn kda_layer_bytes(cfg: &GlmNextConfig, kda_heads: usize, state: KdaState, decode_rows: usize)
    -> (usize, usize, usize) {
    let d = kda_heads * cfg.kda_head_dim;
    (d * cfg.kda_head_dim * state.bytes(), 3 * 3 * d * 2, replay_bytes(kda_heads, 3 * d, decode_rows))
}
/// One token's BF16 DSA index key | gate row (128 keys after k_norm, 128 gates).
pub const KEY_BYTES: usize = 512;
/// One sequence's index tail in one MLA layer (`TAIL_BYTES` of the fork's `_glmf_kernels.py`):
/// an i32 row count (0..=3), 12 zero bytes, then the key | gate rows of its open pool, zero
/// past the count.
pub const TAIL_BYTES: usize = cuteafd_loader_placement::serving_capacity::index_tail_bytes(KEY_BYTES as u64) as usize;

#[derive(Debug, Clone)]
struct LiveDecodeCaps {
    missing_live_decode_abi: Vec<&'static str>,
    decode_rows: usize,
    ranks: usize,
    dense_intermediate: usize,
    moe_intermediate: usize,
    kda_state: KdaState,
    kda_output_shard: bool,
    kda_fp32_partials: bool,
    index_cache: IndexCache,
    context_split: bool,
}

/// Native `libcuteafd_native.so` `*_live` ABI symbols required by a GLM 5.3 Flash launch.
fn glmf_live_decode_abi_requirements(
    has_moe: bool,
    ranks: usize,
    has_core: bool,
    has_tp2: bool,
    device_live_embed_gather: bool,
) -> LiveDecodeAbiRequirements {
    LiveDecodeAbiRequirements {
        router_select: has_moe,
        embed_gather_bf16: ranks == 1 && device_live_embed_gather,
        add_tp2_shared: ranks > 1 && has_core,
        rtx_tp2_partial: has_tp2,
        peer_add_bf16: ranks > 1,
        load_narrow_f32_bf16: ranks > 1 && has_core,
        bf16_f32_add: ranks > 1 && has_core,
        ..Default::default()
    }
}

fn collect_layer_live_decode_requirements(
    layer: &GlmfLayer<'_>,
    cap: &str,
    caps: &LiveDecodeCaps,
    ineligible: &mut std::collections::BTreeSet<String>,
    required: &mut std::collections::BTreeSet<String>,
) {
    let split_attn = layer.attention_share.split();
    let attn_prefix = if split_attn { "glmf2" } else { "glmf" };
    let attn_stage = if split_attn { "glmf2_stage" } else { "glmf_stage" };
    match layer.attention {
        GlmNextAttention::Kda => {
            if core::stage_attention(layer) {
                required.insert(format!("{attn_stage}_kda_core_{cap}_live"));
            } else if layer.has("w_in_fp8") {
                let stem = if split_attn && caps.kda_output_shard {
                    format!("kda_w8_norm_{cap}")
                } else if split_attn && caps.kda_fp32_partials {
                    format!("kda_w8_f32_{cap}")
                } else {
                    caps.kda_state.w8_program(cap)
                };
                required.insert(format!("{attn_prefix}_{stem}_live"));
            } else {
                required.insert(format!("{attn_prefix}_{}_live", caps.kda_state.program(cap)));
            }
        }
        GlmNextAttention::Mla if layer.attention_share.present() => {
            if core::stage_attention(layer) {
                required.insert(format!("glmf_stage_rank_norm_{cap}_live"));
                required.insert(format!("{attn_stage}_absorb_{cap}_live"));
                required.insert(format!("{attn_stage}_values_{cap}_live"));
            } else {
                required.insert(format!("{attn_prefix}_mla_producer_{cap}_live"));
                required.insert(format!("{attn_prefix}_o_{cap}_live"));
            }
            required.insert(format!("glmf_index_producer_{}{cap}_live",
                if caps.index_cache == IndexCache::Compact { "c_" } else { "" }));
            if caps.context_split {
                required.insert("glmf_index_expand_owned_live".to_string());
                required.insert(format!("glmf_scored_index_topk_decode_{cap}_live"));
            } else {
                required.insert(format!("glmf_index_topk_decode_{cap}_live"));
                required.insert("glmf_index_expand_live".to_string());
                required.insert(format!("{attn_prefix}_sparse_mla_decode_{cap}_live"));
            }
        }
        GlmNextAttention::Mla => {}
    }
    if core::native_ffn(layer) {
        let ffn_stage = if layer.split { "glmf2_stage" } else { "glmf_stage" };
        let inter = if layer.dense { caps.dense_intermediate } else { caps.moe_intermediate }
            / if layer.split { 2 } else { 1 };
        required.insert(format!("{ffn_stage}_swiglu_i{inter}_{cap}_live"));
    } else if layer.has("nvfp4_w1") {
        // `ffn_on` always rejects non-null `active_live_rows` for ModelOpt NVFP4 dense MLPs
        // (no *_live dispatcher exists). Mark ineligible unconditionally so admission never
        // disagrees with dispatch even if a package ships a `glmf_nvfp4_dense_live` symbol.
        ineligible.insert("NVFP4 dense FFN has no *_live dispatcher".to_string());
    } else {
        let ffn_prefix = if layer.split { "glmf2" } else { "glmf" };
        let inter = if layer.dense { caps.dense_intermediate } else { caps.moe_intermediate }
            / if layer.split { 2 } else { 1 };
        required.insert(format!("{ffn_prefix}_ffn_i{inter}_{cap}_live"));
    }
    for weight in layer.attention_native.values() {
        if weight.layout.fp8 {
            let prefix = cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::fp8_projection_prefix(&weight.layout);
            let cap_rows = if cap == "m128" { 128 } else { 64 };
            required.insert(format!("{}_live",
                cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::fp8_projection_name(prefix, weight.layout.shape, cap_rows)));
        } else {
            let [n, k] = weight.layout.shape;
            required.insert(format!("{}_live", cuteafd_ffi::draft_projection::ProjectionOutput::Bf16.program_name(k, n)));
        }
    }
}

/// Chains local shard layers with optional peer shard layers for whole-engine capability checks.
fn shard_layers<'a, 'b>(
    local: &'b [GlmfLayer<'a>],
    peer: Option<&'b [GlmfLayer<'a>]>,
) -> impl Iterator<Item = &'b GlmfLayer<'a>> + Clone {
    local.iter().chain(peer.into_iter().flatten())
}

/// Evaluates checkpoint eligibility and missing `*_live` program/ABI requirements for
/// zero-waste bucketed decode graphs (`DECODE_GRAPH_BUCKETS=auto|on`).
///
/// `layers` intentionally spans all shard layers (`all_layers` = local `weights.layers`
/// chained with `peer.layers`): in a multi-peer TP2 topology, peer MoE layers execute
/// against the same shared [`Programs`] catalog (`self.programs`) and dispatch
/// `glmf_router_scores_live` / `glmf_expert_input_quant_live` when bucketed decode is active.
/// Checking MoE presence (`!l.dense`) across all layers ensures an all-dense local shard
/// paired with a peer holding MoE layers still requires both MoE `*_live` programs and fails
/// closed (`on`) or disables bucketing (`auto`) if either is absent.
fn evaluate_live_decode_requirements<'a, 'b>(
    caps: &LiveDecodeCaps,
    layers: impl IntoIterator<Item = &'b GlmfLayer<'a>> + Clone,
    programs: &Programs<'_>,
    core_requirements: impl IntoIterator<Item = LiveDecodeRequirements>,
) -> LiveDecodeRequirements
where
    'a: 'b,
{
    let mut missing_set = std::collections::BTreeSet::new();
    let mut ineligible = std::collections::BTreeSet::new();
    for sym in &caps.missing_live_decode_abi {
        missing_set.insert(format!("libcuteafd_native.so:{sym}"));
    }
    let mut required = std::collections::BTreeSet::new();
    let row_caps: &[&str] = if caps.decode_rows > DECODE_ROWS { &["m64", "m128"] } else { &["m64"] };
    for common in ["glmf_mhc_pre_live", "glmf_mhc_post_live", "glmf_head_live", "glmf_add_live"] {
        required.insert(common.to_string());
    }
    if layers.clone().into_iter().any(|l| !l.dense) {
        required.insert("glmf_router_scores_live".to_string());
        required.insert("glmf_expert_input_quant_live".to_string());
    }
    if caps.ranks > 1 {
        if caps.kda_fp32_partials { required.insert("glmf2_add_fp32_live".to_string()); }
        if caps.kda_output_shard { required.insert("glmf2_join_heads_live".to_string()); }
    }
    for cap in row_caps {
        required.insert(format!("glmf_mhc_post_pre_{cap}_live"));
        for layer in layers.clone() {
            collect_layer_live_decode_requirements(layer, cap, caps, &mut ineligible, &mut required);
        }
    }
    for name in required {
        if programs.spec(&name).is_err() {
            missing_set.insert(name);
        }
    }
    for core_req in core_requirements {
        ineligible.extend(core_req.ineligible);
        missing_set.extend(core_req.missing);
    }
    LiveDecodeRequirements {
        ineligible: ineligible.into_iter().collect(),
        missing: missing_set.into_iter().collect(),
    }
}

/// GLM 5.3 Flash projection and trellis decode arithmetic/tiling thresholds validated against the
/// active zero-waste bucket ladder (`check_bucket_thresholds`).
pub(super) fn glmf_projection_thresholds(decode_rows: usize) -> Vec<ProjectionThreshold> {
    vec![
        ProjectionThreshold { name: "trellis.m8", skinny_rows: 8 },
        ProjectionThreshold { name: "trellis.m16", skinny_rows: 16 },
        ProjectionThreshold { name: "trellis.m32", skinny_rows: 32 },
        ProjectionThreshold { name: "trellis.m48", skinny_rows: 48 },
        ProjectionThreshold {
            name: "fp8.decode_gemv",
            skinny_rows: if decode_rows > DECODE_ROWS { WIDE_DECODE_ROWS } else { FP8_DECODE_ROWS as usize },
        },
    ]
}

/// The DSA index cache (`--index-cache`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum IndexCache {
    /// Every token's BF16 key | gate row beside its latent record: 11,804 B per token.
    #[default]
    Keys,
    /// The pooled keys alone, plus a tail of at most three BF16 key | gate rows per sequence and
    /// MLA layer (`glmf_index_producer_c_*`, `glmf_kda_commit_c`): 6,172 B per token, the same
    /// pooled keys bit for bit. A two-GPU head split keeps `keys`.
    Compact,
}

impl From<IndexCache> for cuteafd_loader_placement::serving_capacity::GlmfIndexCache {
    fn from(cache: IndexCache) -> Self {
        match cache {
            IndexCache::Keys => Self::Keys,
            IndexCache::Compact => Self::Compact,
        }
    }
}

/// Storage of the KDA recurrent state (`--kda-state`). Every program computes in FP32; a BF16
/// state is rounded to nearest even after every decode, verify and commit row (after the row's
/// read-out, so a verify committed at k rows stores the bits of k serial steps) and in the chunked
/// prefill where each window of tiles stores it (`bf16-tile`: after every 16-row tile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum KdaState {
    #[default]
    F32,
    Bf16,
    /// BF16 with the chunked prefill rounded after every 16-row tile.
    #[value(name = "bf16-tile")]
    Bf16Tile,
}

impl KdaState {
    /// The `--kda-state` value.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Bf16Tile => "bf16-tile",
        }
    }

    /// Bytes of one state element.
    pub fn bytes(self) -> usize {
        KdaStateStorage::from(self).bytes() as usize
    }

    /// The `glmf_kda_*` program of capacity `cap` (`m64`, `m4096`) for this state.
    pub fn program(self, cap: &str) -> String {
        KdaStateStorage::from(self).program(cap)
    }

    pub fn w8_program(self, cap: &str) -> String {
        KdaStateStorage::from(self).w8_program(cap)
    }

    /// The verify-by-replay commit program for this state.
    pub fn commit_program(self) -> &'static str {
        if self == Self::F32 { "kda_commit" } else { "kda_commit_s16" }
    }

    /// The commit with the compact index cache (`--index-cache compact`), which also rebuilds the
    /// index tails in the same launch, for this state.
    pub fn compact_commit_program(self) -> &'static str {
        if self == Self::F32 { "kda_commit_c" } else { "kda_commit_c_s16" }
    }
}

impl From<KdaState> for KdaStateStorage {
    fn from(state: KdaState) -> Self {
        match state {
            KdaState::F32 => Self::F32,
            KdaState::Bf16 => Self::Bf16,
            KdaState::Bf16Tile => Self::Bf16Tile,
        }
    }
}

/// Where the KDA speculative replay records live (`--replay-records`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, clap::ValueEnum)]
pub enum ReplayRecords {
    /// Their own allocation beside the KDA state.
    #[default]
    Own,
    /// In the prefill lanes' shared scratch, which no decode step reads. A record lives only
    /// from a speculative verify to its commit, and nothing prefills in between (the serving
    /// loop verifies, selects, emits and commits before its next prefill round; `RecordGuard`
    /// refuses a commit otherwise). One GPU, with the step workspaces allocated before the KV
    /// pool (the measured admission).
    Shared,
}

/// With the replay records in the prefill lanes' scratch, a prefill between a speculative verify
/// and its commit would overwrite the records the commit reads. Every use of rank 0's prefill
/// lanes and every speculative verify is counted, and a commit of records a prefill may have
/// overwritten fails instead of applying them.
#[derive(Debug, Default)]
pub struct RecordGuard {
    shared: bool,
    /// Uses of the prefill lanes so far, and their count when a speculative verify last recorded.
    prefills: std::cell::Cell<u64>,
    recorded_at: std::cell::Cell<Option<u64>>,
}

impl RecordGuard {
    fn new(records: ReplayRecords) -> Self {
        Self { shared: records == ReplayRecords::Shared, ..Self::default() }
    }

    /// The prefill lanes (and their scratch) are in use.
    fn prefilled(&self) {
        self.prefills.set(self.prefills.get() + 1);
    }

    /// A speculative verify recorded its rows.
    fn recorded(&self) {
        self.recorded_at.set(Some(self.prefills.get()));
    }

    /// Whether a commit may read the records: always with records of their own; with shared ones,
    /// only when no prefill has run since the last speculative verify.
    fn check_commit(&self) -> Result<()> {
        ensure!(!self.shared || self.recorded_at.get() == Some(self.prefills.get()),
            "a prefill ran between a speculative verify and its commit, over the replay records the commit \
            reads (--replay-records shared): commit every verify before the next prefill");
        Ok(())
    }
}

const MAX_RANKS: usize = crate::shared::spark_intake::MAX_INTAKE_RANKS;
/// Maximum in-flight prefill units on the single expert link.
pub const MAX_PREFILL_WAVES: usize = 4;

/// What a packed pass's `on_logits` returns for one sequence ([`GlmfEngine::prefill_packed`]):
/// `Err` is a failure the pass shares (the engine's), which ends it for every sequence;
/// `Ok(Err)` is that sequence's own (its grammar, its sampling), which fails it alone.
pub use crate::shared::prefill_packing::MemberOutcome as PackedOutcome;

/// A packed pass once its step has run: the step wrote every sequence's KDA state and pages, so
/// every placement advances first, then each sequence's `head(i)` logits go to `on_logits` in
/// order. A sequence's own failure does not stop the others'; it is returned among the outcomes,
/// and its caller releases or resets that placement.
fn packed_tail<L>(sequences: &mut [(&mut GlmfPlacement, &[u32])], head: impl FnMut(usize) -> Result<L>,
    on_logits: &mut dyn FnMut(usize, L) -> PackedOutcome) -> Result<Vec<Result<()>>> {
    for (placement, tokens) in sequences.iter_mut() {
        placement.len += tokens.len();
        placement.kda_len = placement.len;
    }
    crate::shared::prefill_packing::finish_members(sequences.len(), head, on_logits)
}

/// Routed experts on this GPU from the TP1 package. All layers stay resident
/// unless an explicit diagnostic paging window was requested.
pub struct LocalExperts<'a> {
    pub library: &'a NativeLibrary,
    pub tensors: &'a Fp8ExpertTensors,
    pub experts: RefCell<Fp8Experts<'a>>,
    /// Explicit diagnostic paging; absent for the fully resident serving path.
    pub window: Option<usize>,
    pub loads: RefCell<usize>,
}

impl LocalExperts<'_> {
    fn index_of(&self, layer: usize) -> Result<usize> {
        let mut experts = self.experts.borrow_mut();
        if let Ok(index) = experts.index_of(layer) {
            return Ok(index);
        }
        let window = self.window.context("local expert layer missing from the admitted resident set")?;
        if experts.layers.len() >= window {
            experts.layers.remove(0);
        }
        let started = std::time::Instant::now();
        experts.layers.push(Fp8Layer::load(self.library, self.tensors, layer, 1, 0)?);
        *self.loads.borrow_mut() += 1;
        tracing::debug!(layer, elapsed_ms = started.elapsed().as_millis() as u64, "FP8 expert layer loaded");
        Ok(experts.layers.len() - 1)
    }
}

/// Routed experts on this GPU from the EXL3 checkpoint (the coordinator's
/// `exl3-glmf-k<tiers>/rtx-tp1` package): a window of resident layers,
/// reloaded as the step walks the layers. The package reads FP8 K32 wire
/// rows (as the Sparks do) and its reducer adds the shared expert.
pub struct LocalExl3<'a> {
    pub library: &'a NativeLibrary,
    pub native_lib: std::path::PathBuf,
    pub catalog: &'a cuteafd_loader_placement::OfficialV41Catalog,
    pub resident: RefCell<Option<(Vec<usize>, crate::shared::experts::exl3::local::LocalExperts<'a>)>>,
    pub window: usize,
    /// Exact admitted backbone IDs; lazy windows never load a gap or another backend's layer.
    pub layers: Vec<usize>,
    pub max_rows: usize,
    pub budget: usize,
    /// FITQ routed prefill and decode policies of the whole-layer package (`EXL3_PREFILL` / `EXL3_DECODE`).
    pub programs: cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms,
    pub loads: RefCell<usize>,
}

impl LocalExl3<'_> {
    /// Makes `layer` and the following admitted IDs resident, never the IDs between them.
    pub fn ensure(&self, layer: usize, stream: *mut c_void) -> Result<()> {
        let slot = self.layers.binary_search(&layer)
            .map_err(|_| anyhow::anyhow!("EXL3 expert layer {layer} is outside admitted inventory {:?}", self.layers))?;
        if self.resident.borrow().as_ref().is_some_and(|(layers, _)| layers.binary_search(&layer).is_ok()) {
            return Ok(());
        }
        // SAFETY: the engine owns this stream; the old window's launches drain first.
        unsafe { self.library.cuda_stream_synchronize(stream)? };
        *self.resident.borrow_mut() = None;
        let layers = &self.layers[slot..slot + self.window.min(self.layers.len() - slot)];
        let started = std::time::Instant::now();
        let local = crate::shared::experts::exl3::local::LocalExperts::load(self.library, &self.native_lib, self.catalog, 0,
            layers, self.max_rows, self.budget, stream, self.programs)?
            .context("no coordinator EXL3 package for this checkpoint (build glmf:exl3-k<tiers>)")?;
        let layers = local.layers().to_vec();
        ensure!(layers.binary_search(&layer).is_ok(), "EXL3 expert layer {layer} does not fit the budget");
        *self.loads.borrow_mut() += layers.len();
        tracing::debug!(?layers, elapsed_ms = started.elapsed().as_millis() as u64, "EXL3 expert window resident");
        *self.resident.borrow_mut() = Some((layers, local));
        Ok(())
    }
}

struct Tp2Experts<'a> {
    layers: Vec<usize>,
    ranks: [RefCell<Box<dyn RtxExpertLayer + 'a>>; 2],
    combine: FusedCombine<'a>,
    routes: PeerExchange<'a>,
    source: Cell<RouteSource>,
    checking: Cell<bool>,
    checks: RefCell<std::collections::BTreeMap<(usize, usize), (usize, [HostAllocation<'a>; 2])>>,
    interval: usize,
    steps: Cell<usize>,
    schedule: RefCell<Option<crate::shared::peer_split::order::Schedule>>,
    unit_checks: RefCell<Option<UnitRouteChecks<'a>>>,
}

struct RouteHosts<'a> {
    hosts: [HostAllocation<'a>; 2],
    collected: [bool; 2],
}

struct UnitRouteChecks<'a> {
    slots: crate::shared::experts::rtx::routes::SlotRouteChecks<std::collections::BTreeMap<usize, RouteHosts<'a>>>,
    units: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedRoutes { section: usize, weights: usize, bytes: usize }
impl PackedRoutes {
    fn new(rows: usize, topk: usize) -> Self {
        let section = rows * topk * 4;
        let weights = section.next_multiple_of(16);
        Self { section, weights, bytes: (weights + section).next_multiple_of(16) }
    }
}

/// Where the routed experts run.
pub enum Experts<'a> {
    Local(LocalExperts<'a>),
    LocalExl3(LocalExl3<'a>),
    LocalNative(Rc<LocalLane<'a>>),
    /// Spark ranks serving the routed experts over RoCE (one BF16 partial per
    /// rank); one transport per prefill lane (decode uses the first).
    /// `decode_handoff` bounds each Spark decode request.
    Spark { transport: RefCell<SparkLink<'a>>, decode_handoff: usize },
    /// Profiling only: the router, the wire rows and the shared expert run,
    /// the routed experts contribute nothing (the coordinator's own work).
    Skip,
}

/// Optional GPU-event diagnostic wave tracer (`CUTEAFD_EXPERT_STATIC_TRACE=1`).
/// Zero allocations, zero events, and zero host syncs when disabled.
struct StaticPartialTrace {
    ev_start: *mut c_void,
    ev_rtx: *mut c_void,
    ev_done: *mut c_void,
    /// `(rows, d_cold) -> (count, sum_rtx_us, sum_wave_us)`.
    buckets: std::collections::BTreeMap<(usize, usize), (usize, f64, f64)>,
    /// `layer -> (count, sum_d_hot, sum_d_cold, sum_rtx_us, sum_wave_us)`.
    per_layer: std::collections::BTreeMap<usize, (usize, u64, u64, f64, f64)>,
    calls: usize,
}

impl StaticPartialTrace {
    fn new(library: &NativeLibrary) -> Result<Self> {
        let ev_start = library.cuda_event_create()?;
        let ev_rtx = library.cuda_event_create()?;
        let ev_done = library.cuda_event_create()?;
        Ok(Self {
            ev_start,
            ev_rtx,
            ev_done,
            buckets: std::collections::BTreeMap::new(),
            per_layer: std::collections::BTreeMap::new(),
            calls: 0,
        })
    }

    fn record(&mut self, layer: usize, rows: usize, d_hot: usize, d_cold: usize, rtx_us: f64, wave_us: f64) {
        self.calls += 1;
        let b = self.buckets.entry((rows, d_cold)).or_insert((0, 0.0, 0.0));
        b.0 += 1;
        b.1 += rtx_us;
        b.2 += wave_us;
        let l = self.per_layer.entry(layer).or_insert((0, 0, 0, 0.0, 0.0));
        l.0 += 1;
        l.1 += d_hot as u64;
        l.2 += d_cold as u64;
        l.3 += rtx_us;
        l.4 += wave_us;
        if self.calls % 2000 == 0 {
            self.log_summary("periodic");
        }
    }

    fn log_summary(&self, reason: &str) {
        if self.calls == 0 {
            return;
        }
        let buckets: Vec<_> = self.buckets.iter().map(|(&(rows, d_cold), &(n, sr, sw))| {
            serde_json::json!({
                "rows": rows,
                "d_cold": d_cold,
                "n": n,
                "mean_rtx_us": sr / n as f64,
                "mean_wave_us": sw / n as f64,
            })
        }).collect();
        let layers: Vec<_> = self.per_layer.iter().map(|(&layer, &(n, sdh, sdc, sr, sw))| {
            serde_json::json!({
                "layer": layer,
                "n": n,
                "mean_d_hot": sdh as f64 / n as f64,
                "mean_d_cold": sdc as f64 / n as f64,
                "mean_rtx_us": sr / n as f64,
                "mean_wave_us": sw / n as f64,
            })
        }).collect();
        tracing::info!(
            reason,
            calls = self.calls,
            summary = %serde_json::json!({"buckets": buckets, "layers": layers}),
            "EXPERT_SWAP_BOUNDARY=static wave timing trace"
        );
    }
}

/// Interval between periodic structured online expert cache telemetry logs (10 seconds).
const ONLINE_TELEMETRY_LOG_INTERVAL_NS: u64 = 10_000_000_000;

/// `#1520` Step 3 online step-boundary expert swapping runtime state (`None` in `static` mode).
struct OnlinePartialRuntime<'a> {
    observer: std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>,
    coordinator: crate::shared::experts::cache::OnlineSwapCoordinator<
        crate::shared::experts::cache::PullTransportClient<'a>,
        crate::shared::experts::cache::GpuRepackExecutor<'a>,
    >,
    lane_synced_epoch: crate::shared::experts::cache::SwapEpoch,
    lane_meta_stage: HostAllocation<'a>,
    lane_meta_stage_alias: *mut c_void,
    lane_meta_stage_frame_bytes: usize,
    /// Per partial layer: `(descriptor_stage_offset, bitset_stage_offset, descriptor_device_ptr)`.
    layer_stage_map: std::collections::BTreeMap<usize, (usize, usize, *mut c_void)>,
    step_events: Vec<*mut c_void>,
    next_step_fence_id: u64,
    active_step_events: std::collections::BTreeMap<u64, usize>,
    free_step_event_slots: std::collections::VecDeque<usize>,
    delta_scratch: crate::shared::experts::cache::RouteDeltaBatch,
    last_log_ns: u64,
}

impl OnlinePartialRuntime<'_> {
    fn poll_step_event(&mut self, library: &NativeLibrary, fence_id: u64) -> Result<bool> {
        let Some(&slot) = self.active_step_events.get(&fence_id) else {
            return Ok(true);
        };
        let event = self.step_events[slot];
        // SAFETY: `event` is live on this runtime until `GlmfEngine::drop` after stream drain.
        let done = unsafe { library.cuda_event_query(event)? };
        if done {
            self.active_step_events.remove(&fence_id);
            self.free_step_event_slots.push_back(slot);
        }
        Ok(done)
    }
}

/// `#1520` Step 2b/Step 3 partial-layer expert cache on GPU 0 (decode/verify overlapped
/// with masked Spark waves; prefill remains 100% unmasked on Sparks).
struct StaticPartialCache<'a> {
    lane: Rc<LocalLane<'a>>,
    bitsets: Dev<'a>,
    layers: std::collections::BTreeMap<usize, (usize, bool)>,
    first_layer: usize,
    max_rows: usize,
    rtx_ids: Dev<'a>,
    cold_masks: Dev<'a>,
    hot_plus_shared: Dev<'a>,
    online: Option<RefCell<OnlinePartialRuntime<'a>>>,
    trace: Option<RefCell<StaticPartialTrace>>,
}

impl StaticPartialCache<'_> {
    fn bitset_ptr(&self, offset: usize) -> *mut c_void {
        self.bitsets.buffer.ptr.wrapping_byte_add(offset)
    }
}

/// Whole routed layers on the engine's one card.
pub struct LocalLane<'a> {
    experts: RefCell<Box<dyn RtxExpertLayer + 'a>>,
    combine: FusedCombine<'a>,
}

impl<'a> LocalLane<'a> {
    pub fn new(library: &'a NativeLibrary, experts: Box<dyn RtxExpertLayer + 'a>) -> Result<Self> {
        Ok(Self { experts: RefCell::new(experts), combine: FusedCombine::new(library, ExchangeDtype::Bf16)? })
    }

    /// Whether the lane's sums are FP32, which the combine rounds once together with the shared expert.
    fn sums_f32(&self) -> bool { self.experts.borrow().partial() == PartialDtype::F32 }
}

fn native_local_layers(experts: &dyn RtxExpertLayer, device: i32) -> Result<Vec<usize>> {
    ensure!(experts.shard() == crate::shared::experts::rtx::RtxShard::Whole && experts.uses_fp8_input()
        && experts.device() == device, "native whole expert binding differs from engine");
    Ok(experts.layers().to_vec())
}


fn tp2_input(experts: &dyn RtxExpertLayer, wire: *mut c_void, hidden: *mut c_void) -> ExpertInput {
    if experts.uses_fp8_input() { ExpertInput::Fp8K32(wire) } else { ExpertInput::Bf16(hidden) }
}

/// Per-program GPU times (CUTEAFD_GLMF_PROFILE_OPS=1): timing events around
/// every launch, read back by [`GlmfEngine::op_profile`].
#[derive(Default)]
pub struct OpTimes {
    pending: Vec<(String, *mut c_void, *mut c_void)>,
    pool: Vec<*mut c_void>,
    pub totals: std::collections::BTreeMap<String, (f64, usize)>,
}

/// Borrowed workspaces of the head split's second GPU.
enum PeerWorkspaces<'e, 'a> {
    One(std::cell::Ref<'e, Option<Workspace<'a>>>),
    Lanes(std::cell::Ref<'e, Vec<Workspace<'a>>>),
}

impl<'a> PeerWorkspaces<'_, 'a> {
    fn get(&self, lane: usize) -> Result<&Workspace<'a>> {
        match self {
            Self::One(w) => w.as_ref().context("peer workspace"),
            Self::Lanes(w) => w.get(lane).context("peer lane workspace"),
        }
    }
}

// Routed TP2 work consumes the exact peer workspace prepared by the step.
fn tp2_prepared_peer<T>(prepared: Option<&T>) -> Result<&T> {
    prepared.context("TP2 peer workspace")
}

/// Host tables of one step.
#[derive(Default, Clone)]
struct StepTables {
    /// The prefill lane these tables belong to (its context gather and commit lists; 0 otherwise).
    lane: usize,
    /// Context decode: each row's compact unit-table stride and the columns its top-k reads (the
    /// pool table holds this GPU's units). The logical `pool_stride` / `pool_width` stay the
    /// step's, so both GPUs key their graphs alike.
    context_stride: usize,
    context_width: usize,
    decode: bool,
    eager: bool,
    /// Ordinary rows before startup graph padding; zero for all-masked warm-up.
    positions: Vec<i64>,
    /// MLA latent record slot per row (also the row's token-key slot).
    kv_slots: Vec<i64>,
    /// KDA state slot per row.
    kda_slots: Vec<i32>,
    /// First step row of each row's sequence.
    seq_first: Vec<i32>,
    /// Pool index-cache slot of the pool a row completes, else -1.
    pool_slots: Vec<i64>,
    /// Complete pools each row sees.
    cache_lengths: Vec<i32>,
    /// Record pages and pool pages: one shared table (prefill) or one padded row per step row.
    page_table: Vec<i32>,
    pool_table: Vec<i32>,
    page_stride: usize,
    pool_stride: usize,
    /// Pool-table columns the top-k reads.
    pool_width: usize,
    /// Whether any row sees more than 2051 tokens (the pool top-k runs).
    long: bool,
    /// A speculative verify: KDA state stays, replay rows are recorded.
    spec: bool,
    /// A packed prefill's sequences ([`GlmfEngine::prefill_packed`]): every per-sequence program
    /// runs once per segment over its rows, with its own tables. Empty: one sequence (or a decode
    /// step, whose programs take every row's sequence from the tables).
    segments: Vec<packing::Segment>,
    /// Complete extension ends, not the current unit/chunk ends (one per sequence).
    draft_ends: Vec<usize>,
    draft_chunk: Option<std::ops::Range<usize>>,
    /// BMS latent pages only (empty otherwise): each row's open-page staging slot, its request's
    /// KDA slot, or -1 for a prefill row its unit seals from the launch rows.
    bms_slots: Vec<i32>,
    /// BMS latent pages only: a prefill unit's seals around each MLA layer's attention.
    bms_seals: Option<crate::shared::bms_seal::PrefillSealer>,
}

/// A prefill step's sequence units (its pool table: one unit per pool page); empty for decode.
fn placement_units(tables: &StepTables) -> Vec<u32> {
    if tables.decode { Vec::new() } else { tables.pool_table.iter().map(|&p| p as u32).collect() }
}

/// Rows a per-sequence program runs over: one packed sequence's, or the whole step's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    first: usize,
    rows: usize,
}

impl Span {
    fn rows(&self) -> Scalar {
        Scalar::I32(self.rows as i32)
    }
}

impl StepTables {
    /// The rows each per-sequence program runs over: every packed sequence's, or the whole step.
    fn spans(&self) -> Vec<Span> {
        if self.segments.is_empty() {
            vec![Span { first: 0, rows: self.kv_slots.len() }]
        } else {
            self.segments.iter().map(|s| Span { first: s.first, rows: s.rows }).collect()
        }
    }

    /// Returns a copy padded from `self.positions.len()` up to `bucket` rows using the shared
    /// [`padded_to`] sentinel helper so padded rows touch no KV/index/KDA state even if inspected.
    fn padded_to(&self, bucket: usize) -> Result<Self> {
        padded_to(
            self,
            self.positions.len(),
            bucket,
            self.decode && self.segments.is_empty(),
            |out, extra| {
                out.positions.reserve(extra);
                out.kv_slots.reserve(extra);
                out.kda_slots.reserve(extra);
                out.seq_first.reserve(extra);
                out.pool_slots.reserve(extra);
                out.cache_lengths.reserve(extra);
                out.page_table.reserve(extra * out.page_stride);
                out.pool_table.reserve(extra * out.pool_stride);
                if !out.bms_slots.is_empty() { out.bms_slots.reserve(extra); }
            },
            |out, _row, mask| {
                out.positions.push(mask.position);
                out.kv_slots.push(mask.kv_slot);
                out.kda_slots.push(mask.state_slot);
                out.seq_first.push(mask.seq_first);
                out.pool_slots.push(mask.pool_slot);
                out.cache_lengths.push(mask.cache_length);
                out.page_table.extend(std::iter::repeat_n(0, out.page_stride));
                out.pool_table.extend(std::iter::repeat_n(0, out.pool_stride));
                // A padded row stages nothing.
                if !out.bms_slots.is_empty() { out.bms_slots.push(-1); }
            },
        )
    }
}

/// One sequence's rows for the DSA indexer, its pool top-k and the selection
/// ([`GlmfEngine::index_parts`]).
struct IndexPart {
    first: usize,
    rows: usize,
    /// A row sees more than the dense context: the pool top-k runs.
    long: bool,
    /// The sequence's record-page table (one shared row in a prefill step).
    page_table: *mut c_void,
    /// A packed sequence's pool-page table and the columns its top-k reads; None: the step's
    /// own (`w.pool_table`, `tables.pool_width`), which only the long pool top-k reads.
    pool: Option<(*mut c_void, usize)>,
}

/// Row `first` of `buffer`'s rows of `row_bytes` bytes (the buffer itself for row 0).
fn row_at(buffer: &Dev<'_>, first: usize, row_bytes: usize) -> *mut c_void {
    buffer.buffer.ptr.wrapping_byte_add(first * row_bytes)
}

/// DSA indexer heads: the index query and head-weight rows (`glmf_temporary_bytes`'s q_fp8 and
/// head_weights).
const INDEX_HEADS: usize = 32;

/// Tokens per DSA index pool, and pools per pool-cache page.
pub const KPOOL: usize = 4;
const POOL_PAGE_TOKENS: usize = KPOOL * PAGE_ROWS;

/// MLA pages per allocation unit: a unit is four consecutive 64-row MLA pages (256 tokens) and
/// the pool-cache page of the same index (64 pools of 4 tokens), so one refcounted unit index
/// names every paged byte of 256 positions (the prefix cache's page).
pub const UNIT_PAGES: usize = KPOOL;
pub const UNIT_ROWS: usize = POOL_PAGE_TOKENS;

/// A sequence's allocation units (and the MLA and pool pages they expand to), its KDA state
/// slot, its length and the rows its KDA state holds.
#[derive(Debug, Clone)]
pub struct GlmfPlacement {
    pub units: Vec<u32>,
    pub pages: Vec<i32>,
    pub pool_pages: Vec<i32>,
    pub slot: i32,
    pub len: usize,
    /// Rows the KDA recurrent and conv state has consumed: `len` after a prefill or a plain
    /// verify; a speculative verify leaves it until the caller commits the kept rows.
    pub kda_len: usize,
    /// The drafter's ring slot of a request that drafts.
    pub ring: Option<usize>,
    /// Per-request media spans and features bound on admission (not stored in prefix snapshots).
    pub media: Option<cuteafd_engine::media::RequestMedia>,
}

impl GlmfPlacement {
    /// A fresh sequence over `units` with KDA state slot `slot`.
    pub fn new(units: Vec<u32>, slot: i32) -> Self {
        let pages = units.iter().flat_map(|&u| (0..UNIT_PAGES as i32).map(move |i| u as i32 * UNIT_PAGES as i32 + i))
            .collect();
        let pool_pages = units.iter().map(|&u| u as i32).collect();
        Self { units, pages, pool_pages, slot, len: 0, kda_len: 0, ring: None, media: None }
    }

    /// Appends freshly reserved units (a decode top-up) with their MLA and pool pages.
    pub fn extend(&mut self, units: &[u32]) {
        self.pages.extend(units.iter().flat_map(|&u| (0..UNIT_PAGES as i32).map(move |i| u as i32 * UNIT_PAGES as i32 + i)));
        self.pool_pages.extend(units.iter().map(|&u| u as i32));
        self.units.extend_from_slice(units);
    }

    pub fn record(&self, position: usize) -> Result<i64> {
        let page = *self.pages.get(position / PAGE_ROWS).context("position past the sequence's pages")?;
        Ok(i64::from(page) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64)
    }

    /// Pool-cache slot of the pool `position` completes, or -1.
    pub fn pool_slot(&self, position: usize) -> Result<i64> {
        if position % KPOOL != KPOOL - 1 {
            return Ok(-1);
        }
        let page = *self.pool_pages.get(position / POOL_PAGE_TOKENS).context("position past the pool pages")?;
        Ok(i64::from(page) * PAGE_ROWS as i64 + ((position / KPOOL) % PAGE_ROWS) as i64)
    }
}

/// Refcounted allocation units and free KDA state slots (goldens and benches; serving takes
/// its units from the prefix cache's pool).
pub struct Allocator {
    units: cuteafd_engine::prefix::RefPagePool,
    slots: Vec<i32>,
}

impl Allocator {
    /// Over an engine of `pages` MLA pages (a whole number of units) and `slots` KDA slots.
    pub fn new(pages: usize, slots: usize) -> Self {
        Self::with_reserved(pages, slots, 0)
    }

    /// `engine`'s units and KDA slots: parity half pools under context (unit `j` of every
    /// sequence on GPU `j % 2`), else one pool.
    pub fn for_engine(engine: &GlmfEngine<'_>) -> Self {
        if engine.context_kv() {
            Self { units: cuteafd_engine::prefix::RefPagePool::parity(engine.pool_pages, UNIT_ROWS, 0),
                slots: (0..engine.slots as i32).rev().collect() }
        } else { Self::new(engine.pages, engine.slots) }
    }

    /// [`Self::new`] that never hands out the first `reserved` units (pool-page prefix marks keep
    /// unit 0 zeroed: see `GLMF_POOL_MARK_RESERVED_UNITS`).
    pub fn with_reserved(pages: usize, slots: usize, reserved: usize) -> Self {
        Self { units: cuteafd_engine::prefix::RefPagePool::with_reserved(pages / UNIT_PAGES, UNIT_ROWS, reserved),
            slots: (0..slots as i32).rev().collect() }
    }

    /// Reserves every unit a sequence of up to `capacity` tokens needs and a state slot (the
    /// engine zeroes the slot and maps the pool pages before the first step).
    pub fn admit(&mut self, capacity: usize) -> Result<GlmfPlacement> {
        let slot = self.slots.pop().context("KDA state slots exhausted")?;
        match self.units.alloc(self.units.pages_for(capacity)) {
            Ok(units) => Ok(GlmfPlacement::new(units, slot)),
            Err(error) => {
                self.slots.push(slot);
                Err(error).context("cache pages exhausted")
            }
        }
    }

    /// A second sequence starting as `source`'s first `len` rows: full units shared, the
    /// partial tail unit copied by the caller (the returned copy), and its own KDA slot.
    pub fn fork(&mut self, source: &GlmfPlacement, len: usize, capacity: usize)
        -> Result<(GlmfPlacement, Option<cuteafd_engine::prefix::TailCopy>)> {
        let slot = self.slots.pop().context("KDA state slots exhausted")?;
        match self.units.fork(&source.units, len, self.units.pages_for(capacity)) {
            Ok(fork) => Ok((GlmfPlacement::new(fork.pages, slot), fork.copy)),
            Err(error) => {
                self.slots.push(slot);
                Err(error).context("cache pages exhausted")
            }
        }
    }

    /// `n` units for a pool-page prefix mark, ascending as the prefix cache hands them out.
    pub fn take_units(&mut self, n: usize) -> Result<Vec<u32>> {
        let mut units = self.units.alloc(n).context("cache pages exhausted")?;
        units.sort_unstable();
        Ok(units)
    }

    pub fn release_units(&mut self, units: &[u32]) {
        self.units.release(units);
    }

    /// A spare KDA state slot (a speculative verify's backup).
    pub fn spare_slot(&mut self) -> Result<i32> {
        self.slots.pop().context("KDA state slots exhausted")
    }

    pub fn release_slot(&mut self, slot: i32) {
        self.slots.push(slot);
    }

    pub fn release(&mut self, placement: GlmfPlacement) {
        self.units.release(&placement.units);
        self.slots.push(placement.slot);
    }
}

/// Extra per-GPU storage of `lanes` prefill lanes: all peer receive slots and every retained
/// workspace's delta.
pub fn fp32_partial_reserve(lanes: usize, prefill_rows: usize, hidden: usize) -> u64 {
    partial_reserve(lanes, prefill_rows, hidden, 4)
}

pub fn partial_reserve(lanes: usize, prefill_rows: usize, hidden: usize, bytes: usize) -> u64 {
    (((4 * lanes + lanes + 1) * prefill_rows.max(DECODE_ROWS) + DECODE_ROWS)
        * hidden * bytes.saturating_sub(2)) as u64
}

/// Workspace deltas are already in the exact union; only the enlarged exchange slots of `lanes`
/// prefill lanes remain.
pub fn partial_exchange_reserve(lanes: usize, prefill_rows: usize, hidden: usize, bytes: usize) -> u64 {
    (4 * lanes * prefill_rows.max(DECODE_ROWS) * hidden * bytes.saturating_sub(2)) as u64
}

/// Two additional parity slots per lane hold normalized heads until the peer consumes them.
pub fn output_shard_reserve(lanes: usize, prefill_rows: usize, hidden: usize) -> u64 {
    (2 * lanes * prefill_rows.max(DECODE_ROWS) * hidden * 2) as u64
}

/// A step workspace: one lane's own buffers over the temporaries of one attention call. Prefill
/// lanes run on one stream and use the temporaries only inside one unit's attention call (the
/// lane's x, delta, shared-expert, route and wire rows carry everything across its expert
/// exchange), so a GPU's lanes share one set of temporaries; decode keeps its own, since its
/// graphs hold its pointers. Sizes: `cuteafd_loader_glm5_flash::serving_capacity::glmf_lane_bytes`.
struct Workspace<'a> {
    core: Option<core::Slot<'a>>,
    rows: usize,
    /// Zero rows: rank 1's partial of a dense MLP rank 0 runs whole (ModelOpt NVFP4); rank 1 of a
    /// head split only.
    zero: Option<Dev<'a>>,
    /// The sum of a head split's two partials (the peer add writes a disjoint buffer); head split only.
    sum: Option<Dev<'a>>,
    streams: [Dev<'a>; 2],
    post: Dev<'a>,
    comb: Dev<'a>,
    x: Dev<'a>,
    delta: Dev<'a>,
    shared: Dev<'a>,
    /// The routed experts' partial: local experts only.
    routed: Option<Dev<'a>>,
    positions: Dev<'a>,
    kv_slots: Dev<'a>,
    kda_slots: Dev<'a>,
    seq_first: Dev<'a>,
    pool_slots: Dev<'a>,
    cache_lengths: Dev<'a>,
    page_table: Dev<'a>,
    pool_table: Dev<'a>,
    /// The step's token ids (U32, gathered from the device embedding table).
    ids: Dev<'a>,
    /// Greedy selection of the logits rows inside the decode graph: U32 ids, then U32 statuses.
    select: Dev<'a>,
    router_logits: Dev<'a>,
    route_ids: Dev<'a>,
    route_weights: Dev<'a>,
    wire: Dev<'a>,
    /// A prefill lane's `wire` as the plane its FP8 requests are sent from.
    request: Option<crate::shared::spark_waves::RequestPlane>,
    /// Shared 16-byte `DecodeStepHeader` device scalar uploaded once per bucketed decode/verify step
    /// (`live_rows` at byte offset 0 doubles as `const uint32_t* live_rows_ptr`); decode lane only.
    step_header: Option<Dev<'a>>,
    /// Shared by every prefill lane of this GPU (decode: its own).
    temps: Rc<Temporaries<'a>>,
}

/// The temporaries of one attention call: produced and consumed inside it, on the one stream
/// that orders every lane's programs. Sizes: `cuteafd_loader_glm5_flash::serving_capacity::glmf_temporary_bytes`.
struct Temporaries<'a> {
    rows: usize,
    query: Dev<'a>,
    q_resid: Dev<'a>,
    latent: Dev<'a>,
    q_fp8: Dev<'a>,
    head_weights: Dev<'a>,
    pools: Dev<'a>,
    indices: Dev<'a>,
    lengths: Dev<'a>,
    scratch: Dev<'a>,
    /// The pool top-k's scratch: zeroed once, restored by every launch.
    topk_scratch: Dev<'a>,
    logits: Dev<'a>,
    /// The LM head (rank 0 only).
    head: Option<VocabularyHead<'a>>,
    /// The BF16 head's cuBLAS workspace, or the packed head's GEMV scratch (rank 0 only).
    head_workspace: Dev<'a>,
}

impl<'a> std::ops::Deref for Workspace<'a> {
    type Target = Temporaries<'a>;

    /// A lane's view of its GPU's temporaries (`w.scratch`, `w.query`, ...).
    fn deref(&self) -> &Temporaries<'a> {
        &self.temps
    }
}

impl Workspace<'_> {
    /// The head split's sum of the two partials.
    fn sum_ptr(&self) -> Result<*mut c_void> {
        Ok(self.sum.as_ref().context("the partials' sum exists only under a head split")?.buffer.ptr)
    }

    /// Rank 1's zero rows.
    fn zero_ptr(&self) -> Result<*mut c_void> {
        Ok(self.zero.as_ref().context("zero rows exist only on a head split's second GPU")?.buffer.ptr)
    }

    /// The local routed experts' partial.
    fn routed_ptr(&self) -> Result<*mut c_void> {
        Ok(self.routed.as_ref().context("the routed partial exists only with local experts")?.buffer.ptr)
    }

    /// Owner-backed reference to this decode workspace's 16-byte `DecodeStepHeader`.
    fn step_header_ref(&self) -> Result<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        let buf = self.step_header.as_ref()
            .context("decode step header exists only on decode workspaces")?
            .buffer;
        cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(buf)
    }
}

/// What a GPU's step workspaces depend on: the engine's configuration and where its experts run.
/// Every buffer's size comes from `cuteafd_loader_placement::serving_capacity::glmf_*`, the arithmetic the
/// planner charges.
pub struct StepPlan<'p, 'a> {
    library: &'a NativeLibrary,
    programs: &'a Programs<'a>,
    cfg: &'p GlmNextConfig,
    scratch: GlmfScratchOptions,
    native: GlmfCoreScratch,
    native_head: bool,
    target_head: TargetHeadRoute,
    /// Rank 0's shape (rank 1 is not the lead and runs no experts).
    shape: GlmfStepShape,
    /// Rows of the decode workspace (`--decode-rows`): it runs the `_m64` programs, and with 128 the
    /// wide `_m128` ones too.
    decode_rows: usize,
    /// Bytes of KDA replay records rank 0's prefill scratch holds (`--replay-records shared`): the
    /// scratch is at least this large. 0 with records of their own.
    shared_records: u64,
}

/// Expert buffers required by the admitted routed-layer homes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepExperts {
    pub local_fp8: bool,
    pub spark: bool,
    pub tp2: bool,
}

/// The engine settings a step plan depends on besides its layers and experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepSettings {
    pub target_head: TargetHeadRoute,
    pub kda_fp32_partials: bool,
    pub kda_output_shard: bool,
    pub kda_prefill_expanded: bool,
    /// Sizes the page tables (`glmf_table_pages`).
    pub max_context: usize,
    /// The DSA index cache: the compact one runs the `index_producer_c` programs, whose scratch
    /// (the producer's, then the step's key | gate rows) the steps' scratch holds.
    pub index_cache: IndexCache,
    /// The KDA recurrent state's storage: which KDA programs the steps launch (`--kda-state`).
    pub kda_state: KdaState,
    /// Where the KDA replay records live.
    pub replay_records: ReplayRecords,
    /// The most rows of one decode or verify step (`--decode-rows`: [`DECODE_ROWS`], or
    /// [`WIDE_DECODE_ROWS`] with the wide programs).
    pub decode_rows: usize,
}

impl<'p, 'a> StepPlan<'p, 'a> {
    /// The plan of an engine over `layers` with `experts` and `settings` (rank 0's shape).
    pub fn new(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: &'p GlmNextConfig,
        layers: &[GlmfLayer<'_>], head: &GlmfHead<'_>, experts: StepExperts, settings: StepSettings) -> Self {
        let split = layers.first().is_some_and(|l| l.split);
        let (table_pages, table_pool_pages) = glmf_table_pages(settings.max_context as u64);
        // As `GlmfEngine::new` resolves it: without an MLA layer there is no index cache.
        let index_compact = settings.index_cache == IndexCache::Compact
            && layers.iter().any(|layer| layer.attention == GlmNextAttention::Mla);
        // Every KDA layer's record of the decode rows, over this GPU's KDA heads (as `Caches::new`).
        let kda_heads = cfg.kda_heads / if split { 2 } else { 1 };
        let kda_layers = layers.iter().filter(|layer| layer.attention == GlmNextAttention::Kda).count();
        let shared_records = if settings.replay_records == ReplayRecords::Shared {
            (kda_layers * replay_bytes(kda_heads, 3 * kda_heads * cfg.kda_head_dim, settings.decode_rows)) as u64
        } else { 0 };
        Self {
            library,
            programs,
            cfg,
            native_head: head.bf16().is_none(),
            target_head: settings.target_head,
            native: GlmfCoreScratch {
                kda: layers.iter().filter(|l| l.attention == GlmNextAttention::Kda)
                    .all(|l| ["q_proj", "k_proj", "v_proj", "o_proj"].iter()
                        .all(|leaf| l.core.contains_key(&format!("self_attn.{leaf}"))
                            || l.attention_native.contains_key(&format!("self_attn.{leaf}")))),
                mla: layers.iter().filter(|l| l.attention == GlmNextAttention::Mla && l.attention_share.present())
                    .all(|l| ["q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj"].iter()
                        .all(|leaf| l.core.contains_key(&format!("self_attn.{leaf}"))
                            || l.attention_native.contains_key(&format!("self_attn.{leaf}")))),
                ffn: layers.iter().all(core::native_ffn),
            },
            scratch: GlmfScratchOptions { split, kda_w8: layers.iter().any(|layer| layer.has("w_in_fp8")),
                kda_fp32_partials: settings.kda_fp32_partials, kda_output_shard: settings.kda_output_shard,
                kda_prefill_expanded: settings.kda_prefill_expanded, index_compact,
                kda_state: settings.kda_state.into() },
            shape: GlmfStepShape {
                lead: true,
                split,
                tp2_experts: experts.tp2,
                local_experts: experts.local_fp8,
                spark: experts.spark,
                partial_bytes: if settings.kda_fp32_partials { 4 } else { 2 },
                output_shard: settings.kda_output_shard,
                // K6 scoring downloads tiles through the ordinary bounded staging.
                table_pages,
                table_pool_pages,
            },
            decode_rows: settings.decode_rows,
            shared_records,
        }
    }

    /// Device bytes of rank `rank`'s step workspaces: the decode workspace of the plan's decode rows,
    /// and `lanes` prefill lanes of `prefill_rows` rows over their one set of temporaries (what
    /// `decode_workspace_of` and `prefill_slots_of` allocate).
    pub fn workspace_bytes(&self, rank: usize, prefill_rows: usize, lanes: usize) -> Result<u64> {
        let lookup = |name: &str| self.programs.spec(name).ok()
            .map(|spec| spec.scratch.get("scratch").copied().unwrap_or(0));
        let decode_scratch = glmf_core_step_scratch(lookup, self.cfg, self.scratch, self.decode_rows as u64, true, self.native)?;
        let mut prefill_scratch = glmf_core_step_scratch(lookup, self.cfg, self.scratch, prefill_rows as u64, false, self.native)?;
        if rank == 0 {
            // The prefill scratch also holds the replay records (`--replay-records shared`).
            prefill_scratch.programs = prefill_scratch.programs.max(self.shared_records);
        }
        Ok(glmf_step_workspaces(self.cfg, lanes, prefill_rows as u64, self.decode_rows as u64, &self.shape(rank),
            decode_scratch, prefill_scratch).device_bytes())
    }

    fn key(&self) -> (GlmfScratchOptions, GlmfCoreScratch, GlmfStepShape, usize, u64, bool, TargetHeadRoute) {
        (self.scratch, self.native, self.shape, self.decode_rows, self.shared_records, self.native_head, self.target_head)
    }
}

/// A GPU's step workspaces allocated before its engine (eager start-up): the decode workspace and
/// every prefill lane, so the KV pool is sized from the memory they leave.
pub struct StepWorkspaces<'a> {
    key: (GlmfScratchOptions, GlmfCoreScratch, GlmfStepShape, usize, u64, bool, TargetHeadRoute),
    rows: usize,
    decode: Workspace<'a>,
    lanes: Vec<Workspace<'a>>,
}

/// Rank 0's prefill lanes' shared temporaries, whose scratch holds the KDA replay records with
/// `--replay-records shared` (the caches keep it alive with them).
pub struct PrefillScratch<'a>(Rc<Temporaries<'a>>);

impl<'a> StepWorkspaces<'a> {
    /// The decode workspace and `lanes` prefill lanes of `rows` rows of `plan`, on the current device.
    pub fn allocate(plan: &StepPlan<'_, 'a>, rows: usize, lanes: usize) -> Result<Self> {
        let decode = plan.lane(0, plan.decode_rows, true, Rc::new(plan.temporaries(0, plan.decode_rows, true)?))?;
        let lanes = plan.slots(0, rows, lanes)?;
        Ok(Self { key: plan.key(), rows, decode, lanes })
    }

    /// The prefill lanes' shared temporaries (their scratch).
    pub fn prefill_scratch(&self) -> Option<PrefillScratch<'a>> {
        self.lanes.first().map(|lane| PrefillScratch(lane.temps.clone()))
    }
}

impl<'a> StepPlan<'_, 'a> {
    fn shape(&self, rank: usize) -> GlmfStepShape {
        if rank == 0 { self.shape } else { GlmfStepShape { lead: false, local_experts: false, spark: false, ..self.shape } }
    }

    fn alloc(&self, bytes: u64, tag: Tag) -> Result<Dev<'a>> {
        Dev::new(self.library, usize::try_from(bytes)?.max(256), tag)
    }

    fn zeroed(&self, bytes: u64, tag: Tag) -> Result<Dev<'a>> {
        let allocation = self.alloc(bytes, tag)?;
        self.library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
        Ok(allocation)
    }

    /// Rank `rank`'s temporaries for steps of up to `rows` rows, on the current device.
    fn temporaries(&self, rank: usize, rows: usize, decode: bool) -> Result<Temporaries<'a>> {
        let tag = Tag::workspace("glmf/temporaries");
        let shape = self.shape(rank);
        let lookup = |name: &str| self.programs.spec(name).ok()
            .map(|spec| spec.scratch.get("scratch").copied().unwrap_or(0));
        let mut scratch = glmf_core_step_scratch(lookup, self.cfg, self.scratch, rows as u64, decode, self.native)?;
        if rank == 0 && !decode {
            // The prefill scratch also holds the replay records (`--replay-records shared`).
            scratch.programs = scratch.programs.max(self.shared_records);
        }
        let bytes = glmf_temporary_bytes(self.cfg, rows as u64, decode, &shape, scratch);
        let head_workspace = self.alloc(bytes.head_workspace, tag)?;
        Ok(Temporaries {
            rows,
            query: self.alloc(bytes.query, tag)?,
            q_resid: self.alloc(bytes.q_resid, tag)?,
            latent: self.alloc(bytes.latent, tag)?,
            q_fp8: self.alloc(bytes.q_fp8, tag)?,
            head_weights: self.alloc(bytes.head_weights, tag)?,
            pools: self.alloc(bytes.pools, tag)?,
            indices: self.alloc(bytes.indices, tag)?,
            lengths: self.alloc(bytes.lengths, tag)?,
            scratch: self.alloc(bytes.scratch, tag)?,
            topk_scratch: self.zeroed(bytes.topk_scratch, tag)?,
            logits: self.alloc(bytes.logits, tag)?,
            // SAFETY: the workspace buffer lives in the same struct and drops after the head.
            head: if shape.lead && !self.native_head {
                Some(unsafe { self.library.vocabulary_head_rows(head_workspace.buffer.ptr, self.cfg.hidden as u32,
                    rows as u32, self.cfg.vocab_size as u32, self.target_head.native_mode())? })
            } else {
                None
            },
            head_workspace,
        })
    }

    /// Rank `rank`'s lane buffers for steps of up to `rows` rows over `temps`, on the current device.
    fn lane(&self, rank: usize, rows: usize, decode: bool, temps: Rc<Temporaries<'a>>) -> Result<Workspace<'a>> {
        self.slot(rank, rows, decode, temps, &mut |bytes| self.alloc(bytes, Tag::workspace("glmf/lane")))
    }

    /// All live prefill rows share one allocation; hook-local scratch stays separate.
    fn slots(&self, rank: usize, rows: usize, count: usize) -> Result<Vec<Workspace<'a>>> {
        let bytes = glmf_lane_bytes(self.cfg, rows as u64, false, &self.shape(rank)).arena_bytes();
        let owner = Rc::new(DeviceAllocation::new(self.library,
            usize::try_from(bytes)?.checked_mul(count).context("prefill arena overflow")?,
            Tag::workspace("glmf/prefill-slots"))?);
        let temps = Rc::new(self.temporaries(rank, rows, false)?);
        let mut offset = 0;
        (0..count).map(|_| {
            let mut w = self.slot(rank, rows, false, temps.clone(), &mut |bytes| {
                let bytes = usize::try_from(bytes)?.max(256);
                let view = Dev::view(owner.clone(), offset, bytes)?;
                offset += bytes.next_multiple_of(256);
                Ok(view)
            })?;
            if w.wire.buffer.bytes > 256 {
                // SAFETY: only this lane's `moe_front` writes `wire`, on the engine's stream, and
                // the shared prefill pipeline gives a unit nothing between its send and its land,
                // also after a failure. The arena is freed only after `shutdown_submission`
                // released the link's registrations; a teardown that cannot keeps the storage
                // (`Retained`) or aborts the process.
                w.request = Some(unsafe { crate::shared::spark_waves::RequestPlane::new(w.wire.buffer, owner.buffer)? });
            }
            Ok(w)
        }).collect()
    }

    fn slot(&self, rank: usize, rows: usize, decode: bool, temps: Rc<Temporaries<'a>>,
        alloc: &mut impl FnMut(u64) -> Result<Dev<'a>>) -> Result<Workspace<'a>> {
        ensure!(rows <= temps.rows, "a lane of {rows} rows over temporaries of {}", temps.rows);
        let bytes = glmf_lane_bytes(self.cfg, rows as u64, decode, &self.shape(rank));
        Ok(Workspace {
            core: None,
            rows,
            zero: bytes.zero.map(|b| -> Result<_> {
                let view = alloc(b)?;
                self.library.cuda_zero_bytes(view.buffer, view.buffer.bytes)?;
                Ok(view)
            }).transpose()?,
            sum: bytes.sum.map(|b| alloc(b)).transpose()?,
            streams: [alloc(bytes.streams)?, alloc(bytes.streams)?],
            // Between larger planes, never at the arena's end: the Sparks' sessions register the
            // host pages that hold this plane, and those must lie inside the allocation.
            wire: alloc(bytes.wire)?,
            request: None,
            post: alloc(bytes.post)?,
            comb: alloc(bytes.comb)?,
            x: alloc(bytes.x)?,
            delta: alloc(bytes.delta)?,
            shared: alloc(bytes.shared)?,
            routed: bytes.routed.map(|b| alloc(b)).transpose()?,
            positions: alloc(bytes.positions)?,
            kv_slots: alloc(bytes.kv_slots)?,
            kda_slots: alloc(bytes.kda_slots)?,
            seq_first: alloc(bytes.seq_first)?,
            pool_slots: alloc(bytes.pool_slots)?,
            cache_lengths: alloc(bytes.cache_lengths)?,
            page_table: alloc(bytes.page_table)?,
            pool_table: alloc(bytes.pool_table)?,
            ids: alloc(bytes.ids)?,
            select: alloc(bytes.select)?,
            router_logits: alloc(bytes.router_logits)?,
            route_ids: alloc(bytes.route_ids)?,
            route_weights: alloc(bytes.route_weights)?,
            step_header: bytes.step_header.map(|b| alloc(b)).transpose()?,
            temps,
        })
    }
}

/// ModelOpt NVFP4 dense MLPs (nvidia/GLM-5.3-Flash-NVFP4 layers 0-2) on the
/// `fp8-glmfdense-nvfp4` package: one always-selected expert (ids 0, weight 1),
/// so the route sum is the MLP output exactly.
pub struct DenseNvfp4<'a> {
    pub module: cuteafd_ffi::fp8_moe::Fp8MoeModule,
    pub scratch: crate::shared::memory::DeviceAllocation<'a>,
    pub ids: crate::shared::memory::DeviceAllocation<'a>,
    pub weights: crate::shared::memory::DeviceAllocation<'a>,
}

impl<'a> DenseNvfp4<'a> {
    /// Loads the package at `directory` with scratch, ids and weights for `rows` rows.
    pub fn load(library: &'a NativeLibrary, directory: &std::path::Path, cfg: &GlmNextConfig, rows: usize)
        -> Result<Self> {
        let tag = Tag::workspace("glmf/dense-nvfp4");
        // SAFETY: a trusted package for the current device; the engine drains its
        // stream before dropping it.
        let module = unsafe { cuteafd_ffi::fp8_moe::Fp8MoeModule::load(directory) }
            .with_context(|| format!("dense NVFP4 package {} (glmfdense:nvfp4)", directory.display()))?;
        let info = module.info().clone();
        ensure!(info.experts == 1 && info.topk == 1 && info.hidden == cfg.hidden
            && info.intermediate == cfg.dense_intermediate && !info.wire_input
            && matches!(info.weights, cuteafd_ffi::fp8_moe::Fp8MoeWeights::Nvfp4),
            "{} ({info:?}) is not the dense NVFP4 MLP package", directory.display());
        let top = info.capacity_for(rows).with_context(|| format!("dense NVFP4 package has no capacity for {rows} rows"))?;
        let scratch = crate::shared::memory::DeviceAllocation::new(library, module.scratch_bytes(top)?.max(256), tag)?;
        let ids = crate::shared::memory::DeviceAllocation::new(library, rows * 4, tag)?;
        library.copy_h2d(ids.buffer, &vec![0u8; rows * 4])?;
        let weights = crate::shared::memory::DeviceAllocation::new(library, rows * 4, tag)?;
        let ones: Vec<u8> = (0..rows).flat_map(|_| 1f32.to_le_bytes()).collect();
        library.copy_h2d(weights.buffer, &ones)?;
        Ok(Self { module, scratch, ids, weights })
    }
}

/// One MLA layer's DSA index cache: the per-token keys | gates (BF16 [record slots, 256];
/// `--index-cache keys` only) and the FP8 pool-key pages.
struct IndexLayer<'a> {
    keys: Option<Dev<'a>>,
    pools: Dev<'a>,
}

/// One MLA layer's paged buffers: NoPE latent records (`record_bytes` per row) and, with `--index-cache
/// keys`, the indexer's token keys (512 B per row), both in 64-row MLA pages, then the
/// pool-key cache (8448 B per pool page).
#[derive(Debug, Clone, Copy)]
pub struct PagedLayer {
    pub records: cuteafd_ffi::CuteafdDeviceBuffer,
    /// One row's record in `records` ([`GlmNextConfig::record_bytes`]).
    pub record_bytes: usize,
    /// One 64-row MLA page in `records` ([`GlmNextConfig::records_bytes`] of 64 rows): its records,
    /// then on BMS pages (`i4m`) its four block headers.
    pub page_bytes: usize,
    pub keys: Option<cuteafd_ffi::CuteafdDeviceBuffer>,
    pub pools: cuteafd_ffi::CuteafdDeviceBuffer,
}

/// Compact tails and speculative records are packed over this rank's resident
/// MLA layers, not their global ordinal in the backbone.
fn local_mla_ordinals(layers: impl IntoIterator<Item = (GlmNextAttention,
    crate::shared::placement::layers::AttentionShare)>) -> Vec<Option<usize>> {
    let mut next = 0;
    layers.into_iter().map(|(kind, share)| {
        (kind == GlmNextAttention::Mla && share.present()).then(|| { let ordinal = next; next += 1; ordinal })
    }).collect()
}

/// Native MLA dispatch specializes on head width; warm the actual resident
/// shapes before either stream can wait on a not-yet-published residual hop.
fn mla_prefill_head_widths(heads: usize, layers: impl IntoIterator<Item = (GlmNextAttention,
    crate::shared::placement::layers::AttentionShare)>) -> Vec<usize> {
    let mut widths: Vec<_> = layers.into_iter().filter_map(|(kind, share)|
        (kind == GlmNextAttention::Mla && share.present())
            .then(|| heads / if share.split() { 2 } else { 1 })).collect();
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// Zero resident MLA layers have no compact tails, and no zero-layer divisor.
fn compact_index_extents(index: IndexCache, mla_layers: usize, slots: usize, rows: usize) -> Option<(usize, usize)> {
    (index == IndexCache::Compact).then(|| tail_layout(mla_layers, slots).pool_bytes(rows)).flatten()
}

/// The shared tail layout over GLM Flash's key | gate rows.
fn tail_layout(layers: usize, slots: usize) -> crate::shared::index_tail::IndexTailLayout {
    crate::shared::index_tail::IndexTailLayout { layers, slots, row_bytes: KEY_BYTES }
}

/// One GPU's caches. Per MLA layer (None for KDA): the latent record pool and its DSA index
/// cache. Every KDA layer's pools back to back: FP32 or BF16 recurrent state `[layers, slots,
/// heads, 128, 128]`, BF16 conv state `[layers, slots, 3, 3D]` and the speculative replay records
/// (`replay_bytes` of the decode rows per layer), over this GPU's KDA heads. With the compact index
/// cache, every MLA layer's sequence tails `[MLA layers, slots, TAIL_BYTES]` and speculative
/// key | gate records `[MLA layers, decode rows, 256]` (BF16). A speculative step records at its
/// programs' capacity (`replay_rows_of`): an `_m64` step packs 64-row records layer by layer from
/// the start, as the `_m64` commits read them, and an `_m128` step 128-row ones. The
/// `glmf_kda_commit` tables (slot, first row, kept rows per sequence) and the logical page of each
/// pool-cache page within its sequence.
struct Caches<'a> {
    kv: Vec<Option<Dev<'a>>>,
    mla_ordinal: Vec<Option<usize>>,
    index: Vec<Option<IndexLayer<'a>>>,
    kda_state: Dev<'a>,
    kda_conv: Dev<'a>,
    /// The replay records: their own allocation, or a region of rank 0's prefill scratch.
    kda_replay: cuteafd_ffi::CuteafdDeviceBuffer,
    _kda_replay_owner: RecordsOwner<'a>,
    /// Compact index cache: (tails, speculative key | gate records).
    index_tails: Option<(Dev<'a>, Dev<'a>)>,
    commit_tables: Dev<'a>,
    pool_logical: Dev<'a>,
    pool_marks: bool,
    /// KDA-only owners retain a full recurrent mark beside every logical unit.
    pool_mark_backing: Option<Dev<'a>>,
    pool_mark_unit_bytes: usize,
    /// KDA heads of this GPU.
    kda_heads: usize,
}

/// What keeps the replay records' memory: their own allocation, or the prefill temporaries
/// whose scratch holds them.
enum RecordsOwner<'a> {
    Own { _records: Dev<'a> },
    Shared { _temporaries: Rc<Temporaries<'a>> },
}

impl<'a> Caches<'a> {
    /// Zeroed caches on the current device for `layers` with `kda_heads` KDA heads, the replay
    /// records and commit tables for steps of up to `decode_rows` rows. The replay records take their
    /// own allocation, or the start of `records`' scratch (written by every speculative verify before
    /// its commit reads them, so they start unzeroed).
    #[allow(clippy::too_many_arguments)]
    fn new(library: &'a NativeLibrary, cfg: &GlmNextConfig, layers: &[GlmfLayer<'_>], pages: usize, pool_pages: usize,
        slots: usize, kda_heads: usize, index_cache: IndexCache, kda_state: KdaState, decode_rows: usize,
        records: Option<PrefillScratch<'a>>, pool_marks: bool) -> Result<Self> {
        let zeroed = |bytes: usize, tag: Tag| -> Result<Dev<'a>> {
            let allocation = Dev::new(library, bytes.max(256), tag)?;
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        let (state, conv, replay) = kda_layer_bytes(cfg, kda_heads, kda_state, decode_rows);
        let keys = index_cache == IndexCache::Keys;
        let (mut kv, mut index, mut kda_layers, mut mla_layers) = (Vec::new(), Vec::new(), 0usize, 0usize);
        for layer in layers {
            match layer.attention {
                GlmNextAttention::Mla => {
                    ensure!((layer.has("w_uk") || layer.has("w_uk_fp8")) == layer.attention_share.present(),
                        "MLA cache residency disagrees with uploaded attention weights");
                    if !layer.attention_share.present() {
                        kv.push(None);
                        index.push(None);
                        continue;
                    }
                    kv.push(Some(zeroed(cfg.records_bytes(pages * PAGE_ROWS), Tag::kv("glmf/kv-records"))?));
                    index.push(Some(IndexLayer {
                        keys: if keys { Some(zeroed(pages * PAGE_ROWS * KEY_BYTES, Tag::kv("glmf/index-keys"))?) } else { None },
                        pools: zeroed(pool_pages * PAGE_ROWS * 132, Tag::kv("glmf/pool-keys"))?,
                    }));
                    mla_layers += 1;
                }
                GlmNextAttention::Kda => {
                    kv.push(None);
                    index.push(None);
                    kda_layers += 1;
                }
            }
        }
        let index_tails = compact_index_extents(index_cache, mla_layers, slots, decode_rows)
            .map(|(tails, replay)| -> Result<_> { Ok((zeroed(tails, Tag::kv("glmf/index-tails"))?,
                zeroed(replay, Tag::workspace("glmf/index-replay"))?)) }).transpose()?;
        let mark_geometry = cuteafd_loader_placement::serving_capacity::RankCacheGeometry {
            persistent_unit_bytes: (mla_layers * (cfg.records_bytes(UNIT_ROWS) + UNIT_ROWS * if keys { KEY_BYTES } else { 0 }
                + PAGE_ROWS * 132)) as u64,
            retained_mark_bytes: kda_layers.checked_mul(state + conv).context("KDA mark size overflow")? as u64,
            ..Default::default()
        };
        let pool_mark_unit_bytes = usize::try_from(mark_geometry.glmf_pool_mark_backing_unit_bytes(pool_marks))?;
        let pool_mark_backing = if pool_mark_unit_bytes > 0 {
            Some(zeroed(pool_pages.checked_mul(pool_mark_unit_bytes).context("KDA pool backing overflow")?,
                Tag::prefix("glmf/prefix-pool-marks"))?)
        } else { None };
        let replay = kda_layers * replay;
        let (kda_replay, owner) = match records {
            Some(PrefillScratch(temps)) => {
                let scratch = temps.scratch.buffer;
                ensure!(scratch.bytes >= replay.max(256), "{replay} bytes of replay records do not fit the \
                    {}-byte prefill scratch", scratch.bytes);
                (cuteafd_ffi::CuteafdDeviceBuffer { bytes: replay.max(256), ..scratch },
                    RecordsOwner::Shared { _temporaries: temps })
            }
            None => {
                let own = zeroed(replay, Tag::workspace("glmf/kda-replay"))?;
                (own.buffer, RecordsOwner::Own { _records: own })
            }
        };
        let mla_ordinal = local_mla_ordinals(layers.iter().map(|layer| (layer.attention, layer.attention_share)));
        Ok(Self { kv, index, mla_ordinal, kda_state: zeroed(kda_layers * slots * state, Tag::kv("glmf/kda-state"))?,
            kda_conv: zeroed(kda_layers * slots * conv, Tag::kv("glmf/kda-conv"))?,
            kda_replay, _kda_replay_owner: owner, index_tails,
            commit_tables: zeroed(3 * decode_rows * 4, Tag::workspace("glmf/commit-tables"))?,
            pool_logical: zeroed(pool_pages * 4, Tag::kv("glmf/pool-map"))?,
            pool_marks, pool_mark_backing, pool_mark_unit_bytes, kda_heads })
    }
}

/// The second GPU of a two-GPU head split (rank 1): its share of every layer, its caches
/// (its KDA heads' state; the replicated MLA records and DSA keys), workspaces and captured
/// decode segments.
pub struct GlmfPeer<'a> {
    pub device: i32,
    pub stream: *mut c_void,
    stream_owner: Rc<crate::shared::memory::device::Stream<'a>>,
    pub layers: Vec<GlmfLayer<'a>>,
    caches: Caches<'a>,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    /// Its prefill lanes (a serial prefill runs in the first).
    prefill_slots: RefCell<Vec<Workspace<'a>>>,
    graphs: RefCell<GraphBank<GraphKey, GraphExec<'a>>>,
    /// L2 prefetch of its next layer's weights while it waits for rank 0's expert exchange.
    l2: Option<crate::shared::l2_prefetch::L2Prefetch>,
}

/// Exchange slot of layer `index`, lane `lane`: its attention partials (`ffn` false) or its
/// FFN exchange (dense partials, the shared-expert half from rank 1, the routed + shared sum
/// from rank 0), by layer parity.
fn slot(index: usize, ffn: bool, lane: usize) -> usize {
    4 * lane + 2 * (index % 2) + usize::from(ffn)
}

/// The normalized-heads slot of attention exchange slot `output_slot` with `lanes` prefill lanes
/// (after every lane's four exchange slots).
fn norm_slot(lanes: usize, output_slot: usize) -> usize {
    4 * lanes + (output_slot / 4) * 2 + (output_slot % 4) / 2
}

/// Output token rows: rank 0 owns the leading ceil half, rank 1 the remaining rows.
fn output_rows(rows: usize, rank: usize) -> (usize, usize) {
    let first = rows.div_ceil(2);
    if rank == 0 { (0, first) } else { (first, rows - first) }
}

pub struct GlmfEngine<'a> {
    core: Vec<Option<core::Rank<'a>>>,
    core_admission: Option<cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::CoreCharges>,
    core_head: Option<crate::shared::dense_trellis::CoreHead<'a>>,
    draft_core_head: Option<crate::shared::dense_trellis::CoreHead<'a>>,
    /// The same admitted homes used to allocate early workspaces; validated against installed backends.
    step_experts: StepExperts,
    pub spark_bf16: bool,
    quantize_grid: Fp8QuantizeGrid,
    pub library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub cfg: GlmNextConfig,
    pub weights: GlmfWeights<'a>,
    pub stream: *mut c_void,
    stream_owner: Rc<crate::shared::memory::device::Stream<'a>>,
    pub max_context: usize,
    /// Rows of one prefill lane (and of a serial prefill chunk).
    pub prefill_rows: usize,
    /// Prefill lanes (1..=[`MAX_PREFILL_WAVES`]): a Spark prefill chunk runs in up to this many.
    pub prefill_waves: usize,
    /// Requested continuous-call span, bounded by context and floored at the live slots' rows.
    prefill_span_rows: usize,
    pub pages: usize,
    pub max_pool_tokens_no_onboard: Option<u64>,
    pub slots: usize,
    /// The most rows of one decode or verify step (`--decode-rows`): [`DECODE_ROWS`], or
    /// [`WIDE_DECODE_ROWS`], where a step of more than 64 rows runs the wide `_m128` programs (fewer
    /// rows keep the `_m64` ones). The decode workspace, the replay records and the commit tables
    /// hold this many rows.
    pub decode_rows: usize,
    pub(super) attention_plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
    /// The most rows a verify step schedules, the drafts' budget: `decode_rows`, or with the wide
    /// programs this GPU's whole sparse MLA waves ([`verify_budget`]: 127 on an RTX 5090).
    pub verify_rows: usize,

    /// Rows per layer of the replay records the last speculative step wrote (its programs'
    /// capacity, `replay_rows_of`): the commit that follows reads records of that many rows.
    replay_rows: std::cell::Cell<usize>,
    /// Per layer: its index among the KDA layers (None for MLA).
    kda_ordinal: Vec<Option<usize>>,
    /// The DSA index cache the caches were built for.
    pub index_cache: IndexCache,
    /// Prefix mark arena slots the KV admission reserved on the layout above, which the prefix
    /// cache allocates.
    pub mark_slots: usize,
    /// Where the replay records live, and the check that no prefill overwrites shared ones
    /// between a verify and its commit.
    pub replay_records: ReplayRecords,
    records: RecordGuard,
    /// This GPU's caches (rank 0 of a head split).
    caches: Caches<'a>,
    /// This engine's GPU (rank 0 of a head split).
    pub device: i32,
    /// Token-split MLA attention (#57): the build's programs, set at construction (each GPU's MLA
    /// caches then hold half the units), and once the peer is attached its buffers and exchange
    /// (dropped before the head split's exchange, whose abort words it borrows).
    context_mode: Option<GlmfAttention>,
    context: Option<context::GlmfContextSplit<'a>>,
    /// Per prefill lane and rank: this step's context gather and commit counts.
    context_units: RefCell<context::ContextUnits>,
    context_unit: Cell<usize>,
    context_reuse: Cell<bool>,
    staging_owner: RefCell<[Option<(usize, usize)>; 2]>,
    unit_prefill: Cell<bool>,
    // Hop consumers retire before the exchange whose terminal words they borrow.
    layer_execution: Option<layers::Execution<'a>>,
    layer_waves: RefCell<Vec<Option<crate::shared::spark_waves::WaveTicket>>>,
    /// The head split's second GPU and the exchange between the two.
    peer: Option<GlmfPeer<'a>>,
    exchange: Option<std::rc::Rc<PeerExchange<'a>>>,
    terminal: Cell<crate::shared::peer_split::TerminalState>,
    /// Only the serving callback has custody of all queued owners on a failed drain.
    serving_owners: bool,
    tp2: Option<Tp2Experts<'a>>,
    local: Option<(Vec<usize>, Experts<'a>)>,
    static_partial: Option<StaticPartialCache<'a>>,
    expert_routing: Option<crate::shared::placement::layers::ExpertRouting>,
    /// The drafter (DFlash2 or dSpark): every step taps its target layers.
    pub drafter: Option<super::dspark::Drafter<'a>>,
    /// L2 prefetch of the next layer's weights during decode exchanges.
    pub l2: Option<crate::shared::l2_prefetch::L2Prefetch>,
    /// How the target's logits run through the BF16 head (`--target-head`); set before the
    /// first step, since decode graphs capture the head's launch.
    pub target_head: TargetHeadRoute,
    /// Host copy of the caches' pool-page map (a shared pool page sits at the same logical
    /// page in every sequence that holds it).
    pool_logical_host: RefCell<Vec<i32>>,
    /// Pool-cache pages: one per allocation unit (`pages / UNIT_PAGES`).
    pub pool_pages: usize,
    /// Columns of a step row's MLA page table and pool-page table (`glmf_table_pages`): one
    /// sequence of `max_context` tokens, so the tables are sized before the pool.
    table_pages: usize,
    table_pool_pages: usize,
    decode_workspace: RefCell<Option<Workspace<'a>>>,
    /// Prefill lanes of `prefill_rows` rows over one set of temporaries (pipelined Spark prefill;
    /// a serial prefill runs in the first).
    prefill_slots: RefCell<Vec<Workspace<'a>>>,
    experts: Option<Experts<'a>>,
    packed_row_cap: Cell<Option<usize>>,
    packed_programs: crate::shared::prefill_packing::ProgramInventory,
    dense_nvfp4: Option<DenseNvfp4<'a>>,
    /// Host seconds: GPU wait before expert exchanges, the exchanges.
    /// Host seconds per phase: GPU work until each expert exchange (waiting
    /// for the routes and wire rows), the Spark exchanges, and the head (final
    /// norm, vocabulary projection, logits download).
    pub profile: RefCell<[f64; 3]>,
    /// Captured decode segments (`--decode-graphs false` runs decode eagerly), within the graph
    /// budget when one is set.
    graphs: RefCell<GraphBank<GraphKey, GraphExec<'a>>>,
    use_graphs: bool,
    decode_graph_buckets: DecodeGraphBuckets,
    decode_buckets_active: Cell<bool>,
    /// Per-rank owner-backed 16-byte `DecodeStepHeader` reference inside bucketed decode graph capture.
    active_step_header: [Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>; 2],
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    graphs_ready: std::cell::Cell<bool>,
    /// Opt-in matched-token/route evidence; never adds a device readback.
    split_audit: bool,
    /// `CUTEAFD_DIAG_SELECTION_DUMP` (diagnostic): eager decode reads back each
    /// DSA layer's selection as logical 4-token pools. None: no drain or copy.
    selection_dump: Option<std::sync::Arc<crate::shared::selection_dump::SelectionDump>>,
    ops: Option<RefCell<OpTimes>>,
    /// Prefill projections that run block-FP8 GEMMs (the layers need FP8 copies).
    pub fp8_prefill: Fp8Prefill,
    /// FITQ dense core prefill precision (`EXL3_PREFILL`, #491); set from the launch
    /// arguments before [`Self::bind_core`]. Decode and verify always run exact.
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy,
    pub kda_fp32_partials: bool,
    pub kda_output_shard: bool,
    pub kda_prefill_expanded: bool,
    /// The KDA recurrent state's storage (its programs, slot and mark bytes).
    pub kda_state: KdaState,
    /// The token embedding table (resident on this GPU or read from its shard).
    pub embedding: TokenEmbedding<'a>,
    /// The serving loop's token selector when start-up made it before the KV pool.
    selector: RefCell<Option<TokenSelector<'a>>>,
    pub(super) admitted_host: Option<cuteafd_hostcache::config::Config>,
    /// BMS latent pages (`MLA_KV_CACHE=i4m`; #419 stage 1): staging, launch rows, seal list and seal
    /// programs, bound by [`Self::bind_bms`]. None on every other record.
    bms: Option<super::bms::GlmfBms<'a>>,
}

/// Which prefill projections run W8A8 block-FP8 GEMMs (E4M3 activations per
/// row and 128-K block): the MLA projections, the dense and shared-expert MLPs
/// (FP8-only weights: W8A16 otherwise), the KDA in-projection and o_proj
/// (per-row x 128-K copies: BF16 otherwise).
#[derive(Debug, Default, Clone, Copy)]
pub struct Fp8Prefill {
    pub mla: bool,
    pub ffn: bool,
    /// KDA projections that run FP8 (bit 0 the in-projection, bit 1 o_proj).
    pub kda_bits: i32,
}

use crate::shared::decode_graph::{GraphGeometry, decode_strides};

fn check_decode_slots(sequences: impl IntoIterator<Item = i32>) -> Result<()> {
    let mut slots = std::collections::HashSet::new();
    for slot in sequences {
        // Parallel KDA CTAs require each stored slot to have one contiguous row run.
        if slot >= 0 {
            ensure!(slots.insert(slot), "decode step repeats recurrent slot {slot} across sequences");
        }
    }
    Ok(())
}

/// What a captured decode segment baked in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
struct GraphKey {
    segment: usize,
    sub: u8,
    rows: usize,
    spec: bool,
    head: bool,
    long: bool,
    pool_width: usize,
    page_stride: usize,
    pool_stride: usize,
}

impl GraphKey {
    /// Segment `segment` of a decode step of `rows` rows over `tables`, keyed by its geometry
    /// ([`GraphGeometry::keyed`]: a short step keys no pool-table width or stride).
    #[cfg(test)]
    fn new(segment: usize, rows: usize, tables: &StepTables) -> Self {
        Self::new_sub(segment, 0, rows, tables)
    }

    fn new_sub(segment: usize, sub: u8, rows: usize, tables: &StepTables) -> Self {
        let geometry = GraphGeometry::keyed(tables.pool_width, tables.page_stride, tables.pool_stride, tables.long);
        Self { segment, sub, rows, spec: tables.spec, head: false, long: geometry.long, pool_width: geometry.pool_width,
            page_stride: geometry.page_stride, pool_stride: geometry.pool_stride }
    }

    fn normalized(mut self, attention: Option<GlmNextAttention>) -> Self {
        self.head = attention.is_none();
        if self.head { self.spec = false; }
        let geometry = GraphGeometry::keyed(self.pool_width, self.page_stride, self.pool_stride, self.long)
            .for_table(attention == Some(GlmNextAttention::Mla));
        self.long = geometry.long;
        self.pool_width = geometry.pool_width;
        self.page_stride = geometry.page_stride;
        self.pool_stride = geometry.pool_stride;
        self
    }
}

/// What the decode graph caches did and hold.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GraphCounts {
    /// Executables held and the step shapes they belong to (segment 0's).
    pub held: usize,
    pub shapes: usize,
}

type GraphExec<'a> = GraphOwner<'a, ()>;

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices viewed as bytes for host->device copies.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn audit_token_hash(tokens: &[u32]) -> u64 {
    tokens.iter().flat_map(|token| token.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325,
        |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3))
}

fn audit_route_counts(routes: &[ExpertProtocolV2RouteEntry]) -> std::collections::BTreeMap<u32, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for route in routes {
        *counts.entry(route.expert_id).or_insert(0) += 1;
    }
    counts
}

/// A Spark wave of `layer`: `rows` rows of E4M3 input with a UE8M0 scale per 32 values
/// (`hidden + hidden / 32` bytes each) and `topk` routes per row, answered with compact BF16
/// partials. Session negotiation reserves this format without constructing a request.
fn spark_request(hidden: usize, topk: usize, layer: usize, rows: usize, routes: Vec<ExpertProtocolV2RouteEntry>,
    wire: Vec<u8>, kind: ExpertV2SourceKind, bf16: bool) -> Result<ExpertProtocolV2Request> {
    spark_request_bytes(hidden, topk, layer, 0, rows, routes, wire.into(), kind, bf16)
}

/// [`spark_request`] with a shared payload (a view of a wave slot's staging).
#[allow(clippy::too_many_arguments)]
fn spark_request_bytes(hidden: usize, topk: usize, layer: usize, first: usize, rows: usize,
    routes: Vec<ExpertProtocolV2RouteEntry>, wire: bytes::Bytes, kind: ExpertV2SourceKind, bf16: bool)
    -> Result<ExpertProtocolV2Request> {
    let topk = topk as u32;
    let base = u32::try_from(first).context("GLM Flash Spark chunk offset overflow")?;
    let mut request = ExpertProtocolV2Request::new_bytes(layer as u64 + 1, 17, layer as u32, hidden as u32,
        if bf16 { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 },
        (0..rows as u32).map(|row| ExpertProtocolV2RowDescriptor {
            row_id: u64::from(base + row), source_kind: kind, source_request_id: 1,
            token_position: u64::from(base + row), route_offset: row * topk, route_count: topk,
        }).collect(),
        routes, wire)?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

fn spark_handoff_chunks(decode: bool, rows: usize, decode_handoff: usize)
    -> Result<impl Iterator<Item = std::ops::Range<usize>>> {
    let limit = if decode { decode_handoff } else { rows };
    ensure!(rows > 0 && limit > 0, "GLM Flash Spark request requires live rows and a positive handoff bound");
    Ok((0..rows).step_by(limit).map(move |first| first..first + limit.min(rows - first)))
}

/// Reserve a full lane without selecting a layer or executing expert work.
pub fn spark_session_shape(cfg: &GlmNextConfig, rows: usize, bf16: bool) -> Result<cuteafd_transport::SparkSessionShape> {
    let mut shape = cuteafd_transport::SparkSessionShape::new(u32::try_from(rows)?,
        u32::try_from(cfg.hidden)?, u32::try_from(cfg.topk)?,
        if bf16 { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 })?;
    shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(shape)
}

fn validate_attention_shares(plan: &cuteafd_loader_placement::placement::LayerExecutionPlan,
    shares: impl ExactSizeIterator<Item = crate::shared::placement::layers::AttentionShare>,
    rank: usize, ranks: usize) -> Result<()> {
    use crate::shared::placement::layers::AttentionShare;
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    ensure!(ranks == 1 || !plan.modes().iter().any(|mode|
        matches!(mode, LayerMode::Whole { ffn: FfnMode::Owner, .. })),
        "GLM Flash two-rank layers retain split FFNs");
    ensure!(!plan.modes().contains(&LayerMode::ContextSplit) || !plan.modes().iter().any(|mode|
        matches!(mode, LayerMode::Whole { .. })),
        "GLM mixed context execution requires per-layer paging tables");
    ensure!(plan.modes().len() == shares.len() && rank < ranks,
        "attention operand inventory differs from execution plan");
    for (share, &mode) in shares.zip(plan.modes()) {
        ensure!(share == AttentionShare::bind(mode, ranks)?[rank],
            "attention operand share differs from execution plan on rank {rank}");
    }
    Ok(())
}

/// A failed retirement determines whether storage can be reused. Keep its
/// typed error for pair::classify even if the earlier operation was recoverable.
pub(super) fn with_retirement<T>(operation: Result<T>, retirement: Result<()>) -> Result<T> {
    match (operation, retirement) {
        (result, Ok(())) => result,
        (Ok(_), Err(error)) => Err(error),
        (Err(previous), Err(error)) => Err(error.context(format!("earlier GLM Flash failure: {previous:#}"))),
    }
}

/// The caches store `stored` records; the loaded programs write and read `loaded` ones.
fn check_record(stored: cuteafd_core::MlaKvLayout, loaded: cuteafd_core::MlaKvLayout) -> Result<()> {
    ensure!(stored == loaded,
        "the GLM Flash engine stores {stored} latent records, but its loaded programs use {loaded}");
    Ok(())
}

impl<'a> GlmfEngine<'a> {
    /// `index_cache`: the DSA index cache (`compact` needs at least one MLA layer to matter;
    /// without one there is no index cache, and the engine records `keys`). `decode_rows`: the most
    /// rows of one decode or verify step, [`DECODE_ROWS`] or [`WIDE_DECODE_ROWS`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, programs: &'a Programs<'a>, cfg: GlmNextConfig, weights: GlmfWeights<'a>,
        stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, max_context: usize, prefill_rows: usize, prefill_waves: usize, prefill_span_rows: usize, pages: usize,
        slots: usize, embedding: TokenEmbedding<'a>, index_cache: IndexCache, kda_state: KdaState, decode_rows: usize,
        attention_plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
        records: Option<PrefillScratch<'a>>, context_mode: Option<GlmfAttention>, pool_marks: bool,
        execution: &cuteafd_loader_placement::placement::LayerExecutionPlan, step_experts: StepExperts) -> Result<Self> {
        let stream = stream_owner.raw;
        // Sizes follow the configuration's record, so the loaded programs must be that record's own.
        check_record(cfg.kv_cache, programs.mla_record())?;
        let sms = library.sm_count()?;
        let quantize_grid = Fp8QuantizeGrid::new(sms, None)?;
        ensure!((1..=WIDE_DECODE_ROWS).contains(&decode_rows),
            "decode steps of up to {decode_rows} rows exceed GLM Flash's exported {WIDE_DECODE_ROWS}-row capacity");
        let verify_cap = decode_rows;
        let decode_rows = if verify_cap > DECODE_ROWS { WIDE_DECODE_ROWS } else { DECODE_ROWS };
        let verify_rows = verify_budget(decode_rows, sms).min(verify_cap);
        tracing::info!(decode_rows, verify_cap, verify_rows, sms, "GLM Flash decode and verify step rows");
        ensure!(embedding.hidden() == cfg.hidden, "embedding rows of {} for hidden {}", embedding.hidden(), cfg.hidden);
        ensure!((1..=MAX_PREFILL_WAVES).contains(&prefill_waves) && prefill_rows > 0,
            "{prefill_waves} prefill lanes of {prefill_rows} rows (1 to {MAX_PREFILL_WAVES} lanes)");
        ensure!(prefill_span_rows > 0, "prefill span must contain at least one row");
        ensure!(cfg.hc_mult == HC && cfg.kv_lora_rank == 512 && cfg.kda_head_dim == 128 && cfg.heads == 64,
            "the glmf programs are built for 4 mHC streams, a 512 latent, 64 MLA heads and 128-wide KDA heads");
        // Whole allocation units: four MLA pages and one pool page each.
        let pages = pages.max(1).next_multiple_of(UNIT_PAGES);
        let pool_pages = pages / UNIT_PAGES;
        let ordinals = |kind: GlmNextAttention| -> Vec<Option<usize>> {
            let mut count = 0;
            weights.layers.iter().map(|layer| (layer.attention == kind).then(|| {
                count += 1;
                count - 1
            })).collect()
        };
        let kda_ordinal = ordinals(GlmNextAttention::Kda);
        // No MLA layer, no index cache: the compact one has nothing to hold.
        let index_cache = if weights.layers.iter().any(|layer| layer.attention == GlmNextAttention::Mla) {
            index_cache
        } else { IndexCache::Keys };
        // A head split's shares hold half the KDA heads (and their state).
        let split = weights.layers.first().is_some_and(|l| l.split);
        ensure!(context_mode.is_none() || (split && index_cache == IndexCache::Compact),
            "context attention runs on a head split with the compact index cache");
        validate_attention_shares(execution, weights.layers.iter().map(|layer| layer.attention_share), 0, if split { 2 } else { 1 })?;
        ensure!(!split || index_cache == IndexCache::Keys || context_mode.is_some()
            || weights.layers.iter().filter(|layer| layer.attention == GlmNextAttention::Mla)
                .all(|layer| !layer.attention_share.split()),
            "compact index cache needs context placement or whole MLA owners");
        // Under context each GPU's MLA caches hold half the units (an even pool).
        ensure!(context_mode.is_none() || (pages / UNIT_PAGES) % 2 == 0,
            "a context pool has two equal halves, not {} units", pages / UNIT_PAGES);
        let kda_heads = cfg.kda_heads / if split { 2 } else { 1 };
        ensure!(records.is_none() || !split, "a head split keeps the replay records of its own (--replay-records own)");
        let replay_records = if records.is_some() { ReplayRecords::Shared } else { ReplayRecords::Own };
        let local = if context_mode.is_some() { 2 } else { 1 };
        let caches = Caches::new(library, &cfg, &weights.layers, pages / local, pool_pages / local, slots, kda_heads,
            index_cache, kda_state, decode_rows, records, pool_marks)?;
        let device = library.cuda_get_device()?;
        let (table_pages, table_pool_pages) = glmf_table_pages(max_context as u64);
        let (table_pages, table_pool_pages) = (usize::try_from(table_pages)?, usize::try_from(table_pool_pages)?);
        Ok(Self { max_pool_tokens_no_onboard: None, core: Vec::new(), core_admission: None, core_head: None, draft_core_head: None, step_experts, quantize_grid, library, programs, cfg, weights, stream, stream_owner, max_context, prefill_rows, prefill_waves,
            prefill_span_rows, pages, slots, decode_rows, verify_rows,
            attention_plan,
            replay_rows: std::cell::Cell::new(DECODE_ROWS),
            kda_ordinal, index_cache, replay_records, records: RecordGuard::new(replay_records), caches,
            device, context_mode, context: None, context_units: RefCell::new(Vec::new()),
            context_unit: Cell::new(0), context_reuse: Cell::new(false),
            staging_owner: RefCell::new([None; 2]), unit_prefill: Cell::new(false),
            layer_execution: None, layer_waves: RefCell::new(Vec::new()),
            terminal: Cell::new(crate::shared::peer_split::TerminalState::Active), serving_owners: false,
            peer: None, exchange: None, drafter: None, pool_logical_host: RefCell::new(vec![0; pool_pages]), pool_pages,
            table_pages, table_pool_pages, decode_workspace: RefCell::new(None),
            prefill_slots: RefCell::new(Vec::new()),
            experts: None, packed_row_cap: Cell::new(None), packed_programs: Default::default(), tp2: None, local: None, static_partial: None, expert_routing: None, dense_nvfp4: None, profile: RefCell::new([0.0; 3]), graphs: RefCell::new(GraphBank::with_family("glm5_flash")),
            use_graphs: true,
            decode_graph_buckets: DecodeGraphBuckets::Auto,
            decode_buckets_active: Cell::new(false),
            active_step_header: [Cell::new(None), Cell::new(None)],
            graph_cycles: RefCell::new(None),
            graphs_ready: std::cell::Cell::new(false),
            split_audit: std::env::var("CUTEAFD_GLMF_SPLIT_AUDIT").is_ok_and(|v| v == "1"),
            selection_dump: None,
            spark_bf16: false,
            ops: std::env::var("CUTEAFD_GLMF_PROFILE_OPS").is_ok_and(|v| v == "1").then(RefCell::default),
            fp8_prefill: Fp8Prefill::default(), fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
            kda_fp32_partials: false,
            kda_output_shard: false, mark_slots: 0,
            kda_prefill_expanded: false, kda_state, l2: None, target_head: TargetHeadRoute::Tensor, embedding,
            selector: RefCell::new(None), admitted_host: None, bms: None })
    }

    /// Own every ordinary text/media workspace before readiness: both ranks' decode workspaces and
    /// the prefill lanes a Spark prefill runs in (`--prefill-lanes`, over one set of temporaries;
    /// otherwise the serial workspace, lane 0), and the drafter's. BLAS pools are thread/device shared.
    pub fn prepare_serving_workspaces(&self) -> Result<()> {
        let lanes = if self.pipelined() { self.prefill_waves } else { 1 };
        for rank in 0..self.ranks() {
            drop(self.decode_workspace_of(rank)?);
            drop(self.prefill_slots_of(rank, lanes)?);
        }
        if let Some(drafter) = &self.drafter { drafter.prepare_workspace()?; }
        self.synchronize()
    }

    /// `--decode-graphs false` keeps the eager oracle available.
    pub fn set_decode_graphs(&mut self, enabled: bool) { self.use_graphs = enabled; }

    /// Canonical tail/drafter capture policy for GLM 5.3 Flash under bucketed decode graphs.
    pub(super) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
        BucketedTailCapturePolicy::ExactRowOutsideGraph;

    /// Whether `DECODE_GRAPH_BUCKETS=auto` is physically qualified for `(ranks, decode_rows)`.
    /// Single-GPU wide decode (`<= 128`) and 2xRTX `m64` (`<= 64`) are qualified; newly widened
    /// 2xRTX `m128` stays exact-row under `auto` until measured while `on` opts in explicitly.
    pub const fn buckets_qualified_for(ranks: usize, decode_rows: usize) -> bool {
        ranks <= 1 || decode_rows <= DECODE_ROWS
    }

    /// Configures zero-waste `*d_live_rows` bucketed decode graphs (`[1, 4, 8, 16, 32, 48, 64]`,
    /// extended with `[96, 128]` for wide decode) after peer, core, native, and attention placement
    /// are attached. `reserve` is the admitted per-rank graph reserve [`Self::configure_graph_cache`]
    /// attaches with; a zero reserve on every rank runs decode eagerly, so `on` fails closed.
    /// Returns whether bucketed decode graphs are active.
    pub fn set_decode_graph_buckets(&mut self, mode: DecodeGraphBuckets,
        reserve: &[cuteafd_loader_placement::placement::graph_reserve::Resolved]) -> Result<bool> {
        self.decode_graph_buckets = mode;
        let effective = match mode {
            DecodeGraphBuckets::Auto if !Self::buckets_qualified_for(self.ranks(), self.decode_rows) => {
                tracing::info!(
                    family = "glm5_flash",
                    ranks = self.ranks(),
                    decode_rows = self.decode_rows,
                    "decode graph buckets: auto keeps exact-row graphs for wide 2xRTX decode until measured"
                );
                DecodeGraphBuckets::Off
            }
            // Graph memory and speed are measured for K8 and FP8 cores only (#882). `on` runs the others too.
            DecodeGraphBuckets::Auto if !self.core.iter().flatten().all(core::Rank::live_route_measured) => {
                tracing::info!(
                    family = "glm5_flash",
                    "decode graph buckets: auto keeps exact-row graphs for K6 and BF16 cores until measured; \
                     DECODE_GRAPH_BUCKETS=on runs them"
                );
                DecodeGraphBuckets::Off
            }
            other => other,
        };
        let buckets = zero_waste_row_buckets(self.decode_rows);
        let active = crate::shared::decode_graph::resolve_decode_graph_buckets_with_preflight(
            "glm5_flash",
            mode,
            crate::shared::decode_graph::DecodeGraphState::effective(self.use_graphs, reserve.iter().copied()),
            buckets,
            (effective != mode).then_some(crate::shared::decode_graph::BucketReason::FamilyUnqualified),
            || self.live_decode_requirements(),
            |buckets| {
                let mut thresholds = glmf_projection_thresholds(self.decode_rows);
                for core_rank in self.core.iter().flatten() {
                    for projection in core_rank.projections_thresholds(self.decode_rows)? {
                        thresholds.push(projection);
                    }
                }
                check_bucket_thresholds(buckets, &thresholds)
            },
        )?;
        if active {
            Self::TAIL_CAPTURE_POLICY.validate("glm5_flash tail", None)?;
        }
        self.decode_buckets_active.set(active);
        Ok(active)
    }

    pub fn decode_buckets_active(&self) -> bool {
        self.decode_buckets_active.get()
    }

    /// Allocate and bind a BMS launch's pages (#419 stage 1), after every attachment and the
    /// decode-graph switch: one GPU holding every MLA layer, graphless, one prefill unit at a
    /// time, decode steps of at most 64 rows. The launch gate (`select_launch`) refused every
    /// other setup before anything was allocated; these checks keep the engine to it. Nothing for
    /// another record.
    pub fn bind_bms(&mut self) -> Result<()> {
        if !self.cfg.kv_cache.is_bms() { return Ok(()); }
        ensure!(self.bms.is_none(), "GLM Flash BMS pages bound twice");
        ensure!(self.peer.is_none() && self.context_mode.is_none() && self.context.is_none() && self.layer_execution.is_none()
            && self.tp2.is_none(), "GLM Flash BMS pages are served by one GPU holding every MLA layer \
            (no --split-device: no head split, layers or context placement, no TP2 experts)");
        ensure!(!self.use_graphs && !self.graphs_ready.get() && !self.decode_buckets_active(),
            "GLM Flash BMS pages decode without CUDA graphs (DECODE_GRAPHS=off)");
        ensure!(self.prefill_waves == 1, "GLM Flash BMS pages prefill one unit at a time (PREFILL_WAVES=1), not {}",
            self.prefill_waves);
        ensure!(self.decode_rows == DECODE_ROWS, "GLM Flash BMS pages decode at most {DECODE_ROWS} rows a step (no wide \
            {WIDE_DECODE_ROWS}-row BMS writer): DECODE_ROWS of at most {DECODE_ROWS}");
        let holds: Vec<bool> = self.weights.layers.iter().map(|layer| layer.attention == GlmNextAttention::Mla
            && layer.attention_share.present()).collect();
        ensure!(self.weights.layers.iter().all(|layer| layer.attention != GlmNextAttention::Mla || layer.attention_share.present()),
            "GLM Flash BMS pages need every MLA layer on this GPU");
        let pools: Vec<Option<cuteafd_ffi::CuteafdDeviceBuffer>> = self.caches.kv.iter().map(|kv| kv.as_ref().map(|kv| kv.buffer))
            .collect();
        let device = crate::shared::memory::device::Device { library: self.library, id: self.device };
        self.bms = Some(super::bms::GlmfBms::new(device, self.stream, self.programs, &self.cfg, &holds, &pools, self.slots,
            self.decode_rows, self.prefill_rows, self.prefill_waves)?);
        Ok(())
    }

    /// Whether the latent pages are BMS pages.
    pub fn bms_pages(&self) -> bool { self.cfg.kv_cache.is_bms() }

    /// Seal, on the engine stream, every BMS page the host commits `(placement, length before)`
    /// completed (each placement's committed length now): after a decode round's accept loop and
    /// after each teacher-forced or replayed append piece, before the next step, the drafter
    /// commit, any prefix capture or fork and any release. Nothing without BMS pages.
    pub fn seal_committed(&self, commits: &[(&GlmfPlacement, usize)]) -> Result<()> {
        let Some(bms) = &self.bms else { return Ok(()) };
        let pages = commits.iter().map(|(placement, _)| super::bms::page_ids(&placement.pages)).collect::<Result<Vec<_>>>()?;
        let commits = commits.iter().zip(&pages).map(|(&(placement, before), pages)| Ok((usize::try_from(placement.slot)
            .context("GLM Flash BMS commit of a sequence without a KDA slot")?, &pages[..], before, placement.len)))
            .collect::<Result<Vec<_>>>()?;
        bms.seal_commits(commits)
    }

    /// The open-page segment every prefix mark of this engine carries (None without BMS pages):
    /// the last region of [`Self::slot_regions_on`].
    pub fn bms_mark_segment(&self) -> Option<cuteafd_core::BmsMarkSegment> {
        self.bms.as_ref().map(super::bms::GlmfBms::mark_segment)
    }

    pub(super) fn active_step_header(&self, rank: usize) -> Option<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        self.active_step_header.get(rank).and_then(Cell::get)
    }

    pub(super) fn active_live_rows(&self, rank: usize) -> *const u32 {
        self.active_step_header(rank).map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
    }

    pub(super) fn enter_live_rows(&self, rank: usize, header: cuteafd_ffi::DecodeStepHeaderDeviceRef) -> LiveRowsScope<'_, 'a> {
        let previous = self.active_step_header[rank].replace(Some(header));
        LiveRowsScope { engine: self, rank, previous }
    }

    fn live_decode_requirements(&self) -> LiveDecodeRequirements {
        if self.layer_execution.is_some() {
            return LiveDecodeRequirements::ineligible(
                "requires rank-local decode graphs (not per-layer execution)",
            );
        }
        let all_layers = shard_layers(
            &self.weights.layers,
            self.peer.as_ref().map(|p| p.layers.as_slice()),
        );
        let has_moe = all_layers.clone().any(|l| !l.dense);
        let abi_reqs = glmf_live_decode_abi_requirements(
            has_moe,
            self.ranks(),
            !self.core.is_empty(),
            self.tp2.is_some()
                || matches!(&self.local, Some((_, Experts::LocalNative(local))) if local.sums_f32())
                || self.static_partial.as_ref().is_some_and(|partial| partial.lane.sums_f32()),
            self.embedding.device_gather() && self.embedding.supports_live_gather(),
        );
        let caps = LiveDecodeCaps {
            missing_live_decode_abi: self.library.missing_live_decode_abi(abi_reqs),
            decode_rows: self.decode_rows,
            ranks: self.ranks(),
            dense_intermediate: self.cfg.dense_intermediate,
            moe_intermediate: self.cfg.moe_intermediate,
            kda_state: self.kda_state,
            kda_output_shard: self.kda_output_shard,
            kda_fp32_partials: self.kda_fp32_partials,
            index_cache: self.index_cache,
            context_split: self.context.is_some(),
        };
        evaluate_live_decode_requirements(
            &caps,
            all_layers,
            self.programs,
            self.core.iter().flatten().map(|rank| rank.live_decode_requirements(self.decode_rows)),
        )
    }

    /// Attach the admitted rank-local sites before any first-use capture. No
    /// observed shape used at least half the cycles of a band, so none pin.
    pub fn configure_graph_cache(&self, graphs: &cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::GlmfGraphs)
        -> Result<()> {
        use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
        if !self.use_graphs || self.layer_execution.is_some() { return Ok(()); }
        for rank in 0..self.ranks() {
            let device = if rank == 0 { self.device } else { self.peer()?.device };
            let site = Site { name: "glm5_flash.decode_local", cycle: Cycle::Decode,
                preference: Preference::Adaptive, bootstrap: graphs.bootstraps[rank],
                basis: Basis::Bytes, spans_devices: false };
            let policy = graphs.policies[rank];
            self.graphs_of(rank).borrow_mut().attach_device(self.library, device, policy.bytes, site)?;
            crate::shared::decode_graph::device::set_reserve_policy(device, policy)?;
            drop(self.decode_workspace_of(rank)?);
        }
        let streams = (0..self.ranks()).map(|rank| Ok((if rank == 0 { self.device } else { self.peer()?.device }, self.stream_of(rank))))
            .collect::<Result<Vec<_>>>()?;
        *self.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.library, &streams)?);
        self.graphs_ready.set(true);
        Ok(())
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        // SAFETY: all graphs pin only persistent engine buffers.
        unsafe { cycles.begin_persistent(|visit| {
            for rank in 0..self.ranks() {
                let device = if rank == 1 { self.peer()?.device } else { self.device };
                visit(device, "glm5_flash.decode_local", false, &mut *self.graphs_of(rank).borrow_mut())?;
            }
            Ok(())
        }) }
    }

    fn observe_graphs_completed(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        for rank in 0..self.ranks() { self.graphs_of(rank).borrow_mut().cache_tick(); }
        // SAFETY: the complete primitive submitted every rank's launches.
        unsafe { cycles.complete() }
    }

    /// Installs the exact admitted routed inventory on both head-split GPUs. Graphs
    /// and workspaces must not yet exist: their pointers depend on these homes.
    pub fn install_tp2(&mut self, ranks: [Box<dyn RtxExpertLayer + 'a>; 2]) -> Result<()> {
        let peer = self.peer()?;

        let layers = ranks[0].layers().to_vec();
        ensure!(!layers.is_empty() && layers.windows(2).all(|ids| ids[0] < ids[1])
            && layers == ranks[1].layers()
            && layers.iter().all(|&id| self.weights.layers.get(id).is_some_and(|l| !l.dense)),
            "invalid GLM Flash TP2 routed inventory {layers:?}");
        ensure!(self.expert_routing.is_none() && self.tp2.is_none() && self.decode_workspace.borrow().is_none()
            && self.prefill_slots.borrow().is_empty() && peer.decode_workspace.borrow().is_none()
            && peer.prefill_slots.borrow().is_empty(), "install TP2 before step workspace allocation");
        for (rank, r) in ranks.iter().enumerate() {
            ensure!(r.shard() == RtxShard::Tp2 { rank: rank as u8 }
                && r.device() == if rank == 0 { self.device } else { peer.device }
                && r.partial() == ranks[0].partial(), "TP2 rank {rank} does not match head split");
        }
        let routes = PeerExchange::new_abortable(self.library,
            [RankDevice { device: self.device, stream: self.stream }, RankDevice { device: peer.device, stream: peer.stream }],
            2 * self.prefill_waves, PackedRoutes::new(self.prefill_rows.max(self.decode_rows), self.cfg.topk).bytes,
            PackedRoutes::new(self.decode_rows, self.cfg.topk).bytes)?;
        routes.trace_identity("glmf-tp2-routes");
        for (rank, producer) in [RankDevice { device: self.device, stream: self.stream },
            RankDevice { device: peer.device, stream: peer.stream }].into_iter().enumerate() {
            self.exchange()?.require_cooperative_producer_stream(rank, producer)?;
            routes.require_cooperative_producer_stream(rank, producer)?;
        }
        let combine = FusedCombine::new(self.library, ExchangeDtype::Bf16)?;
        let interval = std::env::var("CUTEAFD_ROUTE_CHECK").ok().map(|s| s.parse::<usize>())
            .transpose().context("CUTEAFD_ROUTE_CHECK must be a nonnegative step interval")?.unwrap_or(0);
        self.tp2 = Some(Tp2Experts { layers, ranks: ranks.map(RefCell::new), combine, routes,
            source: Cell::new(RouteSource::Replicated), checking: Cell::new(false), checks: RefCell::new(Default::default()),
            interval, steps: Cell::new(0), schedule: RefCell::new(None), unit_checks: RefCell::new(None) });
        Ok(())
    }

    pub fn require_live(&self) -> Result<()> {
        use crate::shared::peer_split::{TerminalPeerError, TerminalState};
        let state = self.terminal.get();
        if state != TerminalState::Active { return Err(TerminalPeerError::Closed(state).into()); }
        if let Some(exchange) = &self.exchange { exchange.require_live()?; }
        if let Some(tp2) = &self.tp2 { tp2.routes.require_live()?; }
        if let Some(drafter) = &self.drafter { drafter.require_live()?; }
        Ok(())
    }

    fn terminal_links(&self, mut action: impl FnMut(&mut SparkLink<'a>) -> Result<()>) -> Result<()> {
        let mut failures = Vec::new();
        if let Some(Experts::Spark { transport, .. }) = &self.experts {
            let mut link = transport.try_borrow_mut()?;
            if let Err(error) = action(&mut link) { failures.push(format!("{error:#}")); }
        }
        ensure!(failures.is_empty(), "{}", failures.join("; ")); Ok(())
    }

    /// Request-local cancellation (#1817, `pair::submit_recoverable`). GLM
    /// Flash reads no host token table, so only a failure raised before the
    /// body queued anything is request-local: it leaves no device, peer, Spark
    /// or drafter work to drain and the exchange stays Active. Every other
    /// failure retires through [`Self::shutdown_submission`].
    fn cancel_submission(&self, kind: crate::shared::experts::rtx::pair::Recovery) -> Result<()> {
        use crate::shared::experts::rtx::pair::Recovery;
        ensure!(kind == Recovery::BeforeSubmission, "GLM Flash has no request-local {kind:?} recovery");
        Ok(())
    }

    /// Run the serving callback with all engine-owned queues, streams and the
    /// module pinned. Only a proven drain permits Drop, including on unwind.
    /// SchedulerGpuOwners separately retains the selector, marks and host cache.
    pub(super) fn with_serving_owners<T>(mut self, library: &std::sync::Arc<NativeLibrary>,
        body: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        use std::mem::ManuallyDrop;
        ensure!(std::ptr::eq(self.library, library.as_ref()), "GLM Flash native library owner mismatch");
        self.serving_owners = true;
        let owners = ManuallyDrop::new((self, library.clone()));
        let engine = &owners.0;
        let result = body(engine);
        // A failed KV-tier shutdown bypasses the scheduler retirement hook.
        // Do not touch DMA targets or retry drainage on a quarantined library.
        let quarantine = "GLM Flash serving storage quarantined";
        if engine.library.is_quarantined_after_failed_drain() {
            use crate::shared::experts::rtx::pair::StepFailure;
            // The scheduler may already have returned the typed terminal error.
            // Otherwise a quarantined library makes even a local error terminal.
            let cause = result.err().unwrap_or_else(|| anyhow::anyhow!("serving queues failed to retire"));
            if StepFailure::is_terminal(&cause) {
                return Err(cause.context(quarantine));
            }
            return Err(StepFailure::Terminal { cause, drain: quarantine.into() }.into());
        }
        if let Err(error) = engine.shutdown_submission() {
            engine.retain_serving_storage();
            return with_retirement(result, Err(error)).context(quarantine);
        }
        drop(ManuallyDrop::into_inner(owners));
        result
    }

    pub(super) fn retain_serving_storage(&self) {
        self.terminal.set(crate::shared::peer_split::TerminalState::Retained);
        self.library.quarantine_module_after_failed_drain();
    }

    pub(super) fn shutdown_submission(&self) -> Result<()> {
        use crate::shared::{experts::rtx::pair::{teardown, Teardown}, peer_split::{TerminalPeerError, TerminalState}};
        match self.terminal.get() {
            TerminalState::Drained => return Ok(()),
            TerminalState::Active => self.terminal.set(TerminalState::Aborting),
            state => return Err(TerminalPeerError::Closed(state).into()),
        }
        let result = teardown(&mut Teardown {
            abort: || {
                let home = crate::shared::memory::device::Device { library: self.library, id: self.device };
                home.run(|| self.publish_tp2_abort())
            },
            ranks: || self.drain_streams(),
            links: || self.terminal_links(|link| link.terminal_quiesce()),
            copies: || self.terminal_links(|link| link.terminal_drain_copies()),
            graphs: || {
                self.terminal_links(|link| link.terminal_release())?;
                self.layer_waves.borrow_mut().clear();
                for rank in 0..self.ranks() {
                    self.on(rank, || { *self.graphs_of(rank).borrow_mut() =
                    GraphBank::with_family("glm5_flash"); Ok(()) })?;
                }
                Ok(())
            },
            finish: |drained| {
                self.terminal.set(if drained { TerminalState::Drained } else { TerminalState::Retained });
                for exchange in self.exchange.iter().map(|exchange| exchange.as_ref()).chain(self.tp2.iter().map(|tp2| &tp2.routes)) {
                    exchange.finish_terminal(drained);
                }
                if let Some(drafter) = &self.drafter { drafter.finish_terminal(drained); }
            },
        });
        if self.serving_owners {
            result.inspect_err(|error| {
                self.retain_serving_storage();
                tracing::error!(%error, "GLM Flash submission failed to drain; retaining all serving owners");
            })
        } else {
            // Standalone diagnostics own scratch outside the engine and cannot
            // safely return to their caller while queued work may still use it.
            crate::shared::decode_graph::fatal_drain(result, "GLM Flash diagnostic shutdown");
            Ok(())
        }
    }

    fn publish_tp2_abort(&self) -> Result<()> {
        let mut failures = Vec::new();
        for exchange in self.exchange.iter().map(|exchange| exchange.as_ref()).chain(self.tp2.iter().map(|tp2| &tp2.routes)) {
            if let Err(error) = exchange.publish_abort() { failures.push(format!("{error:#}")); }
        }
        if let Some(drafter) = &self.drafter {
            if let Err(error) = drafter.publish_abort() { failures.push(format!("draft bridge: {error:#}")); }
        }
        ensure!(failures.is_empty(), "GLM Flash TP2 abort publication: {}", failures.join("; "));
        Ok(())
    }

    fn abort_tp2_or_terminate(&self) {
        // Rank 1 can fail inside its device scope; publish from the exchange's home device.
        let home = crate::shared::memory::device::Device { library: self.library, id: self.device };
        crate::shared::decode_graph::fatal_drain(home.run(|| self.publish_tp2_abort()),
            "GLM Flash RTX enqueue abort");
    }

    /// Resolve lazy expert/helper code before either stream can queue a peer wait.
    pub fn prime_tp2(&self) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return self.prime_local() };
        let lanes = if self.pipelined() { self.prefill_waves } else { 1 };
        for rank in 0..2 {
            drop(self.decode_workspace_of(rank)?);
            drop(self.prefill_slots_of(rank, lanes)?);
        }
        for rank in 0..2 {
            let decode = self.decode_workspace_of(rank)?;
            let lanes = self.prefill_slots_of(rank, lanes)?;
            let w = if self.prefill_rows >= self.decode_rows { &lanes[0] }
                else { decode.as_ref().context("TP2 priming decode workspace")? };
            let rows = w.rows;
            self.on(rank, || {
                // SAFETY: startup owns these workspaces; no graph/peer wait has been queued.
                unsafe { self.library.cuda_zero_bytes_async(w.x.buffer, rows * self.cfg.hidden * 2,
                    self.stream_of(rank))?; }
                let layer = tp2.layers[0];
                let weights = if rank == 0 { &self.weights.layers[layer] } else { &self.peer()?.layers[layer] };
                self.router_on(rank, w, weights, rows, &[Span { first: 0, rows }])?;
                let cap = if self.prefill_rows >= self.decode_rows { PREFILL_CAP } else { decode_cap(rows) };
                self.ffn_on(rank, w, weights, self.cfg.moe_intermediate, cap,
                    w.shared.buffer.ptr, Scalar::I32(rows as i32))
            })?;
        }
        // Native shared FFNs wait on their peer: enqueue both before draining either stream.
        for rank in 0..2 {
            let decode = self.decode_workspace_of(rank)?;
            let lanes = self.prefill_slots_of(rank, lanes)?;
            let w = if self.prefill_rows >= self.decode_rows { &lanes[0] }
                else { decode.as_ref().context("TP2 priming decode workspace")? };
            self.on(rank, || {
                self.prime_lane(rank, tp2.ranks[rank].borrow_mut().as_mut(), &tp2.combine, w)?;
                // SAFETY: the engine owns this stream.
                unsafe { self.library.cuda_stream_synchronize(self.stream_of(rank)) }
            })?;
        }
        Ok(())
    }

    /// Every program of one card's lane, after its router and shared expert ran on `w`.
    fn prime_lane(&self, rank: usize, experts: &mut (dyn RtxExpertLayer + 'a), combine: &FusedCombine<'a>,
        w: &Workspace<'_>) -> Result<()> {
        let rows = w.rows;
        if experts.uses_fp8_input() {
            let grid = self.quantize_grid.blocks(rows, self.cfg.hidden);
            // SAFETY: the scale section follows the FP8 values in the admitted wire buffer.
            self.run_on(rank, false, "expert_input_quant", &[("source_ptr", w.x.buffer.ptr),
                ("values_ptr", w.wire.buffer.ptr), ("scale_rows_ptr", unsafe {
                    w.wire.buffer.ptr.cast::<u8>().add(self.cfg.hidden).cast() }),
                ("scale_mma_ptr", w.scratch.buffer.ptr)], &[Scalar::I32(rows as i32), Scalar::I32(grid as i32)])?;
        }
        let input = tp2_input(experts, w.wire.buffer.ptr, w.x.buffer.ptr);
        let routes = Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
        // SAFETY: the caller keeps the maximum-capacity startup input/routes live until it has synchronized the stream.
        unsafe {
            prime_programs(experts, input, routes, rows, self.stream_of(rank))?;
        }
        self.add_shared(rank, experts, combine, w, rows, w.delta.buffer.ptr)
    }

    /// The same for FP32 lanes on the one card: a decode graph that captures them must not load or bind anything.
    fn prime_local(&self) -> Result<()> {
        if let Some((layers, Experts::LocalNative(local))) = &self.local {
            if !local.sums_f32() { return Ok(()); }
            let decode = self.decode_workspace_of(0)?;
            let lanes = self.prefill_slots_of(0, if self.pipelined() { self.prefill_waves } else { 1 })?;
            let wide = self.prefill_rows >= self.decode_rows;
            let w = if wide { &lanes[0] } else { decode.as_ref().context("priming decode workspace")? };
            let (layer, rows) = (layers[0], w.rows);
            let weights = &self.weights.layers[layer];
            // SAFETY: startup owns this workspace and stream; no graph has been captured.
            unsafe { self.library.cuda_zero_bytes_async(w.x.buffer, rows * self.cfg.hidden * 2, self.stream)?; }
            self.router_on(0, w, weights, rows, &[Span { first: 0, rows }])?;
            self.ffn(w, weights, self.cfg.moe_intermediate, if wide { PREFILL_CAP } else { decode_cap(rows) },
                w.shared.buffer.ptr, Scalar::I32(rows as i32))?;
            self.prime_lane(0, local.experts.borrow_mut().as_mut(), &local.combine, w)?;
            // SAFETY: the engine owns this stream.
            return unsafe { self.library.cuda_stream_synchronize(self.stream) };
        }
        let Some(partial) = &self.static_partial else { return Ok(()) };
        if !partial.lane.sums_f32() { return Ok(()); }
        let decode = self.decode_workspace_of(0)?;
        let w = decode.as_ref().context("priming static partial decode workspace")?;
        let (layer, rows) = (partial.first_layer, w.rows);
        ensure!(rows <= partial.max_rows, "static partial prime rows {rows} exceed max_rows {}", partial.max_rows);
        let &(bitset_off, _) = partial.layers.get(&layer).context("missing first static partial layer bitset")?;
        let weights = &self.weights.layers[layer];
        // SAFETY: startup owns this workspace and stream; no graph has been captured.
        unsafe { self.library.cuda_zero_bytes_async(w.x.buffer, rows * self.cfg.hidden * 2, self.stream)?; }
        self.router_on(0, w, weights, rows, &[Span { first: 0, rows }])?;
        self.ffn(w, weights, self.cfg.moe_intermediate, decode_cap(rows),
            w.shared.buffer.ptr, Scalar::I32(rows as i32))?;
        let mut experts = partial.lane.experts.borrow_mut();
        if experts.uses_fp8_input() {
            let grid = self.quantize_grid.blocks(rows, self.cfg.hidden);
            // SAFETY: the scale section follows the FP8 values in the admitted wire buffer.
            self.run_on(0, false, "expert_input_quant", &[("source_ptr", w.x.buffer.ptr),
                ("values_ptr", w.wire.buffer.ptr), ("scale_rows_ptr", unsafe {
                    w.wire.buffer.ptr.cast::<u8>().add(self.cfg.hidden).cast() }),
                ("scale_mma_ptr", w.scratch.buffer.ptr)], &[Scalar::I32(rows as i32), Scalar::I32(grid as i32)])?;
        }
        // Split routes through layer's resident bitset so cold slots become -1 before priming.
        // SAFETY: route_ids, bitset, rtx_ids and cold_masks are live device buffers of `rows` rows.
        unsafe {
            self.library.split_routes_by_bitset(
                w.route_ids.buffer.ptr,
                partial.bitset_ptr(bitset_off),
                partial.rtx_ids.buffer.ptr,
                partial.cold_masks.buffer.ptr,
                rows,
                self.cfg.topk,
                self.cfg.experts,
                self.stream,
            )?;
        }
        let input = tp2_input(experts.as_ref(), w.wire.buffer.ptr, w.x.buffer.ptr);
        let routes = Routes { ids: partial.rtx_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
        // SAFETY: startup keeps decode workspace + split buffers live until stream sync below.
        unsafe {
            prime_programs(experts.as_mut(), input, routes, rows, self.stream)?;
        }
        self.add_shared(0, experts.as_ref(), &partial.lane.combine, w, rows, w.delta.buffer.ptr)?;
        // SAFETY: the engine owns this stream.
        unsafe { self.library.cuda_stream_synchronize(self.stream) }
    }

    /// After graph warm-up: eager fixed-width prefill and decode diagnostics
    /// select replicated routes or the already-reserved broadcast fallback.
    pub fn check_tp2_routes(&self) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return Ok(()) };
        let mut allocator = Allocator::new(self.pages, self.slots);
        let rows = 512.min(self.max_context.saturating_sub(1));
        ensure!(rows > 0, "TP2 route diagnostics need at least two context rows");
        let mut placement = allocator.admit(rows + 1)?;
        let tokens: Vec<u32> = (0..rows).map(|i| (i % self.cfg.vocab_size) as u32).collect();
        *tp2.schedule.borrow_mut() = Some(Default::default());
        tp2.checking.set(true);
        self.prefill_units_with(&mut placement, &tokens, false, false, None, 1, None, None, None)?;
        *tp2.schedule.borrow_mut() = Some(Default::default());
        tp2.checking.set(true);
        self.decode_step(&mut [(&mut placement, 1)], &[1], None, false, None, None, true)?;
        self.synchronize()?;
        cuteafd_bench::context::set_resolved("route-source", tp2.source.get().label());
        Ok(())
    }

    /// Install `#1520` Step 2b/Step 3 partial-layer expert cache on GPU 0 before binding homes.
    /// Allocates the exact admitted bitset and split buffers (`OWNER_LANE_META`, `OWNER_SPLIT_WORK`)
    /// and — when `cache.online.is_some()` (`EXPERT_SWAP_BOUNDARY=on`) — attaches `#1518` expert pull,
    /// allocates `OWNER_LANE_META_STAGE`, and initializes the Arm 3 online swap coordinator so
    /// `memory_report::reconcile` reports `other_bytes == 0`.
    pub fn install_static_partial(
        &mut self,
        library_arc: &'a std::sync::Arc<NativeLibrary>,
        lane: Rc<LocalLane<'a>>,
        cache: &cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::StaticExpertCacheAdmission,
        spark_peers: &[std::net::SocketAddr],
    ) -> Result<()> {
        ensure!(
            self.expert_routing.is_none() && self.static_partial.is_none(),
            "install static partial expert cache before binding homes"
        );
        ensure!(
            self.ranks() == 1 && !cache.partial_layer_ids.is_empty(),
            "static partial expert cache requires 1 coordinator GPU and nonempty partial layers"
        );
        ensure!(
            !(cache.online.is_some() && self.drafter.is_some()),
            "EXPERT_SWAP_BOUNDARY=on refuses speculative drafting (strict spec == decode bitwise contract)"
        );
        let installed = native_local_layers(lane.experts.borrow().as_ref(), self.device)?;
        for &layer in &cache.partial_layer_ids {
            ensure!(
                self.weights.layers.get(layer).is_some_and(|w| !w.dense)
                    && installed.binary_search(&layer).is_ok(),
                "static partial expert layer {layer} missing from installed RTX lane {installed:?}"
            );
        }
        let bitset_bytes = usize::try_from(cache.bitset_bytes)?;
        let expected_words = cuteafd_core::expert_cache::resident_bitset_words(self.cfg.experts);
        ensure!(
            cache.bitset_stride_bytes == expected_words * 8,
            "static partial bitset stride {} != expected {}",
            cache.bitset_stride_bytes,
            expected_words * 8
        );
        let mut host_bitsets = vec![0u8; bitset_bytes];
        let mut layers = std::collections::BTreeMap::new();
        let mut partial_idx = 0usize;
        let mut partial_stagings = std::collections::BTreeMap::new();
        for &(layer_id, ref staging) in &cache.rtx_layers {
            if cache.partial_layer_ids.binary_search(&layer_id).is_err() {
                continue;
            }
            let offset = partial_idx
                .checked_mul(cache.bitset_stride_bytes)
                .context("static partial bitset offset overflow")?;
            let end = offset
                .checked_add(cache.bitset_stride_bytes)
                .context("static partial bitset end overflow")?;
            ensure!(end <= host_bitsets.len(), "static partial bitset exceeds admitted table");
            let mask = staging.resident_bitset();
            ensure!(mask.len() == expected_words, "layer {layer_id} bitset word count mismatch");
            for (word_idx, &word) in mask.iter().enumerate() {
                let dst = offset + word_idx * 8;
                host_bitsets[dst..dst + 8].copy_from_slice(&word.to_le_bytes());
            }
            let resident_count: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
            let all_resident = resident_count == self.cfg.experts;
            layers.insert(layer_id, (offset, all_resident));
            partial_stagings.insert(layer_id, staging);
            partial_idx += 1;
        }
        ensure!(
            layers.len() == cache.partial_layer_ids.len(),
            "static partial bitset count {} != partial layer count {}",
            layers.len(),
            cache.partial_layer_ids.len()
        );
        let bitsets = Dev::new(
            self.library,
            bitset_bytes,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
        )?;
        let rtx_ids = Dev::new(
            self.library,
            usize::try_from(cache.split_rtx_ids_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;
        let cold_masks = Dev::new(
            self.library,
            usize::try_from(cache.split_cold_masks_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;
        let hot_plus_shared = Dev::new(
            self.library,
            usize::try_from(cache.split_hot_shared_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;

        let online = if let Some(online_cfg) = &cache.online {
            use crate::shared::experts::{
                cache::{
                    ExpertCodePair, GpuRepackExecutor, MasterLayerInit, MasterResidentTable,
                    OnlinePolicyConfig, OnlineSwapCoordinator, PullTransportClient, SwapEpoch,
                    WaveRouteObserver,
                },
                exl3::fitq2::residency_for_fitq2_layer,
                pull::now_ns,
                pull_attach,
            };
            use cuteafd_loader_placement::V41Exl3Layer;

            let mut device_targets = std::collections::BTreeMap::new();
            let mut target_geoms = std::collections::BTreeMap::new();
            let mut swappable_layer_ids = Vec::new();
            let mut inits = Vec::with_capacity(cache.partial_layer_ids.len());
            for &layer_id in &cache.partial_layer_ids {
                let staging = partial_stagings[&layer_id];
                // Complete layers (`resident_experts.is_none()`) stay fixed on `skip_spark = true`
                // and are excluded from online swapping; only genuinely partial-residency layers
                // enter `MasterResidentTable` and `WaveRouteObserver`.
                if staging.resident_experts.is_none() {
                    continue;
                }
                let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
                if !layout.partial_residency {
                    continue;
                }
                let target = lane
                    .experts
                    .borrow()
                    .fitq2_swap_target(layer_id)?
                    .with_context(|| format!("layer {layer_id} does not expose FITQ 2.0 online swap buffers"))?;
                target_geoms.insert(layer_id, target.geometry());
                let raw_codes = online_cfg
                    .expert_codes
                    .get(&layer_id)
                    .with_context(|| format!("missing online expert_codes for layer {layer_id}"))?;
                let expert_codes = raw_codes
                    .iter()
                    .map(|&(fc1_marker, fc2_marker)| ExpertCodePair { fc1_marker, fc2_marker })
                    .collect();
                let &(bitset_off, _) = layers.get(&layer_id).context("missing layer bitset offset")?;
                inits.push(MasterLayerInit {
                    layer_id,
                    layout,
                    gated: staging.gated,
                    expert_codes,
                    descriptor_map: staging.descriptor_map.clone(),
                    resident_bitset: staging.resident_bitset(),
                    bitset_device_offset: bitset_off,
                });
                swappable_layer_ids.push(layer_id);
                device_targets.insert(layer_id, target);
            }

            if inits.is_empty() {
                // All cached layers are complete (`skip_spark = true`); run as fixed static residency.
                self.library.copy_h2d(bitsets.buffer, &host_bitsets)?;
                None
            } else {
            let master = MasterResidentTable::new(inits, online_cfg.k_stage)?;
            // Upload post-k_stage descriptor_map and resident_bitset once at startup so GPU 0
            // begins in exact SwapEpoch(0) sync before priming and before any CUDA graph capture.
            let mut layer_stage_map = std::collections::BTreeMap::new();
            let mut stage_cursor = 0usize;
            for (&layer_id, state) in master.layers() {
                let target = &device_targets[&layer_id];
                let mut desc_le = vec![0u8; state.descriptor_map_bytes()];
                state.write_descriptor_map_le(&mut desc_le)?;
                self.library.copy_h2d(target.descriptor_map, &desc_le)?;

                let bit_slice = &mut host_bitsets
                    [state.bitset_device_offset..state.bitset_device_offset + state.bitset_bytes()];
                state.write_bitset_le(bit_slice)?;

                let resident_count: usize = state.resident_bitset.iter().map(|w| w.count_ones() as usize).sum();
                if let Some(entry) = layers.get_mut(&layer_id) {
                    entry.1 = resident_count == self.cfg.experts;
                }
                let desc_stage_off = stage_cursor;
                stage_cursor += state.descriptor_map_bytes();
                let bit_stage_off = stage_cursor;
                stage_cursor += state.bitset_bytes();
                layer_stage_map.insert(layer_id, (desc_stage_off, bit_stage_off, target.descriptor_map.ptr));
            }
            self.library.copy_h2d(bitsets.buffer, &host_bitsets)?;

            let ring_depth = cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING;
            let stage_bytes = usize::try_from(online_cfg.lane_meta_stage_bytes)?;
            let frame_bytes = stage_cursor.max(256);
            let required_stage_bytes = frame_bytes
                .checked_mul(ring_depth)
                .context("online lane_meta_stage ring bytes overflow")?;
            ensure!(
                required_stage_bytes <= stage_bytes,
                "online lane_meta_stage ring {required_stage_bytes} exceeds admitted {stage_bytes}"
            );
            let lane_meta_stage = HostAllocation::new(
                self.library,
                stage_bytes,
                Tag::staging(cuteafd_core::expert_cache::OWNER_LANE_META_STAGE),
            )?;
            let lane_meta_stage_alias = self
                .library
                .cuda_host_buffer_device_alias(lane_meta_stage.buffer)?
                .ptr;

            // Attach `#1518` expert pull transport; if attach fails (e.g. Spark export ring
            // unavailable), degrade cleanly to static residency without crashing serving!
            let (pull_client, area_lease) = if spark_peers.len() == online_cfg.spark_world {
                match pull_attach::attach(
                    library_arc,
                    spark_peers,
                    &[self.device],
                    usize::try_from(online_cfg.pull_area_logical_bytes)?,
                    false,
                ) {
                    Ok((transport, _)) => match PullTransportClient::new(transport, 0, online_cfg.spark_world) {
                        Ok(client) => {
                            let lease = client.area_lease();
                            (Some(client), Some(lease))
                        }
                        Err(err) => {
                            tracing::warn!(%err, "EXPERT_SWAP_BOUNDARY=on: pull area lease failed; falling back to static residency");
                            (None, None)
                        }
                    },
                    Err(err) => {
                        tracing::warn!(%err, "EXPERT_SWAP_BOUNDARY=on: #1518 pull attach failed; falling back to static residency");
                        (None, None)
                    }
                }
            } else {
                tracing::warn!(
                    peers = spark_peers.len(),
                    world = online_cfg.spark_world,
                    "EXPERT_SWAP_BOUNDARY=on: peer count disagrees with admitted world; falling back to static residency"
                );
                (None, None)
            };

            let repack = GpuRepackExecutor::new(
                self.library,
                area_lease,
                vec![Box::new(Rc::clone(&lane))],
                device_targets,
                online_cfg.staging_slots,
            )?;
            let start_ns = now_ns();
            let policy_cfg = OnlinePolicyConfig {
                max_in_flight: online_cfg.staging_slots,
                max_swaps_per_step: online_cfg.staging_slots,
                ..Default::default()
            };
            let coordinator = OnlineSwapCoordinator::new(
                policy_cfg,
                master,
                target_geoms,
                1,
                online_cfg.staging_slots,
                online_cfg.pull_slot_stride_bytes,
                online_cfg.spark_world,
                pull_client,
                repack,
                start_ns,
            )?;
            let mut step_events = Vec::with_capacity(ring_depth);
            for _ in 0..ring_depth {
                match self.library.cuda_event_create_ordering() {
                    Ok(ev) => step_events.push(ev),
                    Err(err) => {
                        for ev in step_events {
                            // SAFETY: newly created unused events.
                            let _ = unsafe { self.library.cuda_event_destroy(ev) };
                        }
                        return Err(err);
                    }
                }
            }
            let observer = std::sync::Arc::new(WaveRouteObserver::new(
                swappable_layer_ids,
                self.cfg.experts,
            )?);
            Some(RefCell::new(OnlinePartialRuntime {
                observer,
                coordinator,
                lane_synced_epoch: SwapEpoch(0),
                lane_meta_stage,
                lane_meta_stage_alias,
                lane_meta_stage_frame_bytes: frame_bytes,
                layer_stage_map,
                step_events,
                next_step_fence_id: 1,
                active_step_events: std::collections::BTreeMap::new(),
                free_step_event_slots: (0..ring_depth).collect(),
                delta_scratch: Default::default(),
                last_log_ns: start_ns,
            }))
            }
        } else {
            self.library.copy_h2d(bitsets.buffer, &host_bitsets)?;
            None
        };

        let trace = if std::env::var_os("CUTEAFD_EXPERT_STATIC_TRACE")
            .is_some_and(|value| value == "1")
        {
            Some(RefCell::new(StaticPartialTrace::new(self.library)?))
        } else {
            None
        };
        let first_layer = cache.partial_layer_ids[0];
        tracing::info!(
            boundary = %cache.plan.boundary,
            partial_layers = layers.len(),
            cached_experts = cache.plan.cached_expert_count,
            arena_bytes = cache.arena_layout.bytes(),
            online = online.is_some(),
            online_transport_live = online.as_ref().is_some_and(|o| !o.borrow().coordinator.is_transport_down()),
            ref_off_onboard_layers = cache.reference_off_onboard_layers,
            ref_off_arena_bytes = cache.reference_off_arena_bytes,
            trace = trace.is_some(),
            "GLM Flash EXPERT_SWAP_BOUNDARY partial cache installed on GPU 0"
        );
        self.static_partial = Some(StaticPartialCache {
            lane,
            bitsets,
            layers,
            first_layer,
            max_rows: self.decode_rows,
            rtx_ids,
            cold_masks,
            hot_plus_shared,
            online,
            trace,
        });
        Ok(())
    }

    /// Lock-free route observer handle to attach to `SparkLink` before bootstrap when
    /// `EXPERT_SWAP_BOUNDARY=on` (`None` in `off` and `static` modes).
    pub fn online_route_observer(
        &self,
    ) -> Option<std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>> {
        self.static_partial
            .as_ref()?
            .online
            .as_ref()
            .map(|rt| std::sync::Arc::clone(&rt.borrow().observer))
    }

    /// Current structured telemetry snapshot when `EXPERT_SWAP_BOUNDARY=on` (`None` otherwise).
    pub fn online_expert_cache_telemetry(
        &self,
    ) -> Option<crate::shared::experts::cache::OnlineCacheTelemetry> {
        self.static_partial
            .as_ref()?
            .online
            .as_ref()
            .map(|rt| rt.borrow().coordinator.telemetry())
    }

    /// Legal step-boundary hook invoked between decode/verify steps (`Commit::publish`):
    /// drains lock-free route deltas, polls completed step/repack fences without blocking,
    /// commits ready swaps atomically into `MasterResidentTable`, and schedules new `#1518` pulls.
    /// Zero `stream.drain()` stalls; no-op in `off` and `static` modes.
    pub fn tick_online_expert_cache(&self) -> Result<()> {
        let Some(partial) = &self.static_partial else {
            return Ok(());
        };
        let Some(online_cell) = &partial.online else {
            return Ok(());
        };
        let mut rt = online_cell.borrow_mut();
        let now = crate::shared::experts::pull::now_ns();
        let rt_ref = &mut *rt;
        rt_ref.observer.drain_deltas(&mut rt_ref.delta_scratch);
        let deltas = &rt_ref.delta_scratch;
        let library = self.library;
        let step_events = &rt_ref.step_events;
        let active_step_events = &mut rt_ref.active_step_events;
        let free_step_event_slots = &mut rt_ref.free_step_event_slots;
        let summary = rt_ref.coordinator.tick(now, Some(deltas), |fence_id| {
            let Some(&slot) = active_step_events.get(&fence_id) else {
                return Ok(true);
            };
            let event = step_events[slot];
            // SAFETY: live ordering event owned by this runtime.
            let done = unsafe { library.cuda_event_query(event)? };
            if done {
                active_step_events.remove(&fence_id);
                free_step_event_slots.push_back(slot);
            }
            Ok(done)
        })?;
        let should_log = summary.slots_quarantined > 0
            || (summary.transport_down && rt_ref.last_log_ns == 0)
            || now.saturating_sub(rt_ref.last_log_ns) >= ONLINE_TELEMETRY_LOG_INTERVAL_NS;
        if should_log {
            rt_ref.last_log_ns = now;
            let t = rt_ref.coordinator.telemetry();
            tracing::info!(
                epoch = t.current_epoch,
                swaps_requested = t.swaps_requested,
                swaps_committed = t.swaps_committed,
                pull_failed_link = t.pull_failed_link,
                pull_failed_starved = t.pull_failed_starved,
                pull_failed_stalled = t.pull_failed_stalled,
                slots_quarantined = t.slots_quarantined,
                k_stage_stalls = t.k_stage_stalls,
                hit_rate = t.hit_rate(),
                step_boundary_stalls = t.step_boundary_stalls,
                transport_down = t.transport_down,
                "GLM Flash EXPERT_SWAP_BOUNDARY=on telemetry"
            );
        }
        Ok(())
    }

    /// Before layer 0 / CUDA graph replay of a decode or verify step: reserve a verified-idle
    /// ring frame (whose prior GPU step event already completed), sync any layers whose complete
    /// `(descriptor_map, resident_bitset)` changed since the last step into their exact fixed
    /// device addresses via stream-ordered `sm_copy_regions` (zero `stream.drain()`, zero graph
    /// recapture!).
    fn begin_online_expert_step(
        &self,
    ) -> Result<Option<(crate::shared::experts::cache::SwapEpoch, usize)>> {
        let Some(partial) = &self.static_partial else {
            return Ok(None);
        };
        let Some(online_cell) = &partial.online else {
            return Ok(None);
        };
        let mut rt = online_cell.borrow_mut();
        // Non-blockingly reclaim any already-finished step events so their ring frames are idle.
        if rt.free_step_event_slots.is_empty() {
            let active_ids: Vec<u64> = rt.active_step_events.keys().copied().collect();
            for fid in active_ids {
                if rt.poll_step_event(self.library, fid)? {
                    break;
                }
            }
        }
        // Only if all `ONLINE_STEP_EVENT_RING` (8) full decode steps are still simultaneously
        // queued on GPU without completing, wait on the oldest event alone (never `stream.drain()`)
        // so neither `lane_meta_stage` nor epoch retirement fencing can ever be corrupted.
        let ring_slot = match rt.free_step_event_slots.pop_front() {
            Some(slot) => slot,
            None => {
                let (&oldest_fid, &oldest_slot) = rt
                    .active_step_events
                    .iter()
                    .next()
                    .context("online step event ring empty with no active events")?;
                let oldest_event = rt.step_events[oldest_slot];
                // SAFETY: live ordering event owned by this runtime.
                unsafe {
                    self.library.cuda_event_synchronize(oldest_event)?;
                }
                rt.active_step_events.remove(&oldest_fid);
                oldest_slot
            }
        };
        let synced = rt.lane_synced_epoch;
        let (epoch, changed) = rt.coordinator.begin_lane_step(0, synced)?;
        if !changed.is_empty() {
            let mut regions: Vec<(*mut c_void, *const c_void, u64)> =
                Vec::with_capacity(changed.len() * 2);
            let frame_base = ring_slot * rt.lane_meta_stage_frame_bytes;
            let alias_base = rt.lane_meta_stage_alias.wrapping_byte_add(frame_base);
            let bitsets_base = partial.bitsets.buffer.ptr;
            let rt_ref = &mut *rt;
            let stage_bytes =
                &mut rt_ref.lane_meta_stage.bytes_mut()[frame_base..frame_base + rt_ref.lane_meta_stage_frame_bytes];
            for &layer_id in &changed {
                let state = rt_ref
                    .coordinator
                    .master()
                    .layer(layer_id)
                    .with_context(|| format!("missing online master layer {layer_id}"))?;
                let &(desc_off, bit_off, desc_dev_ptr) = rt_ref
                    .layer_stage_map
                    .get(&layer_id)
                    .with_context(|| format!("missing online stage offsets for layer {layer_id}"))?;
                let desc_len = state.descriptor_map_bytes();
                let bit_len = state.bitset_bytes();
                state.write_descriptor_map_le(&mut stage_bytes[desc_off..desc_off + desc_len])?;
                state.write_bitset_le(&mut stage_bytes[bit_off..bit_off + bit_len])?;
                regions.push((
                    desc_dev_ptr,
                    alias_base.wrapping_byte_add(desc_off) as *const c_void,
                    desc_len as u64,
                ));
                regions.push((
                    bitsets_base.wrapping_byte_add(state.bitset_device_offset),
                    alias_base.wrapping_byte_add(bit_off) as *const c_void,
                    bit_len as u64,
                ));
            }
            for chunk in regions.chunks(cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS) {
                // SAFETY: mapped pinned `lane_meta_stage_alias` ring frame is verified idle by its
                // prior event completion and fixed device destinations stay live on `self.stream`.
                unsafe {
                    self.library.sm_copy_regions(chunk, self.stream)?;
                }
            }
            rt_ref.lane_synced_epoch = epoch;
        }
        Ok(Some((epoch, ring_slot)))
    }

    /// End of a decode or verify step: record a non-blocking GPU completion fence on `self.stream`
    /// into the reserved ring slot so evicted slots and this step's `lane_meta_stage` frame stay
    /// protected until this step completes on the GPU (zero `stream.drain()`!).
    fn end_online_expert_step(
        &self,
        step_token: Option<(crate::shared::experts::cache::SwapEpoch, usize)>,
    ) -> Result<()> {
        let Some((epoch, ring_slot)) = step_token else {
            return Ok(());
        };
        let Some(partial) = &self.static_partial else {
            return Ok(());
        };
        let Some(online_cell) = &partial.online else {
            return Ok(());
        };
        let mut rt = online_cell.borrow_mut();
        let event = rt.step_events[ring_slot];
        // SAFETY: `event` and `self.stream` belong to this engine.
        unsafe {
            self.library.cuda_event_record(event, self.stream)?;
        }
        let fence_id = rt.next_step_fence_id;
        rt.next_step_fence_id = rt.next_step_fence_id.wrapping_add(1).max(1);
        rt.active_step_events.insert(fence_id, ring_slot);
        rt.coordinator.end_lane_step(0, epoch, fence_id)?;
        Ok(())
    }

    pub fn install_local(&mut self, layers: Vec<usize>, experts: Experts<'a>) -> Result<()> {
        ensure!(self.expert_routing.is_none() && self.local.is_none(), "install local experts before binding homes");
        ensure!(!layers.is_empty() && layers.windows(2).all(|ids| ids[0] < ids[1])
            && layers.iter().all(|&layer| self.weights.layers.get(layer).is_some_and(|weights| !weights.dense)),
            "invalid GLM Flash local routed inventory {layers:?}");
        let installed = match &experts {
            Experts::Local(local) => local.experts.borrow().layers.iter().map(|weights| weights.layer).collect::<Vec<_>>(),
            Experts::LocalExl3(local) => {
                ensure!(local.layers == layers, "EXL3 lazy inventory differs from admitted local inventory");
                local.resident.borrow().as_ref().context("local EXL3 weights must be installed before binding homes")?
                    .1.layers().to_vec()
            }
            Experts::LocalNative(local) => {
                native_local_layers(local.experts.borrow().as_ref(), self.device)?
            }
            _ => anyhow::bail!("local expert backend required"),
        };
        let expected = if let (Experts::LocalNative(_), Some(partial)) = (&experts, &self.static_partial) {
            let mut union = layers.clone();
            union.extend(partial.layers.keys().copied());
            union.sort_unstable();
            union.dedup();
            union
        } else {
            layers.clone()
        };
        ensure!(installed == expected, "GLM Flash installed local inventory {installed:?} differs from admitted {expected:?}");
        self.local = Some((layers, experts));
        Ok(())
    }

    /// Freeze installed expert coverage against admission before any graph or step.
    pub fn bind_expert_homes(&mut self, placement: &cuteafd_loader_placement::placement::Placement,
        spark_layers: &[usize], skip: bool) -> Result<()> {
        use crate::shared::placement::layers::{BackendLayers, ExpertRouting};
        use cuteafd_loader_placement::placement::ExpertHome;
        ensure!(self.expert_routing.is_none(), "expert homes already bound");
        let dense: Vec<_> = self.weights.layers.iter().map(|layer| layer.dense).collect();
        let routes = if skip {
            ensure!((dense.iter().all(|&dense| dense) || matches!(self.experts, Some(Experts::Skip)))
                && self.tp2.is_none() && self.local.is_none(),
                "skip experts must not coexist with executing backends");
            ExpertRouting::skipped(&dense)
        } else {
            let local: Vec<_> = self.local.as_ref().map_or_else(Vec::new, |(layers, _)| layers.clone());
            let tp2: Vec<_> = self.tp2.as_ref().map_or_else(Vec::new, |tp2| tp2.layers.clone());
            ensure!(spark_layers.is_empty() == !matches!(self.experts, Some(Experts::Spark { .. })),
                "Spark transport coverage differs from selected worker layers");
            ExpertRouting::bind(&placement.layers, &dense, &[
                BackendLayers { home: ExpertHome::RtxWhole { gpu: 0 }, layers: &local },
                BackendLayers { home: ExpertHome::RtxTp2, layers: &tp2 },
                BackendLayers { home: ExpertHome::Spark, layers: spark_layers },
            ])?
        };
        let installed = StepExperts {
            local_fp8: matches!(self.experts, Some(Experts::Local(_)))
                || self.local.as_ref().is_some_and(|(_, e)| matches!(e, Experts::Local(_))),
            spark: matches!(self.experts, Some(Experts::Spark { .. })),
            tp2: self.tp2.is_some(),
        };
        ensure!(self.step_experts == installed,
            "GLM Flash step expert buffers differ from admission: planned {:?}, installed {installed:?}", self.step_experts);
        self.expert_routing = Some(routes);
        Ok(())
    }

    /// Validate allocated attention state, not just requested owners, before
    /// any capture. Prefix snapshots enumerate these same cache allocations.
    pub fn validate_attention_homes(&self, plan: &cuteafd_loader_placement::placement::LayerExecutionPlan) -> Result<()> {
        use crate::shared::placement::layers::AttentionShare;
        ensure!(plan.modes().len() == self.weights.layers.len(), "attention binding layer count differs from admission");
        ensure!(plan.spec().lanes == self.prefill_waves as u64,
            "runtime prefill lane inventory differs from admission");
        let ranks: Vec<_> = std::iter::once((&self.weights.layers, &self.caches))
            .chain(self.peer.iter().map(|peer| (&peer.layers, &peer.caches))).collect();
        if ranks.len() == 2 && plan.modes().iter().any(|mode|
            matches!(mode, cuteafd_loader_placement::placement::LayerMode::Whole { .. })) {
            cuteafd_loader_placement::placement::validate_layer_pipeline_lanes(plan.spec().lanes, self.prefill_waves)?;
        }
        for (index, &mode) in plan.modes().iter().enumerate() {
            let shares = AttentionShare::bind(mode, ranks.len())?;
            let mut weights = Vec::new();
            let mut kv = Vec::new();
            let mut indexer = Vec::new();
            for (rank, (layers, caches)) in ranks.iter().enumerate() {
                let layer = &layers[index];
                ensure!(layer.attention_share == shares[rank], "attention share differs from admission at layer {index} rank {rank}");
                let native = core::stage_attention(layer);
                let operands: &[&str] = match layer.attention {
                    GlmNextAttention::Mla if native => &["q_a_norm", "kv_a_norm", "w_uk", "w_uv", "w_iq", "w_ik",
                        "k_norm_w", "k_norm_b", "ape"],
                    GlmNextAttention::Mla => &["q_a_norm", "kv_a_norm", "w_uk", "w_uv", "w_qkv_a_fp8",
                        "w_qkv_a_scale", "w_q_b_fp8", "w_q_b_scale", "w_o_fp8", "w_o_scale", "w_iq", "w_ik",
                        "k_norm_w", "k_norm_b", "ape"],
                    GlmNextAttention::Kda => &["w_fg", "conv_w", "a_log", "dt_bias", "o_norm"],
                };
                ensure!(operands.iter().all(|name| layer.has(name) == shares[rank].present()),
                    "attention operands differ from admission at layer {index} rank {rank}");
                if native {
                    let leaves: &[&str] = match layer.attention {
                        GlmNextAttention::Kda => &["q_proj", "k_proj", "v_proj", "o_proj"],
                        GlmNextAttention::Mla => &["q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj"],
                    };
                    ensure!(shares[rank].present() && leaves.iter().all(|leaf|
                        layer.core.contains_key(&format!("self_attn.{leaf}"))
                            || layer.attention_native.contains_key(&format!("self_attn.{leaf}"))),
                        "Flash selected attention group incomplete");
                }
                if shares[rank].present() { weights.push(rank as u8); }
                match layer.attention {
                    GlmNextAttention::Mla => {
                        if caches.kv[index].is_some() { kv.push(rank as u8); }
                        if caches.index[index].is_some() { indexer.push(rank as u8); }
                        ensure!(caches.mla_ordinal[index].is_some() == shares[rank].present(),
                            "compact index ordinal differs from admission at layer {index} rank {rank}");
                    }
                    GlmNextAttention::Kda => {
                        let projections: &[&str] = if native { &["w_aux"] }
                        else if layer.has("w_in_fp8") {
                            &["w_in_fp8", "w_in_kscale", "w_o_fp8", "w_o_kscale"]
                        } else { &["w_in", "w_o"] };
                        ensure!(projections.iter().all(|name| layer.has(name)),
                            "KDA projections missing at layer {index} rank {rank}");
                        ensure!(shares[rank].present() && caches.kda_heads > 0, "KDA state missing on rank {rank}");
                        kv.push(rank as u8);
                    }
                }
            }
            plan.validate_state_owners(index, &weights)?;
            plan.validate_state_owners(index, &kv)?;
            if self.weights.layers[index].attention == GlmNextAttention::Mla {
                plan.validate_state_owners(index, &indexer)?;
            }
        }
        Ok(())
    }

    fn routed_experts(&self, layer: usize) -> Option<&Experts<'a>> {
        use crate::shared::placement::layers::ExpertRoute;
        use cuteafd_loader_placement::placement::ExpertHome;
        match self.expert_routing.as_ref()?.route(layer)? {
            ExpertRoute::Backend(ExpertHome::RtxWhole { gpu: 0 }) => self.local.as_ref().map(|(_, e)| e),
            ExpertRoute::Backend(ExpertHome::Spark) | ExpertRoute::Skipped => self.experts.as_ref(),
            _ => None,
        }
    }

    fn local_layer(&self, layer: usize) -> bool {
        matches!(self.routed_experts(layer), Some(Experts::Local(_) | Experts::LocalExl3(_)))
    }

    fn tp2_layer(&self, layer: usize) -> bool {
        use crate::shared::placement::layers::ExpertRoute;
        self.expert_routing.as_ref().and_then(|routes| routes.route(layer))
            == Some(ExpertRoute::Backend(cuteafd_loader_placement::placement::ExpertHome::RtxTp2))
    }

    fn record_exchange(&self, rank: usize, name: &'static str, slot: usize, push: bool) {
        self.record_exchange_target(rank, name, slot, 0, push);
    }

    fn record_exchange_target(&self, rank: usize, name: &'static str, slot: usize, target: usize, push: bool) {
        let Some(tp2) = &self.tp2 else { return };
        let mut recorded = tp2.schedule.borrow_mut();
        let Some(schedule) = recorded.as_mut() else { return };
        let label = format!("gpu{rank} {name} slot{slot} {}", if push { "push" } else { "wait" });
        if push { schedule.push_to(rank, name, slot, target, label); }
        else { schedule.wait_for(rank, name, slot, target, label); }
    }

    fn exchange_push(&self, exchange: &PeerExchange<'_>, name: &'static str, rank: usize,
        slot: usize, source: *mut c_void, bytes: usize) -> Result<()> {
        self.record_exchange(rank, name, slot, true);
        exchange.push(rank, slot, source, bytes)
    }

    fn exchange_wait(&self, exchange: &PeerExchange<'_>, name: &'static str, rank: usize, slot: usize) -> Result<()> {
        self.exchange_wait_target(exchange, name, rank, slot, 0)
    }

    fn exchange_wait_target(&self, exchange: &PeerExchange<'_>, name: &'static str, rank: usize,
        slot: usize, target: usize) -> Result<()> {
        self.record_exchange_target(rank, name, slot, target, false);
        exchange.wait(rank, slot)
    }

    fn record_direct(&self, rank: usize, target: *mut c_void, push: bool) {
        let Some(tp2) = &self.tp2 else { return };
        let mut recorded = tp2.schedule.borrow_mut();
        let Some(schedule) = recorded.as_mut() else { return };
        let label = format!("gpu{rank} direct {}", if push { "push" } else { "wait" });
        if push { schedule.push_to(rank, "main", DIRECT, target as usize, label); }
        else { schedule.wait_for(rank, "main", DIRECT, target as usize, label); }
    }

    fn exchange_direct(&self, source: *mut c_void, target: *mut c_void, bytes: usize) -> Result<()> {
        self.record_direct(0, target, true);
        self.exchange()?.push_to(0, DIRECT, source, target, bytes)
    }

    fn replicate_terminal(&self, w: &Workspace<'_>, w1: &Workspace<'_>, current: usize, rows: usize) -> Result<()> {
        let destination = w1.streams[current].buffer;
        self.record_direct(0, destination.ptr, true);
        self.record_direct(1, destination.ptr, false);
        crate::shared::peer_split::attention::replicate_terminal(self.exchange()?, w.streams[current].buffer,
            destination, rows * HC * self.cfg.hidden * 2)
    }

    fn prepare_route_checks(&self, rows: &[usize]) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return Ok(()) };
        let steps = tp2.steps.get() + 1;
        tp2.steps.set(steps);
        if tp2.interval > 0 && steps % tp2.interval == 0 { tp2.checking.set(true); }
        if !tp2.checking.get() { return Ok(()) }
        let mut checks = tp2.checks.borrow_mut();
        ensure!(checks.is_empty(), "undrained GLM Flash TP2 route diagnostics");
        // Pinned allocations can synchronize; make them before either stream queues waits.
        for &layer in &tp2.layers {
            for (lane, &rows) in rows.iter().enumerate() {
                let bytes = rows * self.cfg.topk * 8;
                checks.insert((layer, lane), (rows, [
                    self.on(0, || HostAllocation::new(self.library, bytes, Tag::staging("glmf/tp2-route-checks")))?,
                    self.on(1, || HostAllocation::new(self.library, bytes, Tag::staging("glmf/tp2-route-checks")))?]));
            }
        }
        Ok(())
    }

    fn prepare_unit_route_checks(&self, waves: usize) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return Ok(()) };
        ensure!(tp2.unit_checks.borrow().is_none(), "undrained unit route diagnostics");
        if tp2.interval == 0 && !tp2.checking.get() { return Ok(()) }
        let mut storage = Vec::with_capacity(waves);
        // Pinned allocation may synchronize: reserve every live slot before any peer waits.
        for _ in 0..waves {
            let mut layers = std::collections::BTreeMap::new();
            for &layer in &tp2.layers {
                let bytes = self.prefill_rows * self.cfg.topk * 8;
                layers.insert(layer, RouteHosts { hosts: [
                    self.on(0, || HostAllocation::new(self.library, bytes, Tag::staging("glmf/tp2-unit-checks")))?,
                    self.on(1, || HostAllocation::new(self.library, bytes, Tag::staging("glmf/tp2-unit-checks")))?],
                    collected: [false; 2] });
            }
            storage.push(layers);
        }
        *tp2.unit_checks.borrow_mut() = Some(UnitRouteChecks {
            slots: crate::shared::experts::rtx::routes::SlotRouteChecks::new(storage, tp2.interval > 0)?,
            units: vec![usize::MAX; waves] });
        Ok(())
    }

    fn begin_unit_route_checks(&self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return Ok(()) };
        let mut checks = tp2.unit_checks.borrow_mut();
        let Some(checks) = checks.as_mut() else { return Ok(()) };
        let step = tp2.steps.get() + 1;
        tp2.steps.set(step);
        checks.slots.begin(unit.slot, unit.index, unit.rows.len(),
            tp2.checking.get() || tp2.interval > 0 && step % tp2.interval == 0)?;
        checks.units[unit.slot] = unit.index;
        if let Some(layers) = checks.slots.storage(unit.slot, unit.index)? {
            for hosts in layers.values_mut() { hosts.collected = [false; 2]; }
        }
        Ok(())
    }

    fn finish_unit_route_checks(&self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return Ok(()) };
        let mut checks = tp2.unit_checks.borrow_mut();
        let Some(checks) = checks.as_mut() else { return Ok(()) };
        let identity = checks.slots.finish(unit.slot, unit.index, |layers, rows| {
            self.synchronize()?;
            layers.iter().map(|(&layer, hosts)| {
                ensure!(hosts.collected == [true; 2], "unit {} missing route collection at layer {layer}", unit.index);
                let bytes = rows * self.cfg.topk * 8;
                Ok(RouteCheck { layer, rows, topk: self.cfg.topk,
                    ranks: std::array::from_fn(|rank| hosts.hosts[rank].bytes()[..bytes].to_vec()) })
            }).collect()
        })?;
        if let Some(identity) = identity {
            tp2.source.set(tp2.source.get().checked(&identity, cuteafd_bench::context::readiness_s().is_some())?);
            tracing::info!(unit = unit.index, slot = unit.slot, layers_checked = identity.layers_checked,
                rows_checked = identity.rows_checked, "GLM Flash unit route identity");
        }
        Ok(())
    }

    fn finish_unit_route_span(&self) -> Result<()> {
        if let Some(tp2) = &self.tp2 {
            let mut checks = tp2.unit_checks.borrow_mut();
            if let Some(active) = checks.as_ref() { active.slots.finish_span()?; }
            // Every enabled unit drained before finish; disabled units queued no staging writes.
            *checks = None;
        }
        if self.tp2.as_ref().is_some_and(|tp2| tp2.checking.get()) { self.finish_route_checks()?; }
        Ok(())
    }

    fn collect_tp2_routes(&self, rank: usize, layer: usize, lane: usize, w: &Workspace<'_>, rows: usize) -> Result<()> {
        let tp2 = self.tp2.as_ref().context("TP2 experts")?;
        if self.unit_prefill.get() {
            let mut checks = tp2.unit_checks.borrow_mut();
            let Some(checks) = checks.as_mut() else { return Ok(()) };
            let unit = *checks.units.get(lane).context("route diagnostic slot")?;
            let Some(layers) = checks.slots.storage(lane, unit)? else { return Ok(()) };
            let hosts = layers.get_mut(&layer).context("unit route diagnostic layer")?;
            ensure!(!hosts.collected[rank], "unit {unit} duplicate rank {rank} route collection at layer {layer}");
            self.copy_route_check(rank, &hosts.hosts[rank], w, rows)?;
            hosts.collected[rank] = true;
            return Ok(());
        }
        if !tp2.checking.get() { return Ok(()) }
        let checks = tp2.checks.borrow();
        let (expected, hosts) = checks.get(&(layer, lane)).context("route diagnostics not prepared")?;
        ensure!(*expected == rows, "route diagnostics width changed");
        self.copy_route_check(rank, &hosts[rank], w, rows)
    }

    fn copy_route_check(&self, rank: usize, host: &HostAllocation<'_>, w: &Workspace<'_>, rows: usize) -> Result<()> {
        let bytes = rows * self.cfg.topk * 4;
        self.on(rank, || {
            // SAFETY: the pinned pair stays live until both streams finish this step.
            unsafe {
                self.library.copy_d2h_host_buffer_async(host.buffer, w.route_ids.buffer, bytes, self.stream_of(rank))?;
                self.library.copy_d2h_host_buffer_async(cuteafd_ffi::CuteafdHostBuffer {
                    ptr: host.buffer.ptr.cast::<u8>().add(bytes).cast(), bytes, ..host.buffer
                }, w.route_weights.buffer, bytes, self.stream_of(rank))
            }
        })
    }

    fn finish_route_checks(&self) -> Result<()> {
        let Some(tp2) = &self.tp2 else { return Ok(()) };
        if !tp2.checking.replace(false) { return Ok(()) }
        self.synchronize()?;
        if let Some(schedule) = tp2.schedule.borrow_mut().take() {
            crate::shared::peer_split::order::check(&schedule)
                .map_err(|error| anyhow::anyhow!("GLM Flash recorded TP2 schedule: {error}"))?;
            tracing::info!(ops = schedule.streams.iter().map(Vec::len).sum::<usize>(),
                "GLM Flash TP2 recorded schedule drains");
        }
        let checks = std::mem::take(&mut *tp2.checks.borrow_mut()).into_iter().map(|((layer, _), (rows, hosts))| {
            RouteCheck { layer, rows, topk: self.cfg.topk,
                ranks: hosts.map(|h| h.bytes().to_vec()) }
        }).collect::<Vec<_>>();
        let identity = RouteIdentity::check(&checks);
        tp2.source.set(tp2.source.get().checked(&identity, cuteafd_bench::context::readiness_s().is_some())?);
        tracing::info!(layers_checked = identity.layers_checked, rows_checked = identity.rows_checked,
            first_mismatch = ?identity.first_mismatch, source = ?tp2.source.get(), "GLM Flash TP2 route identity");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tp2_pair(&self, layer: usize, lane: usize, w: &Workspace<'_>, prepared_peer: Option<&Workspace<'_>>, rows: usize, scalar: Scalar, cap: &str, decode: bool) -> Result<()> {
        let w1 = tp2_prepared_peer(prepared_peer)?;
        ensure!(decode == is_decode(cap), "TP2 step phase differs from its programs");
        let weights = &self.weights.layers[layer];
        self.ffn(w, weights, self.cfg.moe_intermediate, cap, w.shared.buffer.ptr, scalar)?;
        let peer = self.peer()?;
        self.ffn_on(1, w1, &peer.layers[layer], self.cfg.moe_intermediate, cap, w1.shared.buffer.ptr, scalar)?;
        // Both ranks see the identical FFN-site collapse. The peer router is
        // outside padded attention graphs, so only genuine rows enter routes.
        self.router_on(1, w1, &peer.layers[layer], rows, &[Span { first: 0, rows }])?;
        self.tp2_rank(0, layer, lane, w, rows, w.delta.buffer.ptr, cap)?;
        self.tp2_rank(1, layer, lane, w1, rows, w1.delta.buffer.ptr, cap)?;
        Ok(())
    }

    fn tp2_publish(&self, layer: usize, lane: usize, rows: usize, prepared_peer: Option<&Workspace<'_>>) -> Result<()> {
        let w1 = tp2_prepared_peer(prepared_peer)?;
        self.exchange_push(self.exchange()?, "main", 1, slot(layer, true, lane), w1.delta.buffer.ptr, rows * self.cfg.hidden * 2)
    }

    fn router_on(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, rows: usize, spans: &[Span]) -> Result<()> {
        for span in spans {
            self.run_on(rank, false, "router_scores", &[("x", row_at(&w.x, span.first, self.cfg.hidden * 2)),
                ("w", layer.ptr("gate")?), ("logits", row_at(&w.router_logits, span.first, self.cfg.experts * 4))],
                &[span.rows()])?;
        }
        let live_ptr = self.active_live_rows(rank);
        self.on(rank, || {
            // SAFETY: this rank owns the router replica and outputs sized for real/bucket rows.
            unsafe {
                if live_ptr.is_null() {
                    self.library.router_select(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?,
                        std::ptr::null(), std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                        rows, self.cfg.experts, self.cfg.topk, self.cfg.routed_scale as f32, true, self.stream_of(rank))
                } else {
                    self.library.router_select_live(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?,
                        std::ptr::null(), std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                        rows, self.cfg.experts, self.cfg.topk, self.cfg.routed_scale as f32, true, live_ptr,
                        self.stream_of(rank))
                }
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn tp2_rank(&self, rank: usize, layer: usize, lane: usize, w: &Workspace<'_>, rows: usize, out: *mut c_void, cap: &str) -> Result<()> {
        let tp2 = self.tp2.as_ref().context("TP2 experts")?;
        self.collect_tp2_routes(rank, layer, lane, w, rows)?;
        self.on(rank, || {
            let mut routes = Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
            if tp2.source.get() == RouteSource::Broadcast {
                let packed = PackedRoutes::new(rows, self.cfg.topk);
                let at = 2 * lane + layer % 2;
                if rank == 0 {
                    ensure!(packed.bytes <= w.router_logits.buffer.bytes, "router scratch cannot pack routes");
                    // SAFETY: the two canonical sections fit the consumed logits; padding is never read.
                    unsafe {
                        self.library.sm_copy_regions(&[
                            (w.router_logits.buffer.ptr, w.route_ids.buffer.ptr.cast_const(), packed.section as u64),
                            (w.router_logits.buffer.ptr.cast::<u8>().add(packed.weights).cast(),
                                w.route_weights.buffer.ptr.cast_const(), packed.section as u64),
                        ], self.stream_of(rank))?;
                    }
                    self.exchange_push(&tp2.routes, "routes", 0, at, w.router_logits.buffer.ptr, packed.bytes)?;
                } else {
                    self.exchange_wait(&tp2.routes, "routes", 1, at)?;
                    let received = tp2.routes.recv(1, at)?;
                    // SAFETY: rank0 published the aligned canonical sections in this slot.
                    routes = Routes { ids: received, weights: unsafe { received.cast::<u8>().add(packed.weights).cast() } };
                }
            }
            let mut experts = tp2.ranks[rank].borrow_mut();
            if experts.uses_fp8_input() {
                if rank == 1 {
                    let grid = self.quantize_grid.blocks(rows, self.cfg.hidden);
                    // SAFETY: scale rows start after the FP8 values in each wire row.
                    self.run_on(rank, false, "expert_input_quant", &[("source_ptr", w.x.buffer.ptr),
                        ("values_ptr", w.wire.buffer.ptr), ("scale_rows_ptr", unsafe { w.wire.buffer.ptr.cast::<u8>()
                            .add(self.cfg.hidden).cast() }), ("scale_mma_ptr", w.scratch.buffer.ptr)],
                        &[Scalar::I32(rows as i32), Scalar::I32(grid as i32)])?;
                }
            }
            self.run_lane(rank, experts.as_mut(), &tp2.combine, layer, w, routes, rows, out, is_decode(cap))
        })
    }

    /// One card's routed experts and its shared expert's rows: leaves `bf16(routed + shared)` in `out`.
    #[allow(clippy::too_many_arguments)]
    fn run_lane(&self, rank: usize, experts: &mut (dyn RtxExpertLayer + 'a), combine: &FusedCombine<'a>, layer: usize,
        w: &Workspace<'_>, routes: Routes, rows: usize, out: *mut c_void, decode: bool) -> Result<()> {
        use cuteafd_ffi::expert_usage::UsagePhase;
        let input = tp2_input(experts, w.wire.buffer.ptr, w.x.buffer.ptr);
        let phase = if decode { UsagePhase::Decode } else { UsagePhase::Prefill };
        // SAFETY: input/routes and expert scratch are rank-local and serialized on one stream.
        unsafe { experts.enqueue_phase(phase, layer, rows, input, routes, self.stream_of(rank),
            &mut || self.abort_tp2_or_terminate())?; }
        self.add_shared(rank, experts, combine, w, rows, out)
    }

    fn add_shared(&self, rank: usize, experts: &dyn RtxExpertLayer, combine: &FusedCombine<'a>, w: &Workspace<'_>,
        rows: usize, out: *mut c_void) -> Result<()> {
        if experts.partial() == PartialDtype::F32 {
            // SAFETY: enqueue's raw FP32 output is copied into this lane's BF16 payload before scratch reuse.
            unsafe { combine.partial_live(experts.output().cast(), w.shared.buffer.ptr.cast(), out,
                rows, self.cfg.hidden, self.active_live_rows(rank), self.stream_of(rank)) }
        } else {
            self.run_on(rank, false, "add", &[("a", experts.output()), ("b", w.shared.buffer.ptr), ("out", out)],
                &[Scalar::I32(rows as i32)])
        }
    }

    /// Serves MoE layers from `experts` (without, the engine stops at the first MoE layer).
    /// The one-expert NVFP4 package for ModelOpt NVFP4 dense MLPs.
    pub fn set_dense_nvfp4(&mut self, dense: DenseNvfp4<'a>) {
        self.dense_nvfp4 = Some(dense);
    }

    pub fn set_experts(&mut self, experts: Experts<'a>) -> Result<()> {
        ensure!(self.expert_routing.is_none() && self.experts.is_none(), "install Spark/skip backend before binding homes");
        ensure!(matches!(experts, Experts::Spark { .. } | Experts::Skip), "Spark or skip backend required");
        self.experts = Some(experts);
        Ok(())
    }

    pub fn experts(&self) -> Option<&Experts<'a>> {
        self.experts.as_ref().or_else(|| self.local.as_ref().map(|(_, e)| e))
    }

    pub fn has_tp2(&self) -> bool { self.tp2.is_some() }

    pub fn has_expert_homes(&self) -> bool {
        self.weights.layers.iter().enumerate().all(|(i, l)| l.dense
            || self.tp2_layer(i) || self.routed_experts(i).is_some())
    }

    /// Attaches the head split's second GPU: `device` with `stream`, holding `layers` (every
    /// layer's rank-1 share, see `GlmfLoader::model`). Loads the programs there, allocates its
    /// caches and the exchange (four slots per prefill lane, six with the KDA output shard).
    pub fn attach_peer(&mut self, device: i32, stream_owner: Rc<crate::shared::memory::device::Stream<'a>>, layers: Vec<GlmfLayer<'a>>,
        execution: &cuteafd_loader_placement::placement::LayerExecutionPlan) -> Result<()> {
        let stream = stream_owner.raw;
        ensure!(layers.len() == self.weights.layers.len() && layers.iter().chain(&self.weights.layers).all(|l| l.split),
            "attach_peer needs the head-split shares of every loaded layer");
        validate_attention_shares(execution, self.weights.layers.iter().map(|layer| layer.attention_share), 0, 2)?;
        validate_attention_shares(execution, layers.iter().map(|layer| layer.attention_share), 1, 2)?;
        let rows = self.prefill_rows.max(self.decode_rows);
        let exchange = peer_exchange(self.library, [RankDevice { device: self.device, stream: self.stream },
            RankDevice { device, stream }], self.prefill_waves, rows, self.cfg.hidden,
            glmf_graphs::peer_value_bytes(self.kda_fp32_partials, core::split_input(self.weights.layers.iter().chain(&layers))),
            self.kda_output_shard, self.decode_rows)?;
        exchange.trace_identity("glmf-target-main");
        // Compact state belongs only to whole MLA owners, or to both context halves.
        ensure!(self.index_cache == IndexCache::Keys || self.context_mode.is_some()
            || layers.iter().chain(&self.weights.layers).filter(|layer| layer.attention == GlmNextAttention::Mla)
                .all(|layer| !layer.attention_share.split()),
            "compact index cache needs context placement or whole MLA owners");
        let peer = exchange.on(1, || -> Result<GlmfPeer<'a>> {
            // Its own and the shares' programs.
            self.programs.load_matching(|name| super::glmf_startup_program(name, true, self.decode_rows > DECODE_ROWS))?;
            let local = if self.context_mode.is_some() { 2 } else { 1 };
            let caches = Caches::new(self.library, &self.cfg, &layers, self.pages / local, self.pool_pages / local,
                self.slots, self.caches.kda_heads, self.index_cache, self.kda_state, self.decode_rows, None,
                self.caches.pool_marks)?;
            Ok(GlmfPeer { device, stream, stream_owner, layers, caches,
                decode_workspace: RefCell::new(None), prefill_slots: RefCell::new(Vec::new()),
                graphs: RefCell::new(GraphBank::with_family("glm5_flash")), l2: None })
        })?;
        self.peer = Some(peer);
        self.exchange = Some(std::rc::Rc::new(exchange));
        // Native kernels load lazily on first launch, and a lazy load can wait for the device:
        // queued a layer ahead, rank 1 would then wait for its own stream, which waits on a
        // push the host has not queued yet. Load this record's MLA prefill on both GPUs now.
        for rank in 0..2 {
            self.on(rank, || self.warm_mla_prefill(rank))?;
        }
        self.synchronize()
    }

    /// One masked row of this record's MLA prefill on rank `rank` (loads its kernel there).
    fn warm_mla_prefill(&self, rank: usize) -> Result<()> {
        let layers = if rank == 0 { &self.weights.layers } else { &self.peer()?.layers };
        for heads in mla_prefill_head_widths(self.cfg.heads,
            layers.iter().map(|layer| (layer.attention, layer.attention_share))) {
            self.warm_mla_prefill_width(rank, heads)?;
        }
        Ok(())
    }

    fn warm_mla_prefill_width(&self, rank: usize, heads: usize) -> Result<()> {
        let tag = Tag::workspace("glmf/mla-warmup");
        let q = self.alloc(heads * self.cfg.kv_lora_rank * 2, tag)?;
        // One whole MLA page at the pool's page stride (a BMS page holds its headers too).
        let kv = self.alloc(self.cfg.records_bytes(PAGE_ROWS), tag)?;
        let indices = self.alloc(SPARSE_TOPK * 4, tag)?;
        self.library.copy_h2d(indices.buffer, &vec![0xFFu8; SPARSE_TOPK * 4])?;
        let lengths = self.alloc(4, tag)?;
        self.library.cuda_zero_bytes(lengths.buffer, 256)?;
        let out = self.alloc(heads * self.cfg.kv_lora_rank * 2, tag)?;
        if self.cfg.kv_cache != cuteafd_core::MlaKvLayout::Fp8 {
            // Every other record's prefill reader is its exported program.
            let split = heads != self.cfg.heads;
            let name = format!("sparse_mla_prefill_{PREFILL_CAP}");
            let spec = self.programs.spec(&format!("{}_{name}", if split { "glmf2" } else { "glmf" }))?;
            let scratch = self.alloc(spec.scratch.get("scratch").copied().unwrap_or(0) as usize, tag)?;
            self.run_on(rank, split, &name, &[("q", q.buffer.ptr), ("kv_cache", kv.buffer.ptr),
                ("indices", indices.buffer.ptr), ("lengths", lengths.buffer.ptr), ("out", out.buffer.ptr),
                ("scratch", scratch.buffer.ptr)], &[Scalar::I32(1)])?;
            // SAFETY: the stream's one launch above finishes before its buffers drop.
            return unsafe { self.library.cuda_stream_synchronize(self.stream_of(rank)) };
        }
        // SAFETY: every buffer above is live and sized for one row of `heads` heads; the
        // stream drains before they drop.
        unsafe {
            self.library.glm_mla_prefill(q.buffer.ptr, kv.buffer.ptr, indices.buffer.ptr, lengths.buffer.ptr,
                out.buffer.ptr, 1, heads, SPARSE_TOPK, self.cfg.record_bytes(), 1.0, cuteafd_ffi::MlaPrefillKernel::Fp8, self.stream_of(rank))?;
            self.library.cuda_stream_synchronize(self.stream_of(rank))
        }
    }

    /// GPUs this engine runs on: 2 under a head split.
    pub fn ranks(&self) -> usize {
        1 + usize::from(self.peer.is_some())
    }

    fn peer(&self) -> Result<&GlmfPeer<'a>> {
        self.peer.as_ref().context("no head-split peer")
    }

    pub fn draft_exchange(&self) -> Result<std::rc::Rc<PeerExchange<'a>>> {
        self.exchange.clone().context("TP2 DFlash requires a target peer exchange")
    }

    fn exchange(&self) -> Result<&PeerExchange<'a>> {
        self.exchange.as_deref().context("no head-split exchange")
    }

    /// The stream of rank `rank`.
    pub fn stream_of(&self, rank: usize) -> *mut c_void {
        match (rank, &self.peer) {
            (1, Some(peer)) => peer.stream,
            _ => self.stream,
        }
    }

    /// Runs `body` with rank `rank`'s device current, preserving the caller's device.
    pub fn on<T>(&self, rank: usize, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let device = if rank == 1 { self.peer()?.device } else { self.device };
        crate::shared::memory::device::Device { library: self.library, id: device }.run(body)
    }

    fn caches_of(&self, rank: usize) -> &Caches<'a> {
        match (rank, &self.peer) {
            (1, Some(peer)) => &peer.caches,
            _ => &self.caches,
        }
    }

    pub fn finish_request(&self) -> Result<()> {
        use crate::shared::peer_split::{TerminalPeerError, TerminalState};
        match self.terminal.get() {
            TerminalState::Drained => return Ok(()),
            TerminalState::Active => (),
            state => return Err(TerminalPeerError::Closed(state).into()),
        }
        if let Some(drafter) = &self.drafter {
            if let Err(error) = drafter.finish_request() {
                // Never return a ring with a missing remote acknowledgement.
                return with_retirement(Err(error.context("GLM Flash drafter acknowledgement failed")),
                    self.shutdown_submission());
            }
        }
        Ok(())
    }

    /// Drains every rank's stream.
    pub fn synchronize(&self) -> Result<()> {
        self.drain_streams()?;
        // A drained step whose peer wait timed out skipped that wait: its results are void.
        if self.exchange.is_some() || self.tp2.is_some() { self.library.check_peer_wait_timeout()?; }
        Ok(())
    }

    /// Both ranks' (and a remote drafter's and online expert repack's) streams drained, without
    /// judging their results: terminal teardown's completion proof.
    fn drain_streams(&self) -> Result<()> {
        let extra_drafter = usize::from(self.drafter.is_some());
        let has_online_repack = self
            .static_partial
            .as_ref()
            .is_some_and(|partial| partial.online.is_some());
        let drafter_idx = self.ranks();
        let repack_idx = drafter_idx + extra_drafter;
        drain_ranks(repack_idx + usize::from(has_online_repack), |rank| {
            if rank == drafter_idx && extra_drafter == 1 {
                return self.drafter.as_ref().unwrap().synchronize_remote();
            }
            if rank == repack_idx && has_online_repack {
                let online = self.static_partial.as_ref().unwrap().online.as_ref().unwrap();
                return self.on(0, || online.borrow().coordinator.repack().drain_shutdown());
            }
            // SAFETY: the engine owns these streams and retains all queued operands.
            self.on(rank, || unsafe { self.library.cuda_stream_synchronize(self.stream_of(rank)) })
        })
    }

    /// Replay-only discriminator: drain even streams outside the engine's inventory.
    pub fn replay_device_sync(&self) -> Result<()> {
        for rank in 0..self.ranks() {
            self.on(rank, || self.library.cuda_device_synchronize())?;
        }
        Ok(())
    }

    pub fn replay_owner_ranges(&self) -> Result<serde_json::Value> {
        let mut target = Vec::new();
        for rank in 0..self.ranks() {
            let device = if rank == 1 { self.peer()?.device } else { self.device };
            let caches = self.caches_of(rank);
            for (name, buffer) in [("kda_state", caches.kda_state.buffer),
                ("kda_conv", caches.kda_conv.buffer), ("kda_replay", caches.kda_replay),
                ("commit_tables", caches.commit_tables.buffer), ("pool_logical", caches.pool_logical.buffer)] {
                target.push((device, format!("target/{name}"), buffer));
            }
            for (layer, buffer) in caches.kv.iter().enumerate() {
                if let Some(buffer) = buffer {
                    target.push((device, format!("target/layer{layer}/kv"), buffer.buffer));
                }
            }
            for (layer, index) in caches.index.iter().enumerate() {
                if let Some(index) = index {
                    target.push((device, format!("target/layer{layer}/index_pool"), index.pools.buffer));
                    if let Some(keys) = &index.keys {
                        target.push((device, format!("target/layer{layer}/index_keys"), keys.buffer));
                    }
                }
            }
            if let Some((tails, records)) = &caches.index_tails {
                target.push((device, "target/index_tails".into(), tails.buffer));
                target.push((device, "target/index_replay".into(), records.buffer));
            }
        }
        let writes = match &self.drafter {
            Some(super::dspark::Drafter::RemoteDflash(d)) => d.replay_write_ranges(),
            Some(super::dspark::Drafter::Dflash2(d)) => d.replay_write_ranges().into_iter()
                .map(|(name, buffer)| (buffer.device_id, name, buffer)).collect(),
            _ => Vec::new(),
        };
        let encode = |ranges: &[(i32, String, cuteafd_ffi::CuteafdDeviceBuffer)]| {
            ranges.iter().map(|(device, name, buffer)| serde_json::json!({"device": device,
                "name": name, "start": buffer.ptr as usize, "bytes": buffer.bytes})).collect::<Vec<_>>()
        };
        let mut overlaps = Vec::new();
        for (device, name, buffer) in &writes {
            let start = buffer.ptr as usize;
            let end = start.checked_add(buffer.bytes).context("draft owner range overflow")?;
            for (other_device, other_name, other) in &target {
                let other_start = other.ptr as usize;
                let other_end = other_start.checked_add(other.bytes).context("target owner range overflow")?;
                if device == other_device && start < other_end && other_start < end {
                    overlaps.push(serde_json::json!({"write": name, "target": other_name, "device": device}));
                }
            }
        }
        Ok(serde_json::json!({"target": encode(&target), "draft_writes": encode(&writes), "overlaps": overlaps}))
    }

    /// Before a sequence's first step: zeroes its KDA state and maps its pool pages.
    fn start(&self, placement: &GlmfPlacement) -> Result<()> {
        self.map_pools(placement)?;
        self.reset_slot(placement.slot)
    }

    /// Records each of `placement`'s pool pages' logical page (the index expansion reads it).
    /// A restored sequence maps its pages before its first step as a fresh one does; shared
    /// pages keep the value they have.
    pub fn map_pools(&self, placement: &GlmfPlacement) -> Result<()> {
        let mut host = self.pool_logical_host.borrow_mut();
        let mut changed = false;
        for (logical, &page) in placement.pool_pages.iter().enumerate() {
            let page = usize::try_from(page)?;
            ensure!(page < self.pool_pages, "pool page {page} out of range");
            changed |= std::mem::replace(&mut host[page], logical as i32) != logical as i32;
        }
        // Under context no program reads the map (prefill expands over the staging's identity
        // tables, decode through the owned expansion's unit tables).
        if changed && self.context_mode.is_none() {
            // Entries other sequences' queued steps read keep their values.
            for rank in 0..self.ranks() {
                let map = self.caches_of(rank).pool_logical.buffer;
                // SAFETY: each rank's map consumers run on its owned stream.
                self.on(rank, || unsafe { self.library.copy_h2d_ordered(map, bytes_of(&host[..]), self.stream_of(rank)) })?;
            }
        }
        Ok(())
    }

    /// Copies a sequence's KDA recurrent and conv state (and, with the compact index cache, its
    /// index tails) from slot `from` to slot `to` on the engine stream (the backup a
    /// speculative verify restores before replaying its accepted rows).
    pub fn copy_slot(&self, from: i32, to: i32) -> Result<()> {
        let (from, to) = (usize::try_from(from)?, usize::try_from(to)?);
        ensure!(from < self.slots && to < self.slots && from != to, "KDA slots {from} -> {to} out of range");
        for rank in 0..self.ranks() {
            for (at_from, at_to) in self.slot_regions_on(rank, from).into_iter().zip(self.slot_regions_on(rank, to)) {
                // SAFETY: both slot regions are live and disjoint; the rank's stream orders the copy.
                self.on(rank, || unsafe {
                    self.library.copy_d2d_async(at_to, at_from, at_from.bytes, self.stream_of(rank))
                })?;
            }
        }
        Ok(())
    }

    /// Every KDA layer's recurrent and conv state regions of `slot`, then (compact index cache)
    /// every MLA layer's index tail (rank 0's under a head split), then over BMS pages the slot's
    /// open-page staging.
    pub fn slot_regions(&self, slot: usize) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        self.slot_regions_on(0, slot)
    }

    /// [`Self::slot_regions`] on rank `rank` (its KDA heads).
    pub fn slot_regions_on(&self, rank: usize, slot: usize) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        let layers = self.kda_ordinal.iter().flatten().count().max(1);
        let caches = self.caches_of(rank);
        let mut out = Vec::new();
        let tails = caches.index_tails.as_ref().map(|(tails, _)| (tails, caches.mla_ordinal.iter().flatten().count()));
        for (pool, layers) in [(&caches.kda_state, layers), (&caches.kda_conv, layers)].into_iter().chain(tails) {
            let per = pool.buffer.bytes / layers / self.slots;
            for layer in 0..layers {
                out.push(cuteafd_ffi::CuteafdDeviceBuffer {
                    // SAFETY: layer < layers and slot < slots: the region lies inside the pool.
                    ptr: unsafe { pool.buffer.ptr.cast::<u8>().add((layer * self.slots + slot) * per) }.cast(),
                    bytes: per,
                    ..pool.buffer
                });
            }
        }
        // BMS pages: the slot's open-page staging (every MLA layer's 64 rows) rides with its KDA
        // state, last: zeroed and copied with it and carried by every prefix mark (review I2). A
        // state slot always has its staging (both are sized by the same admitted slots), so a
        // missing view is a broken invariant, never a mark without its open page.
        if let Some(bms) = self.bms.as_ref().filter(|_| rank == 0) {
            out.push(bms.slot_staging(slot).expect("every admitted KDA state slot has BMS staging"));
        }
        out
    }

    /// Dedicated pool-mark storage on a KDA-only owner, sized and charged per logical unit.
    pub fn pool_mark_unit(&self, rank: usize, unit: u32) -> Result<Option<cuteafd_ffi::CuteafdDeviceBuffer>> {
        let caches = self.caches_of(rank);
        caches.pool_mark_backing.as_ref().map(|backing| {
            let offset = (unit as usize).checked_mul(caches.pool_mark_unit_bytes).context("KDA mark offset overflow")?;
            crate::shared::prefix::view(backing.buffer, offset, caches.pool_mark_unit_bytes)
        }).transpose()
    }

    pub fn replicated_kv(&self) -> bool {
        self.ranks() > 1 && !self.context_kv() && self.layer_execution.is_none()
    }

    pub fn pool_mark_buffers(&self) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        (0..self.ranks()).filter_map(|rank| self.caches_of(rank).pool_mark_backing.as_ref().map(|b| b.buffer)).collect()
    }

    /// Every MLA layer's paged buffers: latent records ([`PagedLayer::record_bytes`] per row), indexer token keys
    /// (512 B per row; `--index-cache keys` only), both in 64-row MLA pages, and the pool-key
    /// cache (8448 B per pool page).
    pub fn paged_buffers(&self) -> Vec<PagedLayer> {
        self.paged_buffers_on(0)
    }

    /// [`Self::paged_buffers`] of rank `rank` (1: the head split's identical copy).
    pub fn paged_buffers_on(&self, rank: usize) -> Vec<PagedLayer> {
        let caches = self.caches_of(rank);
        caches.kv.iter().zip(&caches.index).filter_map(|(kv, index)| match (kv, index) {
            (Some(kv), Some(index)) => Some(PagedLayer { records: kv.buffer, record_bytes: self.cfg.record_bytes(),
                page_bytes: self.cfg.records_bytes(PAGE_ROWS), keys: index.keys.as_ref().map(|k| k.buffer),
                pools: index.pools.buffer }),
            _ => None,
        }).collect()
    }

    /// Zeroes a sequence's KDA recurrent and conv state, and its index tails (before its first
    /// step).
    pub fn reset_slot(&self, slot: i32) -> Result<()> {
        let slot = usize::try_from(slot)?;
        ensure!(slot < self.slots, "KDA slot {slot} out of range");
        for rank in 0..self.ranks() {
            for region in self.slot_regions_on(rank, slot) {
                // SAFETY: the slot's state regions are live and read or written only on
                // this rank's stream, so the clear queues behind the previous sequence's
                // readers and before the new sequence's first step.
                self.on(rank, || unsafe { self.library.cuda_zero_bytes_async(region, region.bytes, self.stream_of(rank)) })?;
            }
        }
        Ok(())
    }

    /// Every KDA layer's recurrent then conv state of `slot` (host copy; checks): the recurrent
    /// state first (FP32 or BF16, rank by rank under a head split), then the BF16 conv state, then
    /// (compact index cache) every MLA layer's index tail.
    pub fn slot_state(&self, slot: i32) -> Result<Vec<u8>> {
        let slot = usize::try_from(slot)?;
        ensure!(slot < self.slots, "KDA slot {slot} out of range");
        self.synchronize()?;
        let kda = self.kda_ordinal.iter().flatten().count().max(1);
        let (mut state, mut conv, mut tails) = (Vec::new(), Vec::new(), Vec::new());
        for rank in 0..self.ranks() {
            let regions = self.slot_regions_on(rank, slot);
            // `slot_regions_on`: every KDA layer's recurrent region, every KDA layer's conv region,
            // then every MLA layer's index tail.
            let (recurrent, rest) = regions.split_at(kda);
            let (window, tail) = rest.split_at(kda);
            for (out, regions) in [(&mut state, recurrent), (&mut conv, window), (&mut tails, tail)] {
                for &region in regions {
                    let mut bytes = vec![0u8; region.bytes];
                    self.rank_stream(rank).copy_d2h(&mut bytes, region)?;
                    out.extend(bytes);
                }
            }
        }
        state.extend(conv);
        state.extend(tails);
        Ok(state)
    }

    /// After a speculative verify step (`verify_spec`): applies each
    /// sequence's first `keep` rows (from step row `first`) to the KDA state
    /// of `slot` in every layer, as serial steps over those rows would have,
    /// and (compact index cache, the same launch) rebuilds its index tail in
    /// every MLA layer from the old tail and the kept rows' keys and gates.
    /// Callers set the committed placements' `kda_len` to their kept length. The records are the last
    /// speculative step's: `kda_commit*` reads them after an `_m64` step, `kda_commit*_m128` after a
    /// wide one.
    pub fn commit(&self, sequences: &[(i32, usize, usize)]) -> Result<()> {
        if sequences.is_empty() {
            return Ok(());
        }
        self.records.check_commit()?;
        let recorded = self.replay_rows.get();
        ensure!(sequences.len() <= self.decode_rows && sequences.iter().all(|&(slot, first, keep)|
            slot >= 0 && (slot as usize) < self.slots && first + keep <= recorded), "commit of {sequences:?}");
        let n = sequences.len();
        let mut tables = vec![0i32; 3 * n];
        for (i, &(slot, first, keep)) in sequences.iter().enumerate() {
            tables[i] = slot;
            tables[n + i] = first as i32;
            tables[2 * n + i] = keep as i32;
        }
        let layers = self.kda_ordinal.iter().flatten().count();
        let split = self.peer.is_some();
        for rank in 0..self.ranks() {
            let caches = self.caches_of(rank);
            // Each rank's ordered upload follows its previous commit reader and precedes
            // the new one on the same stream; put retains the host source in pinned staging.
            self.on(rank, || self.put(&caches.commit_tables, &tables))?;
            let mut pointers = vec![("state", caches.kda_state.buffer.ptr),
                ("conv_state", caches.kda_conv.buffer.ptr), ("replay", caches.kda_replay.ptr),
                ("tables", caches.commit_tables.buffer.ptr)];
            let mut scalars = vec![Scalar::I32(n as i32), Scalar::I32(layers as i32), Scalar::I32(self.slots as i32)];
            // The state's commit; with the compact index cache, the one that also rebuilds the tails.
            let program = match &caches.index_tails {
                Some((tails, records)) => {
                    pointers.extend([("tails", tails.buffer.ptr), ("index_replay", records.buffer.ptr)]);
                    scalars.push(Scalar::I32(caches.mla_ordinal.iter().flatten().count() as i32));
                    self.kda_state.compact_commit_program()
                }
                None => self.kda_state.commit_program(),
            };
            self.run_on(rank, split, &commit_for(program, recorded), &pointers, &scalars)?;
        }
        Ok(())
    }

    fn alloc(&self, bytes: usize, tag: Tag) -> Result<Dev<'a>> {
        Dev::new(self.library, bytes.max(256), tag)
    }

    fn run(&self, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        self.run_on(0, false, name, pointers, scalars)
    }

    /// Launches `glmf_{name}` (`split`: a head split's share, `glmf2_{name}`) on rank `rank`'s
    /// stream (rank 0's launches timed when profiling ops). When inside a zero-waste bucketed decode
    /// capture (`active_live_rows(rank)` non-null), dispatches to `{name}_live` with `live_rows_ptr`.
    fn run_on(&self, rank: usize, split: bool, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar])
        -> Result<()> {
        let name = format!("{}_{name}", if split { "glmf2" } else { "glmf" });
        let live_ptr = self.active_live_rows(rank);
        let mut names: Vec<&str> = pointers.iter().map(|(n, _)| *n).collect();
        let mut raw: Vec<*mut c_void> = pointers.iter().map(|(_, p)| *p).collect();
        let (name, use_live) = resolve_live_program(self.programs, &name, live_ptr)?;
        if use_live {
            names.push("live_rows_ptr");
            raw.push(live_ptr.cast_mut().cast());
        }
        self.packed_programs.check(&name)?;
        let program = self.programs.program(&name, &names)?;
        let stream = self.stream_of(rank);
        // SAFETY: every pointer names a live allocation of rank `rank`'s GPU sized for the rows
        // in `scalars`; that rank's stream orders all its launches.
        let launch = || self.on(rank, || unsafe { program.launch(&raw, scalars, stream) })
            .with_context(|| format!("{name} with {scalars:?}"));
        if rank == 0 { self.timed(&name, launch) } else { launch() }
    }

    /// Runs `body` (stream work) between two timing events when profiling ops.
    fn timed<T>(&self, label: &str, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let Some(ops) = &self.ops else { return body() };
        let event = |ops: &mut OpTimes| -> Result<*mut c_void> {
            match ops.pool.pop() {
                Some(event) => Ok(event),
                None => self.library.cuda_event_create(),
            }
        };
        let (start, end) = {
            let mut ops = ops.borrow_mut();
            (event(&mut ops)?, event(&mut ops)?)
        };
        // SAFETY: both events are live timing events; the engine owns the stream.
        unsafe { self.library.cuda_event_record(start, self.stream)? };
        let out = body()?;
        // SAFETY: as above.
        unsafe { self.library.cuda_event_record(end, self.stream)? };
        ops.borrow_mut().pending.push((label.to_owned(), start, end));
        Ok(out)
    }

    /// Drains the stream and returns the per-label GPU milliseconds and
    /// launches accumulated since the last call (empty unless profiling ops).
    pub fn op_profile(&self) -> Result<std::collections::BTreeMap<String, (f64, usize)>> {
        let Some(ops) = &self.ops else { return Ok(Default::default()) };
        // SAFETY: the engine owns this stream.
        unsafe { self.library.cuda_stream_synchronize(self.stream)? };
        self.flush_ops()?;
        Ok(std::mem::take(&mut ops.borrow_mut().totals))
    }

    /// Adds host wall time since `since` under `label` when profiling ops.
    fn host_op(&self, label: &str, since: std::time::Instant) {
        if let Some(ops) = &self.ops {
            let mut ops = ops.borrow_mut();
            let entry = ops.totals.entry(label.to_owned()).or_default();
            entry.0 += since.elapsed().as_secs_f64() * 1e3;
            entry.1 += 1;
        }
    }

    fn flush_ops(&self) -> Result<()> {
        let Some(ops) = &self.ops else { return Ok(()) };
        let mut ops = ops.borrow_mut();
        let pending = std::mem::take(&mut ops.pending);
        for (label, start, end) in pending {
            // SAFETY: both events were recorded on the drained stream.
            let ms = unsafe { self.library.cuda_event_elapsed_ms(start, end)? };
            let entry = ops.totals.entry(label).or_default();
            entry.0 += f64::from(ms);
            entry.1 += 1;
            ops.pool.extend([start, end]);
        }
        Ok(())
    }

    fn scratch(&self, name: &str) -> Result<usize> {
        Ok(self.programs.spec(&format!("glmf_{name}"))?.scratch.get("scratch").copied().unwrap_or(0) as usize)
    }

    /// This engine's step plan: what its workspaces hold, given its configuration and experts.
    fn step_plan(&self) -> StepPlan<'_, 'a> {
        StepPlan::new(self.library, self.programs, &self.cfg, &self.weights.layers, &self.weights.head, self.step_experts,
            StepSettings { target_head: self.target_head, kda_fp32_partials: self.kda_fp32_partials, kda_output_shard: self.kda_output_shard,
                kda_prefill_expanded: self.kda_prefill_expanded, max_context: self.max_context, index_cache: self.index_cache, kda_state: self.kda_state,
                replay_records: self.replay_records, decode_rows: self.decode_rows })
    }

    /// Installs step workspaces allocated before this engine (`StepWorkspaces`), which must be
    /// what its step plan holds.
    pub fn install_workspaces(&self, mut workspaces: StepWorkspaces<'a>) -> Result<()> {
        let key = self.step_plan().key();
        ensure!(workspaces.key == key && workspaces.rows == self.prefill_rows,
            "step workspaces allocated for another plan: allocated {:?} ({} prefill rows), engine {key:?} ({} prefill rows)",
            workspaces.key, workspaces.rows, self.prefill_rows);
        ensure!(self.decode_workspace.borrow().is_none() && self.prefill_slots.borrow().is_empty(),
            "step workspaces already allocated");
        self.core_slot(0, &mut workspaces.decode, true, 0)?;
        for (lane, w) in workspaces.lanes.iter_mut().enumerate() {
            self.core_slot(0, w, false, lane)?;
        }
        *self.decode_workspace.borrow_mut() = Some(workspaces.decode);
        *self.prefill_slots.borrow_mut() = workspaces.lanes;
        Ok(())
    }

    /// The token selector made at start-up (eager admission), for the serving loop to take.
    pub fn set_selector(&self, selector: TokenSelector<'a>) {
        *self.selector.borrow_mut() = Some(selector);
    }

    pub fn take_selector(&self) -> Option<TokenSelector<'a>> {
        self.selector.borrow_mut().take()
    }

    /// Rank `rank`'s decode workspace (its own temporaries) of `decode_rows` rows, allocated on that
    /// rank's GPU on first use.
    fn decode_workspace_of(&self, rank: usize) -> Result<std::cell::Ref<'_, Option<Workspace<'a>>>> {
        let cell = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.decode_workspace,
            _ => &self.decode_workspace,
        };
        if cell.borrow().is_none() {
            let workspace = self.on(rank, || {
                let plan = self.step_plan();
                plan.lane(rank, self.decode_rows, true, Rc::new(plan.temporaries(rank, self.decode_rows, true)?))
            })?;
            let mut workspace = workspace;
            self.core_slot(rank, &mut workspace, true, 0)?;
            *cell.borrow_mut() = Some(workspace);
        }
        Ok(cell.borrow())
    }

    /// Rank `rank`'s prefill lanes, at least `count` of `prefill_rows` rows over one set of
    /// temporaries, allocated on that rank's GPU on first use.
    fn prefill_slots_of(&self, rank: usize, count: usize) -> Result<std::cell::Ref<'_, Vec<Workspace<'a>>>> {
        let cell = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.prefill_slots,
            _ => {
                // Their scratch may hold the replay records: a commit after this sees it.
                self.records.prefilled();
                &self.prefill_slots
            }
        };
        if cell.borrow().is_empty() {
            let mut slots = self.on(rank, || self.step_plan().slots(rank, self.prefill_rows, self.prefill_waves))?;
            for (lane, w) in slots.iter_mut().enumerate() {
                self.core_slot(rank, w, false, lane)?;
            }
            *cell.borrow_mut() = slots;
        }
        ensure!(count <= cell.borrow().len(), "prefill slots exceed admission");
        Ok(cell.borrow())
    }

    /// Streams start as four copies of each token's embedding. With the
    /// device table the ids go up and the rows are gathered into every stream
    /// slot (unless `defer_gather`: the decode graph's first segment gathers);
    /// otherwise the shard's rows go up once (into the second stream buffer)
    /// and are copied into each stream slot on the device.
    fn load_streams(&self, w: &Workspace<'_>, tokens: &[u32], defer_gather: bool) -> Result<()> {
        ensure!(!tokens.is_empty() && tokens.len() <= w.rows, "{} tokens exceed the workspace", tokens.len());
        if self.embedding.device_gather() {
            let host = std::time::Instant::now();
            self.embedding.check(tokens)?;
            self.put(&w.ids, tokens)?;
            self.host_op("host: token ids upload", host);
            if !defer_gather {
                self.timed("embedding gather", || self.gather_streams(w, tokens.len()))?;
            }
            return Ok(());
        }
        let embed = self.embedding.host_rows(tokens)?;
        let row = self.cfg.hidden * 2;
        let t = tokens.len();
        let host = std::time::Instant::now();
        // A fixed [rows, H] view of the second stream buffer: the ordered staging is
        // sized once by it (the whole [rows, 4, H] buffer would pin 4x as much).
        let staged = cuteafd_ffi::CuteafdDeviceBuffer { bytes: w.rows * row, ..w.streams[1].buffer };
        ensure!(staged.bytes <= w.streams[1].buffer.bytes, "embedding staging view exceeds its stream buffer");
        // SAFETY: embedding scratch is read/written only on the engine stream.
        unsafe { self.library.copy_h2d_ordered(staged, &embed, self.stream)?; }
        self.host_op("host: embedding upload", host);
        self.timed("stream expansion", || {
            for s in 0..HC {
                let dst = cuteafd_ffi::CuteafdDeviceBuffer {
                    // SAFETY: slot `s` of row 0 lies inside the [t, 4, H] stream buffer.
                    ptr: unsafe { w.streams[0].buffer.ptr.cast::<u8>().add(s * row) }.cast(),
                    bytes: w.streams[0].buffer.bytes - s * row,
                    ..w.streams[0].buffer
                };
                // SAFETY: both buffers are live workspace buffers of at least `t` pitched
                // rows; the upload precedes these copies on the same stream.
                unsafe { self.library.copy_device_rows_async(dst, staged, row, t, HC * row, row, self.stream)? };
            }
            Ok(())
        })
    }

    /// The device table's rows of the `t` staged ids, four copies each, into stream buffer 0.
    fn gather_streams(&self, w: &Workspace<'_>, t: usize) -> Result<()> {
        let live_ptr = self.active_live_rows(0);
        if !live_ptr.is_null() {
            // SAFETY: ids and live_rows_ptr upload precede this gather on the same stream; streams hold t x 4 rows.
            return unsafe {
                self.embedding.gather_live(w.ids.buffer.ptr, std::ptr::null(), t, HC, std::ptr::null(),
                    w.streams[0].buffer.ptr, live_ptr, RankDevice { device: self.device, stream: self.stream })
            };
        }
        // SAFETY: the ids upload precedes this gather on the same stream; streams hold t x 4 rows.
        unsafe { self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, HC, std::ptr::null(),
            w.streams[0].buffer.ptr, Some(w.streams[1].buffer), RankDevice { device: self.device, stream: self.stream }) }
    }

    fn inject_media(&self, w: &Workspace<'_>, tables: &StepTables,
        media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<()> {
        let Some(media) = media.filter(|m| !m.spans().is_empty()) else { return Ok(()); };
        let start = usize::try_from(*tables.positions.first().context("media positions")?)?;
        let mut chunk = cuteafd_engine::media::MediaChunk::default();
        media.write_chunk(start, start + tables.positions.len(), &mut chunk)?;
        if chunk.indices.is_empty() { return Ok(()); }
        // Reuse the second stream and id scratch before consumers. The adapter
        // drains injection before ids are restored; graph pointers/shapes stay fixed.
        self.library.embedding_injection()?.inject_host(&chunk.features, &chunk.indices,
            w.streams[1].buffer, w.ids.buffer, w.streams[0].buffer,
            tables.positions.len(), self.cfg.hidden, HC, self.stream)?;
        Ok(())
    }

    /// Greedy tokens of the first `rows` logits rows into `select`.
    fn select_greedy(&self, w: &Workspace<'_>, rows: usize) -> Result<()> {
        let vocab = self.cfg.vocab_size;
        // SAFETY: the logits rows and the select buffer (ids, then statuses) are live buffers of these shapes.
        unsafe {
            self.library.cuda_logits_greedy_f32_async(w.logits.buffer.ptr, rows, vocab, vocab, w.select.buffer.ptr,
                std::ptr::null_mut(), w.select.buffer.ptr.cast::<u8>().add(rows * 4).cast(), self.stream)
        }
    }

    /// The first `rows` logits rows as device logits (`greedy`: with the rows'
    /// selection from [`Self::select_greedy`]).
    fn device_logits(&self, w: &Workspace<'_>, rows: usize, greedy: bool) -> DeviceLogits {
        let vocab = self.cfg.vocab_size;
        DeviceLogits { ptr: w.logits.buffer.ptr, rows, vocab, stride: vocab, stream: self.stream,
            // SAFETY: the statuses follow the ids inside the rows x 8-byte select buffer.
            greedy: greedy.then(|| (w.select.buffer.ptr.cast_const(),
                unsafe { w.select.buffer.ptr.cast::<u8>().add(rows * 4) }.cast_const().cast()).into()) }
    }

    fn put<T: Copy>(&self, dev: &Dev<'_>, values: &[T]) -> Result<()> {
        let bytes = bytes_of(values);
        ensure!(bytes.len() <= dev.buffer.bytes, "table exceeds its buffer");
        let rank = usize::from(self.peer.as_ref().is_some_and(|p| p.device == dev.buffer.device_id));
        // SAFETY: this engine owns the destination and its rank stream; uploads
        // precede new consumers and follow previous consumers outside capture.
        unsafe { self.library.copy_h2d_ordered(dev.buffer, bytes, self.stream_of(rank)) }
    }

    /// Diagnostic: the real decode rows' expanded selection (record slots,
    /// inverted through each row's page table) as logical 4-token pools: the
    /// indexer's 512 top-k pools plus the open tail pool, or every pool of a
    /// row at or below the dense limit (2051 tokens).
    fn dump_selection(&self, w: &Workspace<'_>, index: usize, tables: &StepTables) -> Result<()> {
        use crate::shared::selection_dump::{self as dump, Layout, Row};
        let rows = tables.positions.len();
        let positions: Vec<u64> = tables.positions[..rows].iter().map(|&p| p as u64).collect();
        let width = self.cfg.index_topk / KPOOL + 1;
        let layout = Layout { width, unit_tokens: KPOOL as u32, source: index, heads: 1 };
        dump::record(self.selection_dump.as_deref(), index, layout, &positions, || {
            let raw = self.download(&w.indices, rows * SPARSE_TOPK * 4)?;
            let lengths = dump::i32s(&self.download(&w.lengths, rows * 4)?);
            let slots = dump::i32s(&raw);
            (0..rows).map(|row| {
                let count = (positions[row] as usize + 1).div_ceil(PAGE_ROWS).min(tables.page_stride);
                let table = &tables.page_table[row * tables.page_stride..row * tables.page_stride + count];
                let length = usize::try_from(lengths[row])?.min(SPARSE_TOPK);
                let tokens = dump::logical_tokens(&slots[row * SPARSE_TOPK..row * SPARSE_TOPK + length], table, PAGE_ROWS)?;
                let mut pools: Vec<i32> = tokens.iter().map(|&token| token / KPOOL as i32).collect();
                pools.dedup();
                pools.sort_unstable();
                pools.dedup();
                Ok(Row { position: positions[row], frontier: tables.cache_lengths[row], ids: pools })
            }).collect()
        })
    }

    /// Attaches the selection dump before startup graphs: decode then runs
    /// eagerly (no capture, like `--decode-graphs false`), heads or whole
    /// placement with every MLA layer present on rank 0.
    pub fn attach_selection_dump(&mut self, dump: std::sync::Arc<crate::shared::selection_dump::SelectionDump>) -> Result<()> {
        use crate::shared::selection_dump::ENV_DIR;
        ensure!(self.context.is_none() && self.context_mode.is_none(), "{ENV_DIR} needs heads or whole attention placement on GLM Flash");
        ensure!(self.weights.layers.iter().all(|layer| !matches!(layer.attention, GlmNextAttention::Mla)
            || layer.attention_share.present()), "{ENV_DIR} needs every DSA layer on GLM Flash rank 0");
        ensure!(!self.graphs_ready.get() && self.graphs.borrow().len() == 0, "{ENV_DIR} refuses attached CUDA graphs");
        self.use_graphs = false;
        self.selection_dump = Some(dump);
        Ok(())
    }

    fn download(&self, dev: &Dev<'_>, bytes: usize) -> Result<Vec<u8>> {
        self.download_buffer(dev.buffer, bytes)
    }

    pub fn rank_stream(&self, rank: usize) -> &crate::shared::memory::device::Stream<'a> {
        match (rank, &self.peer) {
            (1, Some(peer)) => &peer.stream_owner,
            _ => &self.stream_owner,
        }
    }

    fn download_buffer(&self, buffer: cuteafd_ffi::CuteafdDeviceBuffer, bytes: usize) -> Result<Vec<u8>> {
        ensure!(bytes <= buffer.bytes, "download of {bytes} bytes exceeds {}-byte buffer", buffer.bytes);
        self.stream_owner.drain()?;
        let mut out = vec![0u8; bytes];
        self.stream_owner.copy_d2h(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..buffer })?;
        Ok(out)
    }

    /// Per-row positions, record and pool slots, and the pools each row sees.
    fn rows(&self, placement: &GlmfPlacement, positions: std::ops::Range<usize>, first: i32, tables: &mut StepTables)
        -> Result<()> {
        for position in positions {
            ensure!(position < self.max_context, "position {position} past the context {}", self.max_context);
            tables.positions.push(position as i64);
            tables.kv_slots.push(placement.record(position)?);
            tables.pool_slots.push(placement.pool_slot(position)?);
            tables.kda_slots.push(placement.slot);
            tables.seq_first.push(first);
            tables.cache_lengths.push(((position + 1) / KPOOL) as i32);
            tables.long |= position + 1 > self.cfg.dense_context();
            tables.pool_width = tables.pool_width.max((position + 1).div_ceil(POOL_PAGE_TOKENS));
        }
        Ok(())
    }

    /// Prefills a sequence from its length through every resident layer and
    /// returns the last row's logits when all layers are resident.
    /// `on_layer` receives each layer's output streams (BF16 [t, 4, hidden]).
    /// With `forced`, `forced(l)` (when it returns rows) replaces the streams
    /// after layer `l`, so each layer's comparison measures that layer alone.
    /// With `all_logits`, returns every row's logits instead of the last.
    pub fn prefill_forced(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, all_logits: bool) -> Result<Option<Vec<f32>>> {
        self.prefill_step(placement, tokens, on_layer, forced, all_logits, false, None)?
            .map(|logits| logits.into_host(self.library)).transpose()
    }

    /// [`Self::prefill`] leaving the last row's logits on the device.
    pub fn prefill_device(&self, placement: &mut GlmfPlacement, tokens: &[u32]) -> Result<Option<DeviceLogits>> {
        self.prefill_step(placement, tokens, None, None, false, true, None)?.map(StepLogits::device).transpose()
    }

    /// Media changes only the gathered streams, not token ids or KDA/MLA positions.
    pub fn prefill_media_device(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        media: &cuteafd_engine::media::RequestMedia) -> Result<Option<DeviceLogits>> {
        self.prefill_step(placement, tokens, None, None, false, true, Some(media))?.map(StepLogits::device).transpose()
    }

    /// Serving chunks share the complete extension end for windowed draft ingestion.
    pub fn prefill_draft_chunk(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        media: Option<&cuteafd_engine::media::RequestMedia>, end: usize) -> Result<Option<DeviceLogits>> {
        self.prefill_units_draft_end(placement, tokens, false, true, media,
            if self.pipelined() { self.prefill_waves } else { 1 }, None, None, None, end)?
            .map(StepLogits::device).transpose()
    }

    /// Keep ordered all-row logits and media injection on the admitted scoring path.
    pub fn prefill_scoring_media(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        media: &cuteafd_engine::media::RequestMedia) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        self.prefill_step(placement, tokens, None, None, true, false, Some(media))?
            .map(|logits| Ok(crate::shared::probe::ScoreLogits::Host {
                values: logits.into_host(self.library)?, vocab: self.cfg.vocab_size,
            })).transpose()
    }

    /// Preserve the serving transformer's units; consume each head tile before reuse.
    pub fn prefill_streamed_scoring(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        media: &cuteafd_engine::media::RequestMedia, scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        self.prefill_consumer(placement, tokens, None, None, Some(media), scoring)
    }

    /// Golden hooks keep the diagnostic executor width and transformer row cuts.
    pub fn prefill_consumer(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, media: Option<&cuteafd_engine::media::RequestMedia>,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        let waves = if on_layer.is_some() || forced.is_some() || !self.pipelined() { 1 }
            else { self.prefill_waves };
        self.prefill_units_with(placement, tokens, true, false, media, waves,
            on_layer, forced, Some(scoring))?;
        Ok((self.weights.layers.len() == self.cfg.layers).then_some(crate::shared::probe::ScoreLogits::Recorded))
    }

    fn prefill_step(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>, all_logits: bool, device: bool, media: Option<&cuteafd_engine::media::RequestMedia>)
        -> Result<Option<StepLogits>> {
        let (t, start) = (tokens.len(), placement.len);
        if self.split_audit && t >= 256 {
            tracing::info!(rows = t, start, token_hash = format_args!("{:016x}", audit_token_hash(tokens)),
                "GLM Flash split audit prefill");
        }
        let waves = if on_layer.is_some() || forced.is_some() || !self.pipelined() { 1 }
            else { self.prefill_waves };
        self.prefill_units_with(placement, tokens, all_logits, device, media, waves, on_layer, forced, None)
    }

    /// Compare executor widths without changing row cuts or numerical kernels.
    pub fn prefill_unit_width(&self, placement: &mut GlmfPlacement, tokens: &[u32], waves: usize,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        ensure!(waves > 0 && waves <= self.prefill_waves, "unit width exceeds admitted slots");
        self.prefill_units_with(placement, tokens, true, false, None, waves, None, None, Some(scoring))?;
        Ok((self.weights.layers.len() == self.cfg.layers).then_some(crate::shared::probe::ScoreLogits::Recorded))
    }

    /// The rows of each lane a pipelined prefill of `tokens` rows runs in, in order.
    pub fn prefill_cuts(&self, tokens: usize) -> Result<Vec<usize>> {
        Ok(crate::shared::prefill_pipeline::prefill_units(tokens, self.prefill_rows,
            self.prefill_waves, UNIT_ROWS)?.into_iter().map(|r| r.len()).collect())
    }

    /// Full models admit continuous spans; partial-layer diagnostics use executor N=1.
    fn pipelined(&self) -> bool {
        self.weights.layers.len() == self.cfg.layers
    }

    /// The continuous span may reuse all admitted slots within a call.
    pub fn prefill_capacity(&self) -> usize {
        if self.pipelined() {
            self.prefill_span_rows.max(self.prefill_rows * self.prefill_waves).min(self.max_context)
        } else { self.prefill_rows }
    }

    /// A continuous span, split into page-aligned units with at most `prefill_waves` live.
    fn prefill_units_with(&self, placement: &mut GlmfPlacement, tokens: &[u32], all_logits: bool,
        device: bool, media: Option<&cuteafd_engine::media::RequestMedia>, waves: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<StepLogits>> {
        let end = placement.len + tokens.len();
        self.prefill_units_draft_end(placement, tokens, all_logits, device, media, waves,
            on_layer, forced, scoring, end)
    }

    fn prefill_units_draft_end(&self, placement: &mut GlmfPlacement, tokens: &[u32], all_logits: bool,
        device: bool, media: Option<&cuteafd_engine::media::RequestMedia>, waves: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>, end: usize) -> Result<Option<StepLogits>> {
        let (start, t) = (placement.len, tokens.len());
        // Planned points are chunk ends today. A future nonzero capture_reach
        // may put a point inside this chunk; retaining extra context is safe.
        let end = end.max(start + t);
        // Cuts preserve MLA page alignment and recurrent state order. Over BMS pages a call
        // resuming inside a page finishes that page in its own first unit, one unit at a time.
        let cuts = if self.bms.is_some() {
            ensure!(waves == 1, "GLM Flash BMS pages prefill one unit at a time, not {waves} waves");
            let cuts = super::bms::prefill_cuts(start, t, self.prefill_rows)?;
            ensure!(on_layer.is_none() && forced.is_none() || cuts.len() == 1, "layer diagnostics take one admitted unit \
                (over BMS pages, one that does not resume inside a page it then crosses)");
            cuts
        } else if on_layer.is_some() || forced.is_some() {
            ensure!(t <= self.prefill_rows, "layer diagnostics take one admitted unit");
            vec![t]
        } else { self.prefill_cuts(t)? };
        // Over BMS pages each unit's writers stage into the request's KDA slot and its seals run
        // around each MLA layer's attention; the call (not the drafter's extension) ends at `start + t`.
        let bms_pages = self.bms.as_ref().map(|_| super::bms::page_ids(&placement.pages)).transpose()?;
        let bms_slot = usize::try_from(placement.slot).ok().filter(|_| bms_pages.is_some());
        ensure!(bms_pages.is_none() || bms_slot.is_some(), "GLM Flash BMS prefill of a sequence without a KDA slot");
        ensure!(t > 0 && cuts.iter().all(|&n| n <= self.prefill_rows) && start + t <= self.max_context,
            "prefill of {t} rows at {start} exceeds {} rows per lane or the context", self.prefill_rows);
        if start == 0 {
            self.start(placement)?;
        }
        let mut steps = Vec::new();
        let mut first = 0;
        for n in cuts {
            let mut tables = StepTables { page_table: self.columns(&placement.pages, self.table_pages),
                pool_table: self.columns(&placement.pool_pages, self.table_pool_pages),
                draft_ends: vec![end], ..Default::default() };
            self.rows(placement, start + first..start + first + n, 0, &mut tables)?;
            if let (Some(pages), Some(slot)) = (&bms_pages, bms_slot) {
                let (slots, seals) = super::bms::prefill_unit(slot, pages, start + first..start + first + n, start + t)?;
                (tables.bms_slots, tables.bms_seals) = (slots, Some(seals));
            }
            // Every unit fills the same tail tap chunk; judge the complete
            // producer shape, never an individual unit's contribution to it.
            let tail_start = start + t.saturating_sub(crate::shared::speculation::dflash::TAP_ROWS);
            tables.draft_chunk = Some(tail_start..start + t);
            steps.push((tables, &tokens[first..first + n]));
            first += n;
        }
        let logits = self.step_units_with(&steps, if all_logits { t } else { 1 }, device, media,
            waves, on_layer, forced, scoring)?;
        placement.len += t;
        placement.kda_len = placement.len;
        Ok(logits)
    }

    fn packed_program_inventory(&self) -> Vec<(String, crate::shared::prefill_packing::ProgramRows)> {
        use crate::shared::prefill_packing::ProgramRows::*;
        let mut inventory = Vec::new();
        let mut add = |name: String, role| {
            let item = (format!("glmf_{name}"), role);
            if !inventory.contains(&item) { inventory.push(item); }
        };
        for name in ["mhc_pre", "mhc_post", "mhc_post_pre_m4096"] {
            add(name.into(), SequenceLocal);
        }
        add("head".into(), PackedRows);
        for layer in &self.weights.layers {
            match layer.attention {
                GlmNextAttention::Kda => {
                    let name = if layer.has("w_in_fp8") {
                        if self.kda_state == KdaState::F32 {
                            format!("kda_w8{}_m4096", if self.kda_prefill_expanded {
                                if layer.kda_channel && !self.precise_attention(layer) { "_expanded_channel" } else { "_expanded" }
                            } else { "" })
                        } else { self.kda_state.w8_program(PREFILL_CAP) }
                    } else { self.kda_state.program(PREFILL_CAP) };
                    add(name, SequenceLocal);
                }
                GlmNextAttention::Mla => {
                    add("mla_producer_m4096".into(), PackedRows);
                    add("o_m4096".into(), PackedRows);
                    add(format!("index_producer{}_m4096", if self.index_cache == IndexCache::Compact { "_c" } else { "" }), SequenceLocal);
                    for name in ["index_topk_prefill_m4096", "index_expand", "sparse_mla_prefill_m4096"] {
                        add(name.into(), SequenceLocal);
                    }
                }
            }
            let inter = if layer.dense { self.cfg.dense_intermediate } else { self.cfg.moe_intermediate };
            if !layer.has("nvfp4_w1") { add(format!("ffn_i{inter}_m4096"), PackedRows); }
            if !layer.dense {
                add("router_scores".into(), SequenceLocal);
                add("add".into(), PackedRows);
                if !self.spark_bf16 { add("expert_input_quant".into(), PackedRows); }
            }
        }
        inventory
    }

    pub fn configure_packing(&self, mode: crate::shared::prefill_packing::PackingMode) -> Result<()> {
        use crate::shared::prefill_packing::{log_mode, PackingMode};
        if mode == PackingMode::Unrestricted { self.packed_row_cap.set(None); return Ok(()); }
        let inventory = self.packed_program_inventory();
        let mut cap = if self.packs_prefill() {
            crate::shared::prefill_packing::coordinator_row_cap(self.programs,
                inventory.iter().map(|(name, role)| (name.as_str(), *role)), self.prefill_rows)?
        } else { 0 };
        // NVFP4 dense modules have occupancy-dependent expert dispatch, outside Programs.
        if self.dense_nvfp4.is_some() { cap = 0; }
        // This family's packed executor is single-GPU only.
        if !self.packs_prefill() { cap = 0; }
        else {
            let reports = match &self.experts {
                Some(Experts::Spark { transport, .. }) => transport.borrow().installed_grouping()?,
                _ => Vec::new(),
            };
            let mut local_seen = Vec::new();
            for (i, layer) in self.weights.layers.iter().enumerate() {
                if layer.dense { continue; }
                match self.routed_experts(i) {
                    Some(Experts::Local(local)) => {
                        let identity = std::ptr::from_ref(local);
                        if !local_seen.contains(&identity) {
                            cap = cap.min(local.experts.borrow().packed_row_cap(true, cap)?);
                            local_seen.push(identity);
                        }
                    },
                    Some(Experts::Spark { .. }) => {
                        let mut found = false;
                        for report in &reports {
                            if report.layers().iter().any(|range| (range.first as usize..range.end as usize).contains(&i)) {
                                cap = cap.min(report.packed_row_cap(self.spark_bf16));
                                found = true;
                            }
                        }
                        if !found { cap = 0; }
                    }
                    Some(Experts::LocalExl3(_) | Experts::LocalNative(_)) | None => cap = 0,
                    Some(Experts::Skip) => {},
                }
            }
        }
        self.packed_row_cap.set(Some(cap));
        log_mode(mode, cap);
        Ok(())
    }

    /// The admitted unit, table and tap bounds plus an optional exact-route cap.
    pub fn packed_limits(&self) -> packing::Limits {
        packing::Limits { rows: self.packed_row_cap.get().unwrap_or(self.prefill_rows),
            chunk_rows: self.prefill_rows,
            table_pages: self.table_pages, table_pool_pages: self.table_pool_pages,
            taps: self.drafter.as_ref().map(|_| crate::shared::speculation::dflash::TAP_ROWS),
            dense_context: self.cfg.dense_context(), max_context: self.max_context }
    }

    /// Whether a packed prefill can run at all: one GPU and every layer resident.
    /// TP2 needs sequence-aware context tables and peer hooks first (#1865).
    /// BMS launches never pack (each request prefills alone, #419 stage 1).
    pub fn packs_prefill(&self) -> bool {
        self.peer.is_none() && self.weights.layers.len() == self.cfg.layers && self.bms.is_none()
    }

    /// One prefill pass over the next chunk of each of `sequences` (`packing`): their rows back to
    /// back in the first prefill lane's workspace, each sequence's mHC sites, router scores, KDA
    /// layers, DSA indexer, top-k and selection run over its rows alone, everything else over all
    /// rows, and one Spark wave per MoE layer. `on_logits(i, logits)` then receives sequence `i`'s
    /// last row's logits, in order (valid until it returns), and returns a [`PackedOutcome`].
    /// Once the step has run every placement advances, whatever the callbacks return. Returns the
    /// layout (each sequence's drafter tap rows) and each sequence's own outcome.
    pub fn prefill_packed(&self, sequences: &mut [(&mut GlmfPlacement, &[u32])],
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> PackedOutcome)
        -> Result<(Vec<packing::Segment>, Vec<Result<()>>)> {
        let ends = sequences.iter().map(|(placement, tokens)| placement.len + tokens.len()).collect::<Vec<_>>();
        self.prefill_packed_draft_ends(sequences, &ends, on_logits)
    }

    pub fn prefill_packed_draft_ends(&self, sequences: &mut [(&mut GlmfPlacement, &[u32])],
        ends: &[usize], on_logits: &mut dyn FnMut(usize, DeviceLogits) -> PackedOutcome)
        -> Result<(Vec<packing::Segment>, Vec<Result<()>>)> {
        ensure!(ends.len() == sequences.len() && sequences.iter().zip(ends)
            .all(|((placement, tokens), &end)| end >= placement.len + tokens.len()), "draft packed ends differ");
        ensure!(self.packs_prefill(), "a packed prefill runs on one GPU with every layer, never over BMS pages");
        let _program_inventory = self.packed_programs.enter(|| self.packed_program_inventory())?;
        let chunks: Vec<(usize, usize)> = sequences.iter().map(|(p, tokens)| (p.len, tokens.len())).collect();
        let segments = packing::plan(&chunks, &self.packed_limits())?;
        let mut tables = StepTables::default();
        for ((placement, tokens), segment) in sequences.iter().zip(&segments) {
            if placement.len == 0 {
                self.start(placement)?;
            }
            // `seq_first` stays 0: every program that reads it runs per sequence.
            self.rows(placement, placement.len..placement.len + tokens.len(), 0, &mut tables)?;
            tables.page_table.extend_from_slice(placement.pages.get(..segment.page_columns)
                .context("a packed sequence's positions past its pages")?);
            tables.pool_table.extend_from_slice(placement.pool_pages.get(..segment.pool_columns)
                .context("a packed sequence's positions past its pool pages")?);
        }
        tables.segments = segments.clone();
        tables.draft_ends = ends.to_vec();
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect();
        self.step_units(&[(tables, &tokens)], 0, false, None)?;
        let lanes = self.prefill_slots_of(0, 1)?;
        let w = lanes.first().context("prefill workspace")?;
        let outcomes = packed_tail(sequences, |i| {
            // The sequence's last normalized row through the head alone, as its own pass's.
            let timer = std::time::Instant::now();
            self.logits(w, segments[i].end_row(), 1)?;
            self.profile.borrow_mut()[2] += timer.elapsed().as_secs_f64();
            Ok(self.device_logits(w, 1, false))
        }, on_logits)?;
        Ok((segments, outcomes))
    }

    pub fn prefill(&self, placement: &mut GlmfPlacement, tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<Vec<f32>>> {
        self.prefill_forced(placement, tokens, on_layer, None, false)
    }

    /// Appends each sequence's tokens (one for decode, several for a verify)
    /// at its length in one decode-shaped step; returns every row's logits.
    /// KDA state advances in place: a caller rejecting a suffix must replay
    /// (or verify with [`Self::verify_spec`] and commit what it keeps).
    pub fn verify(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>) -> Result<Option<Vec<f32>>> {
        self.decode_step(sequences, tokens, on_layer, false, None, None, true)?.map(|l| l.to_host(self.library)).transpose()
    }

    pub fn verify_trace(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32],
        on_layer: &mut dyn FnMut(usize, &[u8]) -> Result<()>, dir: &std::path::Path) -> Result<Option<Vec<f32>>> {
        self.decode_step(sequences, tokens, Some(on_layer), false, Some(dir), None, true)?
            .map(|l| l.to_host(self.library)).transpose()
    }

    /// Diagnostic snapshot inside a verify's layer callback. The callback
    /// already disables graphs and synchronizes the layer's output download.
    /// Router buffers still belong to this layer, even though mHC has prepared
    /// the next attention input. Ordinary serving never calls this method.
    pub fn trace_decode_layer(&self, layer: usize, rows: usize, streams: &[u8], dir: &std::path::Path)
        -> Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("streams.bin"), streams)?;
        let workspace = self.decode_workspace.borrow();
        let w = workspace.as_ref().context("decode trace without a workspace")?;
        for (name, buffer, bytes) in [("ffn.bin", &w.delta, rows * self.cfg.hidden * 2),
            ("next_input.bin", &w.x, rows * self.cfg.hidden * 2)] {
            std::fs::write(dir.join(name), self.download(buffer, bytes)?)?;
        }
        if !self.weights.layers[layer].dense {
            for (name, buffer, bytes) in [("route_ids.bin", &w.route_ids, rows * self.cfg.topk * 4),
                ("route_weights.bin", &w.route_weights, rows * self.cfg.topk * 4),
                ("router_logits.bin", &w.router_logits, rows * self.cfg.experts * 4),
                ("shared.bin", &w.shared, rows * self.cfg.hidden * 2)] {
                std::fs::write(dir.join(name), self.download(buffer, bytes)?)?;
            }
            // BF16 ingress bypasses w.wire; x already holds the next layer's input.
            if !self.spark_bf16 {
                std::fs::write(dir.join("wire.bin"), self.download(&w.wire,
                    rows * (self.cfg.hidden + self.cfg.hidden / 32))?)?;
            }
        }
        Ok(())
    }

    /// A speculative verify: as [`Self::verify`], but the KDA state stays at
    /// every sequence's start and each row's replay inputs are recorded; the
    /// caller then passes every sequence's kept rows to [`Self::commit`]
    /// (MLA records past a sequence's kept length are rewritten by later
    /// steps). Placements advance by all rows; callers set the kept length.
    pub fn verify_spec(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32])
        -> Result<Option<Vec<f32>>> {
        self.decode_step(sequences, tokens, None, true, None, None, true)?.map(|l| l.to_host(self.library)).transpose()
    }

    /// Eager speculative verification for timing: complete device work without downloading logits.
    pub(super) fn bench_verify_device(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32])
        -> Result<()> {
        self.decode_step(sequences, tokens, None, true, None, None, true)?;
        self.synchronize()
    }

    pub fn production_replay_ready(&self) -> bool { self.graphs_ready.get() }

    /// [`Self::verify`] (`spec`: [`Self::verify_spec`]) leaving every row's
    /// logits on the device, with the decode graph's greedy selection of them.
    pub fn verify_device(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32], spec: bool)
        -> Result<Option<DeviceLogits>> {
        self.decode_step(sequences, tokens, None, spec, None, None, false)
    }

    /// Teacher-forced scoring may append image rows with decode geometry.
    /// Pure-text steps (`media.spans().is_empty()`) use the production decode path
    /// (including captured and bucketed `*_live` graphs when active); image-bearing
    /// steps stay eager so `inject_media` can overwrite image rows before layer 0.
    pub fn verify_media_device(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32],
        media: &cuteafd_engine::media::RequestMedia) -> Result<Option<DeviceLogits>> {
        ensure!(sequences.len() == 1, "media scoring needs one sequence");
        let has_media = !media.spans().is_empty();
        self.decode_step(sequences, tokens, None, false, None, has_media.then_some(media), has_media)
    }

    /// Time the production verify step at its exact live row count.
    pub fn verify_timing_device(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32],
        forced: Option<usize>) -> Result<(Option<DeviceLogits>, crate::shared::probe::verify_timing::Buckets)> {
        let spec = sequences.iter().any(|(_, rows)| *rows > 1);
        let rows = sequences.iter().map(|(_, rows)| rows).sum();
        let buckets = crate::shared::probe::verify_timing::checked_bucket(rows, forced, Ok)?;
        let logits = self.decode_step(sequences, tokens, None, spec, None, None, false)?;
        Ok((logits, buckets))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step(&self, sequences: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32],
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>, spec: bool,
        trace: Option<&std::path::Path>, media: Option<&cuteafd_engine::media::RequestMedia>, eager: bool) -> Result<Option<DeviceLogits>> {
        let _capture_watch = crate::shared::decode_graph::CaptureWatch::round();
        let rows: usize = sequences.iter().map(|(_, n)| n).sum();
        ensure!(rows > 0 && rows <= self.decode_rows && tokens.len() == rows,
            "decode step of {rows} rows (--decode-rows {})", self.decode_rows);
        check_decode_slots(sequences.iter().map(|(placement, _)| placement.slot))?;
        // Power-of-two strides and widths bound the graphs a growing batch captures.
        let live_tokens = sequences.iter().map(|(p, count)| p.len + count).max().unwrap_or(1);
        let allocated = |n, unit| crate::shared::context::decode_allocation_units(n, live_tokens, unit);
        let (page_stride, pool_stride) = decode_strides(
            allocated(sequences.iter().map(|(p, _)| p.pages.len()).max().unwrap_or(1), PAGE_ROWS),
            allocated(sequences.iter().map(|(p, _)| p.pool_pages.len()).max().unwrap_or(1), UNIT_ROWS),
            (self.pages, self.pool_pages), (self.table_pages, self.table_pool_pages));
        let mut tables = StepTables { decode: true, eager: eager || media.is_some() || trace.is_some() || on_layer.is_some(),
            page_stride, pool_stride, spec, ..Default::default() };
        for (placement, count) in sequences.iter() {
            // Over BMS pages a step's rows stay in the page its first row opens (RFC #402 C5): a
            // later page's row would restage a row of the open page before it seals.
            ensure!(self.bms.is_none() || (placement.slot >= 0 && *count <= cuteafd_core::max_verify_drafts(placement.len) + 1),
                "GLM Flash BMS decode of {count} rows at {} in KDA slot {} crosses a page end", placement.len, placement.slot);
            if placement.len == 0 {
                self.start(placement)?;
            }
            let first = tables.kv_slots.len() as i32;
            self.rows(placement, placement.len..placement.len + count, first, &mut tables)?;
            for _ in 0..*count {
                let mut pages = placement.pages.clone();
                pages.resize(page_stride, 0);
                tables.page_table.extend(pages);
                let mut pools = placement.pool_pages.clone();
                pools.resize(pool_stride, 0);
                tables.pool_table.extend(pools);
            }
        }
        tables.pool_width = tables.pool_width.next_power_of_two().min(pool_stride);
        // Over BMS pages every decode and verify row stages in its request's KDA slot; the caller
        // seals the pages its host commit completes ([`Self::seal_committed`]).
        if self.bms.is_some() { tables.bms_slots = tables.kda_slots.clone(); }
        if spec {
            // The commit that follows reads this step's records.
            self.records.recorded();
        }
        {
            use crate::shared::decode_graph::device::Cycle;
            let cycle = if spec { Cycle::Verify } else { Cycle::Decode };
            for rank in 0..self.ranks() { self.graphs_of(rank).borrow_mut().cache_cycle(cycle); }
        }
        if spec {
            ensure!(
                !self.static_partial.as_ref().is_some_and(|p| p.online.is_some()),
                "EXPERT_SWAP_BOUNDARY=on refuses speculative verify steps until Step 4 \
                 residency-independent combine preserves strict bitwise spec == decode invariance"
            );
            // The step records at its programs' capacity; the commit reads that many rows.
            self.replay_rows.set(replay_rows_of(decode_cap(rows)));
        }
        let online_step_epoch = self.begin_online_expert_step()?;
        let logits_res = self.decode_primitive(&tables, tokens, rows, on_layer, trace, media);
        if let Err(err) = self.end_online_expert_step(online_step_epoch) {
            if logits_res.is_ok() {
                return Err(err);
            }
        }
        let logits = logits_res?;
        for (placement, count) in sequences.iter_mut() {
            placement.len += *count;
            if !spec {
                placement.kda_len = placement.len;
            }
        }
        Ok(logits)
    }

    /// A sequence's pages as one table row of `columns` columns: positions past `max_context`
    /// are never stepped, so pages past the table's columns are never read.
    fn columns(&self, pages: &[i32], columns: usize) -> Vec<i32> {
        pages[..pages.len().min(columns)].to_vec()
    }

    /// Writes a step's tables into `w` (on the current device), and over BMS pages the writers'
    /// staging slots into the BMS step table beside them.
    fn put_tables(&self, w: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        match &self.bms {
            Some(bms) => {
                ensure!(tables.bms_slots.len() == tables.positions.len(),
                    "GLM Flash BMS step of {} rows with {} staging slots", tables.positions.len(), tables.bms_slots.len());
                ensure!(tables.decode != tables.bms_seals.is_some(), "GLM Flash BMS prefill tables without their seals");
                bms.put_slots(self.library, &tables.bms_slots, tables.decode, tables.positions.len())?;
            }
            None => ensure!(tables.bms_slots.is_empty() && tables.bms_seals.is_none(), "BMS tables without BMS pages"),
        }
        self.put(&w.positions, &tables.positions)?;
        self.put(&w.kv_slots, &tables.kv_slots)?;
        self.put(&w.kda_slots, &tables.kda_slots)?;
        self.put(&w.seq_first, &tables.seq_first)?;
        self.put(&w.pool_slots, &tables.pool_slots)?;
        self.put(&w.cache_lengths, &tables.cache_lengths)?;
        self.put(&w.page_table, &tables.page_table)?;
        self.put(&w.pool_table, &tables.pool_table)
    }

    /// Upload rank 1's tables after its prior consumers on the peer stream.
    fn peer_tables(&self, w1: &Workspace<'_>, tables: &StepTables) -> Result<()> {
        self.on(1, || self.put_tables(w1, tables))
    }

    /// Uploads a step's tables (one per prefill lane, or the decode step) to rank 0's and rank 1's
    /// workspaces with stream-ordered copies, and returns each lane's per-rank tables: identical
    /// under heads, each GPU's own under context ([`Self::rank_tables`]), with each prefill lane's
    /// gather and commit lists (the first lane gathers the history for every lane: later lanes'
    /// history is earlier lanes' rows, already in the same staging view). `units`: each lane's
    /// sequence units (empty for a decode step).
    fn step_tables(&self, lanes: &[(&Workspace<'_>, Option<&Workspace<'_>>, &StepTables)], units: &[Vec<u32>])
        -> Result<Vec<[StepTables; 2]>> {
        let mut out = Vec::new();
        let mut context_units = Vec::new();
        for (lane, (&(w, w1, tables), units)) in lanes.iter().zip(units).enumerate() {
            let mut ranked = if self.context.is_some() && w1.is_some() {
                if !tables.decode {
                    let start = tables.positions.first().map_or(0, |&p| p as usize);
                    let history = start;
                    let rows = tables.positions.len();
                    let unit = |rank| self.context_prefill_tables(rank, lane, history, start, rows, units);
                    context_units.push([unit(0)?, unit(1)?]);
                }
                [self.rank_tables(tables, 0)?, self.rank_tables(tables, 1)?]
            } else {
                [tables.clone(), tables.clone()]
            };
            for rank_tables in &mut ranked { rank_tables.lane = lane; }
            self.put_tables(w, &ranked[0])?;
            if let Some(w1) = w1 {
                self.peer_tables(w1, &ranked[1])?;
            }
            out.push(ranked);
        }
        if self.context.is_some() {
            *self.context_units.borrow_mut() = context_units;
        }
        Ok(out)
    }

    /// Rank 1's workspaces (the decode one, or `lanes` prefill lanes: a serial prefill runs in the
    /// first), created on first use; None without a head split.
    fn peer_workspaces(&self, decode: bool, lanes: Option<usize>) -> Result<Option<PeerWorkspaces<'_, 'a>>> {
        if self.peer.is_none() {
            return Ok(None);
        }
        Ok(Some(match lanes {
            None if decode => PeerWorkspaces::One(self.decode_workspace_of(1)?),
            lanes => PeerWorkspaces::Lanes(self.prefill_slots_of(1, lanes.unwrap_or(1))?),
        }))
    }

    fn precise_attention(&self, layer: &GlmfLayer<'_>) -> bool {
        self.kda_fp32_partials && layer.attention_share.split() &&
            layer.attention == GlmNextAttention::Kda && layer.has("w_in_fp8")
    }

    fn output_shard_attention(&self, layer: &GlmfLayer<'_>) -> bool {
        self.kda_output_shard && layer.attention_share.split() &&
            layer.attention == GlmNextAttention::Kda && layer.has("w_in_fp8")
    }

    /// Where a slot of the exchange between the cards holds a split core's partials: behind the ordinary ones.
    fn core_receive_offset(&self) -> Result<usize> {
        Ok(usize::try_from(glmf_graphs::peer_slot_bytes(self.prefill_rows.max(self.decode_rows) as u64, self.cfg.hidden as u64,
            glmf_graphs::peer_value_bytes(self.kda_fp32_partials, false)))?)
    }

    fn full_kda_norm(&self, w: &Workspace<'_>) -> *mut c_void {
        w.scratch.buffer.ptr.wrapping_byte_add(w.scratch.buffer.bytes - w.rows * self.cfg.hidden * 4)
    }

    /// Share the missing heads only for each rank's output token rows, project
    /// those rows with the full K reduction, then share the finished rows.
    /// Separate slots keep norm inputs live through both joins. Each token is
    /// projected once and each output is rounded once.
    fn complete_output_shard(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>,
        output_slot: usize, t: usize, cap: &str) -> Result<*mut c_void> {
        let exchange = self.exchange()?;
        let h = self.cfg.hidden;
        let (first, owned) = output_rows(t, rank);
        let sent_first = if rank == 0 { owned } else { 0 };
        let heads_slot = norm_slot(self.prefill_waves, output_slot);
        self.exchange_push(exchange, "main", rank, heads_slot, w.delta.buffer.ptr.wrapping_byte_add(sent_first * h * 2),
            (t - owned) * h * 2)?;
        self.exchange_wait(exchange, "main", rank, heads_slot)?;
        let peer_norm = exchange.recv(rank, heads_slot)?;
        let norm = w.delta.buffer.ptr.wrapping_byte_add(first * h * 2);
        let (a, b) = if rank == 0 { (norm, peer_norm) } else { (peer_norm, norm) };
        let full = self.full_kda_norm(w);
        let expanded = if self.kda_prefill_expanded && !is_decode(cap) {
            if layer.kda_channel { "_expanded_channel" } else { "_expanded" }
        } else { "" };
        if owned != 0 {
            self.run_on(rank, true, "join_heads", &[("a", a), ("b", b), ("out", full)],
                &[Scalar::I32(owned as i32)])?;
            // Select the projection route from the global batch width, so a
            // 64-row verification split into 32 + 32 retains the full-head TMA math.
            self.run_on(rank, true, &format!("kda_output_rows{expanded}_{cap}"),
                &[("x", full), ("w_fp8", layer.ptr("w_o_fp8")?),
                ("w_kscale", layer.ptr("w_o_kscale")?), ("out", w.delta.buffer.ptr),
                ("scratch", w.scratch.buffer.ptr)],
                &[Scalar::I32(owned as i32), Scalar::I32(t as i32)])?;
        }
        // Zero-owned ranks still publish: both peers advance each slot's sequence.
        self.exchange_push(exchange, "main", rank, output_slot, w.delta.buffer.ptr, owned * h * 2)?;
        self.exchange_wait(exchange, "main", rank, output_slot)?;
        let peer_output = exchange.recv(rank, output_slot)?;
        let (a, b) = if rank == 0 { (w.delta.buffer.ptr, peer_output) } else { (peer_output, w.delta.buffer.ptr) };
        self.run_on(rank, true, "join_rows",
            &[("a", a), ("b", b), ("out", w.sum_ptr()?)],
            &[Scalar::I32(t.div_ceil(2) as i32), Scalar::I32((t / 2) as i32)])?;
        w.sum_ptr()
    }

    /// Rank 0's attention partial out, rank 1's in, their sum into `sum`.
    /// Without a head split, returns `delta` itself.
    fn meet_attention(&self, w: &Workspace<'_>, slot: usize, t: usize, layer: &GlmfLayer<'_>, cap: &str) -> Result<*mut c_void> {
        let Some(exchange) = &self.exchange else { return Ok(w.delta.buffer.ptr) };
        if let Some(out) = self.core_attention_meet(0, w, layer, slot, t)? { return Ok(out); }
        let (h, precise) = (self.cfg.hidden, self.precise_attention(layer));
        if self.output_shard_attention(layer) {
            return self.complete_output_shard(0, w, layer, slot, t, cap);
        } else if precise {
            // Both FP32 copies overlap. Sum in rank order on both GPUs and
            // round once, preserving the unsplit projection's output precision.
            self.exchange_push(exchange, "main", 0, slot, w.delta.buffer.ptr, t * h * 4)?;
            self.exchange_wait(exchange, "main", 0, slot)?;
            self.run_on(0, true, "add_fp32",
                &[("a", w.delta.buffer.ptr), ("b", exchange.recv(0, slot)?),
                ("out", w.sum_ptr()?)], &[Scalar::I32(t as i32)])?;
        } else {
            self.exchange_push(exchange, "main", 0, slot, w.delta.buffer.ptr, t * h * 2)?;
            self.exchange_wait(exchange, "main", 0, slot)?;
            exchange.add(0, w.delta.buffer.ptr, exchange.recv(0, slot)?, w.sum_ptr()?, t * h)?;
        }
        w.sum_ptr()
    }

    /// Rank 0's side of layer `index`'s FFN exchange (lane `lane`): its FFN output in `delta`
    /// (its dense partial, or the routed + shared-half sum) out unless this is the last of
    /// `layers` (rank 1 stops there), rank 1's dense partial or shared-expert half in, their
    /// sum into `sum`. Without a head split, `delta` itself.
    fn meet_ffn(&self, w: &Workspace<'_>, index: usize, lane: usize, layers: usize, t: usize) -> Result<*mut c_void> {
        let Some(exchange) = &self.exchange else { return Ok(w.delta.buffer.ptr) };
        let (h, slot) = (self.cfg.hidden, slot(index, true, lane));
        if index + 1 < layers {
            self.exchange_push(exchange, "main", 0, slot, w.delta.buffer.ptr, t * h * 2)?;
        }
        self.exchange_wait(exchange, "main", 0, slot)?;
        exchange.add(0, w.delta.buffer.ptr, exchange.recv(0, slot)?, w.sum_ptr()?, t * h)?;
        w.sum_ptr()
    }

    /// Rank 1's FFN output buffer of `layer`: its dense partial (`delta`; zero rows when rank
    /// 0 runs the MLP whole) or shared-expert half (`shared`).
    fn peer_ffn_out(&self, index: usize, w1: &Workspace<'_>, layer: &GlmfLayer<'_>) -> Result<*mut c_void> {
        if self.tp2_layer(index) { return Ok(w1.delta.buffer.ptr); }
        match (layer.dense, layer.has("w_gate_up_fp8") || core::native_ffn(layer)) {
            (true, true) => Ok(w1.delta.buffer.ptr),
            (true, false) => w1.zero_ptr(),
            (false, _) => Ok(w1.shared.buffer.ptr),
        }
    }

    /// Rank 1's attention half of unit (`index`, `lane`): (layer 0: rank 0's streams in and the
    /// attention-site collapse), its heads' attention, the attention all-reduce (rank 0's
    /// operand order) and the FFN-site collapse, then its dense partial or shared-expert half,
    /// pushed to rank 0.
    fn peer_attention(&self, index: usize, lane: usize, w1: &Workspace<'_>, t: usize, cap: &str, tables: &StepTables)
        -> Result<()> {
        let (peer, exchange) = (self.peer()?, self.exchange()?);
        let layer = &peer.layers[index];
        let (h, rows) = (self.cfg.hidden, Scalar::I32(t as i32));
        if index == 0 {
            self.record_direct(1, w1.streams[0].buffer.ptr, false);
            exchange.wait(1, DIRECT)?;
            self.pre_on(1, w1, &w1.streams[0], layer, rows)?;
        }
        self.attention(1, w1, index, layer, rows, cap, tables, None)?;
        let attended = slot(index, false, lane);
        let precise = self.precise_attention(layer);
        let sum = if let Some(out) = self.core_attention_meet(1, w1, layer, attended, t)? { out }
        else if self.output_shard_attention(layer) {
            self.complete_output_shard(1, w1, layer, attended, t, cap)?
        } else {
            self.exchange_push(exchange, "main", 1, attended, w1.delta.buffer.ptr, t * h * if precise { 4 } else { 2 })?;
            self.exchange_wait(exchange, "main", 1, attended)?;
            if precise {
                self.run_on(1, true, "add_fp32",
                    &[("a", exchange.recv(1, attended)?), ("b", w1.delta.buffer.ptr),
                    ("out", w1.sum_ptr()?)], &[rows])?;
            } else {
                exchange.add(1, exchange.recv(1, attended)?, w1.delta.buffer.ptr, w1.sum_ptr()?, t * h)?;
            }
            w1.sum_ptr()?
        };
        self.post_pre_on(1, w1, sum, 0, layer, "ffn", "post_norm", rows, cap)?;
        let out = self.peer_ffn_out(index, w1, layer)?;
        // A dense MLP rank 0 runs whole leaves rank 1's zero rows as its partial.
        match (layer.dense, layer.has("w_gate_up_fp8") || core::native_ffn(layer)) {
            (true, false) => {}
            (true, true) => self.ffn_on(1, w1, layer, self.cfg.dense_intermediate, cap, out, rows)?,
            (false, _) if !self.tp2_layer(index) =>
                self.ffn_on(1, w1, layer, self.cfg.moe_intermediate, cap, out, rows)?,
            (false, _) => {},
        }
        if self.tp2_layer(index) || self.unit_prefill.get() { return Ok(()) }
        self.exchange_push(exchange, "main", 1, slot(index, true, lane), out, t * h * 2)
    }

    /// Rank 1's FFN exchange of unit (`index`, `lane`): rank 0's dense partial or routed +
    /// shared sum in, summed with its own half in rank 0's operand order, then the next
    /// layer's attention-site collapse (nothing after the last layer).
    fn peer_post(&self, index: usize, lane: usize, w1: &Workspace<'_>, t: usize, cap: &str) -> Result<()> {
        let (peer, exchange) = (self.peer()?, self.exchange()?);
        let Some(next) = peer.layers.get(index + 1) else { return Ok(()) };
        let ffn = slot(index, true, lane);
        self.exchange_wait(exchange, "main", 1, ffn)?;
        exchange.add(1, exchange.recv(1, ffn)?, self.peer_ffn_out(index, w1, &peer.layers[index])?, w1.sum_ptr()?,
            t * self.cfg.hidden)?;
        self.post_pre_on(1, w1, w1.sum_ptr()?, 1, next, "attn", "input_norm", Scalar::I32(t as i32), cap)
    }

    fn decode_primitive(&self, tables: &StepTables, tokens: &[u32], logit_rows: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        trace: Option<&std::path::Path>, media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<Option<DeviceLogits>> {
        crate::shared::experts::rtx::pair::submit_recoverable(
            || self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(),
            |scope| {
                self.begin_graph_cycle()?;
                let result = self.decode_primitive_inner(scope, tables, tokens, logit_rows, on_layer, trace, media)?;
                // Every rank's launches are queued now: this completed step is the
                // measurement boundary for a capture queued inside it.
                self.observe_graphs_completed()?;
                Ok(result)
            })
    }

    fn decode_primitive_inner(&self, scope: &crate::shared::experts::rtx::pair::SubmissionScope<'_>,
        tables: &StepTables, tokens: &[u32], logit_rows: usize,
        mut on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        trace: Option<&std::path::Path>, media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<Option<DeviceLogits>> {
        let (h, t) = (self.cfg.hidden, tables.kv_slots.len());
        ensure!(tables.decode, "decode primitive received prefill tables");
        let decode_workspace = self.decode_workspace_of(0)?;
        let w = decode_workspace.as_ref().context("decode workspace")?;
        ensure!(t > 0 && t <= w.rows && logit_rows <= t, "step exceeds the workspace");
        self.context_unit.set(0);
        self.context_reuse.set(false);
        self.prepare_route_checks(&[t])?;
        let peer_workspaces = self.peer_workspaces(true, None)?;
        let w1 = peer_workspaces.as_ref().map(|p| p.get(0)).transpose()?;
        let row = h * 2;
        ensure!(tokens.len() == t, "{} tokens for a {t}-row step", tokens.len());
        let graphed = !self.tp2.as_ref().is_some_and(|t| t.checking.get()) && self.graphs_ready.get() && tables.decode && !tables.eager && on_layer.is_none()
            && media.is_none_or(|m| m.spans().is_empty());
        let bucketed = graphed && self.decode_buckets_active() && self.layer_execution.is_none();
        let bucket = if bucketed { zero_waste_row_bucket(t, w.rows) } else { t };
        let padded_tables = if bucketed && bucket > t { Some(tables.padded_to(bucket)?) } else { None };
        let step_tables = padded_tables.as_ref().unwrap_or(tables);
        let ranked = self.step_tables(&[(w, w1, step_tables)], &[placement_units(step_tables)])?;
        let [tables, tables1] = &ranked[0];
        if bucketed {
            let header = DecodeStepHeader::new(t, bucket, tables.spec)?;
            let header0 = w.step_header.as_ref().context("rank 0 decode step header")?;
            self.put(header0, header.as_bytes())?;
            if let Some(w1) = w1 {
                let header1 = w1.step_header.as_ref().context("rank 1 decode step header")?;
                self.on(1, || self.put(header1, header.as_bytes()))?;
            }
        }
        self.load_streams(w, tokens, graphed)?;
        self.inject_media(w, tables, media)?;
        if media.is_some_and(|m| !m.spans().is_empty()) { self.put(&w.ids, tokens)?; }
        let rows = Scalar::I32(t as i32);
        if self.layer_execution.is_some() {
            ensure!(trace.is_none() && tables.segments.is_empty(),
                "per-layer decode needs unpacked rows without tracing");
            return self.layer_step(scope, w, w1.context("per-layer peer workspace")?,
                tables, tables1, t, logit_rows, on_layer);
        }
        if graphed {
            let result = self.decode_graphed_local(w, w1, tables, tables1, t, bucket, bucketed, logit_rows);
            self.finish_route_checks()?;
            return result;
        }
        let cap = decode_cap(t);
        let layers = &self.weights.layers;
        let spans = tables.spans();
        ensure!(tables.segments.is_empty(), "decode cannot contain packed prefill segments");
        if let Some(w1) = w1 {
            // The streams to the second GPU, which runs a unit ahead of the host's rank-0
            // work (all its inputs are pushes from rank 0).
            self.exchange_direct(w.streams[0].buffer.ptr, w1.streams[0].buffer.ptr, t * HC * row)?;
            self.peer_attention(0, 0, w1, t, cap, tables1)?;
        }
        let mut cur = 0usize;
        for span in &spans {
            self.pre_at(0, w, &w.streams[cur], &layers[0], span.first, span.rows())?;
        }
        for (index, layer) in layers.iter().enumerate() {
            if let Some(dir) = trace {
                let dir = dir.join(format!("layer{index:02}"));
                std::fs::create_dir_all(&dir)?;
                for (name, buffer, bytes) in [("attention_input.bin", &w.x, t * h * 2),
                    ("attention_post.bin", &w.post, t * HC * 4), ("attention_comb.bin", &w.comb, t * HC * HC * 4)] {
                    std::fs::write(dir.join(name), self.download(buffer, bytes)?)?;
                }
            }
            self.attention(0, w, index, layer, rows, cap, tables,
                trace.map(|dir| dir.join(format!("layer{index:02}"))).as_deref())?;
            if let Some(dir) = trace {
                let dir = dir.join(format!("layer{index:02}"));
                let dtype = if self.precise_attention(layer) { "float32" } else { "bfloat16" };
                std::fs::write(dir.join("attention.bin"), self.download(&w.delta,
                    t * h * if dtype == "float32" { 4 } else { 2 })?)?;
                std::fs::write(dir.join("attention_meta.json"), serde_json::to_vec(&serde_json::json!({
                    "rows": t, "hidden": h, "dtype": dtype,
                    "kind": if self.output_shard_attention(layer) { "normalized_heads" } else { "projection" } }))?)?;
                if layer.attention == GlmNextAttention::Kda {
                    let d = self.caches.kda_heads * self.cfg.kda_head_dim;
                    // The in-projection's output width (q|k|v, f_a, g_a, b), whatever its weight format.
                    let p = 3 * d + 2 * self.cfg.kda_head_dim + self.caches.kda_heads;
                    // Decode KDA AOT layout: BF16 in-projection, f|gate,
                    // convolved q|k|v, recurrent output and gated-norm output;
                    // each region is 1024-byte aligned in the pinned manifest.
                    let bytes: usize = [t * p * 2, t * 4 * d, t * 6 * d, t * 2 * d, t * 2 * d]
                        .iter().map(|n| n.next_multiple_of(1024)).sum();
                    std::fs::write(dir.join("kda_scratch.bin"), self.download(&w.scratch, bytes)?)?;
                    std::fs::write(dir.join("kda_meta.json"), serde_json::to_vec(&serde_json::json!({
                        "rows": t, "width": d, "in_width": p, "alignment": 1024 }))?)?;
                }
            }
            // Attention back into the streams (a head split: the two partials' sum), then the
            // FFN site's collapse + norm.
            let attended = self.meet_attention(w, slot(index, false, 0), t, layer, cap)?;
            for span in &spans {
                self.post_pre_at(0, w, attended, cur, layer, "ffn", "post_norm", span.first, span.rows(), cap)?;
            }
            cur ^= 1;
            if let Some(w1) = w1.filter(|_| !self.tp2_layer(index)) {
                // Rank 1: this layer's FFN exchange, then the next layer's attention.
                self.peer_post(index, 0, w1, t, cap)?;
                if index + 1 < layers.len() {
                    self.peer_attention(index + 1, 0, w1, t, cap, tables1)?;
                }
            }
            if let Some(dir) = trace {
                std::fs::write(dir.join(format!("layer{index:02}/ffn_input.bin")), self.download(&w.x, t * h * 2)?)?;
            }
            if layer.dense {
                self.ffn(w, layer, self.cfg.dense_intermediate, cap, w.delta.buffer.ptr, rows)?;
            } else {
                self.moe(w, index, layer, t, rows, cap, tables.decode, &spans, w1)?;
            }
            if self.tp2_layer(index) {
                self.tp2_publish(index, 0, t, w1)?;
                if let Some(w1) = w1 {
                    self.peer_post(index, 0, w1, t, cap)?;
                    if index + 1 < layers.len() { self.peer_attention(index + 1, 0, w1, t, cap, tables1)?; }
                }
            }
            let out = self.meet_ffn(w, index, 0, layers.len(), t)?;
            match layers.get(index + 1) {
                Some(next) => {
                    for span in &spans {
                        self.post_pre_at(0, w, out, cur, next, "attn", "input_norm", span.first, span.rows(), cap)?;
                    }
                    cur ^= 1;
                }
                None => {
                    for span in &spans {
                        self.mhc_post_at(w, out, cur, span)?;
                    }
                    cur ^= 1;
                }
            }
            if let Some(drafter) = &self.drafter {
                if tables.segments.is_empty() {
                    let n = t.min(crate::shared::speculation::dflash::TAP_ROWS);
                    let first = usize::try_from(tables.positions[t - n])?;
                    let end = tables.draft_ends.first().copied().unwrap_or(first + n);
                    if drafter.retain_context_chunk(first..first + n, end) {
                        drafter.tap_streams(index, w.streams[cur].buffer.ptr, HC, t - n, n)?;
                    }
                } else {
                    // Each packed sequence's last rows, as its own pass taps them, at its tap rows.
                    for (i, s) in tables.segments.iter().enumerate().filter(|(_, s)| s.tap_rows > 0) {
                        let first = usize::try_from(tables.positions[s.end_row() - s.tap_rows])?;
                        let end = tables.draft_ends.get(i).copied().unwrap_or(first + s.tap_rows);
                        if drafter.retain_context_chunk(first..first + s.tap_rows, end) {
                            drafter.tap_streams_at(index, w.streams[cur].buffer.ptr, HC, s.end_row() - s.tap_rows,
                                s.tap_rows, s.tap_offset)?;
                        }
                    }
                }
            }
            if let Some(on_layer) = on_layer.as_mut() {
                on_layer(index, &self.download(&w.streams[cur], t * HC * row)?)?;
            }
            crate::shared::console::layer_mark(index);
        }
        if let Some(w1) = w1 { self.replicate_terminal(w, w1, cur, t)?; }
        self.finish_route_checks()?;
        if layers.len() < self.cfg.layers {
            self.synchronize()?;
            return Ok(None);
        }
        let timer = std::time::Instant::now();
        self.run("head", &[("streams", w.streams[cur].buffer.ptr), ("weight", self.weights.norm.buffer.ptr),
            ("out", w.x.buffer.ptr)], &[rows])?;
        self.logits(w, t, logit_rows)?;
        self.profile.borrow_mut()[2] += timer.elapsed().as_secs_f64();
        Ok(Some(self.device_logits(w, logit_rows, false)))
    }

    /// The last layer's mHC post of `span`'s rows: the FFN output `x` back into streams `cur`, into
    /// the other stream buffer.
    fn mhc_post_at(&self, w: &Workspace<'_>, x: *mut c_void, cur: usize, span: &Span) -> Result<()> {
        let (h, first) = (self.cfg.hidden, span.first);
        ensure!(first == 0 || self.peer.is_none(), "per-sequence rows run on one GPU");
        self.run("mhc_post", &[("x", x.wrapping_byte_add(first * h * 2)),
            ("residual", row_at(&w.streams[cur], first, HC * h * 2)), ("prev_post", row_at(&w.post, first, HC * 4)),
            ("prev_comb", row_at(&w.comb, first, HC * HC * 4)),
            ("out", row_at(&w.streams[cur ^ 1], first, HC * h * 2))], &[span.rows()])
    }

    /// The vocabulary projection of the last `logit_rows` normalized rows into
    /// `w.logits` through the one resident head: BF16 (the shared target-head route: tensor
    /// cores at every row count, or `--target-head exact`'s pedantic GEMM), the FP8 head
    /// (--fp8-head) in 16-row spans for every row count, or the packed head's exact GEMV
    /// (--fp8-head packed) in the workspace's head workspace, which no cuBLAS route then uses.
    fn logits(&self, w: &Workspace<'_>, t: usize, logit_rows: usize) -> Result<()> {
        ensure!(logit_rows <= t && t <= w.rows, "head input exceeds admitted rows");
        ensure!(logit_rows <= units::logits_capacity(w.logits.buffer.bytes, self.cfg.vocab_size)?,
            "head logits exceed admitted storage");
        let h = self.cfg.hidden;
        // SAFETY: rows t - logit_rows.. of the normalized rows lie inside `w.x`.
        let x = unsafe { w.x.buffer.ptr.cast::<u8>().add((t - logit_rows) * h * 2) }.cast::<c_void>();
        match &self.weights.head {
            GlmfHead::K6(weights) => {
                let head = self.core_head.as_ref().context("Flash K6 head runtime not bound")?;
                let input = cuteafd_ffi::CuteafdDeviceBuffer { ptr: x, bytes: logit_rows*h*2, ..w.x.buffer };
                head.launch(weights, input, w.logits.buffer, logit_rows, self.stream)
            },
            GlmfHead::Fp8 { .. } | GlmfHead::BlockFp8 { .. } => self.timed("glmf_head_fp8", || {
                // SAFETY: `x` holds `logit_rows` normalized rows and `w.logits` their
                // FP32 logits (the workspace's logit capacity); the engine stream orders them.
                unsafe { self.weights.head.launch_fp8(self.programs, x, w.logits.buffer.ptr.cast(), logit_rows, h,
                    self.cfg.vocab_size, self.stream) }
            }),
            GlmfHead::Packed { .. } => self.timed("glmf_head_packed", || {
                // SAFETY: `x` holds `logit_rows` normalized rows, `w.logits` their FP32 logits and the
                // lead workspace's head workspace the GEMV's scratch (checked at pack time and by the
                // native launch); the engine stream orders them.
                unsafe { self.weights.head.launch_packed(self.library, x, w.logits.buffer.ptr.cast(), logit_rows,
                    false, Some(w.head_workspace.buffer), self.stream) }
            }),
            // SAFETY: the head's input and operands are live buffers of these shapes.
            GlmfHead::Bf16(head) => unsafe {
                crate::shared::target_head::launch(self.target_head, w.head.as_ref().context("LM head")?, x,
                    head.buffer.ptr.cast_const(), w.logits.buffer.ptr.cast(), logit_rows, self.stream)
            },
        }
    }

    /// The target head as the DFlash drafter borrows it (the same resident copy).
    pub fn draft_head(&self) -> TargetHead<'_> {
        match &self.weights.head {
            GlmfHead::K6(weights) => match &self.draft_core_head {
                Some(head) => head.target(weights),
                None => TargetHead::Launch(Box::new(|_, _, _, _| anyhow::bail!("K6 draft head runtime not bound"))),
            },
            GlmfHead::Bf16(head) => TargetHead::Bf16(head),
            fp8 @ (GlmfHead::Fp8 { .. } | GlmfHead::BlockFp8 { .. }) => TargetHead::Launch(Box::new(move |x, logits, rows, stream| {
                // SAFETY: the drafter passes its live normalized rows and logits
                // workspace for `rows` rows, on the stream it launches the head on.
                unsafe { fp8.launch_fp8(self.programs, x, logits, rows, self.cfg.hidden, self.cfg.vocab_size, stream) }
            })),
            // Drafts read the coarse plane (as V4.1's dSpark drafter does) in the scratch the drafter
            // bound ([`GlmfHead::bind_draft`]); the target verifies every proposal exactly.
            packed @ GlmfHead::Packed { .. } => TargetHead::Launch(Box::new(move |x, logits, rows, stream| {
                // SAFETY: the drafter passes its live normalized rows and logits workspace for `rows`
                // rows, on the stream it launches the head on; the bound scratch lives with the head.
                unsafe { packed.launch_packed(self.library, x, logits, rows, true, None, stream) }
            })),
        }
    }

    /// Launches `segment` through a graph captured the first time `key` is seen.
    fn replay(&self, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.replay_on(0, key, segment)
    }

    /// [`Self::replay`] on rank `rank`'s stream (its own graphs): a hit launches the captured
    /// segment, a miss captures it (or runs it eagerly where capture is unavailable), and every
    /// failed capture cancels its ticket. A capture's cost is measured at the completed step
    /// boundary (`observe_graphs_completed`), never by a sync inside a segment.
    fn replay_on(&self, rank: usize, key: GraphKey, segment: impl Fn() -> Result<()>) -> Result<()> {
        self.require_live()?;
        let graphs = self.graphs_of(rank);
        let stream = self.stream_of(rank);
        let cached = graphs.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
        if let Some(raw) = cached {
            // SAFETY: the graph's pointers are persistent engine buffers of that rank.
            return self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, raw, stream, graphs.borrow().launch_tally()) });
        }
        let Some(mut ticket) = graphs.borrow_mut().cache_ticket(&key, false, None) else {
            return segment();
        };
        // No synchronization here: peer segments may not yet have been queued.
        // SAFETY: capture records launches on this rank's persistent stream.
        if let Err(error) = self.on(rank, || unsafe { crate::shared::decode_graph::begin_capture(&self.library, stream, &ticket) }) {
            if graphs.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "graph capture unavailable; running eagerly");
            }
            return segment();
        }
        let captured = segment();
        let exec = self.on(rank, || unsafe { crate::shared::decode_graph::end_capture(&self.library, stream, &mut ticket) });
        if let Err(error) = captured {
            graphs.borrow_mut().cache_ticket_failed(ticket, exec.as_ref().err().unwrap_or(&error));
            if let Ok((raw, _, _, _, _)) = exec {
                // SAFETY: the capture failed; this executable owns no live launch.
                let _ = self.on(rank, || unsafe { self.library.cuda_graph_exec_destroy(raw) });
            }
            return Err(error);
        }
        let (raw, nodes, width, spans_devices, inspection_error) = match exec {
            Ok(info) => info,
            Err(error) => {
                if graphs.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "graph instantiation unavailable; running eagerly");
                }
                return segment();
            }
        };
        if let Some(error) = inspection_error {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(site = "glm5_flash.decode_local", %error,
                "graph topology unknown; retaining executable without chain reuse"));
        }
        let device = if rank == 1 { self.peer()?.device } else { self.device };
        // SAFETY: persistent engine storage outlives the executable, which teardown drains first.
        let graph = unsafe { GraphOwner::new(self.library, device, raw, ())? };
        crate::shared::decode_graph::census::capture_key("glm5_flash", "decode",
            graphs.as_ptr() as usize, rank as i32, Some(0), &key, graph.raw);
        // Own the executable and ticket before launch: a launch error is drained by the
        // submission guard before either its pointers or owner can retire.
        graphs.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
        let bank = graphs.borrow();
        let graph = bank.get(&key).context("inserted graph")?;
        self.on(rank, || unsafe { crate::shared::decode_graph::launch(&self.library, graph.raw, stream, bank.launch_tally()) })?;
        Ok(())
    }

    fn graphs_of(&self, rank: usize) -> &RefCell<GraphBank<GraphKey, GraphExec<'a>>> {
        match (rank, &self.peer) {
            (1, Some(peer)) => &peer.graphs,
            _ => &self.graphs,
        }
    }

    /// Decode graph cache occupancy; physical bytes belong to the shared device cache.
    pub fn graph_stats(&self) -> GraphCounts {
        (0..self.ranks()).fold(GraphCounts::default(), |total, rank| {
            let graphs = self.graphs_of(rank).borrow();
            GraphCounts { held: total.held + graphs.len(),
                shapes: total.shapes + graphs.count(|key| key.segment == 0) }
        })
    }

    /// Attention-site collapse and input norm of `layer` from `streams`.
    fn pre(&self, w: &Workspace<'_>, streams: &Dev<'_>, layer: &GlmfLayer<'_>, rows: Scalar) -> Result<()> {
        self.pre_on(0, w, streams, layer, rows)
    }

    /// [`Self::pre`] on rank `rank`.
    fn pre_on(&self, rank: usize, w: &Workspace<'_>, streams: &Dev<'_>, layer: &GlmfLayer<'_>, rows: Scalar)
        -> Result<()> {
        self.pre_at(rank, w, streams, layer, 0, rows)
    }

    /// [`Self::pre_on`] over the `rows` rows from row `first` (one packed sequence's), the
    /// program's scratch from its start as for any other call.
    fn pre_at(&self, rank: usize, w: &Workspace<'_>, streams: &Dev<'_>, layer: &GlmfLayer<'_>, first: usize,
        rows: Scalar) -> Result<()> {
        let h = self.cfg.hidden;
        self.run_on(rank, false, "mhc_pre", &[("residual", row_at(streams, first, HC * h * 2)),
            ("fn", layer.ptr("attn.fn")?), ("scale", layer.ptr("attn.scale")?), ("base", layer.ptr("attn.base")?),
            ("norm", layer.ptr("input_norm")?), ("post", row_at(&w.post, first, HC * 4)),
            ("comb", row_at(&w.comb, first, HC * HC * 4)), ("y", row_at(&w.x, first, h * 2)),
            ("scratch", w.scratch.buffer.ptr)], &[rows])
    }

    /// On rank `rank`: the sublayer output `x` (`delta`, or a head split's `sum`) back into
    /// streams `cur` (into the other buffer), then the `site` collapse of `layer` normalized
    /// by its `norm`.
    #[allow(clippy::too_many_arguments)]
    fn post_pre_on(&self, rank: usize, w: &Workspace<'_>, x: *mut c_void, cur: usize, layer: &GlmfLayer<'_>,
        site: &str, norm: &str, rows: Scalar, cap: &str) -> Result<()> {
        self.post_pre_at(rank, w, x, cur, layer, site, norm, 0, rows, cap)
    }

    /// [`Self::post_pre_on`] over the `rows` rows from row `first` (one packed sequence's, on one
    /// GPU: `x` holds BF16 rows), the program's scratch from its start as for any other call.
    #[allow(clippy::too_many_arguments)]
    fn post_pre_at(&self, rank: usize, w: &Workspace<'_>, x: *mut c_void, cur: usize, layer: &GlmfLayer<'_>,
        site: &str, norm: &str, first: usize, rows: Scalar, cap: &str) -> Result<()> {
        let h = self.cfg.hidden;
        ensure!(first == 0 || self.peer.is_none(), "per-sequence rows run on one GPU");
        self.run_on(rank, false, &format!("mhc_post_pre_{cap}"), &[("x", x.wrapping_byte_add(first * h * 2)),
            ("residual", row_at(&w.streams[cur], first, HC * h * 2)), ("prev_post", row_at(&w.post, first, HC * 4)),
            ("prev_comb", row_at(&w.comb, first, HC * HC * 4)), ("fn", layer.ptr(&format!("{site}.fn"))?),
            ("scale", layer.ptr(&format!("{site}.scale"))?), ("base", layer.ptr(&format!("{site}.base"))?),
            ("norm", layer.ptr(norm)?), ("residual_out", row_at(&w.streams[cur ^ 1], first, HC * h * 2)),
            ("post", row_at(&w.post, first, HC * 4)), ("comb", row_at(&w.comb, first, HC * HC * 4)),
            ("y", row_at(&w.x, first, h * 2)), ("scratch", w.scratch.buffer.ptr)], &[rows])
    }

    /// Layer `index`'s attention on rank `rank` into `delta` (a head split: that rank's heads,
    /// a partial o_proj sum).
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar, cap: &str,
        tables: &StepTables, trace: Option<&std::path::Path>) -> Result<()> {
        ensure!(layer.attention_share.present(), "attention layer {index} is not resident on rank {rank}");
        match layer.attention {
            // The chunked recurrence above 64 rows holds one sequence: a packed prefill runs the
            // layer once per sequence, over its rows (one span: the whole step).
            GlmNextAttention::Kda => tables.spans().iter().try_for_each(|span| {
                ensure!(span.first == 0 || (rank == 0 && self.peer.is_none()), "per-sequence rows run on one GPU");
                self.kda_on(rank, w, index, layer, if tables.segments.is_empty() { rows } else { span.rows() },
                    span.first, cap, tables.spec)
            }),
            GlmNextAttention::Mla => self.mla_on(rank, w, index, layer, rows, cap, tables, trace),
        }
    }

    /// Layer `index`'s KDA on rank `rank` (a head split: its heads and their state), over the
    /// `rows` rows from row `first` (one packed sequence's: its `seq_first` entries are 0).
    #[allow(clippy::too_many_arguments)]
    fn kda_on(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar, first: usize,
        cap: &str, spec: bool) -> Result<()> {
        let ordinal = self.kda_ordinal[index].context("KDA layer without a state pool")?;
        let at = |pool: cuteafd_ffi::CuteafdDeviceBuffer, per: usize| -> *mut c_void {
            // SAFETY: ordinal < KDA layers, so the layer's region lies inside the pool.
            unsafe { pool.ptr.cast::<u8>().add(ordinal * per) }.cast()
        };
        let caches = self.caches_of(rank);
        let d = caches.kda_heads * self.cfg.kda_head_dim;
        let conv_state = at(caches.kda_conv.buffer, self.slots * 3 * 3 * d * 2);
        let state = at(caches.kda_state.buffer, self.slots * d * self.cfg.kda_head_dim * self.kda_state.bytes());
        // Records of the step's programs' rows, layer by layer (an `_m64` step's 64-row records, a wide
        // step's 128-row ones), as the commit that follows reads them.
        let replay = at(caches.kda_replay, replay_bytes(caches.kda_heads, 3 * d, replay_rows_of(cap)));
        let decode = is_decode(cap);
        // Row `first`'s input, state slot, sequence start and output. The output rows are FP32 only
        // for a head split's FP32 partials (`kda_w8_f32`); packed rows run on one GPU, in BF16.
        let h = self.cfg.hidden;
        let out_bytes = if self.precise_attention(layer) { 4 } else { 2 };
        let rows_at = [row_at(&w.x, first, h * 2), row_at(&w.kda_slots, first, 4), row_at(&w.seq_first, first, 4),
            w.delta.buffer.ptr.wrapping_byte_add(first * h * out_bytes)];
        if core::stage_attention(layer) {
            ensure!(self.kda_state == KdaState::F32, "native Flash K6 requires the F32 KDA stage package");
            return self.core_kda(rank, w, layer, rows, first, cap, spec, [conv_state, state, replay]);
        }
        if layer.has("w_in_fp8") {
            return self.kda_w8(rank, w, layer, rows, rows_at, cap, spec, [conv_state, state, replay]);
        }
        let [x, slots, seq_first, out] = rows_at;
        let mut pointers = vec![("x", x), ("w_in", layer.ptr("w_in")?)];
        // Decode programs read per-row scales [N, K/128]; prefill ones K-block major.
        let (in_scale, o_scale) = if decode { ("w_in_scale", "w_o_scale") } else { ("w_in_kscale", "w_o_kscale") };
        pointers.extend([("w_in_fp8", layer.ptr_or("w_in_fp8", "w_in")?), (in_scale, layer.ptr_or(in_scale, "w_in")?)]);
        pointers.extend([("w_fg", layer.ptr("w_fg")?), ("conv_w", layer.ptr("conv_w")?), ("a_log", layer.ptr("a_log")?),
            ("dt_bias", layer.ptr("dt_bias")?), ("o_norm", layer.ptr("o_norm")?), ("w_o", layer.ptr("w_o")?)]);
        pointers.extend([("w_o_fp8", layer.ptr_or("w_o_fp8", "w_o")?), (o_scale, layer.ptr_or(o_scale, "w_o")?)]);
        pointers.extend([("conv_state", conv_state), ("state", state), ("slots", slots), ("seq_first", seq_first),
            ("out", out)]);
        let mut scalars = self.fp8_scalars(rows, cap, layer.has(if decode { "w_in_fp8" } else { "w_in_kscale" }));
        if !decode && layer.has("w_in_kscale") {
            // Prefill fp8_rows bits: 1 the in-projection, 2 o_proj.
            scalars[1] = Scalar::I32(self.fp8_prefill.kda_bits);
        }
        if decode {
            pointers.push(("replay", replay));
            scalars.push(Scalar::I32(i32::from(spec)));
        } else {
            ensure!(!spec, "speculative steps are decode-shaped");
        }
        pointers.push(("scratch", w.scratch.buffer.ptr));
        self.run_on(rank, layer.attention_share.split(), &self.kda_state.program(cap), &pointers, &scalars)
    }

    /// KDA over the layer's only (FP8, per-row x 128-K, K-major scales) in/out
    /// projections: `kda_w8_{cap}`. Decode rows up to `FP8_DECODE_ROWS` (the program's canonical
    /// GEMV capacity, full and half heads alike) run the FP8 GEMV, wider verify steps W8A16;
    /// prefill runs W8A8 on the `--fp8-prefill kda-*` bits, else W8A16. `rows_at`: the
    /// rows' input, state slots, sequence starts and output.
    #[allow(clippy::too_many_arguments)]
    fn kda_w8(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, rows: Scalar,
        [x, slots, seq_first, out]: [*mut c_void; 4], cap: &str, spec: bool,
        [conv_state, state, replay]: [*mut c_void; 3]) -> Result<()> {
        let decode = is_decode(cap);
        let mut pointers = vec![("x", x), ("w_in_fp8", layer.ptr("w_in_fp8")?),
            ("w_in_kscale", layer.ptr("w_in_kscale")?), ("w_fg", layer.ptr("w_fg")?), ("conv_w", layer.ptr("conv_w")?),
            ("a_log", layer.ptr("a_log")?), ("dt_bias", layer.ptr("dt_bias")?), ("o_norm", layer.ptr("o_norm")?),
            ("w_o_fp8", layer.ptr("w_o_fp8")?), ("w_o_kscale", layer.ptr("w_o_kscale")?), ("conv_state", conv_state),
            ("state", state), ("slots", slots), ("seq_first", seq_first), ("out", out)];
        let mut scalars = vec![rows, Scalar::I32(if decode { fp8_decode_rows(cap) } else { self.fp8_prefill.kda_bits })];
        if decode {
            pointers.push(("replay", replay));
            scalars.push(Scalar::I32(i32::from(spec)));
        } else {
            ensure!(!spec, "speculative steps are decode-shaped");
        }
        pointers.push(("scratch", w.scratch.buffer.ptr));
        let dtype = if self.output_shard_attention(layer) { "_norm" }
            else if self.precise_attention(layer) { "_f32" } else { "" };
        let expanded = if self.kda_prefill_expanded && !is_decode(cap) {
            if layer.kda_channel && !self.precise_attention(layer) { "_expanded_channel" } else { "_expanded" }
        } else { "" };
        let name = if self.kda_state == KdaState::F32 { format!("kda_w8{dtype}{expanded}_{cap}") }
            else { self.kda_state.w8_program(cap) };
        self.run_on(rank, layer.attention_share.split(), &name, &pointers, &scalars)
    }

    /// `[rows, fp8]`: the decode programs' `fp8_rows` (`fp8_decode_rows(cap)` when the layer has
    /// the FP8 copy, else 0), or the prefill programs' `fp8` switch (1: rows
    /// past the skinny GEMV run the block-FP8 GEMMs).
    fn fp8_scalars(&self, rows: Scalar, cap: &str, fp8: bool) -> Vec<Scalar> {
        let decode = is_decode(cap);
        vec![rows, Scalar::I32(match (fp8, decode) {
            (false, _) => 0,
            (true, true) => fp8_decode_rows(cap),
            (true, false) => 1,
        })]
    }

    /// SwiGLU MLP (dense layer or shared expert) of intermediate `inter` into `out`.
    fn ffn(&self, w: &Workspace<'_>, layer: &GlmfLayer<'_>, inter: usize, cap: &str, out: *mut c_void, rows: Scalar)
        -> Result<()> {
        self.ffn_on(0, w, layer, inter, cap, out, rows)
    }

    /// [`Self::ffn`] on rank `rank`: a head-split layer runs its half of the intermediate (a
    /// partial sum); a ModelOpt NVFP4 dense MLP runs whole on rank 0.
    #[allow(clippy::too_many_arguments)]
    fn ffn_on(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, inter: usize, cap: &str, out: *mut c_void,
        rows: Scalar) -> Result<()> {
        if core::native_ffn(layer) { return self.core_ffn(rank, w, layer, cap, out, rows); }
        if layer.has("nvfp4_w1") {
            ensure!(rank == 0, "NVFP4 dense MLPs run on rank 0");
            ensure!(self.active_live_rows(rank).is_null(),
                "bucketed decode capture requires a *_live NVFP4 dense MLP");
            let dense = self.dense_nvfp4.as_ref().context("an NVFP4 dense layer needs the fp8-glmfdense-nvfp4 package")?;
            let Scalar::I32(rows) = rows else { anyhow::bail!("row count scalar") };
            let pointers = [w.x.buffer.ptr, dense.ids.buffer.ptr, dense.weights.buffer.ptr, layer.ptr("nvfp4_w1")?,
                layer.ptr("nvfp4_s1")?, layer.ptr("nvfp4_w3")?, layer.ptr("nvfp4_s3")?, layer.ptr("nvfp4_w2")?,
                layer.ptr("nvfp4_s2")?, out, dense.scratch.buffer.ptr];
            // SAFETY: the input rows, the layer's NVFP4 operands, the constant ids/weights
            // (the expert rows: the widest prefill lane or decode step), the output and the
            // scratch are live device buffers used on the engine stream.
            return self.timed("ffn (NVFP4 dense)", || unsafe {
                dense.module.launch(&pointers, usize::try_from(rows)?, self.stream)
            });
        }
        let decode = is_decode(cap);
        let pointers = [("x", w.x.buffer.ptr), ("w_gate_up_fp8", layer.ptr("w_gate_up_fp8")?),
            ("w_gate_up_scale", layer.ptr("w_gate_up_scale")?), ("w_down_fp8", layer.ptr("w_down_fp8")?),
            ("w_down_scale", layer.ptr("w_down_scale")?), ("out", out), ("scratch", w.scratch.buffer.ptr)];
        // FP8-only weights: decode rows up to `fp8_rows` on the GEMV; prefill W8A8 or W8A16.
        let inter = inter / if layer.split { 2 } else { 1 };
        self.run_on(rank, layer.split, &format!("ffn_i{inter}_{cap}"), &pointers,
            &self.fp8_scalars(rows, cap, decode || self.fp8_prefill.ffn))
    }

    /// The rows and tables the DSA indexer, top-k and selection run over: each packed sequence's
    /// (its rows, and its page tables at their offsets in `w`'s table row), or the whole step's.
    fn index_parts(&self, w: &Workspace<'_>, tables: &StepTables) -> Vec<IndexPart> {
        if tables.segments.is_empty() {
            return vec![IndexPart { first: 0, rows: tables.positions.len(), long: tables.long,
                page_table: w.page_table.buffer.ptr, pool: None }];
        }
        tables.segments.iter().map(|s| IndexPart { first: s.first, rows: s.rows, long: s.long,
            page_table: row_at(&w.page_table, s.page_offset, 4),
            pool: Some((row_at(&w.pool_table, s.pool_offset, 4), s.pool_columns)) }).collect()
    }

    /// Layer `index`'s MLA on rank `rank` (a head split: the replicated latent record and DSA
    /// indexer, its heads' queries, sparse MLA, W_UV and a partial o_proj). Under context
    /// attention, the token-split decode exchange or the gathered prefill (`engine/context.rs`).
    #[allow(clippy::too_many_arguments)]
    fn mla_on(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar, cap: &str,
        tables: &StepTables, trace: Option<&std::path::Path>) -> Result<()> {
        if self.context.is_some() && self.layer_execution.as_ref().is_none_or(|execution|
            execution.plan.mode(index).is_ok_and(|mode| mode == cuteafd_loader_placement::placement::LayerMode::ContextSplit)) {
            if tables.decode {
                return self.context_decode_attention(rank, w, index, layer, rows, cap, tables);
            }
            let unit = self.context_units.borrow().get(self.context_unit.get()).context("context prefill unit")?[rank];
            return self.context_prefill_attention(rank, w, index, layer, rows, cap, tables, tables.lane, unit);
        }
        let caches = self.caches_of(rank);
        let cache = caches.kv[index].as_ref().context("MLA layer without a record pool")?.buffer;
        let pools = caches.index[index].as_ref().context("MLA layer without an index cache")?.pools.buffer;
        self.mla_over(rank, w, index, layer, rows, cap, tables, cache, pools, caches.pool_logical.buffer.ptr, trace)
    }

    /// The MLA producer on `rank`: each row's latent record at its slot of layer `index`'s record
    /// pool (a negative slot skips the row) and this rank's heads' absorbed query into `w.query`.
    #[allow(clippy::too_many_arguments)]
    fn mla_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar, cap: &str,
        decode: bool) -> Result<()> {
        let cache = self.caches_of(rank).kv[index].as_ref().context("MLA layer without a record pool")?.buffer;
        self.mla_producer_into(rank, w, index, layer, rows, cap, decode, cache)
    }

    /// Layer `index`'s latent records and absorbed query; over BMS pages the fused writer also
    /// stages each row's latent ([`Self::bms_writer`]).
    #[allow(clippy::too_many_arguments)]
    fn mla_producer_into(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar, cap: &str,
        decode: bool, cache: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<()> {
        let cache = cache.ptr;
        if core::stage_attention(layer) {
            return self.core_mla_producer(rank, w, index, layer, rows, cap, cache, decode);
        }
        // FP8-only weights: decode rows up to `fp8_rows` on the GEMV; prefill W8A8 or W8A16.
        let fp8 = decode || self.fp8_prefill.mla;
        let mut pointers = vec![("x", w.x.buffer.ptr), ("kv_slots", w.kv_slots.buffer.ptr),
            ("w_qkv_a_fp8", layer.ptr("w_qkv_a_fp8")?), ("w_qkv_a_scale", layer.ptr("w_qkv_a_scale")?),
            ("q_a_norm", layer.ptr("q_a_norm")?), ("kv_a_norm", layer.ptr("kv_a_norm")?),
            ("w_q_b_fp8", layer.ptr("w_q_b_fp8")?), ("w_q_b_scale", layer.ptr("w_q_b_scale")?)];
        pointers.extend([("w_uk", layer.ptr("w_uk")?), ("kv_cache", cache), ("query", w.query.buffer.ptr),
            ("q_resid", w.q_resid.buffer.ptr), ("scratch", w.scratch.buffer.ptr)]);
        let mut scalars = self.fp8_scalars(rows, cap, fp8);
        self.bms_writer(index, decode, &mut pointers, &mut scalars)?;
        self.run_on(rank, layer.attention_share.split(), &format!("mla_producer_{cap}"), &pointers, &scalars)
    }

    /// Append a BMS launch's writer operands for model layer `index`
    /// ([`super::bms::GlmfBms::writer`]): its staging, staging slots and launch rows after the K1
    /// pointers (`run_on` and `core_stage` add a live twin's `live_rows_ptr` after them), its two
    /// strides after the K1 scalars. Nothing without BMS pages.
    pub(super) fn bms_writer(&self, index: usize, decode: bool, pointers: &mut Vec<(&str, *mut c_void)>,
        scalars: &mut Vec<Scalar>) -> Result<()> {
        let Some(bms) = &self.bms else { return Ok(()) };
        let (operands, strides) = bms.writer(index, !decode)?;
        pointers.extend(operands);
        scalars.extend(strides);
        Ok(())
    }

    /// Model layer `index`'s BMS prefill seals of the unit `tables` runs, `before` its attention
    /// or after it; nothing without BMS pages or in a decode step.
    fn seal_bms(&self, index: usize, tables: &StepTables, before: bool) -> Result<()> {
        match (&self.bms, &tables.bms_seals) {
            (Some(bms), Some(seals)) => bms.seal_prefill(index, seals, before),
            (Some(_), None) => { ensure!(tables.decode, "GLM Flash BMS prefill without its seals"); Ok(()) }
            (None, _) => Ok(()),
        }
    }

    /// One sequence part's DSA index producer on `rank` (per-token keys, or the compact cache's
    /// pooled keys and tails): the index query and head weights, and every completed pool's key at
    /// its pool slot of `pools` (a negative slot skips it).
    #[allow(clippy::too_many_arguments)]
    fn index_producer_part(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar,
        cap: &str, tables: &StepTables, first: usize, pools: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<()> {
        let pools = pools.ptr;
        let caches = self.caches_of(rank);
        let index_cache = caches.index[index].as_ref().context("MLA layer without an index cache")?;
        let t = tables.positions.len();
        let (h, q) = (self.cfg.hidden, self.cfg.q_lora_rank);
        let (x, q_resid) = (row_at(&w.x, first, h * 2), row_at(&w.q_resid, first, q * 2));
        let (q_fp8, head_weights) = (row_at(&w.q_fp8, first, INDEX_HEADS * 128), row_at(&w.head_weights, first,
            INDEX_HEADS * 4));
        let (pool_slots, positions) = (row_at(&w.pool_slots, first, 8), row_at(&w.positions, first, 8));
        match (&index_cache.keys, &caches.index_tails) {
            (Some(keys), _) => self.run_on(rank, false, &format!("index_producer_{cap}"), &[("x", x),
                ("q_resid", q_resid), ("slots", row_at(&w.kv_slots, first, 8)), ("pool_slots", pool_slots),
                ("w_iq", layer.ptr("w_iq")?), ("w_ik", layer.ptr("w_ik")?), ("k_norm_w", layer.ptr("k_norm_w")?),
                ("k_norm_b", layer.ptr("k_norm_b")?), ("ape", layer.ptr("ape")?), ("token_keys", keys.buffer.ptr),
                ("index_cache", pools), ("q_fp8", q_fp8), ("head_weights", head_weights),
                ("scratch", w.scratch.buffer.ptr)], &[rows]),
            (None, Some((tails, records))) => {
                // This MLA layer's tails `[slots, TAIL_BYTES]` and speculative key | gate record.
                let ordinal = caches.mla_ordinal[index].context("MLA layer without an ordinal")?;
                let recorded = replay_rows_of(cap);
                ensure!(!tables.spec || t <= recorded, "a speculative step of {t} rows exceeds the replay record");
                let layout = tail_layout(caches.mla_ordinal.iter().flatten().count(), self.slots);
                let (tails, record) = (layout.layer(tails.buffer, ordinal)?.ptr,
                    layout.record(records.buffer, ordinal, recorded)?.ptr);
                self.run_on(rank, false, &format!("index_producer_c_{cap}"), &[("x", x), ("q_resid", q_resid),
                    ("pool_slots", pool_slots), ("positions", positions),
                    ("kda_slots", row_at(&w.kda_slots, first, 4)), ("seq_first", row_at(&w.seq_first, first, 4)),
                    ("w_iq", layer.ptr("w_iq")?), ("w_ik", layer.ptr("w_ik")?), ("k_norm_w", layer.ptr("k_norm_w")?),
                    ("k_norm_b", layer.ptr("k_norm_b")?), ("ape", layer.ptr("ape")?), ("tails", tails),
                    ("replay", record), ("index_cache", pools), ("q_fp8", q_fp8),
                    ("head_weights", head_weights), ("scratch", w.scratch.buffer.ptr)],
                    &[rows, Scalar::I32(i32::from(tables.spec))])
            }
            (None, None) => anyhow::bail!("MLA layer {index} has neither token keys nor index tails"),
        }
    }

    /// The whole step's DSA index producer on `rank` into its own pool keys (context decode).
    fn index_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar,
        cap: &str, tables: &StepTables) -> Result<()> {
        let pools = self.caches_of(rank).index[index].as_ref().context("MLA layer without an index cache")?.pools.buffer;
        self.index_producer_part(rank, w, index, layer, rows, cap, tables, 0, pools)
    }

    /// W_UV + o_proj of this rank's heads over `w.latent` into `delta` (a partial under a split).
    fn mla_output(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, cap: &str, rows: Scalar, decode: bool)
        -> Result<()> {
        if core::stage_attention(layer) {
            return self.core_mla_output(rank, w, layer, rows, cap);
        }
        let fp8 = decode || self.fp8_prefill.mla;
        let pointers = [("attn", w.latent.buffer.ptr), ("w_uv", layer.ptr("w_uv")?),
            ("w_o_fp8", layer.ptr("w_o_fp8")?), ("w_o_scale", layer.ptr("w_o_scale")?),
            ("out", w.delta.buffer.ptr), ("scratch", w.scratch.buffer.ptr)];
        self.run_on(rank, layer.attention_share.split(), &format!("o_{cap}"), &pointers, &self.fp8_scalars(rows, cap, fp8))
    }

    /// The head split's MLA of layer `index` on `rank` over the record and pool-key buffers given
    /// (this rank's pools, or a context prefill's staging view through identity tables).
    #[allow(clippy::too_many_arguments)]
    fn mla_over(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, rows: Scalar, cap: &str,
        tables: &StepTables, cache: cuteafd_ffi::CuteafdDeviceBuffer, pool_buffer: cuteafd_ffi::CuteafdDeviceBuffer,
        pool_logical: *mut c_void, trace: Option<&std::path::Path>) -> Result<()> {
        let t = tables.positions.len();
        let trace = trace.filter(|_| rank == 0);
        let caches = self.caches_of(rank);
        let heads = self.cfg.heads / if layer.attention_share.split() { 2 } else { 1 };
        // These scratch layouts are diagnostic-only and match the pinned AOT
        // decode programs. Stop at the first MLA layer; later layers' inputs
        // already differ and cannot identify the original numerical cause.
        let trace = trace.filter(|_| tables.decode && index == 3);
        let mode = if tables.decode { "decode" } else { "prefill" };
        let decode = tables.decode;
        let split = layer.attention_share.split();
        self.mla_producer_into(rank, w, index, layer, rows, cap, decode, cache)?;
        let (cache, pool_cache) = (cache.ptr, pool_buffer.ptr);
        if let Some(dir) = trace {
            let qkv_width = self.cfg.q_lora_rank + self.cfg.kv_lora_rank;
            let q_width = heads * self.cfg.qk_nope_dim;
            let native = core::stage_attention(layer);
            if native {
                let slot = w.core.as_ref().context("native MLA trace without stage buffers")?;
                // q_a has been normalized into q_resid; its stage now contains q_b.
                for (name, buffer, bytes) in [
                    ("mla_q_b.bin", slot.stage("q")?, t * q_width * 2),
                    ("mla_kv_a.bin", slot.stage("k")?, t * self.cfg.kv_lora_rank * 2)] {
                    std::fs::write(dir.join(name), self.download_buffer(buffer, bytes)?)?;
                }
            } else {
                let bytes = (t * qkv_width * 2).next_multiple_of(1024)
                    + (t * q_width * 2).next_multiple_of(1024);
                std::fs::write(dir.join("mla_producer_scratch.bin"), self.download(&w.scratch, bytes)?)?;
            }
            for (name, buffer, bytes) in [
                ("mla_query.bin", &w.query, t * heads * self.cfg.kv_lora_rank * 2),
                ("mla_q_resid.bin", &w.q_resid, t * self.cfg.q_lora_rank * 2)] {
                std::fs::write(dir.join(name), self.download(buffer, bytes)?)?;
            }
            std::fs::write(dir.join("mla_meta.json"), serde_json::to_vec(&serde_json::json!({
                "rows": t, "qkv_width": qkv_width, "q_width": q_width, "alignment": 1024,
                "native_stages": native }))?)?;
        }
        // The DSA indexer, its pool top-k and the selection read one sequence's tables: a packed
        // prefill runs them once per sequence, over its rows and its tables (one part: the step).
        let pools = self.cfg.index_topk / KPOOL;
        ensure!(rank == 0 || tables.segments.is_empty(), "a packed prefill runs on one GPU");
        for part in self.index_parts(w, tables) {
            let (first, rows) = (part.first, if tables.segments.is_empty() { rows } else { Scalar::I32(part.rows as i32) });
            let (q_fp8, head_weights) = (row_at(&w.q_fp8, first, INDEX_HEADS * 128), row_at(&w.head_weights, first,
                INDEX_HEADS * 4));
            let positions = row_at(&w.positions, first, 8);
            self.index_producer_part(rank, w, index, layer, rows, cap, tables, first, pool_buffer)?;
            let pools_at = row_at(&w.pools, first, pools * 4);
            // A packed step is long when any of its sequences is: its short parts skip the top-k.
            if tables.long {
                if part.long {
                    self.run_on(rank, false, &format!("index_topk_{mode}_{cap}"), &[("q_fp8", q_fp8),
                        ("weights", head_weights), ("index_k_cache", pool_cache),
                        ("page_table", part.pool.map_or(w.pool_table.buffer.ptr, |(table, _)| table)),
                        ("cache_lengths", row_at(&w.cache_lengths, first, 4)), ("output_indices", pools_at),
                        ("scratch", w.topk_scratch.buffer.ptr)],
                        &[rows, part.pool.map_or(Scalar::I32(tables.pool_width.max(1) as i32),
                            |(_, width)| Scalar::I32(width.max(1) as i32)), Scalar::I32(tables.pool_stride as i32)])?;
                }
            }
            self.run_on(rank, false, "index_expand", &[("positions", positions), ("pools", pools_at),
                ("pool_logical", pool_logical), ("page_table", part.page_table),
                ("indices", row_at(&w.indices, first, SPARSE_TOPK * 4)), ("lengths", row_at(&w.lengths, first, 4))],
                &[rows, Scalar::I32(tables.page_stride as i32)])?;
        }
        if rank == 0 && tables.decode && self.context.is_none() {
            self.dump_selection(w, index, tables)?;
        }
        // BMS: the pages this prefill unit completes seal before the layer's attention (Flash's
        // MLA layers each own their latent: the layer is its bank's only reader).
        self.seal_bms(index, tables, true)?;
        if let Some(dir) = trace {
            for (name, buffer, bytes) in [("mla_indices.bin", &w.indices, t * SPARSE_TOPK * 4),
                ("mla_lengths.bin", &w.lengths, t * 4)] {
                std::fs::write(dir.join(name), self.download(buffer, bytes)?)?;
            }
            let kv = caches.kv[index].as_ref().context("MLA trace without a record pool")?;
            std::fs::write(dir.join("mla_kv.bin"), self.download(kv, kv.buffer.bytes)?)?;
        }
        // FP8: Q2P2 meets the BF16 tier and there is no separate lower tier for prefill. The
        // native kernel reads only FP8 records; each other record's prefill reader is its export.
        if !tables.decode && self.cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8 {
            let scale = (self.cfg.qk_nope_dim as f32).powf(-0.5);
            let stream = self.stream_of(rank);
            let launch = || self.on(rank, || {
                // SAFETY: query, record cache, indices, lengths and the latent output
                // are live buffers of the step's rows on this rank's stream.
                unsafe {
                    self.library.glm_mla_prefill(w.query.buffer.ptr, cache, w.indices.buffer.ptr, w.lengths.buffer.ptr,
                        w.latent.buffer.ptr, tables.positions.len(), heads, SPARSE_TOPK, self.cfg.record_bytes(),
                        scale * std::f32::consts::LOG2_E, cuteafd_ffi::MlaPrefillKernel::Fp8, stream)
                }
            });
            if rank == 0 { self.timed("glm_mla_prefill (native)", launch)? } else { launch()? }
        } else {
            let decode_scalars = [rows, Scalar::I32(self.attention_plan.rows() as i32)];
            let prefill_scalars = [rows];
            let scalars = if tables.decode { &decode_scalars[..] } else { &prefill_scalars[..] };
            self.run_on(rank, split, &format!("sparse_mla_{mode}_{cap}"), &[("q", w.query.buffer.ptr), ("kv_cache", cache),
                ("indices", w.indices.buffer.ptr), ("lengths", w.lengths.buffer.ptr), ("out", w.latent.buffer.ptr),
                ("scratch", w.scratch.buffer.ptr)], scalars)?;
        }
        // BMS: the call's final page seals once the layer's attention has read it open.
        self.seal_bms(index, tables, false)?;
        if let Some(dir) = trace {
            std::fs::write(dir.join("mla_latent.bin"), self.download(&w.latent,
                t * heads * self.cfg.kv_lora_rank * 2)?)?;
            std::fs::write(dir.join("mla_sparse_scratch.bin"), self.download(&w.scratch,
                self.scratch(&format!("sparse_mla_decode_{cap}"))?)?)?;
        }
        self.mla_output(rank, w, layer, cap, rows, decode)?;
        if let Some(dir) = trace {
            let values = if core::stage_attention(layer) {
                w.core.as_ref().context("native MLA trace without stage buffers")?.stage("values")?
            } else { w.scratch.buffer };
            std::fs::write(dir.join("mla_values.bin"), self.download_buffer(values,
                t * heads * self.cfg.v_head_dim * 2)?)?;
        }
        Ok(())
    }

    /// Router, shared expert and routed experts; leaves `bf16(routed + shared)` in `delta`.
    /// `spans`: the router scores' rows (each packed sequence's, or the whole step).
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, t: usize, rows: Scalar, cap: &str,
        decode: bool, spans: &[Span], prepared_peer: Option<&Workspace<'_>>) -> Result<()> {
        use crate::shared::probe::verify_timing::range;
        { let _range = range(Some(self.library), || "router".into()); self.moe_front(w, index, layer, t, rows, cap, spans)?; }
        let _range = range(Some(self.library), || "experts".into());
        self.moe_experts(w, index, layer, t, rows, cap, decode, prepared_peer)
    }

    /// Router logits, the sigmoid top-8, the shared expert (into `shared`)
    /// and, for wire-fed experts, the FP8 K32 wire rows. No host sync. The router scores, a skinny
    /// GEMV up to 160 rows, run over each of `spans` (each packed sequence's rows, or the whole
    /// step); the rest over every row.
    #[allow(clippy::too_many_arguments)]
    fn moe_front(&self, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, t: usize, rows: Scalar, _cap: &str,
        spans: &[Span]) -> Result<()> {
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let experts = self.routed_experts(index);
        ensure!(experts.is_some() || self.tp2_layer(index), "layer {index} has no expert home");
        for span in spans {
            let rows = if spans.len() == 1 && span.rows == t { rows } else { span.rows() };
            self.run("router_scores", &[("x", row_at(&w.x, span.first, h * 2)), ("w", layer.ptr("gate")?),
                ("logits", row_at(&w.router_logits, span.first, self.cfg.experts * 4))], &[rows])?;
        }
        let live_ptr = self.active_live_rows(0);
        self.timed("router_select", || {
            // SAFETY: logits, bias, route outputs and live_ptr (when non-null) are live buffers of `t` rows.
            unsafe {
                if live_ptr.is_null() {
                    self.library.router_select(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?, std::ptr::null(),
                        std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t, self.cfg.experts, topk,
                        self.cfg.routed_scale as f32, true, self.stream)
                } else {
                    self.library.router_select_live(w.router_logits.buffer.ptr, layer.ptr("gate.bias")?, std::ptr::null(),
                        std::ptr::null(), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr, t, self.cfg.experts, topk,
                        self.cfg.routed_scale as f32, true, live_ptr, self.stream)
                }
            }
        })?;
        if !matches!(experts, Some(Experts::Local(_))) && !self.spark_bf16 {
            let grid = self.quantize_grid.blocks(t, h);
            self.run("expert_input_quant", &[("source_ptr", w.x.buffer.ptr), ("values_ptr", w.wire.buffer.ptr),
                // SAFETY: the scale rows follow the payload inside each wire row.
                ("scale_rows_ptr", unsafe { w.wire.buffer.ptr.cast::<u8>().add(h) }.cast()),
                ("scale_mma_ptr", w.scratch.buffer.ptr)], &[rows, Scalar::I32(grid as i32)])?;
        }
        Ok(())
    }

    /// Per MoE layer, the weights a decode step reads after its routed
    /// experts are out, in read order: the next layer's attention site and
    /// attention (E4M3 copies where the decode programs read them), FFN site,
    /// router and shared expert; after the last layer the final norm and head.
    pub fn decode_read_order(&self) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        self.decode_read_order_on(0)
    }

    /// Rank 1's L2 prefetch (its shares of the next layer's weights) with `budget` bytes per
    /// layer, issued before each of its decode segments that waits on an expert exchange.
    pub fn attach_peer_l2(&mut self, budget: usize) -> Result<()> {
        let order = self.decode_read_order_on(1);
        let l2 = self.on(1, || crate::shared::l2_prefetch::L2Prefetch::new(self.library, budget, &order))?;
        self.peer.as_mut().context("no head-split peer")?.l2 = Some(l2);
        Ok(())
    }

    /// [`Self::decode_read_order`] of rank `rank`'s shares (rank 1 reads no head).
    fn decode_read_order_on(&self, rank: usize) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        let layers = match (rank, &self.peer) {
            (1, Some(peer)) => &peer.layers,
            _ => &self.weights.layers,
        };
        (0..layers.len()).map(|i| match layers.get(i + 1) {
            Some(next) => {
                let attention: &[&str] = match next.attention {
                    GlmNextAttention::Kda if next.has("w_in_fp8") => &["w_in_fp8", "w_in_kscale", "w_fg", "conv_w",
                        "a_log", "dt_bias", "o_norm", "w_o_fp8", "w_o_kscale"],
                    GlmNextAttention::Kda => &["w_in", "w_fg", "conv_w", "a_log", "dt_bias", "o_norm", "w_o"],
                    GlmNextAttention::Mla => &["w_qkv_a_fp8", "w_qkv_a_scale", "q_a_norm", "kv_a_norm", "w_q_b_fp8",
                        "w_q_b_scale", "w_iq", "w_ik", "k_norm_w", "k_norm_b", "ape", "w_uk", "w_uv", "w_o_fp8",
                        "w_o_scale"],
                };
                let names: Vec<&str> = ["attn.fn", "attn.scale", "attn.base", "input_norm"].iter().chain(attention)
                    .chain(&["ffn.fn", "ffn.scale", "ffn.base", "post_norm", "gate", "gate.bias", "w_gate_up_fp8",
                        "w_gate_up_scale", "w_down_fp8", "w_down_scale"])
                    .copied().collect();
                let mut ranges = crate::shared::l2_prefetch::operands(&names, |n| next.range(n));
                for weight in next.core.values() {
                    ranges.extend([weight.payload.buffer, weight.suh.buffer, weight.svh.buffer]
                        .map(|buffer| (buffer.ptr.cast_const(), buffer.bytes)));
                }
                if let Some(aux) = next.range("w_aux") { ranges.push(aux); }
                ranges
            }
            None if rank == 1 => Vec::new(),
            None => {
                std::iter::once(self.weights.norm.buffer).chain(self.weights.head.allocations())
                    .map(|a| (a.ptr.cast_const(), a.bytes)).collect()
            }
        }).collect()
    }

    /// After layer `index`'s shared expert is queued in a one-lane decode or
    /// verify step (`decode`): the L2 prefetch of what the step reads next;
    /// with no real exchange (`local`), only under CUTEAFD_EMULATE_EXCHANGE_US
    /// (benchmarks), with a Spark-like wait.
    fn exchange_window(&self, index: usize, decode: bool, local: bool) -> Result<()> {
        if !decode || !self.active_live_rows(0).is_null() {
            return Ok(());
        }
        let mark = if local { crate::shared::l2_prefetch::exchange_mark(self.library, self.stream)? } else { None };
        if local && mark.is_none() {
            return Ok(());
        }
        if let Some(l2) = &self.l2 {
            l2.issue(self.library, index, self.stream)?;
        }
        crate::shared::l2_prefetch::exchange_wait(self.library, mark)
    }

    /// The routed experts of layer `index` (the front ran); leaves
    /// `bf16(routed + shared)` in `delta`.
    /// The shared expert runs here, after the routes are on their way (on the
    /// Spark path while the ranks compute).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts(&self, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, t: usize, rows: Scalar, cap: &str,
        decode: bool, prepared_peer: Option<&Workspace<'_>>) -> Result<()> {
        if self.tp2_layer(index) { return self.tp2_pair(index, 0, w, prepared_peer, t, rows, cap, decode); }
        let experts = self.routed_experts(index).context("MoE layer without experts")?;
        let shared = || {
            self.ffn(w, layer, self.cfg.moe_intermediate, cap, w.shared.buffer.ptr, rows)?;
            self.exchange_window(index, decode, !matches!(experts, Experts::Spark { .. }))
        };
        let phase = if decode {
            cuteafd_ffi::expert_usage::UsagePhase::Decode
        } else {
            cuteafd_ffi::expert_usage::UsagePhase::Prefill
        };
        match experts {
            Experts::Skip => {
                self.ffn(w, layer, self.cfg.moe_intermediate, cap, w.delta.buffer.ptr, rows)?;
                return self.exchange_window(index, decode, true);
            }
            Experts::Local(local) => {
                shared()?;
                let resident = local.index_of(index)?;
                let fp8 = local.experts.borrow();
                ensure!(!fp8.wire_input(), "the coordinator FP8 package takes BF16 rows");
                // SAFETY: input rows, route ids, weights and the output are live
                // buffers of `t` rows on this engine's stream.
                unsafe {
                    fp8.run(resident, t, w.x.buffer.ptr, w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                        w.routed_ptr()?, self.stream)?;
                }
                if local.window.is_some() {
                    // Diagnostic paging may drop this layer before the stream drains.
                    // SAFETY: the engine owns this stream.
                    unsafe { self.library.cuda_stream_synchronize(self.stream)? };
                }
            }
            Experts::LocalNative(local) => {
                shared()?;
                let routes = Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
                return self.run_lane(0, local.experts.borrow_mut().as_mut(), &local.combine, index, w, routes, t,
                    w.delta.buffer.ptr, decode);
            }
            Experts::LocalExl3(local) => {
                shared()?;
                local.ensure(index, self.stream)?;
                let mut resident = local.resident.borrow_mut();
                let (_, experts) = resident.as_mut().context("EXL3 window")?;
                // SAFETY: wire rows, routes and the shared-expert rows are complete in
                // stream order; delta retains the reduction through its consumers.
                unsafe {
                    experts.run_into(phase, crate::shared::experts::exl3::local::LocalLayer::Backbone(index), t,
                        ExpertInput::Fp8K32(w.wire.buffer.ptr), w.route_ids.buffer.ptr, w.route_weights.buffer.ptr,
                        w.shared.buffer.ptr, w.delta.buffer.ptr, self.stream)?;
                }
                return Ok(());
            }
            Experts::Spark { transport, decode_handoff } => {
                if decode {
                    if let Some(partial) = &self.static_partial {
                        if let Some(&(bitset_off, skip_spark)) = partial.layers.get(&index) {
                            if skip_spark {
                                shared()?;
                                let routes = Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
                                return self.run_lane(0, partial.lane.experts.borrow_mut().as_mut(), &partial.lane.combine,
                                    index, w, routes, t, w.delta.buffer.ptr, true);
                            }
                            let mut transport = transport.borrow_mut();
                            let exchange = transport.exchange()?;
                            let mut shared_ffn = Some(|| self.ffn(w, layer, self.cfg.moe_intermediate, cap,
                                w.shared.buffer.ptr, rows));
                            for range in spark_handoff_chunks(true, t, *decode_handoff)? {
                                self.moe_static_partial_slice(w, partial, bitset_off, index,
                                    range.start, range.len(), exchange, &mut shared_ffn)?;
                            }
                            return Ok(());
                        }
                    }
                }
                // The compact reducer adds the shared expert plane to the rank partials.
                let mut transport = transport.borrow_mut();
                let exchange = transport.exchange()?;
                let mut shared = Some(shared);
                for range in spark_handoff_chunks(decode, t, *decode_handoff)? {
                    let run_shared = shared.take();
                    let wave = self.spark_send_slice(w, index, range.start, range.len(), decode, exchange, None, || {
                        if let Some(shared) = run_shared { shared()?; }
                        Ok(())
                    })?;
                    let _range = crate::shared::probe::verify_timing::range(Some(self.library), || "exchange wait".into());
                    self.spark_land_slice(w, range.start, range.len(), exchange, wave)?;
                }
                return Ok(());
            }
        }
        self.run("add", &[("a", w.routed_ptr()?), ("b", w.shared.buffer.ptr), ("out", w.delta.buffer.ptr)], &[rows])
    }

    /// Overlapped `#1520` Step 2b decode/verify execution for a partially-resident layer:
    /// 1. GPU `split_routes_by_bitset` splits `route_ids` into `rtx_ids` (`-1` for cold) + `cold_masks`.
    /// 2. `Waves::send_masked` dispatches cold routes to Sparks FIRST (zero host sync).
    /// 3. Concurrently on GPU 0: shared FFN + RTX hot-slot FITQ 2.0 GEMM + `FusedCombine` -> `hot_plus_shared` + L2 prefetch.
    /// 4. `Waves::land` + `Waves::reduce(slot, hot_plus_shared, delta, len, stream)`.
    #[allow(clippy::too_many_arguments)]
    fn moe_static_partial_slice(
        &self,
        w: &Workspace<'_>,
        partial: &StaticPartialCache<'a>,
        bitset_off: usize,
        index: usize,
        first: usize,
        len: usize,
        exchange: &mut crate::shared::spark_waves::Waves<'_>,
        shared_ffn: &mut Option<impl FnOnce() -> Result<()>>,
    ) -> Result<()> {
        use cuteafd_ffi::expert_usage::UsagePhase;
        ensure!(len <= partial.max_rows, "static partial decode slice {len} exceeds max_rows {}", partial.max_rows);
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let route_offset = first.checked_mul(topk * 4).context("static partial route offset overflow")?;
        let route_bytes = len.checked_mul(topk * 4).context("static partial route length overflow")?;
        let out_offset = first.checked_mul(h * 2).context("static partial output offset overflow")?;
        let out_bytes = len.checked_mul(h * 2).context("static partial output length overflow")?;
        let wire_row = if bf16 { h * 2 } else { h + h / 32 };
        let wire_offset = first.checked_mul(wire_row).context("static partial wire offset overflow")?;
        let wire_bytes = len.checked_mul(wire_row).context("static partial wire length overflow")?;

        let ids_slice = crate::shared::prefix::view(w.route_ids.buffer, route_offset, route_bytes)?;
        let weights_slice = crate::shared::prefix::view(w.route_weights.buffer, route_offset, route_bytes)?;
        let wire_slice = crate::shared::prefix::view(if bf16 { w.x.buffer } else { w.wire.buffer }, wire_offset, wire_bytes)?;
        let x_slice = crate::shared::prefix::view(w.x.buffer, out_offset, out_bytes)?;
        let shared_slice = crate::shared::prefix::view(w.shared.buffer, out_offset, out_bytes)?;
        let delta_slice = crate::shared::prefix::view(w.delta.buffer, out_offset, out_bytes)?;
        let rtx_ids_slice = crate::shared::prefix::view(partial.rtx_ids.buffer, 0, route_bytes)?;
        let cold_masks_slice = crate::shared::prefix::view(partial.cold_masks.buffer, 0, len * 4)?;
        let hot_shared_slice = crate::shared::prefix::view(partial.hot_plus_shared.buffer, 0, out_bytes)?;

        // SAFETY: all slices are live device buffers on `self.stream` for `len` rows.
        unsafe {
            self.library.split_routes_by_bitset(
                ids_slice.ptr,
                partial.bitset_ptr(bitset_off),
                rtx_ids_slice.ptr,
                cold_masks_slice.ptr,
                len,
                topk,
                self.cfg.experts,
                self.stream,
            )?;
        }
        if let Some(trace) = &partial.trace {
            let ev_start = trace.borrow().ev_start;
            // SAFETY: stream and event belong to this engine.
            unsafe { self.library.cuda_event_record(ev_start, self.stream)?; }
        }
        let wave = self.spark_send_masked_slice(
            index, first, len, ids_slice, weights_slice, wire_slice, cold_masks_slice, exchange,
            || {
                if let Some(run_shared) = shared_ffn.take() {
                    run_shared()?;
                }
                let mut rtx_experts = partial.lane.experts.borrow_mut();
                let input = tp2_input(rtx_experts.as_ref(), wire_slice.ptr, x_slice.ptr);
                let rtx_routes = Routes { ids: rtx_ids_slice.ptr, weights: weights_slice.ptr };
                // SAFETY: `rtx_ids_slice` has `-1` for all cold routes; `input` and `weights_slice`
                // are live in stream order on `self.stream`.
                unsafe {
                    rtx_experts.enqueue_phase(
                        UsagePhase::Decode,
                        index,
                        len,
                        input,
                        rtx_routes,
                        self.stream,
                        &mut || self.abort_tp2_or_terminate(),
                    )?;
                }
                if rtx_experts.partial() == PartialDtype::F32 {
                    // SAFETY: `rtx_experts.output()` holds FP32 hot sums; `shared_slice` holds BF16 shared output.
                    unsafe {
                        partial.lane.combine.partial_live(
                            rtx_experts.output().cast(),
                            shared_slice.ptr.cast(),
                            hot_shared_slice.ptr,
                            len,
                            h,
                            self.active_live_rows(0),
                            self.stream,
                        )?;
                    }
                } else {
                    self.run_on(
                        0,
                        false,
                        "add",
                        &[("a", rtx_experts.output()), ("b", shared_slice.ptr), ("out", hot_shared_slice.ptr)],
                        &[Scalar::I32(len as i32)],
                    )?;
                }
                if let Some(trace) = &partial.trace {
                    let ev_rtx = trace.borrow().ev_rtx;
                    // SAFETY: stream and event belong to this engine.
                    unsafe { self.library.cuda_event_record(ev_rtx, self.stream)?; }
                }
                self.exchange_window(index, true, false)
            },
        )?;
        let _range = crate::shared::probe::verify_timing::range(Some(self.library), || "exchange wait".into());
        let slot = wave.slot();
        exchange.land(wave, self.stream)?;
        // SAFETY: `hot_shared_slice` holds `bf16(rtx_hot + shared)` and `delta_slice` is the live
        // `[first..first+len, h]` output; Spark cold replies are ordered after `land`.
        unsafe {
            exchange.reduce(slot, hot_shared_slice.ptr.cast(), delta_slice.ptr.cast(), len, self.stream)?;
        }
        if let Some(trace) = &partial.trace {
            let (ev_start, ev_rtx, ev_done) = {
                let t = trace.borrow();
                (t.ev_start, t.ev_rtx, t.ev_done)
            };
            // SAFETY: stream and events belong to this engine; diagnostic path only (`CUTEAFD_EXPERT_STATIC_TRACE=1`).
            unsafe {
                self.library.cuda_event_record(ev_done, self.stream)?;
                self.library.cuda_stream_synchronize(self.stream)?;
            }
            let rtx_us = f64::from(unsafe { self.library.cuda_event_elapsed_ms(ev_start, ev_rtx)? }) * 1000.0;
            let wave_us = f64::from(unsafe { self.library.cuda_event_elapsed_ms(ev_start, ev_done)? }) * 1000.0;
            let mut ids_host = vec![0u8; route_bytes];
            let mut masks_host = vec![0u8; len * 4];
            self.library.copy_d2h_quiescent(&mut ids_host, ids_slice)?;
            self.library.copy_d2h_quiescent(&mut masks_host, cold_masks_slice)?;
            let mut hot_set = std::collections::BTreeSet::new();
            let mut cold_set = std::collections::BTreeSet::new();
            for row in 0..len {
                let mask = u32::from_le_bytes(masks_host[row * 4..row * 4 + 4].try_into().unwrap());
                for k in 0..topk {
                    let off = (row * topk + k) * 4;
                    let eid = u32::from_le_bytes(ids_host[off..off + 4].try_into().unwrap());
                    if ((mask >> k) & 1) != 0 {
                        cold_set.insert(eid);
                    } else {
                        hot_set.insert(eid);
                    }
                }
            }
            trace.borrow_mut().record(index, len, hot_set.len(), cold_set.len(), rtx_us, wave_us);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn spark_send_masked_slice(
        &self,
        index: usize,
        first: usize,
        t: usize,
        ids: cuteafd_ffi::CuteafdDeviceBuffer,
        weights: cuteafd_ffi::CuteafdDeviceBuffer,
        wire: cuteafd_ffi::CuteafdDeviceBuffer,
        masks: cuteafd_ffi::CuteafdDeviceBuffer,
        exchange: &mut crate::shared::spark_waves::Waves<'_>,
        during_wave: impl FnOnce() -> Result<()>,
    ) -> Result<crate::shared::spark_waves::WaveTicket> {
        let kind = ExpertV2SourceKind::Decode;
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let wire_row = if bf16 { h * 2 } else { h + h / 32 };
        let layout = crate::shared::experts::staging::RouteStaging::with_masks(t, topk, wire_row)?;
        ensure!(exchange.ranks() <= MAX_RANKS, "{} Spark ranks exceed the reduction planes", exchange.ranks());
        let combined_reply = crate::shared::spark_waves::single_reply_eligible(t, kind);
        let payload = exchange.compact_payload(t);
        let build: crate::shared::spark_waves::BuildRequest = Box::new(move |routes, wire| {
            spark_request_bytes(h, topk, index, first, t, routes, wire, kind, bf16)
        });
        // SAFETY: ids, weights, wire and masks hold this layer's `first..first + t` rows in
        // stream order; `send_masked` stages them before later stream work.
        let ticket = unsafe {
            exchange.send_masked(t, payload, layout, [ids, weights, wire], masks, self.stream, combined_reply, build)?
        };
        during_wave()?;
        Ok(ticket)
    }

    /// Layer `index`'s wave on the link's exchange: routes and wire rows copy
    /// into the wave slot's pinned staging on the stream (FP8 prefill rows stay
    /// in the lane's `wire` plane and are sent from there), then the shared
    /// expert (`shared`) queues behind them and runs while the worker posts
    /// and the ranks compute. This thread never waits for the GPU. Complete
    /// with [`Self::spark_land`].
    fn spark_send(&self, w: &Workspace<'_>, index: usize, t: usize, decode: bool,
        exchange: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>, shared: impl FnOnce() -> Result<()>)
        -> Result<crate::shared::spark_waves::WaveTicket> {
        self.spark_send_slice(w, index, 0, t, decode, exchange, origins, shared)
    }

    fn spark_send_slice(&self, w: &Workspace<'_>, index: usize, first: usize, t: usize, decode: bool,
        exchange: &mut crate::shared::spark_waves::Waves<'_>, origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>, shared: impl FnOnce() -> Result<()>)
        -> Result<crate::shared::spark_waves::WaveTicket> {
        let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        let (h, topk, bf16) = (self.cfg.hidden, self.cfg.topk, self.spark_bf16);
        let wire_row = if bf16 { h * 2 } else { h + h / 32 };
        let layout = crate::shared::experts::staging::RouteStaging::new(t, topk, wire_row)?;
        ensure!(exchange.ranks() <= MAX_RANKS, "{} Spark ranks exceed the reduction planes", exchange.ranks());
        let audit = self.split_audit && !decode && t >= 256;
        let combined_reply = origins.as_ref().map_or_else(|| crate::shared::spark_waves::single_reply_eligible(t, kind),
            crate::shared::prefill_pipeline::ReplyOrigins::combined_reply_eligible);
        let route_offset = first.checked_mul(topk * 4).context("GLM Flash route slice offset overflow")?;
        let route_bytes = t.checked_mul(topk * 4).context("GLM Flash route slice length overflow")?;
        let wire_offset = first.checked_mul(wire_row).context("GLM Flash wire slice offset overflow")?;
        let wire_bytes = t.checked_mul(wire_row).context("GLM Flash wire slice length overflow")?;
        let ids = crate::shared::prefix::view(w.route_ids.buffer, route_offset, route_bytes)?;
        let weights = crate::shared::prefix::view(w.route_weights.buffer, route_offset, route_bytes)?;
        let wire = crate::shared::prefix::view(if bf16 { w.x.buffer } else { w.wire.buffer }, wire_offset, wire_bytes)?;
        let payload = exchange.compact_payload(t);
        let build: crate::shared::spark_waves::BuildRequest = Box::new(move |routes, wire| {
            let mut request = spark_request_bytes(h, topk, index, first, t, routes, wire, kind, bf16)?;
            if let Some(origins) = origins { origins.apply(&mut request)?; }
            if audit {
                let counts = audit_route_counts(&request.routes);
                tracing::info!(layer = index, rows = t, distinct = counts.len(),
                    max_routes = counts.values().max().copied().unwrap_or(0),
                    histogram = %serde_json::to_string(&counts)?, "GLM Flash split audit routes");
            }
            Ok(request)
        });
        // SAFETY: ids, weights and wire rows hold this layer's `first..first + t` rows in
        // stream order; the copies read them before later stream work. A prefill lane's FP8
        // rows go out from its request plane (`Workspace::request`).
        let ticket = unsafe {
            match &w.request {
                Some(plane) if !decode && !bf16 => {
                    ensure!(first == 0, "a GLM Flash prefill wave starts at its lane's first row");
                    exchange.send_from(t, payload, layout, [ids, weights], plane, self.stream, combined_reply, build)?
                }
                _ => exchange.send(t, payload, layout, [ids, weights, wire], self.stream, combined_reply, build)?,
            }
        };
        shared()?;
        Ok(ticket)
    }

    /// The land half of [`Self::spark_send`]: the stream waits for the wave's
    /// planes and sums them with the shared expert into `delta`.
    fn spark_land(&self, w: &Workspace<'_>, t: usize, exchange: &mut crate::shared::spark_waves::Waves<'_>,
        wave: crate::shared::spark_waves::WaveTicket) -> Result<()> {
        self.spark_land_slice(w, 0, t, exchange, wave)
    }

    fn spark_land_slice(&self, w: &Workspace<'_>, first: usize, t: usize, exchange: &mut crate::shared::spark_waves::Waves<'_>,
        wave: crate::shared::spark_waves::WaveTicket) -> Result<()> {
        let slot = wave.slot();
        exchange.land(wave, self.stream)?;
        let row_bytes = self.cfg.hidden * 2;
        let offset = first.checked_mul(row_bytes).context("GLM Flash output slice offset overflow")?;
        let bytes = t.checked_mul(row_bytes).context("GLM Flash output slice length overflow")?;
        let shared = crate::shared::prefix::view(w.shared.buffer, offset, bytes)?;
        let delta = crate::shared::prefix::view(w.delta.buffer, offset, bytes)?;
        // SAFETY: the shared-expert plane and `delta` are live `[first..first+t, h]` BF16
        // slices; the slot's planes are ordered after the wave by `land`.
        unsafe { exchange.reduce(slot, shared.ptr.cast(), delta.ptr.cast(), t, self.stream) }
    }

    /// Bytes of the widest prefill wave's pinned staging (routes and wire rows).
    fn wave_staging_bytes(&self) -> Result<usize> {
        let h = self.cfg.hidden;
        Ok(crate::shared::experts::staging::RouteStaging::new(self.prefill_rows, self.cfg.topk,
            if self.spark_bf16 { h * 2 } else { h + h / 32 })?.bytes)
    }

    /// Execute one continuous span with retained per-unit slots.
    fn step_units(&self, units: &[(StepTables, &[u32])], logit_rows: usize, device: bool,
        media: Option<&cuteafd_engine::media::RequestMedia>) -> Result<Option<StepLogits>> {
        self.step_units_with(units, logit_rows, device, media, self.prefill_waves, None, None, None)
    }

    fn step_units_with(&self, units: &[(StepTables, &[u32])], logit_rows: usize, device: bool,
        media: Option<&cuteafd_engine::media::RequestMedia>, waves: usize,
        on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>>,
        forced: Option<&dyn Fn(usize) -> Option<Vec<u8>>>,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<StepLogits>> {
        crate::shared::experts::rtx::pair::submit_recoverable(
            || self.require_live(), |kind| self.cancel_submission(kind), || self.shutdown_submission(),
            |scope| self.step_units_inner(scope, units, logit_rows, device, media,
                waves, on_layer, forced, scoring))
    }
}

/// A prefill's logits: on the device (one workspace), or gathered across lanes on the host.
pub enum StepLogits {
    Device(DeviceLogits),
    Host(Vec<f32>),
}

impl StepLogits {
    fn into_host(self, library: &NativeLibrary) -> Result<Vec<f32>> {
        match self {
            Self::Device(logits) => logits.to_host(library),
            Self::Host(logits) => Ok(logits),
        }
    }

    fn device(self) -> Result<DeviceLogits> {
        match self {
            Self::Device(logits) => Ok(logits),
            Self::Host(_) => anyhow::bail!("prefill lanes left their logits on the host"),
        }
    }
}

/// A failed rank must not prevent an attempt to drain the other consumers.
fn drain_ranks(ranks: usize, mut drain: impl FnMut(usize) -> Result<()>) -> Result<()> {
    let mut failures = Vec::new();
    for rank in 0..ranks {
        if let Err(error) = drain(rank) { failures.push(format!("rank {rank}: {error:#}")); }
    }
    ensure!(failures.is_empty(), "GLM Flash stream drainage failed: {}", failures.join("; "));
    Ok(())
}

impl Drop for GlmfEngine<'_> {
    fn drop(&mut self) {
        // Every rank can still read graph operands, weights and workspaces.
        // Abort before any owner releases storage when drainage is unproved.
        crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "GLM Flash engine");
        self.graphs = RefCell::new(GraphBank::new());
        if let Some(peer) = &mut self.peer { peer.graphs = RefCell::new(GraphBank::new()); }
        if let Some(partial) = self.static_partial.take() {
            if let Some(online) = partial.online.map(RefCell::into_inner) {
                let t = online.coordinator.telemetry();
                tracing::info!(
                    epoch = t.current_epoch,
                    swaps_requested = t.swaps_requested,
                    swaps_committed = t.swaps_committed,
                    pull_failed_link = t.pull_failed_link,
                    slots_quarantined = t.slots_quarantined,
                    hit_rate = t.hit_rate(),
                    step_boundary_stalls = t.step_boundary_stalls,
                    transport_down = t.transport_down,
                    "GLM Flash EXPERT_SWAP_BOUNDARY=on engine drop summary"
                );
                for event in online.step_events {
                    // SAFETY: engine stream drained above; no launch references these events.
                    let _ = unsafe { self.library.cuda_event_destroy(event) };
                }
            }
            if let Some(trace) = partial.trace.map(RefCell::into_inner) {
                trace.log_summary("engine_drop");
                for event in [trace.ev_start, trace.ev_rtx, trace.ev_done] {
                    // SAFETY: streams have drained above; no launch references these events.
                    let _ = unsafe { self.library.cuda_event_destroy(event) };
                }
            }
        }
        if let Some(ops) = self.ops.take() {
            let ops = ops.into_inner();
            for event in ops.pool.into_iter().chain(ops.pending.into_iter().flat_map(|(_, a, b)| [a, b])) {
                // SAFETY: as above; no launch references these events any more.
                let _ = unsafe { self.library.cuda_event_destroy(event) };
            }
        }
    }
}

/// RAII scope binding `GlmfEngine::active_step_header[rank]` inside a zero-waste bucketed
/// decode graph capture; restores the previous value even on error.
pub(super) struct LiveRowsScope<'b, 'a> {
    engine: &'b GlmfEngine<'a>,
    rank: usize,
    previous: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,
}

impl Drop for LiveRowsScope<'_, '_> {
    fn drop(&mut self) {
        self.engine.active_step_header[self.rank].set(self.previous);
    }
}

#[cfg(test)]
#[path = "engine/warm_exchange_tests.rs"]
mod warm_exchange_tests;

#[cfg(test)]
#[path = "engine/prime_tests.rs"]
pub(super) mod prime_tests;

#[cfg(test)]
mod tp2_tests {
    use super::*;
    #[test]
    fn tp2_input_selects_wire_or_hidden_by_fp8_mode() {
        use crate::shared::experts::rtx::RtxShard;
        struct Rank { shard: RtxShard, partial: PartialDtype, fp8: bool, device: i32 }
        impl RtxExpertLayer for Rank {
            fn shard(&self) -> RtxShard { self.shard }
            fn partial(&self) -> PartialDtype { self.partial }
            fn uses_fp8_input(&self) -> bool { self.fp8 }
            fn layers(&self) -> &[usize] { &[3, 7] }
            fn device(&self) -> i32 { self.device }
            fn workspace_bytes(&self) -> usize { 0 }
            fn output(&self) -> *mut c_void { std::ptr::null_mut() }
            unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes,
                _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> { unreachable!() }
        }
        let valid = || Rank { shard: RtxShard::Whole, partial: PartialDtype::Bf16, fp8: true, device: 4 };
        assert_eq!(native_local_layers(&valid(), 4).unwrap(), [3, 7]);
        let wire = 0x1000usize as *mut c_void;
        let hidden = 0x2000usize as *mut c_void;
        for (partial, fp8) in [(PartialDtype::Bf16, true), (PartialDtype::F32, true), (PartialDtype::Bf16, false)] {
            let rank = Rank { shard: RtxShard::Tp2 { rank: 0 }, partial, fp8, device: 4 };
            match tp2_input(&rank, wire, hidden) {
                ExpertInput::Fp8K32(pointer) => { assert!(fp8); assert_eq!(pointer, wire); }
                ExpertInput::Bf16(pointer) => { assert!(!fp8); assert_eq!(pointer, hidden); }
            }
        }
        let mut wrong = valid(); wrong.shard = RtxShard::Tp2 { rank: 0 };
        assert!(native_local_layers(&wrong, 4).is_err());
        let mut fp32 = valid(); fp32.partial = PartialDtype::F32;
        assert_eq!(native_local_layers(&fp32, 4).unwrap(), [3, 7], "the combine takes FP32 sums on one card too");
        let mut wrong = valid(); wrong.fp8 = false;
        assert!(native_local_layers(&wrong, 4).is_err());
        assert!(native_local_layers(&valid(), 0).is_err());
    }

    #[test]
    fn kda_only_owner_has_no_compact_index_storage() {
        for index in [IndexCache::Keys, IndexCache::Compact] {
            assert_eq!(compact_index_extents(index, 0, 8, 64), None);
        }
        assert_eq!(compact_index_extents(IndexCache::Compact, 2, 8, 64),
            Some((2 * 8 * TAIL_BYTES, 2 * 64 * KEY_BYTES)));
    }

    #[test]
    fn native_mla_warmup_uses_only_actual_owner_shapes() {
        use crate::shared::placement::layers::AttentionShare::{Absent, Split, Whole};
        use GlmNextAttention::{Kda, Mla};
        assert_eq!(mla_prefill_head_widths(64, [(Kda, Split), (Mla, Whole), (Mla, Whole)]), [64]);
        assert!(mla_prefill_head_widths(64, [(Kda, Split), (Mla, Absent)]).is_empty());
        assert_eq!(mla_prefill_head_widths(64, [(Mla, Split), (Mla, Split)]), [32]);
        assert_eq!(mla_prefill_head_widths(64, [(Mla, Whole), (Mla, Split), (Mla, Absent)]), [32, 64]);
    }

    #[test]
    fn compact_index_ordinals_pack_only_owner_local_mla_layers() {
        use crate::shared::placement::layers::AttentionShare::{Absent, Split, Whole};
        use GlmNextAttention::{Kda, Mla};
        let kinds = [Kda, Mla, Kda, Mla, Mla, Kda];
        assert_eq!(local_mla_ordinals(kinds.into_iter().zip([Split, Whole, Split, Absent, Whole, Split])),
            vec![None, Some(0), None, None, Some(1), None]);
        assert_eq!(local_mla_ordinals(kinds.into_iter().zip([Split, Absent, Split, Whole, Absent, Split])),
            vec![None, None, None, Some(0), None, None]);
        assert_eq!(local_mla_ordinals(kinds.into_iter().zip([Split; 6])),
            vec![None, Some(0), None, Some(1), Some(2), None]);
        assert!(local_mla_ordinals([(Mla, Absent)]).iter().all(Option::is_none));
    }

    use crate::shared::peer_split::order;

    #[test]
    fn terminal_retirement_overrides_recoverable_probe_and_copy_release_errors() {
        use crate::shared::experts::rtx::pair::{classify, Recovery, StepFailure};
        for release_failed in [false, true] {
            let probe = StepFailure::Recoverable {
                kind: Recovery::BeforeSubmission,
                cause: anyhow::anyhow!("probe failed"),
            }.into();
            assert_eq!(classify(&probe), Some(Recovery::BeforeSubmission));
            let shutdown = Err(StepFailure::Terminal {
                cause: anyhow::anyhow!("rank stream fault"),
                drain: "drain failed".into(),
            }.into());
            let retirement = if release_failed {
                with_retirement(Err(anyhow::anyhow!("copy release failed")), shutdown)
            } else {
                shutdown
            };
            let err = with_retirement(Err::<(), _>(probe), retirement).unwrap_err();
            let message = format!("{err:#}");
            assert!(StepFailure::is_terminal(&err), "{message}");
            assert!(!StepFailure::is_recoverable(&err), "{message}");
            assert_eq!(classify(&err), None, "{message}");
            assert!(message.contains("probe failed") && message.contains("drain failed"), "{message}");
            assert_eq!(message.contains("copy release failed"), release_failed, "{message}");
        }
    }

    #[test]
    fn rank_drain_attempts_every_consumer_and_retains_all_errors() {
        let mut attempted = Vec::new();
        let error = drain_ranks(2, |rank| {
            attempted.push(rank);
            anyhow::bail!("injected rank {rank} failure")
        }).unwrap_err().to_string();
        assert_eq!(attempted, [0, 1]);
        assert!(error.contains("rank 0: injected rank 0 failure"));
        assert!(error.contains("rank 1: injected rank 1 failure"));
        for failed in [0, 1] {
            attempted.clear();
            assert!(drain_ranks(2, |rank| {
                attempted.push(rank);
                if rank == failed { anyhow::bail!("injected failure"); }
                Ok(())
            }).is_err());
            assert_eq!(attempted, [0, 1]);
        }
        for ranks in [1, 2] {
            attempted.clear();
            assert!(drain_ranks(ranks, |rank| { attempted.push(rank); Ok(()) }).is_ok());
            assert_eq!(attempted, (0..ranks).collect::<Vec<_>>());
        }
    }

    #[test]
    #[ignore = "requires an explicit NVMe CPU fixture directory"]
    fn failed_native_rank_drains_abort_before_any_storage_release() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use crate::shared::memory::device::{Allocation, Device};
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "CUTEAFD_GLMF_FATAL_RANK_CHILD";
        if let Ok(after) = std::env::var(CHILD) {
            let fixture = Fixture::build()?;
            std::fs::write(std::env::var("CUTEAFD_GLMF_FATAL_RANK_EVIDENCE")?,
                fixture.directory().join("events").to_str().context("fixture evidence path")?)?;
            let library = fixture.load()?;
            let storage = [Allocation::new(Device { library: &library, id: 0 }, 256, crate::shared::memory::TEST)?,
                Allocation::new(Device { library: &library, id: 1 }, 256, crate::shared::memory::TEST)?];
            fixture.configure_pack(&library, 0, 1)?;
            fixture.configure_drain_after(&library, after.parse()?)?;
            let result = drain_ranks(2, |rank| Device { library: &library, id: rank as i32 }.run(|| {
                // SAFETY: the CPU fixture accepts a null stream; both storage owners remain live.
                unsafe { library.cuda_stream_synchronize(std::ptr::null_mut()) }
            }));
            crate::shared::decode_graph::fatal_drain(result, "GLM Flash engine");
            drop(storage);
            drop(library);
            panic!("failed aggregate drainage returned without abort");
        }
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR")?);
        std::fs::create_dir_all(&root)?;
        for after in [0, 1] {
            let evidence = root.join(format!("glmf-fatal-ranks-{}-{after}", std::process::id()));
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "families::glm5_flash::engine::tp2_tests::failed_native_rank_drains_abort_before_any_storage_release",
                    "--ignored"])
                .env(CHILD, after.to_string()).env("CUTEAFD_GLMF_FATAL_RANK_EVIDENCE", &evidence).output()?;
            assert_eq!(output.status.signal(), Some(libc::SIGABRT), "child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            let events = std::fs::read_to_string(std::fs::read_to_string(evidence)?)?;
            assert_eq!(events, "DDSS", "both ranks must drain before fatal; neither storage nor module may release");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit NVMe CPU fixture directory"]
    fn successful_native_rank_drains_preserve_cleanup_and_device_context() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use crate::shared::memory::device::{Allocation, Device};
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let storage = [Allocation::new(Device { library: &library, id: 0 }, 256, crate::shared::memory::TEST)?,
            Allocation::new(Device { library: &library, id: 1 }, 256, crate::shared::memory::TEST)?];
        fixture.configure_pack(&library, 0, 0)?;
        library.cuda_set_device(1)?;
        crate::shared::decode_graph::fatal_drain(drain_ranks(2, |rank|
            Device { library: &library, id: rank as i32 }.run(|| {
                // SAFETY: the CPU fixture accepts a null stream; all operands remain live.
                unsafe { library.cuda_stream_synchronize(std::ptr::null_mut()) }
            })), "GLM Flash engine");
        assert_eq!(library.cuda_get_device()?, 1);
        drop(storage);
        assert_eq!(library.cuda_get_device()?, 1);
        drop(library);
        assert_eq!(fixture.events()?, "DDSSddU");
        Ok(())
    }



    #[test]
    fn route_payload_is_aligned_with_separate_canonical_sections() {
        for rows in [1, 3, 16, 64, 513, 4096] {
            for topk in [1, 3, 8] {
                let p = PackedRoutes::new(rows, topk);
                assert_eq!(p.section, rows * topk * 4);
                assert!(p.weights >= p.section && p.bytes >= p.weights + p.section);
                assert_eq!((p.weights % 16, p.bytes % 16), (0, 0));
                assert!(p.bytes - 2 * p.section < 32);
            }
        }
    }





    #[test]
    fn local_post_before_independent_lane_attention_deadlocks() {
        assert!(order::check(&order::glmf_tp2_fixture(5, 0..5, 2, true, false)).is_err());
    }
}

#[cfg(test)]
mod prefill_lane_tests {
    use super::{KdaState, MAX_PREFILL_WAVES};

    #[test]
    fn a_decode_top_up_matches_a_placement_built_over_all_its_units() {
        let mut grown = super::GlmfPlacement::new(vec![5, 1], 2);
        grown.extend(&[8, 3]);
        let whole = super::GlmfPlacement::new(vec![5, 1, 8, 3], 2);
        assert_eq!((&grown.units, &grown.pages, &grown.pool_pages), (&whole.units, &whole.pages, &whole.pool_pages));
    }



    #[test]
    fn kda_state_selects_its_programs_and_element_size() {
        assert_eq!((KdaState::F32.program("m64"), KdaState::F32.program("m4096"), KdaState::F32.commit_program()),
            ("kda_m64".to_string(), "kda_m4096".to_string(), "kda_commit"));
        assert_eq!((KdaState::Bf16.program("m64"), KdaState::Bf16.program("m4096"), KdaState::Bf16.commit_program()),
            ("kda_s16_m64".to_string(), "kda_s16_m4096".to_string(), "kda_commit_s16"));
        // Per-tile rounding changes only the chunked prefill; decode and commit are per row either way.
        assert_eq!((KdaState::Bf16Tile.program("m64"), KdaState::Bf16Tile.program("m4096"),
            KdaState::Bf16Tile.commit_program()),
            ("kda_s16_m64".to_string(), "kda_s16t_m4096".to_string(), "kda_commit_s16"));
        assert_eq!([KdaState::F32.bytes(), KdaState::Bf16.bytes(), KdaState::Bf16Tile.bytes()], [4, 2, 2]);
        // 34 KDA layers x 16 slots x 64 heads x 128 x 128: 2.28 GB in FP32, 1.14 GB in BF16.
        assert_eq!(34 * 16 * 64 * 128 * 128 * KdaState::F32.bytes(), 2_281_701_376);
        assert_eq!(34 * 16 * 64 * 128 * 128 * KdaState::Bf16.bytes(), 1_140_850_688);
        // With the compact index cache the commit also rebuilds the index tails: its own stems.
        assert_eq!([KdaState::F32, KdaState::Bf16, KdaState::Bf16Tile].map(KdaState::compact_commit_program),
            ["kda_commit_c", "kda_commit_c_s16", "kda_commit_c_s16"]);
        // The loader's step scratch (`GlmfScratchOptions::kda_state`) charges the programs the steps launch.
        for state in [KdaState::F32, KdaState::Bf16, KdaState::Bf16Tile] {
            let loader = super::KdaStateStorage::from(state);
            assert_eq!(loader.w8_program("m64"), state.w8_program("m64"));
            assert_eq!(loader.w8_program("m4096"), state.w8_program("m4096"));
            assert_eq!((loader.program("m64"), loader.program("m4096"), loader.bytes()),
                (state.program("m64"), state.program("m4096"), state.bytes() as u64));
        }
    }

    #[test]
    fn split_audit_counts_routes_and_hashes_token_bytes_in_order() {
        let routes: Vec<_> = [7, 2, 7, 9, 2, 7].into_iter().enumerate().map(|(i, expert_id)|
            super::ExpertProtocolV2RouteEntry { row_index: i as u32 / 2, expert_id, gate_weight: 0.5 }).collect();
        assert_eq!(super::audit_route_counts(&routes), [(2, 2), (7, 3), (9, 1)].into_iter().collect());
        assert!(super::audit_route_counts(&[]).is_empty());
        assert_eq!(super::audit_token_hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(super::audit_token_hash(&[1, 2]), 0xc9c2_8939_c996_68c6);
        assert_ne!(super::audit_token_hash(&[1, 2]), super::audit_token_hash(&[2, 1]));
    }

    #[test]
    fn scoring_reserve_is_the_configured_lanes_with_a_serial_prefill_in_lane_0() {
        assert_eq!(super::partial_exchange_reserve(2, 4096, 4096, 4), 268_435_456);
        assert_eq!(super::partial_exchange_reserve(2, 4096, 4096, 2), 0);
        assert_eq!(super::partial_exchange_reserve(4, 2048, 4096, 4), super::partial_exchange_reserve(2, 4096, 4096, 4));

    }

    #[test]
    fn step_workspaces_reproduce_the_frozen_accounting_and_share_the_lanes_temporaries() {
        use cuteafd_loader_glm5_flash::{families::glm5_flash::GlmNextConfig, families::glm5_flash::GlmNextAttention};
        use cuteafd_loader_glm5_flash::{serving_capacity::glmf_lane_bytes, serving_capacity::glmf_step_workspaces, serving_capacity::glmf_temporary_bytes, serving_capacity::GlmfScratch, serving_capacity::GlmfStepShape};
        let cfg = GlmNextConfig { vocab_size: 154880, hidden: 4096, layers: 2,
            attention: vec![GlmNextAttention::Kda, GlmNextAttention::Mla], dense: vec![false; 2],
            dense_intermediate: 12288, experts: 288, topk: 8, moe_intermediate: 2048,
            routed_scale: 2.5, swiglu_limit: 10.0, rms_norm_eps: 1e-5, hc_mult: 4,
            kda_heads: 64, kda_head_dim: 128, heads: 64, q_lora_rank: 1536, kv_lora_rank: 512,
            qk_nope_dim: 256, v_head_dim: 256, index_topk: 2048, index_kpool: 4, eos: vec![], kv_cache: cuteafd_core::MlaKvLayout::Fp8 };
        // Frozen99c PROGRAMS.json capacities; actual ledger counts, not scaled guesses.
        let decode = GlmfScratch { programs: 26_214_400, topk: 8_653_824 };
        let prefill = GlmfScratch { programs: 782_236_672, topk: 558_007_296 };
        let shape = GlmfStepShape { lead: true, split: false, tp2_experts: false, local_experts: true, spark: false, partial_bytes: 2,
            output_shard: false, table_pages: 32768, table_pool_pages: 8192 };
        // A whole workspace per lane, with the head-split rows every workspace used to hold: the
        // frozen accounting of the layout before the lanes shared their temporaries.
        let whole = |rows: u64, step_decode: bool, scratch: GlmfScratch| {
            let mut lane = glmf_lane_bytes(&cfg, rows, step_decode, &shape);
            (lane.zero, lane.sum) = (Some(rows * 4096 * 2), Some(rows * 4096 * 2));
            lane.device_bytes() + glmf_temporary_bytes(&cfg, rows, step_decode, &shape, scratch).device_bytes()
        };
        assert_eq!(whole(4096, false, prefill), 2_486_583_296);
        assert_eq!(whole(64, true, decode), 106_421_760);
        let tracked = 2 * whole(4096, false, prefill) + whole(64, true, decode);
        assert_eq!(tracked, 5_079_588_352);
        assert_eq!(tracked - 5_068_061_409, 11_526_943);
        // Two lanes over one set of temporaries, without a head split's rows: 2.13 GB less.
        let shared = glmf_step_workspaces(&cfg, 2, 4096, 64, &shape, decode, prefill).device_bytes();
        assert_eq!(shared, 2_950_471_168);
        let spark = GlmfStepShape { local_experts: false, spark: true, ..shape };
        assert_eq!(glmf_step_workspaces(&cfg, 2, 4096, 64, &spark, decode, prefill).device_bytes(), 2_882_838_016);
        // The programs' scratch keeps its capacity whatever a lane's rows.
        for rows in [1, 64, 512, 4096] {
            let temps = glmf_temporary_bytes(&cfg, rows, false, &shape, prefill);
            assert_eq!((temps.scratch, temps.topk_scratch), (782_236_672, 558_007_296));
        }
        for lead in [true, false] {
            for rows in [1, 64, 512, 4096, 8256] {
                for decode in [false, true] {
                    let shape = GlmfStepShape { lead, ..shape };
                    let actual = glmf_temporary_bytes(&cfg, rows, decode, &shape, prefill).logits;
                    assert_eq!(actual, if lead { (if decode { rows } else { rows.min(64) }) * 154_880 * 4 } else { 0 });
                }
            }
        }
        // Rank 1 holds no head, logits or router rows (floored when allocated).
        let peer = GlmfStepShape { lead: false, ..shape };
        let temps = glmf_temporary_bytes(&cfg, 4096, false, &peer, prefill);
        assert_eq!((temps.logits, temps.head_workspace), (0, 0));
        assert_eq!(glmf_temporary_bytes(&cfg, 4096, false, &GlmfStepShape { ..peer }, prefill),
            temps);
        assert!(glmf_lane_bytes(&cfg, 4096, false, &peer).device_bytes()
            < glmf_lane_bytes(&cfg, 4096, false, &shape).device_bytes());
        // Scoring drains the same bounded temporaries used by ordinary prefill.
        assert_eq!(glmf_step_workspaces(&cfg, 2, 4096, 64, &shape, decode, prefill).device_bytes(), shared);
    }

    /// The links' sessions register the prefill lanes' request planes. Every drop of the engine
    /// runs the submission teardown first, which releases the links' registrations after the
    /// streams drained, or aborts: no field order decides when the lanes' arena is freed.
    #[test]
    fn the_engine_releases_link_registrations_before_any_field_is_freed() {
        let source = include_str!("engine.rs").split("\n#[cfg(test)]").next().unwrap();
        let drop = source.split("impl Drop for GlmfEngine<'_> {").nth(1).unwrap();
        let first = drop.split("fn drop(&mut self) {").nth(1).unwrap().lines()
            .map(str::trim).find(|line| !line.is_empty() && !line.starts_with("//")).unwrap();
        assert_eq!(first, "crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), \"GLM Flash engine\");");
        let teardown = source.split("fn shutdown_submission(&self)").nth(1).unwrap().split("\n    }\n").next().unwrap();
        let at = |needle: &str| teardown.find(needle).unwrap_or_else(|| panic!("teardown lost {needle}"));
        assert!(at("ranks: || self.drain_streams()") < at("link.terminal_quiesce()"));
        assert!(at("link.terminal_quiesce()") < at("link.terminal_release()"));
        assert!(at("self.retain_serving_storage()") > at("link.terminal_release()"));
    }

    /// A link session registers the host pages that hold a lane's `wire` plane and refuses a
    /// range past the allocation, whatever the lane's rows, count and table sizes.
    #[test]
    fn every_lanes_wire_plane_lies_inside_the_arenas_whole_host_pages() -> anyhow::Result<()> {
        use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
        use cuteafd_loader_glm5_flash::serving_capacity::{glmf_table_pages, GlmfCoreScratch, GlmfScratchOptions, GlmfStepShape};
        use serde_json::json;
        const PAGE: usize = 4096;
        let cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(8))?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 40)?;
        let entries: Vec<_> = ["mhc_pre", "mhc_post_pre_m4096", "kda_m4096", "mla_producer_m4096",
            "sparse_mla_prefill_m4096", "o_m4096", "ffn_i2048_m4096", "ffn_i12288_m4096", "index_producer_m4096",
            "index_topk_prefill_m4096"].iter().map(|name| json!({"name": format!("glmf_{name}"), "capacity_rows": 4096,
                "geometry": {}, "pointers": [], "scalars": [], "scratch_bytes_at_capacity": {}})).collect();
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"families": {}, "programs": entries}))?;
        for context in [8192, 32768, 1 << 20] {
            let (table_pages, table_pool_pages) = glmf_table_pages(context);
            let plan = super::StepPlan { library: &library, programs: &programs, cfg: &cfg,
                scratch: GlmfScratchOptions::default(), native: GlmfCoreScratch::default(), native_head: true,
                target_head: Default::default(), decode_rows: super::DECODE_ROWS, shared_records: 0,
                shape: GlmfStepShape { lead: true, split: false, tp2_experts: false, local_experts: false, spark: true,
                    partial_bytes: 2, output_shard: false, table_pages, table_pool_pages } };
            for rows in [1, 100, 256, 1376] {
                for lanes in 1..=MAX_PREFILL_WAVES {
                    for (lane, w) in plan.slots(0, rows, lanes)?.iter().enumerate() {
                        let arena = w.wire._owner.buffer;
                        let start = w.wire.buffer.ptr as usize - arena.ptr as usize;
                        assert!(w.wire.buffer.bytes >= rows * (cfg.hidden + cfg.hidden / 32));
                        // `slots` made the lane's request plane, which checks the same containment.
                        assert!(w.request.is_some());
                        // The arena itself starts on a page: it is far above the allocator's small sizes.
                        assert!((start + w.wire.buffer.bytes).next_multiple_of(PAGE) <= arena.bytes,
                            "lane {lane} of {lanes}, {rows} rows, context {context}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn decode_slots_require_one_run_per_stored_sequence() {
        assert!(super::check_decode_slots([3, 10, 17]).is_ok());
        let error = super::check_decode_slots([3, 10, 3]).unwrap_err();
        assert!(error.to_string().contains("recurrent slot 3"));
        assert!(super::check_decode_slots([3, -1, -1]).is_ok());
        assert!(super::check_decode_slots([]).is_ok());
    }

    #[test]
    fn output_token_rows_cover_odd_batches_and_zero_owned_rank() {
        for rows in [1, 22, 63, 64, 512, 513, 4096] {
            let lead = super::output_rows(rows, 0);
            let peer = super::output_rows(rows, 1);
            assert_eq!(lead.0, 0);
            assert_eq!(peer.0, lead.1);
            assert_eq!(lead.1 + peer.1, rows);
            // Norm rows sent + completed output rows equal the original
            // BF16 partial's bytes, even for an odd or one-token batch.
            for (_, owned) in [lead, peer] {
                assert_eq!((rows - owned) * 4096 * 2 + owned * 4096 * 2, rows * 4096 * 2);
            }
        }
        assert_eq!(super::output_rows(1, 1), (1, 0));
    }

    #[test]
    fn output_shard_norm_slots_isolate_every_lane_and_layer_parity() {
        for lanes in 1..=MAX_PREFILL_WAVES {
            let mut heads = std::collections::BTreeSet::new();
            let mut existing = std::collections::BTreeSet::new();
            for lane in 0..lanes {
                for layer in 0..2 {
                    existing.insert(super::slot(layer, false, lane));
                    existing.insert(super::slot(layer, true, lane));
                    let slot = super::norm_slot(lanes, super::slot(layer, false, lane));
                    assert_eq!(slot, super::norm_slot(lanes, super::slot(layer + 2, false, lane)));
                    assert!(heads.insert(slot));
                }
            }
            assert!(heads.is_disjoint(&existing));
            // The exchange holds six slots per lane with the output shard.
            assert_eq!(heads, (4 * lanes..6 * lanes).collect(), "{lanes} lanes");
        }
    }







    #[test]
    fn the_workspace_arithmetic_uses_the_engine_geometry() {
        use cuteafd_loader_glm5_flash::{serving_capacity::GLMF_DECODE_ROWS, serving_capacity::GLMF_SPARSE_TOPK, serving_capacity::GLMF_WIDE_DECODE_ROWS};
        use cuteafd_loader_placement::serving_capacity::GLMF_HEAD_WORKSPACE;
        assert_eq!(GLMF_DECODE_ROWS, super::DECODE_ROWS as u64);
        assert_eq!(GLMF_WIDE_DECODE_ROWS, super::WIDE_DECODE_ROWS as u64);
        assert_eq!(GLMF_SPARSE_TOPK, super::SPARSE_TOPK as u64);
        assert_eq!(GLMF_HEAD_WORKSPACE, cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64);
    }




}

#[cfg(test)]
mod wide_decode_tests {
    use super::{commit_for, decode_cap, hand_out_remainder, is_decode, replay_bytes, replay_rows_of, verify_budget,
        KdaState, DECODE_ROWS, KEY_BYTES, WIDE_DECODE_ROWS};

    /// Steps of up to 64 rows keep the `_m64` programs, their 64-row records and commits; wider steps
    /// run the `_m128` programs, record 128 rows per layer and commit with the `_m128` commits.
    #[test]
    fn wide_steps_run_the_m128_programs_and_their_commits() {
        assert_eq!([1, 16, 63, 64].map(decode_cap), ["m64"; 4]);
        assert_eq!([65, 100, 127, 128].map(decode_cap), ["m128"; 4]);
        assert!(is_decode("m64") && is_decode("m128") && !is_decode("m4096"));
        assert_eq!((replay_rows_of("m64"), replay_rows_of("m128")), (DECODE_ROWS, WIDE_DECODE_ROWS));
        for state in [KdaState::F32, KdaState::Bf16, KdaState::Bf16Tile] {
            // Either capacity's KDA program is the state's own.
            assert_eq!(state.program(decode_cap(100)), state.program("m64").replace("m64", "m128"));
            for base in [state.commit_program(), state.compact_commit_program()] {
                assert_eq!(commit_for(base, replay_rows_of(decode_cap(64))), base);
                assert_eq!(commit_for(base, replay_rows_of(decode_cap(65))), format!("{base}_m128"));
            }
        }
        assert_eq!(commit_for("kda_commit_c_s16", 128), "kda_commit_c_s16_m128");
        // One layer's record over 64 KDA heads: 9,453,568 B at 64 rows, twice that at 128.
        assert_eq!(replay_bytes(64, 3 * 64 * 128, 64), 9_453_568);
        assert_eq!(replay_bytes(64, 3 * 64 * 128, 128), 2 * 9_453_568);
    }

    /// The engine's caches hold what the measured and planned admissions and the planner charge
    /// (`glm_flash_rank_cache_geometry_rows`): `Caches::new`'s KDA records of every layer, the compact
    /// index cache's key | gate records and the commit tables, at either decode rows; and the KDA records
    /// alone (`glm_flash_kda_replay_bytes_rows`) where `--replay-records shared` places them.
    #[test]
    fn the_caches_hold_the_records_the_admissions_charge() {
        use cuteafd_loader_glm5_flash::{families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig};
        use cuteafd_loader_glm5_flash::{serving_capacity::glm_flash_kda_replay_bytes_rows, serving_capacity::glm_flash_rank_cache_geometry_rows};
        use cuteafd_loader_placement::serving_capacity::GlmfIndexCache;
        let cfg = GlmNextConfig { vocab_size: 154880, hidden: 4096, layers: 45,
            attention: (0..45).map(|i| if i % 4 == 3 { GlmNextAttention::Mla } else { GlmNextAttention::Kda }).collect(),
            dense: vec![false; 45], dense_intermediate: 12288, experts: 288, topk: 8, moe_intermediate: 2048,
            routed_scale: 2.5, swiglu_limit: 10.0, rms_norm_eps: 1e-5, hc_mult: 4, kda_heads: 64, kda_head_dim: 128,
            heads: 64, q_lora_rank: 1536, kv_lora_rank: 512, qk_nope_dim: 256, v_head_dim: 256, index_topk: 2048,
            index_kpool: 4, eos: vec![], kv_cache: cuteafd_core::MlaKvLayout::Fp8 };
        let (kda, mla) = (34, 11);
        for rows in [DECODE_ROWS, WIDE_DECODE_ROWS] {
            // Shared records: `StepPlan::new`'s and `Caches::new`'s region, what the measured admission and
            // the planner take out of the state.
            assert_eq!(glm_flash_kda_replay_bytes_rows(&cfg, 45, 1, rows as u64).unwrap(),
                (kda * replay_bytes(64, 3 * 64 * 128, rows)) as u64);
            for (index, compact) in [(GlmfIndexCache::Keys, false), (GlmfIndexCache::Compact, true)] {
                let geometry = glm_flash_rank_cache_geometry_rows(&cfg, 45, 1, index, 4, rows as u64).unwrap();
                let rank = &geometry.ranks[0];
                let records = kda * replay_bytes(64, 3 * 64 * 128, rows) + if compact { mla * rows * KEY_BYTES } else { 0 };
                assert_eq!(rank.speculative_replay_bytes, records as u64, "{rows} rows, {index:?}");
                assert_eq!(rank.fixed_state_bytes, (3 * rows * 4) as u64);
            }
        }
    }

    /// The verify budget: the largest row count whose one-split wide sparse MLA (4 CTAs a row) fits
    /// three waves of the GPU's SMs, at least 64; 64 decode rows keep 64.
    #[test]
    fn the_verify_budget_keeps_the_wide_sparse_mla_in_three_waves() {
        assert_eq!(verify_budget(WIDE_DECODE_ROWS, 170), 127);
        assert_eq!(verify_budget(WIDE_DECODE_ROWS, 188), 128);
        assert_eq!(verify_budget(WIDE_DECODE_ROWS, 132), 99);
        for sms in [86, 100, 132, 170, 188, 200] {
            let rows = verify_budget(WIDE_DECODE_ROWS, sms);
            assert!(4 * rows <= 3 * sms && (rows == WIDE_DECODE_ROWS || 4 * (rows + 1) > 3 * sms), "{sms} SMs");
        }
        // 85 SMs or fewer keep the 64-row programs' 64, and so does --decode-rows 64 on any GPU.
        assert_eq!(verify_budget(WIDE_DECODE_ROWS, 84), DECODE_ROWS);
        for sms in [48, 84, 170, 188] {
            assert_eq!(verify_budget(DECODE_ROWS, sms), DECODE_ROWS);
        }
    }

    /// The rows an even share of the budget leaves over go to the first sequences that can draft once
    /// more: 127 rows at 16 sequences, 15 sequences draft 7 and one 6.
    #[test]
    fn the_remainder_goes_to_the_first_sequences_that_can_draft_again() {
        let room_of = |rows: usize, sequences: usize| (rows / sequences).max(1) - 1;
        let room = room_of(127, 16);
        assert_eq!(room, 6);
        let mut limits = vec![room; 16];
        hand_out_remainder(&mut limits, room, 127, |_| true);
        assert_eq!(limits.iter().filter(|&&limit| limit == 7).count(), 15);
        assert_eq!(limits.iter().map(|limit| limit + 1).sum::<usize>(), 127);
        // A sequence that cannot draft again (no speculation, too few tokens or too little capacity
        // left) or was cut below the room keeps its limit; the next ones take the rows.
        let mut limits = vec![room; 16];
        limits[1] = 2;
        hand_out_remainder(&mut limits, room, 127, |i| i > 2);
        assert_eq!(&limits[..4], &[6, 2, 6, 7]);
        assert!(limits.iter().map(|limit| limit + 1).sum::<usize>() <= 127);
        // A share that leaves nothing over changes nothing: 64 or 128 rows at 16 sequences.
        for rows in [64, 128] {
            let room = room_of(rows, 16);
            let mut limits = vec![room; 16];
            hand_out_remainder(&mut limits, room, rows, |_| true);
            assert_eq!(limits, vec![room; 16]);
        }
        let mut limits = vec![126];
        hand_out_remainder(&mut limits, 126, 127, |_| true);
        assert_eq!(limits, [126]);
    }
}

#[cfg(test)]
mod graph_key_tests {
    use super::{decode_strides, glmf_table_pages, GraphKey, StepTables, UNIT_PAGES, UNIT_ROWS};
    use cuteafd_loader_glm5_flash::serving_capacity::glmf_graphs::MIN_PAGE_STRIDE;

    fn tables(long: bool, pool_width: usize, page_stride: usize, pool_stride: usize) -> StepTables {
        StepTables { decode: true, long, pool_width, page_stride, pool_stride, spec: true, ..Default::default() }
    }

    /// A table row's (page, pool page) columns for `context` tokens.
    fn table(context: usize) -> (usize, usize) {
        let (pages, pools) = glmf_table_pages(context as u64);
        (pages as usize, pools as usize)
    }

    #[test]
    fn short_steps_share_graphs_whatever_their_pool_top_k_shape() {
        // The pool top-k (the only reader of the width and the pool table stride) runs only when a
        // row sees past the dense context.
        let key = |t: &StepTables| GraphKey::new(3, 40, t);
        assert_eq!(key(&tables(false, 1, 64, 16)), key(&tables(false, 4, 64, 32)));
        assert_eq!((key(&tables(false, 8, 64, 16)).pool_width, key(&tables(false, 8, 64, 16)).pool_stride), (0, 0));
        assert_ne!(key(&tables(true, 1, 64, 16)), key(&tables(true, 4, 64, 16)));
        assert_ne!(key(&tables(true, 4, 64, 16)), key(&tables(true, 4, 64, 32)));
        // The page table stride reaches every step (the index expansion reads it).
        assert_ne!(key(&tables(false, 1, 64, 16)), key(&tables(false, 1, 128, 16)));
        assert_ne!(key(&tables(false, 1, 64, 16)), key(&tables(true, 1, 64, 16)));
        assert_ne!(GraphKey::new(3, 40, &tables(false, 1, 64, 16)), GraphKey::new(4, 40, &tables(false, 1, 64, 16)));
        assert_ne!(GraphKey::new(3, 40, &tables(false, 1, 64, 16)), GraphKey::new(3, 32, &tables(false, 1, 64, 16)));
    }

    #[test]
    fn decode_strides_are_powers_of_two_from_a_floor_within_the_pool_and_the_table() {
        let (pool, columns) = ((1 << 20, 1 << 18), (2048, 512));
        // The page stride starts at the floor; the pool stride (keyed only by long steps) has none.
        assert_eq!(decode_strides(5, 2, pool, columns), (MIN_PAGE_STRIDE, 2));
        assert_eq!(decode_strides(64, 16, pool, columns), (64, 16));
        assert_eq!(decode_strides(65, 17, pool, columns), (128, 32));
        assert_eq!(decode_strides(132, 33, pool, columns), (256, 64));
        // A row holds one sequence of the context: 131,072 tokens are 2,048 pages, 512 pool pages.
        assert_eq!(decode_strides(4000, 1000, pool, columns), (2048, 512));
        // A tiny pool, or a short context's table row, caps the strides below the floor.
        assert_eq!(decode_strides(5, 2, (32, 8), columns), (32, 2));
        assert_eq!(decode_strides(5, 2, pool, table(777)), (16, 2));
        // A long step's sequence holds more than the 2,051-token dense context: at least 9 units (36
        // pages), so its page stride is at least the floor already.
        let units = 2052usize.div_ceil(UNIT_ROWS);
        assert_eq!((units * UNIT_PAGES).next_power_of_two(), MIN_PAGE_STRIDE);
        assert_eq!(decode_strides(units * UNIT_PAGES, units, pool, columns), (64, 16));
    }

    #[test]
    fn graph_keys_distinguish_live_rows_at_and_across_export_edges() {
        let tables = tables(true, 128, 512, 128);
        let keys: std::collections::HashSet<_> = (1..=128)
            .map(|rows| GraphKey::new(0, rows, &tables)).collect();
        assert_eq!(keys.len(), 128);
    }

    /// A short step's key leaves out the pool table's width and stride, so the pool top-k, which runs
    /// only when a row is long, must stay the one launch that reads them. Re-derive the key (and
    /// this check) if another launch reads the pool table or those scalars.
    #[test]
    fn stored_and_loaded_records_must_match() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I8};
        for stored in [Fp8, Bf16, I8, I4] {
            for loaded in [Fp8, Bf16, I8, I4] {
                let result = super::check_record(stored, loaded);
                assert_eq!(result.is_ok(), stored == loaded, "{stored} {loaded}");
                if let Err(error) = result {
                    assert_eq!(error.to_string(), format!("the GLM Flash engine stores {stored} latent records, \
                        but its loaded programs use {loaded}"));
                }
            }
        }
    }

    /// The native prefill kernel reads FP8 records only, so both of its calls are FP8-only and
    /// every other record takes its export's normal name.
    #[test]
    fn only_fp8_records_reach_the_native_prefill() {
        let source = include_str!("engine.rs");
        let source = &source[..source.find("\n#[cfg(test)]\n").unwrap()];
        let calls: Vec<_> = source.match_indices("self.library.glm_mla_prefill(").map(|(at, _)| at).collect();
        assert_eq!(calls.len(), 2);
        let warm = source[..calls[0]].rfind("if self.cfg.kv_cache != cuteafd_core::MlaKvLayout::Fp8 {").unwrap();
        let exported = &source[warm..calls[0]];
        assert!(exported.contains("sparse_mla_prefill_{PREFILL_CAP}") && exported.contains("return unsafe"));
        let serve = source[..calls[1]].rfind("if !tables.decode && self.cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8 {").unwrap();
        assert!(serve > calls[0]);
        assert!(source[calls[1]..].split("self.mla_output(").next().unwrap().contains("&format!(\"sparse_mla_{mode}_{cap}\")"));
    }

    #[test]
    fn only_the_long_pool_top_k_reads_what_short_keys_leave_out() {
        let source = include_str!("engine.rs");
        let source = &source[..source.find("\n#[cfg(test)]\n").unwrap()];
        let reads = ["pool_table.buffer", "Scalar::I32(tables.pool_width", "Scalar::I32(tables.pool_stride"];
        let topk = source.find("&format!(\"index_topk_").unwrap();
        let guard = source[..topk].rfind("if tables.long {").unwrap();
        let end = topk + source[topk..].find("\"index_expand\"").unwrap();
        // `if tables.long {` opens right before the launch and closes after its scalars.
        assert!(!source[guard..topk].contains('}'));
        for read in reads {
            assert_eq!(source.matches(read).count(), 1, "{read}");
            let at = source.find(read).unwrap();
            assert!(topk < at && at < end, "{read} outside the long pool top-k launch");
        }
        let last = reads.iter().map(|read| source.find(read).unwrap()).max().unwrap();
        assert!(source[last..end].lines().any(|line| line.trim() == "}"));
    }
}

#[cfg(test)]
mod replay_record_tests {
    use super::{replay_bytes, RecordGuard, ReplayRecords, DECODE_ROWS, WIDE_DECODE_ROWS};

    #[test]
    fn commit_tables_are_uploaded_on_the_consumer_stream_without_a_host_drain() {
        let source = include_str!("engine.rs");
        let commit = source.split("    pub fn commit(&self, sequences:").nth(1).unwrap()
            .split("    fn alloc(").next().unwrap();
        assert!(!commit.contains("cuda_stream_synchronize"));
        let upload = commit.find("self.on(rank, || self.put(&caches.commit_tables, &tables))").unwrap();
        let reader = commit.find("self.run_on(rank, split, &commit_for(").unwrap();
        assert!(upload < reader);
        assert!(commit.contains("(\"tables\", caches.commit_tables.buffer.ptr)"));
    }

    #[test]
    fn shared_records_commit_only_what_no_prefill_overwrote() {
        let guard = RecordGuard::new(ReplayRecords::Shared);
        // The serving loop: prefill rounds, then a verify and its commit.
        guard.prefilled();
        guard.recorded();
        guard.check_commit().unwrap();
        // A second commit of the same records (nothing ran in between) reads them intact.
        guard.check_commit().unwrap();
        // A prefill between a verify and its commit overwrote the records.
        guard.recorded();
        guard.prefilled();
        let error = guard.check_commit().unwrap_err().to_string();
        assert!(error.contains("between a speculative verify and its commit"), "{error}");
        // The next verify records afresh.
        guard.recorded();
        guard.check_commit().unwrap();
        // A commit with no verify at all reads nothing it could trust.
        assert!(RecordGuard::new(ReplayRecords::Shared).check_commit().is_err());
    }

    #[test]
    fn records_of_their_own_are_never_refused() {
        let guard = RecordGuard::new(ReplayRecords::Own);
        guard.recorded();
        guard.prefilled();
        guard.check_commit().unwrap();
        assert!(RecordGuard::new(ReplayRecords::Own).check_commit().is_ok());
    }

    /// One KDA layer's records over a GPU's 64 KDA heads: 9,453,568 B; 34 layers 321,421,312 B,
    /// the loader's `glm_flash_kda_replay_bytes`, which the 4,096-row KDA prefill programs'
    /// 782,236,672-byte scratch holds. With `--decode-rows 128` they hold 128 rows: 642,842,624 B
    /// (`glm_flash_kda_replay_bytes_rows`), which the same scratch still holds.
    #[test]
    fn the_records_fit_the_prefill_scratch() {
        assert_eq!(replay_bytes(64, 3 * 64 * 128, DECODE_ROWS), 9_453_568);
        assert_eq!(34 * replay_bytes(64, 3 * 64 * 128, DECODE_ROWS), 321_421_312);
        assert!(34 * replay_bytes(64, 3 * 64 * 128, DECODE_ROWS) < 782_236_672);
        assert_eq!(34 * replay_bytes(64, 3 * 64 * 128, WIDE_DECODE_ROWS), 642_842_624);
        assert!(34 * replay_bytes(64, 3 * 64 * 128, WIDE_DECODE_ROWS) < 782_236_672);
    }
}

#[cfg(test)]
mod spark_session_tests {
    use super::{spark_request, spark_session_shape, DECODE_ROWS};
    use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
    use cuteafd_transport::{ExpertProtocolV2RouteEntry, ExpertV2SourceKind, SparkSessionShape};

    #[test]
    fn every_serving_wave_fits_the_layer_free_session() -> anyhow::Result<()> {
        let cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(8))?;
        for rows in [2048, 4096] {
            for bf16 in [false, true] {
                let session = spark_session_shape(&cfg, rows, bf16)?;
                for t in [1, 2, DECODE_ROWS, 128, 1024, 2048, 2072, 4095, 4096].into_iter().filter(|&t| t <= rows) {
                    for layer in [3, 6] {
                        let routes = (0..t * cfg.topk).map(|i| ExpertProtocolV2RouteEntry {
                            row_index: (i / cfg.topk) as u32, expert_id: (i % cfg.experts) as u32, gate_weight: 0.125 }).collect();
                        let request = spark_request(cfg.hidden, cfg.topk, layer, t, routes,
                            vec![0; t * if bf16 { cfg.hidden * 2 } else { cfg.hidden + cfg.hidden / 32 }],
                            ExpertV2SourceKind::Prefill, bf16)?;
                        let serving = SparkSessionShape::from_request(&request)?;
                        assert!(serving.request_wire_bytes <= session.request_wire_bytes);
                        assert!(serving.response_wire_bytes <= session.response_wire_bytes);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod packed_step_tests {
    use super::{packed_tail, packing, GlmfPlacement, Span, StepTables};
    use anyhow::{anyhow, ensure, Result};
    use std::collections::HashMap;

    /// The device as a packed pass leaves it: each KDA slot's consumed rows (its KDA state and
    /// its MLA/index pages), written by the step for every sequence before any callback.
    #[derive(Default)]
    struct Device {
        rows: HashMap<i32, Vec<u32>>,
    }

    impl Device {
        fn step(&mut self, sequences: &[(&mut GlmfPlacement, &[u32])]) {
            for (placement, tokens) in sequences {
                self.rows.entry(placement.slot).or_default().extend_from_slice(tokens);
            }
        }

        /// A decode step: it writes at the placement's length, which must be what the device holds.
        fn decode(&mut self, placement: &mut GlmfPlacement, token: u32) -> Result<()> {
            let rows = self.rows.entry(placement.slot).or_default();
            ensure!(rows.len() == placement.len && placement.kda_len == placement.len,
                "decode at {} (KDA {}) over {} rows", placement.len, placement.kda_len, rows.len());
            rows.push(token);
            placement.len += 1;
            placement.kda_len = placement.len;
            Ok(())
        }
    }

    /// Three prompts in one packed pass (the second resumed at 64 rows), the second of which fails
    /// on its own (its grammar allows no token).
    fn pass(device: &mut Device, head: impl FnMut(usize) -> Result<usize>)
        -> (Vec<GlmfPlacement>, Result<Vec<Result<()>>>, Vec<usize>) {
        let chunks: [Vec<u32>; 3] = [(0..40).collect(), (100..110).collect(), vec![7]];
        let mut placements: Vec<GlmfPlacement> = (0..3).map(|i| GlmfPlacement::new(vec![i], i as i32)).collect();
        device.rows.insert(1, (0..64).collect());
        placements[1].len = 64;
        placements[1].kda_len = 64;
        let mut called = Vec::new();
        let outcomes = {
            let mut sequences: Vec<(&mut GlmfPlacement, &[u32])> = placements.iter_mut().zip(&chunks)
                .map(|(p, c)| (p, c.as_slice())).collect();
            device.step(&sequences);
            packed_tail(&mut sequences, head, &mut |i, row| {
                assert_eq!(row, i, "each sequence gets its own head row");
                called.push(i);
                Ok(if i == 1 { Err(anyhow!("grammar allows no target token")) } else { Ok(()) })
            })
        };
        (placements, outcomes, called)
    }

    #[test]
    fn a_member_that_fails_alone_leaves_its_neighbours_to_finish_and_decode() {
        let mut device = Device::default();
        let (mut placements, outcomes, called) = pass(&mut device, Ok);
        // Every callback ran; the failure is the second member's alone, reported afterwards.
        assert_eq!(called, [0, 1, 2]);
        let outcomes = outcomes.unwrap();
        assert_eq!(outcomes.iter().map(Result::is_ok).collect::<Vec<_>>(), [true, false, true]);
        assert_eq!(outcomes[1].as_ref().unwrap_err().to_string(), "grammar allows no target token");
        // Every placement, the failed one's too, matches what the step wrote.
        for p in &placements {
            assert_eq!((p.len, p.kda_len), (device.rows[&p.slot].len(), device.rows[&p.slot].len()), "slot {}", p.slot);
        }
        assert_eq!(placements.iter().map(|p| p.len).collect::<Vec<_>>(), [40, 74, 1]);
        // The healthy members decode on top of their own rows, and only those.
        for token in [900, 901] {
            device.decode(&mut placements[0], token).unwrap();
            device.decode(&mut placements[2], token + 10).unwrap();
        }
        assert_eq!(device.rows[&0], (0..40).chain([900, 901]).collect::<Vec<_>>());
        assert_eq!(device.rows[&2], [7, 910, 911]);
        // The failed member's caller releases it: a fresh placement over a reset slot starts clean.
        device.rows.remove(&1);
        let mut fresh = GlmfPlacement::new(vec![1], 1);
        device.decode(&mut fresh, 5).unwrap();
    }

    #[test]
    fn a_shared_failure_ends_the_pass_with_every_placement_where_the_step_left_it() {
        let mut device = Device::default();
        let (placements, outcomes, called) = pass(&mut device,
            |i| if i == 2 { Err(anyhow!("head failed")) } else { Ok(i) });
        // The head's failure is the pass's: it ends it (every member fails and is released).
        assert_eq!(outcomes.unwrap_err().to_string(), "head failed");
        assert_eq!(called, [0, 1]);
        for p in &placements {
            assert_eq!((p.len, p.kda_len), (device.rows[&p.slot].len(), device.rows[&p.slot].len()), "slot {}", p.slot);
        }
    }

    #[test]
    fn a_step_of_one_sequence_runs_every_per_sequence_program_once_over_all_rows() {
        // Decode, verify, serial and lane prefill steps carry no segments: one span of every row,
        // so each per-sequence launch gets the whole step's rows from row 0, as before packing.
        for rows in [1, 7, 64, 127, 4096] {
            let tables = StepTables { kv_slots: vec![0; rows], ..Default::default() };
            assert_eq!(tables.spans(), [Span { first: 0, rows }]);
        }
    }

    #[test]
    fn a_packed_step_runs_them_once_per_sequence_over_its_own_rows() {
        let limits = packing::Limits { rows: 4096, chunk_rows: 511, table_pages: 2048, table_pool_pages: 512,
            taps: Some(2048), dense_context: 2051, max_context: 131_072 };
        let segments = packing::plan(&[(0, 40), (2100, 100), (0, 1)], &limits).unwrap();
        let tables = StepTables { kv_slots: vec![0; 141], segments, ..Default::default() };
        assert_eq!(tables.spans(), [Span { first: 0, rows: 40 }, Span { first: 40, rows: 100 },
            Span { first: 140, rows: 1 }]);
    }
}

#[cfg(test)]
mod decode_extent_tests {
    use super::*;
    use crate::shared::decode_graph::resolve_decode_graph_buckets;

    #[test]
    fn step_tables_padded_to_appends_masked_sentinels_without_mutating_live_rows() -> Result<()> {
        let base = StepTables {
            decode: true,
            positions: vec![10, 20, 30],
            kv_slots: vec![100, 200, 300],
            kda_slots: vec![1, 2, 3],
            seq_first: vec![0, 1, 2],
            pool_slots: vec![-1, 7, -1],
            cache_lengths: vec![2, 5, 7],
            page_table: vec![1, 2, 3, 4, 5, 6],
            pool_table: vec![9, 10, 11],
            page_stride: 2,
            pool_stride: 1,
            pool_width: 1,
            long: false,
            spec: true,
            ..Default::default()
        };
        let padded = base.padded_to(8)?;
        assert_eq!(padded.positions.len(), 8);
        assert_eq!(&padded.positions[..3], &[10, 20, 30]);
        assert_eq!(&padded.positions[3..], &[-1; 5]);
        assert_eq!(&padded.kv_slots[3..], &[-1; 5]);
        assert_eq!(&padded.kda_slots[3..], &[-1; 5]);
        assert_eq!(&padded.seq_first[3..], &[3, 4, 5, 6, 7]);
        assert_eq!(&padded.pool_slots[3..], &[-1; 5]);
        assert_eq!(&padded.cache_lengths[3..], &[0; 5]);
        assert_eq!(padded.page_table.len(), 8 * 2);
        assert_eq!(&padded.page_table[6..], &[0; 10]);
        assert_eq!(padded.pool_table.len(), 8);
        assert_eq!(&padded.pool_table[3..], &[0; 5]);
        assert!(base.padded_to(2).is_err());
        check_decode_slots(padded.kda_slots.iter().copied())?;
        check_bucket_thresholds(zero_waste_row_buckets(64), &glmf_projection_thresholds(64))?;
        check_bucket_thresholds(zero_waste_row_buckets(128), &glmf_projection_thresholds(128))?;
        Ok(())
    }

    #[test]
    fn declared_decode_extent_matches_mhc_and_route_transfers() {
        for rows in [64, 128] {
            for hidden in [4096, 6144] {
                let residual = rows * HC * hidden * 2;
                let partial_f32 = rows * hidden * 4;
                let projection = rows * hidden * 2;
                assert_eq!(decode_peer_bytes(rows, hidden),
                    [residual, partial_f32, projection].into_iter().max().unwrap());
                let routes = PackedRoutes::new(rows, 8);
                assert_eq!(routes.bytes, (routes.weights + routes.section).next_multiple_of(16));
            }
        }
    }

    #[test]
    fn glmf_decode_graph_buckets_gates_threshold_checks_and_use_graphs_contract() -> Result<()> {
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        let buckets = zero_waste_row_buckets(64);
        let straddling = |b: &[usize]| -> Result<()> {
            let mut thresholds = glmf_projection_thresholds(64);
            thresholds.push(ProjectionThreshold { name: "dense_trellis", skinny_rows: 24 });
            check_bucket_thresholds(b, &thresholds)
        };
        let malformed = |_b: &[usize]| -> Result<()> { anyhow::bail!("malformed decode_route_thresholds") };
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(64));
        let empty_req = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());

        for use_graphs in [true, false] {
            assert!(!resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::Off, use_graphs, buckets,
                || panic!("Off must not check missing programs"),
                |_| panic!("Off must not run threshold checks"),
            )?);
        }
        assert!(!resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::Auto, false, buckets,
            || panic!("!use_graphs must short-circuit before missing check"),
            |_| panic!("!use_graphs must short-circuit before threshold check"),
        )?);
        let err = resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::On, false, buckets, empty_req, aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("--decode-graphs true"), "{err:#}");

        for bad in [straddling as fn(&[usize]) -> Result<()>, malformed] {
            assert!(!resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::Auto, true, buckets, empty_req, bad)?);
            let err = resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::On, true, buckets, empty_req, bad).unwrap_err();
            assert!(err.to_string().contains("--decode-graph-buckets on:"), "{err:#}");
        }

        // Verify per-topology GLMF native ABI symbol requirements stay minimal and exact.
        let tp1_moe = glmf_live_decode_abi_requirements(true, 1, false, false, true);
        assert_eq!(tp1_moe.symbols(), vec![
            cuteafd_ffi::LiveDecodeAbiSymbol::RouterSelect,
            cuteafd_ffi::LiveDecodeAbiSymbol::EmbedGatherBf16,
        ]);
        let tp2_core_tp2_experts = glmf_live_decode_abi_requirements(true, 2, true, true, true);
        assert_eq!(tp2_core_tp2_experts.symbols(), vec![
            cuteafd_ffi::LiveDecodeAbiSymbol::RouterSelect,
            cuteafd_ffi::LiveDecodeAbiSymbol::AddTp2Shared,
            cuteafd_ffi::LiveDecodeAbiSymbol::RtxTp2Partial,
            cuteafd_ffi::LiveDecodeAbiSymbol::PeerAddBf16,
            cuteafd_ffi::LiveDecodeAbiSymbol::LoadNarrowF32Bf16,
            cuteafd_ffi::LiveDecodeAbiSymbol::Bf16F32Add,
        ]);

        assert!(resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::Auto, true, buckets, empty_req, aligned)?);
        assert!(resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::On, true, buckets, empty_req, aligned)?);
        Ok(())
    }

    #[test]
    fn bf16_attention_needs_its_live_twin_and_nvfp4_dense_rejects_even_if_its_name_exists() -> Result<()> {
        use crate::shared::memory::{DeviceAllocation, device::{Allocation, Device}};
        use crate::shared::native_attention::NativeAttentionWeights;
        use crate::shared::placement::layers::AttentionShare;
        use cuteafd_loader_placement::{formats::native_attention::NativeLayout, formats::trellis_core::CoreSplit};
        use serde_json::json;
        use std::collections::{BTreeMap, HashMap};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 24)?;
        let device = Device { library: &library, id: 0 };

        // Register a program table that explicitly contains BOTH `draft_bf16_k4096_n4096_live`
        // AND `glmf_nvfp4_dense_live` (plus every real *_live stage/common program needed).
        let dummy_entry = |name: &str| json!({
            "name": name, "capacity_rows": 64,
            "pointers": [{"name": "x"}, {"name": "live_rows_ptr"}],
            "scalars": [{"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": {"live_rows": true},
        });
        let entries = vec![
            dummy_entry("draft_bf16_k4096_n4096_live"),
            dummy_entry("glmf_nvfp4_dense_live"),
            dummy_entry("glmf_mhc_pre_live"),
            dummy_entry("glmf_mhc_post_live"),
            dummy_entry("glmf_mhc_post_pre_m64_live"),
            dummy_entry("glmf_head_live"),
            dummy_entry("glmf_add_live"),
            dummy_entry("glmf_stage_kda_core_m64_live"),
            dummy_entry("glmf_kda_m64_live"),
            dummy_entry("glmf_ffn_i12288_m64_live"),
            dummy_entry("glmf_stage_fp8_linear_k4096_n4096_m64_live"),
        ];
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;

        let base_caps = LiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            decode_rows: 64,
            ranks: 1,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            kda_state: KdaState::F32,
            kda_output_shard: false,
            kda_fp32_partials: false,
            index_cache: IndexCache::Keys,
            context_split: false,
        };
        let eval = |layer: &GlmfLayer<'_>| -> LiveDecodeRequirements {
            evaluate_live_decode_requirements(&base_caps, std::iter::once(layer), &programs, [])
        };

        let buckets = zero_waste_row_buckets(64);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(64));

        // 1. BF16 attention projection: eligible with its exported twin, refused by name without it.
        let bf16_alloc = DeviceAllocation::from_allocation(Allocation::new(device, 64, crate::shared::memory::TEST)?);
        let mut attn_native = BTreeMap::new();
        attn_native.insert("self_attn.q_proj".to_string(), NativeAttentionWeights {
            layout: NativeLayout {
                stem: "model.layers.0.self_attn.q_proj".into(),
                shape: [4096, 4096],
                split: CoreSplit::Output,
                rank: 0,
                ranks: 1,
                fp8: false,
            },
            values: bf16_alloc,
            scales: None,
        });
        let bf16_layer = GlmfLayer::for_live_admission_test(
            GlmNextAttention::Kda, true, false, AttentionShare::Whole, HashMap::new(), attn_native,
        );
        let req = eval(&bf16_layer);
        assert!(req.ineligible.is_empty() && req.missing.is_empty(), "{req:?}");
        let mut other = bf16_layer;
        other.attention_native.get_mut("self_attn.q_proj").unwrap().layout.shape = [512, 4096];
        let lacking = || eval(&other);
        assert_eq!(lacking().missing, vec!["draft_bf16_k4096_n512_live"]);
        assert!(!resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::Auto, true, buckets, lacking, aligned)?);
        let err = resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::On, true, buckets, lacking, aligned).unwrap_err();
        assert!(err.to_string().contains("draft_bf16_k4096_n512_live"), "{err:#}");

        // 2. NVFP4 dense FFN: rejected with honest dispatcher ineligibility reason
        //    EVEN THOUGH `glmf_nvfp4_dense_live` exists in `programs`!
        let mut operands = HashMap::new();
        operands.insert("nvfp4_w1", DeviceAllocation::from_allocation(Allocation::new(device, 64, crate::shared::memory::TEST)?));
        let nvfp4_layer = GlmfLayer::for_live_admission_test(
            GlmNextAttention::Kda, true, false, AttentionShare::Whole, operands, BTreeMap::new(),
        );
        let req = eval(&nvfp4_layer);
        assert_eq!(req.ineligible, vec!["NVFP4 dense FFN has no *_live dispatcher"]);
        assert!(req.missing.is_empty(), "must not ask for glmf_nvfp4_dense_live: {:?}", req.missing);
        assert!(!resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::Auto, true, buckets, || eval(&nvfp4_layer), aligned)?);
        let err = resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::On, true, buckets, || eval(&nvfp4_layer), aligned).unwrap_err();
        assert!(err.to_string().contains("NVFP4 dense FFN has no *_live dispatcher"), "{err:#}");
        assert!(!err.to_string().contains("glmf_nvfp4_dense_live"), "{err:#}");

        // 3. Control: FP8 attention_native projection IS eligible when its real *_live program exists.
        let fp8_alloc = DeviceAllocation::from_allocation(Allocation::new(device, 64, crate::shared::memory::TEST)?);
        let mut fp8_native = BTreeMap::new();
        fp8_native.insert("self_attn.q_proj".to_string(), NativeAttentionWeights {
            layout: NativeLayout {
                stem: "model.layers.0.self_attn.q_proj".into(),
                shape: [4096, 4096],
                split: CoreSplit::Output,
                rank: 0,
                ranks: 1,
                fp8: true,
            },
            values: fp8_alloc,
            scales: None,
        });
        let fp8_layer = GlmfLayer::for_live_admission_test(
            GlmNextAttention::Kda, true, false, AttentionShare::Whole, HashMap::new(), fp8_native,
        );
        let req = eval(&fp8_layer);
        assert!(req.ineligible.is_empty(), "{:?}", req.ineligible);
        assert!(req.missing.is_empty(), "{:?}", req.missing);
        assert!(resolve_decode_graph_buckets("glm5_flash", DecodeGraphBuckets::On, true, buckets, || eval(&fp8_layer), aligned)?);

        // 4. Production merge path: missing native ABI + core-rank requirements merge and
        //    deduplicate cleanly into the named `ineligible` / `missing` buckets without swapping.
        let no_abi_caps = LiveDecodeCaps {
            missing_live_decode_abi: vec!["cuteafd_router_select_live"],
            ..base_caps
        };
        let merged = evaluate_live_decode_requirements(
            &no_abi_caps,
            std::iter::once(&fp8_layer),
            &programs,
            [
                LiveDecodeRequirements {
                    ineligible: vec!["second reason".into(), "first reason".into()],
                    missing: vec!["dense_trellis_k6_fused_k8_missing_live".into()],
                },
                LiveDecodeRequirements {
                    ineligible: vec!["second reason".into()],
                    missing: vec!["dense_trellis_k6_fused_k8_missing_live".into()],
                },
            ],
        );
        assert_eq!(merged.ineligible, vec!["first reason", "second reason"]);
        assert_eq!(merged.missing, vec![
            "dense_trellis_k6_fused_k8_missing_live",
            "libcuteafd_native.so:cuteafd_router_select_live",
        ]);
        Ok(())
    }

    #[test]
    fn multi_peer_all_dense_local_with_peer_moe_requires_moe_live_programs() -> Result<()> {
        use crate::shared::placement::layers::AttentionShare;
        use serde_json::json;
        use std::collections::{BTreeMap, HashMap};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;

        let dummy_entry = |name: &str| json!({
            "name": name, "capacity_rows": 64,
            "pointers": [{"name": "x"}, {"name": "live_rows_ptr"}],
            "scalars": [{"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": {"live_rows": true},
        });
        let dense_entries = vec![
            dummy_entry("glmf_mhc_pre_live"),
            dummy_entry("glmf_mhc_post_live"),
            dummy_entry("glmf_mhc_post_pre_m64_live"),
            dummy_entry("glmf_head_live"),
            dummy_entry("glmf_add_live"),
            dummy_entry("glmf2_kda_m64_live"),
            dummy_entry("glmf2_ffn_i6144_m64_live"),
            dummy_entry("glmf2_ffn_i1024_m64_live"),
        ];
        fixture.register_programs(&library, &dense_entries)?;
        let dense_programs = library.programs()?.with_manifest_value(json!({"programs": dense_entries}))?;

        let caps = LiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            decode_rows: 64,
            ranks: 2,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            kda_state: KdaState::F32,
            kda_output_shard: false,
            kda_fp32_partials: false,
            index_cache: IndexCache::Keys,
            context_split: false,
        };
        let local_layers = vec![GlmfLayer::for_live_admission_test(
            GlmNextAttention::Kda, true, true, AttentionShare::Split, HashMap::new(), BTreeMap::new(),
        )];
        let peer_layers = vec![GlmfLayer::for_live_admission_test(
            GlmNextAttention::Kda, false, true, AttentionShare::Split, HashMap::new(), BTreeMap::new(),
        )];

        let buckets = zero_waste_row_buckets(64);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(64));

        // All-dense local shard alone does not require MoE *_live programs.
        let local_only = evaluate_live_decode_requirements(
            &caps, shard_layers(&local_layers, None), &dense_programs, [],
        );
        assert!(local_only.ineligible.is_empty(), "{:?}", local_only.ineligible);
        assert!(local_only.missing.is_empty(), "{:?}", local_only.missing);

        // With a peer holding MoE layers over the shared Programs catalog, both MoE *_live
        // programs are required and reported missing when absent.
        let multi_peer = evaluate_live_decode_requirements(
            &caps, shard_layers(&local_layers, Some(&peer_layers)), &dense_programs, [],
        );
        assert!(multi_peer.ineligible.is_empty(), "{:?}", multi_peer.ineligible);
        assert_eq!(multi_peer.missing, vec![
            "glmf_expert_input_quant_live",
            "glmf_router_scores_live",
        ]);
        assert!(!resolve_decode_graph_buckets(
            "glm5_flash",
            DecodeGraphBuckets::Auto,
            true,
            buckets,
            || evaluate_live_decode_requirements(
                &caps, shard_layers(&local_layers, Some(&peer_layers)), &dense_programs, [],
            ),
            aligned,
        )?);
        let err = resolve_decode_graph_buckets(
            "glm5_flash",
            DecodeGraphBuckets::On,
            true,
            buckets,
            || evaluate_live_decode_requirements(
                &caps, shard_layers(&local_layers, Some(&peer_layers)), &dense_programs, [],
            ),
            aligned,
        ).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("glmf_expert_input_quant_live") && msg.contains("glmf_router_scores_live"), "{msg}");

        // Once both MoE *_live programs exist in the shared catalog, multi-peer evaluation succeeds.
        let mut full_entries = dense_entries;
        full_entries.push(dummy_entry("glmf_router_scores_live"));
        full_entries.push(dummy_entry("glmf_expert_input_quant_live"));
        fixture.register_programs(&library, &full_entries)?;
        let full_programs = library.programs()?.with_manifest_value(json!({"programs": full_entries}))?;
        let ready = evaluate_live_decode_requirements(
            &caps, shard_layers(&local_layers, Some(&peer_layers)), &full_programs, [],
        );
        assert!(ready.ineligible.is_empty(), "{:?}", ready.ineligible);
        assert!(ready.missing.is_empty(), "{:?}", ready.missing);
        assert!(resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::Auto, true, buckets,
            || evaluate_live_decode_requirements(
                &caps, shard_layers(&local_layers, Some(&peer_layers)), &full_programs, [],
            ),
            aligned,
        )?);
        Ok(())
    }

    #[test]
    fn spark_decode_chunks_at_handoff_cap_and_offsets_row_descriptors() -> Result<()> {
        for rows in [1, 16, 63, 64, 65, 80, 127, 128] {
            let decode = spark_handoff_chunks(true, rows, 64)?.collect::<Vec<_>>();
            assert_eq!(decode.len(), rows.div_ceil(64));
            assert!(decode.iter().all(|range| (1..=64).contains(&range.len())));
            assert_eq!(decode.iter().cloned().flatten().collect::<Vec<_>>(), (0..rows).collect::<Vec<_>>());
            let prefill = spark_handoff_chunks(false, rows, 64)?.collect::<Vec<_>>();
            assert_eq!(prefill, [0..rows]);
        }
        assert!(spark_handoff_chunks(true, 0, 64).is_err());
        assert!(spark_handoff_chunks(true, 16, 0).is_err());
        let routes = vec![ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 0, gate_weight: 1.0 }; 64 * 8];
        let wire = bytes::Bytes::from(vec![0u8; 64 * (4096 + 4096 / 32)]);
        let request = spark_request_bytes(4096, 8, 5, 64, 64, routes, wire, ExpertV2SourceKind::Decode, false)?;
        assert_eq!(request.rows.len(), 64);
        assert_eq!(request.rows[0].row_id, 64);
        assert_eq!(request.rows[0].token_position, 64);
        assert_eq!(request.rows[0].route_offset, 0);
        assert_eq!(request.rows[63].row_id, 127);
        assert_eq!(request.rows[63].route_offset, 63 * 8);
        Ok(())
    }

    #[test]
    fn buckets_qualified_for_gates_wide_two_gpu_auto() {
        assert!(GlmfEngine::buckets_qualified_for(1, 64));
        assert!(GlmfEngine::buckets_qualified_for(1, 128));
        assert!(GlmfEngine::buckets_qualified_for(2, 64));
        assert!(!GlmfEngine::buckets_qualified_for(2, 128));
    }

    #[test]
    fn tp2_missing_trellis_output_live_disables_auto_and_fails_on_at_startup() -> Result<()> {
        use crate::shared::placement::layers::AttentionShare;
        use serde_json::json;
        use std::collections::{BTreeMap, HashMap};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let dummy = |name: &str| json!({
            "name": name, "capacity_rows": 64,
            "pointers": [{"name": "x"}, {"name": "live_rows_ptr"}],
            "scalars": [{"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": {"live_rows": true},
        });
        let entries = vec![
            dummy("glmf_mhc_pre_live"),
            dummy("glmf_mhc_post_live"),
            dummy("glmf_mhc_post_pre_m64_live"),
            dummy("glmf_head_live"),
            dummy("glmf_add_live"),
            dummy("glmf2_kda_m64_live"),
            dummy("glmf2_ffn_i6144_m64_live"),
        ];
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        let caps = LiveDecodeCaps {
            missing_live_decode_abi: Vec::new(),
            decode_rows: 64,
            ranks: 2,
            dense_intermediate: 12288,
            moe_intermediate: 2048,
            kda_state: KdaState::F32,
            kda_output_shard: false,
            kda_fp32_partials: false,
            index_cache: IndexCache::Keys,
            context_split: false,
        };
        let layer = GlmfLayer::for_live_admission_test(
            GlmNextAttention::Kda, true, true, AttentionShare::Split, HashMap::new(), BTreeMap::new(),
        );
        let buckets = zero_waste_row_buckets(64);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(64));

        // Simulate both TP2 ranks reporting missing `dense_trellis_k6_trellis_output_n4096_bf16_live`.
        let missing_twin = "dense_trellis_k6_trellis_output_n4096_bf16_live";
        let core_missing = || [
            LiveDecodeRequirements { ineligible: Vec::new(), missing: vec![missing_twin.into(), missing_twin.into()] },
            LiveDecodeRequirements { ineligible: Vec::new(), missing: vec![missing_twin.into()] },
        ];
        let evaluated = evaluate_live_decode_requirements(&caps, std::iter::once(&layer), &programs, core_missing());
        assert!(evaluated.ineligible.is_empty());
        assert_eq!(evaluated.missing, vec![missing_twin]);
        assert!(!resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::Auto, true, buckets,
            || evaluate_live_decode_requirements(&caps, std::iter::once(&layer), &programs, core_missing()),
            aligned,
        )?);
        let err = resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::On, true, buckets,
            || evaluate_live_decode_requirements(&caps, std::iter::once(&layer), &programs, core_missing()),
            aligned,
        ).unwrap_err();
        assert!(err.to_string().contains(missing_twin), "{err:#}");
        Ok(())
    }
}
