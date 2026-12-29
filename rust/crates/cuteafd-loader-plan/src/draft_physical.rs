//! Checkpoint-native standard GQA DFlash owners; graph/program memory is opaque.
use crate::{
    draft_representation::{
        gqa_matrix_storage, GlmDraftCapacity, GlmDraftGeometry, GlmDraftRepresentation,
        GlmDraftRuntimeLayout, GqaMatrixKind, GqaMatrixStorage,
    },
};
use anyhow::{ensure, Context, Result};
use std::path::Path;

/// Context entries each draft layer attends to (the checkpoint's sliding window).
pub const RING: usize = 2048;
/// Tapped rows one target step keeps (a prefill chunk's tail, or a verify step).
pub const TAP_ROWS: usize = RING;

/// Bytes of one request's ring in one K or V plane of a layer, of which a card has `kv_heads` heads.
pub fn ring_plane_bytes(kv: impl Into<cuteafd_core::WindowedPlaneKvLayout>, kv_heads: usize, head_dim: usize) -> usize {
    RING * kv.into().plane_record_bytes(kv_heads, head_dim)
}

/// Bytes that the rings of the DFlash2 drafter of `config` take in a prefix mark, on each of the `cards` that it is
/// split over (its lead card first). None for a drafter whose context no mark keeps.
pub fn prefix_ring_bytes(config: &serde_json::Value, kv: impl Into<cuteafd_core::WindowedPlaneKvLayout>, cards: usize)
    -> Result<[u64; 2]> {
    if crate::draft_representation::is_dspark(config) { return Ok([0; 2]); }
    let bytes = GlmDflashConfig::from_value(config)?.for_tp(cards)?.ring_bytes(kv);
    Ok(if cards == 2 { [bytes; 2] } else { [bytes, 0] })
}
#[derive(Debug, Clone, serde::Deserialize)]
struct RawConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    sliding_window: usize,
    vocab_size: usize,
    /// Newer configs nest the base in `rope_parameters`; others keep a flat `rope_theta`.
    #[serde(default)]
    rope_parameters: Option<RawRope>,
    #[serde(default)]
    rope_theta: Option<f64>,
    dflash_config: RawDflash,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawRope {
    rope_theta: f64,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawDflash {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
    #[serde(default)]
    selector_softcap_mode: Option<String>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    output_multiplier: Option<f32>,
}

/// The checkpoint's names for the tensors that differ between DFlash2 layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftTensorNames {
    /// `DFlash2DraftModel`: Qwen3 layer names.
    Qwen3,
    /// Native DFlash2 parameter names (`DFlash2DraftLfm3`).
    Native,
}

impl DraftTensorNames {
    /// `[q norm, k norm, attention output, MLP gate, MLP up, MLP down]` below `self_attn.` and `mlp.`.
    fn stems(self) -> [&'static str; 6] {
        match self {
            Self::Qwen3 => ["q_norm", "k_norm", "o_proj", "gate_proj", "up_proj", "down_proj"],
            Self::Native => ["q_layernorm", "k_layernorm", "out_proj", "w1", "w3", "w2"],
        }
    }
}

/// The drafter geometry the kernels are written for, read from `config.json`.
#[derive(Debug, Clone)]
pub struct GlmDflashConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub theta: f32,
    pub block: usize,
    pub group: usize,
    pub mask_token: u32,
    pub rank: usize,
    pub taps: Vec<usize>,
    pub vocab: usize,
    /// The sliding window (the ring's length).
    pub window: usize,
    /// Mask each block row's context to its own window (upstream's
    /// `|p - q| < window`); off, every block row sees the last `window`
    /// context entries (the GLM 5.3 port's measured behavior).
    pub row_window: bool,
    /// Every block row is a prediction (dSpark's anchor-as-first: `block`
    /// drafts); off, the anchor row only carries context (`block - 1`).
    pub sample_from_anchor: bool,
    /// The selector applies this cap to the corrected score, not the unary logit.
    pub post_selector_softcap: Option<f32>,
    /// Optional multiplicative scale on target vocabulary-head logits (`dflash_config.output_multiplier`).
    /// Non-unit values (`!= 1.0`) require `TargetProjection::Native` + `TargetHead::Launch` so the
    /// target head applies the multiplier before top-k / selector correction; the shared BF16 head
    /// path fails closed via [`Self::require_bf16_head_supported`].
    pub head_logit_multiplier: Option<f32>,
    /// Block row r attends to block rows 0..=r only ([`crate::formats::dflash::block_causal`]).
    pub causal: bool,
    pub names: DraftTensorNames,
    /// The checkpoint rotates the pairs (2i, 2i + 1) of a head (`rope_is_neox_style: false`). The kernels rotate
    /// (i, i + head_dim / 2), so the loader stores each head's even dimensions first, then the odd
    /// ([`Self::rope_source`]): q.k and the head's RMS are the same sums in another order.
    pub interleaved_rope: bool,
}

/// Validate the BF16 programs bound by a GLM drafter at its largest launch.
pub fn validate_projection_programs(manifest: &serde_json::Value, shapes: &[(usize, usize)],
    capacity: GlmDraftCapacity, decode_rows: usize) -> Result<()> {
    let rows = TAP_ROWS.max(capacity.block_rows).max(decode_rows);
    for &(k, n) in shapes {
        cuteafd_ffi::draft_projection::validate_package_geometry(manifest, k, n, rows)
            .with_context(|| format!("drafter requires draft_bf16_k{k}_n{n} for {rows} rows"))?;
    }
    Ok(())
}

/// Flash uses a whole block dSpark or a whole/head-split GQA DFlash2.
pub fn flash_bf16_projection_shapes(config: &serde_json::Value, representation: GlmDraftRepresentation,
    tp2: bool) -> Result<Vec<(usize, usize)>> {
    if crate::draft_representation::is_dspark(config) {
        let cfg = crate::formats::block_dspark::BlockDsparkConfig::from_json(config)?;
        Ok(cfg.linked_projections(representation.into()).into_iter().map(|(_, k, n)| (k, n)).collect())
    } else {
        Ok(GlmDflashConfig::from_value(config)?.for_tp(if tp2 { 2 } else { 1 })?.bf16_projection_shapes(representation))
    }
}

impl GlmDflashConfig {
    /// Bytes of one request's rings: K and V of every layer.
    pub fn ring_bytes(&self, kv: impl Into<cuteafd_core::WindowedPlaneKvLayout>) -> u64 {
        (2 * self.layers * ring_plane_bytes(kv, self.kv_heads, self.head_dim)) as u64
    }

    /// GQA heads, retained KV and MLP neurons are independent rank-local owners.
    pub fn for_tp(&self, ranks: usize) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && self.heads % ranks == 0
            && self.kv_heads % ranks == 0 && self.intermediate % ranks == 0,
            "DFlash head/MLP geometry cannot split across {ranks} ranks");
        Ok(Self { heads: self.heads / ranks, kv_heads: self.kv_heads / ranks,
            intermediate: self.intermediate / ranks, ..self.clone() })
    }

    pub fn read(snapshot: &Path) -> Result<Self> {
        Self::from_value(&serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?)
    }

    pub fn from_value(value: &serde_json::Value) -> Result<Self> {
        let value = crate::formats::dflash::flat_config(value)?;
        let causal = crate::formats::dflash::block_causal(&value)?;
        let raw: RawConfig = serde_json::from_value(value.into_owned())
            .context("parsing the DFlash2 config.json")?;
        let d = &raw.dflash_config;
        ensure!(matches!(raw.head_dim, 128 | 64) && raw.num_key_value_heads > 0
            && raw.num_attention_heads % raw.num_key_value_heads == 0
            && (raw.num_attention_heads / raw.num_key_value_heads).checked_mul(d.block_size).is_some_and(|rows| rows <= 64),
            "DFlash2 kernels take 128- or 64-wide heads and at most 64 queries per kv head and block \
             (got {} heads, {} kv, block {})", raw.num_attention_heads, raw.num_key_value_heads, d.block_size);
        ensure!(raw.num_hidden_layers > 0, "DFlash2 must have at least one layer");
        // No record takes more than 4 bytes a value, so the sizes of the rings ([`Self::ring_bytes`]) cannot overflow.
        ensure!([raw.num_key_value_heads, raw.head_dim, 2 * 4 * RING].into_iter()
            .try_fold(raw.num_hidden_layers, usize::checked_mul).is_some(),
            "the ring sizes of {} DFlash2 layers with {} kv heads overflow", raw.num_hidden_layers, raw.num_key_value_heads);
        ensure!(d.conv_kernel_size == 2 && d.selector_rank == 256 && d.selector_top_k == 16,
            "DFlash2 kernels take two-tap convolutions and a rank-256 top-16 selector");
        ensure!(raw.sliding_window == RING, "DFlash2 window {} (the ring holds {RING})", raw.sliding_window);
        if let Some(cap) = d.final_logit_softcapping {
            ensure!(cap.is_finite() && cap > 0.0,
                "DFlash2 final_logit_softcapping must be positive and finite, got {cap}");
        }
        if let Some(mult) = d.output_multiplier {
            ensure!(mult.is_finite() && mult > 0.0,
                "DFlash2 output_multiplier must be positive and finite, got {mult}");
        }
        let post_selector_softcap = match d.selector_softcap_mode.as_deref() {
            None | Some("before_correction") => None,
            Some("after_correction") => Some(d.final_logit_softcapping
                .filter(|cap| cap.is_finite() && *cap > 0.0)
                .context("DFlash2 after_correction requires positive final_logit_softcapping")?),
            Some(mode) => anyhow::bail!("unsupported DFlash2 selector_softcap_mode {mode}"),
        };
        Ok(Self {
            hidden: raw.hidden_size,
            intermediate: raw.intermediate_size,
            layers: raw.num_hidden_layers,
            heads: raw.num_attention_heads,
            kv_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            eps: raw.rms_norm_eps as f32,
            theta: raw.rope_parameters.as_ref().map(|r| r.rope_theta).or(raw.rope_theta)
                .context("DFlash2 config lacks rope_parameters.rope_theta and rope_theta")? as f32,
            block: d.block_size,
            group: d.conv_group_size,
            mask_token: d.mask_token_id,
            rank: d.selector_rank,
            taps: d.target_layer_ids.clone(),
            vocab: raw.vocab_size,
            window: raw.sliding_window,
            row_window: false,
            sample_from_anchor: false,
            post_selector_softcap,
            head_logit_multiplier: d.output_multiplier,
            causal,
            names: DraftTensorNames::Qwen3,
            interleaved_rope: false,
        })
    }

    pub fn read_native(snapshot: &Path, mask_token: u32) -> Result<Self> {
        Self::from_native_value(&serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?, mask_token)
    }

    /// A native DFlash2 `config.json` (`DFlash2DraftLfm3`): the drafter's keys are at the root beside the layer's,
    /// and the block is masked with a target token the config does not name (`mask_token`, the target's pad
    /// token). Every context row is visible to the block; the ring keeps the last [`RING`].
    pub fn from_native_value(value: &serde_json::Value, mask_token: u32) -> Result<Self> {
        use serde_json::json;
        ensure!(value["dflash_config"].is_null() && value["native_model_kwargs"].is_object(),
            "not a native DFlash2 config.json");
        let field = |name: &str| -> Result<&serde_json::Value> {
            let v = &value[name];
            ensure!(!v.is_null(), "native DFlash2 config.json lacks {name}");
            ensure!(value["native_model_kwargs"][name].is_null() || value["native_model_kwargs"][name] == *v,
                "native DFlash2 config.json disagrees with its native_model_kwargs on {name}");
            Ok(v)
        };
        let block = field("block_size")?.as_u64().context("block_size")?;
        ensure!(value["verified_anchor_tokens"] == 1 && value["prediction_tokens"].as_u64() == Some(block - 1),
            "native DFlash2 blocks are one verified anchor and block_size - 1 predictions");
        let interleaved_rope = match value["rope_is_neox_style"].as_bool() {
            Some(neox) => !neox,
            None => anyhow::bail!("native DFlash2 config.json lacks rope_is_neox_style"),
        };
        let mut own = serde_json::Map::new();
        for name in ["block_size", "conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k",
            "target_layer_ids"] {
            own.insert(name.into(), field(name)?.clone());
        }
        own.insert("mask_token_id".into(), mask_token.into());
        let mut flat = serde_json::Map::new();
        for name in ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "vocab_size", "rope_theta"] {
            flat.insert(name.into(), field(name)?.clone());
        }
        flat.insert("rms_norm_eps".into(), field("norm_eps")?.clone());
        flat.insert("sliding_window".into(), json!(RING));
        flat.insert("dflash_config".into(), own.into());
        Ok(Self { names: DraftTensorNames::Native, interleaved_rope, ..Self::from_value(&flat.into())? })
    }

    /// Where element `i` of a `head_dim`-wide head comes from in the checkpoint's q/k rows and norms.
    pub fn rope_source(&self, i: usize) -> usize {
        let half = self.head_dim / 2;
        if !self.interleaved_rope { i } else if i < half { 2 * i } else { 2 * (i - half) + 1 }
    }

    /// The q/k projections and the q/k norm vectors the loader stores in [`Self::rope_source`] order, by checkpoint
    /// name; `None` when the checkpoint already has the kernels' order.
    pub fn rope_ordered(&self) -> Option<(Vec<String>, Vec<String>)> {
        if !self.interleaved_rope { return None; }
        let [q_norm, k_norm, ..] = self.names.stems();
        let layers = || (0..self.layers).map(|l| format!("layers.{l}.self_attn"));
        Some((layers().flat_map(|a| [format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight")]).collect(),
            layers().flat_map(|a| [format!("{a}.{q_norm}.weight"), format!("{a}.{k_norm}.weight")]).collect()))
    }

    /// Fail closed when the shared BF16 head path (`TargetProjection::Bf16` / `TargetHead::Bf16*`)
    /// cannot apply this checkpoint's `dflash_config.output_multiplier`.
    pub fn require_bf16_head_supported(&self) -> Result<()> {
        if let Some(mult) = self.head_logit_multiplier {
            ensure!(
                mult == 1.0,
                "DFlash2 shared BF16 head path does not support non-unit dflash_config.output_multiplier={mult}; \
                 use TargetProjection::Native + TargetHead::Launch so the target head applies its multiplier"
            );
        }
        Ok(())
    }

    pub fn mla(cfg: &crate::formats::dflash::MlaDflashConfig) -> Self {
        Self { hidden: cfg.mla.hidden, intermediate: cfg.intermediate, layers: cfg.windows.len(),
            heads: cfg.mla.heads, kv_heads: cfg.mla.heads, head_dim: cfg.mla.nope + cfg.mla.rope,
            eps: cfg.eps as f32, theta: 0.0, block: cfg.block, group: cfg.group,
            mask_token: cfg.mask_token, rank: cfg.selector_rank, taps: cfg.taps.clone(), vocab: cfg.vocab,
            window: 0, row_window: false, sample_from_anchor: cfg.drafts() == cfg.block, post_selector_softcap: None,
            head_logit_multiplier: None,
            causal: cfg.kind == cuteafd_core::coordinator_programs::MlaDraftKind::CausalDflash2,
            names: DraftTensorNames::Qwen3, interleaved_rope: false }
    }

    /// Native BF16 body projections used by the shared GQA executor.
    pub fn projection_shapes(&self) -> [(usize, usize); 8] {
        let h = self.hidden;
        [(h, 2 * self.intermediate), (self.intermediate, h),
            (h * self.taps.len(), h), (h, self.conv_width()), (h, self.rank),
            (h, self.qkv_width()), (h, 2 * self.kv_width()), (self.heads * self.head_dim, h)]
    }

    /// BF16 `DraftProjections` shapes required by this GQA drafter under `representation`.
    /// `Bf16Only` runs all 8 projections; `Fp8Only` runs none; `Nvfp4W4a16` keeps only
    /// conv (`kernel_projection`) and candidate selector (`hidden_projection`) in BF16.
    pub fn bf16_projection_shapes(&self, representation: GlmDraftRepresentation) -> Vec<(usize, usize)> {
        match representation {
            GlmDraftRepresentation::Bf16Only => self.projection_shapes().to_vec(),
            GlmDraftRepresentation::Fp8Only => Vec::new(),
            GlmDraftRepresentation::Nvfp4W4a16 => vec![(self.hidden, self.conv_width()), (self.hidden, self.rank)],
        }
    }

    pub fn drafts(&self) -> usize {
        if self.sample_from_anchor { self.block } else { self.block - 1 }
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn qkv_width(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.head_dim
    }

    pub fn conv_width(&self) -> usize {
        4 * self.hidden / self.group
    }

    pub fn tensor_shapes(&self) -> Vec<(String, Vec<usize>)> {
        let (h, kv, inter) = (self.hidden, self.kv_width(), self.intermediate);
        let [q_norm, k_norm, o, gate, up, down] = self.names.stems();
        let mut shapes = vec![
            ("fc.weight".into(), vec![h, self.taps.len() * h]),
            ("hidden_norm.weight".into(), vec![h]),
            ("norm.weight".into(), vec![h]),
            ("candidate_selector.hidden_projection.weight".into(), vec![self.rank, h]),
            ("candidate_selector.predecessor_codebook".into(), vec![self.vocab, self.rank]),
            ("candidate_selector.successor_codebook".into(), vec![self.vocab, self.rank]),
        ];
        for l in 0..self.layers {
            let p = format!("layers.{l}");
            let a = format!("{p}.self_attn");
            shapes.extend([
                (format!("{p}.input_layernorm.weight"), vec![h]),
                (format!("{p}.post_attention_layernorm.weight"), vec![h]),
                (format!("{p}.attention_conv.kernel_projection.weight"), vec![self.conv_width(), h]),
                (format!("{p}.attention_conv.base_kernel"), vec![2, 2, h]),
                (format!("{p}.mlp_conv.kernel_projection.weight"), vec![self.conv_width(), h]),
                (format!("{p}.mlp_conv.base_kernel"), vec![2, 2, h]),
                (format!("{a}.q_proj.weight"), vec![self.heads * self.head_dim, h]),
                (format!("{a}.k_proj.weight"), vec![kv, h]),
                (format!("{a}.v_proj.weight"), vec![kv, h]),
                (format!("{a}.{q_norm}.weight"), vec![self.head_dim]),
                (format!("{a}.{k_norm}.weight"), vec![self.head_dim]),
                (format!("{a}.{o}.weight"), vec![h, self.heads * self.head_dim]),
                (format!("{p}.mlp.{gate}.weight"), vec![inter, h]),
                (format!("{p}.mlp.{up}.weight"), vec![inter, h]),
                (format!("{p}.mlp.{down}.weight"), vec![h, inter]),
            ]);
        }
        shapes
    }

    pub fn geometry(&self) -> GlmDraftGeometry {
        GlmDraftGeometry { hidden: self.hidden as u64, intermediate: self.intermediate as u64,
            layers: self.layers as u64, heads: self.heads as u64, kv_heads: self.kv_heads as u64,
            head_dim: self.head_dim as u64, taps: self.taps.len() as u64, vocab: self.vocab as u64,
            conv_group: self.group as u64, selector_rank: self.rank as u64 }
    }

    pub fn runtime_layout(&self, mode: GlmDraftRepresentation, capacity: GlmDraftCapacity)
        -> Result<GlmDraftRuntimeLayout> {
        Ok(GlmDraftRuntimeLayout::new(self.geometry(), mode, capacity, TAP_ROWS)?)
    }
}


#[derive(Debug, Clone, Copy)]
pub enum ShardAxis { Rows, Columns }

pub struct GqaLayerWeights<T, M> {
    pub input_norm: T, pub post_norm: T,
    pub attn_conv: M, pub attn_base: T, pub mlp_conv: M, pub mlp_base: T,
    pub qkv: M, pub q_norm: T, pub k_norm: T, pub o: M, pub gate_up: M, pub down: M,
}

pub struct GqaWeights<T, M> {
    pub layers: Vec<GqaLayerWeights<T, M>>,
    pub fc: M, pub hidden_norm: T, pub norm: T,
    pub selector: Option<(M, T, T)>,
}

/// The same traversal selects checkpoint slices for CPU requests and real loading.
/// Only immutable destinations pass through these two operations.
#[allow(clippy::too_many_arguments)]
pub fn gqa_weight_recipe<T, M>(
    source: &GlmDflashConfig,
    rank: usize, ranks: usize,
    tensor: impl Fn(&str, &[usize]) -> Result<T>,
    matrix: impl Fn(&[(&str, usize)], usize, Option<ShardAxis>) -> Result<M>,
) -> Result<GqaWeights<T, M>> {
    gqa_weight_recipe_with_kind(source, rank, ranks, tensor, |parts, cols, axis, _kind| matrix(parts, cols, axis))
}

/// Representation-aware GQA weight traversal tagging each matrix as [`GqaMatrixKind::Body`]
/// or [`GqaMatrixKind::ConvOrSelector`] so header validation, per-rank arena pricing,
/// and loading share one exact storage contract without modifying global `draft_weight_role`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_weight_recipe_with_kind<T, M>(
    source: &GlmDflashConfig,
    rank: usize, ranks: usize,
    tensor: impl Fn(&str, &[usize]) -> Result<T>,
    mut matrix: impl FnMut(&[(&str, usize)], usize, Option<ShardAxis>, GqaMatrixKind) -> Result<M>,
) -> Result<GqaWeights<T, M>> {
    ensure!(rank < ranks, "invalid DFlash recipe rank {rank}/{ranks}");
    let cfg = source.for_tp(ranks)?;
    let h = cfg.hidden;
    let [q_norm, k_norm, o, gate, up, down] = cfg.names.stems();
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("layers.{l}");
        let a = format!("{p}.self_attn");
        layers.push(GqaLayerWeights {
            input_norm: tensor(&format!("{p}.input_layernorm.weight"), &[h])?,
            post_norm: tensor(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
            attn_conv: matrix(
                &[(&format!("{p}.attention_conv.kernel_projection.weight"), cfg.conv_width())],
                h, None, GqaMatrixKind::ConvOrSelector,
            )?,
            attn_base: tensor(&format!("{p}.attention_conv.base_kernel"), &[2, 2, h])?,
            mlp_conv: matrix(
                &[(&format!("{p}.mlp_conv.kernel_projection.weight"), cfg.conv_width())],
                h, None, GqaMatrixKind::ConvOrSelector,
            )?,
            mlp_base: tensor(&format!("{p}.mlp_conv.base_kernel"), &[2, 2, h])?,
            qkv: matrix(&[(&format!("{a}.q_proj.weight"), source.heads * cfg.head_dim),
                (&format!("{a}.k_proj.weight"), source.kv_width()),
                (&format!("{a}.v_proj.weight"), source.kv_width())], h, Some(ShardAxis::Rows), GqaMatrixKind::Body)?,
            q_norm: tensor(&format!("{a}.{q_norm}.weight"), &[cfg.head_dim])?,
            k_norm: tensor(&format!("{a}.{k_norm}.weight"), &[cfg.head_dim])?,
            o: matrix(&[(&format!("{a}.{o}.weight"), h)], source.heads * cfg.head_dim,
                Some(ShardAxis::Columns), GqaMatrixKind::Body)?,
            gate_up: matrix(&[(&format!("{p}.mlp.{gate}.weight"), source.intermediate),
                (&format!("{p}.mlp.{up}.weight"), source.intermediate)], h,
                Some(ShardAxis::Rows), GqaMatrixKind::Body)?,
            down: matrix(&[(&format!("{p}.mlp.{down}.weight"), h)], source.intermediate,
                Some(ShardAxis::Columns), GqaMatrixKind::Body)?,
        });
    }
    Ok(GqaWeights {
        layers,
        // Packed `fc` and `hidden_norm` are charged and loaded on BOTH TP2 ranks
        // (`update_tp2` runs `fc -> hidden_norm -> context K/V` independently per rank).
        fc: matrix(&[("fc.weight", h)], cfg.taps.len() * h, None, GqaMatrixKind::Body)?,
        hidden_norm: tensor("hidden_norm.weight", &[h])?,
        norm: tensor("norm.weight", &[h])?,
        // ONLY `candidate_selector` is lead-only (`rank == 0`).
        selector: if rank == 0 {
            Some((
                matrix(&[("candidate_selector.hidden_projection.weight", cfg.rank)], h, None,
                    GqaMatrixKind::ConvOrSelector)?,
                tensor("candidate_selector.predecessor_codebook", &[cfg.vocab, cfg.rank])?,
                tensor("candidate_selector.successor_codebook", &[cfg.vocab, cfg.rank])?,
            ))
        } else { None },
    })
}

/// BF16 byte width and rows in one pushed W8A16 conversion step. Each source
/// of a concatenated projection starts its own sequence of whole tiles.
pub fn fp8_pack_window(cols: usize) -> Result<(usize, usize)> {
    use cuteafd_loader_placement::shared::dense_read::STEP_BYTES;
    ensure!(cols > 0 && cols % 128 == 0, "drafter FP8 input width must be a multiple of 128");
    let row_bytes = cols.checked_mul(2).context("drafter FP8 row extent overflow")?;
    let window = (STEP_BYTES / row_bytes / 16) * 16;
    ensure!(window > 0, "drafter FP8 row tile exceeds bounded staging");
    Ok((row_bytes, window))
}

/// Loading one rank of an already validated GQA checkpoint. The library shares
/// one upload bank across ranks. Push pools coexist, mounted ranks load in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GqaLoad {
    pub sync_upload_bytes: usize,
    /// Pinned transforms, excluding the receive ring. A nonzero pool also
    /// requires one STEP_BYTES device scratch for the W8A16 jobs.
    pub push_staging_bytes: usize,
    /// A prefetched column slice is gathered into a temporary Vec per source.
    pub mount_column_bytes: usize,
}

impl GqaLoad {
    pub fn new(snapshot: &Path, cfg: &GlmDflashConfig, representation: GlmDraftRepresentation,
        rank: usize, ranks: usize, pushed: bool) -> Result<Self> {
        Ok(Self::with_windows(snapshot, cfg, representation, rank, ranks, pushed)?.0)
    }

    /// Combined target/draft receivers need the underlying steps, not a sum of pool limits.
    pub fn with_windows(snapshot: &Path, cfg: &GlmDflashConfig, representation: GlmDraftRepresentation,
        rank: usize, ranks: usize, pushed: bool)
        -> Result<(Self, cuteafd_loader_placement::shared::dense_read::PushWindows)> {
        use cuteafd_loader_placement::shared::dense_read::PushWindows;
        let path = snapshot.join("model.safetensors");
        let offsets = if pushed && representation == GlmDraftRepresentation::Fp8Only {
            cuteafd_loader_io::read_safetensors_metadata(&path)?.into_iter()
                .map(|t| (t.name, t.byte_offset)).collect::<std::collections::HashMap<_, _>>()
        } else { Default::default() };
        let mut windows = PushWindows::default();
        let mut columns = 0;
        let peak = std::cell::Cell::new(0usize);
        gqa_weight_recipe_with_kind(cfg, rank, ranks, |_, shape| {
            if !pushed {
                let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d)).context("draft tensor extent overflow")?;
                peak.set(peak.get().max(bytes));
            }
            Ok(())
        }, |parts, cols, axis, kind| {
            let storage = gqa_matrix_storage(representation, kind);
            let row_parts = if matches!(axis, Some(ShardAxis::Rows)) { ranks } else { 1 };
            let col_parts = if matches!(axis, Some(ShardAxis::Columns)) { ranks } else { 1 };
            ensure!(cols % col_parts == 0, "draft column shard cuts an element");
            for &(name, rows) in parts {
                ensure!(rows % row_parts == 0, "draft row shard cuts a tensor");
                let rows = rows / row_parts;
                if !pushed {
                    // Mount uploads each rectangle before concatenation. NVFP4's
                    // scale planes are smaller than its packed weight plane.
                    let width = match storage {
                        GqaMatrixStorage::Nvfp4W4a16 => cols / col_parts / 2,
                        _ => (cols / col_parts).checked_mul(2).context("draft row width overflow")?,
                    };
                    let bytes = rows.checked_mul(width).context("draft source extent overflow")?;
                    peak.set(peak.get().max(bytes));
                    if col_parts > 1 { columns = columns.max(bytes); }
                } else if storage == GqaMatrixStorage::Fp8 {
                    // Push lands plain operands directly. Each pack step reads a
                    // rectangle with the checkpoint's original (unsharded) stride.
                    let (width, window) = fp8_pack_window(cols / col_parts)?;
                    ensure!(rows % 16 == 0, "{name}: drafter FP8 source must hold whole 16-row tiles");
                    let base = *offsets.get(name).with_context(|| format!("missing drafter matrix {name}"))?;
                    let stride = width * col_parts;
                    let first = if row_parts > 1 { rank * rows } else { 0 };
                    let column = if col_parts > 1 { rank * width } else { 0 };
                    for row in (0..rows).step_by(window) {
                        let count = (rows - row).min(window);
                        let start = base + ((first + row) * stride + column) as u64;
                        let end = start + ((count - 1) * stride + width) as u64;
                        windows.add(Some((&path, start..end)), count * width)?;
                    }
                }
            }
            Ok(())
        })?;
        Ok((Self {
            sync_upload_bytes: peak.get().max(windows.largest_step()).min(cuteafd_ffi::SYNC_H2D_CHUNK_BYTES),
            push_staging_bytes: windows.staging_bytes()?,
            mount_column_bytes: columns,
        }, windows))
    }
}

/// Final immutable destinations, in the same order used by the serving binder.
/// This config-only form also supports planner fixtures; checkpoint callers use
/// `gqa_checkpoint_arena_requests` to validate the source headers first.
pub fn gqa_arena_requests(cfg: &GlmDflashConfig, representation: GlmDraftRepresentation,
    rank: usize, ranks: usize) -> Result<Vec<(String, usize)>> {
    ensure!(cfg.group > 0, "DFlash convolution group must be positive");
    let requests = std::cell::RefCell::new(Vec::new());
    gqa_weight_recipe_with_kind(cfg, rank, ranks,
        |name, shape| {
            let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d))
                .context("DFlash tensor extent overflow")?;
            ensure!(bytes > 0, "{name}: empty DFlash tensor");
            requests.borrow_mut().push((name.to_owned(), bytes.max(256)));
            Ok(())
        },
        |parts, cols, axis, kind| {
            ensure!(cols > 0 && !parts.is_empty(), "empty DFlash matrix");
            let mut rows = 0usize;
            let local_cols = if matches!(axis, Some(ShardAxis::Columns)) {
                ensure!(cols % ranks == 0, "DFlash column shard cuts an element");
                cols / ranks
            } else { cols };
            for (_, part_rows) in parts {
                let local = if matches!(axis, Some(ShardAxis::Rows)) {
                    ensure!(*part_rows % ranks == 0, "DFlash row shard cuts a tensor");
                    *part_rows / ranks
                } else { *part_rows };
                ensure!(local > 0, "empty DFlash matrix part");
                rows = rows.checked_add(local).context("DFlash matrix rows overflow")?;
            }
            let name = parts.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("+");
            match gqa_matrix_storage(representation, kind) {
                GqaMatrixStorage::Bf16 => {
                    let values = rows.checked_mul(local_cols).context("DFlash matrix extent overflow")?;
                    requests.borrow_mut().push((name,
                        values.checked_mul(2).context("DFlash BF16 matrix extent overflow")?.max(256)));
                }
                GqaMatrixStorage::Fp8 => {
                    ensure!(rows % 16 == 0 && local_cols > 0 && local_cols % 128 == 0,
                        "DFlash recipe FP8 shape {rows}/{local_cols}");
                    let values = rows.checked_mul(local_cols).context("DFlash matrix extent overflow")?;
                    requests.borrow_mut().extend([(format!("{name}.payload"), values),
                        (format!("{name}.scales"), values / 128 * 4)]);
                }
                GqaMatrixStorage::Nvfp4W4a16 => {
                    ensure!(rows > 0 && rows <= 524_280 && local_cols > 0 && local_cols % 128 == 0,
                        "DFlash recipe NVFP4 shape {rows}/{local_cols}");
                    let weight_bytes = rows.checked_mul(local_cols / 2)
                        .context("DFlash NVFP4 weight extent overflow")?.max(256);
                    let scale_bytes = rows.checked_mul(local_cols / 16)
                        .context("DFlash NVFP4 scale extent overflow")?.max(256);
                    requests.borrow_mut().extend([
                        (format!("{name}.weight"), weight_bytes),
                        (format!("{name}.weight_scale"), scale_bytes),
                        (format!("{name}.weight_scale_2"), 256),
                    ]);
                }
            }
            Ok(())
        })?;
    Ok(requests.into_inner())
}

/// Header-validated counterpart; no tensor payload reads or device allocation.
pub fn gqa_checkpoint_arena_requests(snapshot: &Path, representation: GlmDraftRepresentation,
    rank: usize, ranks: usize) -> Result<Vec<(String, usize)>> {
    let cfg = GlmDflashConfig::read(snapshot)?;
    gqa_checkpoint_arena_requests_with_config(snapshot, &cfg, representation, rank, ranks)
}

/// The launch already parsed the config for program and owner selection.
pub fn gqa_checkpoint_arena_requests_with_config(snapshot: &Path, cfg: &GlmDflashConfig,
    representation: GlmDraftRepresentation, rank: usize, ranks: usize) -> Result<Vec<(String, usize)>> {
    let requests = gqa_arena_requests(cfg, representation, rank, ranks)?;
    validate_gqa_checkpoint_headers(snapshot, cfg, representation)?;
    Ok(requests)
}

/// Strictly metadata-only GQA checkpoint header validation (zero tensor payload reads).
///
/// For `Bf16Only` and `Fp8Only`, validates all checkpoint tensors as BF16 identically to
/// `validate_bf16_headers`. For `Nvfp4W4a16`, validates auxiliary/conv/selector tensors as
/// BF16 and every body projection as a ModelOpt `W4A16_NVFP4` triplet (`weight` `U8 [N,K/2]`,
/// `weight_scale` `F8_E4M3 [N,K/16]`, `weight_scale_2` `F32 []` or `[1]` / 4 bytes) with no
/// W4A4 `input_scale`. Sibling 4-byte `weight_scale_2` payload equality is checked during
/// load rather than in header-only admission.
pub fn validate_gqa_checkpoint_headers(snapshot: &Path, cfg: &GlmDflashConfig,
    representation: GlmDraftRepresentation) -> Result<()> {
    if representation != GlmDraftRepresentation::Nvfp4W4a16 {
        return validate_bf16_headers(snapshot, cfg.tensor_shapes());
    }
    let path = snapshot.join("model.safetensors");
    let file_bytes = std::fs::metadata(&path)?.len();
    let headers = cuteafd_loader_io::read_safetensors_metadata(&path)?.into_iter()
        .map(|tensor| (tensor.name.clone(), tensor)).collect::<std::collections::HashMap<_, _>>();
    let check_tensor = |name: &str, dtype: cuteafd_core::DType, shape: &[usize], elem_bytes: usize| -> Result<()> {
        let tensor = headers.get(name).with_context(|| format!("drafter checkpoint has no {name}"))?;
        let bytes = shape.iter().try_fold(elem_bytes, |n, &d| n.checked_mul(d))
            .with_context(|| format!("{name}: tensor byte count overflow"))?;
        ensure!(tensor.dtype == dtype, "{name}: expected {dtype:?}, found {:?}", tensor.dtype);
        ensure!(tensor.shape == shape && tensor.byte_length == bytes as u64,
            "{name}: shape {:?}/{} bytes, expected {dtype:?} {shape:?}/{bytes} bytes",
            tensor.shape, tensor.byte_length);
        ensure!(tensor.byte_offset.checked_add(tensor.byte_length).is_some_and(|end| end <= file_bytes),
            "{name} lies past the drafter checkpoint file");
        Ok(())
    };
    let check_scalar_f32 = |name: &str| -> Result<()> {
        let tensor = headers.get(name).with_context(|| format!("drafter checkpoint has no {name}"))?;
        ensure!(tensor.dtype == cuteafd_core::DType::F32,
            "{name}: NVFP4 weight_scale_2 must be F32, found {:?}", tensor.dtype);
        ensure!((tensor.shape.is_empty() || tensor.shape == [1]) && tensor.byte_length == 4,
            "{name}: NVFP4 weight_scale_2 shape {:?}/{} bytes, expected scalar F32 ([] or [1], 4 bytes)",
            tensor.shape, tensor.byte_length);
        ensure!(tensor.byte_offset.checked_add(tensor.byte_length).is_some_and(|end| end <= file_bytes),
            "{name} lies past the drafter checkpoint file");
        Ok(())
    };
    gqa_weight_recipe_with_kind(
        cfg, 0, 1,
        |name, shape| check_tensor(name, cuteafd_core::DType::Bf16, shape, 2),
        |parts, cols, _axis, kind| {
            match gqa_matrix_storage(representation, kind) {
                GqaMatrixStorage::Bf16 => {
                    for &(name, part_rows) in parts {
                        check_tensor(name, cuteafd_core::DType::Bf16, &[part_rows, cols], 2)?;
                    }
                }
                GqaMatrixStorage::Nvfp4W4a16 => {
                    ensure!(cols > 0 && cols % 128 == 0, "NVFP4 W4A16 matrix K={cols} must be a positive multiple of 128");
                    for &(name, part_rows) in parts {
                        let stem = name.strip_suffix(".weight")
                            .with_context(|| format!("{name}: expected .weight suffix for NVFP4 matrix"))?;
                        check_tensor(name, cuteafd_core::DType::U8, &[part_rows, cols / 2], 1)?;
                        check_tensor(&format!("{stem}.weight_scale"), cuteafd_core::DType::F8E4M3, &[part_rows, cols / 16], 1)?;
                        check_scalar_f32(&format!("{stem}.weight_scale_2"))?;
                        ensure!(!headers.contains_key(&format!("{stem}.input_scale")),
                            "{stem}.input_scale: W4A16_NVFP4 drafter does not accept W4A4 input_scale");
                    }
                }
                GqaMatrixStorage::Fp8 => unreachable!("Nvfp4W4a16 never selects Fp8 matrix storage"),
            }
            Ok(())
        },
    )?;
    Ok(())
}

fn validate_bf16_headers(snapshot: &Path, shapes: Vec<(String, Vec<usize>)>) -> Result<()> {
    let path = snapshot.join("model.safetensors");
    let file_bytes = std::fs::metadata(&path)?.len();
    let headers = cuteafd_loader_io::read_safetensors_metadata(&path)?.into_iter()
        .map(|tensor| (tensor.name.clone(), tensor)).collect::<std::collections::HashMap<_, _>>();
    for (name, shape) in shapes {
        let tensor = headers.get(&name).with_context(|| format!("drafter checkpoint has no {name}"))?;
        let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d))
            .with_context(|| format!("{name}: BF16 tensor byte count overflow"))?;
        ensure!(tensor.dtype == cuteafd_core::DType::Bf16, "{name}: drafter weights must be BF16, found {:?}", tensor.dtype);
        ensure!(tensor.shape == shape && tensor.byte_length == bytes as u64,
            "{name}: shape {:?}/{} bytes, expected BF16 {shape:?}/{bytes} bytes", tensor.shape, tensor.byte_length);
        ensure!(tensor.byte_offset.checked_add(tensor.byte_length).is_some_and(|end| end <= file_bytes),
            "{name} lies past the drafter checkpoint file");
    }
    Ok(())
}

pub struct MlaLayerWeights<T, M, A = T> {
    pub input_norm: T, pub post_norm: T,
    pub attn_conv: M, pub attn_base: T, pub mlp_conv: M, pub mlp_base: T,
    pub qkv_a: A, pub q_norm: T, pub kv_norm: T, pub q_b: A,
    pub uk: A, pub uv: A, pub output: A, pub gate_up: M, pub down: M,
}

pub struct MlaWeights<T, M, A = T> {
    pub layers: Vec<MlaLayerWeights<T, M, A>>,
    pub fc: M, pub hidden_norm: T, pub norm: T, pub selector: (M, T, T),
}

/// Shared MLA immutable traversal: header requests and `load_mla_with` bind the
/// same names, representations and absorption destinations, never KV or scratch.
pub fn mla_weight_recipe<T, M>(
    cfg: &crate::formats::dflash::MlaDflashConfig,
    tensor: impl Fn(&[(&str, Vec<usize>)]) -> Result<T>,
    matrix: impl Fn(&[(&str, usize)], usize) -> Result<M>,
    absorb: impl Fn(&str) -> Result<(T, T)>,
) -> Result<MlaWeights<T, M>> {
    ensure!(cfg.kind.is_dflash(), "MLA DFlash arena recipe requires DFlash2");
    mla_weight_recipe_with_attention(cfg, &tensor, matrix,
        |parts, columns| tensor(&parts.iter().map(|(name, rows)| (*name, vec![*rows, columns]))
            .collect::<Vec<_>>()), absorb)
}

/// Same immutable traversal for BF16 and row-major FP8 attention operands.
pub fn mla_weight_recipe_with_attention<T, M, A>(
    cfg: &crate::formats::dflash::MlaDflashConfig,
    tensor: impl Fn(&[(&str, Vec<usize>)]) -> Result<T>,
    matrix: impl Fn(&[(&str, usize)], usize) -> Result<M>,
    attention: impl Fn(&[(&str, usize)], usize) -> Result<A>,
    absorb: impl Fn(&str) -> Result<(A, A)>,
) -> Result<MlaWeights<T, M, A>> {
    ensure!(cfg.kind.is_dflash(), "MLA DFlash arena recipe requires DFlash2");
    let m = &cfg.mla;
    let h = m.hidden;
    let one = |name: &str, shape: &[usize]| tensor(&[(name, shape.to_vec())]);
    let mut layers = Vec::with_capacity(cfg.windows.len());
    for index in 0..cfg.windows.len() {
        let p = format!("layers.{index}");
        let a = format!("{p}.self_attn");
        let (uk, uv) = absorb(&format!("{a}.kv_b_proj.weight"))?;
        layers.push(MlaLayerWeights {
            input_norm: one(&format!("{p}.input_layernorm.weight"), &[h])?,
            post_norm: one(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
            attn_conv: matrix(&[(&format!("{p}.attention_conv.kernel_projection.weight"), 4 * h / cfg.group)], h)?,
            attn_base: one(&format!("{p}.attention_conv.base_kernel"), &[2, 2, h])?,
            mlp_conv: matrix(&[(&format!("{p}.mlp_conv.kernel_projection.weight"), 4 * h / cfg.group)], h)?,
            mlp_base: one(&format!("{p}.mlp_conv.base_kernel"), &[2, 2, h])?,
            qkv_a: attention(&[(&format!("{a}.q_a_proj.weight"), m.q_rank),
                (&format!("{a}.kv_a_proj_with_mqa.weight"), m.kv_rank + m.rope)], h)?,
            q_norm: one(&format!("{a}.q_a_layernorm.weight"), &[m.q_rank])?,
            kv_norm: one(&format!("{a}.kv_a_layernorm.weight"), &[m.kv_rank])?,
            q_b: attention(&[(&format!("{a}.q_b_proj.weight"), m.heads * (m.nope + m.rope))], m.q_rank)?,
            uk, uv, output: attention(&[(&format!("{a}.o_proj.weight"), h)], m.heads * m.value)?,
            gate_up: matrix(&[(&format!("{p}.mlp.gate_proj.weight"), cfg.intermediate),
                (&format!("{p}.mlp.up_proj.weight"), cfg.intermediate)], h)?,
            down: matrix(&[(&format!("{p}.mlp.down_proj.weight"), h)], cfg.intermediate)?,
        });
    }
    Ok(MlaWeights { layers, fc: matrix(&[("fc.weight", h)], cfg.taps.len() * h)?,
        hidden_norm: one("hidden_norm.weight", &[h])?, norm: one("norm.weight", &[h])?,
        selector: (matrix(&[("candidate_selector.hidden_projection.weight", cfg.selector_rank)], h)?,
            one("candidate_selector.predecessor_codebook", &[cfg.vocab, cfg.selector_rank])?,
            one("candidate_selector.successor_codebook", &[cfg.vocab, cfg.selector_rank])?),
    })
}

/// Config-only MLA requests, in the real loader's binding order.
pub fn mla_arena_requests(cfg: &crate::formats::dflash::MlaDflashConfig,
    representation: GlmDraftRepresentation) -> Result<Vec<(String, usize)>> {
    ensure!(
        matches!(representation, GlmDraftRepresentation::Bf16Only | GlmDraftRepresentation::Fp8Only),
        "MLA DFlash does not support {representation:?}"
    );
    let requests = std::cell::RefCell::new(Vec::new());
    mla_weight_recipe(cfg,
        |parts| {
            let bytes = parts.iter().try_fold(0usize, |sum, (_, shape)| {
                let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d))
                    .context("MLA tensor extent overflow")?;
                sum.checked_add(bytes).context("MLA joined tensor extent overflow")
            })?;
            requests.borrow_mut().push((parts.iter().map(|(name, _)| *name)
                .collect::<Vec<_>>().join("+"), bytes.max(256)));
            Ok(())
        },
        |parts, cols| {
            let rows = parts.iter().try_fold(0usize, |n, (_, rows)| n.checked_add(*rows))
                .context("MLA matrix rows overflow")?;
            let values = rows.checked_mul(cols).context("MLA matrix extent overflow")?;
            let name = parts.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("+");
            if representation == GlmDraftRepresentation::Bf16Only {
                requests.borrow_mut().push((name,
                    values.checked_mul(2).context("MLA BF16 matrix extent overflow")?.max(256)));
            } else {
                ensure!(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 128 == 0,
                    "DFlash recipe FP8 shape {rows}/{cols}");
                requests.borrow_mut().extend([(format!("{name}.payload"), values),
                    (format!("{name}.scales"), values / 128 * 4)]);
            }
            Ok(())
        },
        |name| {
            let m = &cfg.mla;
            let (_, _, uk, uv) = absorb_geometry(m.heads, m.nope, m.value, m.kv_rank)?;
            requests.borrow_mut().extend([(format!("{name}.uk"), m.heads * uk),
                (format!("{name}.uv"), m.heads * uv)]);
            Ok(((), ()))
        })?;
    Ok(requests.into_inner())
}

/// Complete MLA body FP8 destinations. This is additive to the historical
/// representation until its lossless/performance qualification enables it.
/// Native auxiliary/prediction tensors retain their exact BF16 storage.
pub fn mla_complete_fp8_arena_requests(cfg: &crate::formats::dflash::MlaDflashConfig)
    -> Result<Vec<(String, usize)>> {
    use crate::{draft_representation::draft_weight_role, draft_representation::DraftWeightRole};
    ensure!(cfg.kind.is_dflash(), "complete MLA FP8 body requires DFlash2");
    let mut requests = Vec::new();
    let mut qkv = Vec::new();
    for (name, shape) in cfg.tensor_shapes() {
        let values = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
            .context("MLA complete FP8 extent overflow")?;
        if name.ends_with(".self_attn.q_a_proj.weight") || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") {
            qkv.push((name, values));
            continue;
        }
        if name.ends_with(".mlp.gate_proj.weight") || name.ends_with(".mlp.up_proj.weight") {
            if name.ends_with(".mlp.gate_proj.weight") {
                let up = name.replace(".gate_proj.weight", ".up_proj.weight");
                let joined = format!("{name}+{up}");
                requests.extend([(format!("{joined}.payload"), values * 2),
                    (format!("{joined}.scales"), values * 2 / 128 * 4)]);
            }
            continue;
        }
        if name.ends_with(".self_attn.kv_b_proj.weight") {
            let root = &name;
            let m = &cfg.mla;
            for (part, count) in [("uk", m.heads * m.kv_rank * m.nope), ("uv", m.heads * m.value * m.kv_rank)] {
                requests.extend([(format!("{root}.{part}.payload"), count),
                    (format!("{root}.{part}.scales"), count / 64 * 4)]);
            }
            continue;
        }
        match draft_weight_role(&name).with_context(|| format!("MLA tensor {name} has no precision role"))? {
            DraftWeightRole::BodyLinear => {
                ensure!(shape.len() == 2 && shape[0] % 16 == 0 && shape[1] % 128 == 0,
                    "MLA complete FP8 matrix alignment: {name}");
                requests.extend([(format!("{name}.payload"), values), (format!("{name}.scales"), values / 128 * 4)]);
            }
            _ => requests.push((name, (values * 2).max(256))),
        }
    }
    for pair in qkv.chunks_exact(2) {
        let name = format!("{}+{}", pair[0].0, pair[1].0);
        let values = pair[0].1.checked_add(pair[1].1).context("MLA joined QKV overflow")?;
        requests.extend([(format!("{name}.payload"), values), (format!("{name}.scales"), values / 128 * 4)]);
    }
    ensure!(qkv.len() == cfg.windows.len() * 2, "MLA joined QKV inventory incomplete");
    Ok(requests)
}

/// The same MLA requests, checked against native BF16 checkpoint headers.
pub fn mla_checkpoint_arena_requests(snapshot: &Path, representation: GlmDraftRepresentation)
    -> Result<Vec<(String, usize)>> {
    let cfg = crate::formats::dflash::MlaDflashConfig::read(snapshot)?;
    let requests = mla_arena_requests(&cfg, representation)?;
    validate_bf16_headers(snapshot, cfg.tensor_shapes())?;
    Ok(requests)
}

pub fn absorb_geometry(heads: usize, nope: usize, value: usize, latent: usize) -> Result<(usize, usize, usize, usize)> {
    ensure!(heads > 0 && nope > 0 && value > 0 && latent > 0, "empty draft absorption geometry");
    let rows = nope.checked_add(value).context("draft absorption head rows overflow")?;
    let width = latent.checked_mul(2).context("draft absorption row bytes overflow")?;
    let head = |rows: usize| rows.checked_mul(width).context("draft absorption head bytes overflow");
    let (source, uk, uv) = (head(rows)?, head(nope)?, head(value)?);
    for bytes in [rows, source, uk, uv] {
        heads.checked_mul(bytes).context("draft absorption total extent overflow")?;
    }
    ensure!(source <= cuteafd_loader_placement::shared::dense_read::STEP_BYTES, "draft absorption head exceeds staging bound");
    Ok((rows, source, uk, uv))
}

pub use crate::{draft_physical_layout::draft_device_requests, draft_physical_layout::GlmDflashPhysicalLayout};

/// `config.json` of LiquidAI/LFM3-1.7B-DFlash2 at 2e5428869729d8afd7824b06d88c531d06593a92.
#[cfg(any(test, feature = "test-support"))]
pub fn lfm3_drafter_config() -> serde_json::Value {
    let own = serde_json::json!({"hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 4,
        "head_dim": 128, "intermediate_size": 6144, "num_hidden_layers": 5, "block_size": 16,
        "target_layer_ids": [2, 6, 10, 18, 22], "max_position_embeddings": 128000, "rope_theta": 1000000.0,
        "norm_eps": 1e-05, "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
        "selector_top_k": 16, "vocab_size": 128000});
    let mut config = own.clone();
    for (name, value) in [("architectures", serde_json::json!(["DFlash2DraftLfm3"])),
        ("model_type", "lfm3_dflash2_draft".into()), ("torch_dtype", "bfloat16".into()),
        ("prediction_tokens", 15.into()), ("verified_anchor_tokens", 1.into()),
        ("rope_is_neox_style", false.into()), ("trained_context_length", 32768.into()),
        ("target_model", "LiquidAI/LFM3-1.7B".into()), ("native_model_kwargs", own)] {
        config[name] = value;
    }
    config
}

#[cfg(test)]
#[path = "draft_exports.rs"]
mod draft_exports;

#[cfg(test)]
mod arena_tests {
    use super::*;

    #[test]
    fn a_mark_holds_the_rings_that_the_drafter_allocates_per_request() {
        // GLM 5.3 Flash's drafter: 5 layers, 8 K/V heads of 128 dims.
        let config = serde_json::json!({"hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 5,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-6,
            "sliding_window": 2048, "vocab_size": 1024, "rope_theta": 10000.0, "dflash_config": {"block_size": 8,
            "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 1, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [0, 1]}});
        for (kv, whole) in [(cuteafd_core::GqaPlaneKvLayout::Fp8, 21_626_880), (cuteafd_core::GqaPlaneKvLayout::Bf16, 41_943_040)] {
            assert_eq!(prefix_ring_bytes(&config, kv, 1).unwrap(), [whole, 0]);
            assert_eq!(prefix_ring_bytes(&config, kv, 2).unwrap(), [whole / 2; 2]);
        }
        for (layers, refusal) in [(usize::MAX / (1 << 23), "overflow"), (usize::MAX, "overflow"), (0, "at least one layer")] {
            let mut wrong = config.clone();
            wrong["num_hidden_layers"] = layers.into();
            let error = prefix_ring_bytes(&wrong, cuteafd_core::GqaPlaneKvLayout::Fp8, 1).unwrap_err();
            assert!(format!("{error:#}").contains(refusal), "{error:#}");
        }
        let mut other = config.clone();
        other["architectures"] = serde_json::json!(["DSparkDraftModel"]);
        assert_eq!(prefix_ring_bytes(&other, cuteafd_core::GqaPlaneKvLayout::Fp8, 1).unwrap(), [0; 2]);
    }

    #[test]
    fn glm_body_fp8_recipe_and_shared_roles_agree_for_every_operand() -> Result<()> {
        use crate::{draft_representation::draft_weight_role, draft_representation::DraftWeightRole};
        let cfg = GlmDflashConfig { hidden:256,intermediate:256,layers:2,heads:2,kv_heads:1,head_dim:128,
            eps:1e-6,theta:10000.,block:8,group:16,mask_token:0,rank:256,taps:vec![0,1],vocab:32,
            window:2048,row_window:true,sample_from_anchor:false, post_selector_softcap: None, head_logit_multiplier: None, causal: false,
            names: DraftTensorNames::Qwen3, interleaved_rope: false };
        let native = gqa_arena_requests(&cfg,GlmDraftRepresentation::Bf16Only,0,1)?
            .into_iter().collect::<std::collections::BTreeMap<_,_>>();
        let fp8 = gqa_arena_requests(&cfg,GlmDraftRepresentation::Fp8Only,0,1)?
            .into_iter().collect::<std::collections::BTreeMap<_,_>>();
        gqa_weight_recipe(&cfg,0,1,|name,_| {
            assert_ne!(draft_weight_role(name),Some(DraftWeightRole::BodyLinear),"{name}");
            assert_eq!(fp8[name],native[name]);
            assert!(!fp8.contains_key(&format!("{name}.payload")));
            Ok(())
        },|parts,cols,_| {
            for (name,_) in parts { assert_eq!(draft_weight_role(name),Some(DraftWeightRole::BodyLinear),"{name}"); }
            let name=parts.iter().map(|(name,_)|*name).collect::<Vec<_>>().join("+");
            let values=parts.iter().map(|(_,rows)|rows*cols).sum::<usize>();
            assert_eq!(fp8[&format!("{name}.payload")],values);
            assert_eq!(fp8[&format!("{name}.scales")],values/128*4);
            assert!(!fp8.contains_key(&name));
            Ok(())
        })?;
        Ok(())
    }

    fn lfm3_config_json() -> serde_json::Value { super::lfm3_drafter_config() }

    #[test]
    fn native_lfm3_config_maps_names_rope_and_bytes() -> Result<()> {
        let cfg = GlmDflashConfig::from_native_value(&lfm3_config_json(), 124893)?;
        assert_eq!((cfg.hidden, cfg.intermediate, cfg.layers, cfg.heads, cfg.kv_heads, cfg.head_dim),
            (2048, 6144, 5, 16, 4, 128));
        assert_eq!((cfg.block, cfg.drafts(), cfg.group, cfg.rank, cfg.vocab, cfg.window, cfg.mask_token),
            (16, 15, 16, 256, 128000, RING, 124893));
        assert_eq!((cfg.taps.as_slice(), cfg.eps, cfg.theta, cfg.causal), (&[2, 6, 10, 18, 22][..], 1e-5, 1e6, false));
        assert_eq!((cfg.names, cfg.interleaved_rope), (DraftTensorNames::Native, true));
        // Each head's even dimensions land in its first half, the odd ones in its second.
        assert_eq!([0, 1, 63, 64, 65, 127].map(|i| cfg.rope_source(i)), [0, 2, 126, 1, 3, 127]);
        let mut seen = (0..128).map(|i| cfg.rope_source(i)).collect::<Vec<_>>();
        seen.sort_unstable();
        assert_eq!(seen, (0..128).collect::<Vec<_>>());
        // The 81 tensors of model.safetensors, 338,797,824 parameters.
        let shapes = cfg.tensor_shapes();
        assert_eq!(shapes.len(), 81);
        assert_eq!(shapes.iter().map(|(_, s)| s.iter().product::<usize>()).sum::<usize>(), 338_797_824);
        for name in ["layers.4.self_attn.q_layernorm.weight", "layers.4.self_attn.k_layernorm.weight",
            "layers.0.self_attn.out_proj.weight", "layers.0.mlp.w1.weight", "layers.0.mlp.w2.weight",
            "layers.0.mlp.w3.weight"] {
            assert!(shapes.iter().any(|(n, _)| n == name), "{name}");
        }
        let w2 = shapes.iter().find(|(n, _)| n == "layers.0.mlp.w2.weight").unwrap();
        assert_eq!(w2.1, vec![2048, 6144]);
        // Gate is w1 and up is w3 (lfm3-metal lfm.py: ffn_gate, ffn_up, ffn_down = w1, w3, w2).
        gqa_weight_recipe(&cfg, 0, 1, |_, _| Ok(()), |parts, _, _| {
            if parts[0].0.contains(".mlp.") && parts.len() == 2 {
                assert!(parts[0].0.ends_with(".mlp.w1.weight") && parts[1].0.ends_with(".mlp.w3.weight"));
            }
            Ok(())
        })?;
        let bytes = |mode| -> Result<usize> {
            Ok(gqa_arena_requests(&cfg, mode, 0, 1)?.into_iter().map(|(_, bytes)| bytes).sum())
        };
        assert_eq!(bytes(GlmDraftRepresentation::Bf16Only)?, 2 * 338_797_824);
        // Load-time FP8: 273,154,048 matrix bytes and their scales; both codebooks, norms and base kernels stay BF16.
        assert_eq!(bytes(GlmDraftRepresentation::Fp8Only)?, 273_154_048 + 273_154_048 / 128 * 4 + 2 * 65_643_776);
        // No mask id of its own, and the two layouts are not read as each other.
        assert!(GlmDflashConfig::from_value(&lfm3_config_json()).is_err());
        let mut neox = lfm3_config_json();
        neox["rope_is_neox_style"] = true.into();
        assert!(!GlmDflashConfig::from_native_value(&neox, 124893)?.interleaved_rope);
        let mut short = lfm3_config_json();
        short["prediction_tokens"] = 7.into();
        assert!(GlmDflashConfig::from_native_value(&short, 124893).is_err());
        Ok(())
    }

    #[test]
    fn gqa_checkpoint_and_config_requests_agree_and_reject_invalid_headers() -> Result<()> {
        use crate::{plan::testing::t, plan::testing::write_safetensors};
        let value = serde_json::json!({"hidden_size":256, "intermediate_size":256,
            "num_hidden_layers":2, "num_attention_heads":2, "num_key_value_heads":2,
            "head_dim":128, "rms_norm_eps":1e-6, "rope_theta":10000.0,
            "sliding_window":2048, "vocab_size":16,
            "dflash_config":{"block_size":8, "conv_group_size":16, "conv_kernel_size":2,
                "mask_token_id":0, "selector_rank":256, "selector_top_k":16,
                "target_layer_ids":[0]}});
        let cfg = GlmDflashConfig::from_value(&value)?;
        assert_eq!(cfg.post_selector_softcap, None);
        assert!(!cfg.causal);
        let mut causal = value.clone();
        causal["is_causal"] = true.into();
        assert!(GlmDflashConfig::from_value(&causal)?.causal);
        causal["is_causal"] = serde_json::Value::Null;
        causal["layer_types"] = serde_json::json!(["sliding_attention", "full_attention"]);
        assert!(GlmDflashConfig::from_value(&causal).is_err());
        let mut post = value.clone();
        post["dflash_config"]["selector_softcap_mode"] = "after_correction".into();
        assert!(GlmDflashConfig::from_value(&post).is_err());
        post["dflash_config"]["final_logit_softcapping"] = 30.0.into();
        assert_eq!(GlmDflashConfig::from_value(&post)?.post_selector_softcap, Some(30.0));
        post["dflash_config"]["selector_softcap_mode"] = "unknown".into();
        assert!(GlmDflashConfig::from_value(&post).is_err());
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), serde_json::to_vec(&value)?)?;
        let shapes = cfg.tensor_shapes();
        let path = root.path().join("model.safetensors");
        write_safetensors(&path, &shapes.iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
        for mode in [GlmDraftRepresentation::Bf16Only, GlmDraftRepresentation::Fp8Only] {
            for ranks in [1, 2] { for rank in 0..ranks {
                let requests = gqa_arena_requests(&cfg, mode, rank, ranks)?;
                assert_eq!(requests, gqa_checkpoint_arena_requests(root.path(), mode, rank, ranks)?);
                assert_eq!(requests.iter().any(|(name, _)| name.contains("candidate_selector")), rank == 0);
                let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("draft", requests)?;
                assert!(arena.bytes() >= arena.payload_bytes());
            }}
        }
        assert!(gqa_arena_requests(&cfg, GlmDraftRepresentation::Bf16Only, 0, 0).is_err());
        assert!(gqa_arena_requests(&cfg, GlmDraftRepresentation::Bf16Only, 2, 2).is_err());
        let mut invalid = shapes.iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>();
        invalid.pop();
        write_safetensors(&path, &invalid);
        assert!(gqa_checkpoint_arena_requests(root.path(), GlmDraftRepresentation::Bf16Only, 0, 1).is_err());
        write_safetensors(&path, &shapes.iter().map(|(name, shape)| t(name, "F32", shape)).collect::<Vec<_>>());
        assert!(gqa_checkpoint_arena_requests(root.path(), GlmDraftRepresentation::Bf16Only, 0, 1).is_err());
        Ok(())
    }

    pub(super) fn muse_glimmer_config_json() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "vocab_size": 202048,
            "sliding_window": 2048,
            "layer_types": vec!["sliding_attention"; 5],
            "is_causal": false,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            },
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": [
                    "candidate_selector*",
                    "*attention_conv*",
                    "*mlp_conv*",
                    "*embed_tokens*",
                    "*lm_head*"
                ]
            }
        })
    }

    fn nvfp4_header_specs(cfg: &GlmDflashConfig, scale2_shape: &[usize]) -> Vec<(&'static str, String, Vec<usize>)> {
        let specs = std::cell::RefCell::new(Vec::new());
        gqa_weight_recipe_with_kind(
            cfg, 0, 1,
            |name, shape| {
                specs.borrow_mut().push(("BF16", name.to_owned(), shape.to_vec()));
                Ok(())
            },
            |parts, cols, _axis, kind| {
                match gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, kind) {
                    GqaMatrixStorage::Bf16 => {
                        for &(name, rows) in parts {
                            specs.borrow_mut().push(("BF16", name.to_owned(), vec![rows, cols]));
                        }
                    }
                    GqaMatrixStorage::Nvfp4W4a16 => {
                        for &(name, rows) in parts {
                            let stem = name.strip_suffix(".weight").unwrap();
                            specs.borrow_mut().push(("U8", name.to_owned(), vec![rows, cols / 2]));
                            specs.borrow_mut().push(("F8_E4M3", format!("{stem}.weight_scale"), vec![rows, cols / 16]));
                            specs.borrow_mut().push(("F32", format!("{stem}.weight_scale_2"), scale2_shape.to_vec()));
                        }
                    }
                    GqaMatrixStorage::Fp8 => unreachable!(),
                }
                Ok(())
            },
        ).unwrap();
        specs.into_inner()
    }

    fn verify_muse_glimmer_snapshot(snapshot: &Path) -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        assert_eq!(GlmDraftRepresentation::from_config(&raw)?, Some(GlmDraftRepresentation::Nvfp4W4a16));
        let cfg = GlmDflashConfig::from_value(&raw)?;
        assert_eq!(cfg.bf16_projection_shapes(GlmDraftRepresentation::Nvfp4W4a16), vec![(6656, 1664), (6656, 256)]);
        assert!(cfg.bf16_projection_shapes(GlmDraftRepresentation::Fp8Only).is_empty());
        assert_eq!(cfg.bf16_projection_shapes(GlmDraftRepresentation::Bf16Only).len(), 8);

        let capacity = GlmDraftCapacity::new(20, 16, cfg.block)?;
        let runtime_layout = cfg.runtime_layout(GlmDraftRepresentation::Nvfp4W4a16, capacity)?;
        assert_eq!(runtime_layout.weights.resident_bytes()?, 1_870_212_864);
        assert_eq!(runtime_layout.weights.max_load_staging, 0);
        assert!(runtime_layout.fp8_scratch.is_none());

        for (ranks, rank, expected_bytes) in [
            (1usize, 0usize, 1_870_212_864usize),
            (2usize, 0usize, 1_213_665_024usize),
            (2usize, 1usize, 1_003_360_000usize),
        ] {
            let requests = gqa_checkpoint_arena_requests_with_config(
                snapshot, &cfg, GlmDraftRepresentation::Nvfp4W4a16, rank, ranks,
            )?;
            assert_eq!(requests, gqa_arena_requests(&cfg, GlmDraftRepresentation::Nvfp4W4a16, rank, ranks)?);
            let arena = WeightArenaLayout::new("draft", requests.clone())?;
            assert_eq!(arena.bytes(), expected_bytes, "TP{ranks} rank {rank} arena total");
            assert_eq!(arena.payload_bytes(), expected_bytes, "TP{ranks} rank {rank} payload");
            assert_eq!(arena.padding_bytes(), 0, "TP{ranks} rank {rank} zero padding");

            // Reconcile against GlmDflashPhysicalLayout resident weights (`other_bytes == 0`).
            let physical = GlmDflashPhysicalLayout::read_tp_with_config(
                snapshot, &cfg, GlmDraftRepresentation::Nvfp4W4a16, capacity, 188, 0,
                cuteafd_core::WindowedPlaneKvLayout::Fp8, rank, ranks,
            )?;
            assert_eq!(physical.resident_weights().0, expected_bytes as u64, "TP{ranks} rank {rank} physical");
            // Packed `fc`, `hidden_norm`, `norm`, and BF16 conv projections live on BOTH TP2 ranks;
            // ONLY `candidate_selector` (`210,305,024 B`) is lead-only.
            assert!(requests.iter().any(|(n, _)| n == "fc.weight.weight"));
            assert!(requests.iter().any(|(n, _)| n == "fc.weight.weight_scale"));
            assert!(requests.iter().any(|(n, _)| n == "fc.weight.weight_scale_2"));
            assert!(requests.iter().any(|(n, _)| n == "hidden_norm.weight"));
            assert!(requests.iter().any(|(n, _)| n == "layers.0.attention_conv.kernel_projection.weight"));
            assert!(!requests.iter().any(|(n, _)| n.contains("attention_conv.kernel_projection.weight.weight")));
            assert_eq!(requests.iter().any(|(n, _)| n.contains("candidate_selector")), rank == 0);
        }
        assert_eq!(1_213_665_024usize - 1_003_360_000usize, 210_305_024usize);
        Ok(())
    }

    #[test]
    fn muse_glimmer_nvfp4_exact_per_rank_arena_totals_synthetic_and_real_snapshot() -> Result<()> {
        use crate::plan::testing::{t, write_safetensors};
        // 1. Always verify full Muse-Glimmer geometry synthetically (works in CI without /mnt/sparknest).
        let raw = muse_glimmer_config_json();
        let cfg = GlmDflashConfig::from_value(&raw)?;
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), serde_json::to_vec(&raw)?)?;
        let specs = nvfp4_header_specs(&cfg, &[]);
        assert_eq!(specs.len(), 153);
        let tensors = specs.iter().map(|(dt, name, shape)| t(name, dt, shape)).collect::<Vec<_>>();
        write_safetensors(&root.path().join("model.safetensors"), &tensors);
        verify_muse_glimmer_snapshot(root.path())?;

        // Validate optional `final_logit_softcapping` and `output_multiplier` in `dflash_config`.
        assert_eq!(cfg.head_logit_multiplier, None);
        assert!(cfg.require_bf16_head_supported().is_ok());

        let mut with_unit = raw.clone();
        with_unit["dflash_config"]["output_multiplier"] = serde_json::json!(1.0);
        let unit_cfg = GlmDflashConfig::from_value(&with_unit)?;
        assert_eq!(unit_cfg.head_logit_multiplier, Some(1.0));
        assert!(unit_cfg.require_bf16_head_supported().is_ok());

        let mut with_opts = raw.clone();
        with_opts["dflash_config"]["final_logit_softcapping"] = serde_json::json!(20.0);
        with_opts["dflash_config"]["output_multiplier"] = serde_json::json!(0.19611614);
        let scaled_cfg = GlmDflashConfig::from_value(&with_opts)?;
        assert_eq!(scaled_cfg.head_logit_multiplier, Some(0.19611614));
        assert!(
            scaled_cfg.require_bf16_head_supported().is_err(),
            "non-unit output_multiplier must fail closed on the shared BF16 head path"
        );
        for (key, bad) in [
            ("final_logit_softcapping", serde_json::json!(0.0)),
            ("final_logit_softcapping", serde_json::json!(-5.0)),
            ("output_multiplier", serde_json::json!(0.0)),
            ("output_multiplier", serde_json::json!(-1.0)),
        ] {
            let mut invalid = raw.clone();
            invalid["dflash_config"][key] = bad;
            assert!(GlmDflashConfig::from_value(&invalid).is_err(), "{key}");
        }

        // 2. Verify against the real 153-tensor snapshot on disk when present.
        let real = Path::new(
            "/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43",
        );
        if real.join("model.safetensors").is_file() {
            verify_muse_glimmer_snapshot(real)?;
        }
        Ok(())
    }

    #[test]
    fn nvfp4_checkpoint_headers_are_metadata_only_and_fail_closed() -> Result<()> {
        use crate::plan::testing::{t, write_safetensors};
        let value = serde_json::json!({
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "sliding_window": 2048,
            "vocab_size": 16,
            "dflash_config": {
                "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                "mask_token_id": 0, "selector_rank": 256, "selector_top_k": 16,
                "target_layer_ids": [0]
            },
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16}
        });
        let cfg = GlmDflashConfig::from_value(&value)?;
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), serde_json::to_vec(&value)?)?;
        let path = root.path().join("model.safetensors");

        // Both [] and [1] scalar shapes for weight_scale_2 pass header validation.
        for scalar_shape in [&[][..], &[1][..]] {
            let specs = nvfp4_header_specs(&cfg, scalar_shape);
            write_safetensors(&path, &specs.iter().map(|(dt, n, s)| t(n, dt, s)).collect::<Vec<_>>());
            validate_gqa_checkpoint_headers(root.path(), &cfg, GlmDraftRepresentation::Nvfp4W4a16)?;
        }

        // Fail closed on missing weight_scale, missing weight_scale_2, wrong dtypes, bad scalar shape,
        // stray input_scale, and quantized conv projection.
        let base = nvfp4_header_specs(&cfg, &[]);
        for drop_name in ["fc.weight_scale", "fc.weight_scale_2", "layers.0.self_attn.q_proj.weight_scale"] {
            let filtered: Vec<_> = base.iter().filter(|(_, n, _)| n != drop_name)
                .map(|(dt, n, s)| t(n, dt, s)).collect();
            write_safetensors(&path, &filtered);
            assert!(
                validate_gqa_checkpoint_headers(root.path(), &cfg, GlmDraftRepresentation::Nvfp4W4a16).is_err(),
                "expected failure when {drop_name} is missing"
            );
        }
        for (target, bad_dt, bad_shape) in [
            ("fc.weight", "BF16", vec![256, 128]),
            ("fc.weight_scale", "U8", vec![256, 16]),
            ("fc.weight_scale_2", "BF16", vec![]),
            ("fc.weight_scale_2", "F32", vec![2]),
            ("layers.0.attention_conv.kernel_projection.weight", "U8", vec![64, 128]),
            ("candidate_selector.hidden_projection.weight", "U8", vec![256, 128]),
        ] {
            let mut mutated = base.clone();
            let entry = mutated.iter_mut().find(|(_, n, _)| n == target).unwrap();
            entry.0 = bad_dt;
            entry.2 = bad_shape;
            write_safetensors(&path, &mutated.iter().map(|(dt, n, s)| t(n, dt, s)).collect::<Vec<_>>());
            assert!(
                validate_gqa_checkpoint_headers(root.path(), &cfg, GlmDraftRepresentation::Nvfp4W4a16).is_err(),
                "expected failure for {target} ({bad_dt})"
            );
        }
        // Stray W4A4 input_scale must fail closed.
        let mut with_input_scale = base.iter().map(|(dt, n, s)| t(n, dt, s)).collect::<Vec<_>>();
        with_input_scale.push(t("fc.input_scale", "F32", &[]));
        write_safetensors(&path, &with_input_scale);
        assert!(validate_gqa_checkpoint_headers(root.path(), &cfg, GlmDraftRepresentation::Nvfp4W4a16).is_err());

        // TP2 column sharding requires local K % 128 == 0 (`o_proj` K=256 -> local K=128 OK; K=128 -> local K=64 err).
        let small = GlmDflashConfig { heads: 2, kv_heads: 2, head_dim: 64, intermediate: 128, ..cfg.clone() };
        assert!(gqa_arena_requests(&small, GlmDraftRepresentation::Nvfp4W4a16, 0, 1).is_ok());
        assert!(gqa_arena_requests(&small, GlmDraftRepresentation::Nvfp4W4a16, 0, 2).is_err());

        // Regression (#4091 Finding #7): small head_dim=64 geometry (2 query heads -> o_proj K=128)
        // must reconcile runtime resident total against WeightArenaLayout and GlmDflashPhysicalLayout
        // with zero delta (each 128 B Q/K norm floors to 256 B).
        let small_d64 = GlmDflashConfig {
            hidden: 128,
            intermediate: 128,
            layers: 2,
            heads: 2,
            kv_heads: 1,
            head_dim: 64,
            ..cfg.clone()
        };
        let small_cap = GlmDraftCapacity::new(4, 2, small_d64.block)?;
        let small_runtime = small_d64.runtime_layout(GlmDraftRepresentation::Nvfp4W4a16, small_cap)?;
        let small_reqs = gqa_arena_requests(&small_d64, GlmDraftRepresentation::Nvfp4W4a16, 0, 1)?;
        let small_arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("small-d64", small_reqs)?;
        let small_physical = GlmDflashPhysicalLayout::new(
            &small_d64,
            GlmDraftRepresentation::Nvfp4W4a16,
            small_cap,
            188,
            0,
            cuteafd_core::WindowedPlaneKvLayout::Fp8,
        )?;
        assert_eq!(small_arena.padding_bytes(), 0);
        assert_eq!(
            small_runtime.weights.resident_bytes()?,
            small_arena.bytes() as u64,
            "head_dim=64 runtime resident total must match WeightArenaLayout with delta == 0"
        );
        assert_eq!(
            small_runtime.weights.resident_bytes()?,
            small_physical.resident_weights().0,
            "head_dim=64 runtime resident total must match GlmDflashPhysicalLayout"
        );

        // MLA drafter fails closed on Nvfp4W4a16.
        let mla_cfg = crate::formats::dflash::MlaDflashConfig {
            hidden_stream: Default::default(),
            mla: cuteafd_loader_io::formats::mla::MlaGeometry {
                hidden: 7168, heads: 64, q_rank: 1536, kv_rank: 512, nope: 128, rope: 64, value: 128,
            },
            intermediate: 14336, eps: 1e-5, block: 8, group: 16, selector_rank: 256, selector_top_k: 16,
            taps: vec![0, 1], vocab: 256, mask_token: 0, max_context: 8192,
            windows: vec![Some(4096), None],
            rotary: crate::formats::block_dspark::DsparkRotaryPlan {
                inv_freq: vec![1.0; 32], attention_factor: 1.0, softmax_factor: 1.0,
            },
            kind: cuteafd_core::coordinator_programs::MlaDraftKind::Dflash2,
            markov_rank: 0,
        };
        assert!(mla_arena_requests(&mla_cfg, GlmDraftRepresentation::Nvfp4W4a16).is_err());
        assert!(mla_cfg.weight_layout(GlmDraftRepresentation::Nvfp4W4a16).is_err());
        // Existing MLA BF16 and FP8 remain unaffected.
        assert!(mla_arena_requests(&mla_cfg, GlmDraftRepresentation::Bf16Only).is_ok());
        assert!(mla_arena_requests(&mla_cfg, GlmDraftRepresentation::Fp8Only).is_ok());
        Ok(())
    }
}
