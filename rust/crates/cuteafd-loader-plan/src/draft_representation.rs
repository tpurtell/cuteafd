//! Immutable GLM/GLM Flash DFlash storage and its device-loading contract.
//! The target owns its one vocabulary head (BF16, or GLM 5.3 Flash's FP8-only
//! head with --fp8-head); the drafter borrows it and never copies it.
use thiserror::Error;

/// Serving and standalone admission use the same drafter batch default.
pub const DEFAULT_DRAFT_SEQUENCES: usize = 16;

/// A checkpoint-declared target feature, not a user-selectable execution mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DraftHiddenStream {
    #[default]
    PlainResidual,
    AttnRes,
}

impl DraftHiddenStream {
    pub fn from_config(raw: &serde_json::Value) -> anyhow::Result<Self> {
        match raw.get("dflash_config").and_then(|config| config.get("aux_hidden_stream")) {
            None => Ok(Self::PlainResidual),
            Some(serde_json::Value::String(stream)) if stream == "attn_res" => Ok(Self::AttnRes),
            Some(other) => anyhow::bail!(
                "unsupported drafter dflash_config.aux_hidden_stream={other}; expected absent or \"attn_res\""
            ),
        }
    }

    pub fn read(snapshot: &std::path::Path) -> anyhow::Result<Self> {
        Self::from_config(&serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?)
    }
}


pub fn serving_draft_context_slots(sequences: usize, concurrency: usize, explicit: Option<usize>) -> usize {
    explicit.unwrap_or_else(|| 20.max(sequences).max(concurrency.saturating_mul(5).div_ceil(4)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmDraftRepresentation {
    Bf16Only,
    Fp8Only,
    Nvfp4W4a16,
}

impl GlmDraftRepresentation {
    /// Current DFlash readers support BF16 checkpoint weights. Quantization
    /// is an explicit convenience choice, independent of activation formats.
    pub fn from_fp8_option(fp8: Option<bool>) -> Self {
        // Drafter precision cannot change committed tokens; FP8 drafts measured faster
        // (GLM 5.3, 1 RTX + 4 Sparks: C1 code 41.5 -> 43.9, C4 63.9 -> 71.1 tok/s).
        if fp8 == Some(false) { Self::Bf16Only } else { Self::Fp8Only }
    }

    /// Auto-select `Nvfp4W4a16` when the drafter `config.json` declares ModelOpt
    /// `W4A16_NVFP4` (`quant_method == "modelopt"`, `group_size == 16`). Returns
    /// `Ok(None)` when no `quantization_config` is present (plain BF16 checkpoint).
    /// Fails closed on unsupported or malformed `quantization_config`.
    pub fn from_config(config: &serde_json::Value) -> anyhow::Result<Option<Self>> {
        let Some(quant) = config.get("quantization_config").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let obj = quant.as_object()
            .ok_or_else(|| anyhow::anyhow!("drafter quantization_config must be a JSON object"))?;
        let method = obj.get("quant_method").and_then(|v| v.as_str());
        let algo = obj.get("quant_algo").and_then(|v| v.as_str());
        let group_size = obj.get("group_size").and_then(|v| v.as_u64());
        if algo == Some("W4A16_NVFP4") {
            anyhow::ensure!(
                method == Some("modelopt"),
                "drafter W4A16_NVFP4 requires quantization_config.quant_method == \"modelopt\", found {:?}",
                method
            );
            anyhow::ensure!(
                group_size == Some(16),
                "drafter W4A16_NVFP4 requires quantization_config.group_size == 16, found {:?}",
                group_size
            );
            return Ok(Some(Self::Nvfp4W4a16));
        }
        anyhow::bail!(
            "unsupported drafter quantization_config (quant_method={method:?}, quant_algo={algo:?})"
        );
    }

    /// Resolve representation from drafter `config.json` and optional `--draft-fp8` override:
    /// native `W4A16_NVFP4` checkpoints always keep `Nvfp4W4a16` (rejecting explicit FP8/BF16
    /// overrides); plain BF16 checkpoints fall back to [`Self::from_fp8_option`].
    pub fn resolve_from_config(config: &serde_json::Value, fp8: Option<bool>) -> anyhow::Result<Self> {
        if let Some(detected) = Self::from_config(config)? {
            anyhow::ensure!(
                fp8.is_none(),
                "native {} drafter checkpoint does not accept explicit FP8/BF16 override",
                detected.name()
            );
            return Ok(detected);
        }
        Ok(Self::from_fp8_option(fp8))
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16Only => "BF16",
            Self::Fp8Only => "FP8",
            Self::Nvfp4W4a16 => "NVFP4",
        }
    }
}

/// Logical matrix group inside a standard GQA DFlash2 drafter.
///
/// `Bf16Only` and `Fp8Only` treat both groups identically (leaving global
/// [`draft_weight_role`] and existing BF16/FP8/MLA drafters untouched).
/// `Nvfp4W4a16` quantizes only `Body` projections while keeping `ConvOrSelector`
/// projections in BF16 (matching ModelOpt `exclude_modules`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GqaMatrixKind {
    Body,
    ConvOrSelector,
}

/// Resident on-device storage format for one GQA DFlash2 matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GqaMatrixStorage {
    Bf16,
    Fp8,
    Nvfp4W4a16,
}

pub const fn gqa_matrix_storage(
    representation: GlmDraftRepresentation,
    kind: GqaMatrixKind,
) -> GqaMatrixStorage {
    match (representation, kind) {
        (GlmDraftRepresentation::Bf16Only, _) => GqaMatrixStorage::Bf16,
        (GlmDraftRepresentation::Fp8Only, _) => GqaMatrixStorage::Fp8,
        (GlmDraftRepresentation::Nvfp4W4a16, GqaMatrixKind::Body) => GqaMatrixStorage::Nvfp4W4a16,
        (GlmDraftRepresentation::Nvfp4W4a16, GqaMatrixKind::ConvOrSelector) => GqaMatrixStorage::Bf16,
    }
}

/// Shared precision boundary, independent of the drafter's attention dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftWeightRole { BodyLinear, NativeAuxiliary, PredictionHead }

/// Embeddings, norms, learned convolution bases and codebooks are not body
/// linear layers. Vocabulary, Markov and confidence heads retain native math.
/// Unknown names fail closed rather than silently inheriting a representation.
pub fn draft_weight_role(name: &str) -> Option<DraftWeightRole> {
    use DraftWeightRole::*;
    if name == "lm_head.weight" || name.starts_with("markov_head.") || name.starts_with("confidence_head.") {
        return Some(PredictionHead);
    }
    if name == "embed_tokens.weight" || name.ends_with("_codebook") || name.ends_with(".base_kernel")
        || name.ends_with("norm.weight") || name == "norm.weight" {
        return Some(NativeAuxiliary);
    }
    if name == "fc.weight" || name == "candidate_selector.hidden_projection.weight"
        || name.ends_with(".kernel_projection.weight") || name.contains(".mlp.") && name.ends_with("_proj.weight")
        || [".mlp.w1.weight", ".mlp.w2.weight", ".mlp.w3.weight"].iter().any(|native| name.ends_with(native))
        || name.contains(".self_attn.") && name.ends_with("_proj.weight")
        || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") {
        return Some(BodyLinear);
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmDraftCapacity {
    pub context_slots: usize,
    pub max_batch_sequences: usize,
    pub block_rows: usize,
}

impl GlmDraftCapacity {
    pub fn new(context_slots: usize, max_batch_sequences: usize, block: usize)
        -> Result<Self, GlmDraftStorageError> {
        if context_slots == 0 || max_batch_sequences == 0 || max_batch_sequences > context_slots || block < 2 {
            return Err(GlmDraftStorageError::Unsupported("draft batch must fit nonzero context slots and block >= 2"));
        }
        // Native ring destinations use signed32 row indices (-1 means skip).
        if mul(context_slots as u64, 2048)? > i32::MAX as u64 + 1 {
            return Err(GlmDraftStorageError::Unsupported("context slots exceed native ring row indices"));
        }
        let block_rows = max_batch_sequences.checked_mul(block).ok_or(GlmDraftStorageError::Overflow)?;
        Ok(Self { context_slots, max_batch_sequences, block_rows })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmDraftGeometry {
    pub hidden: u64,
    pub intermediate: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub taps: u64,
    pub vocab: u64,
    pub conv_group: u64,
    pub selector_rank: u64,
}

/// One owned GEMM `[n,k]`; the target vocabulary head is absent by design.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmDraftLinearShape {
    pub k: u64,
    pub n: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmDraftWeightLayout {
    pub bf16_values: u64,
    pub fp8_values: u64,
    pub fp8_scales: u64,
    pub nvfp4_values: u64,
    pub nvfp4_scales: u64,
    pub nvfp4_scale2: u64,
    /// Norms and two-tap convolution base kernels, preserving BF16 values.
    pub bf16_auxiliary: u64,
    /// Distinct learned selector codebooks; they are not GEMM copies.
    pub bf16_codebooks: u64,
    /// One BF16 source matrix while packing. Drain before releasing it.
    pub max_load_staging: u64,
}

impl GlmDraftWeightLayout {
    pub fn resident_bytes(&self) -> Result<u64, GlmDraftStorageError> {
        sum([
            self.bf16_values,
            self.fp8_values,
            self.fp8_scales,
            self.nvfp4_values,
            self.nvfp4_scales,
            self.nvfp4_scale2,
            self.bf16_auxiliary,
            self.bf16_codebooks,
        ])
    }

    pub fn loading_peak_bytes(&self) -> Result<u64, GlmDraftStorageError> {
        add(self.resident_bytes()?, self.max_load_staging)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmDraftFp8ScratchLayout {
    pub rows: usize,
    pub shapes: Vec<GlmDraftLinearShape>,
}

/// Admission and loading consume this same checked weight/scratch contract.
/// Ring, attention and activation arenas remain separately sized from capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmDraftRuntimeLayout {
    pub capacity: GlmDraftCapacity,
    pub weights: GlmDraftWeightLayout,
    pub fp8_scratch: Option<GlmDraftFp8ScratchLayout>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GlmDraftStorageError {
    #[error(transparent)]
    Topk(#[from] crate::formats::dflash::DflashTopkVocabError),
    #[error(transparent)]
    Speculators(#[from] crate::formats::dflash::SpeculatorsDflashError),
    #[error("unsupported GLM DFlash storage: {0}")]
    Unsupported(&'static str),
    #[error("GLM DFlash storage byte count overflow")]
    Overflow,
}

fn mul(a: u64, b: u64) -> Result<u64, GlmDraftStorageError> {
    a.checked_mul(b).ok_or(GlmDraftStorageError::Overflow)
}
fn add(a: u64, b: u64) -> Result<u64, GlmDraftStorageError> {
    a.checked_add(b).ok_or(GlmDraftStorageError::Overflow)
}
fn sum(values: impl IntoIterator<Item = u64>) -> Result<u64, GlmDraftStorageError> {
    values.into_iter().try_fold(0, add)
}

impl GlmDraftRuntimeLayout {
    pub fn new(g: GlmDraftGeometry, mode: GlmDraftRepresentation, capacity: GlmDraftCapacity,
        tap_rows: usize) -> Result<Self, GlmDraftStorageError> {
        crate::formats::dflash::validate_topk_vocab(g.vocab)?;
        if [g.hidden, g.intermediate, g.layers, g.heads, g.kv_heads, g.head_dim, g.taps, g.vocab,
            g.conv_group, g.selector_rank].contains(&0) || g.heads % g.kv_heads != 0
            || g.hidden % g.conv_group != 0 || tap_rows == 0 {
            return Err(GlmDraftStorageError::Unsupported("invalid drafter geometry"));
        }
        if !matches!(g.head_dim, 128 | 64) || g.selector_rank != 256 {
            return Err(GlmDraftStorageError::Unsupported("kernels require head_dim 128 or 64 and selector rank 256"));
        }
        let h = g.hidden;
        let attention = mul(g.heads, g.head_dim)?;
        let kv = mul(g.kv_heads, g.head_dim)?;
        let conv = mul(4, h)? / g.conv_group;
        let fc = GlmDraftLinearShape { k: mul(g.taps, h)?, n: h };
        let projection = GlmDraftLinearShape { k: h, n: g.selector_rank };
        let layer_shapes = [
            GlmDraftLinearShape { k: h, n: conv },
            GlmDraftLinearShape { k: h, n: add(attention, mul(2, kv)?)? },
            GlmDraftLinearShape { k: attention, n: h },
            GlmDraftLinearShape { k: h, n: conv },
            GlmDraftLinearShape { k: h, n: mul(2, g.intermediate)? },
            GlmDraftLinearShape { k: g.intermediate, n: h },
        ];
        let values = sum([mul(fc.k, fc.n)?, mul(projection.k, projection.n)?,
            mul(g.layers, sum(layer_shapes.iter().map(|s| mul(s.k, s.n)).collect::<Result<Vec<_>, _>>()?)?)?])?;
        // Two layer norms, two [2,2,hidden] base kernels and Q/K head norms.
        let bf16_auxiliary = mul(2, sum([mul(2, h)?,
            mul(g.layers, add(mul(10, h)?, mul(2, g.head_dim)?)?)?])?)?;
        let bf16_codebooks = mul(4, mul(g.vocab, g.selector_rank)?)?;
        let uses_fp8 = mode == GlmDraftRepresentation::Fp8Only;
        let uses_nvfp4 = mode == GlmDraftRepresentation::Nvfp4W4a16;
        let mut shapes = vec![fc, projection];
        shapes.extend(layer_shapes);
        // Context updates consume only the K|V row slice of packed QKV.
        shapes.push(GlmDraftLinearShape { k: h, n: mul(2, kv)? });
        if uses_fp8 && shapes.iter().any(|s| s.n % 16 != 0 || s.k % 128 != 0) {
            return Err(GlmDraftStorageError::Unsupported("FP8 GEMMs require N multiples of 16 and K multiples of 128"));
        }
        let weights = if uses_nvfp4 {
            let body_layer = [layer_shapes[1], layer_shapes[2], layer_shapes[4], layer_shapes[5]];
            let conv_layer = [layer_shapes[0], layer_shapes[3]];
            if std::iter::once(fc).chain(body_layer).any(|s| s.k % 128 != 0 || s.n > 524_280) {
                return Err(GlmDraftStorageError::Unsupported(
                    "NVFP4 W4A16 body GEMMs require K multiples of 128 and N <= 524280",
                ));
            }
            if std::iter::once(projection).chain(conv_layer).any(|s| s.k % 8 != 0 || s.n % 8 != 0) {
                return Err(GlmDraftStorageError::Unsupported(
                    "NVFP4 W4A16 BF16 conv/selector projections require K and N multiples of 8",
                ));
            }
            let alloc = |bytes: u64| bytes.max(256);
            let nvfp4_values = add(
                alloc(mul(fc.n, fc.k / 2)?),
                mul(
                    g.layers,
                    sum(body_layer.iter().map(|s| Ok::<_, GlmDraftStorageError>(alloc(mul(s.n, s.k / 2)?))).collect::<Result<Vec<_>, _>>()?)?,
                )?,
            )?;
            let nvfp4_scales = add(
                alloc(mul(fc.n, fc.k / 16)?),
                mul(
                    g.layers,
                    sum(body_layer.iter().map(|s| Ok::<_, GlmDraftStorageError>(alloc(mul(s.n, s.k / 16)?))).collect::<Result<Vec<_>, _>>()?)?,
                )?,
            )?;
            let nvfp4_scale2 = mul(add(1, mul(4, g.layers)?)?, 256)?;
            let bf16_values = add(
                alloc(mul(2, mul(projection.k, projection.n)?)?),
                mul(
                    g.layers,
                    sum(conv_layer.iter().map(|s| Ok::<_, GlmDraftStorageError>(alloc(mul(2, mul(s.k, s.n)?)?))).collect::<Result<Vec<_>, _>>()?)?,
                )?,
            )?;
            // Apply the 256-byte device allocation floor per auxiliary tensor and codebook
            // (matches `gqa_arena_requests` and `GlmDflashPhysicalLayout`, including small
            // `head_dim = 64` geometries where 128-byte Q/K norms floor to 256 B each).
            let nvfp4_bf16_auxiliary = add(
                mul(2, alloc(mul(2, h)?))?,
                mul(
                    g.layers,
                    sum([
                        mul(2, alloc(mul(2, h)?))?,
                        mul(2, alloc(mul(8, h)?))?,
                        mul(2, alloc(mul(2, g.head_dim)?))?,
                    ])?,
                )?,
            )?;
            let nvfp4_bf16_codebooks = mul(2, alloc(mul(2, mul(g.vocab, g.selector_rank)?)?))?;
            GlmDraftWeightLayout {
                bf16_values,
                fp8_values: 0,
                fp8_scales: 0,
                nvfp4_values,
                nvfp4_scales,
                nvfp4_scale2,
                bf16_auxiliary: nvfp4_bf16_auxiliary,
                bf16_codebooks: nvfp4_bf16_codebooks,
                max_load_staging: 0,
            }
        } else {
            let max_load_staging = if uses_fp8 {
                mul(2, shapes.iter().map(|s| mul(s.k, s.n)).collect::<Result<Vec<_>, _>>()?
                    .into_iter().max().unwrap_or(0))?
            } else { 0 };
            GlmDraftWeightLayout {
                bf16_values: if uses_fp8 { 0 } else { mul(2, values)? },
                fp8_values: if uses_fp8 { values } else { 0 },
                fp8_scales: if uses_fp8 { mul(values / 128, 4)? } else { 0 },
                nvfp4_values: 0,
                nvfp4_scales: 0,
                nvfp4_scale2: 0,
                bf16_auxiliary,
                bf16_codebooks,
                max_load_staging,
            }
        };
        Ok(Self { capacity, weights, fp8_scratch: uses_fp8.then_some(GlmDraftFp8ScratchLayout {
            rows: tap_rows.max(capacity.block_rows), shapes,
        }) })
    }
}

/// Native fp8_gemv.cu scratch contract; SM count affects the split partial arena.
pub fn draft_fp8_scratch_bytes(rows: u64, k: u64, n: u64, sms: u64, mode: u8) -> u64 {
    let align = |bytes: u64| bytes.div_ceil(256) * 256;
    if n < 16 || k < 128 || sms == 0 || mode > 2 { return 0; }
    let tiles = n / 16;
    let blocks = k / 128;
    let wanted = (sms * 16).div_ceil(tiles).clamp(1, blocks);
    let splits = blocks.div_ceil(blocks.div_ceil(wanted));
    let capacity = if mode == 0 { 64 } else { 128 };
    align(2 * capacity * 4) + align(k.div_ceil(256) * capacity * 4) + align(k * capacity * 2)
        + if mode == 2 { align(k / 128 * capacity * 4) } else { 0 }
        + if splits > 1 { align(splits * rows.min(capacity) * n * 4) } else { 0 }
}

/// SM-independent owned arenas and candidate-local linear/attention scratch at readiness.
/// The target head and its mask row are borrowed.
pub fn draft_workspace_bytes(g: GlmDraftGeometry, capacity: GlmDraftCapacity, block: u64,
    fp8: bool, sms: u64, mode: u8, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>) -> Result<(u64, u64), GlmDraftStorageError> {
    let kv_cache = kv_cache.into();
    // Validate before arithmetic, including hostile config.json values. Native kernels and
    // allocation indices are signed32; the additional bound keeps all arena products in u64.
    if [g.hidden, g.intermediate, g.layers, g.heads, g.kv_heads, g.head_dim, g.taps, g.vocab,
        g.conv_group, g.selector_rank, block].iter().any(|&n| n == 0 || n > 1_000_000)
        || g.layers > 1024 || g.heads > 4096 || g.kv_heads > 4096 || g.taps > 1024
        || capacity.max_batch_sequences > 32 || block > 128 || mode > 2 || sms == 0 || sms > 4096 {
        return Err(GlmDraftStorageError::Unsupported("draft geometry exceeds native arena limits"));
    }
    GlmDraftRuntimeLayout::new(g, if fp8 { GlmDraftRepresentation::Fp8Only } else { GlmDraftRepresentation::Bf16Only }, capacity, 2048)?;
    let allocation = |n: u64| n.max(256);
    let sequences = capacity.max_batch_sequences as u64;
    let rows = sequences * block;
    let drafted = sequences * (block - 1);
    let kv = g.kv_heads * g.head_dim;
    let attention = g.heads * g.head_dim;
    let conv = mul(4, g.hidden)? / g.conv_group;
    let owned = add(mul(mul(mul(2,g.layers)?,capacity.context_slots as u64)?,mul(2048, kv_cache.plane_record_bytes(g.kv_heads as usize, g.head_dim as usize) as u64)?)?,
        mul(2048,sum([mul(mul(g.taps,g.hidden)?,2)?,mul(g.hidden,4)?,mul(kv,4)?,12])?)?)?;
    let workspace = [4 << 20, rows * g.hidden * 2, rows * g.hidden * 2, rows * g.hidden * 2,
        rows * conv * 2, rows * (attention + 2 * kv) * 2, rows * attention * 2,
        rows * kv * 2, rows * kv * 2, rows * attention * 2, rows * g.hidden * 2,
        rows * 2 * g.intermediate * 2, rows * g.intermediate * 2, rows * g.vocab * 4,
        drafted * 16 * 4, drafted * 16 * 4, rows * g.selector_rank * 2, sequences * 4,
        rows * 4, drafted * 4, drafted * 16, rows * 8, 3 * sequences * 4,
        drafted * 64 * 16 * 8].into_iter().map(allocation).sum::<u64>();
    let scratch = if fp8 {
        let layout = GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Fp8Only, capacity, 2048)?;
        layout.fp8_scratch.unwrap().shapes.iter().map(|s|
            draft_fp8_scratch_bytes(2048.max(rows), s.k, s.n, sms, mode)).max().unwrap_or(256)
    } else { 0 };
    let attention_scratch = cuteafd_loader_placement::serving_capacity::draft_attention_workspace_bytes(sequences,
        g.kv_heads, 2, 2048 + block, g.head_dim, sms).map_err(|_| GlmDraftStorageError::Overflow)?;
    // Both SM-sized arenas follow the selected GPU, even for BF16 projections.
    Ok((add(owned, workspace)?, add(scratch, allocation(attention_scratch))?))
}

pub fn is_dspark(config: &serde_json::Value) -> bool {
    config["speculators_model_type"] == "dspark" || config["architectures"].as_array()
        .is_some_and(|a| a.iter().any(|v| v == "DSparkDraftModel" || v == "Qwen3DSparkModel"))
}

/// One byte-exact retained MiMo DFlash context mark (opaque K/V records and valid floor).
pub fn mimo_draft_mark_bytes(
    layers: u64,
    kv_heads: u64,
    head_dim: u64,
    kv_cache: cuteafd_core::WindowedPlaneKvLayout,
) -> Result<u64, String> {
    let mul = |a: u64, b: u64| a.checked_mul(b).ok_or_else(|| "DFlash storage byte count overflow".to_string());
    let add = |a: u64, b: u64| a.checked_add(b).ok_or_else(|| "DFlash storage byte count overflow".to_string());
    let payload = mul(kv_heads, head_dim)?;
    let align16 = |bytes: u64| Ok::<_, String>(add(bytes, 15)? / 16 * 16);
    let plane = match kv_cache {
        cuteafd_core::WindowedPlaneKvLayout::Bf16 => mul(payload, 2)?,
        cuteafd_core::WindowedPlaneKvLayout::Fp8 => align16(add(payload, mul(kv_heads, 4)?)?)?,
        cuteafd_core::WindowedPlaneKvLayout::I8 => {
            if head_dim != 128 || kv_heads == 0 {
                return Err("MiMo native int8 drafter planes need nonzero 128-dim heads".into());
            }
            align16(add(payload, mul(kv_heads, 6)?)?)?
        }
    };
    mul(mul(mul(layers, 1024)?, plane)?, 2)?
        .checked_add(8)
        .ok_or_else(|| "DFlash storage byte count overflow".to_string())
}

/// Serving owns one draft ring per scheduler slot unless explicitly overridden.
pub fn flash_serving_draft_limits(max_sequences: usize, sequences: usize, slots: Option<usize>)
    -> (Option<usize>, usize) {
    match slots {
        Some(slots) => (Some(slots), sequences),
        None => { let slots = max_sequences.max(1); (Some(slots), sequences.min(slots)) }
    }
}

/// Flash planning, admission and loading share one checkpoint-derived head row capacity.
pub fn flash_draft_capacity(config: &serde_json::Value, context_slots: Option<usize>, sequences: usize)
    -> Result<GlmDraftCapacity, GlmDraftStorageError> {
    let slots = context_slots.unwrap_or(20.max(sequences));
    let (block, batch) = if is_dspark(config) {
        let cfg = crate::formats::block_dspark::BlockDsparkConfig::from_json(config)
            .map_err(|_| GlmDraftStorageError::Unsupported("invalid dSpark checkpoint"))?;
        (cfg.block, sequences.min(slots).min(32))
    } else {
        let (_, block) = draft_geometry(config)?;
        (usize::try_from(block).map_err(|_| GlmDraftStorageError::Overflow)?, sequences.min(slots))
    };
    GlmDraftCapacity::new(slots, batch, block)
}

pub fn draft_geometry(config: &serde_json::Value) -> Result<(GlmDraftGeometry, u64), GlmDraftStorageError> {
    let int = |value: &serde_json::Value, name: &str| value[name].as_u64()
        .ok_or(GlmDraftStorageError::Unsupported("missing draft geometry"));
    let config = &*crate::formats::dflash::flat_config(config)?;
    let d = &config["dflash_config"];
    crate::formats::dflash::validate_topk_vocab(int(config, "vocab_size")?)?;
    Ok((GlmDraftGeometry {
        hidden: int(config, "hidden_size")?, intermediate: int(config, "intermediate_size")?,
        layers: int(config, "num_hidden_layers")?, heads: int(config, "num_attention_heads")?,
        kv_heads: int(config, "num_key_value_heads")?, head_dim: int(config, "head_dim")?,
        taps: d["target_layer_ids"].as_array().ok_or(GlmDraftStorageError::Unsupported("missing draft taps"))?.len() as u64,
        vocab: int(config, "vocab_size")?, conv_group: int(d, "conv_group_size")?,
        selector_rank: int(d, "selector_rank")?,
    }, int(d, "block_size")?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftResidency {
    pub owned: u64,
    pub scratch: u64,
    pub weights: cuteafd_loader_placement::placement::ResidentWeights,
}

pub fn draft_resident_bytes(config: &serde_json::Value, slots: usize, sequences: usize, sms: u64, kv_cache: cuteafd_core::GqaPlaneKvLayout)
    -> Result<DraftResidency, GlmDraftStorageError> {
    draft_resident_bytes_with_mode(config, slots, sequences, sms, GlmDraftRepresentation::Fp8Only, 2, kv_cache)
}

pub fn draft_resident_bytes_with_mode(config: &serde_json::Value, slots: usize, sequences: usize, sms: u64,
    representation: GlmDraftRepresentation, mode: u8, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>) -> Result<DraftResidency, GlmDraftStorageError> {
    let kv_cache = kv_cache.into();
    if mode > 2 || sms == 0 || sms > 4096 { return Err(GlmDraftStorageError::Unsupported("invalid draft scratch mode or SM count")); }
    if is_dspark(config) {
        let kv_cache = kv_cache.planes().legacy().ok_or(GlmDraftStorageError::Unsupported("dSpark requires BF16 or FP8 GQA planes"))?;
        return dspark_resident_bytes(config, slots, sequences.min(32), sms, representation, mode, kv_cache);
    }
    let (g, block) = draft_geometry(config)?;
    let capacity = GlmDraftCapacity::new(slots, sequences, usize::try_from(block).map_err(|_| GlmDraftStorageError::Overflow)?)?;
    let layout = GlmDraftRuntimeLayout::new(g, representation, capacity, 2048)?;
    let (workspace, scratch) = draft_workspace_bytes(g, capacity, block,
        representation == GlmDraftRepresentation::Fp8Only, sms, mode, kv_cache)?;
    let weights = layout.weights.resident_bytes()?;
    Ok(DraftResidency { owned: add(weights, workspace)?, scratch,
        weights: cuteafd_loader_placement::placement::ResidentWeights(weights) })
}

fn dspark_resident_bytes(config: &serde_json::Value, slots: usize, sequences: usize, sms: u64,
    representation: GlmDraftRepresentation, mode: u8, kv_cache: cuteafd_core::GqaPlaneKvLayout) -> Result<DraftResidency, GlmDraftStorageError> {
    block_dspark_resident_bytes(config, slots, sequences, sms, representation, mode, 2048, kv_cache)
}

/// Shared dSpark inventory for an explicitly admitted context capacity. The
/// target embedding/head remain borrowed, never charged as owned draft weights.
#[allow(clippy::too_many_arguments)]
pub fn block_dspark_resident_bytes(config: &serde_json::Value, slots: usize, sequences: usize, sms: u64,
    representation: GlmDraftRepresentation, mode: u8, capacity: usize, kv_cache: cuteafd_core::GqaPlaneKvLayout)
    -> Result<DraftResidency, GlmDraftStorageError> {
    let cfg = crate::formats::block_dspark::BlockDsparkConfig::from_json(config)
        .map_err(|_| GlmDraftStorageError::Unsupported("invalid dSpark checkpoint"))?;
    if cfg.window.is_some_and(|window| capacity != window) {
        return Err(GlmDraftStorageError::Unsupported("invalid dSpark context admission"));
    }
    let keys = capacity.checked_add(cfg.block).ok_or(GlmDraftStorageError::Overflow)?;
    config_resident_bytes(&cfg, slots, sequences, sms, representation, mode, capacity, keys, kv_cache)
}

/// The inventory of `cfg` with slot-local planes of `capacity` rows and an attention
/// workspace for `keys` keys per step.
#[allow(clippy::too_many_arguments)]
fn config_resident_bytes(cfg: &crate::formats::block_dspark::BlockDsparkConfig, slots: usize, sequences: usize,
    sms: u64, representation: GlmDraftRepresentation, mode: u8, capacity: usize, keys: usize,
    kv_cache: cuteafd_core::GqaPlaneKvLayout) -> Result<DraftResidency, GlmDraftStorageError> {
    if mode > 2 || sms == 0 || sms > 4096 {
        return Err(GlmDraftStorageError::Unsupported("invalid draft scratch mode or SM count"));
    }
    if representation == GlmDraftRepresentation::Nvfp4W4a16 {
        return Err(GlmDraftStorageError::Unsupported("dSpark does not support NVFP4 W4A16 representation"));
    }
    if capacity == 0
        || capacity.checked_add(cfg.block).is_none_or(|keys| keys > i32::MAX as usize)
        || slots.checked_mul(capacity).is_none_or(|rows| rows > i32::MAX as usize) {
        return Err(GlmDraftStorageError::Unsupported("invalid dSpark context admission"));
    }
    let (h, inter, layers, heads, kvh, dim, vocab) = (cfg.hidden as u64, cfg.intermediate as u64,
        cfg.layers as u64, cfg.heads as u64, cfg.kv_heads as u64, cfg.head_dim as u64, cfg.vocab as u64);
    let (taps, block, capacity, keys) = (cfg.taps.len() as u64, cfg.block as u64, capacity as u64, keys as u64);
    if [h,inter,layers,heads,kvh,vocab,block,taps].iter().any(|&n| n > 1_000_000)
        || layers > 1024 || heads > 4096 || kvh > 4096 || taps > 1024 || block > 128
        || !matches!(dim, 64 | 128) || heads % kvh != 0 || taps == 0
        || !matches!(cfg.rank, 256 | 512) || !crate::formats::block_dspark::supports_sequences(sequences) || sequences > slots {
        return Err(GlmDraftStorageError::Unsupported("invalid dSpark geometry or capacity"));
    }
    let q = mul(heads, dim)?;
    let kv = mul(kvh, dim)?;
    let shapes = [(mul(taps,h)?, h), (h, add(q,mul(2,kv)?)?), (q,h), (h,mul(2,inter)?), (inter,h)];
    let values = add(mul(shapes[0].0, shapes[0].1)?, mul(layers,
        sum(shapes[1..].iter().map(|&(k,n)| mul(k,n)).collect::<Result<Vec<_>,_>>()?)?)?)?;
    let fp8 = representation == GlmDraftRepresentation::Fp8Only;
    if fp8 && shapes.iter().any(|&(k,n)| k % 128 != 0 || n % 16 != 0) {
        return Err(GlmDraftStorageError::Unsupported("dSpark FP8 matrix alignment"));
    }
    let weights = sum([mul(values, if fp8 { 1 } else { 2 })?, if fp8 { mul(values / 128,4)? } else { 0 },
        mul(2,add(mul(2,h)?,mul(layers,add(mul(2,h)?,mul(2,dim)?)?)?)?)?,
        mul(4,mul(vocab,cfg.rank as u64)?)?, mul(vocab,4)?, mul(add(h,cfg.rank as u64)?,2)?.max(256),256, if dim == 128 { dim * 2 } else { 0 }])?;
    let rows = mul(sequences as u64,block)?;
    let owned = sum([mul(mul(mul(2,layers)?,slots as u64)?,mul(capacity, kv_cache.plane_record_bytes(kvh as usize, dim as usize) as u64)?)?,
        mul(2048,sum([mul(mul(taps,h)?,2)?,mul(h,4)?,mul(kv,4)?,12])?)?])?;
    let terms = [(rows,h,2),(rows,h,2),(rows,add(q,mul(2,kv)?)?,2),(rows,q,2),(rows,kv,2),
        (rows,kv,2),(rows,q,2),(rows,h,2),(rows,mul(2,inter)?,2),(rows,inter,2),(rows,vocab,4),
        (sequences as u64,1,4),(rows,1,4),(rows,1,4),(rows,1,4),(rows,1,8),(sequences as u64,3,4)];
    let mut workspace = 4 << 20;
    for (a,b,c) in terms { workspace = add(workspace,mul(mul(a,b)?,c)?.max(256))?; }
    let attention_scratch = cuteafd_loader_placement::serving_capacity::draft_attention_workspace_bytes(
        sequences as u64, kvh, (heads / kvh * block).div_ceil(32), keys, dim, sms)
        .map_err(|_| GlmDraftStorageError::Overflow)?.max(256);
    workspace = add(workspace,add(mul(sequences as u64,296*8)?,mul(rows,4)?)?.max(256))?;
    let mut scratch_shapes = shapes.to_vec(); scratch_shapes.push((h,mul(2,kv)?));
    let scratch = if fp8 { scratch_shapes.iter().map(|&(k,n)|
        draft_fp8_scratch_bytes(rows.max(2048),k,n,sms,mode)).max().unwrap_or(256) } else { 0 };
    Ok(DraftResidency { owned: sum([weights,owned,workspace])?, scratch: add(scratch,attention_scratch)?,
        weights: cuteafd_loader_placement::placement::ResidentWeights(weights) })
}

/// The inventory under `storage`: paged storage replaces the slot-local planes with
/// the target-token-sized pool and its page-table allocation, and sizes attention
/// scratch from the bounded scan, never from a windowed drafter's context limit.
#[allow(clippy::too_many_arguments)]
pub fn block_dspark_paged_resident_bytes(config: &serde_json::Value, slots: usize, sequences: usize,
    sms: u64, representation: GlmDraftRepresentation, mode: u8,
    storage: crate::formats::block_dspark::DraftStorage,
    target_tokens: usize, kv: cuteafd_core::GqaPlaneKvLayout)
    -> Result<DraftResidency, GlmDraftStorageError> {
    let cfg = crate::formats::block_dspark::BlockDsparkConfig::from_json(config)
        .and_then(|cfg| cfg.with_storage(storage))
        .map_err(|_| GlmDraftStorageError::Unsupported("invalid dSpark checkpoint"))?;
    let layout = cfg.paged_cache_layout(storage, slots, target_tokens, kv)
        .map_err(|_| GlmDraftStorageError::Unsupported("invalid dSpark paged admission"))?;
    let context = storage.capacity();
    let residency = config_resident_bytes(&cfg, slots, sequences, sms, representation, mode, context,
        storage.scan_keys(cfg.block), kv)?;
    if !storage.is_paged() { return Ok(residency); }
    let old = mul(mul(mul(slots as u64, context as u64)?, cfg.layers as u64)?,
        mul(2, kv.plane_record_bytes(cfg.kv_heads, cfg.head_dim) as u64)?)?;
    let tables = layout.page_table_bytes.max(256);
    Ok(DraftResidency { owned: add(residency.owned.checked_sub(old).ok_or(GlmDraftStorageError::Overflow)?,
        add(layout.full_bytes, tables)?)?, ..residency })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_drafter_precision_role_keeps_prediction_heads_native() {
        use DraftWeightRole::*;
        for family in ["Inferact DSpark", "Lithos DSpark", "GLM DFlash", "lightseek MLA", "RadixArk MLA"] {
            for name in ["fc.weight", "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight",
                "layers.0.self_attn.v_proj.weight", "layers.0.self_attn.o_proj.weight",
                "layers.0.self_attn.q_a_proj.weight", "layers.0.self_attn.q_b_proj.weight",
                "layers.0.self_attn.kv_a_proj_with_mqa.weight", "layers.0.self_attn.kv_b_proj.weight",
                "layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight", "layers.0.mlp.down_proj.weight",
                "layers.0.attention_conv.kernel_projection.weight", "layers.0.mlp_conv.kernel_projection.weight",
                "candidate_selector.hidden_projection.weight"] {
                assert_eq!(draft_weight_role(name), Some(BodyLinear), "{family}: {name}");
            }
            for name in ["lm_head.weight", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
                "confidence_head.proj.weight", "confidence_head.proj.bias"] {
                assert_eq!(draft_weight_role(name), Some(PredictionHead), "{family}: {name}");
            }
            for name in ["embed_tokens.weight", "norm.weight", "hidden_norm.weight", "layers.0.input_layernorm.weight",
                "layers.0.self_attn.q_a_layernorm.weight", "layers.0.self_attn.kv_a_layernorm.weight",
                "layers.0.attention_conv.base_kernel", "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook"] {
                assert_eq!(draft_weight_role(name), Some(NativeAuxiliary), "{family}: {name}");
            }
        }
        assert_eq!(draft_weight_role("unknown.weight"), None);
    }

    fn geometry(flash: bool) -> GlmDraftGeometry {
        GlmDraftGeometry {
            hidden: if flash { 4096 } else { 6144 }, intermediate: 12288,
            layers: if flash { 5 } else { 6 }, heads: if flash { 32 } else { 64 },
            kv_heads: 8, head_dim: 128, taps: if flash { 5 } else { 6 }, vocab: 154880,
            conv_group: 16, selector_rank: 256,
        }
    }

    #[test]
    fn topk_vocab_refuses_native_abi_before_weight_inventory() {
        let capacity = GlmDraftCapacity::new(20, 16, 8).unwrap();
        for vocab in [15, i32::MAX as u64 + 1] {
            let mut g = geometry(false);
            g.vocab = vocab;
            assert!(matches!(GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Bf16Only,
                capacity, 2048), Err(GlmDraftStorageError::Topk(_))));
        }
        let mut g = geometry(false);
        g.vocab = 202048;
        assert!(GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Bf16Only, capacity, 2048).is_ok());
    }

    /// RedHatAI/GLM-5.3-Flash-speculator.dspark-preview, revision 1972f1f0.
    fn flash_dspark() -> serde_json::Value {
        serde_json::json!({"architectures":["DSparkDraftModel"],"speculators_model_type":"dspark",
            "target_hidden_size":null,"aux_hidden_state_layer_ids":[20,28,32,36,40,44],"block_size":8,
            "confidence_head_with_markov":true,"draft_vocab_size":154880,"enable_confidence_head":true,
            "markov_head_type":"vanilla","markov_rank":256,"mask_token_id":154856,"sample_from_anchor":true,
            "sliding_window_non_causal":false,"transformer_layer_config":{"attention_bias":false,"head_dim":64,
                "hidden_act":"silu","hidden_size":4096,"intermediate_size":12288,
                "layer_types":vec!["sliding_attention";5],"max_position_embeddings":1048576,"model_type":"qwen3",
                "num_attention_heads":64,"num_hidden_layers":5,"num_key_value_heads":64,"rms_norm_eps":1e-5,
                "rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"sliding_window":2048,
                "use_sliding_window":true,"vocab_size":154880}})
    }

    #[test]
    fn flash_head_capacity_uses_real_dspark_config_without_dflash_geometry() {
        let config = flash_dspark();
        assert!(config.get("dflash_config").is_none());
        assert!(draft_geometry(&config).is_err());
        for (slots, sequences, expected) in [(None,8,(20,8,64)), (None,16,(20,16,128)),
            (Some(4),16,(4,4,32)), (None,64,(64,32,256))] {
            let cap = flash_draft_capacity(&config,slots,sequences).unwrap();
            assert_eq!((cap.context_slots,cap.max_batch_sequences,cap.block_rows),expected);
            let residency = draft_resident_bytes(&config,cap.context_slots,cap.max_batch_sequences,
                188,cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
            assert!(residency.owned > residency.weights.0 && residency.weights.0 > 0 && residency.scratch > 0);
        }
        let mut specforge = config["transformer_layer_config"].clone();
        for field in ["architectures","block_size","markov_rank","markov_head_type",
            "enable_confidence_head","confidence_head_with_markov"] {
            specforge[field] = config[field].clone();
        }
        specforge["dflash_config"] = serde_json::json!({"projector_type":"dspark",
            "mask_token_id":154856,"target_layer_ids":[19,27,31,35,39,43]});
        assert!(is_dspark(&specforge));
        assert_eq!(flash_draft_capacity(&specforge,None,8).unwrap().block_rows,64);
        assert!(draft_resident_bytes(&specforge,20,8,188,cuteafd_core::GqaPlaneKvLayout::Bf16).is_ok());
        assert!(flash_draft_capacity(&config,Some(0),8).is_err());
        assert!(flash_draft_capacity(&config,None,0).is_err());
    }

    #[test]
    fn flash_dflash_head_capacity_is_independent_of_target_concurrency() {
        let config = serde_json::json!({"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":5,
            "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":154880,
            "dflash_config":{"target_layer_ids":[0,8,16,24,32],"conv_group_size":16,"selector_rank":256,"block_size":16}});
        assert_eq!(flash_draft_capacity(&config,None,8).unwrap(),GlmDraftCapacity::new(20,8,16).unwrap());
        assert_eq!(flash_draft_capacity(&config,None,16).unwrap(),GlmDraftCapacity::new(20,16,16).unwrap());
        assert_eq!(flash_draft_capacity(&config,Some(4),16).unwrap(),GlmDraftCapacity::new(4,4,16).unwrap());
        for (target,drafts,slots,expected) in [(16,8,None,(16,8,128)),(8,16,None,(8,8,128)),
            (16,8,Some(4),(4,4,64)),(8,16,Some(20),(20,16,256))] {
            let (slots,batch) = flash_serving_draft_limits(target,drafts,slots);
            let cap = flash_draft_capacity(&config,slots,batch).unwrap();
            assert_eq!((cap.context_slots,cap.max_batch_sequences,cap.block_rows),expected);
        }
    }

    #[test]
    fn full_context_dspark_inventory_scales_without_sliding_truncation() {
        let config = serde_json::json!({"architectures":["DSparkDraftModel"],
            "hidden_size":5120,"intermediate_size":10240,"num_hidden_layers":5,
            "num_attention_heads":40,"num_key_value_heads":8,"head_dim":128,
            "rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"yarn","rope_theta":10000000.0,
                "factor":32.0,"original_max_position_embeddings":8192,"beta_fast":32.0,"beta_slow":1.0},
            "vocab_size":248320,"hidden_act":"silu","layer_types":vec!["full_attention";5],
            "sliding_window":null,"block_size":7,"markov_rank":256,"markov_head_type":"vanilla",
            "enable_confidence_head":true,"confidence_head_with_markov":true,"num_target_layers":64,
            "dflash_config":{"projector_type":"dspark","mask_token_id":248077,
                "target_layer_ids":[4,16,28,40,52]}});
        use cuteafd_core::GqaPlaneKvLayout;
        for (format, plane) in [(GqaPlaneKvLayout::Bf16, 8 * 128 * 2), (GqaPlaneKvLayout::Fp8, 1056)] {
            let bytes = |capacity| block_dspark_resident_bytes(&config, 1, 1, 188,
                GlmDraftRepresentation::Bf16Only, 0, capacity, format).unwrap();
            let small = bytes(2048);
            let large = bytes(8192);
            assert_eq!(large.owned - small.owned, (8192 - 2048) * 5 * 2 * plane);
            assert_eq!(large.weights, small.weights);
            assert!(block_dspark_resident_bytes(&config, 1, 1, 188,
                GlmDraftRepresentation::Bf16Only, 0, 0, format).is_err());
            assert!(block_dspark_resident_bytes(&config, usize::MAX, 1, 188,
                GlmDraftRepresentation::Bf16Only, 0, 8192, format).is_err());
        }
    }

    #[test]
    fn kimi_k31_dspark_inventory_uses_checkpoint_markov_rank_and_window() {
        let mut config = serde_json::json!({"architectures":["DSparkDraftModel"],
            "speculators_model_type":"dspark", "aux_hidden_state_layer_ids":[76,80,84,88,92],
            "block_size":7,"markov_rank":512,"markov_head_type":"vanilla",
            "enable_confidence_head":true,"confidence_head_with_markov":true,
            "sample_from_anchor":true,"mask_token_id":163839,"draft_vocab_size":163840,
            "sliding_window_non_causal":false,"transformer_layer_config":{
                "hidden_size":7168,"intermediate_size":14336,"num_hidden_layers":5,
                "num_attention_heads":96,"num_key_value_heads":16,"head_dim":64,
                "rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,
                "layer_types":vec!["sliding_attention";5],"sliding_window":2048,
                "rope_parameters":{"rope_type":"default","rope_theta":10000.0},
                "vocab_size":163840}});
        use cuteafd_core::GqaPlaneKvLayout;
        let cfg = crate::formats::block_dspark::BlockDsparkConfig::from_json(&config).unwrap();
        assert_eq!(cfg.taps, [75,79,83,87,91]);
        let bytes = |config: &serde_json::Value, slots| block_dspark_paged_resident_bytes(
            config, slots, 1, 188, GlmDraftRepresentation::Bf16Only, 0,
            crate::formats::block_dspark::DraftStorage::Ring { window: 2048 }, 1_393_792, GqaPlaneKvLayout::Bf16).unwrap();
        let rank512 = bytes(&config, 1);
        assert_eq!(bytes(&config, 2).owned - rank512.owned, 40 << 20);
        config["markov_rank"] = serde_json::json!(256);
        let rank256 = bytes(&config, 1);
        assert_eq!(rank512.owned - rank256.owned, 4 * 163840 * 256 + 2 * 256);
        assert_eq!(rank512.weights.0 - rank256.weights.0, 4 * 163840 * 256 + 2 * 256);
    }

    #[test]
    fn flash_draft_ready_inventory_matches_rc3_without_borrowed_head() {
        let g = geometry(true);
        let capacity = GlmDraftCapacity::new(8,8,8).unwrap();
        let layout = GlmDraftRuntimeLayout::new(g,GlmDraftRepresentation::Fp8Only,capacity,2048).unwrap();
        let (arenas,scratch) = draft_workspace_bytes(g,capacity,8,true,188,2, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
        let old_attention = 8 * 8 * 17 * 64 * 130 * 4;
        let new_attention = cuteafd_loader_placement::serving_capacity::draft_attention_workspace_bytes(8, 8, 2,
            2056, 128, 188).unwrap();
        assert_eq!(layout.weights.resident_bytes().unwrap() + arenas,
            1_835_700_096 - old_attention);
        // The shared fc arena adds 128 rows * (20480 / 256) K tiles * 4 B.
        assert_eq!(scratch,30_491_648 + 128 * 80 * 4 + new_attention);
        let mut invalid = g; invalid.conv_group = 0;
        assert!(draft_workspace_bytes(invalid,capacity,8,true,188,2, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
    }

    #[test]
    fn compact_rings_change_only_owned_bytes_for_both_glm_geometries() {
        use cuteafd_core::GqaPlaneKvLayout;
        for flash in [false, true] {
            let g = geometry(flash);
            let capacity = GlmDraftCapacity::new(20, 16, 8).unwrap();
            for weights in [false, true] {
                for sms in [170, 188] {
                    let (bf16, bf16_scratch) = draft_workspace_bytes(g, capacity, 8, weights,
                        sms, 2, GqaPlaneKvLayout::Bf16).unwrap();
                    let (fp8, fp8_scratch) = draft_workspace_bytes(g, capacity, 8, weights,
                        sms, 2, GqaPlaneKvLayout::Fp8).unwrap();
                    assert_eq!(bf16 - fp8, 2 * g.layers * 20 * 2048 * (2048 - 1056));
                    let (i8, i8_scratch) = draft_workspace_bytes(g, capacity, 8, weights,
                        sms, 2, cuteafd_core::WindowedPlaneKvLayout::I8).unwrap();
                    // Eight d128 heads each store 128 codes, two FP16 scales and two zero points.
                    assert_eq!(bf16 - i8, 2 * g.layers * 20 * 2048 * (2048 - 1072));
                    assert_eq!(bf16_scratch, fp8_scratch);
                    assert_eq!(bf16_scratch, i8_scratch);
                }
            }
        }
    }

    #[test]
    fn checkpoint_default_preserves_bf16_and_quantization_is_explicit() {
        assert_eq!(GlmDraftRepresentation::from_fp8_option(None), GlmDraftRepresentation::Fp8Only);
        assert_eq!(GlmDraftRepresentation::from_fp8_option(Some(false)), GlmDraftRepresentation::Bf16Only);
        assert_eq!(GlmDraftRepresentation::from_fp8_option(Some(true)), GlmDraftRepresentation::Fp8Only);
    }

    #[test]
    fn actual_glm_and_flash_weights_have_one_representation_and_no_head_copy() {
        let cap = GlmDraftCapacity::new(20, 16, 8).unwrap();
        for (flash, bf16, packed, scale, staging) in [
            (false, 4_759_486_464, 2_379_743_232, 74_366_976, 452_984_832),
            (true, 2_183_135_232, 1_091_567_616, 34_111_488, 201_326_592),
        ] {
            let a = GlmDraftRuntimeLayout::new(geometry(flash), GlmDraftRepresentation::Bf16Only, cap, 2048).unwrap();
            let b = GlmDraftRuntimeLayout::new(geometry(flash), GlmDraftRepresentation::Fp8Only, cap, 2048).unwrap();
            assert_eq!((a.weights.bf16_values, a.weights.fp8_values, a.weights.fp8_scales), (bf16, 0, 0));
            assert_eq!((b.weights.bf16_values, b.weights.fp8_values, b.weights.fp8_scales), (0, packed, scale));
            assert_eq!(a.weights.max_load_staging, 0);
            assert_eq!(b.weights.max_load_staging, staging);
            assert_eq!(a.weights.bf16_codebooks, 158_597_120);
            assert_eq!(a.weights.bf16_codebooks, b.weights.bf16_codebooks);
            assert!(a.fp8_scratch.is_none());
            assert!(b.fp8_scratch.as_ref().unwrap().shapes.iter().all(|s| s.n != 154880));
            assert_eq!(b.weights.loading_peak_bytes().unwrap(), b.weights.resident_bytes().unwrap() + staging);
        }
    }

    #[test]
    fn context_slots_and_draft_batch_are_independent_and_wide_updates_are_covered() {
        let cap = GlmDraftCapacity::new(20, 16, 8).unwrap();
        assert_eq!((cap.context_slots, cap.max_batch_sequences, cap.block_rows), (20, 16, 128));
        let l = GlmDraftRuntimeLayout::new(geometry(true), GlmDraftRepresentation::Fp8Only, cap, 2048).unwrap();
        let scratch = l.fp8_scratch.unwrap();
        assert_eq!(scratch.rows, 2048);
        assert!(scratch.shapes.contains(&GlmDraftLinearShape { k: 4096, n: 2048 }));
        let cap = GlmDraftCapacity::new(300, 300, 8).unwrap();
        let l = GlmDraftRuntimeLayout::new(geometry(true), GlmDraftRepresentation::Fp8Only, cap, 2048).unwrap();
        assert_eq!(l.fp8_scratch.unwrap().rows, 2400);
    }

    #[test]
    fn invalid_capacity_and_overflow_are_named_results() {
        assert!(GlmDraftCapacity::new(0, 16, 8).is_err());
        assert!(GlmDraftCapacity::new(16, 20, 8).is_err());
        assert!(GlmDraftCapacity::new(20, 16, 1).is_err());
        assert!(GlmDraftCapacity::new(1_048_577, 16, 8).is_err());
        let mut g = geometry(false);
        g.layers = u64::MAX;
        assert_eq!(GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Bf16Only,
            GlmDraftCapacity::new(20, 16, 8).unwrap(), 2048).unwrap_err(), GlmDraftStorageError::Overflow);
    }

    #[test]
    fn fp8_scratch_admits_split_row_maxima_before_packed_activations() {
        // n=65536 removes projection split-K, isolating the scale/packing arenas.
        let bytes = draft_fp8_scratch_bytes(8, 4096, 65536, 188, 0);
        assert_eq!(bytes, 512 + 16 * 64 * 4 + 4096 * 64 * 2);
        let wide = draft_fp8_scratch_bytes(128, 4096, 65536, 188, 1);
        assert_eq!(wide, 1024 + 16 * 128 * 4 + 4096 * 128 * 2);
        assert_eq!(draft_fp8_scratch_bytes(128, 4096, 65536, 188, 2),
            wide + 32 * 128 * 4);
    }

    #[test]
    fn unsupported_fp8_shapes_do_not_change_bf16_storage() {
        let mut g = geometry(true);
        g.hidden = 4112; // BF16 cuBLAS can read this; FP8 K must align to 128.
        let cap = GlmDraftCapacity::new(20, 16, 8).unwrap();
        assert!(GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Bf16Only, cap, 2048).is_ok());
        assert!(matches!(GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Fp8Only, cap, 2048),
            Err(GlmDraftStorageError::Unsupported(_))));
    }

    #[test]
    fn nvfp4_w4a16_config_auto_selection_and_fail_closed_guards() {
        assert_eq!(GlmDraftRepresentation::from_config(&serde_json::json!({})).unwrap(), None);
        assert_eq!(
            GlmDraftRepresentation::from_config(&serde_json::json!({"quantization_config": null})).unwrap(),
            None
        );
        let valid = serde_json::json!({
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": ["candidate_selector*", "*attention_conv*", "*mlp_conv*"]
            }
        });
        assert_eq!(
            GlmDraftRepresentation::from_config(&valid).unwrap(),
            Some(GlmDraftRepresentation::Nvfp4W4a16)
        );
        assert_eq!(
            GlmDraftRepresentation::resolve_from_config(&valid, None).unwrap(),
            GlmDraftRepresentation::Nvfp4W4a16
        );
        assert_eq!(GlmDraftRepresentation::Nvfp4W4a16.name(), "NVFP4");
        // Native NVFP4 checkpoints reject explicit FP8/BF16 overrides.
        assert!(GlmDraftRepresentation::resolve_from_config(&valid, Some(true)).is_err());
        assert!(GlmDraftRepresentation::resolve_from_config(&valid, Some(false)).is_err());
        // Plain BF16 checkpoints keep existing `from_fp8_option` behavior.
        assert_eq!(
            GlmDraftRepresentation::resolve_from_config(&serde_json::json!({}), None).unwrap(),
            GlmDraftRepresentation::Fp8Only
        );
        assert_eq!(
            GlmDraftRepresentation::resolve_from_config(&serde_json::json!({}), Some(false)).unwrap(),
            GlmDraftRepresentation::Bf16Only
        );
        // Malformed / unsupported quantization_config fails closed.
        for bad in [
            serde_json::json!({"quantization_config": "modelopt"}),
            serde_json::json!({"quantization_config": {"quant_method": "fp8", "quant_algo": "W4A16_NVFP4", "group_size": 16}}),
            serde_json::json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 32}}),
            serde_json::json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}}),
        ] {
            assert!(GlmDraftRepresentation::from_config(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn nvfp4_w4a16_runtime_layout_exact_muse_glimmer_bytes_and_shared_roles_unchanged() {
        // Muse-Glimmer-1.5-30B-NVFP4-assistant exact geometry.
        let g = GlmDraftGeometry {
            hidden: 6656,
            intermediate: 19968,
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            taps: 5,
            vocab: 202048,
            conv_group: 16,
            selector_rank: 256,
        };
        let cap = GlmDraftCapacity::new(20, 16, 16).unwrap();
        let layout = GlmDraftRuntimeLayout::new(g, GlmDraftRepresentation::Nvfp4W4a16, cap, 2048).unwrap();
        assert_eq!(
            layout.weights.nvfp4_values + layout.weights.nvfp4_scales + layout.weights.nvfp4_scale2,
            1_437_701_376
        );
        assert_eq!(layout.weights.bf16_values, 224_919_552);
        assert_eq!(layout.weights.bf16_auxiliary + layout.weights.bf16_codebooks, 207_591_936);
        assert_eq!(layout.weights.resident_bytes().unwrap(), 1_870_212_864);
        assert_eq!(layout.weights.max_load_staging, 0);
        assert_eq!(layout.weights.fp8_values, 0);
        assert_eq!(layout.weights.fp8_scales, 0);
        assert!(layout.fp8_scratch.is_none());

        // Representation-specific GQA storage recipe preserves BF16/FP8 conv+selector while keeping
        // Nvfp4W4a16 conv/selector BF16 — and leaves global `draft_weight_role` 100% untouched.
        assert_eq!(gqa_matrix_storage(GlmDraftRepresentation::Bf16Only, GqaMatrixKind::Body), GqaMatrixStorage::Bf16);
        assert_eq!(gqa_matrix_storage(GlmDraftRepresentation::Bf16Only, GqaMatrixKind::ConvOrSelector), GqaMatrixStorage::Bf16);
        assert_eq!(gqa_matrix_storage(GlmDraftRepresentation::Fp8Only, GqaMatrixKind::Body), GqaMatrixStorage::Fp8);
        assert_eq!(gqa_matrix_storage(GlmDraftRepresentation::Fp8Only, GqaMatrixKind::ConvOrSelector), GqaMatrixStorage::Fp8);
        assert_eq!(gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, GqaMatrixKind::Body), GqaMatrixStorage::Nvfp4W4a16);
        assert_eq!(gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, GqaMatrixKind::ConvOrSelector), GqaMatrixStorage::Bf16);
        assert_eq!(draft_weight_role("candidate_selector.hidden_projection.weight"), Some(DraftWeightRole::BodyLinear));
        assert_eq!(draft_weight_role("layers.0.attention_conv.kernel_projection.weight"), Some(DraftWeightRole::BodyLinear));
        assert_eq!(draft_weight_role("layers.0.mlp_conv.kernel_projection.weight"), Some(DraftWeightRole::BodyLinear));

        // dSpark fails closed on Nvfp4W4a16.
        assert!(draft_resident_bytes_with_mode(
            &flash_dspark(), 20, 8, 188, GlmDraftRepresentation::Nvfp4W4a16, 0,
            cuteafd_core::GqaPlaneKvLayout::Bf16
        ).is_err());

        // Small head_dim=64 geometry (2 query heads -> o_proj K=128): each 128 B Q/K norm
        // floors to 256 B (+256 B/layer over the unfloored aggregate).
        let small = GlmDraftGeometry {
            hidden: 128,
            intermediate: 128,
            layers: 3,
            heads: 2,
            kv_heads: 1,
            head_dim: 64,
            taps: 1,
            vocab: 16,
            conv_group: 16,
            selector_rank: 256,
        };
        let small_cap = GlmDraftCapacity::new(4, 2, 8).unwrap();
        let small_nvfp4 = GlmDraftRuntimeLayout::new(small, GlmDraftRepresentation::Nvfp4W4a16, small_cap, 2048).unwrap();
        let unfloored_aux = 2 * (2 * small.hidden + small.layers * (10 * small.hidden + 2 * small.head_dim));
        assert_eq!(small_nvfp4.weights.bf16_auxiliary, unfloored_aux + 256 * small.layers);
    }
}
