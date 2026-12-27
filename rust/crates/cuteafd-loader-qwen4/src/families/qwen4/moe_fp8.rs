//! Header-only inventories of the Qwen4-35B-A3B publications: the official FP8 release
//! and the MC EXL3 quants (K4 routed experts beside a BF16 original core or a K8/K6
//! compact trellis core; #610). The native program registry and placement solver admit
//! serving separately.
use super::config::{Qwen4Architecture, Qwen4Attention, Qwen4Config};
use super::NgramHasher;
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CoreView, plan::checkpoint::ModuleNumerics};
use cuteafd_core::DType;
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InventoryError {
    #[error("reading checkpoint headers: {0:#}")]
    Read(#[from] anyhow::Error),
    #[error("expected {expected} physical tensor headers, found {actual}")]
    Count { expected: usize, actual: usize },
    #[error("unsupported Qwen4-35B-A3B-FP8 configuration: {0}")]
    Config(String),
    #[error("missing checkpoint header: {0}")]
    Missing(String),
    #[error("{name}: expected {dtype:?} {shape:?}, found {actual_dtype:?} {actual_shape:?}")]
    Header { name: String, dtype: DType, shape: Vec<usize>, actual_dtype: DType, actual_shape: Vec<usize> },
    #[error("{name}: expected {expected} payload bytes, found {actual}")]
    Extent { name: String, expected: u64, actual: u64 },
    #[error("unclassified checkpoint tensor {0}")]
    Unexpected(String),
}

const PLE_VOCAB_BASE: u64 = 10_000_000;
/// The pinned vendor config class defaults seed to 1234 when omitted on disk.
const PLE_SEED: u64 = 1234;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct SourceBytes {
    /// Source bytes exclude routed experts and the PLE table/scalar.
    pub target: u64,
    pub target_experts: u64,
    pub ple_table_and_scale: u64,
    /// Source bytes exclude MTP routed experts and the borrowed target head.
    pub mtp: u64,
    pub mtp_experts: u64,
    pub vision: u64,
}

/// The routed-expert storage a Qwen4-35B-A3B `config.json` declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Publication {
    /// The official release: per-expert E4M3 with FP32 128x128 scales (`qwen4moe:fp8`).
    Fp8,
    /// An MCQ MC checkpoint (`quant_method: exl3`): EXL3 routed experts beside a BF16
    /// original core (`cuteafd-mc.json` selects the core view).
    Exl3,
    /// A native FITQ 2.0 checkpoint (`quant_method: fitq`, `fitq_manifest.json`,
    /// `tile_order: input_major`, single quantized `fq6` core, `rot_in = rot_out = 128`,
    /// no MC views; #930).
    Fitq2,
}

#[derive(Debug)]
pub struct Qwen4MoeFp8 {
    pub geometry: Qwen4Config,
    /// Applies to gate, up and down projections of both target and MTP experts.
    pub routed_numerics: ModuleNumerics,
    pub source_bytes: SourceBytes,
    pub ple_table_rows: usize,
    /// Header-validated stored rows, excluding the layer-owned BF16 scale.
    pub ple_table_bytes: u64,
}

/// The current MoE executor only maps PLE. Keep the file payload visible in
/// reports without enabling anonymous preload or counting it as resident RAM.
fn mapped_ple_placement(bytes: u64) -> cuteafd_loader_io::formats::mapped_preload::MappedPlacement {
    let mut placement = cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve(1, 0, 0, 0, 0)
        .admit_tables(bytes);
    placement.reason = "Qwen4 MoE PLE is mapped".into();
    placement
}

impl Qwen4MoeFp8 {
    pub fn mapped_placement(&self) -> cuteafd_loader_io::formats::mapped_preload::MappedPlacement {
        // This publication's checked inventory has exactly one logical table.
        mapped_ple_placement(self.ple_table_bytes)
    }

    /// The checkpoint-only report uses the same strict PLE header contract as
    /// admission, even when the other (non-PLE) headers have not been opened.
    pub fn mapped_ple_headers(checkpoint: &Checkpoint, cfg: &Qwen4Config)
        -> Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement, InventoryError> {
        let mut headers = Headers { checkpoint, consumed: BTreeSet::new(), excluded: None, routed: Publication::Fp8, core: &EMPTY_CORE };
        let (_, payload, _) = headers.ple_table(cfg)?;
        Ok(mapped_ple_placement(payload))
    }

    pub fn inspect(snapshot: &std::path::Path) -> Result<Self, InventoryError> {
        Self::from_checkpoint(&Checkpoint::open_complete_headers(snapshot)?)
    }

    /// The configuration alone (target, MTP, PLE, vision geometry and a supported
    /// [`Publication`]), without reading any tensor header.
    pub fn configuration(config: &serde_json::Value) -> Result<Qwen4Config, InventoryError> {
        let cfg = Self::geometry(config)?;
        Self::publication(config)?;
        Ok(cfg)
    }

    /// Target, MTP, PLE and vision geometry shared by every Qwen4-35B-A3B publication.
    pub fn geometry(config: &serde_json::Value) -> Result<Qwen4Config, InventoryError> {
        use InventoryError::Config;
        let cfg = Qwen4Config::from_moe_hf(config).map_err(|e| Config(e.to_string()))?;
        let text = config.get("text_config").filter(|value| value.is_object()).unwrap_or(config);
        let vision = &config["vision_config"];
        let quant = &config["quantization_config"];
        for scope in [config, text, quant] {
            if let Some(required) = scope.get("required_features") {
                if required.as_array().is_none_or(|items| !items.is_empty()) {
                    return Err(Config(format!("unrecognized required_features {required}")));
                }
            }
        }
        if cfg.architecture != Qwen4Architecture::Moe
            || cfg.layers != 40
            || cfg.hidden != 2048
            || (cfg.experts, cfg.topk, cfg.moe_intermediate, cfg.shared_intermediate) != (256, 8, 512, 512)
            || (cfg.hc_count, cfg.hc_lowrank, cfg.vocab_size, cfg.mtp_layers) != (4, 256, 248320, 1)
            || cfg.rms_norm_eps != 1e-6
            || cfg.eos != 248044
            || text["max_position_embeddings"] != 1048576
            || text["mtp"]["layer_types"] != serde_json::json!(["full_attention"])
            || text["mtp"]["num_hidden_layers"] != cfg.mtp_layers
            || text["mtp"]["hybrid"] != true
            || text["mtp"]["rope_theta"] != 10000000
            || !text["mtp"]["mtp_use_hidden_state_from_layer"].is_null()
            || text["mamba_ssm_dtype"] != "float32"
            || text["dtype"] != "bfloat16"
            || text["hidden_act"] != "silu"
            || text["output_gate_type"] != "sigmoid"
            || text["attention_bias"] != false
            || text["full_attention_interval"] != 4
            || text["mtp_use_dedicated_embeddings"] != false
            || text["tie_word_embeddings"] != false
        {
            return Err(Config("target, MTP or gated MoE geometry".into()));
        }
        if (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rope_dim) != (16, 2, 256, 64)
            || cfg.rope_theta != 1e7
            || (cfg.index_heads, cfg.index_head_dim, cfg.index_block, cfg.index_budget) != (4, 128, 4, 2048)
            || text["indexer_kv_heads"] != 1
            || text["linear_value_head_dim"] != 128
            || text["rope_parameters"]["mrope_section"] != serde_json::json!([11, 11, 10])
            || text["rope_parameters"]["mrope_interleaved"] != true
            || text["rope_parameters"]["partial_rotary_factor"] != 0.25
            || (cfg.gdn_key_heads, cfg.gdn_value_heads, cfg.gdn_head_dim, cfg.conv_kernel) != (16, 32, 128, 4)
            || cfg.attention.iter().enumerate().any(|(i, a)| (*a == Qwen4Attention::Full) != (i % 4 == 3))
        {
            return Err(Config("GDN, QSA or RoPE geometry".into()));
        }
        if cfg.ple_layers != [1]
            || text["ple_layer_ids"] != serde_json::json!([2])
            || (cfg.ple_dim, cfg.ngram_size, cfg.heads_per_ngram, cfg.ple_conv) != (2048, 3, 8, 4)
            || text["ngram_vocab_size_base"] != PLE_VOCAB_BASE
            || text.get("seed").is_some_and(|seed| seed != PLE_SEED)
            || text["split_ngram_parts"] != 128
            || text["make_ngram_vocab_size_divisible_by"] != 512
        {
            return Err(Config("PLE geometry".into()));
        }
        if vision["model_type"] != "qwen4_moe_vision"
            || vision["in_channels"] != 3
            || vision["hidden_act"] != "gelu_pytorch_tanh"
            || vision["deepstack_visual_indexes"] != serde_json::json!([])
            || vision["depth"] != 27
            || vision["hidden_size"] != 1152
            || vision["out_hidden_size"] != cfg.hidden
            || vision["intermediate_size"] != 4304
            || vision["num_heads"] != 16
            || vision["patch_size"] != 16
            || vision["temporal_patch_size"] != 2
            || vision["spatial_merge_size"] != 2
            || vision["num_position_embeddings"] != 2304
        {
            return Err(Config("bundled vision tower geometry".into()));
        }
        Ok(cfg)
    }

    /// The routed-expert storage `quantization_config` declares: the official dynamic block
    /// FP8 release, or an MC EXL3 checkpoint (MCG or MUL1 codebook).
    pub fn publication(config: &serde_json::Value) -> Result<Publication, InventoryError> {
        let quant = &config["quantization_config"];
        match quant["quant_method"].as_str() {
            Some("fp8") => {
                if quant["activation_scheme"] != "dynamic"
                    || quant["weight_block_size"] != serde_json::json!([128, 128])
                    || quant["act_per_tensor"] != false
                    || quant["weight_per_tensor"] != false
                    || quant["modules_to_convert"] != serde_json::json!(["ple.ple_embedding.ngram_embedding"])
                {
                    return Err(InventoryError::Config(
                        "expected dynamic block FP8 [128,128] and per-tensor PLE embedding".into()));
                }
                Ok(Publication::Fp8)
            }
            Some("exl3") => Self::mc_codebook(config).map(|_| Publication::Exl3),
            Some("fitq") => {
                cuteafd_loader_io::formats::fitq2::check_config(config)
                    .map_err(|e| InventoryError::Config(format!("{e:#}")))?;
                Ok(Publication::Fitq2)
            }
            other => Err(InventoryError::Config(format!(
                "quant_method {other:?}: expected the official dynamic block FP8 publication, an MC EXL3 \
                 checkpoint (quant_method exl3), or a native FITQ 2.0 checkpoint (quant_method fitq)"))),
        }
    }

    /// The EXL3 codebook an MC checkpoint's `quantization_config` declares (`codebook`:
    /// mcg or mul1, defaulting to MCG). Routed experts and the compact trellis core
    /// share it.
    pub fn mc_codebook(config: &serde_json::Value) -> Result<Exl3Codebook, InventoryError> {
        let Some(declared) = config["quantization_config"].get("codebook") else { return Ok(Exl3Codebook::Mcg) };
        declared.as_str().and_then(Exl3Codebook::from_marker).filter(|book| !book.is_fitq())
            .ok_or_else(|| InventoryError::Config(format!("unsupported MC EXL3 codebook {declared}")))
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self, InventoryError> {
        use InventoryError::Config;
        let cfg = Self::geometry(&checkpoint.config)?;
        if Self::publication(&checkpoint.config)? != Publication::Fp8 {
            return Err(Config("an MC EXL3 checkpoint is not the official FP8 publication (Qwen4MoeMc reads it)".into()));
        }
        let quant = &checkpoint.config["quantization_config"];
        // Every recognized name is consumed once. This also rejects additional storage on
        // a projection (e.g. an alternate scale), including entries on missing shards.
        let exclusions = quant["modules_to_not_convert"]
            .as_array()
            .ok_or_else(|| Config("missing modules_to_not_convert".into()))?;
        let mut excluded = BTreeSet::new();
        for module in exclusions {
            let module = module.as_str().ok_or_else(|| Config("non-string modules_to_not_convert entry".into()))?;
            excluded.insert(module);
        }
        let mut headers = Headers { checkpoint, consumed: BTreeSet::new(), excluded: Some(excluded), routed: Publication::Fp8, core: &EMPTY_CORE };
        let (bytes, ple_table_rows, ple_table_bytes) = headers.publication(&cfg)?;
        const PUBLICATION_TENSORS: usize = 64_361;
        if checkpoint.tensors.len() != PUBLICATION_TENSORS {
            return Err(InventoryError::Count { expected: PUBLICATION_TENSORS, actual: checkpoint.tensors.len() });
        }
        if let Some(module) = headers.excluded.as_ref().and_then(|excluded| excluded.first()) {
            return Err(Config(format!("modules_to_not_convert names an unexpected module {module}")));
        }
        Ok(Self { geometry: cfg, routed_numerics: ModuleNumerics::W8A8, source_bytes: bytes, ple_table_rows, ple_table_bytes })
    }
}

/// Header-only inventory of one MC EXL3 core view of a Qwen4-35B-A3B MCQ quant (#610):
/// the BF16 original core and every non-expert tensor exactly as the official publication
/// stores them (the PLE table as 128 unscaled E4M3 shards with one BF16 scale, the only
/// layout `qwen4moe_ple_fp8` reads), plus K4 EXL3 routed experts per expert and projection
/// (`model.language_model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.*`). A compact
/// view (`k8-compact`, `k6-compact`) stores the whole core keep-list
/// ([`super::core::compact_core_shape`]) as trellis at the view's width in the routed
/// codebook instead of BF16. `fp8-compact` reads the original view's BF16 keep-list, which
/// the engine converts at load to block FP8 ([`super::core::fp8_projections`], #613). The
/// routed trellis storage itself is validated by the expert catalog. The native MTP layer's
/// own routed experts (`mtp.layers.0.mlp.experts.*`) take the same per-expert EXL3 check and
/// run whole on RTX rank 0 from the target's package (#615).
#[derive(Debug)]
pub struct Qwen4MoeMc {
    pub geometry: Qwen4Config,
    pub codebook: Exl3Codebook,
    pub core_view: CoreView,
    /// The compact view's trellis core by stem (empty at the original and fp8-compact views).
    pub core: BTreeMap<String, CoreProjection>,
    /// The fp8-compact view's converted keep-list, stem to `[out, in]` (empty otherwise).
    pub fp8_core: BTreeMap<String, [usize; 2]>,
    pub source_bytes: SourceBytes,
    pub ple_table_rows: usize,
    /// Header-validated stored rows, excluding the layer-owned BF16 scale.
    pub ple_table_bytes: u64,
}

impl Qwen4MoeMc {
    pub fn mapped_placement(&self) -> cuteafd_loader_io::formats::mapped_preload::MappedPlacement {
        mapped_ple_placement(self.ple_table_bytes)
    }

    /// The selected view's indexed headers: at a compact view, the whole keep-list as one
    /// trellis module per projection (the view's width, the routed codebook) and every other
    /// core tensor BF16, exactly as at the original view.
    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self, InventoryError> {
        use InventoryError::Config;
        let cfg = Qwen4MoeFp8::geometry(&checkpoint.config)?;
        if Qwen4MoeFp8::publication(&checkpoint.config)? != Publication::Exl3 {
            return Err(Config("expected an MC EXL3 checkpoint (quant_method exl3)".into()));
        }
        let codebook = Qwen4MoeFp8::mc_codebook(&checkpoint.config)?;
        let core_view = checkpoint.core_view();
        let (mut core, fp8_core) = match core_view {
            CoreView::Original => (BTreeMap::new(), BTreeMap::new()),
            CoreView::K8Compact | CoreView::K6Compact => (super::core::compact_projections(&cfg, checkpoint, codebook)
                .map_err(|e| Config(format!("{e:#}")))?, BTreeMap::new()),
            // The original BF16 keep-list, converted at load (its headers check as BF16 below).
            CoreView::Fp8Compact => (BTreeMap::new(), super::core::fp8_projections(&cfg, checkpoint)
                .map_err(|e| Config(format!("{e:#}")))?),
        };
        // This inventory validates the entire publication, including the drafter.
        // Only active draft weights enter the serving plan.
        core.extend(super::core::compact_mtp_projections(&cfg, checkpoint, &core)
            .map_err(|e| Config(format!("{e:#}")))?);
        let mut headers = Headers { checkpoint, consumed: BTreeSet::new(), excluded: None, routed: Publication::Exl3,
            core: &core };
        let (bytes, ple_table_rows, ple_table_bytes) = headers.publication(&cfg)?;
        Ok(Self { geometry: cfg, codebook, core_view, core, fp8_core, source_bytes: bytes, ple_table_rows,
            ple_table_bytes })
    }
}

static EMPTY_CORE: BTreeMap<String, CoreProjection> = BTreeMap::new();

struct Headers<'a> {
    checkpoint: &'a Checkpoint,
    consumed: BTreeSet<&'a str>,
    /// The FP8 release's `modules_to_not_convert`: every BF16 matrix must be listed once.
    /// MC checkpoints carry no such list.
    excluded: Option<BTreeSet<&'a str>>,
    routed: Publication,
    /// A compact MC view's trellis core: these keep-list matrices are not BF16.
    core: &'a BTreeMap<String, CoreProjection>,
}

impl Headers<'_> {
    /// Every tensor of the publication: core, MTP, PLE, vision and routed experts, each
    /// consumed exactly once. Returns the source bytes, PLE table rows and table bytes.
    fn publication(&mut self, cfg: &Qwen4Config) -> Result<(SourceBytes, usize, u64), InventoryError> {
        let checkpoint = self.checkpoint;
        for tensor in &checkpoint.tensors {
            if !checkpoint.weight_map.is_empty() && checkpoint.weight_map.get(&tensor.meta.name) != Some(&tensor.shard)
            {
                return Err(InventoryError::Unexpected(tensor.meta.name.clone()));
            }
        }
        let mut bytes = SourceBytes::default();
        let h = cfg.hidden;
        let hc = cfg.hc_width();
        for name in ["lm_head.weight", "model.language_model.embed_tokens.weight"] {
            bytes.target += self.check(name, DType::Bf16, &[cfg.vocab_size, h])?;
        }
        for (root, count, core, experts) in [
            ("model.language_model", cfg.layers, &mut bytes.target, &mut bytes.target_experts),
            ("mtp", cfg.mtp_layers, &mut bytes.mtp, &mut bytes.mtp_experts),
        ] {
            *core += self.mixer(&format!("{root}.hyper_connection_mixer"), cfg, false)?;
            for layer in 0..count {
                let stem = format!("{root}.layers.{layer}");
                let full = root == "mtp" || cfg.attention[layer] == Qwen4Attention::Full;
                *core += self.layer(&stem, cfg, full)?;
                *experts += self.experts(&stem, cfg, root == "mtp")?;
            }
        }
        bytes.mtp += self.bf16(
            "mtp",
            &[
                ("fc_embedding.weight", &[h, h]),
                ("fc_hidden.weight", &[h, h]),
                ("pre_fc_norm_embedding.weight", &[h]),
                ("pre_fc_norm_hidden.weight", &[hc]),
            ],
        )?;
        let ple = format!("model.language_model.layers.{}.ple", cfg.ple_layers[0]);
        bytes.target += self.bf16(
            &ple,
            &[
                ("conv1d.weight", &[hc, 1, cfg.ple_conv]),
                ("key_proj.weight", &[hc, h]),
                ("norm_key.weight", &[hc]),
                ("norm_query.weight", &[hc]),
                ("norm_conv.weight", &[hc]),
                ("value_proj.weight", &[h, h]),
            ],
        )?;
        let emb = format!("{ple}.ple_embedding");
        for (name, size) in [
            ("layer_multipliers", cfg.ngram_size),
            ("ngram_heads_offsets", cfg.ple_rows()),
            ("ngram_heads_vocab_sizes", cfg.ple_rows()),
        ] {
            bytes.target += self.check(&format!("{emb}.{name}"), DType::I64, &[size])?;
        }
        let (ple_table_rows, ple_table_bytes, ple_scale_bytes) = self.ple_table(cfg)?;
        bytes.ple_table_and_scale = ple_table_bytes + ple_scale_bytes;
        bytes.vision = self.vision(h)?;
        let names = checkpoint.weight_map.keys().chain(checkpoint.tensors.iter().map(|t| &t.meta.name));
        for name in names {
            if !self.consumed.contains(name.as_str()) {
                return Err(InventoryError::Unexpected(name.clone()));
            }
        }
        Ok((bytes, ple_table_rows, ple_table_bytes))
    }

    /// Check the one logical PLE table, including padding and its exact scalar
    /// geometry. Reject extra/duplicate operands instead of introducing a
    /// second logical table in the generic shard/suffix census.
    fn ple_table(&mut self, cfg: &Qwen4Config) -> Result<(usize, u64, u64), InventoryError> {
        if cfg.ple_layers != [1] {
            return Err(InventoryError::Config("expected one PLE table on layer 1".into()));
        }
        let logical_rows = NgramHasher::from_config(
            cfg.vocab_size, PLE_VOCAB_BASE, cfg.ngram_size, cfg.heads_per_ngram, 0, PLE_SEED, cfg.eos,
        ).rows();
        let rows = (logical_rows as usize).next_multiple_of(512);
        let width = cfg.ple_dim / cfg.ple_rows();
        let table = format!("model.language_model.layers.{}.ple.ple_embedding.ngram_embedding", cfg.ple_layers[0]);
        let mut expected = BTreeSet::new();
        let mut payload = 0u64;
        for shard in 0..128 {
            let name = format!("{table}.shard_{shard}.weight");
            payload += self.check(&name, DType::F8E4M3, &[rows / 128, width])?;
            expected.insert(name);
        }
        let name = format!("{table}.weight_scale");
        let scale = self.check(&name, DType::Bf16, &[1])?;
        expected.insert(name);
        let extent = (rows as u64).checked_mul(width as u64)
            .ok_or_else(|| InventoryError::Config("PLE payload extent overflow".into()))?;
        if payload != extent {
            return Err(InventoryError::Extent { name: table, expected: extent, actual: payload });
        }
        let ple_operand = |name: &str| name.contains(".ple.ple_embedding.ngram_embedding.");
        let mut seen = BTreeSet::new();
        for tensor in &self.checkpoint.tensors {
            let name = &tensor.meta.name;
            if ple_operand(name) && (!expected.contains(name) || !seen.insert(name)
                || (!self.checkpoint.weight_map.is_empty()
                    && self.checkpoint.weight_map.get(name) != Some(&tensor.shard))) {
                return Err(InventoryError::Unexpected(name.clone()));
            }
        }
        for name in self.checkpoint.weight_map.keys().filter(|name| ple_operand(name)) {
            if !expected.contains(name) {
                return Err(InventoryError::Unexpected(name.clone()));
            }
        }
        Ok((rows, payload, scale))
    }

    fn check(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<u64, InventoryError> {
        if let Some(projection) = name.strip_suffix(".weight").and_then(|stem| self.core.get(stem))
            .filter(|projection| dtype == DType::Bf16 && projection.shape[..] == *shape) {
            return Ok(self.trellis_core(projection));
        }
        let t = self.checkpoint.header(name).ok_or_else(|| InventoryError::Missing(name.to_owned()))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(InventoryError::Header {
                name: name.into(),
                dtype,
                shape: shape.into(),
                actual_dtype: t.dtype.clone(),
                actual_shape: t.shape.clone(),
            });
        }
        let width = cuteafd_loader_io::tensors::dtype_byte_width(&dtype).map_err(|e| InventoryError::Config(e.to_string()))?;
        // All expected extents come from the validated, bounded publication geometry.
        let expected = (shape.iter().product::<usize>() * width) as u64;
        if t.byte_length != expected {
            return Err(InventoryError::Extent { name: name.into(), expected, actual: t.byte_length });
        }
        if let Some(excluded) = self.excluded.as_mut().filter(|_| dtype == DType::Bf16 && shape.len() >= 2) {
            let module = name.strip_suffix(".weight").unwrap_or(name);
            if !excluded.remove(module) {
                return Err(InventoryError::Config(format!(
                    "BF16 module {module} missing from modules_to_not_convert"
                )));
            }
        }
        self.consumed.insert(&t.name);
        Ok(t.byte_length)
    }

    /// Consume one compact-view keep-list projection's EXL3 headers (validated by
    /// [`super::core::compact_projections`]); stray companions stay unconsumed and fail.
    fn trellis_core(&mut self, projection: &CoreProjection) -> u64 {
        for suffix in cuteafd_loader_io::formats::exl3_storage::EXL3_SUFFIXES {
            if let Some(t) = self.checkpoint.header(&format!("{}.{suffix}", projection.stem)) {
                self.consumed.insert(&t.name);
            }
        }
        projection.source_bytes
    }

    fn bf16(&mut self, root: &str, tensors: &[(&str, &[usize])]) -> Result<u64, InventoryError> {
        tensors
            .iter()
            .try_fold(0, |sum, (name, shape)| Ok(sum + self.check(&format!("{root}.{name}"), DType::Bf16, shape)?))
    }

    fn mixer(&mut self, root: &str, cfg: &Qwen4Config, inject: bool) -> Result<u64, InventoryError> {
        let w = cfg.hc_width();
        let mut bytes = self.bf16(
            root,
            &[
                ("hc_norm.weight", &[w]),
                ("input_mix_weight_down.weight", &[cfg.hc_lowrank, w]),
                ("input_mix_weight_up.weight", &[w, cfg.hc_lowrank]),
            ],
        )?;
        if inject {
            bytes += self.bf16(root, &[("block_inject_weight.weight", &[cfg.hc_count, w])])?;
        }
        Ok(bytes)
    }

    fn layer(&mut self, root: &str, cfg: &Qwen4Config, full: bool) -> Result<u64, InventoryError> {
        let h = cfg.hidden;
        let i = cfg.shared_intermediate;
        let mut bytes = self.bf16(
            root,
            &[
                ("mlp.gate.weight", &[cfg.experts, h]),
                ("mlp.shared_expert.gate_proj.weight", &[i, h]),
                ("mlp.shared_expert.up_proj.weight", &[i, h]),
                ("mlp.shared_expert.down_proj.weight", &[h, i]),
                ("mlp.shared_expert_gate.weight", &[1, h]),
            ],
        )?;
        for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
            bytes += self.mixer(&format!("{root}.{site}"), cfg, true)?;
        }
        if full {
            let q = cfg.heads * cfg.head_dim;
            let kv = cfg.kv_heads * cfg.head_dim;
            bytes += self.bf16(
                &format!("{root}.self_attn"),
                &[
                    ("q_proj.weight", &[2 * q, h]),
                    ("k_proj.weight", &[kv, h]),
                    ("v_proj.weight", &[kv, h]),
                    ("o_proj.weight", &[h, q]),
                    ("q_norm.weight", &[cfg.head_dim]),
                    ("k_norm.weight", &[cfg.head_dim]),
                    ("indexer.index_qk_proj.weight", &[(cfg.index_heads + 1) * cfg.index_head_dim, h]),
                    ("indexer.k_layernorm.weight", &[cfg.index_head_dim]),
                    ("indexer.q_layernorm.weight", &[cfg.index_head_dim]),
                ],
            )?;
        } else {
            let v = cfg.gdn_value_heads;
            let c = cfg.gdn_conv_width();
            let out = cfg.gdn_value_width();
            bytes += self.bf16(
                &format!("{root}.linear_attn"),
                &[
                    ("A_log", &[v]),
                    ("dt_bias", &[v]),
                    ("conv1d.weight", &[c, 1, cfg.conv_kernel]),
                    ("in_proj_a.weight", &[v, h]),
                    ("in_proj_b.weight", &[v, h]),
                    ("in_proj_qkv.weight", &[c, h]),
                    ("in_proj_z.weight", &[out, h]),
                    ("norm.weight", &[cfg.gdn_head_dim]),
                    ("out_proj.weight", &[h, out]),
                ],
            )?;
        }
        Ok(bytes)
    }

    fn experts(&mut self, root: &str, cfg: &Qwen4Config, mtp: bool) -> Result<u64, InventoryError> {
        match self.routed {
            Publication::Fp8 => self.fp8_experts(root, cfg),
            // Original and legacy compact views retain exactly two source BF16 stacks.
            // Any partial EXL3 inventory (including a missing first trellis) must fail.
            Publication::Exl3 if mtp && self.checkpoint.header(&format!("{root}.mlp.experts.gate_up_proj")).is_some() => {
                let (h, i) = (cfg.hidden, cfg.moe_intermediate);
                self.bf16(&format!("{root}.mlp.experts"), &[
                    ("gate_up_proj", &[cfg.experts, 2 * i, h]),
                    ("down_proj", &[cfg.experts, h, i]),
                ])
            }
            Publication::Exl3 => self.exl3_experts(root, cfg),
            Publication::Fitq2 => Err(InventoryError::Config(
                "FITQ 2.0 checkpoints are inventoried via Qwen4Fitq2Catalog (fitq_manifest.json), not MC headers"
                    .into(),
            )),
        }
    }

    fn fp8_experts(&mut self, root: &str, cfg: &Qwen4Config) -> Result<u64, InventoryError> {
        // The validated publication dimensions (2048, 512) are exact multiples of the scale block.
        let (h, i) = (cfg.hidden, cfg.moe_intermediate);
        let mut bytes = 0;
        for expert in 0..cfg.experts {
            for (proj, n, k) in [("gate", i, h), ("up", i, h), ("down", h, i)] {
                let name = format!("{root}.mlp.experts.{expert}.{proj}_proj.weight");
                bytes += self.check(&name, DType::F8E4M3, &[n, k])?;
                bytes += self.check(&format!("{name}_scale_inv"), DType::F32, &[n / 128, k / 128])?;
            }
        }
        Ok(bytes)
    }

    /// Every expert's gate/up/down projection is one EXL3 module (its `.trellis` plus the
    /// codebook's companions, validated by the expert catalog); nothing else sits under the
    /// layer's routed experts.
    fn exl3_experts(&mut self, root: &str, cfg: &Qwen4Config) -> Result<u64, InventoryError> {
        let mut bytes = 0;
        for expert in 0..cfg.experts {
            for proj in ["gate", "up", "down"] {
                let stem = format!("{root}.mlp.experts.{expert}.{proj}_proj");
                let trellis = format!("{stem}.trellis");
                if self.checkpoint.header(&trellis).is_none() {
                    return Err(InventoryError::Missing(trellis));
                }
                for suffix in cuteafd_loader_io::formats::exl3_storage::EXL3_SUFFIXES {
                    if let Some(t) = self.checkpoint.header(&format!("{stem}.{suffix}")) {
                        bytes += t.byte_length;
                        self.consumed.insert(&t.name);
                    }
                }
            }
        }
        let prefix = format!("{root}.mlp.experts.");
        let checkpoint = self.checkpoint;
        if let Some(name) = checkpoint.weight_map.keys().chain(checkpoint.tensors.iter().map(|t| &t.meta.name))
            .find(|name| name.starts_with(&prefix) && !self.consumed.contains(name.as_str())) {
            return Err(InventoryError::Unexpected(name.clone()));
        }
        Ok(bytes)
    }

    fn vision(&mut self, h: usize) -> Result<u64, InventoryError> {
        vision_tensors(h).iter().try_fold(0, |sum, (name, shape)| Ok(sum + self.check(name, DType::Bf16, shape)?))
    }
}

/// Every BF16 tensor of the bundled vision tower, which projects to the text width `h`.
pub fn vision_tensors(h: usize) -> Vec<(String, Vec<usize>)> {
    let mut tensors: Vec<(String, Vec<usize>)> = [
        ("patch_embed.proj.weight", vec![1152, 3, 2, 16, 16]),
        ("patch_embed.proj.bias", vec![1152]),
        ("pos_embed.weight", vec![2304, 1152]),
        ("merger.norm.weight", vec![1152]),
        ("merger.norm.bias", vec![1152]),
        ("merger.linear_fc1.weight", vec![4608, 4608]),
        ("merger.linear_fc1.bias", vec![4608]),
        ("merger.linear_fc2.weight", vec![h, 4608]),
        ("merger.linear_fc2.bias", vec![h]),
    ].into_iter().map(|(name, shape)| (format!("model.visual.{name}"), shape)).collect();
    for block in 0..27 {
        for (module, weight) in [
            ("attn.qkv", vec![3456, 1152]),
            ("attn.proj", vec![1152, 1152]),
            ("mlp.linear_fc1", vec![4304, 1152]),
            ("mlp.linear_fc2", vec![1152, 4304]),
            ("norm1", vec![1152]),
            ("norm2", vec![1152]),
        ] {
            let root = format!("model.visual.blocks.{block}.{module}");
            tensors.push((format!("{root}.bias"), vec![weight[0]]));
            tensors.push((format!("{root}.weight"), weight));
        }
    }
    tensors
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, Result};

    #[test]
    fn official_text_geometry_is_distinct_from_flash_next() -> Result<()> {
        // The architecture, model_type and text_config keys are copied verbatim from the
        // official config.json at 96ea0a8503cae69ab63ba4710bce595e50d2998e.
        let config = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        assert!(Qwen4Config::from_hf(&config).is_err());
        let cfg = Qwen4Config::from_moe_hf(&config)?;
        assert_eq!(cfg.architecture, Qwen4Architecture::Moe);
        assert_eq!((cfg.layers, cfg.hidden, cfg.experts, cfg.topk, cfg.moe_intermediate), (40, 2048, 256, 8, 512));
        assert_eq!(cfg.attention.iter().filter(|&&a| a == Qwen4Attention::Gdn).count(), 30);
        assert_eq!((cfg.gdn_conv_width(), cfg.gdn_value_width(), cfg.attn_in_width()), (8192, 4096, 9856));
        assert_eq!((cfg.ple_layers.as_slice(), cfg.ple_rows(), cfg.ple_dim), (&[1][..], 16, 2048));
        assert!(cfg.check_programs().is_err());
        assert_eq!(cuteafd_loader_plan::plan::Family::launch_description(&crate::plan::families::qwen4_moe::QWEN4_MOE, &config)?.line(), "qwen4_moe qwen4_moe 0 39");
        Ok(())
    }

    #[test]
    fn moe_requires_each_ple_geometry_field() -> Result<()> {
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        for key in ["ngram_size", "heads_per_ngram", "ple_conv_kernel_size", "ple_embed_dim"] {
            let mut missing = config.clone();
            missing["text_config"].as_object_mut().unwrap().remove(key);
            assert!(Qwen4Config::from_moe_hf(&missing).unwrap_err().to_string().contains(key));
        }
        Ok(())
    }

    #[test]
    fn partial_publication_reports_first_structural_error() -> Result<()> {
        use crate::{plan::testing::t, plan::testing::write_safetensors, plan::testing::write_snapshot};
        use serde::Deserialize;
        use serde_json::Value;

        // Exact checkpoint excerpts from 96ea0a85: the embedding, first core layer and
        // first expert, plus the corresponding module exclusions. Only headers are used.
        #[derive(Deserialize)]
        struct Excerpt<'a> {
            vision_config: Value,
            quantization_config: Value,
            #[serde(borrow)]
            headers: Vec<(&'a str, &'a str, Vec<usize>)>,
        }
        let excerpt: Excerpt<'static> =
            serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"))?;
        let mut config: Value =
            serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        config["vision_config"] = excerpt.vision_config;
        config["quantization_config"] = excerpt.quantization_config;
        let mut tensors: Vec<_> = excerpt.headers.into_iter().map(|(n, dtype, shape)| t(n, dtype, &shape)).collect();
        let dir = tempfile::tempdir()?;
        write_snapshot(dir.path(), &config, &tensors, None);
        let mut checkpoint = Checkpoint::open_complete_headers(dir.path())?;
        assert!(matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Missing(n))
            if n == "model.language_model.layers.0.mlp.experts.1.gate_proj.weight"));

        let weight = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
        let scale = format!("{weight}_scale_inv");
        for (name, dtype, shape) in [
            ("lm_head.weight", DType::Bf16, vec![2048, 248320]),
            (weight, DType::Bf16, vec![512, 2048]),
            (scale.as_str(), DType::F32, vec![16, 4]),
        ] {
            let at = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name)).unwrap();
            let original = checkpoint.tensors[at].meta.clone();
            checkpoint.tensors[at].meta.dtype = dtype;
            checkpoint.tensors[at].meta.shape = shape;
            assert!(
                matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Header {name: n, ..}) if n == name)
            );
            checkpoint.tensors[at].meta = original;
        }
        checkpoint.config["quantization_config"]["modules_to_not_convert"]
            .as_array_mut()
            .unwrap()
            .retain(|m| m != "lm_head");
        assert!(matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Config(msg))
            if msg.contains("lm_head") && msg.contains("modules_to_not_convert")));

        // Reuse a genuine extra projection header, physically present but absent from the index.
        let extra = "model.language_model.layers.0.mlp.experts.1.gate_proj.weight";
        tensors.push(t(extra, "F8_E4M3", &[512, 2048]));
        write_safetensors(&dir.path().join("model-00001-of-00001.safetensors"), &tensors);
        assert!(matches!(Qwen4MoeFp8::inspect(dir.path()), Err(InventoryError::Unexpected(n)) if n == extra));
        Ok(())
    }

    #[test]
    #[ignore = "set CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT to official FP8 revision 96ea0a85"]
    fn official_headers_and_refusals() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT").context("set official FP8 snapshot")?;
        let mut checkpoint = Checkpoint::open_complete_headers(snapshot.as_ref())?;
        let model = Qwen4MoeFp8::from_checkpoint(&checkpoint)?;
        assert_eq!(checkpoint.tensors.len(), 64361);
        assert_eq!(model.geometry.family_id(), "qwen4_moe");
        assert_eq!(model.routed_numerics, ModuleNumerics::W8A8);
        assert_eq!(model.ple_table_rows, 160003584);
        assert_eq!(
            model.source_bytes,
            SourceBytes {
                target: 5650704920,
                target_experts: 32220119040,
                ple_table_and_scale: 20480458754,
                mtp: 106636800,
                mtp_experts: 805502976,
                vision: 893142496
            }
        );
        assert!(model.geometry.check_programs().is_err());
        assert_eq!(crate::FAMILIES.iter().copied().find(|f| f.detect(&checkpoint)).map(|f| f.id()), Some("qwen4_moe"));
        let launch = cuteafd_loader_plan::plan::Family::launch_description(&crate::plan::families::qwen4_moe::QWEN4_MOE, &checkpoint.config)?;
        assert_eq!(launch.family, "qwen4_moe");
        assert_eq!((launch.first_expert_layer, launch.last_expert_layer), (0, Some(39)));

        let first = checkpoint.tensors[0].clone();
        checkpoint.tensors.insert(0, first);
        assert!(matches!(
            Qwen4MoeFp8::from_checkpoint(&checkpoint),
            Err(InventoryError::Count { expected: 64_361, actual: 64_362 })
        ));
        checkpoint.tensors.remove(0);

        let name = "mtp.layers.0.mlp.experts.255.down_proj.weight_scale_inv";
        let index = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name)).unwrap();
        checkpoint.tensors[index].meta.dtype = DType::Bf16;
        assert!(
            matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Header { name: n, .. }) if n == name)
        );
        checkpoint.tensors[index].meta.dtype = DType::F32;
        checkpoint.tensors[index].meta.byte_length -= 4;
        assert!(
            matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Extent { name: n, .. }) if n == name)
        );
        checkpoint.tensors[index].meta.byte_length += 4;
        let ple = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        let index = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(ple)).unwrap();
        let scalar = checkpoint.tensors.remove(index);
        assert!(matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Missing(n)) if n == ple));
        checkpoint.tensors.insert(index, scalar);

        checkpoint.config["quantization_config"]["required_features"] = serde_json::json!(["unknown-scale-layout"]);
        assert!(
            matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Config(reason)) if reason.contains("unknown-scale-layout"))
        );
        Ok(())
    }
}
