//! Cold-path tower description, resident runtime and bounded local owner service.
//! MiMo arithmetic/order is ported from Hugh Madden's mimo26f-afd v1.3.0,
//! crates/mimo26-coordinator/src/vision.rs; weights are resident, never transient.
mod glm_flash;
pub mod glm54;
pub mod encoder;
pub mod kimi;
mod muse;
pub mod muse_media;
pub mod perception;
mod minimax;
mod hy4;
mod constants;
pub use constants::ConstantRegion;
mod read_transform;
pub use read_transform::ReadTransform;
pub mod mistral;
mod qwen;
mod ling;
mod ling_fitq;
pub mod ling_media;
pub mod local;
pub mod still;
pub mod remote;
pub mod worker;
pub(crate) mod media_census;
pub mod audio;
pub mod pcm_audio;
pub mod push;

use cuteafd_core::DType;
use cuteafd_ffi::vision::{NativeVision, VisionBlock, VisionLedger, VisionSpec, NO_VISION_OFFSET};
use cuteafd_loader_placement::media::ling::LING_STILL;
use cuteafd_loader_io::{read_safetensors_metadata, SafetensorsTensorMetadata};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc,
    },
    thread,
};

#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    #[error("vision unsupported: {0}")]
    Unsupported(String),
    #[error("vision I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("vision config: {0}")]
    JsonFile(#[from] cuteafd_loader_io::JsonFileError),
    #[error("vision native: {0}")]
    Native(#[from] cuteafd_ffi::vision::VisionError),
    #[error(transparent)]
    MissingVisionAot(Box<MissingVisionAot>),
    #[error("audio tower: {0}")]
    AudioPlan(#[from] cuteafd_loader_io::media::audio_tower::AudioTowerError),
    #[error("audio native: {0}")]
    AudioNative(#[from] cuteafd_ffi::audio::AudioError),
    #[error("vision encoder queue is full")]
    QueueFull,
    #[error("vision encoder unavailable")]
    Unavailable,
    #[error("vision encoding cancelled")]
    Cancelled,
}
pub type Result<T> = std::result::Result<T, VisionError>;

#[derive(Clone, Debug, Deserialize)]
struct MimoConfig {
    model_type: String,
    hidden_size: u32,
    vision_config: MimoVisionConfig,
}
#[derive(Clone, Debug, Deserialize)]
struct MimoVisionConfig {
    depth: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_key_value_heads: usize,
    out_hidden_size: u32,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    #[serde(default = "default_head_dim")]
    qk_channels: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    hidden_act: String,
    fullatt_block_indexes: Vec<usize>,
    vit_window_attn_types: Vec<i32>,
    visual_token_window_size: i32,
    use_sink: bool,
}
fn default_head_dim() -> usize {
    64
}
fn default_eps() -> f32 {
    1e-6
}
impl MimoConfig {
    fn validate(&self, max_tokens: usize) -> Result<()> {
        let v = &self.vision_config;
        let fixed = [
            ("depth", v.depth, 28),
            ("hidden_size", v.hidden_size, 1280),
            ("intermediate_size", v.intermediate_size, 4608),
            ("num_heads", v.num_heads, 32),
            ("num_key_value_heads", v.num_key_value_heads, 8),
            ("qk_channels", v.qk_channels, 64),
            ("patch_size", v.patch_size, 16),
            ("temporal_patch_size", v.temporal_patch_size, 2),
            ("spatial_merge_size", v.spatial_merge_size, 2),
        ];
        for (name, actual, want) in fixed {
            if actual != want {
                return Err(VisionError::Unsupported(format!(
                    "vision_config.{name}={actual}, need {want}; add a tower exporter/kernel"
                )));
            }
        }
        if self.model_type != "mimo_v2"
            || ![4096, 6144].contains(&v.out_hidden_size)
            || self.hidden_size != v.out_hidden_size
            || max_tokens == 0
            || max_tokens > 4096
            || v.rms_norm_eps != 1e-6
            || v.hidden_act != "silu"
            || v.vit_window_attn_types.len() != 28
            || v.vit_window_attn_types.last() == Some(&1)
            || v.vit_window_attn_types
                .iter()
                .any(|t| ![-1, 0, 1].contains(t))
            || v.fullatt_block_indexes.iter().any(|i| *i >= 28)
            || !(1..=64).contains(&v.visual_token_window_size)
        {
            return Err(VisionError::Unsupported(
                "MiMo tower config/merger geometry or image capacity".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TensorRead {
    pub path: PathBuf,
    pub metadata: SafetensorsTensorMetadata,
    pub destination: usize,
    pub transform: ReadTransform,
}
/// Header-only plan. It touches no tensor data until weight/scratch admission.
#[derive(Clone, Debug)]
pub struct TowerSpec {
    pub native: VisionSpec,
    reads: Vec<TensorRead>,
    constants: Vec<ConstantRegion>,
    family: Option<cuteafd_loader_io::media::ImageFamily>,
    ling_fitq: Option<Arc<ling_fitq::Sources>>,
}
impl TowerSpec {
    pub fn with_family(mut self, family: cuteafd_loader_io::media::ImageFamily) -> Self {
        self.family=Some(family);
        self
    }
    /// Family-owned builders provide header plans; shared runtime retains ownership.
    /// Does not advertise executable dispatch or read any tensor payload.
    #[allow(dead_code)] // Consumed by family builders in the next additive step.
    pub fn from_parts(native: VisionSpec, reads: Vec<TensorRead>) -> Result<Self> {
        Self::from_parts_with_constants(native, reads, Vec::new())
    }
    pub fn from_parts_with_constants(native: VisionSpec, reads: Vec<TensorRead>, constants: Vec<ConstantRegion>) -> Result<Self> {
        let mut ranges = Vec::new();
        for read in &reads {
            let bytes = read.transform.resident_bytes(&read.metadata)?;
            let end = read.destination.checked_add(bytes)
                .ok_or_else(|| VisionError::Unsupported("tower destination overflow".into()))?;
            if bytes == 0 || end as u64 > native.weight_bytes
                || read.metadata.byte_offset.checked_add(read.metadata.byte_length).is_none() {
                return Err(VisionError::Unsupported("tower read outside admitted arena".into()));
            }
            ranges.push((read.destination, end));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(VisionError::Unsupported("overlapping tower read destinations".into()));
        }
        if let Some(tower) = native.tower.as_ref() { tower.validate(&native)?; }
        constants::validate_regions(&constants, native.weight_bytes,
            ranges.iter().map(|&(start,end)| (start as u64,(end-start) as u64)))
            .map_err(VisionError::Unsupported)?;
        Ok(Self { native, reads, constants, ling_fitq: None, family: None })
    }
    pub fn constant_regions(&self) -> &[ConstantRegion] { &self.constants }
    fn validate_constants(&self) -> Result<()> {
        let ranges=self.reads.iter().map(|read| Ok((read.destination as u64,
            read.transform.resident_bytes(&read.metadata)? as u64))).collect::<Result<Vec<_>>>()?;
        constants::validate_regions(&self.constants,self.native.weight_bytes,ranges)
            .map_err(VisionError::Unsupported)
    }
    #[allow(dead_code)] // Family modules outside this parent use the same catalog.
    pub fn catalog(snapshot: &Path, prefix: &str) -> Result<BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>> {
        tower_catalog(snapshot, prefix)
    }
    /// Header-only staged source windows of this tower's pushed contribution:
    /// BF16 vectors widen in the same windows `push::Contribution` records.
    pub fn staged_rects(&self) -> Vec<crate::shared::experts::rtx::dense::Rect> {
        self.reads.iter().filter(|read| read.transform!=ReadTransform::Direct)
            .flat_map(|read| push::transform_windows(&read.path, &read.metadata,read.transform))
            .chain(self.ling_fitq.iter().flat_map(|source|source.rects())).collect()
    }
    /// Header-only price of this tower's grouped push steps. Includes the
    /// decoder in table_bytes, just like RankLayout. Do not add it a second time.
    pub fn push_host_staging(&self) -> anyhow::Result<crate::shared::experts::rtx::dense::HostStaging> {
        let transforms = self.reads.iter().filter(|read| read.transform != ReadTransform::Direct)
            .flat_map(|read| push::transform_windows(&read.path, &read.metadata, read.transform))
            .collect::<Vec<_>>();
        let steps = transforms.iter().map(std::slice::from_ref)
            .chain(self.ling_fitq.iter().flat_map(|source| source.steps()));
        crate::shared::experts::rtx::dense::HostStaging::for_steps(steps, self.decoded_host_bytes(true))
    }
    /// Peak additional decoder workspace. The ordinary vision upload and push
    /// staging buffers are accounted for by their respective owners.
    pub fn decoded_host_bytes(&self, push: bool) -> usize {
        self.ling_fitq.as_ref().map_or(0,|s|if push {s.push_bytes} else {s.mount_bytes})
    }
    /// Drop upload-only shard read plans, constant staging tables, and FITQ 2.0
    /// source handles once resident weights have been committed on the device.
    pub(crate) fn release_upload_sources(&mut self) {
        self.reads = Vec::new();
        self.constants = Vec::new();
        self.ling_fitq = None;
    }
}
fn tower_catalog(snapshot: &Path, prefix: &str) -> Result<BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>> {
    tower_catalog_matching(snapshot, |name| name.starts_with(prefix))
}
/// [`tower_catalog`] of a FITQ 2.0 package using an already-opened manifest,
/// avoiding a second parse of `fitq_manifest.json` on the worker heap.
pub(super) fn fitq_tower_catalog_from_manifest(
    snapshot: &Path,
    manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
    prefix: &str,
) -> Result<BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>> {
    let unsupported = |error: String| VisionError::Unsupported(error);
    let tensors = manifest.exact_tensors(prefix).map_err(|e| unsupported(format!("{e:#}")))?;
    Ok(tensors.into_iter().map(|(name, (shard, metadata))|
        (name.to_owned(), (snapshot.join(shard), SafetensorsTensorMetadata { name: name.to_owned(), ..metadata.clone() })))
        .collect())
}
/// [`tower_catalog`] of a FITQ 2.0 package, whose shard headers hold keys like `p123` instead of tensor names.
fn fitq_tower_catalog(snapshot: &Path, prefix: &str) -> Result<BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>> {
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    let unsupported = |error: String| VisionError::Unsupported(error);
    let view = CheckpointView::select(snapshot, CoreView::Original).map_err(|e| unsupported(e.to_string()))?;
    let manifest = view.fitq2().ok_or_else(|| unsupported("FITQ 2.0 manifest missing".into()))?;
    fitq_tower_catalog_from_manifest(snapshot, manifest, prefix)
}
fn tower_catalog_matching(snapshot: &Path, owns: impl Fn(&str) -> bool)
    -> Result<BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>> {
    let mut files = BTreeSet::new();
    let index_path = snapshot.join("model.safetensors.index.json");
    if index_path.exists() {
        let index: serde_json::Value = cuteafd_loader_io::read_json_file(&index_path)?;
        let map = index["weight_map"]
        .as_object()
        .ok_or_else(|| VisionError::Unsupported("safetensors weight_map absent".into()))?;
        for (name, file) in map {
        if owns(name) {
            let file = file.as_str().ok_or_else(|| {
            VisionError::Unsupported(format!("invalid file for {name}"))
            })?;
            let path = Path::new(file);
            if path.is_absolute()
            || path
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
            {
            return Err(VisionError::Unsupported(format!(
                "invalid shard path {file}"
            )));
            }
            files.insert(snapshot.join(path));
        }
        }
    } else {
        for entry in std::fs::read_dir(snapshot)? {
        let path = entry?.path();
        if path.extension().is_some_and(|s| s == "safetensors") {
            files.insert(path);
        }
        }
    }
    let mut tensors = BTreeMap::new();
    for path in files {
        for metadata in read_safetensors_metadata(&path)
        .map_err(|e| VisionError::Unsupported(e.to_string()))?
        {
        if owns(&metadata.name) {
            let name = metadata.name.clone();
            if tensors
            .insert(name.clone(), (path.clone(), metadata))
            .is_some()
            {
            return Err(VisionError::Unsupported(format!("duplicate {name}")));
            }
        }
        }
    }
    Ok(tensors)
}

impl TowerSpec {
    /// Select the standalone encoder preload by model type. The worker checks
    /// audio compatibility. Co-resident expert workers use their own census.
    fn encoder_only_preload(config: &serde_json::Value) -> Option<worker::Preload> {
        muse::encoder_only_preload(config)
    }

    pub fn from_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, max_tokens: usize) -> Result<Self> {
        let cfg = view.config().map_err(|error| VisionError::Unsupported(error.to_string()))?;
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
        if ling_model(&cfg) == Some(LingModel::Flash33) {
            return Self::ling_still_view(view, max_tokens);
        }
        match cfg["model_type"].as_str() {
            Some("qwen4_exp" | "qwen4_moe") => Self::qwen_view(view, max_tokens.min(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS)),
            Some("glm5_next") => Self::glm_flash_view(view, max_tokens),
            Some("glm_loop") => Self::glm54_view(view, max_tokens),
            Some("hy_v4_flash") => Self::hy4_flash_view(
                view,
                max_tokens.min(cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS),
            )
            .map_err(|error| VisionError::Unsupported(error.to_string())),
            _ if Self::is_nemochonk(&cfg) => Self::nemochonk_pixtral(view.fitq2(), view.snapshot(), max_tokens),
            _ => Self::from_snapshot(view.snapshot(), max_tokens),
        }
    }

    /// NemoChonk: the release's consolidated config, or the `config.json` of a FITQ 2.0 package.
    fn is_nemochonk(config: &serde_json::Value) -> bool {
        match config["model_type"].as_str() {
            Some(model) => model == "nemochonk",
            None => config.get("vision_encoder").is_some() && config.get("hybrid_layer_pattern").is_some(),
        }
    }

    pub fn from_snapshot(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        let cfg = cuteafd_loader_placement::plan::checkpoint::read_plain_config(snapshot)
            .map_err(|error| VisionError::Unsupported(format!("{error:#}")))?;
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
        if ling_model(&cfg) == Some(LingModel::Flash33) {
            return Self::ling_still(snapshot, max_tokens);
        }
        match cfg["model_type"].as_str() {
            Some("mimo_v2") => Self::mimo(snapshot, max_tokens),
            Some("qwen4_exp" | "qwen4_moe") => Self::qwen_from_config(snapshot, &cfg, max_tokens.min(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS)),
            Some("glm5_next") => Self::glm_flash(snapshot, max_tokens),
            Some("glm_loop") => Self::glm54(snapshot, max_tokens),
            Some("muse_spark" | "muse_glimmer") => Self::muse(snapshot, max_tokens),
            Some("inkling2"|"inkling2_loop"|"step5_vl") => Self::perception(snapshot,max_tokens),
            Some("kimi_k3"|"kimi_k31") => kimi::tower(snapshot,max_tokens)
                .map_err(|error| VisionError::Unsupported(error.to_string())),
            Some("minimax_m3_vl") => Self::minimax(snapshot,max_tokens)
                .map_err(|error| VisionError::Unsupported(error.to_string())),
            // `max_tokens` is the tower's merged capacity; newline rows are added per image.
            Some("hy_v4_flash") => Self::hy4_flash(snapshot,max_tokens.min(cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS))
                .map_err(|error| VisionError::Unsupported(error.to_string())),
            Some("hy_v4_vl") => Self::hy4(snapshot,max_tokens.min(cuteafd_loader_io::media::vision_contracts::hy4::MAX_MERGED_ROWS))
                .map_err(|error| VisionError::Unsupported(error.to_string())),
            // `max_tokens` counts the LM span; the tower's capacity is its merged [IMG] rows.
            Some("mistral_large4") => Self::mistral_large4(snapshot, mistral::merged_capacity(max_tokens)),
            _ if Self::is_nemochonk(&cfg) => {
                use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
                let view = cuteafd_loader_io::formats::fitq2::detected(&cfg)
                    .then(|| CheckpointView::select(snapshot, CoreView::Original))
                    .transpose().map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
                Self::nemochonk_pixtral(view.as_ref().and_then(|view| view.fitq2()), snapshot, max_tokens)
            }
            kind => Err(VisionError::Unsupported(format!("tower model_type {kind:?}; add a tower exporter/kernel"))),
        }
    }
    /// Whether this tower spec dispatches native packed FITQ 2.0 `fq6` vision GEMMs
    /// (requires a build with `CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON` and
    /// `CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON`).
    pub fn has_native_fq6(&self) -> bool {
        self.native_fq6_aot_entry().is_some()
    }

    /// The `(head_dim, windowed, pointwise_group)` vision AOT entry required when
    /// this tower dispatches native packed FITQ 2.0 `fq6` vision GEMMs (`None` otherwise).
    pub fn native_fq6_aot_entry(&self) -> Option<(i32, bool, &'static str)> {
        self.required_aot_entries()
            .iter()
            .find(|entry| entry.fitq2_vision)
            .map(|entry| (entry.head_dim, entry.windowed, entry.group))
    }

    /// Compiled vision AOT table entries required by this tower in `libcuteafd_native.so`
    /// (empty for MiMo's inline CUDA tower, which does not depend on vision attention AOT).
    /// Mirrors `valid_tower` / `vision_create_impl` in `native/shared/cuda/vision_runtime.cu`
    /// and `native/cmake/shared/vision_attention.cmake`.
    pub fn required_aot_entries(&self) -> &'static [VisionAotEntry] {
        use cuteafd_loader_io::media::ImageFamily;
        const fn base(head_dim: i32, windowed: bool, group: &'static str) -> VisionAotEntry {
            VisionAotEntry {
                head_dim,
                windowed,
                group,
                fitq2_vision: false,
            }
        }
        const fn fitq2(head_dim: i32, group: &'static str) -> VisionAotEntry {
            VisionAotEntry {
                head_dim,
                windowed: false,
                group,
                fitq2_vision: true,
            }
        }
        const D64: &[VisionAotEntry] = &[base(64, false, "")];
        const D72: &[VisionAotEntry] = &[base(72, false, "")];
        const GLM54: &[VisionAotEntry] = &[base(64, false, "tower_glm54")];
        const MUSE: &[VisionAotEntry] = &[base(96, false, "muse"), base(96, true, "muse")];
        const PIXTRAL: &[VisionAotEntry] = &[base(128, false, "pixtral")];
        const INKLING2: &[VisionAotEntry] = &[base(64, false, "pe_inkling2")];
        const INKLING2_MINI: &[VisionAotEntry] = &[base(64, false, "pe_inkling2_mini")];
        const STEP5: &[VisionAotEntry] = &[base(96, false, "pe_step5")];
        const KIMI: &[VisionAotEntry] = &[base(128, false, "tower_kimi")];
        const MINIMAX: &[VisionAotEntry] = &[base(80, false, "tower_minimax")];
        const HY4F: &[VisionAotEntry] = &[base(72, false, "tower_hy4f")];
        const HY4: &[VisionAotEntry] = &[base(96, false, "tower_hy4")];
        const FITQ2_PIXTRAL: &[VisionAotEntry] =
            &[base(128, false, "pixtral"), fitq2(128, "fitq2_nemochonk")];
        const FITQ2_LING33: &[VisionAotEntry] = &[fitq2(72, "fitq2_ling33")];
        const FITQ2_GLM54: &[VisionAotEntry] = &[fitq2(64, "fitq2_glm54")];
        const FITQ2_HY4F: &[VisionAotEntry] = &[base(72, false, "tower_hy4f"), fitq2(72, "fitq2_hy4f")];
        match self.image_family() {
            ImageFamily::Mimo => &[],
            ImageFamily::Qwen => D72,
            ImageFamily::LingStill if (self.native.geometry_reserved & 2) != 0 => FITQ2_LING33,
            ImageFamily::LingStill => D72,
            ImageFamily::GlmFlash => D64,
            ImageFamily::Glm54 if (self.native.geometry_reserved & 2) != 0 => FITQ2_GLM54,
            ImageFamily::Glm54 => GLM54,
            ImageFamily::Muse => MUSE,
            ImageFamily::Mistral if self.native.geometry_reserved &
                cuteafd_loader_io::media::vision_contracts::pixtral::NATIVE_FQ6 != 0 => FITQ2_PIXTRAL,
            ImageFamily::Mistral => PIXTRAL,
            ImageFamily::Inkling2 if self.native.output_width == 2304 => INKLING2_MINI,
            ImageFamily::Inkling2 => INKLING2,
            ImageFamily::Step5 => STEP5,
            ImageFamily::Kimi => KIMI,
            ImageFamily::MiniMax => MINIMAX,
            ImageFamily::Hy4Flash if (self.native.geometry_reserved & 1) != 0 => FITQ2_HY4F,
            ImageFamily::Hy4Flash => HY4F,
            ImageFamily::Hy4 => HY4,
        }
    }

    /// Marker rows this tower writes after each merged row (Mistral's span: 1).
    pub fn row_markers(&self) -> u32 {
        u32::from(self.native.reserved == mistral::RESERVED
            || self.native.tower.is_some_and(|tower| tower.projection_order == 3))
    }
    pub fn image_family(&self) -> cuteafd_loader_io::media::ImageFamily {
        use cuteafd_loader_io::media::ImageFamily;
        if let Some(family)=self.family {return family;}
        match self.native.reserved {
            2 => ImageFamily::Qwen,
            LING_STILL => ImageFamily::LingStill,
            3 if self.native.merger_width == 6144 => ImageFamily::Glm54,
            3 => ImageFamily::GlmFlash,
            5 => ImageFamily::Muse,
            6 => ImageFamily::Inkling2,
            7 => ImageFamily::Step5,
            mistral::RESERVED => ImageFamily::Mistral,
            _ => ImageFamily::Mimo,
        }
    }
    /// Bind the snapshot processor to the admitted tower. A Ling still consumes
    /// one output row per merged cell, with no extra LM row markers.
    pub fn processor_from_snapshot(
        &self,
        snapshot: &Path,
    ) -> Result<cuteafd_loader_io::media::ProcessorConfig> {
        use cuteafd_loader_io::media::{ImageFamily, ProcessorConfig};
        let mut processor = ProcessorConfig::from_snapshot(snapshot, self.image_family())
            .map_err(|e| VisionError::Unsupported(e.to_string()))?;
        if processor.family == ImageFamily::LingStill {
            processor.max_image_tokens = self.native.max_tokens as usize;
            processor.validate().map_err(|e| VisionError::Unsupported(e.to_string()))?;
        }
        Ok(processor)
    }
    pub fn mimo(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        let cfg: MimoConfig = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        cfg.validate(max_tokens)?;
        let tensors = tower_catalog(snapshot, "visual.")?;
        for bias in [
            "visual.merger.ln_q.bias",
            "visual.merger.mlp.0.bias",
            "visual.merger.mlp.2.bias",
        ] {
            if tensors.contains_key(bias) {
                return Err(VisionError::Unsupported(format!("{bias} present; this MiMo merger assumes the official missing zero-initialized bias")));
            }
        }
        let mut reads = Vec::new();
        let mut cursor = 0usize;
        let mut put = |name: &str, shape: &[usize], vector: bool, align: bool| -> Result<u64> {
            let full = format!("visual.{name}");
            let (path, metadata) = tensors
                .get(&full)
                .ok_or_else(|| VisionError::Unsupported(format!("missing {full}")))?;
            if metadata.dtype != DType::Bf16
                || metadata.shape != shape
                || metadata.byte_length != (shape.iter().product::<usize>() * 2) as u64
            {
                return Err(VisionError::Unsupported(format!(
                    "{full}: {:?} {:?}; need BF16 {shape:?}",
                    metadata.dtype, metadata.shape
                )));
            }
            if align {
                cursor = (cursor + 255) & !255;
            }
            let destination = cursor;
            cursor += metadata.byte_length as usize * if vector { 2 } else { 1 };
            reads.push(TensorRead {
                path: path.clone(),
                metadata: metadata.clone(),
                destination,
                transform: if vector {ReadTransform::Bf16ToF32}else{ReadTransform::Direct},
            });
            Ok(destination as u64)
        };
        let mut native = VisionSpec {
            abi_version: 1,
            max_tokens: max_tokens as u32,
            output_width: cfg.hidden_size,
            ..Default::default()
        }.with_depth(cfg.vision_config.depth);
        native.patch = put(
            "patch_embed.proj.weight",
            &[1280, 3, 2, 16, 16],
            false,
            true,
        )?;
        let v = cfg.vision_config;
        for (i, block) in native.blocks.iter_mut().enumerate() {
            let mut field = |suffix: &str, shape: &[usize], vector: bool, align: bool| {
                put(&format!("blocks.{i}.{suffix}"), shape, vector, align)
            };
            *block = VisionBlock {
                qkv: field("attn.qkv.weight", &[3072, 1280], false, true)?,
                qkv_bias: field("attn.qkv.bias", &[3072], true, true)?,
                proj: field("attn.proj.weight", &[1280, 2048], false, true)?,
                proj_bias: field("attn.proj.bias", &[1280], true, true)?,
                gate_up: field("mlp.gate_proj.weight", &[4608, 1280], false, true)?,
                gate_up_bias: 0,
                down: 0,
                down_bias: 0,
                norm1: 0,
                norm2: 0,
                key0_bias: NO_VISION_OFFSET,
                window: if v.fullatt_block_indexes.contains(&i) {
                    0
                } else {
                    v.visual_token_window_size
                },
                column_order: i32::from(v.vit_window_attn_types[i] == 1),
            };
            field("mlp.up_proj.weight", &[4608, 1280], false, false)?;
            block.gate_up_bias = field("mlp.gate_proj.bias", &[4608], true, true)?;
            field("mlp.up_proj.bias", &[4608], true, false)?;
            block.down = field("mlp.down_proj.weight", &[1280, 4608], false, true)?;
            block.down_bias = field("mlp.down_proj.bias", &[1280], true, true)?;
            block.norm1 = field("norm1.weight", &[1280], true, true)?;
            block.norm2 = field("norm2.weight", &[1280], true, true)?;
            if v.use_sink && block.window != 0 {
                block.key0_bias = field("attn.sinks", &[32], true, true)?;
            }
        }
        native.merger_norm = put("merger.ln_q.weight", &[1280], true, true)?;
        native.merger_fc1 = put("merger.mlp.0.weight", &[5120, 5120], false, true)?;
        native.merger_fc2 = put(
            "merger.mlp.2.weight",
            &[cfg.hidden_size as usize, 5120],
            false,
            true,
        )?;
        drop(put);
        cursor = (cursor + 255) & !255;
        native.inv_freq = cursor as u64;
        native.weight_bytes = (cursor + 64) as u64;
        let constant = ConstantRegion::fp32("rotary.inv_freq",native.inv_freq,
            (0..16).map(|i| axial_frequency(i,16)),
            "f32 reciprocal pow(theta=10000,index/16)","MiMoVisionTransformer axial inverse frequencies (theta=10000)");
        Self::from_parts_with_constants(native,reads,vec![constant])
    }
    /// Canonical header extents, sorted by tensor name; no tower payload is read.
    pub fn encoder_id(&self, revision: &str, sm: u32) -> cuteafd_loader_io::media::EncoderId {
        let mut headers: BTreeMap<String, serde_json::Value> = self.reads.iter().map(|read| {
            let m = &read.metadata;
            (m.name.clone(), serde_json::json!({"dtype": format!("{:?}", m.dtype),
                "shape": m.shape, "byte_offset": m.byte_offset, "byte_length": m.byte_length}))
        }).collect();
        let family = match self.image_family() {
            cuteafd_loader_io::media::ImageFamily::Mimo => "mimo_v2",
            cuteafd_loader_io::media::ImageFamily::LingStill if self.native.geometry_reserved != 0 => {
                if self.native.geometry_reserved & 2 != 0 {
                    headers.insert("fitq2_native_fq6".into(), serde_json::json!([
                        self.native.merger_extra[0],
                        self.native.merger_extra[1],
                    ]));
                }
                "ling33"
            }
            cuteafd_loader_io::media::ImageFamily::LingStill => "ling3",
            cuteafd_loader_io::media::ImageFamily::Qwen => "qwen4",
            cuteafd_loader_io::media::ImageFamily::GlmFlash => "glm5_flash",
            cuteafd_loader_io::media::ImageFamily::Glm54 => {
                if self.native.geometry_reserved & 2 != 0 {
                    headers.insert("fitq2_native_fq6".into(), serde_json::json!([
                        self.native.merger_extra[5],
                        self.native.merger_extra[7],
                    ]));
                }
                "glm54"
            }
            cuteafd_loader_io::media::ImageFamily::Muse if self.native.geometry_reserved & muse::RASTER_POSITION != 0 => "muse_glimmer",
            cuteafd_loader_io::media::ImageFamily::Muse => "muse_spark",
            cuteafd_loader_io::media::ImageFamily::Mistral if self.native.geometry_reserved != 0 => {
                if self.has_native_fq6() {
                    headers.insert("fitq2_native_fq6".into(), serde_json::json!([
                        self.native.blocks.iter().map(|b| b.column_order).collect::<Vec<_>>(),
                        self.native.merger_extra[6],
                    ]));
                }
                let tanh_gelu = (self.native.geometry_reserved & 1) != 0;
                headers.insert(
                    "projector_gelu_tanh_approximate".into(),
                    serde_json::json!(tanh_gelu),
                );
                "nemochonk"
            }
            cuteafd_loader_io::media::ImageFamily::Mistral => "mistral_large4",
            cuteafd_loader_io::media::ImageFamily::Inkling2 => "inkling2",
            cuteafd_loader_io::media::ImageFamily::Step5 => "step5",
            cuteafd_loader_io::media::ImageFamily::Kimi => "kimi_k3",
            cuteafd_loader_io::media::ImageFamily::MiniMax => "minimax_m3",
            cuteafd_loader_io::media::ImageFamily::Hy4Flash => {
                if self.native.geometry_reserved & 1 != 0 {
                    headers.insert("fitq2_native_fq6".into(), serde_json::json!([
                        self.native.merger_extra[1],
                        self.native.merger_extra[2],
                        self.native.merger_extra[3],
                    ]));
                }
                "hy4_flash"
            }
            cuteafd_loader_io::media::ImageFamily::Hy4 => "hy4",
        };
        let numerics = if self.image_family() == cuteafd_loader_io::media::ImageFamily::Muse {
            headers.insert("feature_norm_eps".into(), serde_json::json!(self.native.norm_eps.to_bits()));
            2
        } else { 1 };
        for region in self.constant_regions() {
            headers.insert(format!("constant:{}",region.name),serde_json::json!({
                "offset":region.offset,"alignment":region.alignment,"bytes":region.bytes.len(),
                "recipe":region.provenance.recipe,"content_sha256":region.provenance.content_sha256}));
        }
        cuteafd_loader_io::media::EncoderId::derive(family, revision, &headers, numerics, sm)
    }

    /// Bounded host staging chunk size for streaming vision weights onto the
    /// device arena without allocating a monolithic host copy (avoids ~0.85+ GiB
    /// UMA `MemAvailable` spikes/reclaim lag on GB10 Sparks).
    const UPLOAD_CHUNK_BYTES: usize = 16 << 20;

    fn stream_weights(
        &self,
        max_chunk_bytes: usize,
        mut upload: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.validate_constants()?;
        if max_chunk_bytes < 8 {
            return Err(VisionError::Unsupported(
                "vision upload chunk size must be at least 8 bytes".into(),
            ));
        }
        let weight_bytes = usize::try_from(self.native.weight_bytes)
            .map_err(|_| VisionError::Unsupported("vision weight arena overflow".into()))?;
        let mut open_file: Option<(PathBuf, File)> = None;
        let mut raw = Vec::new();
        let mut converted = Vec::new();
        for read in &self.reads {
            let m = &read.metadata;
            let resident = read.transform.resident_bytes(m)?;
            let end = read
                .destination
                .checked_add(resident)
                .ok_or_else(|| VisionError::Unsupported("vision destination overflow".into()))?;
            if end > weight_bytes {
                return Err(VisionError::Unsupported(format!(
                    "vision tensor {} ({}..{end}) exceeds weight arena {weight_bytes}",
                    m.name, read.destination
                )));
            }
            if let Some(source) = self.ling_fitq.as_ref() {
                if source
                    .stream_native_fq6(&m.name, read.destination, max_chunk_bytes, |off, data| {
                        upload(off, data).map_err(anyhow::Error::from)
                    })
                    .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?
                {
                    continue;
                }
                if let Some(row) = source.int8_row(&m.name).map_err(|e| VisionError::Unsupported(format!("{e:#}")))? {
                    upload(read.destination as u64, &row)?;
                    continue;
                }
                if let Some(matrix) = source.rows(&m.name).map_err(|e|VisionError::Unsupported(format!("{e:#}")))? {
                    let [rows, cols] = matrix.shape();
                    let stride = cols * 2;
                    let block = (max_chunk_bytes / stride).min(cuteafd_loader_io::formats::fitq2::DECODE_ROWS)
                        / matrix.row_step() * matrix.row_step();
                    if read.transform != ReadTransform::Direct || block == 0 || rows * stride != resident {
                        return Err(VisionError::Unsupported(format!("invalid FITQ vision upload extent for {}", m.name)));
                    }
                    for start in (0..rows).step_by(block) {
                        let end = (start + block).min(rows);
                        raw.resize((end-start)*stride, 0);
                        matrix.read_into(start..end, &mut raw).map_err(|e|VisionError::Unsupported(format!("{e:#}")))?;
                        upload((read.destination+start*stride) as u64,&raw)?;
                    }
                    continue;
                }
            }
            let file = match &mut open_file {
                Some((path, file)) if *path == read.path => file,
                _ => {
                    let file = File::open(&read.path)?;
                    open_file = Some((read.path.clone(), file));
                    &mut open_file.as_mut().expect("opened").1
                }
            };
            file.seek(SeekFrom::Start(m.byte_offset))?;
            let mut src_remaining = usize::try_from(m.byte_length)
                .map_err(|_| VisionError::Unsupported("vision source extent overflow".into()))?;
            let mut dst_offset = read.destination as u64;
            match read.transform {
                ReadTransform::Direct => {
                    let cap = max_chunk_bytes;
                    while src_remaining > 0 {
                        let n = src_remaining.min(cap);
                        raw.resize(n, 0);
                        file.read_exact(&mut raw[..n])?;
                        upload(dst_offset, &raw[..n])?;
                        dst_offset += n as u64;
                        src_remaining -= n;
                    }
                }
                ReadTransform::Bf16ToF32 => {
                    let src_cap = ((max_chunk_bytes / 2) & !1).max(2);
                    while src_remaining > 0 {
                        let n = src_remaining.min(src_cap);
                        let out_n = n * 2;
                        raw.resize(n, 0);
                        converted.resize(out_n, 0);
                        file.read_exact(&mut raw[..n])?;
                        read.transform.convert(&raw[..n], &mut converted[..out_n])?;
                        upload(dst_offset, &converted[..out_n])?;
                        dst_offset += out_n as u64;
                        src_remaining -= n;
                    }
                }
                ReadTransform::F32ToBf16 => {
                    let src_cap = (max_chunk_bytes & !3).max(4);
                    while src_remaining > 0 {
                        let n = src_remaining.min(src_cap);
                        let out_n = n / 2;
                        raw.resize(n, 0);
                        converted.resize(out_n, 0);
                        file.read_exact(&mut raw[..n])?;
                        read.transform.convert(&raw[..n], &mut converted[..out_n])?;
                        upload(dst_offset, &converted[..out_n])?;
                        dst_offset += out_n as u64;
                        src_remaining -= n;
                    }
                }
            }
        }
        for region in self.constant_regions() {
            let mut offset = region.offset;
            for chunk in region.bytes.chunks(max_chunk_bytes) {
                upload(offset, chunk)?;
                offset += chunk.len() as u64;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn load_weights(&self) -> Result<Vec<u8>> {
        self.validate_constants()?;
        let mut weights = vec![0u8; self.native.weight_bytes as usize];
        for read in &self.reads {
            let m = &read.metadata;
            if let Some(source)=self.ling_fitq.as_ref() {
                if source
                    .stream_native_fq6(&m.name, read.destination, Self::UPLOAD_CHUNK_BYTES, |off, data| {
                        let start = off as usize;
                        weights[start..start + data.len()].copy_from_slice(data);
                        Ok(())
                    })
                    .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?
                {
                    continue;
                }
                if let Some(matrix)=source.rows(&m.name).map_err(|e|VisionError::Unsupported(format!("{e:#}")))? {
                    let [rows, cols]=matrix.shape();
                    matrix.read_into(0..rows, &mut weights[read.destination..read.destination+rows*cols*2])
                        .map_err(|e|VisionError::Unsupported(format!("{e:#}")))?;
                    continue;
                }
            }
            let mut file = File::open(&read.path)?;
            file.seek(SeekFrom::Start(m.byte_offset))?;
            let start = read.destination;
            let resident=read.transform.resident_bytes(m)?;
            if read.transform==ReadTransform::Direct {
                file.read_exact(&mut weights[start..start+resident])?;
            } else {
                let mut raw=vec![0u8;m.byte_length as usize];
                file.read_exact(&mut raw)?;
                read.transform.convert(&raw,&mut weights[start..start+resident])?;
            }
        }
        for region in self.constant_regions() {
            let at=region.offset as usize;
            weights[at..at+region.bytes.len()].copy_from_slice(&region.bytes);
        }
        Ok(weights)
    }
}

/// One compiled vision AOT table entry required by a [`TowerSpec`] in `libcuteafd_native.so`,
/// corresponding 1-to-1 with `cuteafd_vision_attention_has_entry(head_dim, windowed, group)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionAotEntry {
    pub head_dim: i32,
    pub windowed: bool,
    pub group: &'static str,
    /// `true` when this entry requires `CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON`
    /// in addition to `CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON`.
    pub fitq2_vision: bool,
}

impl std::fmt::Display for VisionAotEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.group.is_empty() {
            write!(f, "`vision_attention_d{}` (head_dim={}", self.head_dim, self.head_dim)?;
        } else {
            write!(f, "`{}` (head_dim={}", self.group, self.head_dim)?;
        }
        if self.windowed {
            f.write_str(", windowed")?;
        }
        f.write_str(")")
    }
}

#[derive(Debug)]
pub struct MissingVisionAot {
    pub primary: cuteafd_ffi::vision::VisionError,
    pub library: PathBuf,
    pub missing: Vec<VisionAotEntry>,
}

impl From<MissingVisionAot> for VisionError {
    fn from(missing: MissingVisionAot) -> Self {
        Self::MissingVisionAot(Box::new(missing))
    }
}

impl std::fmt::Display for MissingVisionAot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let noun = if self.missing.len() == 1 { "entry" } else { "entries" };
        write!(
            f,
            "{}; native library {} lacks vision AOT {noun} ",
            self.primary,
            self.library.display(),
        )?;
        for (i, entry) in self.missing.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{entry}")?;
        }
        if self.missing.iter().any(|entry| entry.fitq2_vision) {
            f.write_str(
                " — rebuild with CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON and CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON (WIP: CUTEAFD_WIP_VISION_ATTENTION_AOT=ON CUTEAFD_WIP_FITQ2_VISION_AOT=ON) or pass VISION=off",
            )
        } else {
            f.write_str(
                " — rebuild with CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON (WIP: CUTEAFD_WIP_VISION_ATTENTION_AOT=ON) or pass VISION=off",
            )
        }
    }
}

impl std::error::Error for MissingVisionAot {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.primary)
    }
}

fn missing_aot_error(
    library: &Path,
    spec: &TowerSpec,
    primary: cuteafd_ffi::vision::VisionError,
) -> std::result::Result<MissingVisionAot, cuteafd_ffi::vision::VisionError> {
    if !matches!(
        primary,
        cuteafd_ffi::vision::VisionError::Failure(_)
            | cuteafd_ffi::vision::VisionError::Native(_)
    ) {
        return Err(primary);
    }
    let mut missing = Vec::new();
    for &entry in spec.required_aot_entries() {
        match NativeVision::has_attention_entry(library, entry.head_dim, entry.windowed, entry.group) {
            Ok(false) => missing.push(entry),
            Ok(true) => {}
            Err(_) => return Err(primary),
        }
    }
    if missing.is_empty() {
        Err(primary)
    } else {
        Ok(MissingVisionAot {
            primary,
            library: library.to_path_buf(),
            missing,
        })
    }
}

fn enrich_vision_error(
    library: &Path,
    spec: &TowerSpec,
    err: cuteafd_ffi::vision::VisionError,
) -> VisionError {
    match missing_aot_error(library, spec, err) {
        Ok(missing) => VisionError::from(missing),
        Err(primary) => VisionError::Native(primary),
    }
}

/// Shared diagnostic wrapper around [`NativeVision::required`] for both coordinator
/// (`still.rs` and family media loaders) and Spark worker (`worker.rs`) vision startup.
///
/// Always preserves the underlying `NativeVision::required` failure as the primary diagnostic,
/// and appends vision AOT rebuild guidance ONLY when the native query itself failed (never
/// library load, missing symbol, or Rust-side descriptor validation) AND the loaded library
/// explicitly reports one or more required entries absent via `cuteafd_vision_attention_has_entry`.
pub fn required_ledger(
    library: &Path,
    spec: &TowerSpec,
) -> anyhow::Result<VisionLedger> {
    match NativeVision::required(library, &spec.native) {
        Ok(ledger) => Ok(ledger),
        Err(err) => match missing_aot_error(library, spec, err) {
            Ok(missing) => Err(VisionError::from(missing).into()),
            Err(primary) => Err(primary.into()),
        },
    }
}

fn axial_frequency(index: usize, frequencies: usize) -> f32 {
    1.0f32 / 10000f32.powf(index as f32 / frequencies as f32)
}

/// Matches the CPU reference's f64 rescale followed by f32 normalize, without FMA.
pub fn normalization_parameters(config:&cuteafd_loader_io::media::ProcessorConfig) -> Arc<[f32;768]> {
    Arc::new(config.normalization_parameters())
}
/// Legacy callers keep their name and byte-identical LUT. PE uses the same
/// bounded parameter storage, with its declared per-family interpretation.
pub fn normalization_lut(config:&cuteafd_loader_io::media::ProcessorConfig) -> Arc<[f32;768]> {
    normalization_parameters(config)
}

pub struct VitRuntime {
    native: NativeVision,
    pub spec: TowerSpec,
}
impl VitRuntime {
    fn prepare(spec: TowerSpec, library: &Path, device: i32, admitted: u64) -> Result<Self> {
        spec.validate_constants()?;
        let native = NativeVision::prepare(library, &spec.native, device, admitted, cuteafd_ffi::memory_ledger::MediaTags::new("media/vision"))
            .map_err(|err| enrich_vision_error(library, &spec, err))?;
        Ok(Self { native, spec })
    }
    fn weight_arena(&self) -> Result<usize> {
        let address = self.native.weight_arena()?;
        self.spec.validate_constants()?;
        for region in self.spec.constant_regions() {
            self.native.upload_range(region.offset, &region.bytes)?;
        }
        Ok(address)
    }
    /// `admitted_bytes` comes from the placement memory ledger, not cudaMemGetInfo.
    pub fn load(mut spec: TowerSpec, library: &Path, device: i32, admitted_bytes: u64) -> Result<Self> {
        spec.validate_constants()?;
        let required = NativeVision::required(library, &spec.native)
            .map_err(|err| enrich_vision_error(library, &spec, err))?;
        if required.total_bytes() > admitted_bytes {
            return Err(VisionError::Unsupported(format!(
                "tower admission needs {} bytes, got {admitted_bytes}",
                required.total_bytes()
            )));
        }
        let probe = media_census::Probe::vision(device);
        probe.mark("before_vision_prepare", Some(admitted_bytes));
        let mut native = NativeVision::prepare(
            library,
            &spec.native,
            device,
            admitted_bytes,
            cuteafd_ffi::memory_ledger::MediaTags::new("media/vision"),
        )
        .map_err(|err| enrich_vision_error(library, &spec, err))?;
        probe.mark("after_vision_prepare", Some(admitted_bytes));
        // Zero-initialize the device arena once so alignment padding matches
        // `vec![0u8; weight_bytes]`, then stream weights in bounded host chunks.
        let _ = native.weight_arena()?;
        spec.stream_weights(TowerSpec::UPLOAD_CHUNK_BYTES, |offset, bytes| {
            native.upload_range(offset, bytes).map_err(VisionError::from)
        })?;
        native.commit_weights()?;
        probe.mark("after_vision_upload", Some(admitted_bytes));
        spec.release_upload_sources();
        Ok(Self { native, spec })
    }
    pub fn encode_into(
        &mut self,
        rgb: &[u8],
        grid: [usize; 2],
        lut: &[f32; 768],
        output: &mut [u16],
    ) -> Result<()> {
        self.native.encode_into(rgb, grid, lut, output)?;
        Ok(())
    }
    pub fn ledger(&self) -> Result<VisionLedger> {
        Ok(self.native.ledger()?)
    }
    pub fn supports_batch(&self) -> bool { self.native.supports_batch() }
    /// One batched owner turn: pack every image's RGB and output contiguously.
    fn encode_batch(&mut self, jobs: Vec<EncodeJob>) -> Result<Vec<u16>> {
        let lut = jobs.first().map(|job| job.lut.clone())
            .ok_or_else(|| VisionError::Unsupported("empty vision batch".into()))?;
        if jobs.iter().any(|job| *job.lut != *lut) {
            return Err(VisionError::Unsupported("vision batch mixes normalization tables".into()));
        }
        let rgb: Vec<u8> = jobs.iter().flat_map(|job| job.rgb.iter().copied()).collect();
        let grids: Vec<[usize; 2]> = jobs.iter().map(|job| job.grid).collect();
        let mut output: Vec<u16> = vec![0; jobs.iter().map(|job| job.output.len()).sum()];
        self.native.encode_batch_into(&rgb, &grids, &lut, &mut output)?;
        Ok(output)
    }
}

pub struct EncodeJob {
    pub rgb: Arc<[u8]>,
    pub grid: [usize; 2],
    pub pixels: Option<cuteafd_core::media::ImagePixels>,
    pub lut: Arc<[f32; 768]>,
    pub output: Vec<u16>,
}
pub struct EncoderTicket {
    result: mpsc::Receiver<Result<Vec<u16>>>,
    encode_ns: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
}
impl EncoderTicket {
    /// Published by the owner before its completed features, excluding queue/poll delays.
    pub fn encode_ms(&self) -> f64 { self.encode_ns.load(Ordering::Acquire) as f64 / 1_000_000.0 }
    /// Blocking consumer for offline qualification only. Schedulers use poll.
    pub fn wait(self) -> Result<Vec<u16>> {
        self.result.recv().map_err(|_| VisionError::Unavailable)?
    }
    pub fn poll(&self) -> Result<Option<Vec<u16>>> {
        match self.result.try_recv() {
            Ok(result) => result.map(Some),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => Err(VisionError::Unavailable),
        }
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}
impl Drop for EncoderTicket {
    fn drop(&mut self) {
        self.cancel();
    }
}
enum EncoderJob {
    Vision(EncodeJob),
    LingClip(ling::ClipJob),
    /// Several stills in one owner turn (towers with `NativeVision::supports_batch`):
    /// the reply packs each image's rows in order.
    VisionBatch(Vec<EncodeJob>),
    Audio(audio::AudioEncodeJob),
}
struct Work {
    job: EncoderJob,
    reply: mpsc::SyncSender<Result<Vec<u16>>>,
    encode_ns: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
}
struct OwnerPanicHealth<'a>(&'a AtomicBool);
impl Drop for OwnerPanicHealth<'_> {
    fn drop(&mut self) {
        if thread::panicking() { self.0.store(false, Ordering::Release); }
    }
}

struct OwnerHealth(Arc<AtomicBool>);
impl Drop for OwnerHealth {
    fn drop(&mut self) { self.0.store(false, Ordering::Release); }
}

fn terminal_encode_failure(result: &Result<Vec<u16>>) -> bool {
    let Err(error) = result else { return false };
    anyhow::Chain::new(error).any(|cause| {
        matches!(cause.downcast_ref::<VisionError>(), Some(VisionError::Unavailable))
            || matches!(cause.downcast_ref::<cuteafd_ffi::vision::VisionError>(),
                Some(cuteafd_ffi::vision::VisionError::Native(_) | cuteafd_ffi::vision::VisionError::Runtime(_)))
            || matches!(cause.downcast_ref::<cuteafd_ffi::audio::AudioError>(),
                Some(cuteafd_ffi::audio::AudioError::Native(_)))
    })
}

fn reply_encode(healthy: &AtomicBool, reply: &mpsc::SyncSender<Result<Vec<u16>>>, result: Result<Vec<u16>>) -> bool {
    let terminal = terminal_encode_failure(&result);
    if terminal { healthy.store(false, Ordering::Release); }
    let _ = reply.send(result);
    terminal
}

/// Check cancellation after acquiring the turn; measure only the encode itself.
fn encode_live<T>(cancelled: &AtomicBool, encode_ns: &AtomicU64, encode: impl FnOnce() -> Result<T>) -> Result<T> {
    if cancelled.load(Ordering::Acquire) { return Err(VisionError::Cancelled); }
    let started = std::time::Instant::now();
    let result = encode();
    encode_ns.fetch_add(started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64, Ordering::Release);
    result.and_then(|output| if cancelled.load(Ordering::Acquire) { Err(VisionError::Cancelled) } else { Ok(output) })
}

/// Bounded shared media queue, one clip/image at a time. CUDA stays on this thread.
/// Dropping the service closes admission, drains accepted jobs and joins owner.
pub struct EncoderService {
    queue: Option<mpsc::SyncSender<Work>>,
    owner: Option<Arc<push::OwnerThread>>,
    pub ledger: VisionLedger,
    pub audio_ledger: Option<cuteafd_ffi::audio::AudioLedger>,
    audio_geometry: Option<cuteafd_core::media::AudioTokenGeometry>,
    healthy: Arc<AtomicBool>,
    turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
    /// The resident tower accepts batched stills (`submit_batch`).
    batch: bool,
}
impl EncoderService {
    pub fn start(
        spec: TowerSpec,
        library: PathBuf,
        device: i32,
        admitted_bytes: u64,
    ) -> Result<Self> {
        Self::start_with_audio(spec, library, device, admitted_bytes, None)
    }
    /// Audio is optional: `None` allocates no audio weights, scratch or owner.
    /// Both towers share this service's one CUDA thread and bounded queue.
    pub fn start_with_audio(
        spec: TowerSpec,
        library: PathBuf,
        device: i32,
        admitted_bytes: u64,
        audio: Option<audio::AudioOwnerConfig>,
    ) -> Result<Self> {
        Self::start_media(Some((spec, admitted_bytes)), library, device, audio, false, None).map(|(service, _)| service)
    }
    /// Audio-only deployment keeps the same owner/queue, without vision weights.
    pub fn start_audio(
        library: PathBuf,
        device: i32,
        audio: audio::AudioOwnerConfig,
    ) -> Result<Self> {
        Self::start_media(None, library, device, Some(audio), false, None).map(|(service, _)| service)
    }
    /// Coordinator-only deferred load. Spark owners retain the existing mount startup.
    pub fn start_coordinator(
        snapshot: &Path, vision: Option<(TowerSpec, u64)>, library: PathBuf, device: i32,
        audio: Option<audio::AudioOwnerConfig>, turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
    ) -> anyhow::Result<(Self, push::Contribution)> {
        use crate::shared::experts::rtx::push::{PushPolicy, PushStartupError};
        let defer = PushPolicy::for_snapshot(snapshot)? == PushPolicy::Required;
        Self::start_media(vision, library, device, audio, defer, turn)
            .map_err(|error| PushStartupError::Planning(error.into()).into())
    }
    fn start_media(
        vision: Option<(TowerSpec, u64)>,
        library: PathBuf,
        device: i32,
        audio: Option<audio::AudioOwnerConfig>,
        defer: bool,
        turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
    ) -> Result<(Self, push::Contribution)> {
        // Query and admit every enabled component before either allocates.
        if let Some((spec, admitted)) = &vision {
            let required = NativeVision::required(&library, &spec.native)
                .map_err(|err| enrich_vision_error(&library, spec, err))?
                .total_bytes();
            if required > *admitted {
                return Err(VisionError::Unsupported(format!("vision admission needs {required}, got {admitted}")));
            }
        }
        if let Some(config) = &audio {
            let required = config.required_bytes(&library)?;
            if required > config.admitted_bytes() {
                return Err(VisionError::Unsupported(format!("audio admission needs {required}, got {}", config.admitted_bytes())));
            }
        }
        let vision_plan = defer.then(|| vision.as_ref().map(|(spec, _)| spec.clone())).flatten();
        let batch = vision.as_ref().is_some_and(|(spec, _)| spec.native.tower.is_some_and(|tower| tower.projection_order == 3));
        let pcm_plan = defer.then(|| audio.as_ref().and_then(|config| match config {
            audio::AudioOwnerConfig::Pcm { spec, .. } => Some(spec.clone()), _ => None,
        })).flatten();
        let mimo_plan = defer.then(|| audio.as_ref().and_then(|config| match config {
            audio::AudioOwnerConfig::Mimo { spec, .. } => Some(spec.clone()), _ => None,
        })).flatten();
        let (commit, committed) = mpsc::channel();
        let (ack, acknowledgement) = mpsc::sync_channel(1);
        let audio_geometry = audio.as_ref().map(audio::AudioOwnerConfig::geometry);
        let (queue, jobs) = mpsc::sync_channel::<Work>(2);
        let (ready, readiness) = mpsc::sync_channel(1);
        let healthy = Arc::new(AtomicBool::new(false));
        let owner_health = healthy.clone();
        let owner_turn = turn.clone();
        let owner = thread::Builder::new()
            .name("media-owner".into())
            .spawn(move || {
                let _health = OwnerHealth(owner_health.clone());
                let turn = owner_turn;
                // Query in the allocating owner/context, before loading either tower.
                let vision_bytes = vision.as_ref().map_or(0, |(_, bytes)| *bytes);
                let audio_bytes = audio.as_ref().map_or(0, |config| config.admitted_bytes());
                let preflight = vision_bytes.checked_add(audio_bytes)
                    .ok_or_else(|| VisionError::Unsupported("media reservation overflow".into()))
                    .and_then(|required| worker::check_cuda_room(&library, device, required)
                        .map_err(|error| VisionError::Unsupported(error.to_string())));
                if let Err(error) = preflight {
                    let _ = ready.send(Err(error));
                    return;
                }
                let mut runtime = match vision.map(|(spec, admitted)| if defer { VitRuntime::prepare(spec, &library, device, admitted) } else { VitRuntime::load(spec, &library, device, admitted) }).transpose() {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let ledger = match runtime.as_ref().map(VitRuntime::ledger).transpose() {
                    Ok(value) => value.unwrap_or_default(),
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let mut audio_runtime = match audio.map(|config| if defer { audio::AudioRuntime::prepare(config, &library, device) } else { audio::AudioRuntime::load(config, &library, device) }).transpose() {
                    Ok(runtime) => runtime,
                    Err(error) => { let _ = ready.send(Err(error)); return; }
                };
                let audio_ledger = match audio_runtime.as_ref().map(audio::AudioRuntime::ledger).transpose() {
                    Ok(ledger) => ledger,
                    Err(error) => { let _ = ready.send(Err(error)); return; }
                };
                let arenas = if defer {
                    (|| -> Result<_> { Ok((runtime.as_ref().map(VitRuntime::weight_arena).transpose()?,
                        audio_runtime.as_ref().map(audio::AudioRuntime::weight_arena).transpose()?.flatten())) })()
                } else { Ok((None, None)) };
                let (vision_arena, pcm_arena) = match arenas {
                    Ok(arenas) => arenas,
                    Err(error) => { let _ = ready.send(Err(error)); return; }
                };
                if !defer { owner_health.store(true, Ordering::Release); }
                if ready.send(Ok((ledger, audio_ledger, vision_arena, pcm_arena))).is_err() { return; }
                if defer {
                    if committed.recv() != Ok(true) {
                        if let Err(error) = worker::drain_external_weights(&library, device) {
                            tracing::error!(%error, "quarantining cancelled media arenas after failed device drain");
                            // Retain native owners AND their libraries when queued writes cannot be proven drained.
                            std::mem::forget(runtime);
                            std::mem::forget(audio_runtime);
                        }
                        return;
                    }
                    let result = (|| -> Result<()> {
                        if let Some(runtime) = runtime.as_mut() {
                            runtime.native.commit_weights()?;
                            runtime.spec.release_upload_sources();
                        }
                        if let Some(runtime) = audio_runtime.as_mut() { runtime.commit_weights()?; }
                        Ok(())
                    })();
                    if result.is_ok() { owner_health.store(true, Ordering::Release); }
                    let failed = result.is_err();
                    if ack.send(result).is_err() || failed { return; }
                }
                while let Ok(work) = jobs.recv() {
                    if work.cancelled.load(Ordering::Acquire) {
                        let _ = work.reply.send(Err(VisionError::Cancelled));
                        continue;
                    }
                    let acquire = || turn.as_deref().map(crate::shared::gpu_turn::GpuTurn::media);
                    let mut guard = acquire();
                    // The native owners unwind before the turn if an encode fails or panics.
                    let (mut vision, mut audio) = (runtime.take(), audio_runtime.take());
                    let _panic_health = OwnerPanicHealth(&owner_health);
                    let result = if guard.as_ref().is_some_and(|turn| turn.closed) {
                        Err(VisionError::Unavailable)
                    } else {
                        match work.job {
                            EncoderJob::LingClip(job) => job.encode(vision.as_mut(), &work.cancelled, &work.encode_ns, || {
                                // Only between drained grids. Keep the guard outside
                                // both native owners for terminal errors and unwinding.
                                drop(guard.take());
                                guard = acquire();
                                !guard.as_ref().is_some_and(|turn| turn.closed)
                            }, &owner_health),
                            EncoderJob::Vision(mut job) => encode_live(&work.cancelled, &work.encode_ns, || match vision.as_mut() {
                                Some(runtime) => match job.pixels {
                                    Some(pixels) => runtime.native.encode_pixels_into(&job.rgb,job.grid,pixels,&job.lut,&mut job.output).map_err(VisionError::from),
                                    None => runtime.encode_into(&job.rgb,job.grid,&job.lut,&mut job.output),
                                }.map(|()| job.output),
                                None => Err(VisionError::Unsupported("vision encoder is not loaded".into())),
                            }),
                            EncoderJob::VisionBatch(jobs) => encode_live(&work.cancelled, &work.encode_ns, || match vision.as_mut() {
                                Some(runtime) => runtime.encode_batch(jobs),
                                None => Err(VisionError::Unsupported("vision encoder is not loaded".into())),
                            }),
                            EncoderJob::Audio(job) => encode_live(&work.cancelled, &work.encode_ns, || match audio.as_mut() {
                                Some(runtime) => runtime.encode(job),
                                None => Err(VisionError::Unsupported("audio encoder is not loaded".into())),
                            }),
                        }
                    };
                    if let Err(ref error) = result {
                        tracing::debug!(%error, "media job failed");
                    }
                    // CUDA errors poison this owner: queued tickets fail closed.
                    if reply_encode(&owner_health, &work.reply, result) { return; }
                    (runtime, audio_runtime) = (vision, audio);
                }
                let _turn = turn.as_deref().map(crate::shared::gpu_turn::GpuTurn::media);
                owner_health.store(false, Ordering::Release);
                drop((runtime, audio_runtime));
            })?;
        match readiness.recv() {
            Ok(Ok((ledger, audio_ledger, vision_arena, pcm_arena))) => {
                let owner = Arc::new(push::OwnerThread::coordinator(owner, commit.clone(), healthy.clone(), turn.clone()));
                let contribution = push::Contribution::prepare(device, vision_plan.as_ref().zip(vision_arena),
                    pcm_plan.as_ref().zip(pcm_arena), mimo_plan.as_ref().zip(pcm_arena), defer.then_some((commit, acknowledgement, owner.clone())))
                    .map_err(|error| VisionError::Unsupported(error.to_string()))?;
                Ok((Self {
                queue: Some(queue),
                owner: Some(owner),
                ledger,
                audio_ledger,
                audio_geometry,
                healthy,
                turn,
                batch,
            }, contribution))
            },
            Ok(Err(error)) => {
                drop(queue);
                let _ = owner.join();
                Err(error)
            }
            Err(_) => {
                drop(queue);
                let _ = owner.join();
                Err(VisionError::Unavailable)
            }
        }
    }
    pub fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.owner.as_ref().is_some_and(|owner| !owner.is_finished())
    }
    pub fn health_handle(&self) -> Arc<AtomicBool> { self.healthy.clone() }
    pub fn gpu_turn(&self) -> Option<Arc<crate::shared::gpu_turn::GpuTurn>> { self.turn.clone() }
    pub fn submit(&self, job: EncodeJob) -> Result<EncoderTicket> {
        self.submit_job(EncoderJob::Vision(job))
    }
    /// Several stills as one owner job; the result packs their rows in order.
    pub fn submit_batch(&self, jobs: Vec<EncodeJob>) -> Result<EncoderTicket> {
        if !(1..=cuteafd_ffi::vision::NativeVision::MAX_BATCH).contains(&jobs.len()) {
            return Err(VisionError::Unsupported("vision batch size outside 1..=8".into()));
        }
        self.submit_job(EncoderJob::VisionBatch(jobs))
    }
    pub fn supports_batch(&self) -> bool { self.batch }
    pub fn audio_geometry(&self) -> Option<cuteafd_core::media::AudioTokenGeometry> { self.audio_geometry }
    pub fn submit_audio(&self, job: audio::AudioEncodeJob) -> Result<EncoderTicket> {
        if self.audio_ledger.is_none() {
            return Err(VisionError::Unsupported("audio encoder is not loaded".into()));
        }
        // Official padded multi-clip batches changed 16-20 RVQ codes in probes.
        // One complete clip per encode matches tokenize_audio_batch([mel]) and
        // keeps audio identities independent of request/batch composition.
        self.submit_job(EncoderJob::Audio(job))
    }
    fn submit_job(&self, job: EncoderJob) -> Result<EncoderTicket> {
        if !self.healthy() { return Err(VisionError::Unavailable); }
        let (reply, result) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let encode_ns = Arc::new(AtomicU64::new(0));
        let work = Work {
            job,
            reply,
            encode_ns: encode_ns.clone(),
            cancelled: cancelled.clone(),
        };
        self.queue
            .as_ref()
            .ok_or(VisionError::Unavailable)?
            .try_send(work)
            .map_err(|e| match e {
                mpsc::TrySendError::Full(_) => VisionError::QueueFull,
                mpsc::TrySendError::Disconnected(_) => VisionError::Unavailable,
            })?;
        Ok(EncoderTicket { result, encode_ns, cancelled })
    }
}
impl Drop for EncoderService {
    fn drop(&mut self) {
        self.healthy.store(false, Ordering::Release);
        self.queue.take();
        self.owner.take();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn muse_axial_frequencies_match_official_torch_cpu_bytes() {
        let fixture = include_str!("../../../../../scripts/tests/fixtures/muse-vision-inv-freq.txt");
        let expected = fixture.lines().map(|line| u32::from_str_radix(line, 16).unwrap()).collect::<Vec<_>>();
        assert_eq!(expected.len(), 24);
        assert_eq!((0..24).map(|i| super::axial_frequency(i, 24).to_bits()).collect::<Vec<_>>(), expected);
    }
    use super::*;

    pub(super) fn assert_ctypes_spec(snapshot: &Path, family: &str, tower: &TowerSpec) {
        let spec = &tower.native;
        let mut values = vec![spec.abi_version as u64, spec.max_tokens as u64,
            spec.output_width as u64, spec.reserved as u64, spec.weight_bytes,
            spec.patch, spec.merger_norm, spec.merger_fc1, spec.merger_fc2, spec.inv_freq,
            spec.hidden as u64, spec.depth as u64, spec.heads as u64, spec.kv_heads as u64,
            spec.head_dim as u64, spec.intermediate as u64, spec.patch_size as u64,
            spec.merger_width as u64, spec.norm_eps.to_bits() as u64,
            spec.geometry_reserved as u64, spec.patch_bias, spec.pos_embed,
            spec.merger_norm_bias, spec.merger_fc1_bias, spec.merger_fc2_bias];
        values.extend(spec.merger_extra);
        for block in &spec.blocks {
            values.extend([block.qkv, block.qkv_bias, block.proj, block.proj_bias,
                block.gate_up, block.gate_up_bias, block.down, block.down_bias,
                block.norm1, block.norm2, block.key0_bias,
                block.window as u64, block.column_order as u64]);
        }
        for layer in [&spec.norm1_bias, &spec.norm2_bias, &spec.q_norm, &spec.k_norm] {
            assert_eq!(layer.len(), spec.depth as usize);
            values.extend(layer);
        }
        // Cargo's CPU-only gate needs no Python. The script gate additionally
        // executes each real ctypes packer over these same header-only fixtures.
        if let Some(python) = std::env::var_os("CUTEAFD_MEDIA_PARITY_PYTHON") {
            let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
            let prefix = if family == "mimo_v2" { "visual." } else { "model.visual." };
            let placements: BTreeMap<_, _> = tower.reads.iter().map(|read| (
                read.metadata.name.strip_prefix(prefix).unwrap(),
                (read.destination, read.transform.resident_bytes(&read.metadata).unwrap() as u64)
            )).collect();
            let output = std::process::Command::new(python)
                .args(["-c", "import importlib.util,json,sys; p=sys.argv[1]; s=importlib.util.spec_from_file_location('parity',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(json.dumps(m.packed_spec_fields(sys.argv[2],sys.argv[3],json.loads(sys.argv[4]))))"])
                .arg(root.join("scripts/tests/test_qwen_vision_gate.py"))
                .arg(snapshot).arg(family).arg(serde_json::to_string(&placements).unwrap()).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let ctypes: Vec<u64> = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(values, ctypes, "Rust/ctypes tower spec differs for {family}");
        }
    }

    #[test]
    fn cancellation_while_waiting_skips_cuda_and_encode_timing() {
        let turn = crate::shared::gpu_turn::GpuTurn::new();
        let cancelled = AtomicBool::new(false);
        let encode_ns = AtomicU64::new(0);
        // Simulate cancellation after admission but before the waiting owner can encode.
        assert!(!cancelled.load(Ordering::Acquire));
        cancelled.store(true, Ordering::Release);
        let _media = turn.media();
        let result = encode_live(&cancelled, &encode_ns, || -> Result<()> { panic!("cancelled job reached CUDA") });
        assert!(matches!(result, Err(VisionError::Cancelled)));
        assert_eq!(encode_ns.load(Ordering::Acquire), 0);
    }

    #[test]
    fn owner_exit_and_panic_publish_health_without_scheduler_polling() {
        for panic in [false, true] {
            let health = Arc::new(AtomicBool::new(true));
            let observed = health.clone();
            let owner = thread::spawn(move || {
                let _health = OwnerHealth(health);
                if panic { panic!("injected vision owner failure"); }
            });
            assert_eq!(owner.join().is_err(), panic);
            assert!(!observed.load(Ordering::Acquire));
        }
    }
    #[test]
    fn only_terminal_native_errors_poison_owner_before_reply() {
        for error in [VisionError::QueueFull, VisionError::Cancelled,
            VisionError::Native(cuteafd_ffi::vision::VisionError::InvalidInput("bad grid")),
            VisionError::AudioNative(cuteafd_ffi::audio::AudioError::InvalidInput("bad PCM"))] {
            assert!(!terminal_encode_failure(&Err(error)));
        }
        for error in [VisionError::Unavailable,
            VisionError::Native(cuteafd_ffi::vision::check_for_test(1).unwrap_err()),
            VisionError::Native(cuteafd_ffi::vision::VisionError::Runtime("CUDA failure".into())),
            VisionError::AudioNative(cuteafd_ffi::audio::check_for_test(1).unwrap_err()),
            VisionError::AudioNative(cuteafd_ffi::pcm_audio::check_for_test(1).unwrap_err())] {
            assert!(terminal_encode_failure(&Err(error)));
        }
    }
    #[test]
    fn terminal_reply_publishes_unhealthy_and_disconnects_queued_tickets() {
        let healthy = Arc::new(AtomicBool::new(true));
        let owner_health = healthy.clone();
        let (reply, result) = mpsc::sync_channel(0);
        let (queued_reply, queued_result) = mpsc::sync_channel(1);
        let owner = thread::spawn(move || {
            let _health = OwnerHealth(owner_health.clone());
            assert!(reply_encode(&owner_health, &reply, Err(VisionError::Native(
                cuteafd_ffi::vision::check_for_test(1).unwrap_err()))));
            drop(queued_reply);
        });
        assert!(matches!(result.recv().unwrap(), Err(VisionError::Native(_))));
        assert!(!healthy.load(Ordering::Acquire));
        let queued = EncoderTicket { result: queued_result, encode_ns: Arc::new(AtomicU64::new(0)), cancelled: Arc::new(AtomicBool::new(false)) };
        owner.join().unwrap();
        assert!(matches!(queued.poll(), Err(VisionError::Unavailable)));

        for error in [VisionError::QueueFull, VisionError::Cancelled] {
            healthy.store(true, Ordering::Release);
            let (reply, result) = mpsc::sync_channel(1);
            assert!(!reply_encode(&healthy, &reply, Err(error)));
            assert!(result.recv().unwrap().is_err());
            assert!(healthy.load(Ordering::Acquire));
        }
    }
    #[test]
    fn shared_queue_orders_modalities_and_rejects_disabled_audio() {
        let (queue, jobs) = mpsc::sync_channel(2);
        let mut service = EncoderService { queue: Some(queue), owner: None,
            ledger: Default::default(), audio_ledger: None, audio_geometry: None,
            healthy: Arc::new(AtomicBool::new(true)), turn: None, batch: false };
        let audio_job = || audio::AudioEncodeJob { pcm: vec![0.0; 481].into(),
            output: vec![0; 4096], fp32_scratch: vec![0.0; 4096] };
        assert!(matches!(service.submit_audio(audio_job()), Err(VisionError::Unsupported(_))));
        service.audio_ledger = Some(Default::default());
        service.audio_geometry = Some(cuteafd_core::media::AudioTokenGeometry::MimoRvq);
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = observed.clone();
        let (gate, wait) = mpsc::sync_channel(0);
        service.owner = Some(push::OwnerThread::mock(thread::spawn(move || {
            wait.recv().unwrap();
            while let Ok(work) = jobs.recv() {
                let (kind, output) = match work.job {
                    EncoderJob::Vision(job) => ("vision", job.output),
                    EncoderJob::LingClip(job) => ("vision", job.output),
                    EncoderJob::VisionBatch(jobs) => ("vision", jobs.into_iter().flat_map(|job| job.output).collect()),
                    EncoderJob::Audio(job) => ("audio", job.output),
                };
                seen.lock().unwrap().push(kind);
                let _ = work.reply.send(if work.cancelled.load(Ordering::Acquire) {
                    Err(VisionError::Cancelled)
                } else { Ok(output) });
            }
        })));
        let image = service.submit(EncodeJob { rgb: vec![0; 3072].into(), grid: [2,2], pixels: None,
            lut: Arc::new([0.0; 768]), output: vec![0; 4096] }).unwrap();
        let audio = service.submit_audio(audio_job()).unwrap();
        assert!(matches!(service.submit_audio(audio_job()), Err(VisionError::QueueFull)));
        audio.cancel();
        gate.send(()).unwrap();
        assert!(image.result.recv().unwrap().is_ok());
        assert!(matches!(audio.result.recv().unwrap(), Err(VisionError::Cancelled)));
        drop(service);
        assert_eq!(*observed.lock().unwrap(), ["vision", "audio"]);
    }
    #[test]
    fn reject_unimplemented_geometry_before_weights() {
        let cfg = MimoConfig {
            model_type: "mimo_v2".into(),
            hidden_size: 4096,
            vision_config: MimoVisionConfig {
                depth: 28,
                hidden_size: 1280,
                intermediate_size: 4608,
                num_heads: 32,
                num_key_value_heads: 8,
                out_hidden_size: 4096,
                patch_size: 16,
                temporal_patch_size: 2,
                spatial_merge_size: 2,
                qk_channels: 64,
                rms_norm_eps: 1e-6,
                hidden_act: "silu".into(),
                fullatt_block_indexes: vec![0, 9, 18, 27],
                vit_window_attn_types: vec![0; 28],
                visual_token_window_size: 64,
                use_sink: true,
            },
        };
        assert!(cfg.validate(4096).is_ok());
        assert!(cfg.validate(4097).is_err());
        let mut pro = cfg.clone();
        pro.hidden_size = 6144;
        pro.vision_config.out_hidden_size = 6144;
        assert!(pro.validate(4096).is_ok());
        pro.vision_config.qk_channels = 72;
        assert!(pro
            .validate(4096)
            .unwrap_err()
            .to_string()
            .contains("qk_channels"));
    }
    fn sparse_snapshot(width: usize) -> tempfile::TempDir {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let config = serde_json::json!({"model_type":"mimo_v2","hidden_size":width,"vision_config":{
            "depth":28,"hidden_size":1280,"intermediate_size":4608,"num_heads":32,"num_key_value_heads":8,
            "out_hidden_size":width,"patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
            "hidden_act":"silu","fullatt_block_indexes":[0,9,18,27],"vit_window_attn_types":[-1,0,0,0,0,1,1,1,1,-1,0,0,0,0,1,1,1,1,-1,0,0,0,0,1,1,1,1,-1],
            "visual_token_window_size":64,"use_sink":true}});
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let mut header = serde_json::Map::new();
        let mut end = 0u64;
        let mut add = |name: String, shape: Vec<usize>| {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(
                format!("visual.{name}"),
                serde_json::json!({"dtype":"BF16","shape":shape,"data_offsets":[start,end]}),
            );
        };
        add("patch_embed.proj.weight".into(), vec![1280, 3, 2, 16, 16]);
        for i in 0..28 {
            for (name, shape) in [
                ("attn.qkv.weight", vec![3072, 1280]),
                ("attn.qkv.bias", vec![3072]),
                ("attn.proj.weight", vec![1280, 2048]),
                ("attn.proj.bias", vec![1280]),
                ("mlp.gate_proj.weight", vec![4608, 1280]),
                ("mlp.up_proj.weight", vec![4608, 1280]),
                ("mlp.gate_proj.bias", vec![4608]),
                ("mlp.up_proj.bias", vec![4608]),
                ("mlp.down_proj.weight", vec![1280, 4608]),
                ("mlp.down_proj.bias", vec![1280]),
                ("norm1.weight", vec![1280]),
                ("norm2.weight", vec![1280]),
            ] {
                add(format!("blocks.{i}.{name}"), shape);
            }
            if ![0, 9, 18, 27].contains(&i) {
                add(format!("blocks.{i}.attn.sinks"), vec![32]);
            }
        }
        add("merger.ln_q.weight".into(), vec![1280]);
        add("merger.mlp.0.weight".into(), vec![5120, 5120]);
        add("merger.mlp.2.weight".into(), vec![width, 5120]);
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(dir.path().join("vision.safetensors")).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(8 + bytes.len() as u64 + end).unwrap();
        let mut map = serde_json::Map::new();
        for name in header.keys() {
            map.insert(name.clone(), serde_json::json!("vision.safetensors"));
        }
        map.insert(
            "model.unread_lm.weight".into(),
            serde_json::json!("absent-lm-shard.safetensors"),
        );
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":map})).unwrap(),
        )
        .unwrap();
        dir
    }
    #[test]
    fn tower_plan_fuses_gate_up_and_never_opens_lm_payload() {
        for width in [4096, 6144] {
            let snapshot = sparse_snapshot(width);
            let tower = TowerSpec::mimo(snapshot.path(), 4096).unwrap();
            assert_ctypes_spec(snapshot.path(), "mimo_v2", &tower);
            push::tests::assert_vision_plan(snapshot.path(), &tower);
            assert_eq!(tower.native.output_width, width as u32);
            assert_eq!(
                tower.native.weight_bytes,
                1_458_170_944 + (width as u64 - 4096) * 5120 * 2
            );
            assert_eq!(tower.native.blocks[0].key0_bias, NO_VISION_OFFSET);
            assert_eq!(tower.native.blocks[5].column_order, 1);
            for i in 0..28 {
                let gate = tower
                    .reads
                    .iter()
                    .find(|r| r.metadata.name == format!("visual.blocks.{i}.mlp.gate_proj.weight"))
                    .unwrap();
                let up = tower
                    .reads
                    .iter()
                    .find(|r| r.metadata.name == format!("visual.blocks.{i}.mlp.up_proj.weight"))
                    .unwrap();
                assert_eq!(
                    up.destination,
                    gate.destination + gate.metadata.byte_length as usize
                );
                assert_eq!(tower.native.blocks[i].gate_up, gate.destination as u64);
            }
            let config = snapshot.path().join("config.json");
            let mut cfg: serde_json::Value =
                cuteafd_loader_io::read_json_file(&config).unwrap();
            cfg["vision_config"]["patch_size"] = serde_json::json!(14);
            std::fs::write(config, serde_json::to_vec(&cfg).unwrap()).unwrap();
            assert!(TowerSpec::mimo(snapshot.path(), 4096)
                .unwrap_err()
                .to_string()
                .contains("patch_size"));
        }
    }
    #[test]
    fn vector_loading_uses_absolute_extent_and_fp32_bits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.bin");
        std::fs::write(&path, [0, 0, 0, 0, 0x80, 0x3f, 0x00, 0xc0]).unwrap();
        let spec = TowerSpec {
            native: VisionSpec {
                weight_bytes: 256,
                inv_freq: 128,
                ..Default::default()
            },
            reads: vec![TensorRead {
                path,
                metadata: SafetensorsTensorMetadata {
                    name: "test".into(),
                    dtype: DType::Bf16,
                    shape: vec![2],
                    byte_offset: 4,
                    byte_length: 4,
                },
                destination: 0,
                transform: ReadTransform::Bf16ToF32,
            }],
            constants:vec![ConstantRegion::fp32("rotary.inv_freq",128,[1.0],"one float","fixture")],
            ling_fitq: None, family: None,
        };
        let arena = spec.load_weights().unwrap();
        assert_eq!(&arena[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&arena[4..8], &(-2.0f32).to_le_bytes());
        assert_eq!(&arena[128..132], &1.0f32.to_le_bytes());
    }
    #[test]
    fn stream_weights_matches_full_arena_across_transforms_and_bounds_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        let mut payload = Vec::new();
        // Direct: 32 bytes at offset 0
        let direct_bytes: Vec<u8> = (0u8..32).collect();
        payload.extend_from_slice(&direct_bytes);
        // Bf16ToF32: 12 bf16 elements (24 bytes) at offset 32 -> 48 bytes resident
        let bf16_offset = payload.len() as u64;
        for val in [1.0f32, -2.0, 0.5, 3.5, -0.25, 4.0, 8.0, -16.0, 0.125, 1.5, -3.0, 7.0] {
            let bits = (val.to_bits() >> 16) as u16;
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        // F32ToBf16: 10 f32 elements (40 bytes) at offset 56 -> 20 bytes resident
        let f32_offset = payload.len() as u64;
        for val in [1.0f32, -2.5, 0.75, 4.25, -8.5, 16.0, 0.0, -0.0, 3.14159, 65504.0] {
            payload.extend_from_slice(&val.to_le_bytes());
        }
        std::fs::write(&path, &payload).unwrap();

        let spec = TowerSpec {
            native: VisionSpec {
                weight_bytes: 256,
                inv_freq: 192,
                ..Default::default()
            },
            reads: vec![
                TensorRead {
                    path: path.clone(),
                    metadata: SafetensorsTensorMetadata {
                        name: "direct".into(),
                        dtype: DType::Bf16,
                        shape: vec![16],
                        byte_offset: 0,
                        byte_length: 32,
                    },
                    destination: 0,
                    transform: ReadTransform::Direct,
                },
                TensorRead {
                    path: path.clone(),
                    metadata: SafetensorsTensorMetadata {
                        name: "bf16_to_f32".into(),
                        dtype: DType::Bf16,
                        shape: vec![12],
                        byte_offset: bf16_offset,
                        byte_length: 24,
                    },
                    destination: 64,
                    transform: ReadTransform::Bf16ToF32,
                },
                TensorRead {
                    path,
                    metadata: SafetensorsTensorMetadata {
                        name: "f32_to_bf16".into(),
                        dtype: DType::F32,
                        shape: vec![10],
                        byte_offset: f32_offset,
                        byte_length: 40,
                    },
                    destination: 128,
                    transform: ReadTransform::F32ToBf16,
                },
            ],
            constants: vec![ConstantRegion::fp32(
                "rotary.inv_freq",
                192,
                [1.0, -3.0, 5.5],
                "three floats",
                "fixture",
            )],
            ling_fitq: None, family: None,
        };
        let expected = spec.load_weights().unwrap();
        let mut streamed = vec![0u8; spec.native.weight_bytes as usize];
        let max_chunk = 16usize;
        let mut upload_calls = 0usize;
        spec.stream_weights(max_chunk, |offset, bytes| {
            assert!(bytes.len() <= max_chunk, "chunk {} > {max_chunk}", bytes.len());
            let start = offset as usize;
            streamed[start..start + bytes.len()].copy_from_slice(bytes);
            upload_calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(streamed, expected);
        assert!(upload_calls >= 9, "expected chunked uploads, got {upload_calls}");
    }
    #[test]
    #[ignore = "requires matching CUDA container, VISION_SNAPSHOT and VISION_LIBRARY"]
    fn resident_service_load_encode_cancel_and_drain() {
        let snapshot = PathBuf::from(std::env::var("VISION_SNAPSHOT").unwrap());
        let library = PathBuf::from(std::env::var("VISION_LIBRARY").unwrap());
        let spec = TowerSpec::mimo(&snapshot, 256).unwrap();
        let ledger = NativeVision::required(&library, &spec.native).unwrap();
        // Admission is rejected before reading any of the 1.4 GiB payload.
        assert!(matches!(
            VitRuntime::load(spec.clone(), &library, 0, ledger.total_bytes() - 1),
            Err(VisionError::Unsupported(_))
        ));
        let width = spec.native.output_width as usize;
        let service = EncoderService::start(spec, library, 0, ledger.total_bytes()).unwrap();
        assert_eq!(service.ledger.device_allocations, 2);
        let lut = Arc::new(std::array::from_fn(|i| (i % 256) as f32 / 127.5 - 1.0));
        let job = |grid: [usize; 2]| EncodeJob {
            rgb: vec![113; grid[0] * grid[1] * 768].into(),
            grid,
            pixels: None,
            lut: lut.clone(),
            output: vec![0; grid[0] * grid[1] / 4 * width],
        };
        let wait = |ticket: &EncoderTicket| {
            let start = std::time::Instant::now();
            loop {
                if let Some(output) = ticket.poll().unwrap() {
                    break output;
                }
                assert!(start.elapsed() < std::time::Duration::from_secs(30));
                std::thread::yield_now();
            }
        };
        let baseline = wait(&service.submit(job([4, 4])).unwrap());
        assert!(baseline.iter().any(|v| *v != 0));
        let mut described=job([4,4]);
        described.pixels=Some(cuteafd_core::media::ImagePixels::full(64,64));
        assert_eq!(wait(&service.submit(described).unwrap()),baseline,
            "explicit full-canvas descriptor preserves the legacy encode path");
        for _ in 0..3 {
            wait(&service.submit(job([8, 4])).unwrap());
            assert_eq!(wait(&service.submit(job([4, 4])).unwrap()), baseline);
        }
        let ticket = service.submit(job([8, 4])).unwrap();
        ticket.cancel();
        // Cancellation may race completion, but owner teardown must always drain.
        drop(ticket);
        drop(service);
    }
    #[test]
    fn cancellation_is_shared_and_disconnect_is_not_pending() {
        let (send, recv) = mpsc::sync_channel(1);
        let flag = Arc::new(AtomicBool::new(false));
        let ticket = EncoderTicket {
            result: recv,
            encode_ns: Arc::new(AtomicU64::new(0)),
            cancelled: flag.clone(),
        };
        assert!(ticket.poll().unwrap().is_none());
        ticket.cancel();
        assert!(flag.load(Ordering::Acquire));
        drop(send);
        assert!(matches!(ticket.poll(), Err(VisionError::Unavailable)));
    }
}

#[cfg(test)]
mod family_builder_hook_tests {
    use super::*;
    fn read(destination: usize) -> TensorRead {
        TensorRead { path: "unread.safetensors".into(), destination, transform: ReadTransform::Direct,
            metadata: SafetensorsTensorMetadata { name: "tower.weight".into(), dtype: DType::Bf16,
                shape: vec![8], byte_offset: 0, byte_length: 16 } }
    }
    #[test]
    fn family_plan_assembly_checks_extents_without_payload_reads() {
        let native = VisionSpec { weight_bytes: 32, ..Default::default() };
        assert!(TowerSpec::from_parts(native.clone(), vec![read(0),read(16)]).is_ok());
        assert!(TowerSpec::from_parts(native.clone(), vec![read(0),read(8)]).is_err());
        assert!(TowerSpec::from_parts(native.clone(), vec![read(24)]).is_err());
        let mut bad = read(0); bad.metadata.byte_offset = u64::MAX;
        assert!(TowerSpec::from_parts(native.clone(), vec![bad]).is_err());
        let mut bad = read(0); bad.metadata.dtype = DType::F32; bad.transform = ReadTransform::Bf16ToF32;
        assert!(TowerSpec::from_parts(native.clone(), vec![bad]).is_err());
        let mut bad = read(0); bad.metadata.byte_length = 0;
        assert!(TowerSpec::from_parts(native, vec![bad]).is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn required_ledger_attaches_vision_aot_hint_only_when_entries_are_absent() {
        use cuteafd_loader_io::media::ImageFamily;

        let dir = tempfile::tempdir().unwrap();
        let compile = |stem: &str, code: &str| -> PathBuf {
            let src = dir.path().join(format!("{stem}.c"));
            let lib = dir.path().join(format!("lib{stem}.so"));
            std::fs::write(&src, code).unwrap();
            let out = std::process::Command::new("cc")
                .args(["-shared", "-fPIC"])
                .arg(&src)
                .arg("-o")
                .arg(&lib)
                .output()
                .unwrap();
            assert!(out.status.success(), "{stem}: {}", String::from_utf8_lossy(&out.stderr));
            lib
        };

        // 1a. Vision AOT disabled (`CUTEAFD_ENABLE_VISION_ATTENTION_AOT=OFF`): compile the actual
        // shipped `native/shared/src/vision_attention_stub.cc` translation unit alongside a
        // failing `cuteafd_vision_required` so the probe returns `Ok(false)` (not a symbol error).
        let native_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../native");
        let vision_stub_cc = native_root.join("shared/src/vision_attention_stub.cc");
        let native_include = native_root.join("shared/include");
        let required_fail_src = dir.path().join("required_fail_only.cc");
        let vision_aot_disabled_lib = dir.path().join("libvision_aot_disabled.so");
        std::fs::write(
            &required_fail_src,
            "#include <stdint.h>\nextern \"C\" int32_t cuteafd_vision_required(const void*, void*) { return 1; }\n",
        )
        .unwrap();
        let out = std::process::Command::new("c++")
            .args(["-shared", "-fPIC", "-std=c++17"])
            .arg("-I")
            .arg(&native_include)
            .arg(&required_fail_src)
            .arg(&vision_stub_cc)
            .arg("-o")
            .arg(&vision_aot_disabled_lib)
            .output()
            .unwrap();
        assert!(out.status.success(), "vision_aot_disabled: {}", String::from_utf8_lossy(&out.stderr));

        // 1b. Vision AOT enabled, FITQ2 vision AOT disabled
        // (`CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON`, `CUTEAFD_ENABLE_FITQ2_VISION_AOT=OFF`):
        // every base tower entry is present, while `fitq2_*` entries are absent (0).
        let missing_fitq2_aot_lib = compile(
            "missing_fitq2_aot",
            r#"
#include <stdint.h>
#include <string.h>
int32_t cuteafd_vision_required(const void *spec, void *ledger) { (void)spec; (void)ledger; return 1; }
int32_t cuteafd_vision_attention_has_entry(int32_t dim, int32_t windowed, const char *group) {
    if (!group || (windowed != 0 && windowed != 1)) return 0;
    if (windowed == 1) return (dim == 96 && strcmp(group, "muse") == 0) ? 1 : 0;
    return (dim == 72 && strcmp(group, "") == 0)
        || (dim == 64 && strcmp(group, "") == 0)
        || (dim == 64 && strcmp(group, "tower_glm54") == 0)
        || (dim == 96 && strcmp(group, "muse") == 0)
        || (dim == 128 && strcmp(group, "pixtral") == 0)
        || (dim == 64 && strcmp(group, "pe_inkling2") == 0)
        || (dim == 64 && strcmp(group, "pe_inkling2_mini") == 0)
        || (dim == 96 && strcmp(group, "pe_step5") == 0)
        || (dim == 128 && strcmp(group, "tower_kimi") == 0)
        || (dim == 80 && strcmp(group, "tower_minimax") == 0)
        || (dim == 72 && strcmp(group, "tower_hy4f") == 0)
        || (dim == 96 && strcmp(group, "tower_hy4") == 0);
}
"#,
        );
        // 1c. Partial Muse AOT library (full present, windowed absent) to verify multi-entry filtering.
        let partial_muse_aot_lib = compile(
            "partial_muse_aot",
            r#"
#include <stdint.h>
#include <string.h>
int32_t cuteafd_vision_required(const void *spec, void *ledger) { (void)spec; (void)ledger; return 1; }
int32_t cuteafd_vision_attention_has_entry(int32_t dim, int32_t windowed, const char *group) {
    return (dim == 96 && windowed == 0 && group && strcmp(group, "muse") == 0) ? 1 : 0;
}
"#,
        );
        // 2. All vision AOT entries (base + FITQ2) compiled in, yet native query still returns 1.
        let present_aot_but_fail_lib = compile(
            "present_aot_fail",
            r#"
#include <stdint.h>
int32_t cuteafd_vision_required(const void *spec, void *ledger) { (void)spec; (void)ledger; return 1; }
int32_t cuteafd_vision_attention_has_entry(int32_t dim, int32_t windowed, const char *group) {
    (void)dim;
    return (group && (windowed == 0 || windowed == 1)) ? 1 : 0;
}
"#,
        );
        let no_has_entry_symbol_lib = compile(
            "no_has_entry",
            r#"
#include <stdint.h>
int32_t cuteafd_vision_required(const void *spec, void *ledger) { (void)spec; (void)ledger; return 1; }
"#,
        );
        let missing_required_symbol_lib = compile(
            "missing_required",
            "int cuteafd_stub_only(void) { return 0; }\n",
        );
        let ok_lib = compile(
            "ok_vision",
            r#"
#include <stdint.h>
struct Ledger { uint64_t weights, scratch, blas_workspace, device_allocations, encodes; };
int32_t cuteafd_vision_required(const void *spec, struct Ledger *out) {
    (void)spec;
    *out = (struct Ledger){1234, 5678, 0, 0, 0};
    return 0;
}
"#,
        );

        let make_spec = |family: ImageFamily, geometry_reserved: u32, output_width: u32| -> TowerSpec {
            TowerSpec {
                native: VisionSpec {
                    geometry_reserved,
                    output_width,
                    ..Default::default()
                }
                .with_depth(27),
                reads: Vec::new(),
                constants: Vec::new(),
                family: Some(family),
                ling_fitq: None,
            }
        };

        // Non-6-bit AOT towers: every family reports its missing entry and VISION_ATTENTION_AOT
        // (both CMake and WIP flags) when AOT is OFF, never FITQ2_VISION_AOT; and reports NO hint
        // when base vision AOT IS compiled in (`missing_fitq2_aot_lib` or `present_aot_but_fail_lib`).
        let non_fq6_cases: &[(ImageFamily, u32, u32, &[&str])] = &[
            (ImageFamily::Qwen, 0, 2560, &["`vision_attention_d72` (head_dim=72)"]),
            // Ling-3.3 4bpw / BF16 (`geometry_reserved == 1`, job 42952 repro) and Ling-3.2 (`0`).
            (ImageFamily::LingStill, 1, 4096, &["`vision_attention_d72` (head_dim=72)"]),
            (ImageFamily::LingStill, 0, 4096, &["`vision_attention_d72` (head_dim=72)"]),
            (ImageFamily::GlmFlash, 0, 4096, &["`vision_attention_d64` (head_dim=64)"]),
            (ImageFamily::Glm54, 1, 6144, &["`tower_glm54` (head_dim=64)"]),
            (ImageFamily::Muse, 0, 8192, &["`muse` (head_dim=96)", "`muse` (head_dim=96, windowed)"]),
            (ImageFamily::Mistral, 0, 6144, &["`pixtral` (head_dim=128)"]),
            (ImageFamily::Inkling2, 0, 4608, &["`pe_inkling2` (head_dim=64)"]),
            (ImageFamily::Inkling2, 0, 2304, &["`pe_inkling2_mini` (head_dim=64)"]),
            (ImageFamily::Step5, 0, 4096, &["`pe_step5` (head_dim=96)"]),
            (ImageFamily::Kimi, 0, 7168, &["`tower_kimi` (head_dim=128)"]),
            (ImageFamily::MiniMax, 0, 3072, &["`tower_minimax` (head_dim=80)"]),
            (ImageFamily::Hy4Flash, 0, 3072, &["`tower_hy4f` (head_dim=72)"]),
            (ImageFamily::Hy4, 0, 4096, &["`tower_hy4` (head_dim=96)"]),
        ];
        for &(family, geom, out_w, expected_entries) in non_fq6_cases {
            let spec = make_spec(family, geom, out_w);
            let err = required_ledger(&vision_aot_disabled_lib, &spec).unwrap_err();
            let msg = err.to_string();
            assert!(msg.starts_with("vision native status 1"), "{family:?}: primary failure masked: {msg}");
            for expected in expected_entries {
                assert!(msg.contains(expected), "{family:?}: missing {expected} in {msg}");
            }
            assert!(msg.contains("CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{family:?}: {msg}");
            assert!(!msg.contains("FITQ2_VISION_AOT"), "{family:?}: non-fq6 tower named FITQ2 flag: {msg}");
            assert!(msg.contains("VISION=off"), "{family:?}: {msg}");

            // With base vision AOT compiled in, a native failure must NOT be misclassified as missing AOT.
            let err = required_ledger(&missing_fitq2_aot_lib, &spec).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("vision native status 1"), "{family:?}: {msg}");
            assert!(!msg.contains("VISION_ATTENTION_AOT"), "{family:?}: non-AOT failure misdiagnosed: {msg}");
            assert!(!msg.contains("FITQ2_VISION_AOT"), "{family:?}: non-AOT failure misdiagnosed: {msg}");
        }

        // Partial Muse AOT: only the absent windowed entry is named.
        let muse_spec = make_spec(ImageFamily::Muse, 0, 8192);
        let msg = required_ledger(&partial_muse_aot_lib, &muse_spec).unwrap_err().to_string();
        assert!(msg.contains("lacks vision AOT entry `muse` (head_dim=96, windowed)"), "{msg}");
        assert!(!msg.contains("`muse` (head_dim=96),"), "{msg}");
        assert!(msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{msg}");
        assert!(!msg.contains("FITQ2_VISION_AOT"), "{msg}");

        // 6-bit (`fq6`) towers: report both VISION_ATTENTION_AOT and FITQ2_VISION_AOT (CMake + WIP)
        // whether base AOT is OFF (`vision_aot_disabled_lib`) or only FITQ2 is OFF (`missing_fitq2_aot_lib`).
        let fq6_cases: &[(ImageFamily, u32, u32, &[&str], &str)] = &[
            (ImageFamily::Mistral, 7, 3072, &["`pixtral` (head_dim=128)", "`fitq2_nemochonk` (head_dim=128)"], "`fitq2_nemochonk` (head_dim=128)"),
            (ImageFamily::LingStill, 3, 4096, &["`fitq2_ling33` (head_dim=72)"], "`fitq2_ling33` (head_dim=72)"),
            (ImageFamily::Glm54, 3, 6144, &["`fitq2_glm54` (head_dim=64)"], "`fitq2_glm54` (head_dim=64)"),
            (
                ImageFamily::Hy4Flash,
                1,
                3072,
                &["`tower_hy4f` (head_dim=72)", "`fitq2_hy4f` (head_dim=72)"],
                "`fitq2_hy4f` (head_dim=72)",
            ),
        ];
        for &(family, geom, out_w, all_off_entries, fitq2_only_entry) in fq6_cases {
            let spec = make_spec(family, geom, out_w);

            let msg = required_ledger(&vision_aot_disabled_lib, &spec).unwrap_err().to_string();
            assert!(msg.starts_with("vision native status 1"), "{family:?}: {msg}");
            for expected in all_off_entries {
                assert!(msg.contains(expected), "{family:?}: missing {expected} in {msg}");
            }
            assert!(msg.contains("CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_WIP_FITQ2_VISION_AOT=ON"), "{family:?}: {msg}");

            let msg = required_ledger(&missing_fitq2_aot_lib, &spec).unwrap_err().to_string();
            assert!(msg.starts_with("vision native status 1"), "{family:?}: {msg}");
            assert!(msg.contains(fitq2_only_entry), "{family:?}: {msg}");
            if family == ImageFamily::Hy4Flash {
                assert!(!msg.contains("tower_hy4f"), "present base entry should not be listed as missing: {msg}");
            }
            assert!(msg.contains("CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{family:?}: {msg}");
            assert!(msg.contains("CUTEAFD_WIP_FITQ2_VISION_AOT=ON"), "{family:?}: {msg}");
        }

        // MiMo uses inline CUDA attention (no vision attention AOT): NEVER misclassified as missing AOT.
        let mimo_spec = make_spec(ImageFamily::Mimo, 0, 4096);
        let msg = format!("{:#}", required_ledger(&vision_aot_disabled_lib, &mimo_spec).unwrap_err());
        assert!(msg.contains("vision native status 1"), "{msg}");
        assert!(!msg.contains("VISION_ATTENTION_AOT"), "MiMo misdiagnosed as missing AOT: {msg}");
        assert!(!msg.contains("FITQ2_VISION_AOT"), "{msg}");

        let fq6_spec = make_spec(ImageFamily::Hy4Flash, 1, 3072);
        let ling_bf16_spec = make_spec(ImageFamily::LingStill, 1, 4096);

        // 2. Non-AOT native failure (all AOT entries compiled in): primary failure preserved, NO build-flag hint.
        for spec in [&fq6_spec, &ling_bf16_spec] {
            let msg = format!("{:#}", required_ledger(&present_aot_but_fail_lib, spec).unwrap_err());
            assert!(msg.contains("vision native status 1"), "{msg}");
            assert!(!msg.contains("VISION_ATTENTION_AOT"), "non-AOT failure misdiagnosed: {msg}");
            assert!(!msg.contains("FITQ2_VISION_AOT"), "non-AOT failure misdiagnosed: {msg}");
        }

        // 3. Native failure without `cuteafd_vision_attention_has_entry` export: primary failure preserved, NO hint.
        for spec in [&fq6_spec, &ling_bf16_spec] {
            let msg = format!("{:#}", required_ledger(&no_has_entry_symbol_lib, spec).unwrap_err());
            assert!(msg.contains("vision native status 1"), "{msg}");
            assert!(!msg.contains("VISION_ATTENTION_AOT"), "{msg}");
            assert!(!msg.contains("FITQ2_VISION_AOT"), "{msg}");
        }

        // 4. Library-load failure (missing file): NEVER masked as build-flag issue.
        let msg = format!("{:#}", required_ledger(&dir.path().join("does_not_exist.so"), &ling_bf16_spec).unwrap_err());
        assert!(msg.contains("vision library:"), "{msg}");
        assert!(!msg.contains("VISION_ATTENTION_AOT"), "{msg}");

        // 5. Missing `cuteafd_vision_required` symbol: NEVER masked as build-flag issue.
        let msg = format!("{:#}", required_ledger(&missing_required_symbol_lib, &ling_bf16_spec).unwrap_err());
        assert!(msg.contains("vision library:"), "{msg}");
        assert!(!msg.contains("VISION_ATTENTION_AOT"), "{msg}");

        // 6. Invalid Rust-side descriptor (even against missing-AOT library): NEVER masked as build-flag issue.
        let mut invalid_spec = make_spec(ImageFamily::LingStill, 1, 4096);
        invalid_spec.native.depth = 0;
        let msg = format!("{:#}", required_ledger(&vision_aot_disabled_lib, &invalid_spec).unwrap_err());
        assert!(msg.contains("vision layer storage/depth mismatch"), "{msg}");
        assert!(!msg.contains("VISION_ATTENTION_AOT"), "{msg}");

        // 7a. `required_ledger`, `VitRuntime::load`, and `EncoderService::start_media` all
        // return structured `VisionError::MissingVisionAot` when `NativeVision::required` fails
        // due to absent AOT entries, preserving the full FFI `Failure` -> `FailureSnapshot` ->
        // `Native(1)` source chain.
        let assert_missing_aot_failure_chain = |vision_err: &VisionError, expected_lib: &Path| {
            let VisionError::MissingVisionAot(missing) = vision_err else {
                panic!("expected VisionError::MissingVisionAot, got {vision_err:?}");
            };
            assert_eq!(missing.library, expected_lib);
            assert_eq!(
                missing.missing,
                vec![VisionAotEntry {
                    head_dim: 72,
                    windowed: false,
                    group: "",
                    fitq2_vision: false,
                }]
            );
            assert!(
                matches!(missing.primary, cuteafd_ffi::vision::VisionError::Failure(_)),
                "expected primary Failure(_), got {:?}",
                missing.primary
            );
            let source = std::error::Error::source(vision_err)
                .expect("MissingVisionAot must expose original FFI error via source()");
            assert!(
                matches!(
                    source.downcast_ref::<cuteafd_ffi::vision::VisionError>(),
                    Some(cuteafd_ffi::vision::VisionError::Failure(_))
                ),
                "expected source() to be FFI VisionError::Failure(_), got {source:?}"
            );
            let snapshot = source
                .source()
                .expect("FFI VisionError::Failure must expose FailureSnapshot");
            assert!(
                snapshot
                    .downcast_ref::<cuteafd_ffi::memory_ledger::FailureSnapshot>()
                    .is_some(),
                "expected FailureSnapshot in source chain, got {snapshot:?}"
            );
            let native = snapshot
                .source()
                .expect("FailureSnapshot must expose underlying FFI VisionError::Native(1)");
            assert!(
                matches!(
                    native.downcast_ref::<cuteafd_ffi::vision::VisionError>(),
                    Some(cuteafd_ffi::vision::VisionError::Native(1))
                ),
                "expected FFI VisionError::Native(1) at root of source chain, got {native:?}"
            );
            assert!(native.source().is_none());
        };

        let ledger_err = required_ledger(&vision_aot_disabled_lib, &ling_bf16_spec).unwrap_err();
        let ledger_vision_err = ledger_err
            .downcast_ref::<VisionError>()
            .expect("required_ledger missing-AOT error must downcast to VisionError");
        assert_missing_aot_failure_chain(ledger_vision_err, &vision_aot_disabled_lib);
        assert!(
            ledger_err
                .chain()
                .any(|cause| cause.is::<cuteafd_ffi::memory_ledger::FailureSnapshot>()),
            "required_ledger anyhow chain must retain FailureSnapshot"
        );

        let load_err = VitRuntime::load(ling_bf16_spec.clone(), &vision_aot_disabled_lib, 0, 1 << 30)
            .err()
            .unwrap();
        assert_missing_aot_failure_chain(&load_err, &vision_aot_disabled_lib);
        let msg = load_err.to_string();
        assert!(msg.starts_with("vision native status 1"), "{msg}");
        assert!(msg.contains("`vision_attention_d72` (head_dim=72)"), "{msg}");
        assert!(msg.contains("CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON"), "{msg}");
        assert!(msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{msg}");
        assert!(!msg.contains("FITQ2_VISION_AOT"), "{msg}");
        assert!(msg.contains("VISION=off"), "{msg}");
        let load_anyhow = anyhow::Error::new(load_err);
        assert!(
            load_anyhow
                .chain()
                .any(|cause| cause.is::<cuteafd_ffi::memory_ledger::FailureSnapshot>()),
            "VitRuntime::load anyhow chain must retain FailureSnapshot"
        );

        let start_media_err = EncoderService::start_media(
            Some((ling_bf16_spec.clone(), 1 << 30)),
            vision_aot_disabled_lib.clone(),
            0,
            None,
            false,
            None,
        )
        .err()
        .unwrap();
        assert_missing_aot_failure_chain(&start_media_err, &vision_aot_disabled_lib);
        let start_media_msg = start_media_err.to_string();
        assert!(start_media_msg.starts_with("vision native status 1"), "{start_media_msg}");
        assert!(start_media_msg.contains("`vision_attention_d72` (head_dim=72)"), "{start_media_msg}");
        assert!(start_media_msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{start_media_msg}");
        assert!(!start_media_msg.contains("FITQ2_VISION_AOT"), "{start_media_msg}");

        // 7b. Fixture where `cuteafd_vision_required` succeeds and `cuteafd_vision_create`
        // (native prepare) returns a direct status while AOT entries are absent: assert both
        // `VitRuntime::load` and `VitRuntime::prepare` preserve direct `Native(7)` in `source()`.
        let prepare_fail_missing_aot_lib = compile(
            "prepare_fail_missing_aot",
            r#"
#include <stdint.h>
struct Ledger { uint64_t weights, scratch, blas_workspace, device_allocations, encodes; };
int32_t cuteafd_vision_required(const void *spec, struct Ledger *out) {
    (void)spec;
    *out = (struct Ledger){1234, 5678, 0, 0, 0};
    return 0;
}
int32_t cuteafd_vision_create(const void *spec, int32_t device, uint64_t admitted, const void *tags, void **owner) {
    (void)spec; (void)device; (void)admitted; (void)tags;
    *owner = (void *)0;
    return 7;
}
int32_t cuteafd_vision_upload(void *owner, uint64_t off, const uint8_t *src, uint64_t n) {
    (void)owner; (void)off; (void)src; (void)n;
    return 0;
}
int32_t cuteafd_vision_encode(void *owner, const void *rgb, int32_t gh, int32_t gw, const float *lut, void *out) {
    (void)owner; (void)rgb; (void)gh; (void)gw; (void)lut; (void)out;
    return 0;
}
int32_t cuteafd_vision_get_ledger(void *owner, struct Ledger *out) {
    (void)owner; (void)out;
    return 0;
}
int32_t cuteafd_vision_attention_has_entry(int32_t dim, int32_t windowed, const char *group) {
    (void)dim; (void)windowed; (void)group;
    return 0;
}
"#,
        );
        for prepare_err in [
            VitRuntime::load(ling_bf16_spec.clone(), &prepare_fail_missing_aot_lib, 0, 1 << 30)
                .err()
                .unwrap(),
            VitRuntime::prepare(ling_bf16_spec.clone(), &prepare_fail_missing_aot_lib, 0, 1 << 30)
                .err()
                .unwrap(),
        ] {
            let VisionError::MissingVisionAot(ref missing) = prepare_err else {
                panic!("expected VisionError::MissingVisionAot from prepare path, got {prepare_err:?}");
            };
            assert_eq!(missing.library, prepare_fail_missing_aot_lib);
            assert!(matches!(missing.primary, cuteafd_ffi::vision::VisionError::Native(7)));
            let msg = prepare_err.to_string();
            assert!(msg.starts_with("vision native status 7"), "{msg}");
            assert!(msg.contains("`vision_attention_d72` (head_dim=72)"), "{msg}");
            assert!(msg.contains("CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON"), "{msg}");
            assert!(msg.contains("CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"), "{msg}");
            assert!(!msg.contains("FITQ2_VISION_AOT"), "{msg}");
            let source = std::error::Error::source(&prepare_err)
                .expect("MissingVisionAot must expose direct Native(7) via source()");
            assert!(
                matches!(
                    source.downcast_ref::<cuteafd_ffi::vision::VisionError>(),
                    Some(cuteafd_ffi::vision::VisionError::Native(7))
                ),
                "expected FFI VisionError::Native(7), got {source:?}"
            );
            assert!(source.source().is_none());
        }

        // 8. Success returns exact native ledger.
        let ledger = required_ledger(&ok_lib, &fq6_spec).unwrap();
        assert_eq!((ledger.weights, ledger.scratch), (1234, 5678));
    }
}
