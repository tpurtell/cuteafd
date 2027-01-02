//! Speaker encoder arena planning for Qwen3-TTS-12Hz-0.6B-Base. This validates the main model
//! only. It deliberately produces no executable CustomVoice weight plan.
use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::tts::TtsSpec;
use serde::Deserialize;

use super::{
    checked_tensor, pack_entries, plan_talker, read_safetensors_header,
    validate_safetensors_layout, SafetensorMeta, TensorUploadEntry, WeightArena,
    EXPECTED_MAIN_TENSORS,
};
use crate::config::Qwen3TtsRootConfig;

#[derive(Deserialize)]
struct BaseConfig {
    #[serde(flatten)]
    root: Qwen3TtsRootConfig,
    speaker_encoder_config: SpeakerEncoder,
}

#[derive(Deserialize)]
struct SpeakerEncoder {
    enc_dim: usize,
    sample_rate: usize,
    #[serde(flatten)]
    geometry: Geometry,
}

// Qwen3TTSSpeakerEncoderConfig at QwenLM/Qwen3-TTS 022e286b98fb.
// The pinned Base config omits these defaults. Shapes alone cannot detect
// changes to dilation, which affect all three residual blocks.
#[derive(Deserialize, PartialEq)]
#[serde(default)]
struct Geometry {
    mel_dim: usize,
    enc_channels: [usize; 5],
    enc_kernel_sizes: [usize; 5],
    enc_dilations: [usize; 5],
    enc_attention_channels: usize,
    enc_res2net_scale: usize,
    enc_se_channels: usize,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            mel_dim: 128,
            enc_channels: [512, 512, 512, 512, 1536],
            enc_kernel_sizes: [5, 3, 3, 3, 1],
            enc_dilations: [1, 2, 3, 4, 1],
            enc_attention_channels: 128,
            enc_res2net_scale: 8,
            enc_se_channels: 128,
        }
    }
}

impl BaseConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.root.tts_model_type == "base",
            "expected tts_model_type='base'"
        );
        self.root.validate_talker()?;
        let t = &self.root.talker_config;
        ensure!(
            t.spk_id.is_empty() && t.spk_is_dialect.is_empty(),
            "Base cannot declare built-in speakers"
        );
        let s = &self.speaker_encoder_config;
        ensure!(
            s.geometry == Geometry::default(),
            "unsupported Base speaker encoder geometry"
        );
        ensure!(
            s.sample_rate == 24_000 && s.enc_dim == t.hidden_size,
            "expected a 24 kHz speaker encoder with 1024 output channels"
        );
        Ok(())
    }
}

/// Byte offsets within the independently loadable BF16 speaker arena.
#[derive(Debug, Default)]
pub struct ConvOffsets {
    pub weight: u64,
    pub bias: u64,
}

#[derive(Debug, Default)]
pub struct ResidualBlock {
    pub tdnn1: ConvOffsets,
    pub res2net: [ConvOffsets; 7],
    pub tdnn2: ConvOffsets,
    pub se_reduce: ConvOffsets,
    pub se_expand: ConvOffsets,
}

#[derive(Debug)]
pub struct SpeakerPlan {
    arena: WeightArena,
    pub(crate) layout: SpeakerLayout,
}

/// A read-only view of checked byte offsets into the packed arena.
#[derive(Debug)]
pub struct SpeakerLayout {
    pub input: ConvOffsets,
    pub blocks: [ResidualBlock; 3],
    pub mfa: ConvOffsets,
    pub attention_tdnn: ConvOffsets,
    pub attention: ConvOffsets,
    pub fc: ConvOffsets,
}

impl SpeakerPlan {
    pub fn layout(&self) -> &SpeakerLayout {
        &self.layout
    }

    pub fn weight_bytes(&self) -> u64 {
        self.arena.cursor
    }

    pub fn uploads(&self) -> &[TensorUploadEntry] {
        &self.arena.uploads
    }

    /// Pack only the encoder into a caller-owned, pre-zeroed arena.
    pub fn pack_into(&self, dst: &mut [u8]) -> Result<()> {
        pack_entries(self.uploads(), self.weight_bytes(), dst)
    }
}

/// Validate the entire main weight file against its actual length before
/// planning the standalone encoder. No tokenizer or Talker weights are loaded.
pub fn build_speaker_plan(snapshot: &Path) -> Result<SpeakerPlan> {
    let path = snapshot.join("model.safetensors");
    let (base, hdr) = read_safetensors_header(&path)?;
    let config = snapshot.join("config.json");
    let bytes = fs::read(&config).with_context(|| format!("reading {}", config.display()))?;
    plan_speaker_from_header(&bytes, &path, base, &hdr)
}

/// Return the speaker encoder payload size after checking the Base config and
/// all main tensor names, shapes, dtypes and byte ranges. For on-disk weights
/// use `read_safetensors_header` first to also check against the file size.
pub fn validate_base_main(
    config: &[u8],
    path: &Path,
    hdr: &BTreeMap<String, SafetensorMeta>,
) -> Result<u64> {
    Ok(plan_speaker_from_header(config, path, 0, hdr)?
        .arena
        .total_payload_bytes)
}

/// For previously read headers. The caller supplies the absolute data start.
pub fn plan_speaker_from_header(
    config: &[u8],
    path: &Path,
    base: u64,
    hdr: &BTreeMap<String, SafetensorMeta>,
) -> Result<SpeakerPlan> {
    serde_json::from_slice::<BaseConfig>(config)?.validate()?;
    validate_safetensors_layout(path, base, None, hdr)?;
    ensure!(
        hdr.len() == EXPECTED_MAIN_TENSORS + 76,
        "expected 478 Base tensors, got {}",
        hdr.len()
    );
    let mut arena = WeightArena::default();
    let mut conv = |prefix: &str, out, input, kernel| -> Result<ConvOffsets> {
        let mut take = |suffix: &str, shape: &[usize]| {
            let name = format!("speaker_encoder.{prefix}.{suffix}");
            let (meta, bytes) = checked_tensor(path, hdr, &name, "BF16", shape)?;
            arena.push(path, base, &name, meta, bytes)
        };
        Ok(ConvOffsets {
            weight: take("weight", &[out, input, kernel])?,
            bias: take("bias", &[out])?,
        })
    };
    let input = conv("blocks.0.conv", 512, 128, 5)?;
    let mut blocks: [ResidualBlock; 3] = Default::default();
    for (index, block) in blocks.iter_mut().enumerate() {
        let prefix = format!("blocks.{}", index + 1);
        block.tdnn1 = conv(&format!("{prefix}.tdnn1.conv"), 512, 512, 1)?;
        // Res2Net passes the first of eight channel groups through unchanged.
        for (j, layer) in block.res2net.iter_mut().enumerate() {
            *layer = conv(
                &format!("{prefix}.res2net_block.blocks.{j}.conv"),
                64,
                64,
                3,
            )?;
        }
        block.tdnn2 = conv(&format!("{prefix}.tdnn2.conv"), 512, 512, 1)?;
        block.se_reduce = conv(&format!("{prefix}.se_block.conv1"), 128, 512, 1)?;
        block.se_expand = conv(&format!("{prefix}.se_block.conv2"), 512, 128, 1)?;
    }
    let layout = SpeakerLayout {
        input,
        blocks,
        mfa: conv("mfa.conv", 1536, 1536, 1)?,
        attention_tdnn: conv("asp.tdnn.conv", 128, 4608, 1)?,
        attention: conv("asp.conv", 1536, 128, 1)?,
        fc: conv("fc", 1024, 3072, 1)?,
    };
    let plan = SpeakerPlan { arena, layout };
    let mut payload = plan.arena.total_payload_bytes;
    plan_talker(
        &mut TtsSpec::default(),
        path,
        0,
        hdr,
        |file, _, table, name, dtype, shape| {
            let (meta, bytes) = checked_tensor(file, table, name, dtype, shape)?;
            payload += bytes;
            Ok(meta.data_offsets[0])
        },
    )?;
    ensure!(
        hdr.values().all(|t| t.data_offsets[1] <= payload),
        "gap in Base safetensors payload"
    );
    Ok(plan)
}
