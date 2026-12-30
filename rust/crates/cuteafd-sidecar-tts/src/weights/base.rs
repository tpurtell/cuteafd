//! Offline checks for Qwen3-TTS-12Hz-0.6B-Base. This validates the main model
//! only. It deliberately produces no executable CustomVoice weight plan.
use std::{collections::BTreeMap, path::Path};

use anyhow::{ensure, Result};
use cuteafd_ffi::tts::TtsSpec;
use serde::Deserialize;

use super::{
    checked_tensor, plan_talker, validate_safetensors_layout, SafetensorMeta, EXPECTED_MAIN_TENSORS,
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
            s.sample_rate == 24_000 && s.enc_dim == t.hidden_size,
            "expected a 24 kHz speaker encoder with 1024 output channels"
        );
        Ok(())
    }
}

fn speaker_bytes(path: &Path, hdr: &BTreeMap<String, SafetensorMeta>) -> Result<u64> {
    let mut bytes = 0;
    let mut conv = |prefix: &str, out, input, kernel| -> Result<()> {
        for (suffix, shape) in [("weight", &[out, input, kernel][..]), ("bias", &[out][..])] {
            let name = format!("speaker_encoder.{prefix}.{suffix}");
            bytes += checked_tensor(path, hdr, &name, "BF16", shape)?.1;
        }
        Ok(())
    };
    conv("blocks.0.conv", 512, 128, 5)?;
    for i in 1..=3 {
        let block = format!("blocks.{i}");
        conv(&format!("{block}.tdnn1.conv"), 512, 512, 1)?;
        // Res2Net passes the first of eight channel groups through unchanged.
        for j in 0..7 {
            conv(&format!("{block}.res2net_block.blocks.{j}.conv"), 64, 64, 3)?;
        }
        conv(&format!("{block}.tdnn2.conv"), 512, 512, 1)?;
        conv(&format!("{block}.se_block.conv1"), 128, 512, 1)?;
        conv(&format!("{block}.se_block.conv2"), 512, 128, 1)?;
    }
    conv("mfa.conv", 1536, 1536, 1)?;
    conv("asp.tdnn.conv", 128, 4608, 1)?;
    conv("asp.conv", 1536, 128, 1)?;
    conv("fc", 1024, 3072, 1)?;
    Ok(bytes)
}

/// Return the speaker encoder payload size after checking the Base config and
/// all main tensor names, shapes, dtypes and byte ranges. For on-disk weights
/// use `read_safetensors_header` first to also check against the file size.
pub fn validate_base_main(
    config: &[u8],
    path: &Path,
    hdr: &BTreeMap<String, SafetensorMeta>,
) -> Result<u64> {
    serde_json::from_slice::<BaseConfig>(config)?.validate()?;
    validate_safetensors_layout(path, 0, None, hdr)?;
    ensure!(
        hdr.len() == EXPECTED_MAIN_TENSORS + 76,
        "expected 478 Base tensors, got {}",
        hdr.len()
    );
    let speaker = speaker_bytes(path, hdr)?;
    let mut payload = speaker;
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
    Ok(speaker)
}
