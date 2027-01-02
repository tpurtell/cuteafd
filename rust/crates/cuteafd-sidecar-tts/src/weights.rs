//! Exact 673-tensor safetensors header validation, 256B-aligned static arena
//! planner, and chunked streaming uploader for `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`.
//!
//! Explicitly omits all unused `speech_tokenizer` `encoder.*` tensors (saves 214.52 MiB).
//! Keeps all Talker/Code-Predictor weights in native `BF16` and all 12Hz decoder
//! weights in native `F32` (zero dequantized or expanded weight caches).

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::tts::{
    NativeTts, TtsSpec, TTS_CP_LAYERS, TTS_DECODER_BLOCKS, TTS_NUM_CODE_GROUPS, TTS_PRE_LAYERS,
    TTS_RESUNITS_PER_BLOCK, TTS_TALKER_LAYERS, TTS_UPSAMPLE_BLOCKS,
};
use serde::Deserialize;

pub mod base;

const ALIGN: u64 = 256;
const UPLOAD_CHUNK_BYTES: usize = 8 << 20; // 8 MiB streaming chunk buffer

pub const EXPECTED_MAIN_TENSORS: usize = 402;
pub const EXPECTED_DECODER_TENSORS: usize = 271;
pub const EXPECTED_TOTAL_TENSORS: usize = EXPECTED_MAIN_TENSORS + EXPECTED_DECODER_TENSORS;

const DEC_RATES: [usize; TTS_DECODER_BLOCKS] = [8, 5, 4, 3];
const DEC_IN_CH: [usize; TTS_DECODER_BLOCKS] = [1536, 768, 384, 192];
const DEC_OUT_CH: [usize; TTS_DECODER_BLOCKS] = [768, 384, 192, 96];

#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
pub struct TensorUploadEntry {
    pub file: PathBuf,
    pub tensor_name: String,
    pub file_data_offset: u64,
    pub byte_len: u64,
    pub arena_offset: u64,
}

#[derive(Debug, Clone)]
pub struct Qwen3TtsWeightPlan {
    pub spec: TtsSpec,
    pub uploads: Vec<TensorUploadEntry>,
    pub total_payload_bytes: u64,
    pub omitted_encoder_tensors: usize,
    pub omitted_encoder_bytes: u64,
}

fn align256_checked(n: u64) -> Result<u64> {
    let sum = n
        .checked_add(ALIGN - 1)
        .context("256B alignment arithmetic overflow")?;
    Ok(sum & !(ALIGN - 1))
}

#[derive(Debug, Default)]
struct WeightArena {
    uploads: Vec<TensorUploadEntry>,
    cursor: u64,
    total_payload_bytes: u64,
}

impl WeightArena {
    fn push(
        &mut self,
        file: &Path,
        base: u64,
        name: &str,
        meta: &SafetensorMeta,
        actual_bytes: u64,
    ) -> Result<u64> {
        let file_data_offset = base
            .checked_add(meta.data_offsets[0])
            .with_context(|| format!("start offset overflow for tensor {name:?}"))?;
        let _file_data_end = base
            .checked_add(meta.data_offsets[1])
            .with_context(|| format!("end offset overflow for tensor {name:?}"))?;
        let arena_offset = self.cursor;
        self.cursor = self.cursor
            .checked_add(align256_checked(actual_bytes)?)
            .context("weight arena size overflow")?;
        self.total_payload_bytes = self.total_payload_bytes
            .checked_add(actual_bytes)
            .context("total weight payload size overflow")?;
        self.uploads.push(TensorUploadEntry {
            file: file.to_path_buf(),
            tensor_name: name.to_owned(),
            file_data_offset,
            byte_len: actual_bytes,
            arena_offset,
        });
        Ok(arena_offset)
    }
}

/// Validate safetensors tensor byte ranges using checked arithmetic:
/// every range must satisfy `start <= end`, absolute offsets must not overflow,
/// ranges must not overlap, and when `file_len` is provided every range must
/// fit within `[data_start, file_len]`.
pub fn validate_safetensors_layout(
    path: &Path,
    data_start: u64,
    file_len: Option<u64>,
    hdr: &BTreeMap<String, SafetensorMeta>,
) -> Result<()> {
    if let Some(flen) = file_len {
        ensure!(
            data_start <= flen,
            "safetensors data start offset {data_start} exceeds file size {flen} in {}",
            path.display()
        );
    }
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(hdr.len());
    for (name, meta) in hdr {
        let [rel_start, rel_end] = meta.data_offsets;
        ensure!(
            rel_start <= rel_end,
            "invalid safetensors data_offsets [{rel_start}, {rel_end}) for tensor {name:?} in {}",
            path.display()
        );
        let abs_start = data_start.checked_add(rel_start).with_context(|| {
            format!("safetensors start offset overflow for tensor {name:?} in {}", path.display())
        })?;
        let abs_end = data_start.checked_add(rel_end).with_context(|| {
            format!("safetensors end offset overflow for tensor {name:?} in {}", path.display())
        })?;
        if let Some(flen) = file_len {
            ensure!(
                abs_end <= flen,
                "safetensors tensor {name:?} range [{abs_start}, {abs_end}) exceeds file size {flen} in {}",
                path.display()
            );
        }
        ranges.push((abs_start, abs_end, name.as_str()));
    }
    ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));
    for pair in ranges.windows(2) {
        let (prev_start, prev_end, prev_name) = pair[0];
        let (cur_start, cur_end, cur_name) = pair[1];
        ensure!(
            cur_start >= prev_end,
            "overlapping safetensors byte ranges in {}: {prev_name:?} [{prev_start}, {prev_end}) overlaps {cur_name:?} [{cur_start}, {cur_end})",
            path.display()
        );
    }
    Ok(())
}

/// Read the JSON tensor table and data start offset from a `.safetensors` file,
/// validating non-overlapping byte ranges against the actual file length.
pub fn read_safetensors_header(path: &Path) -> Result<(u64, BTreeMap<String, SafetensorMeta>)> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("reading metadata for {}", path.display()))?
        .len();
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("reading safetensors header length from {}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len > 0 && header_len <= (64 << 20),
        "invalid safetensors header length {header_len} in {}",
        path.display()
    );
    let data_start = 8u64
        .checked_add(header_len)
        .context("safetensors header length overflow")?;
    ensure!(
        data_start <= file_len,
        "safetensors header length {header_len} exceeds file size {file_len} in {}",
        path.display()
    );
    let mut raw = vec![0u8; header_len as usize];
    file.read_exact(&mut raw)
        .with_context(|| format!("reading safetensors header from {}", path.display()))?;
    let out = parse_safetensors_header(path, &raw)?;
    validate_safetensors_layout(path, data_start, Some(file_len), &out)?;
    Ok((data_start, out))
}

/// Decode a raw JSON header without requiring a local copy of the tensor payload.
pub fn parse_safetensors_header(path: &Path, raw: &[u8]) -> Result<BTreeMap<String, SafetensorMeta>> {
    let mut map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(raw)
        .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))?;
    map.remove("__metadata__");
    let mut out = BTreeMap::new();
    for (name, val) in map {
        let meta: SafetensorMeta = serde_json::from_value(val)
            .with_context(|| format!("parsing tensor entry {name:?} in {}", path.display()))?;
        out.insert(name, meta);
    }
    Ok(out)
}

fn checked_tensor<'a>(
    file: &Path,
    hdr: &'a BTreeMap<String, SafetensorMeta>,
    name: &str,
    expected_dtype: &str,
    expected_shape: &[usize],
) -> Result<(&'a SafetensorMeta, u64)> {
    let meta = hdr
        .get(name)
        .with_context(|| format!("missing required tensor {name:?} in {}", file.display()))?;
    ensure!(
        meta.dtype == expected_dtype,
        "tensor {name:?} has dtype {:?}, expected {expected_dtype:?}",
        meta.dtype
    );
    ensure!(
        meta.shape == expected_shape,
        "tensor {name:?} has shape {:?}, expected {expected_shape:?}",
        meta.shape
    );
    let elem_bytes: u64 = match expected_dtype {
        "BF16" => 2,
        "F32" => 4,
        other => bail!("unsupported dtype {other:?}"),
    };
    let expected_bytes: u64 = expected_shape
        .iter()
        .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d as u64))
        .context("tensor byte size overflow")?;
    let actual_bytes = meta.data_offsets[1]
        .checked_sub(meta.data_offsets[0])
        .context("invalid safetensors data_offsets")?;
    ensure!(
        actual_bytes == expected_bytes,
        "tensor {name:?} has {actual_bytes} bytes, expected {expected_bytes}"
    );
    Ok((meta, actual_bytes))
}

fn plan_talker(
    spec: &mut TtsSpec,
    main_path: &Path,
    main_base: u64,
    main_hdr: &BTreeMap<String, SafetensorMeta>,
    mut take: impl FnMut(&Path, u64, &BTreeMap<String, SafetensorMeta>, &str, &str, &[usize]) -> Result<u64>,
) -> Result<()> {
    // --- Talker (402 BF16 tensors) ---
    spec.talker_text_embedding = take(
        main_path, main_base, main_hdr, "talker.model.text_embedding.weight", "BF16", &[151_936, 2048],
    )?;
    spec.talker_text_proj_fc1_w = take(
        main_path, main_base, main_hdr, "talker.text_projection.linear_fc1.weight", "BF16", &[2048, 2048],
    )?;
    spec.talker_text_proj_fc1_b = take(
        main_path, main_base, main_hdr, "talker.text_projection.linear_fc1.bias", "BF16", &[2048],
    )?;
    spec.talker_text_proj_fc2_w = take(
        main_path, main_base, main_hdr, "talker.text_projection.linear_fc2.weight", "BF16", &[1024, 2048],
    )?;
    spec.talker_text_proj_fc2_b = take(
        main_path, main_base, main_hdr, "talker.text_projection.linear_fc2.bias", "BF16", &[1024],
    )?;
    spec.talker_codec_embedding = take(
        main_path, main_base, main_hdr, "talker.model.codec_embedding.weight", "BF16", &[3072, 1024],
    )?;
    spec.talker_codec_head = take(
        main_path, main_base, main_hdr, "talker.codec_head.weight", "BF16", &[3072, 1024],
    )?;
    spec.talker_norm = take(
        main_path, main_base, main_hdr, "talker.model.norm.weight", "BF16", &[1024],
    )?;

    for i in 0..TTS_TALKER_LAYERS {
        let p = format!("talker.model.layers.{i}");
        let l = &mut spec.talker_layers[i];
        l.input_layernorm = take(main_path, main_base, main_hdr, &format!("{p}.input_layernorm.weight"), "BF16", &[1024])?;
        l.post_attention_layernorm = take(main_path, main_base, main_hdr, &format!("{p}.post_attention_layernorm.weight"), "BF16", &[1024])?;
        l.q_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.q_proj.weight"), "BF16", &[2048, 1024])?;
        l.k_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.k_proj.weight"), "BF16", &[1024, 1024])?;
        l.v_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.v_proj.weight"), "BF16", &[1024, 1024])?;
        l.o_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.o_proj.weight"), "BF16", &[1024, 2048])?;
        l.q_norm = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.q_norm.weight"), "BF16", &[128])?;
        l.k_norm = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.k_norm.weight"), "BF16", &[128])?;
        l.gate_proj = take(main_path, main_base, main_hdr, &format!("{p}.mlp.gate_proj.weight"), "BF16", &[3072, 1024])?;
        l.up_proj = take(main_path, main_base, main_hdr, &format!("{p}.mlp.up_proj.weight"), "BF16", &[3072, 1024])?;
        l.down_proj = take(main_path, main_base, main_hdr, &format!("{p}.mlp.down_proj.weight"), "BF16", &[1024, 3072])?;
    }

    // --- Code Predictor (5L + 15x emb + 15x head) ---
    for i in 0..TTS_CP_LAYERS {
        let p = format!("talker.code_predictor.model.layers.{i}");
        let l = &mut spec.cp_layers[i];
        l.input_layernorm = take(main_path, main_base, main_hdr, &format!("{p}.input_layernorm.weight"), "BF16", &[1024])?;
        l.post_attention_layernorm = take(main_path, main_base, main_hdr, &format!("{p}.post_attention_layernorm.weight"), "BF16", &[1024])?;
        l.q_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.q_proj.weight"), "BF16", &[2048, 1024])?;
        l.k_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.k_proj.weight"), "BF16", &[1024, 1024])?;
        l.v_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.v_proj.weight"), "BF16", &[1024, 1024])?;
        l.o_proj = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.o_proj.weight"), "BF16", &[1024, 2048])?;
        l.q_norm = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.q_norm.weight"), "BF16", &[128])?;
        l.k_norm = take(main_path, main_base, main_hdr, &format!("{p}.self_attn.k_norm.weight"), "BF16", &[128])?;
        l.gate_proj = take(main_path, main_base, main_hdr, &format!("{p}.mlp.gate_proj.weight"), "BF16", &[3072, 1024])?;
        l.up_proj = take(main_path, main_base, main_hdr, &format!("{p}.mlp.up_proj.weight"), "BF16", &[3072, 1024])?;
        l.down_proj = take(main_path, main_base, main_hdr, &format!("{p}.mlp.down_proj.weight"), "BF16", &[1024, 3072])?;
    }
    spec.cp_norm = take(
        main_path, main_base, main_hdr, "talker.code_predictor.model.norm.weight", "BF16", &[1024],
    )?;
    for k in 0..(TTS_NUM_CODE_GROUPS - 1) {
        spec.cp_codec_embedding[k] = take(
            main_path,
            main_base,
            main_hdr,
            &format!("talker.code_predictor.model.codec_embedding.{k}.weight"),
            "BF16",
            &[2048, 1024],
        )?;
        spec.cp_lm_head[k] = take(
            main_path,
            main_base,
            main_hdr,
            &format!("talker.code_predictor.lm_head.{k}.weight"),
            "BF16",
            &[2048, 1024],
        )?;
    }
    Ok(())
}

/// Build the validated 256B-aligned static arena plan from `model.safetensors`
/// and `speech_tokenizer/model.safetensors` inside `snapshot`.
pub fn build_weight_plan(snapshot: &Path) -> Result<Qwen3TtsWeightPlan> {
    let main_path = snapshot.join("model.safetensors");
    let tok_path = snapshot.join("speech_tokenizer/model.safetensors");
    let (main_base, main_hdr) = read_safetensors_header(&main_path)?;
    let (tok_base, tok_hdr) = read_safetensors_header(&tok_path)?;
    build_weight_plan_from_headers(&main_path, main_base, &main_hdr, &tok_path, tok_base, &tok_hdr)
}

/// Pure-metadata builder testable without multi-GB weights on disk.
pub fn build_weight_plan_from_headers(
    main_path: &Path,
    main_base: u64,
    main_hdr: &BTreeMap<String, SafetensorMeta>,
    tok_path: &Path,
    tok_base: u64,
    tok_hdr: &BTreeMap<String, SafetensorMeta>,
) -> Result<Qwen3TtsWeightPlan> {
    validate_safetensors_layout(main_path, main_base, None, main_hdr)?;
    ensure!(
        !main_hdr.keys().any(|name| name.starts_with("speaker_encoder.")),
        "Base speaker encoder weights cannot be loaded by the CustomVoice runtime"
    );
    validate_safetensors_layout(tok_path, tok_base, None, tok_hdr)?;

    let mut spec = TtsSpec::default();
    let mut arena = WeightArena {
        uploads: Vec::with_capacity(EXPECTED_TOTAL_TENSORS),
        ..Default::default()
    };

    let mut omitted_encoder_tensors = 0usize;
    let mut omitted_encoder_bytes = 0u64;
    for (name, meta) in tok_hdr {
        if name.starts_with("encoder.") {
            omitted_encoder_tensors += 1;
            omitted_encoder_bytes = omitted_encoder_bytes
                .checked_add(
                    meta.data_offsets[1]
                        .checked_sub(meta.data_offsets[0])
                        .context("invalid encoder tensor data_offsets")?,
                )
                .context("omitted encoder byte count overflow")?;
        }
    }

    let mut take = |file: &Path,
                    base: u64,
                    hdr: &BTreeMap<String, SafetensorMeta>,
                    name: &str,
                    expected_dtype: &str,
                    expected_shape: &[usize]|
     -> Result<u64> {
        let (meta, actual_bytes) = checked_tensor(file, hdr, name, expected_dtype, expected_shape)?;
        arena.push(file, base, name, meta, actual_bytes)
    };

    plan_talker(&mut spec, main_path, main_base, main_hdr, &mut take)?;

    // --- 12Hz Speech Tokenizer Decoder (271 F32 tensors; encoder.* omitted) ---
    spec.rvq_first_input_proj = take(
        tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.input_proj.weight", "F32", &[256, 512, 1],
    )?;
    spec.rvq_first_output_proj = take(
        tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.output_proj.weight", "F32", &[512, 256, 1],
    )?;
    spec.rvq_first_cluster_usage = take(
        tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", "F32", &[2048],
    )?;
    spec.rvq_first_embedding_sum = take(
        tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", "F32", &[2048, 256],
    )?;
    spec.rvq_rest_input_proj = take(
        tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_rest.input_proj.weight", "F32", &[256, 512, 1],
    )?;
    spec.rvq_rest_output_proj = take(
        tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_rest.output_proj.weight", "F32", &[512, 256, 1],
    )?;
    for q in 0..(TTS_NUM_CODE_GROUPS - 1) {
        spec.rvq_rest_cluster_usage[q] = take(
            tok_path,
            tok_base,
            tok_hdr,
            &format!("decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"),
            "F32",
            &[2048],
        )?;
        spec.rvq_rest_embedding_sum[q] = take(
            tok_path,
            tok_base,
            tok_hdr,
            &format!("decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"),
            "F32",
            &[2048, 256],
        )?;
    }

    spec.pre_conv_w = take(tok_path, tok_base, tok_hdr, "decoder.pre_conv.conv.weight", "F32", &[1024, 512, 3])?;
    spec.pre_conv_b = take(tok_path, tok_base, tok_hdr, "decoder.pre_conv.conv.bias", "F32", &[1024])?;

    spec.pre_input_proj_w = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.input_proj.weight", "F32", &[512, 1024])?;
    spec.pre_input_proj_b = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.input_proj.bias", "F32", &[512])?;
    for i in 0..TTS_PRE_LAYERS {
        let p = format!("decoder.pre_transformer.layers.{i}");
        let l = &mut spec.pre_layers[i];
        l.input_layernorm = take(tok_path, tok_base, tok_hdr, &format!("{p}.input_layernorm.weight"), "F32", &[512])?;
        l.post_attention_layernorm = take(tok_path, tok_base, tok_hdr, &format!("{p}.post_attention_layernorm.weight"), "F32", &[512])?;
        l.q_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.self_attn.q_proj.weight"), "F32", &[1024, 512])?;
        l.k_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.self_attn.k_proj.weight"), "F32", &[1024, 512])?;
        l.v_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.self_attn.v_proj.weight"), "F32", &[1024, 512])?;
        l.o_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.self_attn.o_proj.weight"), "F32", &[512, 1024])?;
        l.self_attn_layer_scale = take(tok_path, tok_base, tok_hdr, &format!("{p}.self_attn_layer_scale.scale"), "F32", &[512])?;
        l.mlp_layer_scale = take(tok_path, tok_base, tok_hdr, &format!("{p}.mlp_layer_scale.scale"), "F32", &[512])?;
        l.gate_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.mlp.gate_proj.weight"), "F32", &[1024, 512])?;
        l.up_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.mlp.up_proj.weight"), "F32", &[1024, 512])?;
        l.down_proj = take(tok_path, tok_base, tok_hdr, &format!("{p}.mlp.down_proj.weight"), "F32", &[512, 1024])?;
    }
    spec.pre_norm = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.norm.weight", "F32", &[512])?;
    spec.pre_output_proj_w = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.output_proj.weight", "F32", &[1024, 512])?;
    spec.pre_output_proj_b = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.output_proj.bias", "F32", &[1024])?;

    for u in 0..TTS_UPSAMPLE_BLOCKS {
        let p = format!("decoder.upsample.{u}");
        let b = &mut spec.upsample[u];
        b.transconv_w = take(tok_path, tok_base, tok_hdr, &format!("{p}.0.conv.weight"), "F32", &[1024, 1024, 2])?;
        b.transconv_b = take(tok_path, tok_base, tok_hdr, &format!("{p}.0.conv.bias"), "F32", &[1024])?;
        b.dwconv_w = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.dwconv.conv.weight"), "F32", &[1024, 1, 7])?;
        b.dwconv_b = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.dwconv.conv.bias"), "F32", &[1024])?;
        b.norm_w = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.norm.weight"), "F32", &[1024])?;
        b.norm_b = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.norm.bias"), "F32", &[1024])?;
        b.pwconv1_w = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.pwconv1.weight"), "F32", &[4096, 1024])?;
        b.pwconv1_b = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.pwconv1.bias"), "F32", &[4096])?;
        b.pwconv2_w = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.pwconv2.weight"), "F32", &[1024, 4096])?;
        b.pwconv2_b = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.pwconv2.bias"), "F32", &[1024])?;
        b.gamma = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.gamma"), "F32", &[1024])?;
    }

    spec.dec_in_conv_w = take(tok_path, tok_base, tok_hdr, "decoder.decoder.0.conv.weight", "F32", &[1536, 1024, 7])?;
    spec.dec_in_conv_b = take(tok_path, tok_base, tok_hdr, "decoder.decoder.0.conv.bias", "F32", &[1536])?;
    for blk_i in 0..TTS_DECODER_BLOCKS {
        let p = format!("decoder.decoder.{}.block", blk_i + 1);
        let in_c = DEC_IN_CH[blk_i];
        let out_c = DEC_OUT_CH[blk_i];
        let k = 2 * DEC_RATES[blk_i];
        let blk = &mut spec.dec_blocks[blk_i];
        blk.snake_alpha = take(tok_path, tok_base, tok_hdr, &format!("{p}.0.alpha"), "F32", &[in_c])?;
        blk.snake_beta = take(tok_path, tok_base, tok_hdr, &format!("{p}.0.beta"), "F32", &[in_c])?;
        blk.transconv_w = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.conv.weight"), "F32", &[in_c, out_c, k])?;
        blk.transconv_b = take(tok_path, tok_base, tok_hdr, &format!("{p}.1.conv.bias"), "F32", &[out_c])?;
        for r in 0..TTS_RESUNITS_PER_BLOCK {
            let rp = format!("{p}.{}", r + 2);
            let ru = &mut blk.res_units[r];
            ru.act1_alpha = take(tok_path, tok_base, tok_hdr, &format!("{rp}.act1.alpha"), "F32", &[out_c])?;
            ru.act1_beta = take(tok_path, tok_base, tok_hdr, &format!("{rp}.act1.beta"), "F32", &[out_c])?;
            ru.conv1_w = take(tok_path, tok_base, tok_hdr, &format!("{rp}.conv1.conv.weight"), "F32", &[out_c, out_c, 7])?;
            ru.conv1_b = take(tok_path, tok_base, tok_hdr, &format!("{rp}.conv1.conv.bias"), "F32", &[out_c])?;
            ru.act2_alpha = take(tok_path, tok_base, tok_hdr, &format!("{rp}.act2.alpha"), "F32", &[out_c])?;
            ru.act2_beta = take(tok_path, tok_base, tok_hdr, &format!("{rp}.act2.beta"), "F32", &[out_c])?;
            ru.conv2_w = take(tok_path, tok_base, tok_hdr, &format!("{rp}.conv2.conv.weight"), "F32", &[out_c, out_c, 1])?;
            ru.conv2_b = take(tok_path, tok_base, tok_hdr, &format!("{rp}.conv2.conv.bias"), "F32", &[out_c])?;
        }
    }
    spec.dec_out_snake_alpha = take(tok_path, tok_base, tok_hdr, "decoder.decoder.5.alpha", "F32", &[96])?;
    spec.dec_out_snake_beta = take(tok_path, tok_base, tok_hdr, "decoder.decoder.5.beta", "F32", &[96])?;
    spec.dec_out_conv_w = take(tok_path, tok_base, tok_hdr, "decoder.decoder.6.conv.weight", "F32", &[1, 96, 7])?;
    spec.dec_out_conv_b = take(tok_path, tok_base, tok_hdr, "decoder.decoder.6.conv.bias", "F32", &[1])?;

    let WeightArena { uploads, cursor, total_payload_bytes } = arena;
    spec.weight_bytes = cursor;
    ensure!(
        uploads.len() == EXPECTED_TOTAL_TENSORS,
        "expected {EXPECTED_TOTAL_TENSORS} tensors, planned {}",
        uploads.len()
    );
    Ok(Qwen3TtsWeightPlan {
        spec,
        uploads,
        total_payload_bytes,
        omitted_encoder_tensors,
        omitted_encoder_bytes,
    })
}

/// Stream every planned native tensor from disk into the resident GPU weight
/// arena in bounded 8 MiB chunks (zero extra 2.16 GiB host staging copy).
pub fn upload_weights(tts: &mut NativeTts, plan: &Qwen3TtsWeightPlan) -> Result<()> {
    let mut chunk = vec![0u8; UPLOAD_CHUNK_BYTES];
    let mut open_path: Option<PathBuf> = None;
    let mut file: Option<File> = None;

    for entry in &plan.uploads {
        if open_path.as_ref() != Some(&entry.file) {
            file = Some(
                File::open(&entry.file)
                    .with_context(|| format!("opening {}", entry.file.display()))?,
            );
            open_path = Some(entry.file.clone());
        }
        let f = file.as_mut().expect("opened file");
        f.seek(SeekFrom::Start(entry.file_data_offset))
            .with_context(|| format!("seeking {} for {}", entry.file.display(), entry.tensor_name))?;
        let mut remaining = entry.byte_len;
        let mut dst_off = entry.arena_offset;
        while remaining > 0 {
            let take = (remaining as usize).min(chunk.len());
            f.read_exact(&mut chunk[..take]).with_context(|| {
                format!("reading tensor {} from {}", entry.tensor_name, entry.file.display())
            })?;
            tts.upload(dst_off, &chunk[..take])
                .with_context(|| format!("uploading tensor {} to GPU", entry.tensor_name))?;
            dst_off += take as u64;
            remaining -= take as u64;
        }
    }
    tts.commit_weights().context("committing Qwen3-TTS weights")?;
    Ok(())
}

/// Stream every planned native tensor from disk directly into a pre-zeroed host
/// buffer slice (e.g. `PinnedHostWeightMirror::bytes_mut()` tagged
/// `"sidecar/tts/host-weights"`), preserving exact 256 B arena offsets with zero
/// extra 2.16 GiB heap staging copy.
pub fn pack_weights_into_slice(plan: &Qwen3TtsWeightPlan, dst: &mut [u8]) -> Result<()> {
    pack_entries(&plan.uploads, plan.spec.weight_bytes, dst)
}

fn pack_entries(uploads: &[TensorUploadEntry], weight_bytes: u64, dst: &mut [u8]) -> Result<()> {
    let expected = usize::try_from(weight_bytes)
        .context("Qwen3-TTS weight_bytes exceeds usize")?;
    ensure!(
        dst.len() == expected,
        "Qwen3-TTS host mirror slice len {} != planned weight_bytes {expected}",
        dst.len()
    );
    let mut open_path: Option<PathBuf> = None;
    let mut file: Option<File> = None;

    for entry in uploads {
        if open_path.as_ref() != Some(&entry.file) {
            file = Some(
                File::open(&entry.file)
                    .with_context(|| format!("opening {}", entry.file.display()))?,
            );
            open_path = Some(entry.file.clone());
        }
        let f = file.as_mut().expect("opened file");
        f.seek(SeekFrom::Start(entry.file_data_offset))
            .with_context(|| {
                format!(
                    "seeking {} for {}",
                    entry.file.display(),
                    entry.tensor_name
                )
            })?;
        let start = usize::try_from(entry.arena_offset)
            .context("Qwen3-TTS tensor arena_offset overflow")?;
        let len = usize::try_from(entry.byte_len)
            .context("Qwen3-TTS tensor byte_len overflow")?;
        let end = start
            .checked_add(len)
            .context("Qwen3-TTS tensor arena end overflow")?;
        ensure!(
            end <= dst.len(),
            "Qwen3-TTS tensor {} range [{start}, {end}) exceeds host mirror len {}",
            entry.tensor_name,
            dst.len()
        );
        f.read_exact(&mut dst[start..end]).with_context(|| {
            format!(
                "reading tensor {} from {}",
                entry.tensor_name,
                entry.file.display()
            )
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::tts::required_cpu;

    fn add_meta(
        map: &mut BTreeMap<String, SafetensorMeta>,
        cursor: &mut u64,
        name: &str,
        dtype: &str,
        shape: &[usize],
    ) {
        let elem = if dtype == "BF16" { 2u64 } else { 4u64 };
        let bytes: u64 = shape.iter().fold(elem, |a, &d| a * d as u64);
        let start = *cursor;
        *cursor += bytes;
        map.insert(
            name.into(),
            SafetensorMeta {
                dtype: dtype.into(),
                shape: shape.to_vec(),
                data_offsets: [start, *cursor],
            },
        );
    }

    fn build_synthetic_headers() -> (BTreeMap<String, SafetensorMeta>, BTreeMap<String, SafetensorMeta>) {
        let mut main = BTreeMap::new();
        let mut mc = 0u64;
        add_meta(&mut main, &mut mc, "talker.model.text_embedding.weight", "BF16", &[151_936, 2048]);
        add_meta(&mut main, &mut mc, "talker.text_projection.linear_fc1.weight", "BF16", &[2048, 2048]);
        add_meta(&mut main, &mut mc, "talker.text_projection.linear_fc1.bias", "BF16", &[2048]);
        add_meta(&mut main, &mut mc, "talker.text_projection.linear_fc2.weight", "BF16", &[1024, 2048]);
        add_meta(&mut main, &mut mc, "talker.text_projection.linear_fc2.bias", "BF16", &[1024]);
        add_meta(&mut main, &mut mc, "talker.model.codec_embedding.weight", "BF16", &[3072, 1024]);
        add_meta(&mut main, &mut mc, "talker.codec_head.weight", "BF16", &[3072, 1024]);
        add_meta(&mut main, &mut mc, "talker.model.norm.weight", "BF16", &[1024]);
        for i in 0..TTS_TALKER_LAYERS {
            let p = format!("talker.model.layers.{i}");
            add_meta(&mut main, &mut mc, &format!("{p}.input_layernorm.weight"), "BF16", &[1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.post_attention_layernorm.weight"), "BF16", &[1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.q_proj.weight"), "BF16", &[2048, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.k_proj.weight"), "BF16", &[1024, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.v_proj.weight"), "BF16", &[1024, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.o_proj.weight"), "BF16", &[1024, 2048]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.q_norm.weight"), "BF16", &[128]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.k_norm.weight"), "BF16", &[128]);
            add_meta(&mut main, &mut mc, &format!("{p}.mlp.gate_proj.weight"), "BF16", &[3072, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.mlp.up_proj.weight"), "BF16", &[3072, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.mlp.down_proj.weight"), "BF16", &[1024, 3072]);
        }
        for i in 0..TTS_CP_LAYERS {
            let p = format!("talker.code_predictor.model.layers.{i}");
            add_meta(&mut main, &mut mc, &format!("{p}.input_layernorm.weight"), "BF16", &[1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.post_attention_layernorm.weight"), "BF16", &[1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.q_proj.weight"), "BF16", &[2048, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.k_proj.weight"), "BF16", &[1024, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.v_proj.weight"), "BF16", &[1024, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.o_proj.weight"), "BF16", &[1024, 2048]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.q_norm.weight"), "BF16", &[128]);
            add_meta(&mut main, &mut mc, &format!("{p}.self_attn.k_norm.weight"), "BF16", &[128]);
            add_meta(&mut main, &mut mc, &format!("{p}.mlp.gate_proj.weight"), "BF16", &[3072, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.mlp.up_proj.weight"), "BF16", &[3072, 1024]);
            add_meta(&mut main, &mut mc, &format!("{p}.mlp.down_proj.weight"), "BF16", &[1024, 3072]);
        }
        add_meta(&mut main, &mut mc, "talker.code_predictor.model.norm.weight", "BF16", &[1024]);
        for k in 0..(TTS_NUM_CODE_GROUPS - 1) {
            add_meta(&mut main, &mut mc, &format!("talker.code_predictor.model.codec_embedding.{k}.weight"), "BF16", &[2048, 1024]);
            add_meta(&mut main, &mut mc, &format!("talker.code_predictor.lm_head.{k}.weight"), "BF16", &[2048, 1024]);
        }

        let mut tok = BTreeMap::new();
        let mut tc = 0u64;
        // Include an unused encoder.* tensor to verify omission!
        add_meta(&mut tok, &mut tc, "encoder.dummy.weight", "F32", &[1024, 1024]);
        add_meta(&mut tok, &mut tc, "decoder.quantizer.rvq_first.input_proj.weight", "F32", &[256, 512, 1]);
        add_meta(&mut tok, &mut tc, "decoder.quantizer.rvq_first.output_proj.weight", "F32", &[512, 256, 1]);
        add_meta(&mut tok, &mut tc, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", "F32", &[2048]);
        add_meta(&mut tok, &mut tc, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", "F32", &[2048, 256]);
        add_meta(&mut tok, &mut tc, "decoder.quantizer.rvq_rest.input_proj.weight", "F32", &[256, 512, 1]);
        add_meta(&mut tok, &mut tc, "decoder.quantizer.rvq_rest.output_proj.weight", "F32", &[512, 256, 1]);
        for q in 0..(TTS_NUM_CODE_GROUPS - 1) {
            add_meta(&mut tok, &mut tc, &format!("decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"), "F32", &[2048]);
            add_meta(&mut tok, &mut tc, &format!("decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"), "F32", &[2048, 256]);
        }
        add_meta(&mut tok, &mut tc, "decoder.pre_conv.conv.weight", "F32", &[1024, 512, 3]);
        add_meta(&mut tok, &mut tc, "decoder.pre_conv.conv.bias", "F32", &[1024]);
        add_meta(&mut tok, &mut tc, "decoder.pre_transformer.input_proj.weight", "F32", &[512, 1024]);
        add_meta(&mut tok, &mut tc, "decoder.pre_transformer.input_proj.bias", "F32", &[512]);
        for i in 0..TTS_PRE_LAYERS {
            let p = format!("decoder.pre_transformer.layers.{i}");
            add_meta(&mut tok, &mut tc, &format!("{p}.input_layernorm.weight"), "F32", &[512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.post_attention_layernorm.weight"), "F32", &[512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.self_attn.q_proj.weight"), "F32", &[1024, 512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.self_attn.k_proj.weight"), "F32", &[1024, 512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.self_attn.v_proj.weight"), "F32", &[1024, 512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.self_attn.o_proj.weight"), "F32", &[512, 1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.self_attn_layer_scale.scale"), "F32", &[512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.mlp_layer_scale.scale"), "F32", &[512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.mlp.gate_proj.weight"), "F32", &[1024, 512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.mlp.up_proj.weight"), "F32", &[1024, 512]);
            add_meta(&mut tok, &mut tc, &format!("{p}.mlp.down_proj.weight"), "F32", &[512, 1024]);
        }
        add_meta(&mut tok, &mut tc, "decoder.pre_transformer.norm.weight", "F32", &[512]);
        add_meta(&mut tok, &mut tc, "decoder.pre_transformer.output_proj.weight", "F32", &[1024, 512]);
        add_meta(&mut tok, &mut tc, "decoder.pre_transformer.output_proj.bias", "F32", &[1024]);
        for u in 0..TTS_UPSAMPLE_BLOCKS {
            let p = format!("decoder.upsample.{u}");
            add_meta(&mut tok, &mut tc, &format!("{p}.0.conv.weight"), "F32", &[1024, 1024, 2]);
            add_meta(&mut tok, &mut tc, &format!("{p}.0.conv.bias"), "F32", &[1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.dwconv.conv.weight"), "F32", &[1024, 1, 7]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.dwconv.conv.bias"), "F32", &[1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.norm.weight"), "F32", &[1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.norm.bias"), "F32", &[1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.pwconv1.weight"), "F32", &[4096, 1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.pwconv1.bias"), "F32", &[4096]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.pwconv2.weight"), "F32", &[1024, 4096]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.pwconv2.bias"), "F32", &[1024]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.gamma"), "F32", &[1024]);
        }
        add_meta(&mut tok, &mut tc, "decoder.decoder.0.conv.weight", "F32", &[1536, 1024, 7]);
        add_meta(&mut tok, &mut tc, "decoder.decoder.0.conv.bias", "F32", &[1536]);
        for blk_i in 0..TTS_DECODER_BLOCKS {
            let p = format!("decoder.decoder.{}.block", blk_i + 1);
            let in_c = DEC_IN_CH[blk_i];
            let out_c = DEC_OUT_CH[blk_i];
            let k = 2 * DEC_RATES[blk_i];
            add_meta(&mut tok, &mut tc, &format!("{p}.0.alpha"), "F32", &[in_c]);
            add_meta(&mut tok, &mut tc, &format!("{p}.0.beta"), "F32", &[in_c]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.conv.weight"), "F32", &[in_c, out_c, k]);
            add_meta(&mut tok, &mut tc, &format!("{p}.1.conv.bias"), "F32", &[out_c]);
            for r in 0..TTS_RESUNITS_PER_BLOCK {
                let rp = format!("{p}.{}", r + 2);
                add_meta(&mut tok, &mut tc, &format!("{rp}.act1.alpha"), "F32", &[out_c]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.act1.beta"), "F32", &[out_c]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.conv1.conv.weight"), "F32", &[out_c, out_c, 7]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.conv1.conv.bias"), "F32", &[out_c]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.act2.alpha"), "F32", &[out_c]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.act2.beta"), "F32", &[out_c]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.conv2.conv.weight"), "F32", &[out_c, out_c, 1]);
                add_meta(&mut tok, &mut tc, &format!("{rp}.conv2.conv.bias"), "F32", &[out_c]);
            }
        }
        add_meta(&mut tok, &mut tc, "decoder.decoder.5.alpha", "F32", &[96]);
        add_meta(&mut tok, &mut tc, "decoder.decoder.5.beta", "F32", &[96]);
        add_meta(&mut tok, &mut tc, "decoder.decoder.6.conv.weight", "F32", &[1, 96, 7]);
        add_meta(&mut tok, &mut tc, "decoder.decoder.6.conv.bias", "F32", &[1]);
        (main, tok)
    }

    #[test]
    fn weight_plan_loads_exact_673_tensors_omits_encoder_and_aligns_to_256b() {
        let (main, tok) = build_synthetic_headers();
        let plan = build_weight_plan_from_headers(
            Path::new("/tmp/model.safetensors"),
            128,
            &main,
            Path::new("/tmp/speech_tokenizer/model.safetensors"),
            128,
            &tok,
        )
        .unwrap();

        assert_eq!(plan.uploads.len(), 673);
        assert_eq!(plan.omitted_encoder_tensors, 1);
        assert_eq!(plan.omitted_encoder_bytes, 1024 * 1024 * 4);
        // Exact verified HF payload bytes: 2,268,869,892 B = 2,163.76 MiB
        assert_eq!(plan.total_payload_bytes, 2_268_869_892);
        // Exact 256B-aligned static arena bytes
        assert_eq!(plan.spec.weight_bytes, 2_268_872_960);
        assert_eq!(plan.spec.weight_bytes % 256, 0);
        assert!(plan.uploads.iter().all(|u| u.arena_offset % 256 == 0));

        // Verify required_cpu() agrees with zero other_bytes
        let ledger = required_cpu(&plan.spec).unwrap();
        assert_eq!(ledger.weights_bytes, plan.spec.weight_bytes);
        assert_eq!(ledger.other_bytes, 0);
        assert_eq!(ledger.graphs_bytes, 0);

        // When CUTEAFD_NATIVE_LIB is provided, verify C++ cuteafd_tts_required
        // matches Rust required_cpu() down to the exact byte.
        if let Some(native_so) = std::env::var_os("CUTEAFD_NATIVE_LIB") {
            let native_so = PathBuf::from(native_so);
            if native_so.is_file() {
                let native_ledger = NativeTts::required(&native_so, &plan.spec).unwrap();
                assert_eq!(
                    native_ledger, ledger,
                    "C++ cuteafd_tts_required and Rust required_cpu must agree down to the exact byte"
                );
            }
        }
    }

    #[test]
    fn weight_plan_rejects_overlapping_tensor_byte_ranges_and_offset_overflow() {
        let (mut main, tok) = build_synthetic_headers();
        // Force talker.model.norm.weight to overlap talker.codec_head.weight by 2 bytes.
        let head_end = main["talker.codec_head.weight"].data_offsets[1];
        let norm_len = main["talker.model.norm.weight"].data_offsets[1]
            - main["talker.model.norm.weight"].data_offsets[0];
        main.get_mut("talker.model.norm.weight").unwrap().data_offsets =
            [head_end - 2, head_end - 2 + norm_len];

        let err = build_weight_plan_from_headers(
            Path::new("/tmp/model.safetensors"),
            128,
            &main,
            Path::new("/tmp/speech_tokenizer/model.safetensors"),
            128,
            &tok,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("overlapping safetensors byte ranges"),
            "unexpected error: {err:#}"
        );

        // Checked arithmetic rejects base + data_offsets overflow.
        let (clean_main, clean_tok) = build_synthetic_headers();
        let overflow_err = build_weight_plan_from_headers(
            Path::new("/tmp/model.safetensors"),
            u64::MAX - 8,
            &clean_main,
            Path::new("/tmp/speech_tokenizer/model.safetensors"),
            128,
            &clean_tok,
        )
        .unwrap_err();
        assert!(
            format!("{overflow_err:#}").contains("overflow"),
            "unexpected error: {overflow_err:#}"
        );
    }

    #[test]
    fn safetensors_header_rejects_eof_truncation_and_file_overlaps() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let write_shard = |name: &str, hdr_json: &str, payload_len: usize| -> PathBuf {
            let p = dir.path().join(name);
            let mut f = File::create(&p).unwrap();
            let hdr_bytes = hdr_json.as_bytes();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr_bytes).unwrap();
            f.write_all(&vec![0u8; payload_len]).unwrap();
            p
        };

        let valid_hdr = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}"#;
        let ok_path = write_shard("ok.safetensors", valid_hdr, 32);
        let (base, map) = read_safetensors_header(&ok_path).unwrap();
        assert_eq!(base, 8 + valid_hdr.len() as u64);
        assert_eq!(map.len(), 2);

        // 1 byte short of declared EOF -> must fail before any GPU arena allocation.
        let trunc_path = write_shard("truncated.safetensors", valid_hdr, 31);
        let trunc_err = read_safetensors_header(&trunc_path).unwrap_err();
        assert!(
            format!("{trunc_err:#}").contains("exceeds file size"),
            "unexpected truncation error: {trunc_err:#}"
        );

        // Overlapping ranges in file header -> must fail before any GPU arena allocation.
        let overlap_hdr = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[12,28]}}"#;
        let overlap_path = write_shard("overlap.safetensors", overlap_hdr, 32);
        let overlap_err = read_safetensors_header(&overlap_path).unwrap_err();
        assert!(
            format!("{overlap_err:#}").contains("overlapping safetensors byte ranges"),
            "unexpected overlap error: {overlap_err:#}"
        );
    }
}
