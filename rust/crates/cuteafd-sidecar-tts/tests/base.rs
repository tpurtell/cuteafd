//! Metadata only, from Qwen/Qwen3-TTS-12Hz-0.6B-Base revision
//! 5d83992436eae1d760afd27aff78a71d676296fc (config.json and the raw
//! model.safetensors JSON header after its eight-byte length field).
use std::{collections::BTreeMap, path::Path};

use cuteafd_sidecar_tts::{
    config::Qwen3TtsConfig,
    weights::{
        base::validate_base_main, build_weight_plan_from_headers, parse_safetensors_header,
        SafetensorMeta,
    },
};

const CONFIG: &[u8] = include_bytes!("fixtures/base/config.json");
const HEADER: &[u8] = include_bytes!("fixtures/base/header.json");
const MAIN: &str = "model.safetensors";

fn header() -> BTreeMap<String, SafetensorMeta> {
    parse_safetensors_header(Path::new(MAIN), HEADER).unwrap()
}

#[test]
fn base_main_matches_checkpoint_but_cannot_enter_custom_voice() {
    let h = header();
    let path = Path::new(MAIN);
    assert_eq!(validate_base_main(CONFIG, path, &h).unwrap(), 17_708_672);
    let mut cfg = Qwen3TtsConfig::custom_voice_0b6_default();
    cfg.root = serde_json::from_slice(CONFIG).unwrap();
    assert!(cfg
        .validate()
        .unwrap_err()
        .to_string()
        .contains("custom_voice"));
    let err = build_weight_plan_from_headers(
        path,
        0,
        &h,
        Path::new("speech_tokenizer/model.safetensors"),
        0,
        &BTreeMap::new(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("Base speaker encoder"));
}

#[test]
fn base_requires_24khz_reference_embedding_matching_talker_and_no_speaker_ids() {
    let h = header();
    for (pointer, bad) in [
        (
            "/speaker_encoder_config/sample_rate",
            serde_json::json!(16000),
        ),
        ("/speaker_encoder_config/enc_dim", serde_json::json!(512)),
        ("/talker_config/spk_id", serde_json::json!({"vivian": 3065})),
        ("/talker_config/hidden_size", serde_json::json!(512)),
        ("/tts_model_type", serde_json::json!("custom_voice")),
    ] {
        let mut config: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
        *config.pointer_mut(pointer).unwrap() = bad;
        assert!(
            validate_base_main(&serde_json::to_vec(&config).unwrap(), Path::new(MAIN), &h).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn base_checks_speaker_and_talker_shapes_types_names_and_payload() {
    let path = Path::new(MAIN);
    for name in [
        "speaker_encoder.blocks.3.res2net_block.blocks.6.conv.weight",
        "speaker_encoder.fc.weight",
        "talker.model.text_embedding.weight",
    ] {
        let mut h = header();
        let original = h[name].clone();
        h.get_mut(name).unwrap().shape.reverse();
        assert!(validate_base_main(CONFIG, path, &h)
            .unwrap_err()
            .to_string()
            .contains("shape"));
        h.insert(name.into(), original.clone()).unwrap();
        h.get_mut(name).unwrap().dtype = "F16".into();
        assert!(validate_base_main(CONFIG, path, &h)
            .unwrap_err()
            .to_string()
            .contains("dtype"));
        h.insert(name.into(), original.clone()).unwrap();
        h.get_mut(name).unwrap().data_offsets[1] -= 2;
        assert!(validate_base_main(CONFIG, path, &h)
            .unwrap_err()
            .to_string()
            .contains("bytes"));
        h.remove(name);
        h.insert("unexpected.weight".into(), original);
        assert!(validate_base_main(CONFIG, path, &h)
            .unwrap_err()
            .to_string()
            .contains(name));
    }
}

#[test]
fn base_forbids_unclaimed_bytes_between_tensors() {
    let mut h = header();
    let last = h
        .values_mut()
        .max_by_key(|meta| meta.data_offsets[1])
        .unwrap();
    for offset in &mut last.data_offsets {
        *offset += 2;
    }
    assert!(validate_base_main(CONFIG, Path::new(MAIN), &h)
        .unwrap_err()
        .to_string()
        .contains("gap"));
}

#[test]
fn speaker_plan_maps_native_convolutions_in_execution_order() {
    use cuteafd_sidecar_tts::weights::base::plan_speaker_from_header;
    let h = header();
    let base = 8 + HEADER.len() as u64;
    let path = Path::new(MAIN);
    let plan = plan_speaker_from_header(CONFIG, path, base, &h).unwrap();
    assert_eq!(plan.uploads().len(), 76);
    let mut cursor = 0;
    for entry in plan.uploads() {
        let [lo, hi] = h[&entry.tensor_name].data_offsets;
        assert!(entry.tensor_name.starts_with("speaker_encoder."));
        assert_eq!(entry.file, path);
        assert_eq!(entry.file_data_offset, base + lo);
        assert_eq!(entry.byte_len, hi - lo);
        assert_eq!(entry.arena_offset, cursor);
        cursor += (hi - lo).next_multiple_of(256);
    }
    assert_eq!(cursor, 17_708_672 + 21 * 128);
    assert_eq!(plan.weight_bytes(), cursor);
    let offset = |name: &str| {
        plan.uploads()
            .iter()
            .find(|e| e.tensor_name == name)
            .unwrap()
            .arena_offset
    };
    assert_eq!(plan.layout().input.weight, 0);
    assert_eq!(
        plan.layout().blocks[2].res2net[6].bias,
        offset("speaker_encoder.blocks.3.res2net_block.blocks.6.conv.bias")
    );
    assert_eq!(
        plan.layout().attention_tdnn.weight,
        offset("speaker_encoder.asp.tdnn.conv.weight")
    );
    assert_eq!(plan.layout().fc.bias, offset("speaker_encoder.fc.bias"));
    assert!(plan
        .pack_into(&mut [])
        .unwrap_err()
        .to_string()
        .contains("slice len"));
    assert!(plan_speaker_from_header(CONFIG, path, u64::MAX, &h).is_err());
}

#[test]
fn speaker_rejects_shape_preserving_dilation_change() {
    let mut config: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
    config["speaker_encoder_config"]["enc_dilations"] = serde_json::json!([1, 2, 3, 5, 1]);
    assert!(validate_base_main(
        &serde_json::to_vec(&config).unwrap(),
        Path::new(MAIN),
        &header()
    )
    .unwrap_err()
    .to_string()
    .contains("geometry"));
}

/// BASE_SPEAKER_PREFIX points to bytes 0..=17766927 of the pinned main file.
/// This covers its entire speaker encoder and requires no Talker payload.
#[test]
#[ignore = "requires pinned Base speaker weights"]
fn pack_real_speaker_prefix() {
    use cuteafd_sidecar_tts::weights::base::plan_speaker_from_header;
    use std::{env, fs, path::PathBuf};
    let path = PathBuf::from(env::var_os("BASE_SPEAKER_PREFIX").unwrap());
    let source = fs::read(&path).unwrap();
    let base = 8 + HEADER.len();
    assert_eq!(&source[..8], &(HEADER.len() as u64).to_le_bytes());
    assert!(&source[8..base] == HEADER);
    assert_eq!(source.len(), base + 17_708_672);
    let h = header();
    let plan = plan_speaker_from_header(CONFIG, &path, base as u64, &h).unwrap();
    let mut arena = vec![0; plan.weight_bytes() as usize];
    plan.pack_into(&mut arena).unwrap();
    for (name, meta) in h
        .iter()
        .filter(|(name, _)| name.starts_with("speaker_encoder."))
    {
        let entry = plan
            .uploads()
            .iter()
            .find(|e| &e.tensor_name == name)
            .unwrap();
        let [lo, hi] = meta.data_offsets.map(|x| base + x as usize);
        let start = entry.arena_offset as usize;
        assert!(arena[start..start + hi - lo] == source[lo..hi], "{name}");
    }
}

/// BASE_FRONTEND_ORACLE contains paired 24 kHz mono F32LE *.pcm and
/// *.expected files from Qwen3TTS.extract_speaker_embedding immediately
/// before its BF16 cast. Emit *.native for downstream embedding comparison.
#[test]
#[ignore = "requires real audio and upstream Qwen3-TTS log-mels"]
fn speaker_frontend_oracle() {
    use cuteafd_sidecar_tts::speaker::SpeakerFrontend;
    use std::{env, fs, path::PathBuf};

    let dir = PathBuf::from(env::var_os("BASE_FRONTEND_ORACLE").unwrap());
    let frontend = SpeakerFrontend::default();
    let mut count = 0;
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "pcm") {
            continue;
        }
        let mut pcm = read_f32(&path);
        let expected = read_f32(&path.with_extension("expected"));
        let frames = frontend.extract(&pcm, 24_000).unwrap();
        let actual = frames.as_flattened();
        assert_eq!(actual.len(), expected.len());
        let mut max_err = 0_f32;
        let mut sum_sq = 0_f64;
        for (&value, reference) in actual.iter().zip(expected) {
            let error = (value - reference).abs();
            max_err = max_err.max(error);
            sum_sq += f64::from(error).powi(2);
        }
        let rms = (sum_sq / actual.len() as f64).sqrt();
        eprintln!("{} max={max_err} rms={rms}", path.display());
        assert!(max_err < 0.005 && rms < 5e-5);
        fs::write(
            path.with_extension("native"),
            actual
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(frontend.extract(&pcm, 16_000).is_err());
        assert!(frontend.extract(&pcm[..1279], 24_000).is_err());
        pcm[0] = f32::NAN;
        assert!(frontend.extract(&pcm, 24_000).is_err());
        count += 1;
    }
    assert!(count > 0);
}

#[test]
#[ignore = "requires pinned Base weights, real audio and upstream BF16 embeddings"]
fn speaker_encoder_oracle() {
    use cuteafd_sidecar_tts::{speaker::SpeakerEncoder, weights::base::plan_speaker_from_header};
    use std::{env, fs, path::PathBuf};
    let path = PathBuf::from(env::var_os("BASE_SPEAKER_PREFIX").unwrap());
    let plan = plan_speaker_from_header(CONFIG, &path, 8 + HEADER.len() as u64, &header()).unwrap();
    let encoder = SpeakerEncoder::from_plan(plan).unwrap();
    let dir = PathBuf::from(env::var_os("BASE_FRONTEND_ORACLE").unwrap());
    let mut count = 0;
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "pcm") {
            continue;
        }
        let pcm = read_f32(&path);
        let expected = read_f32(&path.with_extension("embedding"));
        let got = encoder.extract(&pcm, 24_000).unwrap();
        assert_eq!(expected.len(), got.len());
        let mut dot = 0_f64;
        let mut norm = 0_f64;
        let mut ref_norm = 0_f64;
        let mut max = 0_f64;
        for (a, b) in got.iter().zip(expected) {
            let a = f64::from(a.to_f32());
            let b = f64::from(b);
            dot += a * b;
            norm += a * a;
            ref_norm += b * b;
            max = max.max((a - b).abs());
        }
        let cosine = dot / (norm * ref_norm).sqrt();
        let relative = ((norm + ref_norm - 2. * dot).max(0.) / ref_norm).sqrt();
        eprintln!(
            "{} embedding cosine={cosine} relative_l2={relative} max={max}",
            path.display()
        );
        assert!(cosine > 0.999 && relative < 0.04);
        count += 1;
    }
    assert!(count > 0);
}

fn read_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap();
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
