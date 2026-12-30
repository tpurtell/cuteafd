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
