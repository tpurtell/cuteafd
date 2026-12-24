//! The configuration of a GLM-5.4 FITQ 2.0 package.
use serde_json::{json, Value};

/// `config.json` of zai-org/GLM-5.4-BF16.
pub fn official_config() -> Value {
    serde_json::from_str(include_str!("../../../tests/a546af7b-config.json")).unwrap()
}

pub fn config() -> Value {
    let mut config = official_config();
    config["quantization_config"] = json!({"quant_method": "fitq", "version": "2.0", "tile_order": "input_major",
        "manifest": cuteafd_loader_io::formats::fitq2::MANIFEST});
    config
}
