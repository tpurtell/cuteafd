//! Shared test fixtures for `cuteafd-daemon` unit tests.
use anyhow::Result;
use std::path::Path;

/// Seed a minimal synthetic native EXLR8 v4 Kimi K3.1 checkpoint skeleton
/// (`config.json`, `experts/exlr8-layer-001.index.safetensors`, and
/// `manifests/exlr8-manifest-k1p5.json`).
pub fn seed_synthetic_kimi_exlr8_v4(snapshot: &Path) -> Result<()> {
    use cuteafd_loader::plan::exlr8::{pmul1x, v4};
    let mut cfg = cuteafd_loader::plan::testing::kimi_k3_config();
    cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
    let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
    cfg["text_config"]["dsa_config"] = serde_json::json!({
        "dsa_layers": full_attn,
        "index_num_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    });
    std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&cfg)?)?;

    let experts_dir = snapshot.join("experts");
    std::fs::create_dir_all(&experts_dir)?;
    let header = serde_json::to_vec(&serde_json::json!({
        "__metadata__": {
            "format": v4::FORMAT,
            "scheme": v4::SCHEME,
            "model": v4::MODEL,
        }
    }))?;
    let mut index_bytes = Vec::with_capacity(8 + header.len());
    index_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    index_bytes.extend_from_slice(&header);
    std::fs::write(experts_dir.join("exlr8-layer-001.index.safetensors"), index_bytes)?;

    let manifests_dir = snapshot.join("manifests");
    std::fs::create_dir_all(&manifests_dir)?;
    let routed_row = vec![1.5f64; pmul1x::UNITS];
    let gate_up = vec![routed_row; pmul1x::EXPERTS];
    let down = vec![1.5f64; pmul1x::EXPERTS];
    let shared_gu = vec![2.0f64; v4::SHARED_UNITS];
    let mut layers = serde_json::Map::new();
    for layer in v4::FIRST_MOE_LAYER..v4::LAYERS {
        layers.insert(
            layer.to_string(),
            serde_json::json!({
                "gate": &gate_up,
                "up": &gate_up,
                "down": &down,
                "shared": { "gate": &shared_gu, "up": &shared_gu, "down": 2.0 },
            }),
        );
    }
    let manifest = serde_json::json!({
        "format": v4::MANIFEST_FORMAT,
        "name": "k1p5",
        "version": "1",
        "source": "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
        "requires": {
            "trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"],
            "stores": [],
            "mixing": "none",
        },
        "layers": layers,
    });
    std::fs::write(
        manifests_dir.join("exlr8-manifest-k1p5.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    Ok(())
}
