use super::{
    weights::{inventory, split},
    Config,
};
use anyhow::Result;
use cuteafd_loader_io::formats::fitq2::fixture::{generate_sparse_checkpoint, FixtureLinearSpec};
use std::{fs, path::Path};

pub const GLIMMER_EXPORT_SHAPES: &[(&str, usize, usize, usize, &str)] = &[
    ("glimmer_q", 6656, 4096, 1, "bf16"),
    ("glimmer_kv", 6656, 256, 1, "bf16"),
    ("glimmer_o", 4096, 6656, 1, "bf16"),
    ("glimmer_mlp_gu", 6656, 19968, 1, "bf16"),
    ("glimmer_mlp_down", 19968, 6656, 1, "bf16"),
    ("glimmer_q_tp2", 6656, 2048, 1, "bf16"),
    ("glimmer_kv_tp2", 6656, 128, 1, "bf16"),
    ("glimmer_o_tp2", 2048, 6656, 2, "f32"),
    ("glimmer_mlp_gu_tp2", 6656, 9984, 1, "bf16"),
    ("glimmer_mlp_down_tp2", 9984, 6656, 2, "f32"),
];

pub fn config() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../tests/4bc2b405-config.json")).unwrap()
}

pub fn fixture(dir: &Path) -> Result<()> {
    fixture_with_block(dir, None)
}

pub(super) fn fixture_with_block(dir: &Path, block: Option<Option<u64>>) -> Result<()> {
    fixture_with_codes(dir, block, |_, _| "fq6")
}

pub fn fixture_with_codes(
    dir: &Path,
    block: Option<Option<u64>>,
    code: impl Fn(i64, &str) -> &'static str,
) -> Result<()> {
    let mut root = config();
    let cfg = Config::parse(&root)?;
    let shapes = inventory(&cfg);
    let mut linears = Vec::new();
    let mut exacts = Vec::new();
    for (name, shape) in &shapes {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        if split(stem).is_some() {
            let layer = stem.split('.').nth(3).unwrap().parse()?;
            linears.push(FixtureLinearSpec {
                record_name: name.clone(),
                layer,
                role: stem.rsplit('.').next().unwrap().into(),
                shape: [shape[0], shape[1]],
                code: code(layer, stem).into(),
                sign_in: format!("{stem}.signs"),
                shard: 0,
            });
        } else {
            exacts.push((name.as_str(), "BF16", shape.clone(), -1, "exact", 0));
        }
    }
    let signs = linears
        .iter()
        .map(|p| (p.sign_in.as_str(), p.shape[1], p.layer, 0))
        .collect::<Vec<_>>();
    generate_sparse_checkpoint(dir, 1, 52, block, &signs, &linears, &exacts);
    let path = dir.join("config.json");
    let generated: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    root["quantization_config"] = generated["quantization_config"].clone();
    fs::write(path, serde_json::to_vec(&root)?)?;
    Ok(())
}
