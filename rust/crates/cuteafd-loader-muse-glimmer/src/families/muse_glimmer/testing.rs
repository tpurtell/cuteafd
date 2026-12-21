use super::{
    weights::{inventory, split},
    Config,
};
use anyhow::Result;
use cuteafd_loader_io::formats::fitq2::fixture::{generate_sparse_checkpoint, FixtureLinearSpec};
use std::{fs, path::Path};

pub(super) fn config() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../tests/4bc2b405-config.json")).unwrap()
}

pub fn fixture(dir: &Path) -> Result<()> {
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
                code: "fq6".into(),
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
    generate_sparse_checkpoint(dir, 1, 52, None, &signs, &linears, &exacts);
    let path = dir.join("config.json");
    let generated: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    root["quantization_config"] = generated["quantization_config"].clone();
    fs::write(path, serde_json::to_vec(&root)?)?;
    Ok(())
}
