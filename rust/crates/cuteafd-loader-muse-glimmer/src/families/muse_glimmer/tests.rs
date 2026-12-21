use super::weights::{inventory, split};
use super::*;
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout;
use cuteafd_loader_io::formats::fitq2::fixture::{generate_sparse_checkpoint, FixtureLinearSpec};
use std::{fs, path::Path};

fn config() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../tests/4bc2b405-config.json")).unwrap()
}

fn fixture(dir: &Path) -> Result<()> {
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
#[test]
fn validates_rotary_schedule_and_cache_records() -> Result<()> {
    let mut root = config();
    let cfg = Config::parse(&root)?;
    root["text_config"]["layer_rope_theta"][3] = 500000.into();
    assert!(Config::parse(&root).is_err());
    for format in [
        GqaRowServingLayout::Bf16,
        GqaRowServingLayout::Fp8,
        GqaRowServingLayout::I8,
    ] {
        for ranks in [1, 2] {
            let kv = KvLayout::new(
                &cfg,
                ranks,
                MuseKvFormats {
                    full: format,
                    sliding: format,
                },
                128,
            )?;
            let bytes = format.record_bytes(2 / ranks, 128) as u64;
            assert_eq!(kv.geometry.ranks.len(), ranks);
            let r = &kv.geometry.ranks[0];
            assert_eq!(r.persistent_unit_bytes, 13 * 64 * bytes);
            assert_eq!(r.active_state_per_sequence_bytes, 39 * 2176 * bytes);
            assert_eq!(r.retained_mark_bytes, 39 * 2048 * bytes);
        }
    }
    Ok(())
}
#[test]
fn dense_fitq2_k6() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;
    for ranks in [1, 2] {
        let weights = ck.weights(ranks - 1, ranks)?;
        assert_eq!(weights.dense.len(), 52 * 8);
        assert_eq!(weights.slices.len(), 52 * 4 + 3);
        assert_eq!(weights.vision.is_some(), ranks == 1);
        assert_eq!(weights.slices["lm_head.weight"].rows.len(), 202048 / ranks);
    }
    Ok(())
}
#[test]
#[ignore = "requires cached meta-models/Muse-Glimmer-1.5-30B snapshot"]
fn native_bf16() -> Result<()> {
    let ck = Checkpoint::open(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?))?;
    let one = ck.weights(0, 1)?;
    let a = ck.weights(0, 2)?;
    let b = ck.weights(1, 2)?;
    assert_eq!(a.arena.bytes(), b.arena.bytes());
    assert_eq!(one.vision.unwrap().bytes(), a.vision.unwrap().bytes());
    assert!(b.vision.is_none());
    assert_eq!(
        one.arena.bytes() + 2 * 6656 * (202048 + 4 * 52 + 1),
        a.arena.bytes() * 2
    );
    Ok(())
}
