//! Join the offline MC plan to the actual decode inputs. Use raw JSON here
//! so the oracle does not duplicate the loader's selection or offset parser.
use super::{Tensor, projection};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_placement::formats::fitq_package::{Layer, visit_view};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

const BACKBONE: &str = "experts-00001-of-00001.safetensors";
const DRAFT: &str = "k8-compact-00001-of-00001.safetensors";
const FLAT: usize = 10235;

struct Shard {
    file: File,
    base: u64,
    header: Value,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let size = u64::from_le_bytes(prefix);
        ensure!(size <= file.metadata()?.len() - 8);
        let header = serde_json::from_reader((&mut file).take(size))?;
        Ok(Self {
            file,
            base: 8 + size,
            header,
        })
    }

    fn check(
        &self,
        index: &Value,
        shard: &str,
        h: &Tensor,
        id: usize,
        expected: usize,
    ) -> Result<()> {
        let name = h.name.as_str();
        ensure!(index[name] == shard, "{name}: shard");
        let offsets = &self.header[name]["data_offsets"];
        let start = offsets[0].as_u64().context("missing start")?;
        let end = offsets[1].as_u64().context("missing end")?;
        ensure!(
            self.base + start == h.byte_offset && end.checked_sub(start) == Some(h.byte_length),
            "{name}: extent"
        );
        ensure!(id == expected, "{name}: code");
        Ok(())
    }
}

#[test]
#[ignore = "requires verified FITQ_3P5_SAMPLES flat MC package"]
fn decode_planned_views() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap()).join("pkg-flat-3p5");
    check_views(&root, FLAT)
}

#[test]
#[ignore = "requires tiny FITQ Q3 2.5 MC package"]
fn tiny_q3_half_views() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap()).join("pkg-flat-2p5");
    check_views(&root, 10325)
}

fn check_views(root: &Path, code: usize) -> Result<()> {
    let mut shards = BTreeMap::new();
    let (backbone, compact) = (480, 96);
    for name in [BACKBONE, DRAFT] {
        shards.insert(name, Shard::open(&root.join(name))?);
    }
    for (view, suffix, draft) in [
        ("original", "", 0),
        ("k6-compact", ".k6", compact),
        ("k8-compact", ".k8", compact),
    ] {
        let path = root.join(format!("model{suffix}.safetensors.index.json"));
        let raw: Value = serde_json::from_slice(&fs::read(path)?)?;
        let index = &raw["weight_map"];
        let mut remaining = index.as_object().unwrap().clone();
        remaining.retain(|name, _| name.contains(".mlp.experts."));
        // Original keeps two fused native draft tensors instead of the
        // individual compact FITQ fields. Account for precisely those keys.
        if view == "original" {
            for field in ["down_proj", "gate_up_proj"] {
                let key = format!("mtp.layers.0.mlp.experts.{field}");
                assert_eq!(
                    remaining.remove(&key).unwrap(),
                    "original-00001-of-00001.safetensors"
                );
            }
        }
        assert_eq!(remaining.len(), (backbone + draft) * 5);
        let mut fields = BTreeMap::new();
        let mut actual = BTreeMap::<String, Layer>::new();
        let planned = visit_view(&root, view, |shard, h, id| {
            ensure!(
                remaining.remove(&h.name).is_some(),
                "duplicate or unselected {}",
                h.name
            );
            let expected = if h.name.starts_with("mtp.") {
                DRAFT
            } else {
                BACKBONE
            };
            ensure!(shard == expected, "unexpected physical bank for {}", h.name);
            shards[shard].check(index, shard, h, id, code)?;
            let (layer, _) = h.name.split_once(".experts.").unwrap();
            let entry = actual.entry(layer.to_owned()).or_default();
            let suffix = h.name.rsplit_once('.').unwrap().1;
            let counter = match suffix {
                "trellis" => &mut entry.trellis,
                "suh" | "svh" => &mut entry.signs,
                "fitq_srow" => &mut entry.row_scales,
                "fitq" => {
                    entry.codes = vec![id];
                    &mut entry.markers
                }
                _ => anyhow::bail!("unexpected field {}", h.name),
            };
            *counter += h.byte_length;
            entry.stored_bytes += h.byte_length;
            *entry.bytes_by_code.entry(code).or_default() += h.byte_length;
            fields.insert(h.name.clone(), h.clone());
            Ok(())
        })?;
        assert!(remaining.is_empty());
        assert_eq!(actual, planned);

        if code == 10325 {
            for layer in planned.values() {
                assert_eq!(layer.codes, [10325]);
                assert_eq!(layer.stored_bytes, 96 * (64 * 80 + 128 * 6 + 4));
                assert_eq!(layer.occupied_tiers([10325, 1033])?, [true, false]);
                assert_eq!(layer.occupied_tiers([1032, 10325])?, [false, true]);
                for pair in [
                    [25, 1033],
                    [1032, 25],
                    [25, 10325],
                    [10325, 25],
                    [10325, 10325],
                ] {
                    assert!(layer.occupied_tiers(pair).is_err());
                }
            }
        }
        if view == "k6-compact" {
            let key = "mtp.layers.0.mlp.experts.0.up_proj.trellis";
            let h = &fields[key];
            let neighbor = &fields["mtp.layers.0.mlp.experts.1.up_proj.trellis"];
            let bank = &shards[DRAFT];
            let wrong = index["lm_head.trellis"].as_str().unwrap();
            assert!(bank.check(index, wrong, h, code, code).is_err());
            assert!(bank.check(index, DRAFT, h, 4, code).is_err());
            let mut moved = h.clone();
            assert_eq!(moved.byte_length, neighbor.byte_length);
            moved.byte_offset = neighbor.byte_offset;
            assert!(bank.check(index, DRAFT, &moved, code, code).is_err());
            let mut short = h.clone();
            short.byte_length -= 1;
            assert!(bank.check(index, DRAFT, &short, code, code).is_err());
            bank.check(index, DRAFT, h, code, code)?;
        }

        let refs = fields.iter().map(|(k, h)| (k.as_str(), h)).collect();
        let mut counts = [0; 2];
        let mut worst = 0f64;
        let mut decoded = 0;
        for name in fields.keys() {
            if let Some(stem) = name.strip_suffix(".fitq") {
                let shard = index[name].as_str().unwrap();
                let file = &mut shards.get_mut(shard).unwrap().file;
                counts[usize::from(shard == DRAFT)] += 1;
                worst = worst.max(projection(file, &refs, stem, code as i32, (128, 128, 128))?);
                decoded += 1;
            }
        }
        assert_eq!(counts, [backbone, draft]);
        let bytes = actual.values().map(|layer| layer.stored_bytes).sum::<u64>();
        println!(
            "{view} fields={} bytes={bytes} backbone={backbone} draft={draft} full_matrices={decoded} max_abs={worst:e}",
            fields.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the encoder's three mixed MC packages"]
fn mixed_views() -> Result<()> {
    let samples = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap());
    for (package, high, high_rate) in [
        ("pkg-mix-3-4", 4, 4.0),
        ("pkg-mix-3-3p5-at-3p125", 10235, 3.5),
        ("pkg-mix-3-3p5-at-3p25", 10235, 3.5),
    ] {
        let root = samples.join(package);
        let widths: Value = serde_json::from_slice(&fs::read(root.join("WIDTHS.json"))?)?;
        for view in ["original", "k6-compact", "k8-compact"] {
            let mut counts = [0usize; 2];
            let mut expected = 0;
            let mut by_layer = BTreeMap::<String, BTreeMap<usize, u64>>::new();
            let mut fields = BTreeMap::new();
            let mut matrices = Vec::new();
            let layers = visit_view(&root, view, |shard, h, id| {
                fields.insert(h.name.clone(), h.clone());
                let Some(stem) = h.name.strip_suffix(".trellis") else {
                    return Ok(());
                };
                let rate = if stem.starts_with("mtp.") {
                    high_rate
                } else {
                    widths[stem].as_f64().context("missing encoder width")?
                };
                assert!(rate == 3.0 || rate == high_rate);
                let tier = usize::from(rate == high_rate);
                assert_eq!(id, [1033, high][tier]);
                counts[tier] += 1;
                // Tiny mixed experts are 256 × 128, transposed for down.
                let outputs = if stem.ends_with(".down_proj") {
                    256
                } else {
                    128
                };
                let bytes = 128 * (rate * 32.) as u64 + 2 * (256 + 128 + outputs) + 4;
                expected += bytes;
                let layer = stem.split_once(".experts.").unwrap().0.to_owned();
                let totals = by_layer.entry(layer).or_default();
                *totals.entry([1033, high][tier]).or_default() += bytes;
                if view == "k6-compact" {
                    matrices.push((shard.to_owned(), stem.to_owned(), id));
                }
                Ok(())
            })?;
            assert_eq!(
                counts.iter().sum::<usize>(),
                if view == "original" { 480 } else { 576 }
            );
            assert_eq!(by_layer.len(), layers.len());
            for (name, layer) in &layers {
                assert_eq!(layer.bytes_by_code, by_layer[name]);
                assert_eq!(
                    layer.occupied_tiers([1033, high])?,
                    [!name.starts_with("mtp."), true]
                );
            }
            assert_eq!(
                layers.values().map(|l| l.stored_bytes).sum::<u64>(),
                expected
            );
            let refs = fields.iter().map(|(k, h)| (k.as_str(), h)).collect();
            let mut files = BTreeMap::new();
            let mut worst = 0.0_f64;
            for (shard, stem, id) in matrices {
                if !files.contains_key(&shard) {
                    files.insert(shard.clone(), File::open(root.join(&shard))?);
                }
                let geometry = if stem.ends_with(".down_proj") {
                    (128, 256, 128)
                } else {
                    (256, 128, 256)
                };
                worst = worst.max(projection(
                    files.get_mut(&shard).unwrap(),
                    &refs,
                    &stem,
                    id as i32,
                    geometry,
                )?);
            }
            let rotation = if view == "k6-compact" {
                format!("{worst:e}")
            } else {
                "shared".to_owned()
            };
            println!("{package} {view} counts={counts:?} bytes={expected} max_abs={rotation}");
        }
    }
    Ok(())
}
