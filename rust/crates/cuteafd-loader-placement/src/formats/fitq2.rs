//! FITQ 2.0 planning by logical record. Stored signs are bitsets. Each device
//! projection owns two native 16-bit sign vectors, plus FP32 row scales.
use super::{
    fitq_package::Layer,
    trellis_core::{CoreContract, CoreProjection, CoreSplit, CoreWeightLayout},
};
use crate::{
    families::deepseek_v41::v41_exl3::fitq_decoder_pair, plan::checkpoint::CheckpointView,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::{
    formats::{
        exl3_contract::{mtp, routed},
        exl3_storage::{core_width, trellis_width, FITQ_Q4K6, FITQ_SPLIT_TIERS},
        fitq2::{check_slice, Kind, Manifest, Record},
    },
    Exl3Codebook, SafetensorsTensorMetadata,
};
use std::collections::{BTreeMap, BTreeSet};

pub fn layers(view: &CheckpointView) -> Result<usize> {
    let cfg = view.config()?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    usize::try_from(
        text["num_hidden_layers"]
            .as_u64()
            .or_else(|| text["n_layers"].as_u64())
            .context("missing FITQ backbone layer count")?,
    )
    .context("invalid layer count")
}

/// Only active backbone matrices reach a family contract. Stored MTP tensors
/// remain addressable in the physical inventory and consume no model arena.
pub(super) fn core(
    view: &CheckpointView,
    manifest: &Manifest,
    expected: &BTreeMap<String, Vec<usize>>,
    select: impl Fn(&str) -> bool,
    contract: impl Fn(&str) -> Option<CoreContract>,
) -> Result<BTreeMap<String, CoreProjection>> {
    let count = layers(view)?;
    let mut result = BTreeMap::new();
    for (name, r) in &manifest.records {
        let Kind::Linear { marker, .. } = &r.kind else {
            continue;
        };
        if mtp(name, count) || routed(name) || !select(name) {
            continue;
        }
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let c = contract(stem)
            .with_context(|| format!("{stem}: native keep-list forbids core quantization"))?;
        let shape = expected
            .get(&format!("{stem}.weight"))
            .or_else(|| expected.get(stem))
            .context("unknown FITQ core projection")?;
        ensure!(
            shape == &r.shape,
            "{name}: expected {shape:?}, found {:?}",
            r.shape
        );
        let bits = *marker as usize;
        ensure!(
            matches!(bits, 8 | FITQ_Q4K6),
            "{name}: unsupported FITQ core code"
        );
        c.validate_width(stem, core_width(bits))?;
        let projection = CoreProjection {
            stem: stem.to_owned(),
            bits,
            codebook: Exl3Codebook::FitqF32,
            shape: [r.shape[0], r.shape[1]],
            stored_outputs: r.shape[0],
            split: c.split,
            rotation: 128,
            source_bytes: r.parts.values().map(|p| p.byte_length).sum(),
        };
        projection.resident_bytes(1)?;
        ensure!(
            result.insert(stem.to_owned(), projection).is_none(),
            "duplicate FITQ core {stem}"
        );
    }
    Ok(result)
}

fn add(total: &mut u64, n: u64) -> Result<()> {
    *total = total.checked_add(n).context("FITQ byte count overflow")?;
    Ok(())
}

fn charge(
    layer: &mut Layer,
    code: usize,
    field: &str,
    part: &SafetensorsTensorMetadata,
) -> Result<()> {
    let bytes = part.byte_length;
    let target = match field {
        "streams" => &mut layer.trellis,
        "s_row" => &mut layer.row_scales,
        "bits" | "out_signs" => &mut layer.signs,
        _ => anyhow::bail!("unexpected routed part {field}"),
    };
    add(target, bytes)?;
    add(layer.bytes_by_code.entry(code).or_default(), bytes)?;
    add(&mut layer.stored_bytes, bytes)
}

/// Live matrix data on a participating device, before arena alignment and
/// decoder-specific tables. The staged sign vectors are 16-bit values.
/// Sharing the disk bitset or activation transform does not alias the weight
/// layout's input-vector slots.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct MatrixBytes {
    pub tiles: u64,
    pub row_scales: u64,
    pub input_signs: u64,
    pub output_signs: u64,
}

impl MatrixBytes {
    fn accumulate(&mut self, local: &Self) -> Result<()> {
        add(&mut self.tiles, local.tiles)?;
        add(&mut self.row_scales, local.row_scales)?;
        add(&mut self.input_signs, local.input_signs)?;
        add(&mut self.output_signs, local.output_signs)
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DenseSlice {
    /// One for matrices that stay whole. The placement solver assigns owners.
    pub tp: usize,
    pub shape: [usize; 2],
    pub bytes: MatrixBytes,
}

/// Use the same per-family geometry and loader layout as a staged projection.
/// No layout is inferred from a physical part name.
pub fn dense_slices(
    view: &CheckpointView,
    ranks: usize,
    expected: &BTreeMap<String, Vec<usize>>,
    split: impl Fn(&str) -> Option<CoreSplit>,
) -> Result<BTreeMap<String, DenseSlice>> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let manifest = view.fitq2().context("missing FITQ manifest")?;
    let projections = core(
        view,
        manifest,
        expected,
        |_| true,
        |stem| {
            split(stem).map(|split| CoreContract {
                family: "FITQ 2.0",
                widths: &[6, 8],
                split,
                padded_outputs: false,
                view_varying: false,
                wide_inputs: false,
            })
        },
    )?;
    projections
        .into_iter()
        .map(|(stem, p)| {
            let tp = if p.split == CoreSplit::Whole {
                1
            } else {
                ranks
            };
            let side = if p.split == CoreSplit::Input {
                TrellisSide::Input
            } else {
                TrellisSide::Output
            };
            let layout = CoreWeightLayout::new(&p, side, 0, tp).with_context(|| stem.clone())?;
            let [payload, input_signs, output_signs] = layout.allocation_extents();
            let row_scales = layout.codebook.row_scale_bytes(layout.shape[0]) as u64;
            let bytes = MatrixBytes {
                tiles: payload - row_scales,
                row_scales,
                input_signs,
                output_signs,
            };
            Ok((
                stem,
                DenseSlice {
                    tp,
                    shape: layout.shape,
                    bytes,
                },
            ))
        })
        .collect()
}

fn local(record: &Record, projection: &str, world: usize) -> Result<MatrixBytes> {
    ensure!(world != 0, "zero FITQ expert world");
    let [n, k] = record.shape.as_slice() else {
        anyhow::bail!("expected routed matrix")
    };
    let down = match projection {
        "down_proj" | "down" | "w2" => true,
        "gate_proj" | "up_proj" | "gate_up_proj" | "gate" | "up" | "gate_up" | "w1" | "w3" => false,
        _ => anyhow::bail!("unknown routed projection {projection}"),
    };
    // A fused FC1 becomes two separately sliced projection slots, each with
    // the full input vector. FC2 splits K, keeping every output row scale.
    let halves = if matches!(projection, "gate_up_proj" | "gate_up") {
        2
    } else {
        1
    };
    let divisor = world.checked_mul(halves).context("invalid FITQ world")?;
    let (rows, columns) = if down {
        ensure!(k % world == 0, "uneven routed K split");
        (*n, k / world)
    } else {
        ensure!(n % divisor == 0, "uneven routed N split");
        (n / divisor, *k)
    };
    check_slice(rows, columns)?;
    let matrix = record
        .parts
        .get("streams")
        .context("routed FITQ requires packed streams")?;
    let count = |extent: usize, bytes: u64| {
        (extent as u64)
            .checked_mul(halves as u64)
            .and_then(|v| v.checked_mul(bytes))
            .context("FITQ local vector bytes overflow")
    };
    Ok(MatrixBytes {
        tiles: matrix.byte_length / world as u64,
        row_scales: count(rows, 4)?,
        input_signs: count(columns, 2)?,
        output_signs: count(rows, 2)?,
    })
}

/// Validate per-layer programs and count the actual stored bytes. No marker
/// tensors exist. Count a shared signs record once, even across layer groups.
pub fn routed_plan(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
) -> Result<BTreeMap<String, Layer>> {
    visit(view, world, spark, a8, |_, _, _| Ok(()))
}

/// Active expert slices per layer on each participating rank. The reader
/// rejects uneven worlds, so the extents are identical on every rank.
pub fn routed_slices(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
) -> Result<(BTreeMap<String, Layer>, BTreeMap<String, MatrixBytes>)> {
    let mut slices = BTreeMap::new();
    let layers = inspect(view, world, spark, a8, |_, _, _| Ok(()), &mut slices)?;
    Ok((layers, slices))
}

pub(super) fn visit(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
    visit: impl FnMut(&str, &SafetensorsTensorMetadata, usize) -> Result<()>,
) -> Result<BTreeMap<String, Layer>> {
    inspect(view, world, spark, a8, visit, &mut BTreeMap::new())
}

fn inspect(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
    mut visit: impl FnMut(&str, &SafetensorsTensorMetadata, usize) -> Result<()>,
    slices: &mut BTreeMap<String, MatrixBytes>,
) -> Result<BTreeMap<String, Layer>> {
    let manifest = view.fitq2().context("expected FITQ 2.0 view")?;
    if a8 {
        manifest.a8.require_a8()?;
    }
    let count = layers(view)?;
    let mut result = BTreeMap::<String, Layer>::new();
    let mut seen = BTreeSet::new();
    let mut fc1 = BTreeMap::new();
    let mut members = Vec::new();
    for (name, r) in &manifest.records {
        let Kind::Linear { marker, sign_in } = &r.kind else {
            continue;
        };
        if mtp(name, count) {
            continue;
        }
        let key = *marker as usize;
        if !routed(name) {
            ensure!(
                matches!(key, 8 | FITQ_Q4K6),
                "{name}: unsupported FITQ core code"
            );
            continue;
        }
        let (layer, tail) = name
            .split_once(".experts.")
            .context("missing FITQ expert layer")?;
        let (expert, proj) = tail.split_once('.').context("missing FITQ projection")?;
        let proj = proj.strip_suffix(".weight").unwrap_or(proj);
        let slice = local(r, proj, world).with_context(|| name.clone())?;
        slices
            .entry(layer.to_owned())
            .or_default()
            .accumulate(&slice)?;
        if !matches!(proj, "down_proj" | "down" | "w2") {
            let value = (key, sign_in);
            ensure!(
                *fc1.entry((layer, expert)).or_insert(value) == value,
                "{name}: gate and up require matching codes and input signs"
            );
        }
        let entry = result.entry(layer.to_owned()).or_default();
        if !entry.codes.contains(&key) {
            entry.codes.push(key);
        }
        let signs = seen.insert(sign_in).then(|| &manifest.records[sign_in]);
        for record in std::iter::once(r).chain(signs) {
            for (field, part) in &record.parts {
                charge(entry, key, field, part)?;
                members.push((record.shard.as_str(), part, key));
            }
        }
    }
    for layer in result.values_mut() {
        layer.codes.sort_by_key(|k| trellis_width(*k));
        let pair = fitq_decoder_pair(
            &layer.codes.iter().copied().collect(),
            Exl3Codebook::FitqF32,
        )?;
        ensure!(
            !spark || pair == FITQ_SPLIT_TIERS,
            "unsupported Spark FITQ pair {pair:?}"
        );
    }
    members.sort_unstable_by_key(|(shard, p, _)| (*shard, p.byte_offset));
    for (shard, part, code) in members {
        visit(shard, part, code)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::trellis_core::{read_projections, CoreSplit, CoreWeightLayout};
    use crate::plan::checkpoint::{Checkpoint, CoreView};
    use cuteafd_loader_io::formats::{
        dense_trellis::TrellisSide,
        fitq2::{fixture::generate, MANIFEST},
    };
    use serde_json::Value;
    use std::fs;

    #[test]
    fn view_and_dense_planner_match_allocations() -> Result<()> {
        for split in [false, true] {
            let dir = tempfile::tempdir()?;
            let d = dir.path();
            let root = generate(d, split);
            let view = CheckpointView::select(d, CoreView::Original)?;
            assert!(!view.is_mc());
            let checkpoint = Checkpoint::open_view(&view)?;
            assert_eq!(checkpoint.tensors.len(), 8);
            assert_eq!(
                checkpoint.header("a").unwrap().byte_offset,
                root["meta"]["shards"][0]["data_offset"].as_u64().unwrap()
            );
            let expected = BTreeMap::from([
                ("model.layers.0.q_proj.weight".into(), vec![128, 256]),
                ("model.layers.0.k_proj.weight".into(), vec![128, 256]),
            ]);
            let core = read_projections(
                &checkpoint,
                &expected,
                |_| true,
                |_| {
                    Some(CoreContract {
                        family: "fitq2",
                        widths: &[6, 8],
                        split: CoreSplit::Input,
                        padded_outputs: false,
                        view_varying: false,
                        wide_inputs: false,
                    })
                },
            )?;
            assert_eq!(core.len(), 2);
            let slices = dense_slices(&view, 2, &expected, |_| Some(CoreSplit::Input))?;
            for p in core.values() {
                for ranks in [1, 2] {
                    let layout = CoreWeightLayout::new(p, TrellisSide::Input, 0, ranks)?;
                    let payload = if p.bits == 8 { 32768 } else { 24576 };
                    assert_eq!(
                        layout.bytes,
                        payload / ranks + 4 * 128 + 2 * (128 + 256 / ranks)
                    );
                    if ranks == 2 {
                        let slice = &slices[&p.stem];
                        assert_eq!(slice.shape, layout.shape);
                        let b = &slice.bytes;
                        assert_eq!(
                            layout.allocation_extents(),
                            [b.tiles + b.row_scales, b.input_signs, b.output_signs]
                        );
                        assert_eq!(
                            (b.input_signs, b.output_signs, b.row_scales),
                            (256, 256, 512)
                        );
                    }
                    assert_eq!(layout.bytes as u64, p.resident_bytes(ranks)?);
                    assert_eq!(
                        layout.bytes as u64,
                        layout.allocation_extents().into_iter().sum::<u64>()
                    );
                }
                assert!(CoreWeightLayout::new(p, TrellisSide::Output, 0, 2).is_err());
            }
            for mode in [
                CoreView::K6Compact,
                CoreView::K8Compact,
                CoreView::Fp8Compact,
            ] {
                assert!(CheckpointView::select(d, mode)
                    .unwrap_err()
                    .to_string()
                    .contains("one quantized core"));
            }
        }
        Ok(())
    }

    fn rename(root: &mut Value, from: &str, to: &str) {
        let obj = root["tensors"].as_object_mut().unwrap();
        let value = obj.remove(from).unwrap();
        obj.insert(to.into(), value);
    }

    #[test]
    fn fused_fc1_slices_each_half_and_expands_shared_input_per_slot() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let mut root = cuteafd_loader_io::formats::fitq2::fixture::generate_fused(d);
        rename(
            &mut root,
            "model.layers.0.q_proj.weight",
            "model.layers.0.mlp.experts.0.gate_up.weight",
        );
        fs::write(d.join(MANIFEST), serde_json::to_vec(&root)?)?;
        let view = CheckpointView::select(d, CoreView::Original)?;
        let (storage, slices) = routed_slices(&view, 2, false, false)?;
        let layer = "model.layers.0.mlp";
        assert_eq!(storage[layer].signs, 32 + 64);
        assert_eq!(
            slices[layer],
            MatrixBytes {
                tiles: 2 * 128 * 256 * 6 / 8,
                row_scales: 2 * 128 * 4,
                input_signs: 2 * 256 * 2,
                output_signs: 2 * 128 * 2
            }
        );
        // Four equal slices of the fused rows would fit H128, but each
        // independently sliced half would only have 64 rows.
        assert!(routed_slices(&view, 4, true, false).is_err());
        Ok(())
    }

    #[test]
    fn routed_preflight_ignores_mtp_and_visits_physical_ranges_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let mut root = generate(d, true);
        rename(
            &mut root,
            "model.layers.0.q_proj.weight",
            "model.layers.0.mlp.experts.0.down_proj.weight",
        );
        rename(
            &mut root,
            "model.layers.0.k_proj.weight",
            "mtp.layers.0.mlp.experts.0.up_proj.weight",
        );
        root["meta"]["a8_block_size"] = Value::Null;
        fs::write(d.join(MANIFEST), serde_json::to_vec(&root)?)?;
        let view = CheckpointView::select(d, CoreView::Original)?;
        assert!(routed_plan(&view, 1, false, true).is_err());
        assert!(routed_plan(&view, 3, true, false).is_err());
        let checkpoint = Checkpoint::inventory_view(&view)?;
        assert_eq!(
            crate::plan::experts_core::checkpoint_fitq_pair(&checkpoint, 1)?,
            Some(FITQ_SPLIT_TIERS)
        );
        assert_eq!(
            crate::formats::exl3_classify::classify_routed_exl3_codebook(
                &checkpoint,
                "qwen4moe",
                routed
            )?,
            Some(Exl3Codebook::FitqF32)
        );
        let plan = routed_plan(&view, 2, true, false)?;
        assert_eq!(plan.len(), 1);
        let layer = &plan["model.layers.0.mlp"];
        assert_eq!(layer.codes, [1046]);
        assert_eq!(layer.stored_bytes, 24576 + 512 + 16 + 32);
        assert_eq!(layer.markers, 0);
        let mut visited = Vec::new();
        let plan2 = crate::formats::fitq_package::visit_view(d, "original", |_, p, _| {
            visited.push(p.name.clone());
            Ok(())
        })?;
        assert_eq!(visited, ["a", "b", "c", "g"]);
        assert_eq!(plan, plan2);
        Ok(())
    }
}
