//! The tiny 3-code Qwen4-like FITQ 2.0 package written by the real MCQ plan and writer (#1053 ticket (a)):
//! layer 0 holds run 2's 1.5 bpw codes `fq1p25 + fq1p75 + fq2` (expert 3's FC1 is `fq2`, its FC2 `fq1p75`),
//! layer 1 the pair `fq1p25 + fq2` and layer 2 a flat `fq1p25`; 4 experts, hidden = intermediate = 256,
//! an `fq6` core. `quantization/tests/test_mcq_fitq2.py::test_three_code_rust_fixture_is_in_sync` keeps
//! these files byte for byte equal to the writer's output.

use anyhow::{Context, Result};
use std::path::Path;

const CONFIG_JSON: &[u8] = include_bytes!("../../tests/fixtures/fitq2_writer_3code/config.json");
const MANIFEST_JSON: &[u8] = include_bytes!("../../tests/fixtures/fitq2_writer_3code/fitq_manifest.json");
const INDEX_JSON: &[u8] = include_bytes!("../../tests/fixtures/fitq2_writer_3code/model.safetensors.index.json");
const CUTEAFD_JSON: &[u8] = include_bytes!("../../tests/fixtures/fitq2_writer_3code/cuteafd.json");
const SHARD_HEADERS_JSON: &[u8] = include_bytes!("../../tests/fixtures/fitq2_writer_3code/shard_headers.json");

/// Write the package into `dir`: the writer's metadata files verbatim and each shard with the writer's
/// exact safetensors header and size, its tensor payloads zero (planning, pricing and binding read
/// headers and the manifest only).
pub fn materialize_fitq2_writer_3code(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, bytes) in [
        ("config.json", CONFIG_JSON),
        ("fitq_manifest.json", MANIFEST_JSON),
        ("model.safetensors.index.json", INDEX_JSON),
        ("cuteafd.json", CUTEAFD_JSON),
    ] {
        std::fs::write(dir.join(name), bytes)?;
    }
    let shards: serde_json::Value = serde_json::from_slice(SHARD_HEADERS_JSON)?;
    for (name, spec) in shards.as_object().context("shard_headers.json is not an object")? {
        let header = spec["header"].as_str().context("missing shard header")?.as_bytes();
        let total = spec["bytes"].as_u64().context("missing shard size")?;
        anyhow::ensure!(
            spec["data_offset"].as_u64() == Some(8 + header.len() as u64),
            "{name}: shard data offset disagrees with its header"
        );
        let mut bytes = Vec::with_capacity(usize::try_from(total)?);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.resize(usize::try_from(total)?, 0);
        std::fs::write(dir.join(name), bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::fitq2::{
        plan_routed_staging, resident_accounting, routed_slices, ExpertTileOrder, MatrixBytes,
        RoutedLayerStaging,
    };
    use crate::plan::checkpoint::{CheckpointView, CoreView};
    use cuteafd_loader_io::formats::{
        exl3_storage::{tile_bytes, FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q_SROW_HEADER_BYTES},
        fitq2::Kind,
    };

    const LAYERS: [(&str, &[usize]); 3] = [
        ("model.layers.0.mlp", &[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2]),
        ("model.layers.1.mlp", &[FITQ_FQ1P25, FITQ_FQ2]),
        ("model.layers.2.mlp", &[FITQ_FQ1P25, FITQ_FQ1P25]),
    ];
    /// `(gate/up code, down code)` per expert, as the Python fixture writes them.
    const CODES: [[(usize, usize); 4]; 3] = [
        [(FITQ_FQ1P25, FITQ_FQ1P25), (FITQ_FQ1P75, FITQ_FQ1P75), (FITQ_FQ2, FITQ_FQ2), (FITQ_FQ2, FITQ_FQ1P75)],
        [(FITQ_FQ1P25, FITQ_FQ1P25), (FITQ_FQ2, FITQ_FQ2), (FITQ_FQ1P25, FITQ_FQ1P25), (FITQ_FQ2, FITQ_FQ2)],
        [(FITQ_FQ1P25, FITQ_FQ1P25); 4],
    ];

    fn view() -> Result<(tempfile::TempDir, CheckpointView)> {
        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        Ok((dir, view))
    }

    /// Stored tile bytes of one layer's routed matrices at TP `world` (256 x 256 matrices).
    fn tiles(layer: usize, world: usize) -> u64 {
        let one = |code| ((256 / 16) * (256 / world / 16) * tile_bytes(code)) as u64;
        CODES[layer].iter().map(|&(fc1, fc2)| 2 * one(fc1) + one(fc2)).sum()
    }

    #[test]
    fn reader_takes_the_writers_low_code_markers() -> Result<()> {
        let (_dir, view) = view()?;
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        for (layer, experts) in CODES.iter().enumerate() {
            for (expert, &(fc1, fc2)) in experts.iter().enumerate() {
                for (projection, code) in [("gate_proj", fc1), ("up_proj", fc1), ("down_proj", fc2)] {
                    let name = format!("model.layers.{layer}.mlp.experts.{expert}.{projection}.weight");
                    let Kind::Linear { marker, .. } = manifest.records[&name].kind else {
                        anyhow::bail!("{name} is not a linear record");
                    };
                    assert_eq!(marker as usize, code, "{name}");
                    let streams = &manifest.records[&name].parts["streams"];
                    assert_eq!(streams.byte_length, 256 * tile_bytes(code) as u64, "{name}");
                }
            }
        }
        Ok(())
    }

    /// The per-layer planner orders each layer's own codes by tile bytes: 3 tiers for layer 0, the
    /// low + standard pair for layer 1 and the canonical flat `[x, x]` (slot 1 empty) for layer 2.
    #[test]
    fn per_layer_planner_stages_three_two_and_flat_layers() -> Result<()> {
        let (_dir, view) = view()?;
        for world in [1, 2] {
            for rank in 0..world {
                let plan = plan_routed_staging(&view, world, rank, false, false, ExpertTileOrder::InputMajor)?;
                assert_eq!(plan.len(), 3);
                for (layer, (prefix, tiers)) in LAYERS.iter().enumerate() {
                    let staged: &RoutedLayerStaging = &plan[*prefix];
                    staged.verify_accounting()?;
                    let markers: Vec<usize> = staged.tiers.iter().map(|t| t.marker as usize).collect();
                    assert_eq!(markers, *tiers, "{prefix}");
                    assert_eq!(staged.descriptor_map.len(), 3 * 4 * tiers.len(), "{prefix}");
                    for (index, tier) in staged.tiers.iter().enumerate() {
                        assert_eq!(tier.tile_bytes, tile_bytes(tier.marker as usize));
                        assert_eq!(tier.srow_header_bytes, FITQ_Q_SROW_HEADER_BYTES);
                        let fc1 = CODES[layer].iter().filter(|(c, _)| tiers.iter().position(|t| t == c) == Some(index)).count();
                        let fc2 = CODES[layer].iter().filter(|(_, c)| tiers.iter().position(|t| t == c) == Some(index)).count();
                        assert_eq!((tier.gate_count, tier.up_count, tier.down_count), (fc1, fc1, fc2), "{prefix} tier {index}");
                    }
                    // Every expert's descriptor names the slot of its own code, never the flat form's empty slot.
                    for (expert, &(fc1, fc2)) in CODES[layer].iter().enumerate() {
                        for (row, code) in [(0, fc1), (1, fc1), (2, fc2)] {
                            let word = staged.descriptor_map[row * 4 * tiers.len() + expert];
                            let slot = tiers.iter().position(|&t| t == code).unwrap();
                            assert_eq!(word >> 9, slot as i32, "{prefix} expert {expert} row {row}");
                        }
                    }
                    // Padding columns stay -1.
                    assert!(staged.descriptor_map.chunks(4 * tiers.len()).all(|row| row[4..].iter().all(|&w| w == -1)));
                    assert_eq!(staged.matrix_bytes.tiles, tiles(layer, world), "{prefix}");
                }
                let routed: Vec<_> = plan.values().collect();
                let accounting = resident_accounting(&[], &[], &routed)?;
                assert_eq!(accounting.other_bytes, 0);
                assert_eq!(accounting.routed_matrix_bytes.tiles, (0..3).map(|l| tiles(l, world)).sum::<u64>());
            }
        }
        Ok(())
    }

    /// Inventory pricing goes through `routed_slices -> inspect`, which now resolves 3 codes.
    #[test]
    fn slice_pricing_takes_every_layer() -> Result<()> {
        let (_dir, view) = view()?;
        for world in [1, 2] {
            let (layers, slices) = routed_slices(&view, world, false, false)?;
            for (layer, (prefix, tiers)) in LAYERS.iter().enumerate() {
                let mut codes = tiers.to_vec();
                codes.dedup();
                assert_eq!(layers[*prefix].codes, codes, "{prefix}");
                let MatrixBytes { tiles: sliced, .. } = slices[*prefix];
                assert_eq!(sliced, tiles(layer, world), "{prefix}");
            }
        }
        Ok(())
    }
}
