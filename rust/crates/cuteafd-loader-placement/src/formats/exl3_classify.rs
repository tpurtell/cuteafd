//! Checkpoint-level routed EXL3 codebook classification (placed in Layer-1 placement
//! beside `plan::Checkpoint` so `exl3_storage` in `cuteafd-loader-io` stays independent
//! of `plan::Checkpoint`).
use std::collections::BTreeMap;

use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;

pub fn classify_routed_exl3_codebook(
    checkpoint: &crate::plan::Checkpoint,
    family: &str,
    is_routed_expert_tensor: impl Fn(&str) -> bool,
) -> anyhow::Result<Option<Exl3Codebook>> {
    if let Some(view) = checkpoint.view.as_ref().filter(|v| v.fitq2().is_some()) {
        let plan = super::fitq2::routed_plan(view, 1, false, false)?;
        return Ok((!plan.is_empty()).then_some(Exl3Codebook::FitqF32));
    }
    #[derive(Default)]
    struct StemState {
        trellis: bool,
        markers: Vec<Exl3Codebook>,
        srow: bool,
    }

    let mut stems = BTreeMap::<String, StemState>::new();
    let has_index = !checkpoint.weight_map.is_empty();
    let mut record = |name: &str, from_header: bool| -> anyhow::Result<()> {
        if !is_routed_expert_tensor(name) {
            return Ok(());
        }
        let Some((stem, suffix)) = name.rsplit_once('.') else {
            return Ok(());
        };
        if from_header && has_index {
            anyhow::ensure!(
                checkpoint.weight_map.contains_key(name),
                "{name}: {family} routed EXL3 header tensor is absent from checkpoint index"
            );
        }
        match suffix {
            "3inst" => anyhow::bail!("{name}: unsupported {family} routed EXL3 3INST codebook marker"),
            "su" | "sv" => anyhow::bail!("{name}: unsupported {family} packed EXL3 sign bitfield"),
            "trellis" | "mcg" | "mul1" | "fitq" | "fitq_srow" | "suh" | "svh" => {
                let entry = stems.entry(stem.to_owned()).or_default();
                match suffix {
                    "trellis" => entry.trellis = true,
                    "fitq_srow" => entry.srow = true,
                    marker => {
                        if let Some(codebook) = Exl3Codebook::from_marker(marker) {
                            if !entry.markers.contains(&codebook) {
                                entry.markers.push(codebook);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    };

    for tensor in &checkpoint.tensors {
        record(&tensor.meta.name, true)?;
    }
    for name in checkpoint.weight_map.keys() {
        record(name, false)?;
    }

    let mut resolved: Option<(String, Exl3Codebook)> = None;
    for (stem, mut state) in stems {
        state.markers.sort();
        if let [first, second, ..] = state.markers.as_slice() {
            anyhow::bail!(
                "{stem}: {family} routed EXL3 projection carries both .{} and .{} markers",
                first.marker(),
                second.marker()
            );
        }
        anyhow::ensure!(
            state.trellis,
            "{stem}: {family} routed EXL3 companion without .trellis"
        );
        let Some(&codebook) = state.markers.first() else {
            anyhow::bail!(
                "{stem}.trellis: {family} routed EXL3 projection lacks a .mcg, .mul1 or .fitq marker"
            );
        };
        anyhow::ensure!(
            state.srow == (codebook.is_fitq()),
            "{stem}: {family} routed EXL3 {}",
            if state.srow {
                "row scale .fitq_srow without a .fitq marker"
            } else {
                "FITQ projection lacks its .fitq_srow row scale"
            }
        );
        if let Some((first_stem, first_codebook)) = &resolved {
            if *first_codebook != codebook {
                let (low, high) = ((*first_codebook).min(codebook), (*first_codebook).max(codebook));
                anyhow::bail!(
                    "{stem}.{}: {family} routed experts mix {} and {} codebooks (conflicts with {first_stem}.{})",
                    codebook.marker(),
                    low.marker().to_ascii_uppercase(),
                    high.marker().to_ascii_uppercase(),
                    first_codebook.marker()
                );
            }
        } else {
            resolved = Some((stem, codebook));
        }
    }
    Ok(resolved.map(|(_, codebook)| codebook))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::exl3_storage::refuse_routed_fitq;
    use serde_json::Value;

    fn indexed(names: &[String]) -> crate::plan::Checkpoint {
        crate::plan::Checkpoint {
            view: None,
            snapshot: Default::default(),
            config: Value::Null,
            quantize_config: None,
            weight_map: names
                .iter()
                .map(|n| (n.clone(), "model.safetensors".into()))
                .collect(),
            tensors: Vec::new(),
            missing_shards: Vec::new(),
            shard_bytes: 0,
        }
    }

    fn routed_names(prefix: &str, experts: usize, suffixes: &[&str]) -> Vec<String> {
        (0..experts)
            .flat_map(|e| {
                ["w1", "w3", "w2"]
                    .into_iter()
                    .flat_map(move |p| suffixes.iter().map(move |s| format!("{prefix}.{e}.{p}.{s}")))
            })
            .collect()
    }

    #[test]
    fn routed_classification_accepts_uniform_fitq_and_rejects_mixed_or_incomplete_markers() {
        let routed = |name: &str| name.contains(".experts.");
        let classify = |names: &[String]| classify_routed_exl3_codebook(&indexed(names), "Test", routed);
        let fitq = routed_names("layers.1.experts", 4, &["trellis", "suh", "svh", "fitq", "fitq_srow"]);
        assert_eq!(classify(&fitq).unwrap(), Some(Exl3Codebook::Fitq));
        for (marker, codebook) in [("mcg", Exl3Codebook::Mcg), ("mul1", Exl3Codebook::Mul1)] {
            assert_eq!(
                classify(&routed_names("layers.1.experts", 4, &["trellis", "suh", "svh", marker])).unwrap(),
                Some(codebook)
            );
        }
        assert_eq!(classify(&[]).unwrap(), None);
        let without = |names: &[String], name: &str| {
            names.iter().filter(|n| *n != name).cloned().collect::<Vec<_>>()
        };
        let replace = |names: &[String], from: &str, to: &str| {
            names
                .iter()
                .map(|n| if n == from { to.to_owned() } else { n.clone() })
                .collect::<Vec<_>>()
        };
        let mut both = fitq.clone();
        both.push("layers.1.experts.0.w1.mcg".into());
        let mut mcg_with_srow = routed_names("layers.1.experts", 1, &["trellis", "suh", "svh", "mcg"]);
        mcg_with_srow.push("layers.1.experts.0.w2.fitq_srow".into());
        for (names, text) in [
            (
                without(&fitq, "layers.1.experts.2.w3.fitq_srow"),
                "layers.1.experts.2.w3: Test routed EXL3 FITQ projection lacks its .fitq_srow",
            ),
            (
                without(&fitq, "layers.1.experts.1.w2.fitq"),
                "lacks a .mcg, .mul1 or .fitq marker",
            ),
            (both, "carries both .mcg and .fitq markers"),
            (
                without(
                    &replace(&fitq, "layers.1.experts.3.w2.fitq", "layers.1.experts.3.w2.mul1"),
                    "layers.1.experts.3.w2.fitq_srow",
                ),
                "mix MUL1 and FITQ codebooks",
            ),
            (mcg_with_srow, "row scale .fitq_srow without a .fitq marker"),
            (
                without(&fitq, "layers.1.experts.0.w1.trellis"),
                "companion without .trellis",
            ),
        ] {
            let error = classify(&names).unwrap_err().to_string();
            assert!(error.contains(text), "{error}");
        }
        let mixed = replace(
            &routed_names("layers.1.experts", 2, &["trellis", "suh", "svh", "mcg"]),
            "layers.1.experts.1.w2.mcg",
            "layers.1.experts.1.w2.mul1",
        );
        assert!(classify(&mixed)
            .unwrap_err()
            .to_string()
            .contains("mix MCG and MUL1 codebooks"));
        assert!(refuse_routed_fitq("Test", Some(Exl3Codebook::Fitq))
            .unwrap_err()
            .to_string()
            .contains("unsupported Test routed EXL3 FITQ codebook"));
        assert_eq!(
            refuse_routed_fitq("Test", Some(Exl3Codebook::Mul1)).unwrap(),
            Some(Exl3Codebook::Mul1)
        );
    }
}
