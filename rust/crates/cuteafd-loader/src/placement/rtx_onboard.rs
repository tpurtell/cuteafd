//! RTX expert onboarding shared by every family whose routed experts run the
//! shared RTX expert packages (EXL3 mixed trellis, or fp8moe FP8 / NVFP4 /
//! BF16): exact header-only residency per routed layer, whole (TP1) and as
//! TP2 halves, and the installed package's workspace arena. The package family
//! comes from the routed geometry, so a family adds no onboarding code here.
use super::{inventory, Bytes2, ExpertCost};
use crate::serving_capacity::Exl3Epilogue;
use anyhow::{ensure, Context, Result};

/// Whole and (when `tp2`) TP2-half residency of each routed layer, from the
/// checkpoint's own expert headers.
pub fn expert_costs(catalog: &crate::OfficialV41Catalog, tp2: bool) -> Result<Vec<ExpertCost>> {
    if catalog.exl3().is_none() { return fp8_expert_costs(catalog, tp2); }
    let exl3 = catalog.exl3().context("EXL3 onboarding needs EXL3 expert headers")?;
    let shape = catalog.routed_experts();
    let cost = |layer, tp, rank| -> Result<Bytes2> {
        Ok(Bytes2 { resident: exl3.resident_arena_bytes(crate::V41Exl3Layer::Backbone(layer), tp, rank, false)?, staging: 0 })
    };
    (shape.first_layer..shape.layers).map(|layer| Ok(ExpertCost { whole: cost(layer, 1, 0)?,
        half: if tp2 { [cost(layer, 2, 0)?, cost(layer, 2, 1)?] } else { [Bytes2::default(); 2] },
        tp2, whole_supported: true, spark_ok: true })).collect()
}

/// fp8moe (FP8 block-128, NVFP4, MXFP4, BF16) residency over whole H128 blocks.
fn fp8_expert_costs(catalog: &crate::OfficialV41Catalog, tp2: bool) -> Result<Vec<ExpertCost>> {
    use crate::formats::fp8_experts::Slicing;
    let fp8 = catalog.fp8().context("RTX onboarding needs EXL3 or fp8moe expert headers")?;
    let shape = catalog.routed_experts();
    let coordinator = fp8.for_coordinator();
    (shape.first_layer..shape.layers).map(|layer| {
        let view = coordinator.for_layer_metadata(layer)?;
        let supported = view.format() == fp8.format();
        let cost = |tp, rank| -> Result<Bytes2> {
            let resident = view.projections().iter().try_fold(0u64, |sum, &p| -> Result<u64> {
                let (w, _) = view.slice_bytes_with(p, tp, rank, Slicing::Blocks(128))?;
                Ok(sum + (shape.experts * w).max(256) as u64
                    + view.scale_region_bytes_with(p, tp, rank, Slicing::Blocks(128))?.max(256) as u64)
            })?;
            Ok(Bytes2 { resident, staging: 0 })
        };
        // One RTX executor owns one homogeneous package; other native formats stay on Sparks.
        Ok(ExpertCost { whole: cost(1, 0)?,
            half: if tp2 { [cost(2, 0)?, cost(2, 1)?] } else { [Bytes2::default(); 2] },
            tp2: tp2 && supported, whole_supported: supported, spark_ok: true })
    }).collect()
}

/// The installed RTX expert package's arena at `rows` for TP1 or TP2, plus
/// the routed output. `family` names the family's fp8moe package
/// (`fp8-<family>[-format]`); EXL3 packages follow the routed geometry.
/// Missing packages fail closed rather than becoming zero scratch.
pub fn expert_workspace(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, family: &str) -> Result<u64> {
    ensure!([1, 2].contains(&tp), "RTX experts need TP1 or TP2");
    ensure!((1..=4096).contains(&rows), "RTX expert capacity must be 1..=4096 rows");
    expert_workspace_requests(catalog, manifest, rows, tp, family)?.into_iter()
        .try_fold(0u64, |sum, bytes| sum.checked_add(bytes)).context("RTX workspace sum overflow")
}

/// Physical CUDA requests, excluding expert weights and family exchange planes.
pub fn expert_workspace_requests(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, family: &str) -> Result<Vec<u64>> {
    ensure!([1, 2].contains(&tp) && (1..=4096).contains(&rows), "RTX workspace geometry");
    if catalog.exl3().is_some() {
        Ok(exl3_workspace(catalog, manifest, rows, tp)?.into_iter().map(|(_, bytes)| bytes).collect())
    }
    else { fp8_workspace(catalog, manifest, rows, tp, family) }
}

/// `fp8-<family>[-format]/tp<tp>` scratch (and a BF16-input sibling's, when
/// installed) plus the TP2 BF16 partial plane.
fn fp8_workspace(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, family: &str) -> Result<Vec<u64>> {
    fp8_workspace_requests(catalog.fp8().context("fp8moe expert catalog missing")?, manifest, rows, tp, family)
}

/// One homogeneous native catalog view, including mixed-format checkpoints.
/// Returns the same requests as `expert_workspace_requests`, without reopening
/// the checkpoint or replacing its selected view.
pub fn fp8_workspace_requests(fp8: &crate::formats::fp8_experts::Fp8ExpertTensors,
    manifest: Option<&std::path::Path>, rows: u64, tp: usize, family: &str) -> Result<Vec<u64>> {
    ensure!([1, 2].contains(&tp) && (1..=4096).contains(&rows), "RTX workspace geometry");
    let shape = fp8.shape();
    let name = fp8.format().package_name(family);
    // Beside the program manifest (a WIP slot's share), else the image lib.
    let parent = manifest.unwrap_or(std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json")).parent()
        .context("program manifest directory")?;
    let lib = [parent.to_path_buf(), inventory::image_lib(manifest)].into_iter()
        .find(|lib| lib.join("fp8").join(&name).join("manifest.json").is_file())
        .with_context(|| format!("missing {name} package"))?;
    if fp8.format() == crate::formats::fp8_experts::ExpertFormat::Nvfp4 {
        ensure!(lib.join("fp8").join(&name).join(format!("tp{tp}")).is_dir(), "missing {name}/tp{tp} package");
    }
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(lib.join("fp8").join(&name).join("manifest.json"))?)?;
    let scratch = inventory::fp8moe_scratch_bytes(&value, &format!("tp{tp}"), rows)?
        .with_context(|| format!("missing {name} tp{tp} scratch for {rows} rows"))?;
    let bf16 = lib.join("fp8").join(format!("{name}-bf16"));
    let sibling = if bf16.join(format!("tp{tp}")).is_dir() {
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(bf16.join("manifest.json"))?)?;
        inventory::fp8moe_scratch_bytes(&manifest, &format!("tp{tp}"), rows)?
            .with_context(|| format!("missing BF16-input {name} scratch"))?
    } else { 0 };
    let mut requests = vec![scratch.max(sibling)];
    if tp == 2 { requests.push(rows * shape.hidden as u64 * 2); }
    Ok(requests)
}

/// Resolve the exact rank package used for the workspace plan and the native loader.
pub fn exl3_rank_package(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>,
    tp: usize) -> Result<std::path::PathBuf> {
    ensure!([1, 2].contains(&tp), "RTX EXL3 package topology");
    let exl3 = catalog.exl3().context("EXL3 onboarding needs EXL3 expert headers")?;
    let family = catalog.routed_experts().geometry()?.family().context("EXL3 routed geometry has no expert package family")?;
    let stem = exl3.package_name(family);
    let lib = inventory::image_lib(manifest);
    let parent = manifest.unwrap_or(std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json")).parent()
        .context("program manifest directory")?;
    let layout = format!("rtx-tp{tp}");
    let exl3_roots = [parent.join("exl3"), lib.join("exl3")];
    let root = exl3_roots.iter().map(|r| r.join(&stem))
        .find(|p| p.join(&layout).is_dir())
        .ok_or_else(|| anyhow::anyhow!(
            "{}",
            exl3.codebook().missing_package_detail(family, exl3.decoder_tiers(), &layout, &exl3_roots)
        ))?;
    Ok(root.join(layout))
}

/// Physical workspace and F32 routed output of the selected RTX package.
pub(crate) fn exl3_workspace(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize) -> Result<Vec<(String, u64)>> {
    ensure!([1, 2].contains(&tp) && (1..=4096).contains(&rows), "RTX EXL3 workspace geometry");
    let exl3 = catalog.exl3().context("EXL3 onboarding needs EXL3 expert headers")?;
    let shape = catalog.routed_experts();
    let geometry = shape.geometry()?;
    let root = exl3_rank_package(catalog, manifest, tp)?;
    let bf16 = geometry == cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(usize::try_from(rows)?)?;
    let manifests = capacities.into_iter().map(|capacity| -> Result<serde_json::Value> {
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(
            root.join(format!("m{capacity}/v41_exl3.json")))?)?;
        exl3.codebook().check_aot_manifest(&value)?;
        ensure!(value["hidden"].as_u64() == Some(shape.hidden as u64)
            && value["intermediate"].as_u64() == Some((shape.intermediate / tp) as u64)
            && value["experts"].as_u64() == Some(shape.experts as u64), "{} package geometry mismatch", root.display());
        if bf16 {
            ensure!(value["capacity"].as_u64() == Some(u64::from(capacity))
                && value.get("input_format").is_none_or(|v| v.as_str() == Some("bf16"))
                && value["top_k"].as_u64() == Some(shape.topk as u64)
                && value["activation"].as_str() == Some("situ")
                && value["output_dtype"].as_str() == Some("fp32")
                && value["bits"] == serde_json::json!(exl3.decoder_tiers()),
                "{}/m{capacity} does not implement the selected ERNIE BF16/SiTU/FP32 decoder", root.display());
        }
        Ok(value)
    }).collect::<Result<Vec<_>>>()?;
    let mut requests = crate::serving_capacity::Exl3WorkspaceLayout::from_manifests(
        &manifests, !bf16, Exl3Epilogue::Sum)?.owners.into_iter().map(|owner| (owner.name, owner.bytes)).collect::<Vec<_>>();
    requests.push(("output".into(), crate::serving_capacity::exl3_rtx_output_bytes(rows, shape.hidden as u64)?));
    Ok(requests)
}

/// The `count` RTX expert layers of `routed` (ascending) under
/// `RTX_EXPERT_SPREAD` (#291): spread evenly through the routed stack, with
/// `routed[0]` kept on the Sparks while any layer stays remote, so every
/// prefill unit's first expert wave leaves at its first routed layer and each
/// RTX layer runs between Spark layers, while the other units' waves are out.
/// Count k takes routed position i when `floor(i k / R)` steps at i (R routed
/// layers): exactly k positions, never two adjacent while k <= R/2, and runs of
/// at most `ceil(k / (R - k))` above that. Without `spread` the layers are the
/// contiguous prefix `routed[..count]`.
pub fn onboard_layers(routed: &[usize], count: usize, spread: bool) -> Vec<usize> {
    let total = routed.len();
    assert!(count <= total, "{count} RTX expert layers exceed {total} routed layers");
    if !spread {
        return routed[..count].to_vec();
    }
    (0..total).filter(|&i| i * count / total != (i + 1) * count / total).map(|i| routed[i]).collect()
}

/// [`onboard_layers`] over a routed stack that runs in ordered stages, for a
/// family whose prefill runs only the first stage (V4.1's CED encoder, layers
/// 0..20, `v41_backbone_cache::ced`). Under `spread` the count fills the
/// stages in order: every earlier stage is wholly local, and the stage the
/// count ends in takes the spread of its remainder (its first layer on the
/// Sparks while any of it stays remote); later stages stay remote. Without
/// `spread` the layers are the prefix of the concatenated stages.
pub fn onboard_layers_by_stage(stages: &[&[usize]], count: usize, spread: bool) -> Vec<usize> {
    let routed: Vec<usize> = stages.concat();
    if !spread {
        return onboard_layers(&routed, count, false);
    }
    assert!(count <= routed.len(), "{count} RTX expert layers exceed {} routed layers", routed.len());
    let mut left = count;
    let mut local = Vec::with_capacity(count);
    for stage in stages {
        let take = left.min(stage.len());
        local.extend(onboard_layers(stage, take, true));
        left -= take;
    }
    local
}

#[cfg(test)]
mod spread_tests {
    use super::{onboard_layers, onboard_layers_by_stage};

    /// #291 V4.1 CED rule: prefill runs only encoder layers 0..20, so the
    /// count fills and spreads within 0..20 first and spills its remainder
    /// spread across 20..40 only past 20.
    #[test]
    fn staged_spread_fills_the_encoder_stage_before_the_decoder_stage() {
        let encoder: Vec<usize> = (0..20).collect();
        let decoder: Vec<usize> = (20..40).collect();
        let stages = [&encoder[..], &decoder[..]];
        for count in 0..=40 {
            let prefix = onboard_layers_by_stage(&stages, count, false);
            assert_eq!(prefix, (0..count).collect::<Vec<_>>());
            let local = onboard_layers_by_stage(&stages, count, true);
            assert_eq!(local.len(), count);
            assert!(local.windows(2).all(|pair| pair[0] < pair[1]));
            let (enc, dec): (Vec<usize>, Vec<usize>) = local.iter().partition(|&&layer| layer < 20);
            if count <= 20 {
                assert!(dec.is_empty(), "{count}: decoder layers {dec:?} before the encoder is full");
                assert_eq!(enc, onboard_layers(&encoder, count, true));
                assert!(count == 20 || !enc.contains(&0), "{count}: layer 0 must stay on the Sparks");
            } else {
                assert_eq!(enc, encoder, "{count}: the encoder stage is wholly local");
                assert_eq!(dec, onboard_layers(&decoder, count - 20, true));
                assert!(count == 40 || !dec.contains(&20), "{count}: layer 20 stays on the Sparks");
            }
        }
        // V4.1 min: 9 RTX layers spread through the encoder.
        assert_eq!(onboard_layers_by_stage(&stages, 9, true), [2, 4, 6, 8, 11, 13, 15, 17, 19]);
        // One stage is the plain spread.
        let routed: Vec<usize> = (0..43).collect();
        for count in 0..=43 {
            assert_eq!(onboard_layers_by_stage(&[&routed[..]], count, true), onboard_layers(&routed, count, true));
        }
    }

    fn runs(routed: &[usize], local: &[usize]) -> usize {
        let (mut longest, mut run) = (0, 0);
        for layer in routed {
            run = if local.contains(layer) { run + 1 } else { 0 };
            longest = longest.max(run);
        }
        longest
    }

    #[test]
    fn spread_keeps_the_first_routed_layer_remote_and_spaces_the_rest() {
        for (first, total) in [(0usize, 43usize), (1, 42), (3, 61), (0, 1), (2, 2)] {
            let routed: Vec<usize> = (first..first + total).collect();
            for count in 0..=total {
                let prefix = onboard_layers(&routed, count, false);
                assert_eq!(prefix, routed[..count]);
                let local = onboard_layers(&routed, count, true);
                assert_eq!(local.len(), count, "{total} routed, {count}");
                assert!(local.windows(2).all(|pair| pair[0] < pair[1]) && local.iter().all(|l| routed.contains(l)));
                if count < total {
                    assert!(!local.contains(&routed[0]), "routed[0] must stay on the Sparks ({total}, {count})");
                    let longest = runs(&routed, &local);
                    assert!(longest <= count.div_ceil(total - count), "{total}/{count}: run {longest}");
                    if 2 * count <= total { assert!(longest <= 1); }
                } else {
                    assert_eq!(local, routed);
                }
            }
        }
        // V4-Flash-0731 / ERNIE min shapes.
        let routed: Vec<usize> = (1..43).collect();
        assert_eq!(onboard_layers(&routed, 18, true), [3, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31, 33, 35, 38, 40, 42]);
    }
}
