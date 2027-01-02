//! Opt-in coordinator preflight for an already selected Stage A slice.
//! Only the planning process owns this view. A server must resolve and pin its
//! own copy of the same bundle before using any linked program.
use super::{PlanArgs, PlanOptions};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    aot_package::InstalledExperts,
    aot_pin::{pin_launch, LaunchPin},
};
use serde::Deserialize;
use serde_json::Value;
use std::{
    env, fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
};

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bundle {
    pub(super) schema: u32,
    pub(super) packages: Vec<Demand>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Demand {
    pub(super) family: String,
    pub(super) metadata: Value,
    pub(super) options: Vec<String>,
}

pub(super) struct Workspace {
    _root: tempfile::TempDir,
    _pin: LaunchPin,
}

// Use the verified package's identity, never a caller-supplied directory alias.
fn package_name(family: &str, manifest: &Value) -> Result<String> {
    let geometry = manifest["geometry"]
        .as_str()
        .context("missing expert geometry")?;
    ensure!(
        !geometry.is_empty()
            && geometry
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "invalid expert geometry"
    );
    if family == "exl3" {
        let book = cuteafd_loader_io::Exl3Codebook::manifest_codebook(manifest)?;
        let variants = manifest["variants"]
            .as_array()
            .context("missing EXL3 variants")?;
        let bits = &variants.first().context("empty EXL3 package")?["bits"];
        ensure!(
            variants.iter().all(|v| v["bits"] == *bits),
            "mixed EXL3 package tiers"
        );
        let tiers: Vec<usize> = serde_json::from_value(bits.clone())?;
        return Ok(book.package_name(geometry, &tiers));
    }
    use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
    let layouts = manifest["layouts"]
        .as_object()
        .context("missing FP8 layouts")?;
    let first = layouts.values().next().context("empty FP8 package")?;
    ensure!(
        layouts
            .values()
            .all(|v| v["weights"] == first["weights"] && v["input"] == first["input"]),
        "mixed FP8 package formats"
    );
    let format = match (first["weights"].as_str(), first["input"].as_str()) {
        (Some("fp8"), Some("bf16")) => ExpertFormat::Fp8Block128,
        (Some("mxfp4"), Some("bf16")) => ExpertFormat::Mxfp4,
        (Some("mxfp8"), Some("wire")) => ExpertFormat::Mxfp8,
        (Some("nvfp4"), Some("bf16")) => ExpertFormat::Nvfp4,
        (Some("bf16"), Some("bf16")) => ExpertFormat::Bf16,
        _ => anyhow::bail!("unexpected coordinator FP8 package input or weights"),
    };
    // Packer geometry encodes the weight format. The loader takes the bare
    // family and adds the storage suffix itself (shared/fp8_moe.cmake).
    let family = match format {
        ExpertFormat::Fp8Block128 | ExpertFormat::Mxfp4 => Some(geometry),
        ExpertFormat::Mxfp8 => geometry.strip_suffix("_mxfp8"),
        ExpertFormat::Bf16 => geometry.strip_suffix("_bf16"),
        ExpertFormat::Nvfp4 => {
            // CMake also exports these four under their distinct non-a4
            // names. They must never shadow a required *_nvfp4a4 manifest.
            if matches!(
                geometry,
                "glm_nvfp4" | "glmf_nvfp4" | "glmfdense_nvfp4" | "qwen4_nvfp4"
            ) {
                return Ok(format!("fp8-{}-nvfp4", geometry.trim_end_matches("_nvfp4")));
            }
            geometry
                .strip_suffix("_nvfp4a4")
                .or_else(|| geometry.strip_suffix("_nvfp4"))
        }
    }
    .filter(|name| !name.is_empty())
    .context("geometry does not match expert weight format")?;
    Ok(format.package_name(family))
}

pub(super) fn prepare(args: &PlanArgs, options: &mut PlanOptions) -> Result<Option<Workspace>> {
    let Some(path) = &args.expert_aot_bundle else {
        return Ok(None);
    };
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    resolve(&bytes, options).map(Some)
}

pub(super) fn private_view(
    layout: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
) -> Result<tempfile::TempDir> {
    let image = Path::new("/opt/cuteafd");
    let default = image.join("share/PROGRAMS.json");
    let source = layout.workspace_manifest.as_deref().unwrap_or(&default);
    let parent = source.parent().context("program manifest directory")?;
    // Keep the transient view on the container's temporary filesystem.
    // SIGKILL must not strand a manifest copy in the persistent kernel cache.
    let root = tempfile::Builder::new().prefix("plan-").tempdir()?;
    let share = root.path().join("share");
    fs::create_dir(&share)?;
    let programs = share.join("PROGRAMS.json");
    fs::copy(source, &programs).with_context(|| format!("reading {}", source.display()))?;
    // V4.1 separately sizes its dense FP8 programs and native dSpark experts.
    for name in ["V41_FP8_AOT.json", "V41_EXPERT_AOT.json"] {
        let path = parent.join(name);
        if path.try_exists()? {
            fs::copy(path, share.join(name))?;
        }
    }
    let native = parent.join("V41_EXPERT_WORKSPACES");
    if native.try_exists()? {
        symlink(native.canonicalize()?, share.join("V41_EXPERT_WORKSPACES"))?;
    }
    // Placement probes both share/ and ../lib/. Keep both inside the private
    // workspace so a missing layout cannot fall back to a baked expert package.
    symlink("share", root.path().join("lib"))?;
    layout.workspace_manifest = Some(programs);
    Ok(root)
}

pub(super) fn resolve(bytes: &[u8], options: &mut PlanOptions) -> Result<Workspace> {
    let layout = options
        .layout
        .as_mut()
        .context("expert AOT requires layout planning")?;
    let bundle: Bundle = serde_json::from_slice(bytes)?;
    ensure!(
        bundle.schema == 1 && !bundle.packages.is_empty(),
        "expected nonempty expert AOT bundle v1"
    );
    let l1 = PathBuf::from(
        env::var_os("CUTEAFD_KERNEL_CACHE_DIR").context("missing CUTEAFD_KERNEL_CACHE_DIR")?,
    );
    let python = env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    let root = private_view(layout)?;
    let share = root.path().join("share");
    let image = Path::new("/opt/cuteafd");
    let mut groups = Vec::new();
    for demand in bundle.packages {
        let installed = InstalledExperts::load(image, &demand.family)?;
        ensure!(
            installed.role() == "coordinator",
            "planning requires coordinator expert packages"
        );
        let group = installed.resolve(
            &l1,
            Path::new(&python),
            &serde_json::to_vec(&demand.metadata)?,
            &demand.options,
        )?;
        groups.push((demand.family, group));
    }
    let keys = groups
        .iter()
        .map(|(_, group)| group.group_key())
        .collect::<Vec<_>>();
    let id = root
        .path()
        .file_name()
        .and_then(|id| id.to_str())
        .context("invalid plan directory name")?;
    let pin = pin_launch(&l1, id, &keys, &[], || {
        groups.iter().try_for_each(|(_, group)| group.revalidate())
    })?;
    for (family, group) in &groups {
        let manifest = serde_json::from_slice(&fs::read(group.package().join("manifest.json"))?)?;
        let name = package_name(family, &manifest)?;
        let dir = share.join(family);
        fs::create_dir_all(&dir)?;
        symlink(group.package(), dir.join(&name))
            .with_context(|| format!("staging expert package {name}"))?;
    }
    use sha2::{Digest, Sha256};
    eprintln!(
        "[aot] coordinator plan expert_bundle_sha256={:x} pinned_groups={}",
        Sha256::digest(bytes),
        keys.len()
    );

    Ok(Workspace {
        _root: root,
        _pin: pin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinator_names_match_fp8_moe_cmake() {
        for (geometry, weights, expected) in [
            ("mimo", "fp8", "fp8-mimo"),
            ("mimop", "mxfp4", "fp8-mimop"),
            ("mimof", "mxfp4", "fp8-mimof"),
            ("glm", "fp8", "fp8-glm"),
            ("glmf", "fp8", "fp8-glmf"),
            ("qwen4", "fp8", "fp8-qwen4"),
            ("step5", "fp8", "fp8-step5"),
            ("ling33", "fp8", "fp8-ling33"),
            ("ling33_post10", "fp8", "fp8-ling33_post10"),
            ("nemochonk_nano", "mxfp4", "fp8-nemochonk_nano"),
            ("nemochonk_flash", "mxfp4", "fp8-nemochonk_flash"),
            ("step5_bf16", "bf16", "fp8-step5-bf16-weights"),
            ("step5_nvfp4", "nvfp4", "fp8-step5-nvfp4a4"),
            ("minimax_nvfp4a4", "nvfp4", "fp8-minimax-nvfp4a4"),
            ("inkling2_mxfp8", "mxfp8", "fp8-inkling2-mxfp8"),
            ("inkling2_nvfp4", "nvfp4", "fp8-inkling2-nvfp4a4"),
            ("inkling2_mini_mxfp8", "mxfp8", "fp8-inkling2_mini-mxfp8"),
            ("inkling2_mini_nvfp4", "nvfp4", "fp8-inkling2_mini-nvfp4a4"),
            ("glm_nvfp4", "nvfp4", "fp8-glm-nvfp4"),
            ("glm_nvfp4a4", "nvfp4", "fp8-glm-nvfp4a4"),
            ("glmf_nvfp4", "nvfp4", "fp8-glmf-nvfp4"),
            ("glmf_nvfp4a4", "nvfp4", "fp8-glmf-nvfp4a4"),
            ("glmfdense_nvfp4", "nvfp4", "fp8-glmfdense-nvfp4"),
            ("glmfdense_nvfp4a4", "nvfp4", "fp8-glmfdense-nvfp4a4"),
            ("qwen4_nvfp4", "nvfp4", "fp8-qwen4-nvfp4"),
            ("qwen4_nvfp4a4", "nvfp4", "fp8-qwen4-nvfp4a4"),
        ] {
            let input = if weights == "mxfp8" { "wire" } else { "bf16" };
            let manifest = serde_json::json!({
                "geometry": geometry,
                "layouts": {"tp1": {"weights": weights, "input": input}}
            });
            assert_eq!(
                package_name("fp8", &manifest).unwrap(),
                expected,
                "{geometry}"
            );
        }
    }
}
