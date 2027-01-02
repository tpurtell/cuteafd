//! Opt-in coordinator preflight for an already selected Stage A slice.
//! Only the planning process owns this view. A server must resolve and pin its
//! own copy of the same bundle before using any linked program.
use super::PlanArgs;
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    schema: u32,
    packages: Vec<Demand>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Demand {
    family: String,
    metadata: Value,
    options: Vec<String>,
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
    Ok(format.package_name(geometry))
}

pub(super) fn prepare(args: &mut PlanArgs) -> Result<Option<Workspace>> {
    let Some(path) = &args.expert_aot_bundle else {
        return Ok(None);
    };
    ensure!(args.layout, "expert AOT requires layout planning");
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let bundle: Bundle = serde_json::from_slice(&bytes)?;
    ensure!(
        bundle.schema == 1 && !bundle.packages.is_empty(),
        "expected nonempty expert AOT bundle v1"
    );
    let l1 = PathBuf::from(
        env::var_os("CUTEAFD_KERNEL_CACHE_DIR").context("missing CUTEAFD_KERNEL_CACHE_DIR")?,
    );
    let python = env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    let image = Path::new("/opt/cuteafd");
    let default = image.join("share/PROGRAMS.json");
    let source = args.workspace_manifest.as_deref().unwrap_or(&default);
    let parent = source.parent().context("program manifest directory")?;
    let root = tempfile::Builder::new().prefix("plan-").tempdir_in(&l1)?;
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
    // Placement probes both share/ and ../lib/. Keep both inside the private
    // workspace so a missing layout cannot fall back to a baked expert package.
    symlink("share", root.path().join("lib"))?;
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
        Sha256::digest(&bytes),
        keys.len()
    );
    args.workspace_manifest = Some(programs);
    Ok(Some(Workspace {
        _root: root,
        _pin: pin,
    }))
}
