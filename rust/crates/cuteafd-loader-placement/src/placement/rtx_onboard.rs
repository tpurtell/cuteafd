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
        Ok(exl3_workspace(catalog, manifest, rows, tp, crate::plan::fitq_prefill::Request::Exact)?
            .into_iter().map(|(_, bytes)| bytes).collect())
    }
    else { fp8_workspace(catalog, manifest, rows, tp, family) }
}

/// `fp8-<family>[-format]/tp<tp>` scratch (and a BF16-input sibling's, when
/// installed) plus the TP2 BF16 partial plane.
fn fp8_workspace(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, family: &str) -> Result<Vec<u64>> {
    fp8_workspace_requests(catalog.fp8().context("fp8moe expert catalog missing")?, manifest, rows, tp, family)
}

/// The installed RTX package of `fp8`'s format for `family`: beside the program manifest (a WIP slot's share), else in
/// the image lib. Its layouts are `tp1` and `tp2`.
pub fn fp8_package(fp8: &crate::formats::fp8_experts::Fp8ExpertTensors, manifest: Option<&std::path::Path>, family: &str)
    -> Result<std::path::PathBuf> {
    let name = fp8.format().package_name(family);
    let parent = manifest.unwrap_or(std::path::Path::new(INSTALLED_MANIFEST)).parent()
        .context("program manifest directory")?;
    [parent.to_path_buf(), inventory::image_lib(manifest)].into_iter()
        .map(|lib| lib.join("fp8").join(&name))
        .find(|package| package.join("manifest.json").is_file())
        .with_context(|| format!("missing {name} package"))
}

/// One homogeneous native catalog view, including mixed-format checkpoints.
/// Returns the same requests as `expert_workspace_requests`, without reopening
/// the checkpoint or replacing its selected view.
pub fn fp8_workspace_requests(fp8: &crate::formats::fp8_experts::Fp8ExpertTensors,
    manifest: Option<&std::path::Path>, rows: u64, tp: usize, family: &str) -> Result<Vec<u64>> {
    ensure!([1, 2].contains(&tp) && (1..=4096).contains(&rows), "RTX workspace geometry");
    let shape = fp8.shape();
    let name = fp8.format().package_name(family);
    let package = fp8_package(fp8, manifest, family)?;
    if fp8.format() == crate::formats::fp8_experts::ExpertFormat::Nvfp4 {
        ensure!(package.join(format!("tp{tp}")).is_dir(), "missing {name}/tp{tp} package");
    }
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(package.join("manifest.json"))?)?;
    let scratch = inventory::fp8moe_scratch_bytes(&value, &format!("tp{tp}"), rows)?
        .with_context(|| format!("missing {name} tp{tp} scratch for {rows} rows"))?;
    let bf16 = package.with_file_name(format!("{name}-bf16"));
    let sibling = if bf16.join(format!("tp{tp}")).is_dir() {
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(bf16.join("manifest.json"))?)?;
        inventory::fp8moe_scratch_bytes(&manifest, &format!("tp{tp}"), rows)?
            .with_context(|| format!("missing BF16-input {name} scratch"))?
    } else { 0 };
    let mut requests = vec![scratch.max(sibling)];
    if tp == 2 { requests.push(rows * shape.hidden as u64 * 2); }
    Ok(requests)
}

/// The program manifest of an installed image, which every lookup without an explicit one reads.
const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

/// Locate an installed `<package>/<layout>` EXL3 directory beside `manifest` (or in `image_lib`; without one,
/// in the installed image), returning `Ok(None)` when absent so callers with a sealed census fallback can
/// distinguish an uninstalled layout from a malformed one.
pub fn exl3_layout_package(
    catalog: &crate::OfficialV41Catalog,
    manifest: Option<&std::path::Path>,
    layout: &str,
) -> Result<Option<std::path::PathBuf>> {
    let exl3 = catalog.exl3().context("EXL3 package lookup needs EXL3 expert headers")?;
    let manifest = manifest.unwrap_or(std::path::Path::new(INSTALLED_MANIFEST));
    let family = catalog
        .routed_experts()
        .geometry()?
        .family()
        .context("EXL3 routed geometry has no expert package family")?;
    let stem = exl3.package_name(family);
    let lib = inventory::image_lib(Some(manifest));
    let parent = manifest.parent().context("program manifest directory")?;
    let exl3_roots = [parent.join("exl3"), lib.join("exl3")];
    Ok(exl3_roots.iter().map(|r| r.join(&stem).join(layout)).find(|p| p.is_dir()))
}

/// Resolve the exact rank package used for the workspace plan and the native loader.
pub fn exl3_rank_package(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>,
    tp: usize) -> Result<std::path::PathBuf> {
    ensure!([1, 2].contains(&tp), "RTX EXL3 package topology");
    let layout = format!("rtx-tp{tp}");
    if let Some(dir) = exl3_layout_package(catalog, manifest, &layout)? {
        return Ok(dir);
    }
    let exl3 = catalog.exl3().context("EXL3 onboarding needs EXL3 expert headers")?;
    let family = catalog.routed_experts().geometry()?.family().context("EXL3 routed geometry has no expert package family")?;
    let lib = inventory::image_lib(manifest);
    let parent = manifest.unwrap_or(std::path::Path::new(INSTALLED_MANIFEST)).parent()
        .context("program manifest directory")?;
    let exl3_roots = [parent.join("exl3"), lib.join("exl3")];
    anyhow::bail!(
        "{}",
        exl3.codebook().missing_package_detail(family, exl3.decoder_tiers(), &layout, &exl3_roots)
    )
}

/// Whether a package rank root (`<package>/rtx-tp<n>` or `tp<world>-rank<r>`) ships A8 prefill programs:
/// any `m<capacity>-a8` export with its manifest. Which capacities need one is checked where
/// they bind ([`routed_capacity_manifest`]).
pub fn package_ships_a8(root: &std::path::Path) -> Result<bool> {
    for entry in std::fs::read_dir(root).with_context(|| format!("read {}", root.display()))? {
        let entry = entry?;
        let name = entry.file_name();
        let a8 = name.to_str().and_then(|name| name.strip_prefix('m')).and_then(|rest| rest.strip_suffix("-a8"))
            .is_some_and(|capacity| !capacity.is_empty() && capacity.bytes().all(|b| b.is_ascii_digit()));
        if a8 && entry.path().join("v41_exl3.json").is_file() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The routed prefill the RTX `tp` package of `catalog`'s experts runs under `request`:
/// [`crate::plan::fitq_prefill::Request::routed_for`] of whether the installed package ships A8
/// prefill programs. The package is read only when that decides.
pub fn exl3_routed_prefill(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, tp: usize,
    request: crate::plan::fitq_prefill::Request) -> Result<crate::plan::fitq_prefill::Policy> {
    use crate::plan::fitq_prefill::{Request, AUTO_INT8};
    let codebook = catalog.exl3().context("EXL3 onboarding needs EXL3 expert headers")?.codebook();
    let routed = request.routed();
    // Native MUL1 FC2 rows remain opt-in until each family passes qualification.
    if routed == Request::Auto && codebook == cuteafd_loader_io::Exl3Codebook::Mul1 {
        use cuteafd_core::ExpertGeometry;
        let geometry = catalog.routed_experts().geometry()?;
        if geometry.same_shape(&ExpertGeometry::GLM5_FLASH) || geometry.same_shape(&ExpertGeometry::QWEN4_MOE) {
            return Ok(crate::plan::fitq_prefill::Policy::Exact);
        }
    }
    let ships_a8 = (routed == Request::Int8 || routed == Request::Auto && AUTO_INT8.contains(&codebook))
        && package_ships_a8(&exl3_rank_package(catalog, manifest, tp)?)?;
    catalog.routed_prefill(request, ships_a8)
}

/// The export manifest one routed capacity runs: `m<capacity>`, its `m<capacity>-a8` prefill sibling under
/// resolved int8 prefill, or its `m<capacity>-a8-decode` sibling under int8 decode. A missing or mislabeled
/// sibling fails closed; it never sizes (or runs) another precision.
pub fn routed_capacity_manifest(root: &std::path::Path, codebook: cuteafd_loader_io::Exl3Codebook, capacity: u32,
    programs: impl Into<crate::plan::fitq_decode::RoutedPrograms>) -> Result<serde_json::Value> {
    routed_capacity_manifest_for(root, codebook, capacity, programs, false)
}

/// Build instructions for a missing compact program on either RTX or Spark.
pub const RAGGED_EXPORT_HINT: &str = " (ragged FITQ 2.0 layers require -ragged AOT exports built with --fitq-ragged / CUTEAFD_FITQ_RAGGED)";

/// [`routed_capacity_manifest`] with explicit `ragged` sibling selection (`#1537`).
pub fn routed_capacity_manifest_for(root: &std::path::Path, codebook: cuteafd_loader_io::Exl3Codebook, capacity: u32,
    programs: impl Into<crate::plan::fitq_decode::RoutedPrograms>, ragged: bool) -> Result<serde_json::Value> {
    let programs = programs.into();
    let path = root.join(programs.export_for(capacity, ragged)).join("v41_exl3.json");
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!(
        "read {}{}", path.display(),
        if ragged { RAGGED_EXPORT_HINT }
        else if programs.a8_decode(capacity) { " (int8 decode needs this export; EXL3_DECODE=exact keeps A16)" }
        else if programs.prefill.routed_a8(capacity) { " (int8 prefill needs this export; EXL3_PREFILL=exact keeps A16)" }
        else { "" }))?)?;
    codebook.check_aot_manifest(&value)?;
    programs.check_export_for(capacity, &value, ragged).with_context(|| path.display().to_string())?;
    Ok(value)
}

/// [`exl3_workspace`] at 16 bits.
pub fn exl3_workspace_exact(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize) -> Result<Vec<(String, u64)>> {
    exl3_workspace(catalog, manifest, rows, tp, crate::plan::fitq_prefill::Request::Exact)
}

/// Physical workspace and F32 routed output of the selected RTX package. The request
/// resolves as the engine binds it ([`exl3_routed_prefill`]): int8 prefill sizes the package's
/// `m<capacity>-a8` siblings.
pub fn exl3_workspace(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, request: crate::plan::fitq_prefill::Request) -> Result<Vec<(String, u64)>> {
    exl3_workspace_with_decode(catalog, manifest, rows, tp, request, crate::plan::fitq_decode::Decode::EXACT)
}

/// [`exl3_workspace`] with an opt-in `EXL3_DECODE` selection: routed INT8 decode replaces the
/// 16-bit decode capacities with `m{1,16,64}-a8-decode` on FITQ 2.0 packages.
pub fn exl3_workspace_with_decode(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, request: crate::plan::fitq_prefill::Request, decode: crate::plan::fitq_decode::Decode) -> Result<Vec<(String, u64)>> {
    Ok(exl3_rank_workspace(catalog, manifest, rows, tp, request, decode)?.requests)
}

/// Keep the selected capacity metadata alongside its physical requests so
/// family admission can inspect the exact programs that were priced.
pub struct Exl3RankWorkspace {
    pub requests: Vec<(String, u64)>,
    pub manifests: Vec<serde_json::Value>,
}

pub fn exl3_rank_workspace(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, request: crate::plan::fitq_prefill::Request, decode: crate::plan::fitq_decode::Decode) -> Result<Exl3RankWorkspace> {
    ensure!([1, 2].contains(&tp) && (1..=4096).contains(&rows), "RTX EXL3 workspace geometry");
    let exl3 = catalog.exl3().context("EXL3 onboarding needs EXL3 expert headers")?;
    if decode.routed == crate::plan::fitq_prefill::Policy::Int8 {
        ensure!(exl3.codebook() == cuteafd_loader_io::Exl3Codebook::FitqF32
            || (exl3.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1
                && catalog.routed_experts().geometry()? == cuteafd_core::ExpertGeometry::DEEPSEEK_V41),
            "{}={decode} requires FITQ 2.0 or V4.1 MUL1 routed experts", crate::plan::fitq_decode::KEY);
    }
    let fitq_prefill = exl3_routed_prefill(catalog, manifest, tp, request)?;
    let programs = crate::plan::fitq_decode::RoutedPrograms { prefill: fitq_prefill, decode: decode.routed, c6_decode: false };
    let shape = catalog.routed_experts();
    let geometry = shape.geometry()?;
    let root = exl3_rank_package(catalog, manifest, tp)?;
    let ernie = geometry == cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
    let capacities = programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), usize::try_from(rows)?)?;
    let manifests = capacities.into_iter().map(|capacity| -> Result<serde_json::Value> {
        let value = routed_capacity_manifest(&root, exl3.codebook(), capacity, programs)?;
        ensure!(value["hidden"].as_u64() == Some(shape.hidden as u64)
            && value["intermediate"].as_u64() == Some((shape.intermediate / tp) as u64)
            && value["experts"].as_u64() == Some(shape.experts as u64), "{} package geometry mismatch", root.display());
        ensure!(!geometry.exl3_bf16_input() || value.get("input_format").is_none_or(|v| v.as_str() == Some("bf16")),
            "{}/m{capacity} must take BF16 token rows", root.display());
        if exl3.codebook().is_fitq() {
            ensure!(value["bits"] == serde_json::json!(exl3.decoder_tiers()),
                "{}/{} FITQ decoder tiers differ from {:?}", root.display(),
                programs.export(capacity), exl3.decoder_tiers());
        }
        if ernie {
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
    check_native_rtx_rank(&manifests, geometry, exl3.decoder_tiers())
        .with_context(|| root.display().to_string())?;
    let mut requests = crate::serving_capacity::Exl3WorkspaceLayout::from_manifests_with_align(
        &manifests,
        !geometry.exl3_bf16_input(),
        Exl3Epilogue::Sum,
        crate::serving_capacity::Exl3WorkspaceAlign::for_rtx_geometry(geometry),
    )?
    .owners
    .into_iter()
    .map(|owner| (owner.name, owner.bytes))
    .collect::<Vec<_>>();
    requests.push(("output".into(), crate::serving_capacity::exl3_rtx_output_bytes(rows, shape.hidden as u64)?));
    Ok(Exl3RankWorkspace { requests, manifests })
}


/// Size the same standalone native A16 rank that the reduction plan and
/// resident slot binder accept. A paired rank may still use MUL1 INT8 decode.
pub fn check_native_rtx_rank(manifests: &[serde_json::Value], geometry: cuteafd_core::ExpertGeometry,
    tiers: &[usize]) -> Result<()> {
    let Some(book) = crate::plan::fitq_decode::native_a16_for_tiers(manifests, Some(tiers))? else { return Ok(()) };
    for m in manifests {
        ensure!(m["compute"] == serde_json::json!([12, 0]) && m["output_dtype"] == "fp32"
            && m["top_k"] == geometry.topk
            && m["activation"].as_str().unwrap_or("silu") == geometry.activation().exl3_manifest_name()
            && m["swiglu_limit"] == serde_json::json!(geometry.swiglu_limit()),
            "invalid native {} RTX slot geometry at m{}", book.marker(), m["capacity"]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::Exl3Codebook;
    use crate::plan::fitq_prefill::Policy;

    #[test]
    fn native_rtx_rank_requires_one_compatible_menu_across_phases() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
        use serde_json::json;
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        for (book, tiers) in [(Exl3Codebook::Mul1, [25, 3]), (Exl3Codebook::Mcg, [2, 6])] {
            let menu = book.native_slot_menu().unwrap();
            let rank = [SlotKernel::A16Decode, SlotKernel::A16Prefill].map(|kernel| {
                let prefill = kernel.prefill();
                json!({
                    "capacity": if prefill { 256 } else { 16 }, "decode_capacity": !prefill,
                    "compute": [12, 0], "output_dtype": "fp32", "top_k": geometry.topk,
                    "swiglu_limit": geometry.swiglu_limit(), "direct": false,
                    "requires_route_preparation": true, "warp_specialized": prefill,
                    "route_block": if prefill { 64 } else { 8 },
                    "bits": menu, "codebook": book.marker(), "native_info_version": 4,
                    "exl3_slots": {"abi_version": 1, "slot_count": 4, "slot_class": book.marker(),
                        "menu": menu, "tile_order": "input_major", "path": kernel.path(), "kernel": kernel.kernel()}
                })
            });
            check_native_rtx_rank(&rank, geometry, &tiers)?;
            check_native_rtx_rank(&rank, geometry, menu)?;
            assert!(check_native_rtx_rank(&[json!({"bits": tiers})], geometry, menu).is_err());
            assert!(check_native_rtx_rank(&rank, geometry, &[2, 2]).is_err());
            for (key, bad) in [("compute", json!([12, 1])), ("output_dtype", json!("bf16")),
                ("top_k", json!(1)), ("activation", json!("situ")), ("swiglu_limit", json!(null)),
                ("exl3_slots", json!(null))] {
                let mut invalid = rank.clone();
                invalid[1][key] = bad;
                assert!(check_native_rtx_rank(&invalid, geometry, &tiers).is_err(), "{key}");
            }
        }
        Ok(())
    }

    /// Int8 prefill sizes a package's A8 prefill siblings (#587, #898) and nothing else.
    #[test]
    fn fitq_int8_sizes_the_a8_prefill_siblings_and_fails_closed() -> Result<()> {
        let root = tempfile::tempdir()?;
        let write = |name: &str, codebook: Option<&str>, a8: bool| -> Result<()> {
            let directory = root.path().join(name);
            std::fs::create_dir_all(&directory)?;
            let capacity: u32 = name[1..].split('-').next().unwrap().parse()?;
            let mut manifest = serde_json::json!({"marker": name, "capacity": capacity});
            if let Some(codebook) = codebook { manifest["codebook"] = codebook.into(); }
            if codebook == Some("fitq") { manifest["fitq_abi"] = 1.into(); }
            if a8 { manifest["activations"] = "a8".into(); }
            Ok(std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&manifest)?)?)
        };
        // A Duel A qualification pair (#912) is invisible to both auto discovery
        // and explicit int8 serving, even though its A8 metadata names a valid form.
        write("m256", Some("mul1"), false)?;
        write("m256-qualify-int8", Some("mul1"), true)?;
        let private = root.path().join("m256-qualify-int8/v41_exl3.json");
        let mut candidate: serde_json::Value = serde_json::from_slice(&std::fs::read(&private)?)?;
        candidate["a8_form"] = "fc2_rows".into();
        crate::plan::fitq_prefill::check_a8_form(&candidate)?;
        std::fs::write(private, serde_json::to_vec(&candidate)?)?;
        assert!(!package_ships_a8(root.path())?);
        assert!(routed_capacity_manifest(root.path(), Exl3Codebook::Mul1, 256, Policy::Int8).is_err());
        assert_eq!(routed_capacity_manifest(root.path(), Exl3Codebook::Mul1, 256, Policy::Exact)?["marker"], "m256");
        for capacity in [128, 256, 4096] { write(&format!("m{capacity}"), Some("fitq"), false)?; }
        write("m256-a8", Some("fitq"), true)?;
        assert!(package_ships_a8(root.path())?);
        let read = |codebook, capacity, policy| routed_capacity_manifest(root.path(), codebook, capacity, policy);
        assert_eq!(read(Exl3Codebook::FitqF32, 256, Policy::Int8)?["marker"], "m256-a8");
        assert_eq!(read(Exl3Codebook::FitqF32, 256, Policy::Exact)?["marker"], "m256");
        // Decode capacities are A16 under either policy.
        assert_eq!(read(Exl3Codebook::FitqF32, 128, Policy::Int8)?["marker"], "m128");
        // A missing sibling names the opt-out; a mislabeled one is refused in both directions.
        let missing = format!("{:#}", read(Exl3Codebook::FitqF32, 4096, Policy::Int8).unwrap_err());
        assert!(missing.contains("m4096-a8") && missing.contains("EXL3_PREFILL=exact"), "{missing}");
        write("m4096-a8", Some("fitq"), false)?;
        assert!(read(Exl3Codebook::FitqF32, 4096, Policy::Int8).is_err());
        write("m4096", Some("fitq"), true)?;
        assert!(read(Exl3Codebook::FitqF32, 4096, Policy::Exact).is_err());
        // The A16 path accepts only the encodings the runtime binds (absent, null, "a16").
        for (label, accepted) in [(serde_json::json!("a16"), true), (serde_json::Value::Null, true),
            (serde_json::json!("A16"), false), (serde_json::json!("int8"), false), (serde_json::json!(16), false)] {
            std::fs::write(root.path().join("m128/v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                "marker": "m128", "capacity": 128, "codebook": "fitq", "fitq_abi": 1, "activations": label}))?)?;
            for policy in [Policy::Int8, Policy::Exact] {
                assert_eq!(read(Exl3Codebook::FitqF32, 128, policy).is_ok(), accepted, "{label} {policy}");
            }
        }
        // MUL1 siblings name their form (#898); one without it, or of another, is refused.
        write("m256", Some("mul1"), false)?;
        write("m256-a8", Some("mul1"), true)?;
        assert_eq!(read(Exl3Codebook::Mul1, 256, Policy::Exact)?["marker"], "m256");
        let unnamed = format!("{:#}", read(Exl3Codebook::Mul1, 256, Policy::Int8).unwrap_err());
        assert!(unnamed.contains("fc2_rows") && unnamed.contains("names none"), "{unnamed}");
        std::fs::write(root.path().join("m256-a8/v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "marker": "m256-a8", "capacity": 256, "codebook": "mul1", "activations": "a8", "a8_form": "fc2_rows"}))?)?;
        assert_eq!(read(Exl3Codebook::Mul1, 256, Policy::Int8)?["marker"], "m256-a8");
        Ok(())
    }
}
