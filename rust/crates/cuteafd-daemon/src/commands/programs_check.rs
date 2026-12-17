//! Check a built program table against its manifest and requested checkpoint family.
use anyhow::{Context, Result, ensure};
use clap::Args;
use cuteafd_ffi::{NativeLibrary, exlr8::{KernelFamily, KernelKind}};
use std::collections::BTreeSet;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub(crate) struct ProgramsCheckArgs {
    #[arg(long)]
    pub(crate) native_lib: PathBuf,
    #[arg(long)]
    pub(crate) manifest: PathBuf,
    #[arg(long, value_parser = ["coordinator", "spark"], requires = "exlr8_family")]
    pub(crate) exlr8_role: Option<String>,
    /// Explicit checkpoint family scopes, not inferred from the built inventory.
    #[arg(long, requires = "exlr8_role")]
    pub(crate) exlr8_family: Option<String>,
    /// Require all six typed Kimi PMUL programs in this role's linked table.
    #[arg(long, value_parser = ["coordinator", "spark"])]
    pub(crate) pmul_role: Option<String>,
}

/// SM counts of the supported coordinator cards (RTX 5090, RTX PRO 6000): the two
/// card plans a manifest may carry.
const CARD_SM_COUNTS: [usize; 2] = [170, 188];

pub(crate) fn run(args: ProgramsCheckArgs) -> Result<()> {
    // SAFETY: loading a native library runs its initializers; the build output is ours.
    let library = unsafe { NativeLibrary::load(&args.native_lib)? };
    // A build-time check runs with no GPU, and must hold for every supported card:
    // resolve card plans for each card's SM count, never the (absent) current device.
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&args.manifest).with_context(|| format!("reading {}", args.manifest.display()))?,
    )?;
    for sms in CARD_SM_COUNTS {
        let programs = library.programs()?.with_manifest_for_sms(&args.manifest, sms)?;
        let names: BTreeSet<&str> = programs.names().collect();
        if let Some(role) = &args.exlr8_role {
            validate_exlr8(&manifest, &names, role, args.exlr8_family.as_deref()
                .context("EXLR8 requires explicit checkpoint family scope")?,
                |name| Ok(programs.spec_for_sms(name, sms)?.clone()))?;
        }
    }
    let programs = library.programs()?.with_manifest_for_sms(&args.manifest, CARD_SM_COUNTS[0])?;
    let names: BTreeSet<&str> = programs.names().collect();
    validate_packed_inventories(&manifest)?;
    if let Some(role) = &args.pmul_role {
        let role = match role.as_str() {
            "coordinator" => cuteafd_ffi::pmul1x::Role::Rtx,
            "spark" => cuteafd_ffi::pmul1x::Role::Spark,
            _ => anyhow::bail!("unknown PMUL role {role}"),
        };
        let qualified = programs.pmul1x_role(role)?;
        for name in qualified.names() {
            programs.spec(&name)?;
        }
        println!("programs-check: {} PMUL role seal {}", role.name(), qualified.seal());
    }
    let exlr8 = expert_programs(names.iter().copied());
    println!("programs-check: {} programs ({} EXLR8: {}) validated against {}", names.len(), exlr8.len(),
        exlr8.iter().copied().collect::<Vec<_>>().join(","), args.manifest.display());
    Ok(())
}

fn validate_exlr8(manifest: &serde_json::Value, names: &BTreeSet<&str>, role: &str,
    requested: &str, spec: impl Fn(&str) -> Result<cuteafd_ffi::programs::ProgramSpec>) -> Result<()> {
    use KernelKind::*;
    let scopes: Vec<_> = requested.split([';', ',']).collect();
    ensure!(!scopes.is_empty() && scopes.iter().all(|scope| matches!(*scope, "glm" | "glmf")),
        "EXLR8 requires explicit checkpoint family scope glm and/or glmf");
    ensure!(matches!(role, "coordinator" | "spark"), "unsupported EXLR8 role {role}");
    for scope in scopes {
        let (family, key) = match scope {
            "glm" => (KernelFamily::Glm, "exlr8"),
            "glmf" => (KernelFamily::GlmFlash, "exlr8_glmf"),
            _ => unreachable!("validated family scope"),
        };
        let geometry = family.geometry();
        let exported = &manifest["families"][key];
        ensure!(exported["role"].as_str() == Some(role),
            "EXLR8 {scope} checkpoint requires {role} programs (hidden {}, experts {}), not {}",
            geometry.hidden, geometry.experts, exported["role"]);
        let recorded: BTreeSet<&str> = exported["programs"].as_array().context("manifest records no EXLR8 programs")?
            .iter().map(|p| p.as_str().context("EXLR8 program name")).collect::<Result<_>>()?;
        let present: BTreeSet<&str> = expert_programs(names.iter().copied()).into_iter()
            .filter(|name| name.starts_with(&format!("{key}_"))
                && (family != KernelFamily::Glm || !name.starts_with("exlr8_glmf_"))).collect();
        ensure!(!recorded.is_empty() && recorded == present,
            "EXLR8 {scope} library programs differ from its recorded {role} set");
        let mut required = vec![Routed, Group, GroupedDecode, GroupedA16, GroupedGroup];
        if role == "coordinator" { required.extend([Shared, SharedGroup]); }
        for kind in required {
            let name = family.program(kind);
            ensure!(recorded.contains(name), "EXLR8 {scope} checkpoint requires program {name}");
        }
        // Set equality proves inventory agreement, not that additional exports
        // satisfy the runtime ABI. Validate every recorded entry as serving does.
        validate_recorded_entries(manifest, &recorded, &spec)?;
    }
    Ok(())
}

fn validate_recorded_entries(manifest: &serde_json::Value, recorded: &BTreeSet<&str>,
    spec: impl Fn(&str) -> Result<cuteafd_ffi::programs::ProgramSpec>) -> Result<()> {
    let entries = manifest["programs"].as_array().context("manifest programs")?;
    for &name in recorded {
        let spec = spec(name)?;
        ensure!(spec.name == name, "EXLR8 program spec name mismatch for {name}");
        let mut matching = entries.iter().filter(|entry| entry["name"] == name);
        let entry = matching.next().context("recorded EXLR8 program entry missing")?;
        ensure!(matching.next().is_none(), "duplicate EXLR8 program entry {name}");
        cuteafd_ffi::exlr8::validate_entry(&spec, entry)?;
    }
    Ok(())
}

fn expert_programs<'a>(names: impl Iterator<Item = &'a str>) -> BTreeSet<&'a str> {
    names.filter(|n| n.starts_with("exlr8_") && !n.starts_with("exlr8_dense_")).collect()
}

/// Validate every coordinator family's packed-program inventory and Kimi
/// decode-bucket manifest contract present in a packaged `PROGRAMS.json`.
/// Families absent from a single-family WIP or Spark manifest are skipped;
/// any present family fails closed on unclassified or missing packed-path
/// programs (e.g., cross-family `dense_trellis_k6` union mismatches caught
/// on `v9.0.0-rc1`) or missing/malformed K4/K6/K8 `decode_route_thresholds`.
pub(crate) fn validate_packed_inventories(manifest: &serde_json::Value) -> Result<()> {
    cuteafd_family_kimi_k3::families::kimi_k3::device::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_kimi_k3::families::kimi_k3::context::validate_manifest_decode_buckets(manifest)?;
    cuteafd_family_step5::families::step5::serve::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_glm5::families::glm5::engine::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_qwen4::families::qwen4::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_deepseek_v4::families::deepseek_v4::engine::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_qwen3_5::families::qwen3_5::engine::DenseEngine::validate_manifest_packing_inventory(manifest)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_dense_programs_are_not_expert_programs() {
        let names = ["exlr8_a16_serving", "exlr8_shared_group", "exlr8_dense_trellis_o_tp2",
            "exlr8_dense_fp8_row_lm_head", "glm_norm"];
        let experts: Vec<_> = expert_programs(names.into_iter()).into_iter().collect();
        assert_eq!(experts, ["exlr8_a16_serving", "exlr8_shared_group"]);
    }

    #[test]
    fn additional_recorded_exports_are_validated_even_when_inventory_sets_match() {
        use cuteafd_ffi::programs::ProgramSpec;
        use std::cell::RefCell;
        for prefix in ["exlr8", "exlr8_glmf"] {
            let name = format!("{prefix}_a16_serving_core");
            let manifest = serde_json::json!({"programs":[{"name":name}]});
            let names = BTreeSet::from([name.as_str()]);
            let seen = RefCell::new(Vec::new());
            let error = validate_recorded_entries(&manifest, &names, |requested| {
                seen.borrow_mut().push(requested.to_owned());
                Ok(ProgramSpec { name: requested.into(), pointers: Vec::new(), scalar_kinds: Vec::new(),
                    capacity_rows: 64, geometry: serde_json::json!({}), scratch: Default::default() })
            }).unwrap_err();
            assert_eq!(*seen.borrow(), [name]);
            assert!(error.to_string().contains("core_only"), "{error}");
        }
    }

    #[test]
    fn glm_expert_inventory_cannot_seal_a_flash_checkpoint() {
        let manifest = serde_json::json!({"families":{"exlr8":{"role":"coordinator",
            "hidden":6144,"experts":256,"programs":["exlr8_a16_serving"]}},
            "programs":[{"name":"exlr8_a16_serving"}]});
        let names = BTreeSet::from(["exlr8_a16_serving"]);
        let error = validate_exlr8(&manifest, &names, "coordinator", "glmf", |_| unreachable!()).unwrap_err().to_string();
        assert!(error.contains("glmf checkpoint requires coordinator programs (hidden 4096, experts 288)"), "{error}");
        assert!(validate_exlr8(&manifest, &names, "coordinator", "", |_| unreachable!()).unwrap_err().to_string()
            .contains("explicit checkpoint family scope"));
    }

    #[test]
    fn all_families_packed_inventories_match_installed_and_ergo_union_manifest() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        let mut union: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let ergo: serde_json::Value = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json"
        ))?;
        let existing: BTreeSet<String> = union["programs"].as_array().context("programs")?.iter()
            .filter_map(|p| p["name"].as_str().map(str::to_owned)).collect();
        let merged = union["programs"].as_array_mut().context("programs mut")?;
        for entry in ergo["programs"].as_array().context("ergo programs")? {
            if let Some(name) = entry["name"].as_str() {
                if !existing.contains(name) {
                    merged.push(entry.clone());
                }
            }
        }
        union["families"]["dense_trellis_k6"]["static_row_policies"] =
            ergo["families"]["dense_trellis_k6"]["static_row_policies"].clone();

        // Every present coordinator family passes on the union manifest (including Ergo static trellis).
        validate_packed_inventories(&union)?;

        // Spark-only manifest (no coordinator target families, only qwen4moe routed receipt + ergo experts) passes.
        let spark = serde_json::json!({
            "families": {"ergo_exl3": {}, "qwen4moe": {}},
            "programs": [
                {"name": "ergo_exl3_grouped_4096", "geometry": {}},
                {"name": "qwen4moe_fp8_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "geometry": {}}
            ]
        });
        validate_packed_inventories(&spark)?;

        // Non-Kimi manifest carrying a dense_trellis_k6 K6 program without decode_route_thresholds passes.
        let non_kimi_trellis = serde_json::json!({
            "families": {"ergo_exl3": {}},
            "programs": [
                {"name": "ergo_exl3_grouped_4096", "geometry": {}},
                {"name": "dense_trellis_k6_trellis_non_kimi_op", "geometry": {"bits": 6}}
            ]
        });
        validate_packed_inventories(&non_kimi_trellis)?;

        // Kimi-only manifest (no dense_trellis_k6 programs or metadata) passes cleanly.
        let mut kimi_only = union.clone();
        kimi_only["programs"].as_array_mut().unwrap().retain(|p| {
            let name = p["name"].as_str().unwrap_or("");
            name.starts_with("kimik3_") || name.starts_with("kimik31_")
                || name.starts_with("kda_fused_")
                || matches!(name, "kda_commit_h96" | "kda_commit_h96_m128" | "kda_output_h96")
        });
        kimi_only["families"] = serde_json::json!({});
        validate_packed_inventories(&kimi_only)?;

        // Dropping decode_route_thresholds on an already-classified Ergo static K6/K8 program
        // passes packing_inventory alone, yet must fail closed in validate_packed_inventories
        // via Kimi's DecodeBuckets::from_manifest_rows gate.
        for target in [
            "dense_trellis_k6_trellis_ergo_qkv_mul1_static",
            "dense_trellis_k6_trellis_ergo_qkv_mul1_k8_static",
        ] {
            let mut dropped_thresholds = union.clone();
            let entry = dropped_thresholds["programs"].as_array_mut().unwrap().iter_mut()
                .find(|p| p["name"].as_str() == Some(target))
                .with_context(|| format!("missing Ergo static entry {target}"))?;
            assert!(
                entry["geometry"].as_object_mut().unwrap().remove("decode_route_thresholds").is_some(),
                "{target} fixture must start with decode_route_thresholds"
            );
            cuteafd_family_kimi_k3::families::kimi_k3::device::validate_manifest_packing_inventory(
                &dropped_thresholds,
            )?;
            let err = format!("{:#}", validate_packed_inventories(&dropped_thresholds).unwrap_err());
            assert!(
                err.contains(target) && err.contains("decode route thresholds missing"),
                "missing decode_route_thresholds on {target} must fail programs-check with clear error, got: {err}"
            );
        }

        // Injecting a K4 dense_trellis program without decode_route_thresholds (outside
        // dense_trellis_k6_* packing classification) also fails closed when Kimi is present.
        let mut missing_k4_thresholds = union.clone();
        missing_k4_thresholds["programs"].as_array_mut().unwrap().push(serde_json::json!({
            "name": "dense_trellis_k4_trellis_other_family_mul1",
            "geometry": {"bits": 4}
        }));
        let err = format!("{:#}", validate_packed_inventories(&missing_k4_thresholds).unwrap_err());
        assert!(
            err.contains("dense_trellis_k4_trellis_other_family_mul1")
                && err.contains("decode route thresholds missing"),
            "missing decode_route_thresholds on K4 program must fail programs-check, got: {err}"
        );

        // Fail closed for every family when an unclassified program is injected.
        for bad_name in [
            "dense_trellis_k6_trellis_ergo_unlisted_mul1_static",
            "kimik3_unlisted_packed_op",
            "step5_unlisted_packed_op",
            "glm_unlisted_packed_op_m4096",
            "ml4_unlisted_packed_op_m4096",
            "qwen4_unlisted_packed_op",
            "qwen35_unlisted_packed_op",
        ] {
            let mut mutated = union.clone();
            mutated["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": bad_name,
                "geometry": {}
            }));
            assert!(
                validate_packed_inventories(&mutated).is_err(),
                "unclassified program {bad_name} must fail programs-check packed inventory validation"
            );
        }

        // Dropping an Ergo static_row_policies entry while leaving its exported program fails closed.
        let mut dropped_policy = union.clone();
        dropped_policy["families"]["dense_trellis_k6"]["static_row_policies"].as_array_mut().unwrap().pop();
        assert!(validate_packed_inventories(&dropped_policy).is_err());

        // Dropping a required DeepSeek V4 packed program fails closed.
        let mut dropped_v4 = union.clone();
        dropped_v4["programs"].as_array_mut().unwrap()
            .retain(|p| p["name"].as_str() != Some("dsv4f_mhc_pre"));
        assert!(validate_packed_inventories(&dropped_v4).is_err());

        // Injecting all 50 SM120 V4.1 Duel B programs (25 exact + 25 live) listed in
        // families.dense_trellis_k6.v41_programs passes Kimi packing_inventory AND
        // DecodeBuckets::from_manifest_rows cleanly; dropping an exact entry from
        // v41_programs while leaving it in programs fails closed.
        let duel_b_shapes: &[(usize, usize, usize, usize, bool)] = &[
            (5120, 129280, 6, 1, true), (5120, 64640, 6, 1, true), (1280, 4096, 6, 1, false),
            (5120, 1280, 5, 1, false), (5120, 512, 5, 1, false), (1280, 32768, 5, 1, false),
            (8192, 5120, 5, 1, false), (5120, 2304, 5, 1, false), (5120, 1152, 5, 1, false),
            (2304, 5120, 5, 1, false), (1152, 5120, 5, 2, false),
            (15360, 5120, 4, 1, false), (5120, 1280, 4, 1, false), (5120, 512, 4, 1, false),
            (1280, 32768, 4, 1, false), (8192, 5120, 4, 1, false), (5120, 2304, 4, 1, false),
            (2304, 5120, 4, 1, false),
            (15360, 5120, 3, 1, false), (5120, 1280, 3, 1, false), (5120, 512, 3, 1, false),
            (1280, 32768, 3, 1, false), (8192, 5120, 3, 1, false), (5120, 2304, 3, 1, false),
            (2304, 5120, 3, 1, false),
        ];
        let mut with_duel_b = union.clone();
        let mut v41_stems = Vec::new();
        for live in [false, true] {
            for &(k, n, bits, side, f32_out) in duel_b_shapes {
                let dtype = if f32_out { "f32" } else { "bf16" };
                let stem = format!(
                    "v41_mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}{}",
                    if live { "_live" } else { "" }
                );
                v41_stems.push(stem.clone());
                let mut geom = serde_json::json!({
                    "abi_version": 16,
                    "bits": bits,
                    "codebook": "mul1",
                    "exact_row_cap": 64,
                    "decode_route_thresholds": [],
                    "counters_zero_on_create": true,
                });
                if live {
                    geom["live_rows"] = serde_json::json!(true);
                }
                with_duel_b["programs"].as_array_mut().unwrap().push(serde_json::json!({
                    "name": format!("dense_trellis_k6_{stem}"),
                    "capacity_rows": 64,
                    "geometry": geom,
                }));
            }
        }
        assert_eq!(v41_stems.len(), 50);
        with_duel_b["families"]["dense_trellis_k6"]["v41_programs"] = serde_json::json!(v41_stems);
        validate_packed_inventories(&with_duel_b)?;

        let mut unlisted_duel_b = with_duel_b.clone();
        unlisted_duel_b["families"]["dense_trellis_k6"]["v41_programs"].as_array_mut().unwrap().remove(0);
        assert!(
            validate_packed_inventories(&unlisted_duel_b).is_err(),
            "unlisted exact Duel B program must fail Kimi packed inventory validation"
        );
        Ok(())
    }

    #[test]
    #[ignore = "CPU only: validate an explicit PROGRAMS.json via CUTEAFD_PROGRAMS_CHECK_MANIFEST"]
    fn explicit_manifest_passes_packed_inventory_and_decode_buckets() -> Result<()> {
        let path = std::env::var("CUTEAFD_PROGRAMS_CHECK_MANIFEST")
            .context("set CUTEAFD_PROGRAMS_CHECK_MANIFEST to a PROGRAMS.json path")?;
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("reading {path}"))?,
        )?;
        validate_packed_inventories(&manifest)
    }
}
