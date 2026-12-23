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
    run_with_library(&library, &args)
}

fn run_with_library(library: &NativeLibrary, args: &ProgramsCheckArgs) -> Result<()> {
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
        cuteafd_family_deepseek_v41::families::deepseek_v41::v41_core_matrix::validate_loaded_v41_programs(
            &manifest, &programs, sms,
        )?;
        cuteafd_ffi::mul1_dense::validate_loaded_mul1_programs(&manifest, &programs, sms)?;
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

/// Validate every coordinator family's packed-program inventory, Kimi
/// decode-bucket manifest contract, and DeepSeek V4.1 `v41_programs` ABI
/// contract present in a packaged `PROGRAMS.json`.
/// Families absent from a single-family WIP or Spark manifest are skipped;
/// any present family fails closed on unclassified or missing packed-path
/// programs (e.g., cross-family `dense_trellis_k6` union mismatches caught
/// on `v9.0.0-rc1`), missing/malformed K4/K6/K8 `decode_route_thresholds`,
/// or V4.1 `v41_programs` operand/scalar/ABI mismatches (`#913`).
pub(crate) fn validate_packed_inventories(manifest: &serde_json::Value) -> Result<()> {
    cuteafd_family_kimi_k3::families::kimi_k3::device::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_kimi_k3::families::kimi_k3::context::validate_manifest_decode_buckets(manifest)?;
    cuteafd_family_step5::families::step5::serve::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_glm5::families::glm5::engine::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_qwen4::families::qwen4::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_deepseek_v4::families::deepseek_v4::engine::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_qwen3_5::families::qwen3_5::engine::DenseEngine::validate_manifest_packing_inventory(manifest)?;
    cuteafd_family_deepseek_v41::families::deepseek_v41::v41_core_matrix::validate_manifest_v41_programs(manifest)?;
    cuteafd_ffi::mul1_dense::validate_manifest_mul1_programs(manifest)?;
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

        // Injecting all 25 exact SM120 V4.1 fused-decode programs listed in
        // families.dense_trellis_k6.v41_programs passes Kimi packing_inventory,
        // DecodeBuckets::from_manifest_rows, AND V4.1 ABI validation cleanly; dropping
        // an entry from v41_programs while leaving it in programs fails closed.
        let mut with_fused_decode = union.clone();
        with_fused_decode["programs"].as_array_mut().unwrap().retain(|entry| {
            !entry["name"].as_str().unwrap_or("").starts_with("dense_trellis_k6_v41_")
        });
        let (v41_stems, fused_entries) = build_v41_fused_decode_entries();
        assert_eq!(v41_stems.len(), 25);
        with_fused_decode["programs"].as_array_mut().unwrap().extend(fused_entries);
        with_fused_decode["families"]["dense_trellis_k6"]["v41_programs"] = serde_json::json!(v41_stems);
        validate_packed_inventories(&with_fused_decode)?;

        let mut unlisted_fused_decode = with_fused_decode.clone();
        unlisted_fused_decode["families"]["dense_trellis_k6"]["v41_programs"].as_array_mut().unwrap().remove(0);
        assert!(
            validate_packed_inventories(&unlisted_fused_decode).is_err(),
            "unlisted fused-decode program must fail Kimi packed inventory validation"
        );

        // Union coordinator manifest with Qwen4MoE dense FITQ A8 decode + stacks + joined act,
        // Glimmer FITQ A8 decode + #1147 *_a8_decode_live twins, and #1127 NemoChonk split head
        // passes full programs-check validation, and fails closed if metadata declarations drift.
        let mut with_a8_decode = union.clone();
        let (glimmer_progs, nemo_progs) = {
            let policy_key = |row: &serde_json::Value| {
                (
                    row["input_features"].as_u64(),
                    row["output_features"].as_u64(),
                    row["sharded_side"].as_u64(),
                    row.get("bits").and_then(serde_json::Value::as_u64).unwrap_or(6),
                    row["codebook"].as_str().map(str::to_owned),
                )
            };
            let upsert_policy = |policies: &mut Vec<serde_json::Value>, row: serde_json::Value| -> serde_json::Value {
                let key = policy_key(&row);
                let mut merged_idx = None;
                let mut idx = 0usize;
                policies.retain_mut(|existing| {
                    if policy_key(existing) != key {
                        idx += 1;
                        return true;
                    }
                    if merged_idx.is_some() {
                        return false;
                    }
                    let dst = existing.as_object_mut().expect("row policy object");
                    for (k, v) in row.as_object().expect("row policy object") {
                        dst.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                    merged_idx = Some(idx);
                    idx += 1;
                    true
                });
                if let Some(i) = merged_idx {
                    policies[i].clone()
                } else {
                    policies.push(row);
                    policies.last().unwrap().clone()
                }
            };
            let policies = with_a8_decode["families"]["dense_trellis_k6"]["row_policies"]
                .as_array_mut().context("row_policies mut")?;
            let glimmer_row = upsert_policy(policies, serde_json::json!({
                "shape": "glimmer_q", "input_features": 6656, "output_features": 4096,
                "sharded_side": 1, "codebook": "fitq_q4k6",
                "native_input": "trellis_input_k6656_bf16_fitq2",
                "native_program": "trellis_glimmer_q_fitq_q4k6",
                "output_program": "trellis_output_n4096_bf16",
                "a8_decode_input": "trellis_input_k6656_fitq_q4k6_a8_decode",
                "a8_decode_program": "trellis_glimmer_q_fitq_q4k6_a8_decode"
            }));
            let nemo_row = upsert_policy(policies, serde_json::json!({
                "shape": "nemochonk_flash_lm_head_tp2", "input_features": 5632, "output_features": 131072,
                "sharded_side": 1, "codebook": "fitq_q4k6",
                "native_input": "trellis_input_k5632_bf16_fitq2",
                "native_program": "trellis_nemochonk_flash_lm_head_tp2_fitq_q4k6",
                "output_program": "trellis_output_n131072_f32"
            }));
            let field = |row: &serde_json::Value, name: &str| -> Result<String> {
                Ok(row[name].as_str().with_context(|| format!("missing policy {name}"))?.to_owned())
            };
            (
                (
                    field(&glimmer_row, "native_input")?,
                    field(&glimmer_row, "native_program")?,
                    field(&glimmer_row, "output_program")?,
                    field(&glimmer_row, "a8_decode_input")?,
                    field(&glimmer_row, "a8_decode_program")?,
                ),
                (
                    field(&nemo_row, "native_input")?,
                    field(&nemo_row, "native_program")?,
                    field(&nemo_row, "output_program")?,
                ),
            )
        };
        let (sg_progs, qkv_progs) = {
            let stack_key = |row: &serde_json::Value| {
                (
                    row["input_features"].as_u64(),
                    row["output_widths"].clone(),
                    row["bits"].as_u64(),
                    row["codebook"].as_str().map(str::to_owned),
                )
            };
            let mut stacks: Vec<serde_json::Value> = with_a8_decode["families"]["dense_trellis_k6"]
                .get("a8_decode_stacks")
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut upsert_stack = |row: serde_json::Value| -> Result<(String, String, String)> {
                let key = stack_key(&row);
                let idx = if let Some(idx) = stacks.iter().position(|s| stack_key(s) == key) {
                    idx
                } else {
                    stacks.push(row);
                    stacks.len() - 1
                };
                let retained = &stacks[idx];
                Ok((
                    retained["input_program"].as_str().context("stack input_program")?.to_owned(),
                    retained["core_program"].as_str().context("stack core_program")?.to_owned(),
                    retained["output_program"].as_str().context("stack output_program")?.to_owned(),
                ))
            };
            let sg_progs = upsert_stack(serde_json::json!({
                "stack": cuteafd_ffi::dense_trellis::SHARED_GATE_UP_STACK,
                "input_features": cuteafd_ffi::dense_trellis::SHARED_GATE_UP_INPUT,
                "output_widths": cuteafd_ffi::dense_trellis::SHARED_GATE_UP_WIDTHS,
                "bits": 6, "codebook": "fitq_q4k6",
                "input_program": "trellis_input_k2048_fitq_q4k6_a8_decode", "input_owner": 8192,
                "core_program": "trellis_qwen4moe_shared_gate_up_fitq_q4k6_a8_decode",
                "output_program": "trellis_output_qwen4moe_shared_gate_up"
            }))?;
            let qkv_progs = upsert_stack(serde_json::json!({
                "stack": "qkv_index", "input_features": 2048, "output_widths": [8192, 512, 512, 640],
                "bits": 6, "codebook": "fitq_q4k6",
                "input_program": "trellis_input_qwen4moe_qkv_index_fitq_q4k6_a8_decode", "input_owner": 9856,
                "core_program": "trellis_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
                "output_program": "trellis_output_qwen4moe_qkv_index"
            }))?;
            with_a8_decode["families"]["dense_trellis_k6"]["a8_decode_stacks"] = serde_json::json!(stacks);
            (sg_progs, qkv_progs)
        };
        let (glimmer_native_in, glimmer_native, glimmer_out, glimmer_a8_in, glimmer_a8_core) = glimmer_progs;
        let (nemo_native_in, nemo_native, nemo_out) = nemo_progs;
        let (sg_in, sg_core, sg_out) = sg_progs;
        let (qkv_in, qkv_core, qkv_out) = qkv_progs;
        let extra_entries = [
            (format!("dense_trellis_k6_{glimmer_native_in}"), serde_json::json!({"features": 6656, "exact_row_cap": 2147483647})),
            (format!("dense_trellis_k6_{glimmer_native}"), serde_json::json!({"bits": 6, "decode_route_thresholds": []})),
            (format!("dense_trellis_k6_{glimmer_out}"), serde_json::json!({"features": 4096, "output_dtype": "bf16", "exact_row_cap": 2147483647})),
            (format!("dense_trellis_k6_{glimmer_a8_in}"), serde_json::json!({"max_rows": 64, "exact_row_cap": 64})),
            (format!("dense_trellis_k6_{glimmer_a8_core}"), serde_json::json!({"bits": 6, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []})),
            (format!("dense_trellis_k6_{glimmer_a8_core}_live"), serde_json::json!({"bits": 6, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true})),
            (format!("dense_trellis_k6_{nemo_native_in}"), serde_json::json!({"features": 5632, "exact_row_cap": 2147483647})),
            (format!("dense_trellis_k6_{nemo_native}"), serde_json::json!({"bits": 6, "decode_route_thresholds": []})),
            (format!("dense_trellis_k6_{nemo_out}"), serde_json::json!({"features": 131072, "output_dtype": "f32", "exact_row_cap": 2147483647})),
            (format!("dense_trellis_k6_{sg_in}"), serde_json::json!({"max_rows": 64, "exact_row_cap": 64})),
            (format!("dense_trellis_k6_{sg_core}"), serde_json::json!({"bits": 6, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []})),
            (format!("dense_trellis_k6_{sg_out}"), serde_json::json!({"features": 1024, "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64})),
            (format!("dense_trellis_k6_{qkv_in}"), serde_json::json!({"max_rows": 64, "exact_row_cap": 64})),
            (format!("dense_trellis_k6_{qkv_core}"), serde_json::json!({"bits": 6, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []})),
            (format!("dense_trellis_k6_{qkv_out}"), serde_json::json!({"features": 9856, "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64})),
            (cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT.to_owned(), serde_json::json!({"hidden": 2048, "inter": 512})),
        ];
        let mut existing_names: BTreeSet<String> = with_a8_decode["programs"].as_array().unwrap().iter()
            .filter_map(|p| p["name"].as_str().map(str::to_owned)).collect();
        for (name, geometry) in extra_entries {
            if existing_names.insert(name.clone()) {
                with_a8_decode["programs"].as_array_mut().unwrap().push(serde_json::json!({
                    "name": name,
                    "geometry": geometry,
                }));
            }
        }
        validate_packed_inventories(&with_a8_decode)?;

        let mut dropped_stacks = with_a8_decode.clone();
        dropped_stacks["families"]["dense_trellis_k6"].as_object_mut().unwrap().remove("a8_decode_stacks");
        let err = format!(
            "{:#}",
            validate_packed_inventories(&dropped_stacks)
                .expect_err("dropping a8_decode_stacks while stack/joined programs remain exported must fail closed")
        );
        assert!(
            err.contains("Kimi packing inventory mismatch"),
            "dropping a8_decode_stacks must fail in Kimi's packing inventory validator, got: {err}"
        );
        let (required_part, classified_part) = err
            .split_once(", classified ")
            .unwrap_or_else(|| panic!("expected required/classified diff in Kimi inventory error, got: {err}"));
        let remaining_declared = cuteafd_ffi::dense_trellis::declared_manifest_programs(
            &dropped_stacks["families"]["dense_trellis_k6"],
        )?;
        let expected_unclassified: Vec<String> = [
            format!("dense_trellis_k6_{sg_in}"),
            format!("dense_trellis_k6_{sg_core}"),
            format!("dense_trellis_k6_{sg_out}"),
            format!("dense_trellis_k6_{qkv_in}"),
            format!("dense_trellis_k6_{qkv_core}"),
            format!("dense_trellis_k6_{qkv_out}"),
            cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT.to_owned(),
        ]
        .into_iter()
        .filter(|name| !remaining_declared.contains(name))
        .collect();
        assert!(
            !expected_unclassified.is_empty(),
            "expected at least one stack/joined export to become unclassified after dropping a8_decode_stacks"
        );
        for missing_prog in &expected_unclassified {
            let quoted = format!("\"{missing_prog}\"");
            assert!(
                required_part.contains(&quoted) && !classified_part.contains(&quoted),
                "expected {quoted} to be required but unclassified after dropping a8_decode_stacks, got: {err}"
            );
        }
        Ok(())
    }

    fn build_v41_fused_decode_entries() -> (Vec<String>, Vec<serde_json::Value>) {
        use cuteafd_family_deepseek_v41::families::deepseek_v41::v41_core_matrix::{
            FUSED_DECODE_POINTERS, FUSED_DECODE_SCALARS,
        };
        use cuteafd_loader_deepseek::serving_capacity::v41_routes::{self, Matrix};

        let fused_decode_shapes: &[(usize, usize, usize, usize, bool)] = &[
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
        let cap = v41_routes::FUSED_DECODE_ROWS;
        let mut stems = Vec::with_capacity(fused_decode_shapes.len());
        let mut entries = Vec::with_capacity(fused_decode_shapes.len());
        for &(k, n, bits, side, f32_out) in fused_decode_shapes {
            let m = Matrix::Dense { k, n, bits, side, f32: f32_out };
            let policy = m.fused_decode_policy().expect("fused decode policy");
            let stem = m.fused_decode_program().expect("fused decode program");
            stems.push(stem.clone());
            entries.push(serde_json::json!({
                "name": format!("dense_trellis_k6_{stem}"),
                "capacity_rows": cap,
                "pointers": FUSED_DECODE_POINTERS.map(|name| serde_json::json!({"name": name})),
                "scalars": FUSED_DECODE_SCALARS.map(|name| serde_json::json!({"name": name, "type": "int32"})),
                "scratch_bytes_at_capacity": {
                    "x_rot": policy.x_rot_bytes(cap, k),
                    "partial": policy.partial_bytes(cap, n),
                    "counters": policy.counter_bytes(n),
                },
                "geometry": {
                    "abi_version": 16,
                    "v41_mul1_fused": true,
                    "input_features": k,
                    "output_features": n,
                    "bits": bits,
                    "codebook": "mul1",
                    "sharded_side": side,
                    "output_dtype": if f32_out { "f32" } else { "bf16" },
                    "max_rows": cap,
                    "exact_row_cap": cap,
                    "decode_route_thresholds": [],
                    "splits": policy.splits,
                    "k_granularity": policy.k_granularity,
                    "pre_rot_thresh": policy.pre_rot_thresh,
                    "par_red_thresh": policy.par_red_thresh,
                    "mma_mode": policy.mma_mode,
                    "x_rot_dtype": policy.x_rot_dtype(),
                    "counters_zero_on_create": true,
                    "neighbour_fusion": null,
                },
            }));
        }
        (stems, entries)
    }

    fn build_full_v41_manifest() -> Result<serde_json::Value> {
        let abi: std::collections::BTreeMap<String, serde_json::Value> = serde_json::from_str(include_str!(
            "../../../cuteafd-daemon-shared/src/shared/dense_trellis/v41_core_abi.json"
        ))?;
        let mut stems = Vec::new();
        let mut programs = Vec::new();
        for (stem, spec) in abi {
            let pointers = spec["pointers"].as_array().context("abi pointers")?;
            let scalars = spec["scalars"].as_array().context("abi scalars")?;
            stems.push(stem.clone());
            programs.push(serde_json::json!({
                "name": format!("dense_trellis_k6_{stem}"),
                "pointers": pointers.iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
                "scalars": scalars.iter().map(|s| serde_json::json!({"name": s, "type": "int32"})).collect::<Vec<_>>(),
                "geometry": {},
            }));
        }
        let (fused_stems, fused_entries) = build_v41_fused_decode_entries();
        stems.extend(fused_stems);
        programs.extend(fused_entries);
        // 21 V4.1 Duel C (incl. #966 INT8 wo_a) and 63 generic MUL1 prefill (#1025) core programs, and 25 fused decode ones.
        assert_eq!(stems.len(), 109);
        Ok(serde_json::json!({
            "families": {
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "v41_programs": stems,
                }
            },
            "programs": programs,
        }))
    }

    #[test]
    fn v41_programs_abi_check_validates_operands_scalars_and_skips_non_v41_manifests() -> Result<()> {
        let valid = build_full_v41_manifest()?;
        validate_packed_inventories(&valid)?;

        fn find_program<'a>(manifest: &'a mut serde_json::Value, full: &str) -> &'a mut serde_json::Value {
            manifest["programs"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|p| p["name"].as_str() == Some(full))
                .unwrap()
        }

        // Duel C operand rename (`rot` -> `rot_chunk` on `v41_wo_a_ingress_bf16`, exact #913 repro).
        let mut bad_duel_c_operand = valid.clone();
        let entry = find_program(&mut bad_duel_c_operand, "dense_trellis_k6_v41_wo_a_ingress_bf16");
        for ptr in entry["pointers"].as_array_mut().unwrap() {
            if ptr["name"] == "rot" {
                ptr["name"] = serde_json::json!("rot_chunk");
            }
        }
        let err = format!("{:#}", validate_packed_inventories(&bad_duel_c_operand).unwrap_err());
        assert!(
            err.contains("v41_wo_a_ingress_bf16") && err.contains("rot_chunk") && err.contains("rot"),
            "Duel C operand rename must name program and mismatched operand, got: {err}"
        );

        // Duel B fused-decode operand rename (`x_rot` -> `x_rot_chunk`).
        let fused_full = "dense_trellis_k6_v41_mul1_decode_k5_s1_i5120_o1280_bf16";
        let mut bad_duel_b_operand = valid.clone();
        let entry = find_program(&mut bad_duel_b_operand, fused_full);
        for ptr in entry["pointers"].as_array_mut().unwrap() {
            if ptr["name"] == "x_rot" {
                ptr["name"] = serde_json::json!("x_rot_chunk");
            }
        }
        let err = format!("{:#}", validate_packed_inventories(&bad_duel_b_operand).unwrap_err());
        assert!(
            err.contains(fused_full) && err.contains("x_rot_chunk") && err.contains("x_rot"),
            "Duel B operand rename must name program and mismatched operand, got: {err}"
        );

        // Duel C scalar rename (`cur_rows` -> `chunk_rows` on `v41_wo_a_ingress_bf16`).
        let mut bad_duel_c_scalar = valid.clone();
        let entry = find_program(&mut bad_duel_c_scalar, "dense_trellis_k6_v41_wo_a_ingress_bf16");
        for scalar in entry["scalars"].as_array_mut().unwrap() {
            if scalar["name"] == "cur_rows" {
                scalar["name"] = serde_json::json!("chunk_rows");
            }
        }
        let err = format!("{:#}", validate_packed_inventories(&bad_duel_c_scalar).unwrap_err());
        assert!(
            err.contains("v41_wo_a_ingress_bf16") && err.contains("chunk_rows") && err.contains("cur_rows"),
            "Duel C scalar rename must name program and mismatched scalar, got: {err}"
        );

        // Duel B scalar rename (`cta_limit` -> `max_ctas`).
        let mut bad_duel_b_scalar = valid.clone();
        let entry = find_program(&mut bad_duel_b_scalar, fused_full);
        for scalar in entry["scalars"].as_array_mut().unwrap() {
            if scalar["name"] == "cta_limit" {
                scalar["name"] = serde_json::json!("max_ctas");
            }
        }
        let err = format!("{:#}", validate_packed_inventories(&bad_duel_b_scalar).unwrap_err());
        assert!(
            err.contains(fused_full) && err.contains("max_ctas") && err.contains("cta_limit"),
            "Duel B scalar rename must name program and mismatched scalar, got: {err}"
        );

        // Duel B ABI version mismatch fails closed.
        let mut bad_abi = valid.clone();
        find_program(&mut bad_abi, fused_full)["geometry"]["abi_version"] = serde_json::json!(15);
        let err = format!("{:#}", validate_packed_inventories(&bad_abi).unwrap_err());
        assert!(
            err.contains(fused_full) && err.contains("abi_version"),
            "Duel B abi_version drift must fail closed, got: {err}"
        );

        // Non-V4.1 / Spark manifest without `v41_programs` passes cleanly.
        let spark = serde_json::json!({
            "families": {"ergo_exl3": {}, "qwen4moe": {}},
            "programs": [
                {"name": "ergo_exl3_grouped_4096", "geometry": {}},
                {"name": "qwen4moe_fp8_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "geometry": {}}
            ]
        });
        validate_packed_inventories(&spark)?;
        Ok(())
    }

    #[test]
    fn v41_card_plans_validate_both_sm_variants_independently_without_gpu() -> Result<()> {
        use cuteafd_family_deepseek_v41::families::deepseek_v41::v41_core_matrix::validate_loaded_v41_programs;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

        let mut base = build_full_v41_manifest()?;
        let core_full = "dense_trellis_k6_v41_wo_a_ingress_bf16";
        let fused_full = "dense_trellis_k6_v41_mul1_decode_k5_s1_i5120_o1280_bf16";

        fn find_program<'a>(manifest: &'a mut serde_json::Value, full: &str) -> &'a mut serde_json::Value {
            manifest["programs"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|p| p["name"].as_str() == Some(full))
                .unwrap()
        }

        // Attach 170-SM (RTX 5090) and 188-SM (RTX PRO 6000) card_plans to both a Duel C core
        // entry and a Duel B fused-decode entry.
        for name in [core_full, fused_full] {
            let entry = find_program(&mut base, name);
            let geom = entry["geometry"].clone();
            let scratch = entry
                .get("scratch_bytes_at_capacity")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            entry["card_plans"] = serde_json::json!([
                {"sm_count": 170, "geometry": geom.clone(), "scratch_bytes_at_capacity": scratch.clone()},
                {"sm_count": 188, "geometry": geom, "scratch_bytes_at_capacity": scratch},
            ]);
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, base["programs"].as_array().unwrap())?;
        // Simulate a CPU-only packaging runner (CUDA_VISIBLE_DEVICES="", no GPU).
        fixture.configure_device_identity(&library, 0, 12, 0, "")?;
        assert!(library.sm_count().is_err(), "sm_count=0 must simulate absent GPU");

        let dir = tempfile::tempdir()?;
        let write_manifest = |name: &str, value: &serde_json::Value| -> Result<ProgramsCheckArgs> {
            let path = dir.path().join(name);
            std::fs::write(&path, serde_json::to_vec(value)?)?;
            Ok(ProgramsCheckArgs {
                native_lib: PathBuf::new(),
                manifest: path,
                exlr8_role: None,
                exlr8_family: None,
                pmul_role: None,
            })
        };

        let valid_args = write_manifest("valid.json", &base)?;
        // Confirm Programs::spec() would have failed without a GPU on both card_plans entries.
        let attached_170 = library.programs()?.with_manifest_for_sms(&valid_args.manifest, 170)?;
        assert!(attached_170.spec(core_full).is_err(), "spec() on card_plans entry queries GPU");
        assert!(attached_170.spec(fused_full).is_err(), "spec() on card_plans entry queries GPU");
        // programs-check validates both SM variants cleanly via spec_for_sms without any GPU.
        run_with_library(&library, &valid_args)?;

        // Corrupt ONLY ONE SM variant in card_plans (leaving top-level and the other SM valid):
        // - With a clean manifest, the clean SM variant passes validate_loaded_v41_programs while
        //   the corrupted SM variant fails via spec_for_sms.
        // - With the mutated manifest, even a single-card caller for the clean SM rejects the
        //   malformed card_plans entry for the other SM unconditionally.
        // - run_with_library fails BOTH with sm_count=0 (CPU-only) AND when the host reports the
        //   OTHER card's SM count (proving GPU hosts never skip the non-installed variant).
        let per_card_cases: &[(usize, usize, &str, &str, fn(&mut serde_json::Value))] = &[
            (170, 188, "sm170_bad_abi", "abi_version", |plan| {
                plan["geometry"]["abi_version"] = serde_json::json!(15);
            }),
            (170, 188, "sm170_missing_codebook", "fused-decode geometry mismatch", |plan| {
                assert!(plan["geometry"].as_object_mut().unwrap().remove("codebook").is_some());
            }),
            (170, 188, "sm170_bad_counters_scratch", "manifest counters", |plan| {
                plan["scratch_bytes_at_capacity"]["counters"] = serde_json::json!(1024);
            }),
            (188, 170, "sm188_bad_splits", "splits=", |plan| {
                plan["geometry"]["splits"] = serde_json::json!(99);
            }),
            (188, 170, "sm188_wrong_codebook", "fused-decode geometry mismatch", |plan| {
                plan["geometry"]["codebook"] = serde_json::json!("mcg");
            }),
            (188, 170, "sm188_bad_partial_scratch", "manifest partial", |plan| {
                plan["scratch_bytes_at_capacity"]["partial"] = serde_json::json!(64);
            }),
        ];
        for &(bad_sms, good_sms, label, expected_err, mutate_plan) in per_card_cases {
            let mut mutated = base.clone();
            let plans = find_program(&mut mutated, fused_full)["card_plans"].as_array_mut().unwrap();
            let target_plan = plans
                .iter_mut()
                .find(|p| p["sm_count"].as_u64() == Some(bad_sms as u64))
                .unwrap();
            mutate_plan(target_plan);

            let args = write_manifest(&format!("{label}.json"), &mutated)?;
            fixture.configure_device_identity(&library, 0, 12, 0, "")?;
            let programs_good = library.programs()?.with_manifest_for_sms(&args.manifest, good_sms)?;
            validate_loaded_v41_programs(&base, &programs_good, good_sms)
                .with_context(|| format!("{label}: clean {good_sms}-SM loaded spec must pass independently"))?;
            let err = format!("{:#}", validate_loaded_v41_programs(&base, &programs_good, bad_sms).unwrap_err());
            assert!(
                err.contains(fused_full) && err.contains(expected_err),
                "{label}: loaded {bad_sms}-SM spec must fail with `{expected_err}`, got: {err}"
            );
            let err = format!("{:#}", validate_loaded_v41_programs(&mutated, &programs_good, good_sms).unwrap_err());
            assert!(
                err.contains(fused_full) && err.contains(expected_err),
                "{label}: single-card {good_sms}-SM caller must reject malformed {bad_sms}-SM card_plans with `{expected_err}`, got: {err}"
            );
            let programs_bad = library.programs()?.with_manifest_for_sms(&args.manifest, bad_sms)?;
            let err = format!("{:#}", validate_loaded_v41_programs(&mutated, &programs_bad, bad_sms).unwrap_err());
            assert!(
                err.contains(fused_full) && err.contains(expected_err),
                "{label}: {bad_sms}-SM variant must fail with `{expected_err}`, got: {err}"
            );

            // Full programs-check loop must fail both on CPU-only (sm=0) and on a GPU host matching good_sms.
            for host_sms in [0i32, good_sms as i32] {
                fixture.configure_device_identity(&library, host_sms, 12, 0, "")?;
                let err = format!("{:#}", run_with_library(&library, &args).unwrap_err());
                assert!(
                    err.contains(fused_full) && err.contains(expected_err),
                    "{label} (host_sms={host_sms}): expected `{expected_err}`, got: {err}"
                );
            }
        }

        // Corrupting an operand or scalar on card_plans-bearing V4.1 entries must report the real
        // ABI mismatch without a GPU (never failing with a GPU SM-count query error).
        fixture.configure_device_identity(&library, 0, 12, 0, "")?;

        let mut bad_operand = base.clone();
        for ptr in find_program(&mut bad_operand, fused_full)["pointers"].as_array_mut().unwrap() {
            if ptr["name"] == "x_rot" {
                ptr["name"] = serde_json::json!("x_rot_chunk");
            }
        }
        let args = write_manifest("card_plans_bad_operand.json", &bad_operand)?;
        let err = format!("{:#}", run_with_library(&library, &args).unwrap_err());
        assert!(err.contains(fused_full) && err.contains("x_rot_chunk") && err.contains("x_rot"), "{err}");

        let mut bad_scalar_name = base.clone();
        for scalar in find_program(&mut bad_scalar_name, core_full)["scalars"].as_array_mut().unwrap() {
            if scalar["name"] == "cur_rows" {
                scalar["name"] = serde_json::json!("chunk_rows");
            }
        }
        let args = write_manifest("card_plans_bad_scalar_name.json", &bad_scalar_name)?;
        let err = format!("{:#}", run_with_library(&library, &args).unwrap_err());
        assert!(err.contains(core_full) && err.contains("chunk_rows") && err.contains("cur_rows"), "{err}");

        // Mutate only the DSO's scalar signature (int64 instead of int32) on the card_plans-bearing
        // core entry while the manifest stays valid -> caught via spec_for_sms with sm_count=0.
        let mut stale_dso_entries = base["programs"].as_array().unwrap().clone();
        stale_dso_entries
            .iter_mut()
            .find(|e| e["name"].as_str() == Some(core_full))
            .unwrap()["scalars"][0]["type"] = serde_json::json!("int64");
        fixture.register_programs(&library, &stale_dso_entries)?;
        let err = format!("{:#}", run_with_library(&library, &valid_args).unwrap_err());
        assert!(err.contains(core_full) && err.contains("int32 scalars"), "{err}");
        Ok(())
    }

    #[test]
    fn mul1_programs_abi_check_validates_all_12_heads_and_rejects_unlisted_or_drifted() -> Result<()> {
        use cuteafd_ffi::mul1_dense::{
            fused_decode_policy, mul1_decode_full_name, mul1_decode_stem, Mul1Output,
            FUSED_DECODE_ABI_VERSION, FUSED_DECODE_POINTERS, FUSED_DECODE_ROWS,
            FUSED_DECODE_SCALARS,
        };
        let dir = tempfile::tempdir()?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_device_identity(&library, 0, 12, 0, "")?;

        let heads = [
            (4096usize, 154880usize),
            (2048, 248320),
            (3072, 120832),
            (3072, 60416),
            (6144, 120832),
            (6144, 60416),
        ];
        let mut stems = Vec::new();
        let mut entries = Vec::new();
        for &(k, n) in &heads {
            for bits in [6usize, 8] {
                let pol = fused_decode_policy(k, n, bits, 1, Mul1Output::F32).unwrap();
                stems.push(mul1_decode_stem(k, n, bits, 1, Mul1Output::F32));
                entries.push(serde_json::json!({
                    "name": mul1_decode_full_name(k, n, bits, 1, Mul1Output::F32),
                    "capacity_rows": FUSED_DECODE_ROWS,
                    "geometry": {
                        "abi_version": FUSED_DECODE_ABI_VERSION, "v41_mul1_fused": true,
                        "input_features": k, "output_features": n, "bits": bits, "codebook": "mul1",
                        "sharded_side": 1, "output_dtype": "f32", "max_rows": FUSED_DECODE_ROWS,
                        "exact_row_cap": FUSED_DECODE_ROWS, "splits": pol.splits,
                        "k_granularity": pol.k_granularity, "pre_rot_thresh": pol.pre_rot_thresh,
                        "par_red_thresh": pol.par_red_thresh, "mma_mode": pol.mma_mode,
                        "x_rot_dtype": pol.x_rot_dtype(), "counters_zero_on_create": true,
                    },
                    "pointers": FUSED_DECODE_POINTERS.iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
                    "scalars": FUSED_DECODE_SCALARS.iter().map(|s| serde_json::json!({"name": s, "type": "int32"})).collect::<Vec<_>>(),
                    "scratch_bytes_at_capacity": {
                        "x_rot": pol.x_rot_bytes(FUSED_DECODE_ROWS, k).unwrap(),
                        "partial": pol.partial_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                        "counters": pol.counter_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                    },
                }));
            }
        }
        assert_eq!(stems.len(), 12);
        let manifest = serde_json::json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [], "mul1_programs": stems}},
            "programs": entries,
        });
        fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
        let path = dir.path().join("mul1_heads.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let args = ProgramsCheckArgs {
            native_lib: dir.path().join("unused.so"),
            manifest: path,
            exlr8_role: None,
            exlr8_family: None,
            pmul_role: None,
        };
        // Validates Kimi packing_inventory + Kimi DecodeBuckets + validate_loaded_mul1_programs across 170/188 SM.
        run_with_library(&library, &args)?;

        // Unlisting an entry from mul1_programs while leaving it in programs fails closed.
        let mut unlisted = manifest.clone();
        unlisted["families"]["dense_trellis_k6"]["mul1_programs"].as_array_mut().unwrap().remove(0);
        assert!(validate_packed_inventories(&unlisted).is_err());

        // Drifting mma_mode fails closed.
        let mut drifted = manifest.clone();
        drifted["programs"][0]["geometry"]["mma_mode"] = serde_json::json!("f16_f16_k128");
        assert!(validate_packed_inventories(&drifted).is_err());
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
