//! Coordinator-only contracts for the native Qwen4 MoE exports.
use super::{prefix, FixedProgram};
use anyhow::{bail, ensure, Result};
use cuteafd_ffi::programs::ProgramSpec;
use cuteafd_loader::families::qwen4::{config::Qwen4Architecture, kv_record_operation};

/// The routed table uses an unpadded base64url SHA-256. Its final character
/// carries four data bits and two zero padding bits (RFC 4648 section 5).
/// The expert FFI verifies that the encoded digest identifies its exact receipt.
pub(super) fn is_routed_receipt(op: &str) -> bool {
    op.strip_prefix("fp8_").is_some_and(|id| {
        let bytes = id.as_bytes();
        bytes.len() == 43
            && bytes.iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            && b"AEIMQUYcgkosw048".contains(&bytes[42])
    })
}

pub(super) fn required(layout: cuteafd_core::GqaRowServingLayout) -> Vec<String> {
    use FixedProgram::*;
    let arch = Qwen4Architecture::Moe;
    let mut names: Vec<_> = [HcPre, HcPostPre, HcPost, Head, Feedback, Shared, Add, Scores,
        IndexExpand, PleFp8, GdnCommit, GdnCommit128, PleCommit, PleCommit128].into_iter()
        .map(|program| program.name(arch).to_owned()).collect();
    let prefix = prefix(arch);
    let record = layout.program_suffix();
    names.push(format!("{prefix}attn_post{record}"));
    for cap in ["m64", "m128", "m4096"] {
        for op in ["gdn", "attn_projection", "attn_o", "index_topk"] {
            names.push(format!("{prefix}{op}_{cap}"));
        }
        names.push(format!("{prefix}sparse_gqa{record}_{cap}"));
    }
    names
}

/// The executor passes these pointers in positional order, followed by int32 scalars.
/// Check every active export before loading any module or entering graph capture.
pub(super) fn validate_abi(op: &str, spec: &ProgramSpec) -> Result<()> {
    let (stem, cap) = match op.rsplit_once("_m") {
        Some((stem, "64")) => (stem, Some(64)),
        Some((stem, "128")) => (stem, Some(128)),
        Some((stem, "4096")) => (stem, Some(4096)),
        _ => (op, None),
    };
    let record = kv_record_operation(op);
    let stem = record.and_then(|layout| stem.strip_suffix(layout.program_suffix())).unwrap_or(stem);
    let (pointers, nscalar, capacity) = match (stem, cap) {
        ("hc_pre", None) => ("residual norm w_di w_up y inject scratch", 1, 4096),
        ("hc_post_pre", None) => ("x residual inject norm w_di w_up residual_out y scratch", 1, 4096),
        ("hc_post", None) => ("x residual inject out", 1, 4096),
        ("head", None) => ("streams norm w_down w_up out scratch", 1, 4096),
        ("mtp_feedback", None) => ("hidden hidden_rows embed norm_hidden norm_embed fc_hidden fc_embed streams delta inject scratch", 1, 4096),
        ("shared", None) => ("x w_gate_up w_down out scratch", 1, 4096),
        ("router_scores", None) => ("x w logits", 1, 4096),
        ("add", None) => ("a b out", 1, 4096),
        ("ple_fp8", None) => ("streams ids table scale w_kv norm_key norm_query norm_conv conv_w conv_state slots seq_first replay scratch", 2, 4096),
        ("ple_commit", None | Some(128)) => ("conv_state replay tables", 1, cap.unwrap_or(64)),
        ("gdn_commit", None | Some(128)) => ("state conv_state replay tables", 3, cap.unwrap_or(64)),
        ("gdn", Some(rows @ (64 | 128))) => ("x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out replay scratch", 2, rows),
        ("gdn", Some(4096)) => ("x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out scratch", 1, 4096),
        ("attn_projection", Some(rows)) => ("x w_in scratch", 1, rows),
        ("attn_o", Some(rows)) => ("attn gate w_o out scratch", 1, rows),
        ("attn_post", None) if record.is_some() => ("proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions kv_slots pool_slots kv_cache token_keys index_cache query gate index_q", 1, 4096),
        ("index_expand", None) => ("positions blocks indices lengths", 1, 4096),
        ("index_topk", Some(rows)) => ("index_q positions index_cache page_table output_indices scratch", 2, rows),
        ("sparse_gqa", Some(rows)) if record.is_some() => ("query kv_cache positions page_table indices out scratch", 4, rows),
        _ => bail!("{}: no supported Qwen4 MoE nonexpert program", spec.name),
    };
    let live_ptr = spec.name.ends_with("_live").then_some("live_rows_ptr");
    ensure!(pointers.split_ascii_whitespace().chain(live_ptr).eq(spec.pointers.iter().map(String::as_str)),
        "{}: native pointer order differs from the coordinator", spec.name);
    ensure!(spec.scalar_kinds.len() == nscalar && spec.scalar_kinds.iter().all(|&kind| kind == b'i'),
        "{}: expected {nscalar} int32 launch scalars", spec.name);
    ensure!(spec.capacity_rows == capacity, "{}: expected row capacity {capacity}", spec.name);
    let scratch = pointers.ends_with(" scratch");
    ensure!(spec.scratch.len() == usize::from(scratch)
        && (!scratch || spec.scratch.get("scratch").is_some_and(|&bytes| bytes > 0)),
        "{}: missing or unexpected scratch extent", spec.name);
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::super::{packed_inventory, selected, validate, validate_inventory};
    use super::*;
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    use cuteafd_loader::families::qwen4::Qwen4Config;
    use std::collections::{BTreeMap, BTreeSet};

    fn config() -> Result<Qwen4Config> {
        let hf = serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        Qwen4Config::from_moe_hf(&hf)
    }

    // ProgramSpec fields extracted from both native exports at fork 6f07ec20.
    fn exported() -> Result<BTreeMap<String, ProgramSpec>> {
        #[derive(serde::Deserialize)]
        struct Export {
            name: String, pointers: Vec<String>, scalar_kinds: String, capacity_rows: u32,
            scratch: std::collections::HashMap<String, u64>, geometry: serde_json::Value,
        }
        let rows: Vec<Export> = serde_json::from_str(include_str!("../../../../tests/fixtures/qwen4_moe_core_programs.json"))?;
        Ok(rows.into_iter().map(|row| (row.name.clone(), ProgramSpec { name: row.name, pointers: row.pointers,
            scalar_kinds: row.scalar_kinds.into_bytes(), capacity_rows: row.capacity_rows,
            geometry: row.geometry, scratch: row.scratch })).collect())
    }

    fn bind(cfg: &Qwen4Config, layout: GqaRowServingLayout, specs: &BTreeMap<String, ProgramSpec>) -> Result<()> {
        let names = specs.keys().map(String::as_str).filter(|name| selected(cfg.architecture, name, layout));
        validate_inventory(cfg, 1_048_576, layout, names,
            |name| specs.get(name).ok_or_else(|| anyhow::anyhow!("missing native export {name}")))
    }

    #[test]
    fn native_inventory_binds_every_capacity_and_record_to_its_architecture() -> Result<()> {
        let cfg = config()?;
        let specs = exported()?;
        let mut union = BTreeSet::new();
        for &layout in GqaRowServingLayout::ALL {
            bind(&cfg, layout, &specs)?;
            let selected_names = specs.keys().filter(|name| selected(cfg.architecture, name, layout))
                .map(String::as_str).collect::<BTreeSet<_>>();
            let required_names = required(layout);
            assert_eq!(selected_names, required_names.iter().map(String::as_str).collect());
            assert_eq!(selected_names.len(), 30);
            packed_inventory(cfg.architecture, selected_names.iter().copied())?;
            assert!(!selected(cfg.architecture, "qwen4_shared", layout));
            assert!(!selected(Qwen4Architecture::FlashNext, "qwen4moe_shared", layout));
            for unit in [1, 2, 4] {
                assert!(selected(cfg.architecture, &format!("qwen4moe_w8a8_h2048_i512_u{unit}"), layout));
            }
            union.extend(selected_names);
        }
        assert_eq!(union, specs.keys().map(String::as_str).collect());
        assert_eq!(union.len(), 46);
        Ok(())
    }

    #[test]
    fn moe_live_variant_validates_the_canonical_base_and_selected_record() -> Result<()> {
        let cfg = config()?;
        let mut specs = exported()?;
        let base = "qwen4moe_sparse_gqa_kv_fp8_m128";
        let name = format!("{base}_live");
        let mut live = specs[base].clone();
        live.name = name.clone();
        live.geometry["live_rows"] = true.into();
        live.pointers.push("live_rows_ptr".into());
        specs.insert(name.clone(), live);
        bind(&cfg, GqaRowServingLayout::Fp8, &specs)?;
        assert!(!selected(Qwen4Architecture::Moe, &name, GqaRowServingLayout::Bf16));
        specs.get_mut(&name).unwrap().pointers.swap(0, 1);
        assert!(bind(&cfg, GqaRowServingLayout::Fp8, &specs).is_err());
        Ok(())
    }

    #[test]
    fn combined_role_manifest_keeps_only_canonical_routed_ids_with_the_expert_owner() -> Result<()> {
        // Ordered table IDs from the two host-correct, receipt-qualified expert archives.
        let roles: Vec<Vec<String>> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_moe_role_expert_names.json"))?;
        let core = exported()?;
        for role in roles {
            assert_eq!(role.len(), 32);
            for &layout in GqaRowServingLayout::ALL {
                let names = core.keys().chain(&role).filter(|name| selected(Qwen4Architecture::Moe, name, layout))
                    .map(String::as_str).collect::<BTreeSet<_>>();
                let required = required(layout);
                assert_eq!(names, required.iter().map(String::as_str).collect());
            }
            for name in role {
                let malformed = [&name[..name.len() - 1], &format!("{name}="),
                    &format!("{}B", &name[..name.len()-1]), &name.replacen("fp8_", "fp8_+", 1)];
                for wrong in malformed {
                    assert!(selected(Qwen4Architecture::Moe, wrong, GqaRowServingLayout::Bf16));
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both physically linked Qwen4 MoE PROGRAMS.json files"]
    fn installed_combined_manifests_bind_all_five_core_layouts() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4MOE_ROLE_TABLES")?);
        let cfg = config()?;
        for role in ["coordinator", "spark"] {
            let path = root.join(format!("combined-{role}")).join("PROGRAMS.json");
            let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
            let mut specs = BTreeMap::new();
            let mut expert_count = 0;
            for row in manifest["programs"].as_array().unwrap() {
                let name = row["name"].as_str().unwrap();
                let routed = row["op"] == "routed_w8a8";
                assert_eq!(is_routed_receipt(name.strip_prefix("qwen4moe_").unwrap()), routed);
                expert_count += usize::from(routed);
                assert!(row["scalars"].as_array().unwrap().iter().all(|s| s["type"] == "int32"));
                let spec = ProgramSpec { name: name.to_owned(),
                    pointers: row["pointers"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap().into()).collect(),
                    scalar_kinds: vec![b'i'; row["scalars"].as_array().unwrap().len()],
                    geometry: row["geometry"].clone(), capacity_rows: serde_json::from_value(row["capacity_rows"].clone())?,
                    scratch: serde_json::from_value(row["scratch_bytes_at_capacity"].clone())? };
                assert!(specs.insert(name.to_owned(), spec).is_none());
            }
            assert_eq!((specs.len(), expert_count), (78, 32));
            for &layout in GqaRowServingLayout::ALL {
                bind(&cfg, layout, &specs)?;
                assert_eq!(specs.keys().filter(|n| selected(cfg.architecture, n, layout)).count(), 30);
            }
        }
        Ok(())
    }

    #[test]
    fn missing_and_stale_nonexpert_bindings_refuse_before_launch() -> Result<()> {
        let cfg = config()?;
        let mut specs = exported()?;
        let layout = GqaRowServingLayout::ALL[0];
        for name in required(layout) {
            let mut spec = specs.remove(&name).unwrap();
            assert!(bind(&cfg, layout, &specs).is_err(), "absent {name}");
            spec.pointers.swap(0, 1);
            assert!(validate(&cfg, 1_048_576, &spec).is_err(), "pointer order {name}");
            spec.pointers.swap(0, 1);
            spec.scalar_kinds[0] = b'l';
            assert!(validate(&cfg, 1_048_576, &spec).is_err(), "scalar ABI {name}");
            spec.scalar_kinds[0] = b'i';
            spec.capacity_rows -= 1;
            assert!(validate(&cfg, 1_048_576, &spec).is_err(), "row capacity {name}");
            spec.capacity_rows += 1;
            if let Some(bytes) = spec.scratch.remove("scratch") {
                assert!(validate(&cfg, 1_048_576, &spec).is_err(), "scratch {name}");
                spec.scratch.insert("scratch".into(), bytes);
            }
            specs.insert(name, spec);
        }
        for (name, field) in [("qwen4moe_shared", "rows"), ("qwen4moe_hc_post_pre", "lowrank"),
            ("qwen4moe_gdn_m64", "chunked_min_rows"), ("qwen4moe_gdn_m4096", "in_width"),
            ("qwen4moe_sparse_gqa_m128", "reduction"), ("qwen4moe_router_scores", "logits_rounding"),
            ("qwen4moe_ple_commit_m128", "replay_rows"), ("qwen4moe_ple_fp8", "row_dim"),
            ("qwen4moe_mtp_feedback", "streams"), ("qwen4moe_attn_projection_m64", "in_width")] {
            let spec = specs.get_mut(name).unwrap();
            spec.geometry.as_object_mut().unwrap().remove(field);
            assert!(validate(&cfg, 1_048_576, spec).is_err(), "{name}.{field}");
        }
        for unsupported in ["qwen4moe_ple_bf16", "qwen4moe_head_fp8", "qwen4moe_gdn_w8_m64",
            "qwen4moe_hc_pre_m4096", "qwen4moe_gdn_commit_m64", "qwen4moe_expert_input_quant"] {
            let mut spec = specs.remove("qwen4moe_add").unwrap();
            spec.name = unsupported.to_owned();
            assert!(validate(&cfg, 1, &spec).is_err(), "{unsupported}");
            spec.name = "qwen4moe_add".to_owned();
            specs.insert(spec.name.clone(), spec);
        }
        Ok(())
    }
}
