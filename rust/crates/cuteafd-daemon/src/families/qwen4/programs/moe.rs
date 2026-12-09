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
    let is_bms = layout.bms_layout().is_some();
    names.push(format!("{prefix}attn_post{record}"));
    for cap in ["m64", "m128", "m4096"] {
        for op in ["gdn", "attn_projection", "attn_o", "index_topk"] {
            names.push(format!("{prefix}{op}_{cap}"));
        }
        if !is_bms || cap != "m128" {
            names.push(format!("{prefix}sparse_gqa{record}_{cap}"));
        }
    }
    if let Some(bms) = layout.bms_layout() {
        let seal = bms.unrotated_sealer_base().program_suffix();
        names.push(format!("{prefix}bms_seal{seal}"));
        names.push(format!("{prefix}bms_seal_from{seal}"));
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
    let is_bms = record.is_some_and(|layout| layout.bms_layout().is_some());
    let is_rotated_i4mr = record == Some(cuteafd_core::GqaRowServingLayout::I4mr);
    // FP8-only projection programs (`--fp8-projections`): the BF16 program's ABI with each
    // E4M3 operand as its values and scales, plus `fp8_rows` (the W8A8 switch) in prefill.
    if let Some(base) = cuteafd_loader::families::qwen4::resident::Fp8Projections::stem_base(stem).filter(|&base| base != stem) {
        let cap = cap.ok_or_else(|| anyhow::anyhow!("{}: FP8 projection program without a row capacity", spec.name))?;
        let fp8 = |operand: &str| match stem {
            "gdn_w8" => matches!(operand, "w_in" | "w_out"),
            "gdn_w8in" => operand == "w_in",
            "gdn_w8out" => operand == "w_out",
            _ => matches!(operand, "w_in" | "w_o"),
        };
        let pointers = match (base, cap) {
            ("gdn", 64 | 128) => "x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out replay scratch",
            ("gdn", _) => "x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out scratch",
            ("attn_projection", _) => "x w_in scratch",
            _ => "attn gate w_o out scratch",
        }.split_ascii_whitespace().flat_map(|p| if fp8(p) { vec![format!("{p}_fp8"), format!("{p}_scale")] }
            else { vec![p.to_owned()] }).collect::<Vec<_>>().join(" ");
        let decode = cap <= 128;
        let scalars: &[u8] = match (base, decode) { ("gdn", _) | (_, false) => b"ii", _ => b"i" };
        return check_abi(spec, &pointers, scalars, cap, false, stem);
    }
    let (pointers, scalars, capacity): (&str, &[u8], u32) = match (stem, cap) {
        ("hc_pre", None) => ("residual norm w_di w_up y inject scratch", b"i", 4096),
        ("hc_post_pre", None) => ("x residual inject norm w_di w_up residual_out y scratch", b"i", 4096),
        ("hc_post", None) => ("x residual inject out", b"i", 4096),
        ("head", None) => ("streams norm w_down w_up out scratch", b"i", 4096),
        ("mtp_feedback", None) => ("hidden hidden_rows embed norm_hidden norm_embed fc_hidden fc_embed streams delta inject scratch", b"i", 4096),
        ("shared", None) => ("x w_gate_up w_down out scratch", b"i", 4096),
        // Fixed split-K router: FP32 partials in the step scratch (#552 stage 2).
        ("router_scores", None) => ("x w logits scratch", b"i", 4096),
        ("add", None) => ("a b out", b"i", 4096),
        ("head_fp8", None) => ("x w_fp8 scale logits", b"i", 64),
        ("ple_fp8", None) => ("streams ids table scale w_kv norm_key norm_query norm_conv conv_w conv_state slots seq_first replay scratch", b"ii", 4096),
        ("ple_commit", None | Some(128)) => ("conv_state replay tables", b"i", cap.unwrap_or(64)),
        ("gdn_commit", None | Some(128)) => ("state conv_state replay tables", b"iii", cap.unwrap_or(64)),
        ("gdn", Some(rows @ (64 | 128))) => ("x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out replay scratch", b"ii", rows),
        ("gdn", Some(4096)) => ("x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out scratch", b"i", 4096),
        ("attn_projection", Some(rows)) => ("x w_in scratch", b"i", rows),
        ("attn_o", Some(rows)) => ("attn gate w_o out scratch", b"i", rows),
        ("attn_post", None) if is_rotated_i4mr => (
            "proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions kv_slots pool_slots kv_cache token_keys index_cache query gate index_q staging staging_slots launch_rows k_signs v_signs",
            b"ill",
            4096,
        ),
        ("attn_post", None) if is_bms => (
            "proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions kv_slots pool_slots kv_cache token_keys index_cache query gate index_q staging staging_slots launch_rows",
            b"ill",
            4096,
        ),
        ("attn_post", None) if record.is_some() => ("proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions kv_slots pool_slots kv_cache token_keys index_cache query gate index_q", b"i", 4096),
        ("index_expand", None) => ("positions blocks indices lengths", b"i", 4096),
        ("index_topk", Some(rows)) => ("index_q positions index_cache page_table output_indices scratch", b"ii", rows),
        ("sparse_gqa", Some(rows @ (64 | 4096))) if is_rotated_i4mr => ("query kv_cache positions page_table indices out scratch v_signs", b"iiii", rows),
        ("sparse_gqa", Some(rows @ (64 | 4096))) if is_bms => ("query kv_cache positions page_table indices out scratch", b"iiii", rows),
        ("sparse_gqa", Some(rows)) if record.is_some() && !is_bms => ("query kv_cache positions page_table indices out scratch", b"iiii", rows),
        ("bms_seal", None) if is_bms => ("staging kv_cache source_slots page_ids", b"lli", 64),
        ("bms_seal_from", None) if is_bms => ("launch_rows kv_cache token_starts page_ids", b"li", 4096),
        _ => bail!("{}: no supported Qwen4 MoE nonexpert program", spec.name),
    };
    check_abi(spec, pointers, scalars, capacity, is_bms, stem)
}

fn check_abi(spec: &ProgramSpec, pointers: &str, scalars: &[u8], capacity: u32, is_bms: bool, stem: &str) -> Result<()> {
    let is_live = spec.name.ends_with("_live");
    ensure!(
        !is_live || (!is_bms && !matches!(stem, "ple_commit" | "gdn_commit" | "bms_seal" | "bms_seal_from")),
        "{}: eager or BMS program does not support _live ABI",
        spec.name
    );
    let live_ptr = is_live.then_some("live_rows_ptr");
    ensure!(pointers.split_ascii_whitespace().chain(live_ptr).eq(spec.pointers.iter().map(String::as_str)),
        "{}: native pointer order differs from the coordinator", spec.name);
    ensure!(spec.scalar_kinds == scalars,
        "{}: expected launch scalars {:?}, got {:?}",
        spec.name, String::from_utf8_lossy(scalars), String::from_utf8_lossy(&spec.scalar_kinds));
    ensure!(spec.capacity_rows == capacity, "{}: expected row capacity {capacity}", spec.name);
    let scratch = pointers.split_ascii_whitespace().any(|p| p == "scratch");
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

    // The opt-in FP8 group (`--fp8-projections`, `--mtp-fp8-head`) exported at fork f8fed767.
    fn exported_fp8() -> Result<BTreeMap<String, ProgramSpec>> {
        #[derive(serde::Deserialize)]
        struct Export {
            name: String, pointers: Vec<String>, scalar_kinds: String, capacity_rows: u32,
            scratch: std::collections::HashMap<String, u64>, geometry: serde_json::Value,
        }
        let rows: Vec<Export> = serde_json::from_str(include_str!("../../../../tests/fixtures/qwen4_moe_fp8_core_programs.json"))?;
        Ok(rows.into_iter().map(|row| (row.name.clone(), ProgramSpec { name: row.name, pointers: row.pointers,
            scalar_kinds: row.scalar_kinds.into_bytes(), capacity_rows: row.capacity_rows,
            geometry: row.geometry, scratch: row.scratch })).collect())
    }

    #[test]
    fn fp8_projection_and_head_exports_bind_their_bf16_abi_with_e4m3_operands() -> Result<()> {
        use cuteafd_loader::families::qwen4::resident::Fp8Projections;
        let cfg = config()?;
        let base = exported()?;
        let fp8 = exported_fp8()?;
        assert_eq!(fp8.len(), 16);
        for (name, spec) in &fp8 {
            validate(&cfg, 1_048_576, spec)?;
            let op = name.strip_prefix("qwen4moe_").unwrap();
            if op == "head_fp8" {
                assert_eq!(spec.pointers, ["x", "w_fp8", "scale", "logits"]);
                continue;
            }
            // Each E4M3 operand replaces its BF16 operand in place; prefill adds `fp8_rows`.
            let (stem, cap) = op.rsplit_once("_m").unwrap();
            let bf16 = &base[&format!("qwen4moe_{}_m{cap}", Fp8Projections::stem_base(stem).unwrap())];
            let widened: Vec<_> = bf16.pointers.iter().flat_map(|p| {
                let fp8_name = format!("{p}_fp8");
                if spec.pointers.contains(&fp8_name) { vec![fp8_name, format!("{p}_scale")] } else { vec![p.clone()] }
            }).collect();
            assert_eq!(spec.pointers, widened, "{name}");
            let prefill = cap == "4096" && spec.scalar_kinds.len() == bf16.scalar_kinds.len() + 1;
            assert!(prefill || spec.scalar_kinds == bf16.scalar_kinds, "{name}");
            assert_eq!(spec.capacity_rows, bf16.capacity_rows, "{name}");
            // A wrong FP8 variant name, operand order or scalar list is refused.
            let mut wrong = spec.clone();
            wrong.pointers.swap(1, 2);
            assert!(validate(&cfg, 1_048_576, &wrong).is_err(), "{name} pointer order");
            let mut wrong = spec.clone();
            wrong.scalar_kinds.push(b'i');
            assert!(validate(&cfg, 1_048_576, &wrong).is_err(), "{name} scalars");
        }
        for (name, weights) in [("qwen4moe_gdn_w8_m64", "only"), ("qwen4moe_gdn_w8in_m128", "in"),
            ("qwen4moe_gdn_w8out_m4096", "out"), ("qwen4moe_attn_o_w8_m4096", "only")] {
            assert_eq!(fp8[name].geometry["fp8_weights"], weights);
            let mut wrong = fp8[name].clone();
            wrong.geometry["fp8_weights"] = "both".into();
            assert!(validate(&cfg, 1_048_576, &wrong).is_err(), "{name} fp8_weights");
        }
        Ok(())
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
        for unsupported in ["qwen4moe_ple_bf16", "qwen4moe_attn_post_w8", "qwen4moe_attn_o_w8in_m64",
            "qwen4moe_gdn_w8_m256", "qwen4moe_hc_pre_m4096", "qwen4moe_gdn_commit_m64", "qwen4moe_expert_input_quant"] {
            let mut spec = specs.remove("qwen4moe_add").unwrap();
            spec.name = unsupported.to_owned();
            assert!(validate(&cfg, 1, &spec).is_err(), "{unsupported}");
            spec.name = "qwen4moe_add".to_owned();
            specs.insert(spec.name.clone(), spec);
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_bms_inventory_refuses_missing_exports_and_binds_complete_56_program_kit() -> Result<()> {
        use cuteafd_core::{BmsPageLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
        let cfg = config()?;
        let base = exported()?;
        let mut with_bms = base.clone();
        for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            let bms = layout.bms_layout().unwrap();
            let suffix = layout.program_suffix();
            let page = BmsPageLayout::gqa_rows(bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, KV_BMS_SEAL_ROWS);
            let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
            let mut post = base["qwen4moe_attn_post_kv_i4"].clone();
            post.name = format!("qwen4moe_attn_post{suffix}");
            post.pointers.extend(["staging".into(), "staging_slots".into(), "launch_rows".into()]);
            post.scalar_kinds = b"ill".to_vec();
            post.geometry["kv_format"] = serde_json::json!(bms.label());
            post.geometry["kv_cache"] = serde_json::json!(bms.label());
            post.geometry["record_bytes"] = serde_json::json!(page.record);
            post.geometry["header_bytes"] = serde_json::json!(page.header);
            post.geometry["page_stride_bytes"] = serde_json::json!(page.stride());
            post.geometry["bms_version"] = serde_json::json!(KV_BMS_PAGE_VERSION);
            post.geometry["kv_bms_page_version"] = serde_json::json!(KV_BMS_PAGE_VERSION);
            post.geometry["staging_channels"] = serde_json::json!(channels);
            post.geometry["staging_row_bytes"] = serde_json::json!(channels * 2);
            with_bms.insert(post.name.clone(), post);
            for cap in [64u32, 4096] {
                let mut reader = base[&format!("qwen4moe_sparse_gqa_kv_i4_m{cap}")].clone();
                reader.name = format!("qwen4moe_sparse_gqa{suffix}_m{cap}");
                reader.geometry["kv_format"] = serde_json::json!(bms.label());
                reader.geometry["record_bytes"] = serde_json::json!(page.record);
                reader.geometry["header_bytes"] = serde_json::json!(page.header);
                reader.geometry["page_stride_bytes"] = serde_json::json!(page.stride());
                reader.geometry["page_rows"] = serde_json::json!(KV_BMS_SEAL_ROWS);
                reader.geometry["bms_version"] = serde_json::json!(KV_BMS_PAGE_VERSION);
                with_bms.insert(reader.name.clone(), reader);
            }
            for (stem, from, cap) in [("bms_seal", false, 64u32), ("bms_seal_from", true, 4096)] {
                let (ptrs, _, mode) = cuteafd_core::bms_seal_abi(from);
                let scalars = cuteafd_core::bms_seal_scalar_kinds(from);
                let name = format!("qwen4moe_{stem}{suffix}");
                with_bms.insert(name.clone(), ProgramSpec {
                    name,
                    pointers: ptrs.iter().map(|&s| s.to_owned()).collect(),
                    scalar_kinds: scalars,
                    capacity_rows: cap,
                    scratch: Default::default(),
                    geometry: serde_json::json!({
                        "kv_heads": cfg.kv_heads, "k_dim": cfg.head_dim, "v_dim": cfg.head_dim,
                        "kv_format": bms.label(), "kv_cache": bms.label(),
                        "bms_version": KV_BMS_PAGE_VERSION, "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                        "page_rows": KV_BMS_SEAL_ROWS, "block_rows": KV_BMS_BLOCK_ROWS,
                        "record_bytes": page.record, "header_bytes": page.header,
                        "page_stride_bytes": page.stride(),
                        "staging_channels": channels, "staging_row_bytes": channels * 2,
                        "mode": mode,
                    }),
                });
            }
            // Absent exports report BmsKernelsNotExported fail-closed naming all 5 missing programs.
            let err = bind(&cfg, layout, &base).unwrap_err();
            let missing_all = err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
                .unwrap_or_else(|| panic!("{layout}: expected BmsKernelsNotExported, got {err:#}"));
            assert_eq!(
                (missing_all.family, missing_all.key, missing_all.choice),
                ("qwen4_moe", "GQA_KV_CACHE", layout.label())
            );
            assert_eq!(missing_all.missing, super::super::super::bms::programs(cfg.architecture, layout).join(", "));
            // Complete 56-program inventory validates every BMS writer, reader, and sealer cleanly.
            bind(&cfg, layout, &with_bms)?;
            let selected_names = with_bms.keys().filter(|name| selected(cfg.architecture, name, layout))
                .map(String::as_str).collect::<BTreeSet<_>>();
            let required_names = required(layout);
            assert_eq!(selected_names, required_names.iter().map(String::as_str).collect());
            assert_eq!(selected_names.len(), 31);
            packed_inventory(cfg.architecture, selected_names.iter().copied())?;
            // Removing any single BMS program refuses with BmsKernelsNotExported.
            for bms_name in super::super::super::bms::programs(cfg.architecture, layout) {
                let mut incomplete = with_bms.clone();
                incomplete.remove(&bms_name).unwrap();
                let err = bind(&cfg, layout, &incomplete).unwrap_err();
                let missing = err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
                    .unwrap_or_else(|| panic!("{layout} missing {bms_name}: expected BmsKernelsNotExported, got {err:#}"));
                assert_eq!(
                    (missing.family, missing.key, missing.choice, missing.missing.as_str()),
                    ("qwen4_moe", "GQA_KV_CACHE", layout.label(), bms_name.as_str())
                );
            }
            // Unsupported BMS m128 reader and BMS live twin refuse fail-closed.
            let mut bad_m128 = with_bms[&format!("qwen4moe_sparse_gqa{suffix}_m64")].clone();
            bad_m128.name = format!("qwen4moe_sparse_gqa{suffix}_m128");
            bad_m128.capacity_rows = 128;
            bad_m128.geometry["max_rows"] = serde_json::json!(128);
            assert!(validate(&cfg, 1_048_576, &bad_m128).is_err(), "{layout}: BMS m128 must refuse");
            let mut bad_live = with_bms[&format!("qwen4moe_bms_seal{suffix}")].clone();
            bad_live.name.push_str("_live");
            bad_live.pointers.push("live_rows_ptr".into());
            bad_live.geometry["live_rows"] = serde_json::json!(true);
            let mut with_bad_live = with_bms.clone();
            with_bad_live.insert(bad_live.name.clone(), bad_live);
            assert!(bind(&cfg, layout, &with_bad_live).is_err(), "{layout}: BMS seal _live must refuse");
        }
        // Non-BMS layouts remain unaffected on the 56-program inventory.
        for &layout in GqaRowServingLayout::ALL {
            bind(&cfg, layout, &with_bms)?;
        }
        Ok(())
    }

    #[test]
    fn moe_rht128_i4mr_binds_with_v_signs_after_scratch_and_reuses_base_i4m_sealers() -> Result<()> {
        use cuteafd_core::{
            BmsPageLayout, GqaBmsKvLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS,
            RHT_LAYOUT_VERSION,
        };
        let cfg = config()?;
        let base = exported()?;
        let mut with_rht = base.clone();
        let bms = GqaBmsKvLayout::I4mr;
        let sealer_base = bms.unrotated_sealer_base();
        let page = BmsPageLayout::gqa_rows(bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, KV_BMS_SEAL_ROWS);
        let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);

        // Writer: attn_post_kv_i4mr with trailing k_signs, v_signs.
        let mut post = base["qwen4moe_attn_post_kv_i4"].clone();
        post.name = "qwen4moe_attn_post_kv_i4mr".into();
        post.pointers.extend(["staging", "staging_slots", "launch_rows", "k_signs", "v_signs"].map(str::to_owned));
        post.scalar_kinds = b"ill".to_vec();
        post.geometry["kv_format"] = serde_json::json!("i4mr");
        post.geometry["kv_cache"] = serde_json::json!("i4mr");
        post.geometry["record_bytes"] = serde_json::json!(page.record);
        post.geometry["header_bytes"] = serde_json::json!(page.header);
        post.geometry["page_stride_bytes"] = serde_json::json!(page.stride());
        post.geometry["page_rows"] = serde_json::json!(KV_BMS_SEAL_ROWS);
        post.geometry["bms_version"] = serde_json::json!(KV_BMS_PAGE_VERSION);
        post.geometry["kv_bms_page_version"] = serde_json::json!(KV_BMS_PAGE_VERSION);
        post.geometry["staging_channels"] = serde_json::json!(channels);
        post.geometry["staging_row_bytes"] = serde_json::json!(channels * 2);
        post.geometry["rht_layout_version"] = serde_json::json!(RHT_LAYOUT_VERSION);
        post.geometry["base_layout"] = serde_json::json!("i4m");
        with_rht.insert(post.name.clone(), post.clone());

        // Readers: sparse_gqa_kv_i4mr_m{64,4096} with v_signs AFTER scratch (regression guard for moe.rs:99!).
        for (cap, scratch_bytes) in [(64u32, 2_048u64), (4096, 32_768)] {
            let mut reader = base[&format!("qwen4moe_sparse_gqa_kv_i4_m{cap}")].clone();
            reader.name = format!("qwen4moe_sparse_gqa_kv_i4mr_m{cap}");
            reader.pointers.push("v_signs".into());
            reader.scratch = [("scratch".into(), scratch_bytes)].into();
            reader.geometry["kv_format"] = serde_json::json!("i4mr");
            reader.geometry["record_bytes"] = serde_json::json!(page.record);
            reader.geometry["header_bytes"] = serde_json::json!(page.header);
            reader.geometry["page_stride_bytes"] = serde_json::json!(page.stride());
            reader.geometry["page_rows"] = serde_json::json!(KV_BMS_SEAL_ROWS);
            reader.geometry["bms_version"] = serde_json::json!(KV_BMS_PAGE_VERSION);
            reader.geometry["rht_layout_version"] = serde_json::json!(RHT_LAYOUT_VERSION);
            reader.geometry["base_layout"] = serde_json::json!("i4m");
            reader.geometry["splits"] = serde_json::json!(1);
            reader.geometry["inverse_fused"] = serde_json::json!(true);
            with_rht.insert(reader.name.clone(), reader);
        }

        // Reused unrotated base i4m sealers ONLY (zero *_i4mr sealers!).
        for (stem, from, cap) in [("bms_seal", false, 64u32), ("bms_seal_from", true, 4096)] {
            let (ptrs, _, mode) = cuteafd_core::bms_seal_abi(from);
            let name = format!("qwen4moe_{stem}_kv_i4m");
            with_rht.insert(name.clone(), ProgramSpec {
                name,
                pointers: ptrs.iter().map(|&s| s.to_owned()).collect(),
                scalar_kinds: cuteafd_core::bms_seal_scalar_kinds(from),
                capacity_rows: cap,
                scratch: Default::default(),
                geometry: serde_json::json!({
                    "kv_heads": cfg.kv_heads, "k_dim": cfg.head_dim, "v_dim": cfg.head_dim,
                    "kv_format": sealer_base.label(), "kv_cache": sealer_base.label(),
                    "bms_version": KV_BMS_PAGE_VERSION, "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                    "page_rows": KV_BMS_SEAL_ROWS, "block_rows": KV_BMS_BLOCK_ROWS,
                    "record_bytes": page.record, "header_bytes": page.header,
                    "page_stride_bytes": page.stride(),
                    "staging_channels": channels, "staging_row_bytes": channels * 2,
                    "mode": mode,
                }),
            });
        }

        bind(&cfg, GqaRowServingLayout::I4mr, &with_rht)?;
        let selected_names: BTreeSet<&str> = with_rht.keys()
            .filter(|name| selected(cfg.architecture, name, GqaRowServingLayout::I4mr))
            .map(String::as_str)
            .collect();
        let required_names = required(GqaRowServingLayout::I4mr);
        assert_eq!(selected_names, required_names.iter().map(String::as_str).collect());
        assert_eq!(selected_names.len(), 31);
        assert!(selected_names.contains("qwen4moe_bms_seal_kv_i4m"));
        assert!(selected_names.contains("qwen4moe_bms_seal_from_kv_i4m"));
        assert!(!selected_names.iter().any(|n| n.contains("bms_seal") && n.contains("i4mr")));
        packed_inventory(cfg.architecture, selected_names.iter().copied())?;

        // Zero scratch on sparse_gqa_kv_i4mr_m64 must fail closed (verifies scratch check works even with v_signs trailing!).
        let mut zero_scratch = with_rht["qwen4moe_sparse_gqa_kv_i4mr_m64"].clone();
        zero_scratch.scratch.clear();
        assert!(validate(&cfg, 1_048_576, &zero_scratch).is_err());

        // Missing v_signs or _live twin on i4mr must fail closed.
        let mut no_v_signs = with_rht["qwen4moe_sparse_gqa_kv_i4mr_m64"].clone();
        no_v_signs.pointers.pop();
        assert!(validate(&cfg, 1_048_576, &no_v_signs).is_err());

        let mut live_post = post;
        live_post.name.push_str("_live");
        live_post.pointers.push("live_rows_ptr".into());
        live_post.geometry["live_rows"] = serde_json::json!(true);
        assert!(validate(&cfg, 1_048_576, &live_post).is_err());

        // Non-BMS layouts still bind cleanly and select zero i4mr programs.
        for &layout in GqaRowServingLayout::ALL {
            bind(&cfg, layout, &with_rht)?;
            assert!(!with_rht.keys().any(|name| selected(cfg.architecture, name, layout) && name.contains("i4mr")));
        }
        Ok(())
    }
}
