//! Coordinator-only contracts for the native Qwen4 MoE exports.
use super::{prefix, FixedProgram};
use anyhow::{bail, ensure, Result};
use cuteafd_ffi::programs::ProgramSpec;
use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::kv_record_operation};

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
        AddPostNorm, HcNormed, RouterPartials, IndexExpand, PleFp8, GdnCommit, GdnCommit128, IndexCommit, IndexCommit128,
        PleCommit, PleCommit128].into_iter()
        .map(|program| program.name(arch).to_owned()).collect();
    let prefix = prefix(arch);
    let record = layout.program_suffix();
    let is_bms = layout.bms_layout().is_some();
    names.push(format!("{prefix}attn_post_c{record}"));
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
    let (pointers, scalars, capacity): (&str, &[u8], u32) = match (stem, cap) {
        ("hc_pre", None) => ("residual norm w_di w_up y inject scratch", b"i", 4096),
        ("hc_post_pre", None) => ("x residual inject norm w_di w_up residual_out y scratch", b"i", 4096),
        ("hc_post", None) => ("x residual inject out", b"i", 4096),
        ("head", None) => ("streams norm w_down w_up out scratch", b"i", 4096),
        ("mtp_norm", None) => ("hidden hidden_rows embed norm_hidden norm_embed normed_hidden normed_embed inject", b"i", 4096),
        ("mtp_feedback", None) => ("hidden hidden_rows embed norm_hidden norm_embed fc_hidden fc_embed streams delta inject scratch", b"i", 4096),
        ("shared", None) => ("x w_gate_up w_down out scratch", b"i", 4096),
        // Fixed split-K router: FP32 partials in the step scratch (#552 stage 2).
        ("router_scores", None) => ("x w logits scratch", b"i", 4096),
        ("add", None) => ("a b out", b"i", 4096),
        // #552 stage 3 (c1): the MoE output's add, post and norm, then the site's rest from `normed`.
        ("add_post_norm", None) => ("a b residual inject norm out residual_out normed", b"i", 4096),
        ("hc_normed", None) => ("normed inject w_di w_up y scratch", b"i", 4096),
        // Decode router: the split-K parts alone, folded by the fused native select.
        ("router_partials", None) => ("x w scratch", b"i", 4096),
        ("ple_fp8", None) => ("streams ids table scale w_kv norm_key norm_query norm_conv conv_w conv_state slots seq_first replay scratch", b"ii", 4096),
        ("ple_commit", None | Some(128)) => ("conv_state replay tables", b"i", cap.unwrap_or(64)),
        ("gdn_commit", None | Some(128)) => ("state conv_state replay tables", b"iii", cap.unwrap_or(64)),
        ("index_commit", None | Some(128)) => ("tails replay tables", b"iii", cap.unwrap_or(64)),
        ("gdn", Some(rows @ (64 | 128))) => ("x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out replay scratch", b"ii", rows),
        ("gdn", Some(4096)) => ("x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out scratch", b"i", 4096),
        // MC compact core (#610): GDN over trellis-projected qkv | z rows, and the row stages
        // between the trellis projections.
        ("gdn_projected", Some(rows @ (64 | 128))) => ("x qkv z w_ba conv_w a_log dt_bias norm_w conv_state state slots seq_first out replay scratch", b"ii", rows),
        ("gdn_projected", Some(4096)) => ("x qkv z w_ba conv_w a_log dt_bias norm_w conv_state state slots seq_first out scratch", b"i", 4096),
        ("attn_pack", None) => ("q k v index_qk proj", b"i", 4096),
        ("attn_gate", None) => ("attn gate out", b"i", 4096),
        ("shared_act", None) => ("x gate up w_gate hidden logit scratch", b"i", 4096),
        ("shared_gate", None) => ("logit down out", b"i", 4096),
        ("attn_projection", Some(rows)) => ("x w_in scratch", b"i", rows),
        ("attn_o", Some(rows)) => ("attn gate w_o out scratch", b"i", rows),
        ("attn_post_c", None) if is_rotated_i4mr => (
            "proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions positions kv_slots pool_slots state_slots seq_first kv_cache tails replay index_cache query gate index_q staging staging_slots launch_rows k_signs v_signs",
            b"iill",
            4096,
        ),
        ("attn_post_c", None) if is_bms => (
            "proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions positions kv_slots pool_slots state_slots seq_first kv_cache tails replay index_cache query gate index_q staging staging_slots launch_rows",
            b"iill",
            4096,
        ),
        ("attn_post_c", None) if record.is_some() => ("proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions positions kv_slots pool_slots state_slots seq_first kv_cache tails replay index_cache query gate index_q", b"ii", 4096),
        ("index_expand", None) => ("positions blocks indices lengths", b"i", 4096),
        ("index_topk", Some(rows)) => ("index_q positions index_cache page_table output_indices scratch", b"ii", rows),
        ("sparse_gqa", Some(rows @ (64 | 4096))) if is_rotated_i4mr => ("query kv_cache positions page_table indices out scratch v_signs", b"iiii", rows),
        ("sparse_gqa", Some(rows @ (64 | 4096))) if is_bms => ("query kv_cache positions page_table indices out scratch", b"iiii", rows),
        ("sparse_gqa", Some(rows)) if record.is_some() && !is_bms => ("query kv_cache positions page_table indices out scratch", b"iiii", rows),
        ("bms_seal", None) if is_bms => ("staging kv_cache source_slots page_ids", b"lli", 64),
        ("bms_seal_from", None) if is_bms => ("launch_rows kv_cache token_starts page_ids", b"li", 4096),
        _ => bail!("{}: no supported Qwen4 MoE nonexpert program", spec.name),
    };
    let is_live = spec.name.ends_with("_live");
    ensure!(
        !is_live || (!is_bms && !matches!(stem, "ple_commit" | "gdn_commit" | "index_commit" | "bms_seal" | "bms_seal_from")),
        "{}: eager or BMS program does not support _live ABI",
        spec.name
    );
    let live_ptr = is_live.then_some("live_rows_ptr");
    ensure!(pointers.split_ascii_whitespace().chain(live_ptr).eq(spec.pointers.iter().map(String::as_str)),
        "{}: native pointer order differs from the coordinator", spec.name);
    ensure!(spec.scalar_kinds == scalars,
        "{}: expected launch scalars {:?}, got {:?}",
        spec.name, String::from_utf8_lossy(scalars), String::from_utf8_lossy(&spec.scalar_kinds));
    ensure!(
        spec.capacity_rows == capacity,
        "{}: expected row capacity {capacity}",
        spec.name
    );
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
    use cuteafd_loader_qwen4::families::qwen4::Qwen4Config;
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
        let rows: Vec<Export> = serde_json::from_str(include_str!("../../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"))?;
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
            assert_eq!(selected_names.len(), 35);
            packed_inventory(cfg.architecture, selected_names.iter().copied())?;
            assert!(!selected(cfg.architecture, "qwen4_shared", layout));
            assert!(!selected(Qwen4Architecture::FlashNext, "qwen4moe_shared", layout));
            for unit in [1, 2, 4] {
                assert!(selected(cfg.architecture, &format!("qwen4moe_w8a8_h2048_i512_u{unit}"), layout));
            }
            union.extend(selected_names);
        }
        assert_eq!(union, specs.keys().map(String::as_str).collect());
        assert_eq!(union.len(), 51);
        Ok(())
    }

    /// The MC compact-core stage programs (#610) in SparkInfer's ABI: the GDN layer over
    /// projected rows keeps the fused layer's state, replay record and scratch at each capacity.
    fn compact_exports(cfg: &Qwen4Config, specs: &BTreeMap<String, ProgramSpec>) -> BTreeMap<String, ProgramSpec> {
        let mut out = BTreeMap::new();
        for cap in [64, 128, 4096] {
            let fused = &specs[&format!("qwen4moe_gdn_m{cap}")];
            let mut geometry = fused.geometry.clone();
            let object = geometry.as_object_mut().unwrap();
            object.remove("fp8_weights");
            object.insert("projected_inputs".into(), true.into());
            let mut pointers = "x qkv z w_ba conv_w a_log dt_bias norm_w conv_state state slots seq_first out"
                .split(' ').map(str::to_owned).collect::<Vec<_>>();
            if cap <= 128 { pointers.push("replay".into()); }
            pointers.push("scratch".into());
            let name = format!("qwen4moe_gdn_projected_m{cap}");
            out.insert(name.clone(), ProgramSpec { name, pointers, scalar_kinds: fused.scalar_kinds.clone(),
                capacity_rows: cap, geometry, scratch: fused.scratch.clone() });
        }
        let (attention, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        for (op, pointers, geometry, scratch) in [
            ("mtp_norm", "hidden hidden_rows embed norm_hidden norm_embed normed_hidden normed_embed inject",
                serde_json::json!({"hidden": cfg.hidden, "streams": cfg.hc_count, "eps": cfg.rms_norm_eps}), None),
            ("attn_pack", "q k v index_qk proj", serde_json::json!({"widths": [2 * attention, kv, kv,
                (cfg.index_heads + 1) * cfg.index_head_dim], "in_width": cfg.attn_in_width()}), None),
            ("attn_gate", "attn gate out", serde_json::json!({"width": attention}), None),
            ("shared_act", "x gate up w_gate hidden logit scratch",
                serde_json::json!({"hidden": cfg.hidden, "inter": cfg.shared_intermediate}),
                Some(4096 * 2 * cfg.shared_intermediate as u64 * 2)),
            ("shared_gate", "logit down out", serde_json::json!({"hidden": cfg.hidden}), None),
        ] {
            let name = format!("qwen4moe_{op}");
            out.insert(name.clone(), ProgramSpec { name, pointers: pointers.split(' ').map(str::to_owned).collect(),
                scalar_kinds: b"i".to_vec(), capacity_rows: 4096, geometry,
                scratch: scratch.map(|bytes| ("scratch".to_owned(), bytes)).into_iter().collect() });
        }
        out
    }

    #[test]
    fn compact_core_stages_bind_beside_every_record_and_refuse_abi_drift() -> Result<()> {
        let cfg = config()?;
        let mut specs = exported()?;
        let compact = compact_exports(&cfg, &specs);
        assert_eq!(compact.len(), 8);
        specs.extend(compact.clone());
        for &layout in GqaRowServingLayout::ALL {
            bind(&cfg, layout, &specs)?;
            let selected_names = specs.keys().filter(|name| selected(cfg.architecture, name, layout))
                .map(String::as_str).collect::<BTreeSet<_>>();
            assert!(compact.keys().all(|name| selected_names.contains(name.as_str())));
            packed_inventory(cfg.architecture, selected_names.iter().copied())?;
        }
        let drift: [(&str, fn(&mut ProgramSpec)); 10] = [
            ("qwen4moe_mtp_norm", |spec| spec.pointers.swap(5, 6)),
            ("qwen4moe_mtp_norm", |spec| spec.geometry["streams"] = 1.into()),
            ("qwen4moe_gdn_projected_m64", |spec| spec.pointers.swap(1, 2)),
            ("qwen4moe_gdn_projected_m64", |spec| spec.geometry["chunked_min_rows"] = 64.into()),
            ("qwen4moe_gdn_projected_m4096", |spec| spec.geometry["projected_inputs"] = false.into()),
            ("qwen4moe_gdn_projected_m4096", |spec| spec.geometry["chunked_min_rows"] = serde_json::Value::Null),
            ("qwen4moe_gdn_m4096", |spec| spec.geometry["chunked_min_rows"] = serde_json::Value::Null),
            ("qwen4moe_attn_pack", |spec| spec.geometry["in_width"] = 13952.into()),
            ("qwen4moe_shared_act", |spec| { spec.scratch.clear(); }),
            ("qwen4moe_shared_gate", |spec| spec.capacity_rows = 64),
        ];
        for (name, break_abi) in drift {
            let mut broken = specs.clone();
            break_abi(broken.get_mut(name).unwrap());
            assert!(bind(&cfg, GqaRowServingLayout::Fp8, &broken).is_err(), "{name}");
        }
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
            "../../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_role_expert_names.json"))?;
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

    #[test]
    fn qwen4_moe_bms_inventory_refuses_missing_exports_and_binds_complete_61_program_kit() -> Result<()> {
        use cuteafd_core::{BmsPageLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
        let cfg = config()?;
        let base = exported()?;
        let mut with_bms = base.clone();
        for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            let bms = layout.bms_layout().unwrap();
            let suffix = layout.program_suffix();
            let page = BmsPageLayout::gqa_rows(bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, KV_BMS_SEAL_ROWS);
            let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
            let mut post = base["qwen4moe_attn_post_c_kv_i4"].clone();
            post.name = format!("qwen4moe_attn_post_c{suffix}");
            post.pointers.extend(["staging".into(), "staging_slots".into(), "launch_rows".into()]);
            post.scalar_kinds = b"iill".to_vec();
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
            // Complete 61-program inventory validates every BMS writer, reader, and sealer cleanly.
            bind(&cfg, layout, &with_bms)?;
            let selected_names = with_bms.keys().filter(|name| selected(cfg.architecture, name, layout))
                .map(String::as_str).collect::<BTreeSet<_>>();
            let required_names = required(layout);
            assert_eq!(selected_names, required_names.iter().map(String::as_str).collect());
            assert_eq!(selected_names.len(), 36);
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
        // Non-BMS layouts remain unaffected on the 61-program inventory.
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

        // Writer: attn_post_c_kv_i4mr with trailing k_signs, v_signs.
        let mut post = base["qwen4moe_attn_post_c_kv_i4"].clone();
        post.name = "qwen4moe_attn_post_c_kv_i4mr".into();
        post.pointers.extend(["staging", "staging_slots", "launch_rows", "k_signs", "v_signs"].map(str::to_owned));
        post.scalar_kinds = b"iill".to_vec();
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
        assert_eq!(selected_names.len(), 36);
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

    #[test]
    fn qwen4moe2_head_split_inventory_validates_all_22_stems_and_refuses_drift() -> Result<()> {
        use super::super::validate_head_split_inventory;
        let cfg = config()?;
        let half = cfg.tp2_half()?;
        let replay = crate::shared::qwen::GdnLayout::new(half.gdn_geometry())?.replay_layer_bytes;
        assert_eq!(replay, 1_318_912);

        let mut specs = BTreeMap::<String, ProgramSpec>::new();
        let mut insert = |name: &str, ptrs: &str, scalars: &[u8], cap: u32, scratch: u64, geom: serde_json::Value, live: bool| {
            let mut pointers: Vec<String> = ptrs.split_ascii_whitespace().map(str::to_owned).collect();
            let scratch_map: std::collections::HashMap<String, u64> = if scratch > 0 {
                [("scratch".to_owned(), scratch)].into()
            } else {
                Default::default()
            };
            specs.insert(name.to_owned(), ProgramSpec {
                name: name.to_owned(),
                pointers: pointers.clone(),
                scalar_kinds: scalars.to_vec(),
                capacity_rows: cap,
                scratch: scratch_map.clone(),
                geometry: geom.clone(),
            });
            if live {
                let mut live_geom = geom;
                live_geom["live_rows"] = serde_json::json!(true);
                pointers.push("live_rows_ptr".into());
                let live_name = format!("{name}_live");
                specs.insert(live_name.clone(), ProgramSpec {
                    name: live_name,
                    pointers,
                    scalar_kinds: scalars.to_vec(),
                    capacity_rows: cap,
                    scratch: scratch_map,
                    geometry: live_geom,
                });
            }
        };

        insert(
            "qwen4moe2_gdn_commit",
            "state conv_state replay tables",
            b"iii",
            64,
            0,
            serde_json::json!({
                "value_heads": 16, "key_heads": 8, "channels": 4096,
                "replay_rows": 64, "replay_bytes": 1_318_912
            }),
            false,
        );
        for (cap, scratch, live, ptrs, scalars) in [
            (64u32, 1_839_104u64, true, "x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out replay scratch", &b"ii"[..]),
            (4096, 192_977_920, false, "x w_in conv_w a_log dt_bias norm_w w_out conv_state state slots seq_first out scratch", &b"i"[..]),
        ] {
            let decode = cap == 64;
            insert(
                &format!("qwen4moe2_gdn_m{cap}"),
                ptrs,
                scalars,
                cap,
                scratch,
                serde_json::json!({
                    "hidden": 2048, "key_heads": 8, "value_heads": 16, "head_dim": 128,
                    "in_width": 6176, "eps": cfg.rms_norm_eps, "fp8_weights": false,
                    "max_rows": cap,
                    "replay_rows": if decode { serde_json::json!(64) } else { serde_json::Value::Null },
                    "replay_bytes": if decode { serde_json::json!(1_318_912) } else { serde_json::Value::Null },
                    "chunked_min_rows": if decode { serde_json::Value::Null } else { serde_json::json!(64) },
                    "output_dtype": "float32",
                }),
                live,
            );
        }
        for (cap, scratch, live) in [(64u32, 671_744u64, true), (4096, 42_991_616, false)] {
            insert(
                &format!("qwen4moe2_attn_projection_m{cap}"),
                "x w_in scratch",
                b"i",
                cap,
                scratch,
                serde_json::json!({"hidden": 2048, "in_width": 5248, "fp8_weights": false, "max_rows": cap}),
                live,
            );
        }
        for (tag, kv, rec) in [("", "bf16", 1024u64), ("_kv_fp8", "fp8", 528)] {
            insert(
                &format!("qwen4moe2_attn_post_c{tag}"),
                "proj q_norm k_norm iq_norm ik_norm rope_positions block_rope_positions positions kv_slots pool_slots state_slots seq_first kv_cache tails replay index_cache query gate index_q",
                b"ii",
                4096,
                0,
                serde_json::json!({
                    "hidden": 2048, "heads": 8, "kv_heads": 1, "head_dim": 256, "index_heads": 4,
                    "rope_dim": cfg.rope_dim, "rope_theta": cfg.rope_theta, "mrope_section": [11, 11, 10],
                    "page_rows": 64, "eps": cfg.rms_norm_eps, "max_rows": 4096, "tail_bytes": 784,
                    "kv_format": kv, "record_bytes": rec,
                }),
                true,
            );
            for (cap, scratch, live, route) in [(64u32, 2_048u64, true, "decode"), (4096, 32_768, false, "prefill")] {
                insert(
                    &format!("qwen4moe2_sparse_gqa{tag}_m{cap}"),
                    "query kv_cache positions page_table indices out scratch",
                    b"iiii",
                    cap,
                    scratch,
                    serde_json::json!({
                        "heads": 8, "kv_heads": 1, "head_dim": 256, "width": 2112,
                        "softmax_scale": (256.0f64).sqrt().recip(),
                        "max_rows": cap, "route": route, "kv_format": kv, "record_bytes": rec,
                        "reduction": "direct",
                    }),
                    live,
                );
            }
        }
        for (cap, scratch, live) in [(64u32, 262_144u64, true), (4096, 16_777_216, false)] {
            insert(
                &format!("qwen4moe2_attn_o_m{cap}"),
                "attn gate w_o out scratch",
                b"i",
                cap,
                scratch,
                serde_json::json!({
                    "hidden": 2048, "width": 2048, "fp8_weights": false, "max_rows": cap,
                    "output_dtype": "float32",
                }),
                live,
            );
        }
        insert(
            "qwen4moe2_shared",
            "x w_gate_up w_down out scratch",
            b"i",
            4096,
            6_299_648,
            serde_json::json!({"hidden": 2048, "inter": 256, "rows": 513, "output_dtype": "float32"}),
            true,
        );
        assert_eq!(specs.len(), 22);

        let validate_map = |map: &BTreeMap<String, ProgramSpec>, kv: GqaRowServingLayout, live: bool| -> Result<()> {
            let req = cuteafd_loader_qwen4::families::qwen4::head_split::programs_for(cfg.architecture, kv, live);
            cuteafd_loader_qwen4::families::qwen4::head_split::check_programs_for(cfg.architecture, kv, live, |n| map.contains_key(n))?;
            validate_head_split_inventory(&half, 1_048_576, req.iter().map(String::as_str), |name| {
                map.get(name).ok_or_else(|| anyhow::anyhow!("missing {name}"))
            })
        };

        for kv in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8] {
            for live in [false, true] {
                validate_map(&specs, kv, live)?;
            }
        }

        // qwen4moe2_gdn_commit requires exact capacity_rows = 64 (4096 must be refused).
        let mut commit4096 = specs.clone();
        commit4096.get_mut("qwen4moe2_gdn_commit").unwrap().capacity_rows = 4096;
        let err = validate_map(&commit4096, GqaRowServingLayout::Fp8, false).unwrap_err();
        assert!(
            err.to_string().contains("qwen4moe2_gdn_commit") && err.to_string().contains("expected row capacity 64"),
            "{err:#}"
        );

        // Drift refusals: missing output_dtype="float32", unpadded fp8 record_bytes (520 vs 528),
        // missing live_rows_ptr, live scratch > base scratch, missing any single stem.
        for (stem, mutate) in [
            ("qwen4moe2_gdn_m64", (|s: &mut ProgramSpec| { s.geometry["output_dtype"] = serde_json::json!("bfloat16"); }) as fn(&mut ProgramSpec)),
            ("qwen4moe2_attn_o_m4096", |s| { s.geometry.as_object_mut().unwrap().remove("output_dtype"); }),
            ("qwen4moe2_shared", |s| { s.geometry["output_dtype"] = serde_json::json!("bfloat16"); }),
            ("qwen4moe2_attn_post_c_kv_fp8", |s| { s.geometry["record_bytes"] = serde_json::json!(520); }),
            ("qwen4moe2_sparse_gqa_kv_fp8_m64", |s| { s.geometry["reduction"] = serde_json::json!("split"); }),
            ("qwen4moe2_shared_live", |s| { s.pointers.pop(); }),
            ("qwen4moe2_gdn_m64_live", |s| { *s.scratch.get_mut("scratch").unwrap() += 4096; }),
        ] {
            let mut broken = specs.clone();
            mutate(broken.get_mut(stem).unwrap());
            assert!(
                validate_map(&broken, GqaRowServingLayout::Fp8, true).is_err(),
                "expected drift refusal for {stem}"
            );
        }
        let mut incomplete = specs.clone();
        incomplete.remove("qwen4moe2_attn_o_m64_live");
        let err = validate_map(&incomplete, GqaRowServingLayout::Fp8, true).unwrap_err();
        assert!(err.to_string().contains("qwen4moe2_attn_o_m64_live"), "{err:#}");
        Ok(())
    }
}
