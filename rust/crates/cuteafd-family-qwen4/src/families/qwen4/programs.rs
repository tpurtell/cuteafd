//! Checkpoint/AOT geometry agreement before loading Qwen modules or allocating state.
mod moe;
use anyhow::{bail, ensure, Result};
use cuteafd_ffi::programs::{ProgramSpec, Programs};
use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::kv_record_operation, families::qwen4::kv_record_operation_matches, families::qwen4::Qwen4Config};
use serde_json::{json, Value};

pub(super) fn prefix(arch: Qwen4Architecture) -> &'static str {
    match arch {
        Qwen4Architecture::FlashNext => "qwen4_",
        Qwen4Architecture::Moe => "qwen4moe_",
    }
}

// Fixed launch names stay static, including the symbol retained by each GDN replay bank.
macro_rules! fixed_programs {
    ($($variant:ident => $op:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(super) enum FixedProgram { $($variant),+ }

        impl FixedProgram {
            pub(super) fn name(self, arch: Qwen4Architecture) -> &'static str {
                match (self, arch) {
                    $((Self::$variant, Qwen4Architecture::FlashNext) => concat!("qwen4_", $op),
                      (Self::$variant, Qwen4Architecture::Moe) => concat!("qwen4moe_", $op),)+
                }
            }
        }
    };
}

fixed_programs! {
    HcPre => "hc_pre", HcPostPre => "hc_post_pre", HcPost => "hc_post", Head => "head",
    Feedback => "mtp_feedback", Shared => "shared", Add => "add", Scores => "router_scores",
    AddPostNorm => "add_post_norm", HcNormed => "hc_normed", RouterPartials => "router_partials",
    IndexExpand => "index_expand", PleFp8 => "ple_fp8", GdnCommit => "gdn_commit",
    GdnCommit128 => "gdn_commit_m128", IndexCommit => "index_commit",
    IndexCommit128 => "index_commit_m128", PleCommit => "ple_commit", PleCommit128 => "ple_commit_m128",
}

pub(super) fn selected(arch: Qwen4Architecture, name: &str, layout: cuteafd_core::GqaRowServingLayout) -> bool {
    if arch == Qwen4Architecture::FlashNext {
        return cuteafd_loader_qwen4::families::qwen4::selected_program(name, layout, true);
    }
    name.strip_prefix(prefix(arch)).is_some_and(|op| {
        let op = op.strip_suffix("_live").unwrap_or(op);
        // Rank-bound routed experts are owned and validated by the expert runtime.
        !moe::is_routed_receipt(op)
            && kv_record_operation_matches(op, layout)
    })
}

pub(super) fn validate_head_split(
    cfg: &Qwen4Config,
    programs: &Programs<'_>,
    context: usize,
    layout: cuteafd_core::GqaRowServingLayout,
    live: bool,
) -> Result<()> {
    use cuteafd_loader_qwen4::families::qwen4::head_split;
    let half = cfg.tp2_half()?;
    head_split::check_programs_for(cfg.architecture, layout, live, |name| programs.contains(name))?;
    let required = head_split::programs_for(cfg.architecture, layout, live);
    validate_head_split_inventory(&half, context, required.iter().map(String::as_str), |name| programs.spec(name))
}

pub(super) fn validate_head_split_inventory<'a, 'b>(
    half: &Qwen4Config,
    context: usize,
    names: impl IntoIterator<Item = &'a str>,
    spec: impl Fn(&str) -> Result<&'b ProgramSpec>,
) -> Result<()> {
    ensure!(half.is_tp2_half(), "head-split validation requires half geometry");
    for name in names {
        if let Some(base) = name.strip_suffix("_live") {
            let exact = spec(base)?;
            let live = spec(name)?;
            ensure!(
                live.geometry["live_rows"] == true
                    && live.pointers.last().is_some_and(|p| p == "live_rows_ptr")
                    && live.pointers[..live.pointers.len() - 1] == exact.pointers
                    && live.scalar_kinds == exact.scalar_kinds
                    && live.capacity_rows == exact.capacity_rows,
                "{name}: live ABI differs from {base} plus live_rows_ptr"
            );
            ensure!(
                live.scratch.iter().all(|(key, bytes)| exact.scratch.get(key).is_some_and(|cap| bytes <= cap)),
                "{name}: live scratch exceeds the admitted {base} workspace"
            );
        }
        validate(half, context, spec(name)?)?;
    }
    Ok(())
}

pub(super) fn validate_selected(cfg: &Qwen4Config, programs: &Programs<'_>, context: usize, layout: cuteafd_core::GqaRowServingLayout,
    selected: impl Fn(&str) -> bool) -> Result<()> {
    let names = programs.names().filter(|name| selected(name));
    validate_inventory(cfg, context, layout, names, |name| programs.spec(name))
}

fn validate_inventory<'a, 'b>(cfg: &Qwen4Config, context: usize, layout: cuteafd_core::GqaRowServingLayout,
    selected_names: impl IntoIterator<Item = &'a str>, spec: impl Fn(&str) -> Result<&'b ProgramSpec>) -> Result<()> {
    super::bms::require_programs(cfg.architecture, layout, |name| spec(name).is_ok())?;
    if cfg.architecture == Qwen4Architecture::FlashNext {
        cfg.check_programs()?;
    } else {
        for name in moe::required(layout) { spec(&name)?; }
    }
    for name in selected_names {
        if let Some(base) = name.strip_suffix("_live") {
            let exact = spec(base)?;
            let live = spec(name)?;
            ensure!(live.geometry["live_rows"] == true && live.pointers.last().is_some_and(|p| p == "live_rows_ptr")
                && live.pointers[..live.pointers.len() - 1] == exact.pointers
                && live.scalar_kinds == exact.scalar_kinds && live.capacity_rows == exact.capacity_rows,
                "{name}: live ABI differs from {base} plus live_rows_ptr");
            ensure!(live.scratch.iter().all(|(key, bytes)| exact.scratch.get(key).is_some_and(|cap| bytes <= cap)),
                "{name}: live scratch exceeds the admitted {base} workspace");
        }
        validate(cfg, context, spec(name)?)?;
    }
    Ok(())
}

pub(super) fn packed_inventory<'a>(arch: Qwen4Architecture, required: impl IntoIterator<Item = &'a str>)
    -> Result<Vec<(&'a str, crate::shared::prefill_packing::ProgramRows)>> {
    use crate::shared::prefill_packing::{validate_program_inventory, ProgramRows::*};
    let required = required.into_iter().collect::<Vec<_>>();
    let inventory = required.iter().map(|&name| {
        let op = name.strip_prefix(prefix(arch)).ok_or_else(|| anyhow::anyhow!("Qwen program prefix"))?;
        let role = match op {
            "hc_pre" | "hc_post_pre" | "hc_post" | "router_scores" | "shared" | "add" | "ple_fp8" => PackedRows,
            "add_post_norm" | "hc_normed" | "router_partials" if arch == Qwen4Architecture::Moe => PackedRows,
            "attn_pack" | "attn_gate" | "shared_act" | "shared_gate" if arch == Qwen4Architecture::Moe => PackedRows,
            "ple_bf16" | "expert_input_quant" if arch == Qwen4Architecture::FlashNext => PackedRows,
            "head_fp8" | "ple_fp8_decode" | "ple_bf16_decode" if arch == Qwen4Architecture::FlashNext => SequenceLocal,
            "mtp_norm" if arch == Qwen4Architecture::Moe => SequenceLocal,
            "head" | "mtp_feedback" | "gdn_commit" | "gdn_commit_m128" | "index_commit" | "index_commit_m128"
                | "ple_commit" | "ple_commit_m128" | "index_expand" => SequenceLocal,
            _ if kv_record_operation(op).is_some() => SequenceLocal,
            _ if arch == Qwen4Architecture::Moe && op.rsplit_once("_m").is_some_and(|(stem, rows)|
                matches!(stem, "gdn" | "gdn_projected" | "attn_projection" | "index_topk" | "attn_o")
                    && matches!(rows, "64" | "128" | "4096")) => SequenceLocal,
            _ if arch == Qwen4Architecture::FlashNext && ["gdn_", "attn_projection_", "index_topk_", "attn_o_"]
                .iter().any(|stem| op.starts_with(stem)) => SequenceLocal,
            _ => bail!("Qwen program {name} lacks an explicit packed row role"),
        };
        Ok((name, role))
    }).collect::<Result<Vec<_>>>()?;
    validate_program_inventory(required, &inventory)?;
    Ok(inventory)
}

/// Build-time and cross-family check: validate every Qwen4 FlashNext (`qwen4_*`)
/// and Qwen4-MoE coordinator (`qwen4moe_*`, excluding routed expert receipts)
/// packed-path export present in `manifest`. Returns `Ok(())` for manifests
/// carrying neither coordinator target namespace (including Spark manifests that
/// contain only `qwen4moe_fp8_<digest>` routed expert receipts).
pub fn validate_manifest_packing_inventory(manifest: &serde_json::Value) -> Result<()> {
    use cuteafd_core::GqaRowServingLayout;
    let programs = manifest["programs"].as_array().ok_or_else(|| anyhow::anyhow!("Qwen4 packing check: manifest has no programs"))?;
    let names: Vec<&str> = programs.iter()
        .map(|entry| entry["name"].as_str().ok_or_else(|| anyhow::anyhow!("Qwen4 packing check: program without a name")))
        .collect::<Result<_>>()?;
    let layouts = [
        GqaRowServingLayout::Fp8,
        GqaRowServingLayout::Bf16,
        GqaRowServingLayout::I8,
        GqaRowServingLayout::I8I4,
        GqaRowServingLayout::I4,
        GqaRowServingLayout::I4m,
        GqaRowServingLayout::I8I4m,
        GqaRowServingLayout::I4mr,
    ];
    for arch in [Qwen4Architecture::FlashNext, Qwen4Architecture::Moe] {
        let pfx = prefix(arch);
        let has_target = names.iter().any(|name| {
            name.strip_prefix(pfx).is_some_and(|op| {
                let op = op.strip_suffix("_live").unwrap_or(op);
                arch == Qwen4Architecture::FlashNext || !moe::is_routed_receipt(op)
            })
        });
        if !has_target {
            continue;
        }
        for layout in layouts {
            let writer = format!("{pfx}attn_post_c{}", layout.program_suffix());
            let always = matches!(layout, GqaRowServingLayout::Fp8 | GqaRowServingLayout::Bf16);
            if !always && !names.contains(&writer.as_str()) {
                continue;
            }
            let required: Vec<&str> = names.iter().copied()
                .filter(|name| !name.ends_with("_live") && selected(arch, name, layout))
                .collect();
            ensure!(!required.is_empty(), "Qwen4 packing check ({arch:?}, {layout}): empty required set");
            packed_inventory(arch, required)?;
        }
    }
    Ok(())
}

pub(super) fn ple_packed_cap(cap: usize, ple: bool) -> usize {
    if ple { cap.min(cuteafd_loader_qwen4::families::qwen4::PLE_SKINNY_ROWS) } else { cap }
}

fn namespace_prefix(cfg: &Qwen4Config) -> &'static str {
    if cfg.is_tp2_half() {
        cuteafd_loader_qwen4::families::qwen4::head_split::prefix(cfg.architecture)
    } else {
        prefix(cfg.architecture)
    }
}

fn expected(cfg: &Qwen4Config, name: &str) -> Result<Value> {
    let prefix = namespace_prefix(cfg);
    let op = name.strip_prefix(prefix).ok_or_else(|| anyhow::anyhow!("{name}: expected {prefix} program namespace"))?;
    let (stem, rows) = match op.rsplit_once("_m") {
        Some((stem, rows)) => (stem, Some(rows.parse::<usize>()?)),
        None => (op, None),
    };
    let record = kv_record_operation(op);
    let stem = if let Some(layout) = record { stem.strip_suffix(layout.program_suffix()).expect("record name") } else { stem };
    let (stem, weights) = if let Some(stem) = stem.strip_suffix("_w8") { (stem, json!("only")) }
        else if let Some(stem) = stem.strip_suffix("_fp8").filter(|_| rows.is_some()) { (stem, json!(true)) }
        else { (stem, json!(false)) };
    let decode_ple = cfg.architecture == Qwen4Architecture::FlashNext && matches!(stem, "ple_fp8_decode" | "ple_bf16_decode");
    let stem = if decode_ple { stem.strip_suffix("_decode").expect("decode PLE") } else { stem };
    let commit_rows = match stem {
        "ple_commit" | "gdn_commit" | "index_commit" => {
            let r = rows.unwrap_or(64);
            ensure!([64, 128].contains(&r), "{name}: unsupported Qwen commit replay_rows {r}");
            r
        }
        _ => 64,
    };
    let replay_rows = match stem {
        "gdn" | "gdn_projected" => rows.unwrap_or(64),
        "gdn_commit" => commit_rows,
        _ => 64,
    };
    let replay = if [64, 128].contains(&replay_rows) {
        crate::shared::qwen::GdnLayout::with_replay_rows(cfg.gdn_geometry(), replay_rows)?.replay_layer_bytes
    } else {
        crate::shared::qwen::GdnLayout::new(cfg.gdn_geometry())?.replay_layer_bytes
    };
    let state_rows = (cfg.ple_conv - 1) * cfg.ngram_size;
    let width = cfg.dense_context().next_multiple_of(64);
    let tail_bytes = cuteafd_loader_qwen4::serving_capacity::QWEN_INDEX_TAIL_BYTES;
    let mut geometry = match stem {
        "hc_pre" | "hc_post_pre" | "hc_post" | "head" | "add_post_norm" | "hc_normed" => json!({"hidden":cfg.hidden,
            "streams":cfg.hc_count,"lowrank":cfg.hc_lowrank,"eps":cfg.rms_norm_eps}),
        "head_fp8" => json!({"hidden":cfg.hidden,"vocab":cfg.vocab_size,"max_rows":64}),
        "mtp_feedback" | "mtp_norm" => json!({"hidden":cfg.hidden,"streams":cfg.hc_count,"eps":cfg.rms_norm_eps}),
        "router_scores" => json!({"hidden":cfg.hidden,"experts":cfg.experts,"top_k":cfg.topk}),
        // The fused select folds exactly ROUTER_SPLITS parts (#552 stage 3).
        "router_partials" if cfg.architecture == Qwen4Architecture::Moe => json!({"hidden":cfg.hidden,
            "experts":cfg.experts,"top_k":cfg.topk,"splits":super::engine::ROUTER_SPLITS}),
        "shared" => {
            let layout = cuteafd_loader_qwen4::families::qwen4::weight_layout::SharedGateUpLayout::new(cfg)?;
            json!({"hidden":cfg.hidden,"inter":cfg.shared_intermediate,"rows":layout.rows})
        }
        "add" => json!({"hidden":cfg.hidden}),
        "expert_input_quant" if cfg.architecture == Qwen4Architecture::FlashNext => json!({"hidden":cfg.hidden,"row_bytes":cfg.hidden + cfg.hidden / 32,
            "expected_m":80,"amax_floor":1e-4}),
        "ple_bf16" | "ple_fp8" => json!({"hidden":cfg.hidden,"streams":cfg.hc_count,
            "rows_per_token":cfg.ple_rows(),"row_dim":cfg.ple_dim / cfg.ple_rows(),"taps":cfg.ple_conv,
            "dilation":cfg.ngram_size,"state_rows":state_rows,"fp8":stem == "ple_fp8"}),
        "ple_commit" => json!({"channels":cfg.hidden * cfg.hc_count,"state_rows":state_rows,"replay_rows":commit_rows}),
        "gdn_commit" => json!({"value_heads":cfg.gdn_value_heads,"key_heads":cfg.gdn_key_heads,
            "channels":cfg.gdn_conv_width(),"replay_rows":commit_rows,"replay_bytes":replay}),
        "index_commit" => json!({"tail_bytes":tail_bytes,"replay_rows":commit_rows}),
        "gdn" => json!({"hidden":cfg.hidden,"key_heads":cfg.gdn_key_heads,"value_heads":cfg.gdn_value_heads,
            "head_dim":cfg.gdn_head_dim,"in_width":cfg.gdn_conv_width() + cfg.gdn_value_width() + 2 * cfg.gdn_value_heads,
            "eps":cfg.rms_norm_eps,"fp8_weights":weights}),
        "gdn_projected" => json!({"hidden":cfg.hidden,"key_heads":cfg.gdn_key_heads,"value_heads":cfg.gdn_value_heads,
            "head_dim":cfg.gdn_head_dim,"in_width":cfg.gdn_conv_width() + cfg.gdn_value_width() + 2 * cfg.gdn_value_heads,
            "eps":cfg.rms_norm_eps,"projected_inputs":true}),
        "attn_pack" => json!({"widths":[2 * cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim,
            cfg.kv_heads * cfg.head_dim, (cfg.index_heads + 1) * cfg.index_head_dim],"in_width":cfg.attn_in_width()}),
        "attn_gate" => json!({"width":cfg.heads * cfg.head_dim}),
        "shared_act" => json!({"hidden":cfg.hidden,"inter":cfg.shared_intermediate}),
        "shared_gate" => json!({"hidden":cfg.hidden}),
        "attn_projection" => json!({"hidden":cfg.hidden,"in_width":cfg.attn_in_width(),"fp8_weights":weights}),
        "attn_post_c" => json!({"hidden":cfg.hidden,"heads":cfg.heads,"kv_heads":cfg.kv_heads,
            "head_dim":cfg.head_dim,"index_heads":cfg.index_heads,"rope_dim":cfg.rope_dim,
            "rope_theta":cfg.rope_theta,"mrope_section":[11,11,10],"page_rows":64,"eps":cfg.rms_norm_eps,
            "max_rows":4096,"tail_bytes":tail_bytes}),
        "attn_o" => json!({"hidden":cfg.hidden,"width":cfg.heads * cfg.head_dim,"fp8_weights":weights}),
        "index_topk" => json!({"index_heads":cfg.index_heads,"index_head_dim":cfg.index_head_dim,
            "blocks":cfg.index_budget / cfg.index_block,"block":cfg.index_block}),
        "index_expand" => json!({"blocks":cfg.index_budget / cfg.index_block,"width":width,"dense_limit":cfg.dense_context()}),
        "sparse_gqa" => json!({"heads":cfg.heads,"kv_heads":cfg.kv_heads,"head_dim":cfg.head_dim,
            "width":width,"softmax_scale":(cfg.head_dim as f64).sqrt().recip()}),
        "bms_seal" | "bms_seal_from" => {
            let layout = record.ok_or_else(|| anyhow::anyhow!("{name}: invalid Qwen BMS seal name"))?;
            let bms = layout.bms_layout().ok_or_else(|| anyhow::anyhow!("{name}: non-BMS seal name"))?;
            let page = cuteafd_core::BmsPageLayout::gqa_rows(
                bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, cuteafd_core::KV_BMS_SEAL_ROWS);
            let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
            let mode = if stem == "bms_seal" { "staging" } else { "launch_rows" };
            json!({
                "kv_heads": cfg.kv_heads, "k_dim": cfg.head_dim, "v_dim": cfg.head_dim,
                "kv_format": bms.label(), "kv_cache": bms.label(),
                "bms_version": cuteafd_core::KV_BMS_PAGE_VERSION,
                "kv_bms_page_version": cuteafd_core::KV_BMS_PAGE_VERSION,
                "page_rows": cuteafd_core::KV_BMS_SEAL_ROWS,
                "block_rows": cuteafd_core::KV_BMS_BLOCK_ROWS,
                "record_bytes": page.record, "header_bytes": page.header,
                "page_stride_bytes": page.stride(),
                "staging_channels": channels, "staging_row_bytes": channels * 2,
                "mode": mode,
            })
        }
        _ => bail!("{name}: no Qwen geometry contract"),
    };
    if let Some(rows) = rows {
        if !matches!(stem, "ple_commit" | "gdn_commit" | "index_commit") {
            let bms_reader = stem == "sparse_gqa" && record.is_some_and(|r| r.bms_layout().is_some());
            if bms_reader {
                ensure!([64, 4096].contains(&rows), "{name}: BMS sparse reader supports only m64 and m4096 (got m{rows})");
            } else {
                ensure!([64, 128, 4096].contains(&rows), "{name}: unsupported Qwen row capacity {rows}");
            }
            geometry["max_rows"] = json!(rows);
            let is_decode = rows <= 128;
            if weights == "only" || stem == "sparse_gqa" {
                geometry[if stem == "sparse_gqa" { "route" } else { "mode" }] = json!(if is_decode { "decode" } else { "prefill" });
            }
            if matches!(stem, "gdn" | "gdn_projected") {
                geometry["replay_rows"] = if is_decode { json!(rows) } else { Value::Null };
                geometry["replay_bytes"] = if is_decode { json!(replay) } else { Value::Null };
                if cfg.architecture == Qwen4Architecture::Moe {
                    geometry["chunked_min_rows"] = if is_decode { Value::Null } else { json!(64) };
                }
            }
        }
    }
    if matches!(stem, "attn_post_c" | "sparse_gqa") {
        let layout = record.ok_or_else(|| anyhow::anyhow!("{name}: invalid Qwen record name"))?;
        geometry["kv_format"] = json!(layout.label());
        geometry["record_bytes"] = json!(if cfg.is_tp2_half() {
            cfg.kv_record_bytes(layout)
        } else {
            layout.record_bytes(cfg.kv_heads, cfg.head_dim)
        });
        if let Some(bms) = layout.bms_layout() {
            ensure!(
                bms != cuteafd_core::GqaBmsKvLayout::I8I4mr,
                "{name}: Qwen4 rotated BMS KV layout i8:i4mr is not supported yet"
            );
            let page = cuteafd_core::BmsPageLayout::gqa_rows(
                bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, cuteafd_core::KV_BMS_SEAL_ROWS);
            geometry["bms_version"] = json!(cuteafd_core::KV_BMS_PAGE_VERSION);
            geometry["header_bytes"] = json!(page.header);
            geometry["page_stride_bytes"] = json!(page.stride());
            geometry["page_rows"] = json!(cuteafd_core::KV_BMS_SEAL_ROWS);
            if bms.rotated() {
                geometry["rht_layout_version"] = json!(cuteafd_core::RHT_LAYOUT_VERSION);
                geometry["base_layout"] = json!(bms.unrotated_sealer_base().label());
                if stem == "sparse_gqa" {
                    geometry["splits"] = json!(1);
                    geometry["inverse_fused"] = json!(true);
                }
            }
            if stem == "attn_post_c" {
                let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
                geometry["kv_cache"] = json!(bms.label());
                geometry["kv_bms_page_version"] = json!(cuteafd_core::KV_BMS_PAGE_VERSION);
                geometry["staging_channels"] = json!(channels);
                geometry["staging_row_bytes"] = json!(channels * 2);
            }
        }
    }
    if cfg.architecture == Qwen4Architecture::Moe {
        match stem {
            "router_scores" => geometry["logits_rounding"] = json!("bf16_before_fp32_softmax"),
            "sparse_gqa" => geometry["reduction"] = json!("direct"),
            _ => {}
        }
    }
    if cfg.is_tp2_half() && matches!(stem, "gdn" | "attn_o" | "shared") {
        geometry["output_dtype"] = json!("float32");
    }
    if decode_ple { geometry["decode_projection"] = json!("singleton_simt"); }
    Ok(geometry)
}

fn validate(cfg: &Qwen4Config, context: usize, spec: &ProgramSpec) -> Result<()> {
    let base = spec.name.strip_suffix("_live").unwrap_or(&spec.name);
    let expected = expected(cfg, base)?;
    let op = base.strip_prefix(namespace_prefix(cfg)).expect("validated program namespace");
    if cfg.architecture == Qwen4Architecture::Moe {
        moe::validate_abi(op, spec, cfg.is_tp2_half())?;
    }
    if let Some(layout) = kv_record_operation(op) {
        if let Some(bms) = layout.bms_layout() {
            ensure!(
                !spec.name.ends_with("_live") && spec.geometry.get("live_rows").is_none(),
                "{}: Qwen4 BMS program must not use _live ABI",
                spec.name
            );
            if bms.rotated() {
                if op.starts_with("attn_post_c") {
                    const EXPECTED_POST: [&str; 24] = [
                        "proj", "q_norm", "k_norm", "iq_norm", "ik_norm",
                        "rope_positions", "block_rope_positions", "positions", "kv_slots", "pool_slots",
                        "state_slots", "seq_first", "kv_cache", "tails", "replay", "index_cache",
                        "query", "gate", "index_q",
                        "staging", "staging_slots", "launch_rows", "k_signs", "v_signs",
                    ];
                    ensure!(
                        spec.pointers.iter().map(String::as_str).eq(EXPECTED_POST),
                        "{}: rotated BMS attn_post_c pointer ABI mismatch",
                        spec.name
                    );
                    ensure!(
                        spec.scalar_kinds == b"iill",
                        "{}: rotated BMS attn_post_c scalar ABI mismatch",
                        spec.name
                    );
                } else if op.starts_with("sparse_gqa") {
                    const EXPECTED_GQA: [&str; 8] = [
                        "query", "kv_cache", "positions", "page_table", "indices", "out", "scratch", "v_signs",
                    ];
                    ensure!(
                        spec.pointers.iter().map(String::as_str).eq(EXPECTED_GQA),
                        "{}: rotated BMS sparse_gqa pointer ABI mismatch",
                        spec.name
                    );
                    ensure!(
                        spec.scalar_kinds == b"iiii",
                        "{}: rotated BMS sparse_gqa scalar ABI mismatch",
                        spec.name
                    );
                    ensure!(
                        spec.scratch.len() == 1 && spec.scratch.get("scratch").is_some_and(|&n| n > 0),
                        "{}: rotated BMS sparse_gqa missing positive scratch extent",
                        spec.name
                    );
                }
            } else {
                ensure!(
                    spec.geometry.get("rht_layout_version").is_none(),
                    "{}: unrotated BMS program must not declare rht_layout_version",
                    spec.name
                );
            }
        }
    }
    for (key, value) in expected.as_object().expect("geometry object") {
        let actual = spec.geometry.get(key);
        // JSON preserves integer vs float representation; numerical fields need value equality.
        let equal = actual.is_some_and(|actual| actual == value ||
            actual.as_f64().zip(value.as_f64()).is_some_and(|(a, b)| a == b));
        ensure!(equal, "{}: geometry.{key} must be {value}, got {actual:?}", spec.name);
    }
    if let Some(rows) = expected.get("max_rows").and_then(Value::as_u64) {
        if base.rsplit_once("_m").is_some_and(|(_, r)| r.parse::<usize>().is_ok())
            || spec.name.contains("_attn_post_c") {
            ensure!(u64::from(spec.capacity_rows) == rows, "{}: manifest row capacity disagrees with geometry", spec.name);
        }
    }
    if spec.name.contains("_index_topk_") {
        ensure!(context > 0 && spec.geometry["max_context"].as_u64().is_some_and(|n| n >= context as u64),
            "{}: compiled index context does not cover {context}", spec.name);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_attention_plan_narrows_both_sparse_twins_before_validation() -> Result<()> {
        use cuteafd_core::{coordinator_programs::AttentionReductionPlan, GqaRowServingLayout};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let export: Value = serde_json::from_str(include_str!("../../../../cuteafd-daemon/tests/fixtures/qwen4_flash_live_decode.json"))?;
        let rows = export["sparse_programs"].as_array().unwrap();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, rows)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": rows}))?)?;
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let plan = AttentionReductionPlan::new(64, Some(3), None)?;
        assert_eq!(plan.rows(), 4);
        let layout = GqaRowServingLayout::Bf16;
        let selected = |name: &str| cuteafd_loader_qwen4::families::qwen4::selected_program(name, layout, true);
        let programs = library.programs()?.with_manifest(&path)?.with_attention_plan(plan, selected)?;
        validate_selected(&cfg, &programs, 1_048_576, layout, selected)?;
        for (cap, bytes) in [(64, 50_530_304), (128, 101_058_560)] {
            for suffix in ["", "_live"] {
                assert_eq!(programs.spec(&format!("qwen4_sparse_gqa_m{cap}{suffix}"))?.scratch["scratch"], bytes);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_inventory_uses_startup_names_and_fails_closed_on_new_programs() -> Result<()> {
        use crate::shared::prefill_packing::ProgramRows::*;
        let names = ["qwen4_shared", "qwen4_ple_fp8", "qwen4_gdn_w8_m64", "qwen4_mtp_feedback",
            "qwen4_gdn_commit", "qwen4_ple_commit", "qwen4_ple_fp8_decode", "qwen4_ple_bf16_decode"];
        let roles = packed_inventory(Qwen4Architecture::FlashNext, names)?;
        assert_eq!(roles.iter().map(|(_, role)| *role).collect::<Vec<_>>(),
            [PackedRows, PackedRows, SequenceLocal, SequenceLocal, SequenceLocal, SequenceLocal, SequenceLocal, SequenceLocal]);
        assert!(packed_inventory(Qwen4Architecture::FlashNext, names.into_iter().chain(["qwen4_new_projection"])).is_err());
        assert!(packed_inventory(Qwen4Architecture::FlashNext, ["qwen4_shared", "qwen4_shared"]).is_err());
        assert_eq!(ple_packed_cap(64, true), 24);
        assert_eq!(ple_packed_cap(16, true), 16);
        assert_eq!(ple_packed_cap(64, false), 64);
        Ok(())
    }

    #[test]
    fn live_program_preserves_base_operands_and_scratch_contract() -> Result<()> {
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let name = "qwen4_hc_pre";
        let exact = ProgramSpec { name: name.into(), pointers: vec!["residual".into(), "scratch".into()],
            scalar_kinds: vec![b'i'], scratch: [("scratch".into(), 128)].into_iter().collect(),
            capacity_rows: 4096, geometry: expected(&cfg, name)? };
        let mut live = exact.clone();
        live.name.push_str("_live");
        live.geometry["live_rows"] = json!(true);
        live.pointers.push("live_rows_ptr".into());
        let check = |live: &ProgramSpec| {
            validate_inventory(&cfg, 1024, cuteafd_core::GqaRowServingLayout::Fp8,
                [live.name.as_str()], |n| if n == name { Ok(&exact) } else { Ok(live) })
        };
        check(&live)?;
        live.scratch.insert("scratch".into(), 129);
        assert!(check(&live).is_err());
        live.scratch.insert("scratch".into(), 128);
        live.pointers.swap(0, 1);
        assert!(check(&live).is_err());
        live.pointers.clear();
        assert!(check(&live).is_err());
        Ok(())
    }

    #[test]
    fn qwen_moe_hybrid_state_manifest_shapes_and_namespace() -> Result<()> {
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let hc = expected(&cfg, "qwen4moe_hc_pre")?;
        assert_eq!((hc["hidden"].as_u64(), hc["streams"].as_u64(), hc["lowrank"].as_u64()),
            (Some(2048), Some(4), Some(256)));
        assert_eq!(expected(&cfg, "qwen4moe_shared")?["rows"], 1025);
        let packed = cuteafd_loader_qwen4::families::qwen4::weight_layout::SharedGateUpLayout::new(&cfg)?;
        assert_eq!((packed.rows, packed.padding_rows), (1025, 0));
        let gdn = expected(&cfg, "qwen4moe_gdn_m64")?;
        assert_eq!((gdn["key_heads"].as_u64(), gdn["value_heads"].as_u64(), gdn["in_width"].as_u64()),
            (Some(16), Some(32), Some(12352)));
        let attn = expected(&cfg, "qwen4moe_attn_post_c_kv_fp8")?;
        assert_eq!((attn["heads"].as_u64(), attn["kv_heads"].as_u64(), attn["record_bytes"].as_u64()),
            (Some(16), Some(2), Some(1040)));
        assert_eq!(expected(&cfg, "qwen4moe_mtp_feedback")?["streams"], 4);
        assert!(expected(&cfg, "qwen4_hc_pre").is_err());
        assert!(expected(&cfg, "qwen4moe_expert_input_quant").is_err());
        Ok(())
    }

    #[test]
    fn pinned_exporter_attention_geometry_is_accepted_independently() -> Result<()> {
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        // Literal fields from compile_qwen4_attn_post_c_aot, not expected().
        let mut spec = ProgramSpec { name: "qwen4_attn_post_c_kv_fp8".into(),
            pointers: vec![], scalar_kinds: vec![], scratch: Default::default(), capacity_rows: 4096,
            geometry: json!({"hidden":2560,"heads":24,"kv_heads":2,"head_dim":256,
                "index_heads":4,"rope_dim":64,"rope_theta":10000000,"mrope_section":[11,11,10],
                "record_bytes":1040,"kv_format":"fp8","page_rows":64,"eps":1e-6,
                "max_rows":4096,"tail_bytes":784}) };
        validate(&cfg, 262144, &spec)?;
        spec.geometry["record_bytes"] = json!(2048);
        assert!(validate(&cfg, 262144, &spec).is_err());
        spec.geometry["record_bytes"] = json!(1040);
        spec.geometry.as_object_mut().unwrap().remove("mrope_section");
        assert!(validate(&cfg, 262144, &spec).is_err());
        Ok(())
    }

    #[test]
    fn integer_record_names_and_literal_k1_geometry_are_validated() -> Result<()> {
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        use crate::shared::prefill_packing::ProgramRows::SequenceLocal;
        // K1 frozen layout table: H=2, D=256. Independent of expected().
        for (suffix, format, bytes) in [("_kv_i8", "i8", 1072),
            ("_kv_i8_i4", "i8:i4", 816), ("_kv_i4", "i4", 560)] {
            let name = format!("qwen4_attn_post_c{suffix}");
            let mut spec = ProgramSpec { name, pointers: vec![], scalar_kinds: vec![],
                scratch: Default::default(), capacity_rows: 4096,
                geometry: json!({"hidden":2560,"heads":24,"kv_heads":2,"head_dim":256,
                    "index_heads":4,"rope_dim":64,"rope_theta":10000000,"mrope_section":[11,11,10],
                    "record_bytes":bytes,"kv_format":format,"page_rows":64,"eps":1e-6,"max_rows":4096,"tail_bytes":784}) };
            validate(&cfg, 262144, &spec)?;
            assert_eq!(packed_inventory(Qwen4Architecture::FlashNext, [spec.name.as_str()])?[0].1, SequenceLocal);
            spec.geometry["record_bytes"] = json!(1040);
            assert!(validate(&cfg, 262144, &spec).is_err());
            for (rows, route) in [(64, "decode"), (128, "decode"), (4096, "prefill")] {
                spec.name = format!("qwen4_sparse_gqa{suffix}_m{rows}");
                spec.capacity_rows = rows;
                spec.geometry = json!({"heads":24,"kv_heads":2,"head_dim":256,
                    "width":cfg.dense_context().next_multiple_of(64),"softmax_scale":0.0625,
                    "record_bytes":bytes,"kv_format":format,"max_rows":rows,"route":route});
                validate(&cfg, 262144, &spec)?;
                assert_eq!(packed_inventory(Qwen4Architecture::FlashNext, [spec.name.as_str()])?[0].1, SequenceLocal);
                spec.geometry["kv_format"] = json!("fp8");
                assert!(validate(&cfg, 262144, &spec).is_err());
            }
        }
        for name in ["qwen4_attn_post_c_kv_i4_m64", "qwen4_sparse_gqa_kv_i8_m256",
            "qwen4_sparse_gqa_kv_i8_i4_m64_extra", "qwen4_sparse_gqa_kv_i8_i8_m64"] {
            assert!(expected(&cfg, name).is_err());
            assert!(packed_inventory(Qwen4Architecture::FlashNext, [name]).is_err());
        }
        Ok(())
    }

    #[test]
    fn qwen_geometry_rejects_stale_fields_and_missing_context() -> Result<()> {
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        for op in ["hc_pre", "hc_post_pre", "hc_post", "head", "head_fp8", "mtp_feedback", "router_scores",
            "shared", "add", "expert_input_quant", "ple_bf16", "ple_fp8", "ple_bf16_decode", "ple_fp8_decode", "ple_commit", "gdn_commit",
            "index_commit",
            "index_expand", "gdn_m64", "gdn_m4096", "gdn_w8_m64", "gdn_w8_m4096", "gdn_fp8_m64",
            "attn_projection_m64", "attn_projection_w8_m64", "attn_post_c", "attn_post_c_kv_fp8",
            "attn_o_fp8_m64", "attn_o_w8_m4096", "index_topk_m64", "index_topk_m4096",
            "sparse_gqa_m64", "sparse_gqa_kv_fp8_m4096"] {
            let name = format!("qwen4_{op}");
            let mut spec = ProgramSpec { name, pointers: vec![], scalar_kinds: vec![], scratch: Default::default(),
                capacity_rows: 4096, geometry: Value::Null };
            spec.geometry = expected(&cfg, &spec.name)?;
            if op.contains("_m") { spec.capacity_rows = spec.geometry["max_rows"].as_u64().unwrap() as u32; }
            if op.starts_with("index_topk") { spec.geometry["max_context"] = json!(1_048_576); }
            validate(&cfg, 262144, &spec)?;
            for key in spec.geometry.as_object().unwrap().keys().cloned().collect::<Vec<_>>() {
                let saved = spec.geometry[&key].clone();
                spec.geometry[&key] = json!("stale");
                assert!(validate(&cfg, 262144, &spec).is_err(), "{op}.{key}");
                spec.geometry[&key] = saved;
            }
            if op.contains("_m") {
                spec.capacity_rows = 1;
                assert!(validate(&cfg, 262144, &spec).is_err(), "{op}: wrong capacity");
            }
            if op.starts_with("index_topk") {
                spec.capacity_rows = spec.geometry["max_rows"].as_u64().unwrap() as u32;
                spec.geometry["max_context"] = json!(131072);
                assert!(validate(&cfg, 262144, &spec).is_err());
            }
        }
        Ok(())
    }
}
