//! Ling-3.3-flash config fixtures and stock `fitq v2.0.1` package/program generators for CPU tests.
use super::{
    cache::KdaState,
    catalog::{self, Forms, Operand, Role},
    programs,
    routed::{self, ActivationClass},
    Ling33Config,
};
use cuteafd_core::{Exl3RowPolicy, MlaKvLayout};
use cuteafd_loader_io::formats::exl3_storage::{core_width, Exl3Codebook};
use cuteafd_loader_io::formats::fitq2::{
    fixture::{block_float_records, linear_extents, signs_record, write_package, PartSpec},
    slots::FITQ2_CODE_LADDER,
    MANIFEST,
};
use cuteafd_loader_placement::formats::fitq2::SlotPrograms;
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use cuteafd_loader_plan::plan::fitq_bank::offline_capacity_manifest;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The launch fixture whose name starts with `name`.
pub fn fixture(name: &str) -> Value {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../../../cuteafd-loader/tests/fixtures/launch-families.json"
    ))
    .unwrap();
    cases
        .into_iter()
        .find(|case| case["name"].as_str().unwrap().starts_with(name))
        .unwrap()["config"]
        .take()
}

/// `config.json` of inclusionAI/Ling-3.3-flash at dc830a57, without its list of unquantized modules.
pub fn official_config() -> Value {
    fixture("Ling-3.3-flash @")
}

/// Official `config.json` annotated as a stock `fitq v2.0.1` `input_major` package.
pub fn fitq2_config() -> Value {
    let mut config = official_config();
    config["quantization_config"] = json!({
        "quant_method": "fitq",
        "version": "2.0.1",
        "tile_order": "input_major",
        "manifest": MANIFEST,
    });
    config
}

/// Representative 4bpw routed code assignment (`fq3p5` + `fq4`, class `H`).
pub fn expert_code_4bpw(expert: usize) -> &'static str {
    if expert % 2 == 0 { "fq4" } else { "fq3p5" }
}

/// Representative 2bpw routed code assignment (`fq1p5` + `fq2`, class `L`).
pub fn expert_code_2bpw(expert: usize) -> &'static str {
    if expert % 2 == 0 { "fq2" } else { "fq1p5" }
}

/// A dense code per layer, all 16 of FITQ 2.0 in turn (`fq0p5` to `fq6` and `plain8`).
pub fn full_dense_ladder_code(name: &str) -> &'static str {
    // Shared experts and q_a_proj are protected as `plain8` in stock fitq v2.0.1.
    if name.contains(".shared_experts.") || name.ends_with(".q_a_proj.weight") {
        return "plain8";
    }
    let layer = name
        .strip_prefix(catalog::LAYERS)
        .and_then(|r| r.split_once('.'))
        .and_then(|(l, _)| l.parse::<usize>().ok())
        .unwrap_or(0);
    const LADDER: [&str; 16] = [
        "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8",
        "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    ];
    LADDER[layer % LADDER.len()]
}

/// The dense codes below 2 bits.
pub const LOW_CODES: [&str; 6] = ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75"];

/// Every dense matrix in one of [`LOW_CODES`]: each of them in dense layers, KDA layers and sparse MLA layers.
pub fn low_dense_code(name: &str) -> &'static str {
    let layer = name.strip_prefix(catalog::LAYERS).and_then(|rest| rest.split_once('.'))
        .map_or(0, |(layer, _)| layer.parse::<usize>().unwrap());
    // One layer in eight has the sparse MLA. Without the correction it would get only every second code.
    LOW_CODES[(layer - layer / 8) % LOW_CODES.len()]
}

/// Stock `fitq v2.0.1` 4bpw dense code assignment (`fq4..fq6 + plain8`).
pub fn dense_code_4bpw(name: &str) -> &'static str {
    if name.contains(".shared_experts.")
        || name.ends_with(".q_a_proj.weight")
        || name.ends_with(".q_b_proj.weight")
    {
        return "plain8";
    }
    let layer = name
        .strip_prefix(catalog::LAYERS)
        .and_then(|r| r.split_once('.'))
        .and_then(|(l, _)| l.parse::<usize>().ok())
        .unwrap_or(0);
    const LADDER: [&str; 6] = ["fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"];
    LADDER[layer % LADDER.len()]
}

/// The record of the signs that matrix `name` takes its input with. Matrices with one input share it.
fn input_signs(name: &str) -> String {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    if name == catalog::HEAD {
        return "HEAD.in.lm_head".into();
    }
    let Some((layer, matrix)) = stem.strip_prefix(catalog::LAYERS).and_then(|rest| rest.split_once('.')) else {
        return format!("VISION.in.{stem}");
    };
    let leader = match matrix {
        "attention.k_proj" | "attention.v_proj" => "attention.q_proj",
        "attention.kv_a_proj_with_mqa" => "attention.q_a_proj",
        "mlp.up_proj" => "mlp.gate_proj",
        "mlp.shared_experts.gate_proj" | "mlp.shared_experts.up_proj" => "mlp.experts.gate_up",
        expert if expert.ends_with(".gate_up") => "mlp.experts.gate_up",
        own => own,
    };
    format!("L{layer}.in.{leader}")
}

/// Write a full-size header-only stock `fitq v2.0.1` Ling-3.3-flash package into `dir`:
/// - `model.word_embeddings.weight` as `int8row`
/// - `lm_head.weight` as `plain8` `rot_in=128, rot_out=1` (`Kind::InputRotated`)
/// - `attention.kv_a_proj_with_mqa.weight` as `plain8` `rot_in=128, rot_out=64` (`Kind::Decoded`)
/// - all 111 vision matrices as `fq6` `rot_out=1` (`linear_fc2` `rot_in=16`, others `rot_in=128`, `Kind::Decoded`)
/// - `f_proj`, `g_proj`, `b_proj`, `w_kc`, `w_vc`, `indexer.*`, conv1d, norms as `exact` BF16/F32
/// - dense core linears using `dense_code`
/// - all 68 × 512 routed experts as `gate_up` in the code `expert_code` gives the expert and `down` in that of the next one
/// - the input signs that FITQ shares, by its names ([`input_signs`])
pub fn write_stock_package(
    dir: &Path,
    dense_code: fn(&str) -> &'static str,
    expert_code: fn(usize) -> &'static str,
    edit: impl Fn(&mut Value),
) {
    write_gated_package(dir, dense_code, expert_code, |_| false, edit);
}

/// `f_proj` and `g_proj` of the KDA layers. Every eighth layer has MLA.
pub fn kda_gate(name: &str) -> bool {
    let layer = name.strip_prefix("model.layers.").and_then(|rest| rest.split('.').next()?.parse::<usize>().ok());
    layer.is_some_and(|layer| layer % 8 != 7) && (name.ends_with(".attention.f_proj.weight") || name.ends_with(".attention.g_proj.weight"))
}

/// As [`write_stock_package`], with the BF16 matrices in FP8 with block scales that `fp8` names (#1666).
pub fn write_gated_package(
    dir: &Path,
    dense_code: fn(&str) -> &'static str,
    expert_code: fn(usize) -> &'static str,
    fp8: impl Fn(&str) -> bool,
    edit: impl Fn(&mut Value),
) {
    let config = fitq2_config();
    let cfg = Ling33Config::from_hf(&config).unwrap();
    let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
    let mut signs = BTreeSet::new();

    for (name, tensor) in catalog::expected(&cfg) {
        let shape = tensor.shape;
        let exact = |dtype: &'static str| {
            (
                json!({"kind":"exact","dtype":dtype,"role":"exact","shape":shape}),
                vec![PartSpec("data", dtype, shape.clone(), Vec::new())],
            )
        };
        let layer = match tensor.role {
            Role::Layer { layer, .. } | Role::Expert { layer, .. } => layer as i64,
            _ => -1,
        };
        let mut ensure_sign = |k: usize, rot_in: usize| -> String {
            let sign = input_signs(&name);
            if signs.insert(sign.clone()) {
                let (rec, mut parts) = signs_record(k, rot_in, (layer.max(0) as u32) * 31 + k as u32);
                parts[0].3.clear();
                records.push((sign.clone(), layer, (rec, parts)));
            }
            sign
        };
        if fp8(&name) {
            assert!(matches!(tensor.forms, Forms::Bf16 | Forms::Bf16OrFp8), "{name}");
            let &[n, k] = shape.as_slice() else { panic!("{name} is no matrix") };
            records.extend(block_float_records(&name, [n, k], None).map(|(name, record)| (name, layer, record)));
            continue;
        }
        let record = match (tensor.forms, tensor.role) {
            (Forms::Bf16 | Forms::Bf16OrFp8, _) => exact("BF16"),
            (Forms::F32, _) => exact("F32"),
            (Forms::Embedding, _) => (
                json!({"kind":"int8row","role":"embedding","shape":shape}),
                vec![
                    PartSpec("scale", "F16", vec![shape[0]], 0x3c00u16.to_le_bytes().repeat(shape[0])),
                    PartSpec("u8", "U8", shape.clone(), Vec::new()),
                ],
            ),
            (Forms::Head, _) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                linear_extents("plain8", [n, k], [128, 1], &sign)
            }
            (Forms::KvA | Forms::DecodedBf16, Role::Layer { operand: Operand::KvA, .. }) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                linear_extents("plain8", [n, k], [128, 64], &sign)
            }
            (Forms::VisionFq6 | Forms::DecodedBf16, Role::Vision) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let rot_in = if name.ends_with("mlp.linear_fc2.weight") { 16 } else { 128 };
                let sign = ensure_sign(k, rot_in);
                let (mut rec, parts) = linear_extents("fq6", [n, k], [rot_in, 1], &sign);
                rec["role"] = json!("vision");
                (rec, parts)
            }
            (Forms::DecodedBf16 | Forms::KvA | Forms::VisionFq6, _) => exact("BF16"),
            (Forms::Core, _) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                linear_extents(dense_code(&name), [n, k], [128, 128], &sign)
            }
            (Forms::Expert, Role::Expert { expert, operand, .. }) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                let code = expert_code(if operand == Operand::Down { expert + 1 } else { expert });
                linear_extents(code, [n, k], [128, 128], &sign)
            }
            (Forms::Expert | Forms::Fp8, _) => unreachable!("{name}"),
        };
        records.push((name, layer, record));
    }

    write_package(dir, config, records, |manifest| {
        manifest["meta"]["names"] = json!({
            "embedding": catalog::EMBEDDING,
            "head": catalog::HEAD,
            "layers": catalog::LAYERS,
            "experts": "mlp.experts",
        });
        edit(manifest);
    });
}

/// Every tensor of the official FP8 checkpoint, scales included, as its headers have them.
pub fn official_tensors(cfg: &Ling33Config) -> Vec<cuteafd_loader_placement::plan::testing::Tensor> {
    let mut out = Vec::new();
    for (name, tensor) in catalog::official(cfg) {
        match tensor.forms {
            Forms::Fp8 => {
                out.push((catalog::scale_name(&name), "F32", catalog::scale_shape(&tensor.shape)));
                out.push((name, "F8_E4M3", tensor.shape));
            }
            Forms::F32 => out.push((name, "F32", tensor.shape)),
            _ => out.push((name, "BF16", tensor.shape)),
        }
    }
    out
}

/// The official checkpoint as `config.json` and one shard of real headers over a hole.
pub fn write_official_snapshot(dir: &Path) {
    cuteafd_loader_placement::plan::testing::snapshot_with_source(
        dir,
        "ling33-official-fp8-v1",
        include_bytes!("testing.rs"),
        |dir| {
            let config = official_config();
            let cfg = Ling33Config::from_hf(&config).unwrap();
            cuteafd_loader_placement::plan::testing::write_snapshot(dir, &config, &official_tensors(&cfg), None);
        },
    );
}

#[test]
fn official_tensors_are_those_of_the_published_headers() {
    let tensors = official_tensors(&Ling33Config::from_hf(&official_config()).unwrap());
    let bytes = |dtype: &str| tensors.iter().filter(|(_, d, _)| *d == dtype)
        .map(|(_, _, shape)| shape.iter().product::<usize>()).sum::<usize>();
    // inclusionAI/Ling-3.3-flash at dc830a57: 106,243 tensors and 105,078 block scales in 566,654,500,960 bytes.
    assert_eq!((tensors.len(), tensors.iter().filter(|(name, ..)| name.ends_with("_scale_inv")).count()), (211_321, 105_078));
    assert_eq!(bytes("F8_E4M3") + 2 * bytes("BF16") + 4 * bytes("F32"), 566_654_500_960);
    let shape = |name: &str| tensors.iter().find(|(n, ..)| n == name).map(|(_, dtype, shape)| (*dtype, shape.clone())).unwrap();
    // The last block of kv_a's 576 rows has 64.
    assert_eq!(shape("model.layers.7.attention.kv_a_proj_with_mqa.weight"), ("F8_E4M3", vec![576, 4096]));
    assert_eq!(shape("model.layers.7.attention.kv_a_proj_with_mqa.weight_scale_inv"), ("F32", vec![5, 32]));
    assert_eq!(shape("model.layers.0.attention.f_proj.weight_scale_inv"), ("F32", vec![64, 32]));
}

/// Generate `PROGRAMS.json` covering every Ling-3.3 dense FITQ (`fq0p5` to `fq6` and `plain8`, 64-row max INT8 decode,
/// `q+k` & `gate+up` stacks) and BF16 GEMM shape on 1 and 2 cards.
pub fn dense_programs_of(cfg: &Ling33Config, include_a8_decode: bool) -> Value {
    use cuteafd_ffi::dense_trellis::{
        fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes, fitq_a8_scratch_bytes,
        FITQ_A8_DECODE_MAX_ROWS,
    };
    use cuteafd_loader_placement::{formats::trellis_core::CoreSplit, placement::AttentionPlacement};
    const DECODE: usize = FITQ_A8_DECODE_MAX_ROWS;

    let (mut encoded, mut exact, mut stacks) =
        (BTreeMap::<(usize, usize, usize), bool>::new(), BTreeSet::new(), BTreeSet::new());
    for (name, tensor) in catalog::expected(cfg) {
        let [n, k] = tensor.shape[..] else { continue };
        if name == catalog::HEAD {
            encoded.entry((k, n, 1)).or_insert(true);
            continue;
        }
        let Role::Layer { operand, .. } = tensor.role else { continue };
        for gpus in [1, 2] {
            match (
                operand,
                catalog::core_split(
                    name.strip_suffix(".weight").unwrap_or(&name),
                    AttentionPlacement::Layers,
                ),
            ) {
                (_, Some(CoreSplit::Whole)) => {
                    encoded.insert((k, n, 1), false);
                    exact.insert((k, n));
                }
                (_, Some(CoreSplit::Output)) => {
                    encoded.insert((k, n / gpus, 1), false);
                    exact.insert((k, n / gpus));
                    if matches!(operand, Operand::Q | Operand::Gate) {
                        stacks.insert((k, vec![n / gpus, n / gpus]));
                    }
                }
                (_, Some(CoreSplit::Input)) => {
                    encoded.insert((k / gpus, n, gpus), false);
                    exact.insert((k / gpus, n));
                }
                (Operand::F | Operand::G | Operand::B, None) => {
                    exact.insert((k, n / gpus));
                }
                (Operand::KvA | Operand::HeadGate | Operand::IndexQ, None) => {
                    exact.insert((k, n));
                }
                (Operand::IndexK, None) => {
                    exact.insert((k, n + cfg.index_heads + cfg.index_head_dim));
                }
                _ => {}
            }
        }
    }

    let mut programs = BTreeMap::<String, Value>::new();
    let mut add = |name: &str, rows: usize, pointers: &[String], scalars: usize, scratch: Value, geometry: Value| {
        programs.insert(
            name.to_owned(),
            json!({
                "name": name,
                "capacity_rows": rows,
                "geometry": geometry,
                "pointers": pointers.iter().map(|n| json!({"name": n})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars],
                "scratch_bytes_at_capacity": scratch,
            }),
        );
        if ["_a8_decode", "_stack"].iter().any(|end| name.ends_with(end))
            || name.starts_with("draft_bf16")
            || name.contains("trellis_output")
        {
            let mut live = programs[name].clone();
            live["name"] = json!(format!("{name}{}", programs::LIVE));
            live["pointers"].as_array_mut().unwrap().push(json!({"name": "live_rows_ptr"}));
            live["geometry"]["live_rows"] = json!(true);
            programs.insert(live["name"].as_str().unwrap().to_owned(), live);
        }
    };
    let list = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();

    for (k, n) in exact {
        add(
            &format!("draft_bf16_k{k}_n{n}"),
            4096,
            &list(&["x", "w", "out"]),
            1,
            json!({}),
            json!({
                "width": k,
                "outputs": n,
                "output_dtype": "torch.bfloat16",
                "reduction": "ordered_k16",
                "tiles_by_rows": [[16, 1, 4, 16, 64, 6]],
            }),
        );
    }

    let dense = |name: &str| format!("dense_trellis_k6_{name}");
    let (mut policies, mut stack_records) = (Vec::new(), Vec::new());
    for (code, marker) in FITQ2_CODE_LADDER.into_iter().chain([("plain8", 8)]) {
        let (book, bits) = (Exl3Codebook::FitqF32.native_name(marker), core_width(marker));
        let suffix = match code {
            "fq6" => String::new(),
            "plain8" => "_k8".into(),
            code => format!("_{code}"),
        };
        let int8 = |k: usize, n: usize, rows: usize| {
            json!({
                "input_features": k,
                "output_features": n,
                "codebook": book,
                "max_rows": rows,
                "exact_row_cap": rows,
                "activation_precision": "int8_k128",
            })
        };
        let with = |mut geometry: Value, more: Value| {
            geometry.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            geometry
        };
        let core = |side: usize| {
            json!({
                "abi_version": 1,
                "fitq_abi": 1,
                "bits": bits,
                "sharded_side": side,
                "rotation_count": 1,
                "input_dtype": "bf16",
            })
        };
        for (&(k, n, side), &head) in &encoded {
            let dtype = if head { "f32" } else { "bf16" };
            let native = format!("trellis_ling33_k{k}_n{n}_s{side}_{book}{suffix}");
            let input = format!("trellis_input_k{k}_bf16_fitq2");
            let output = format!("trellis_output_n{n}_{dtype}");
            let splits = k.div_ceil(1024);
            let geometry = json!({
                "abi_version": 1,
                "input_features": k,
                "output_features": n,
                "bits": bits,
                "codebook": book,
                "max_rows": 4096,
                "sharded_side": side,
                "split_k_blocks": 8,
                "splits": splits,
                "input_dtype": "bf16",
                "ctas_per_sm": 4,
                "fitq_abi": 1,
                "rotation_count": 1,
            });
            add(
                &dense(&input),
                4096,
                &list(&["input", "suh", "rotated", "input_block_scales"]),
                2,
                json!({}),
                json!({
                    "features": k,
                    "input_dtype": "bf16",
                    "output_dtype": "bf16",
                    "k_order": "fitq2",
                    "max_rows": 4096,
                }),
            );
            add(
                &dense(&output),
                4096,
                &list(&["input", "svh", "output"]),
                2,
                json!({}),
                json!({"features": n, "output_dtype": dtype, "max_rows": 4096}),
            );
            add(
                &dense(&native),
                4096,
                &list(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                3,
                json!({"partial": 4096 * splits * n * 4}),
                geometry,
            );
            let mut policy = json!({
                "shape": format!("ling33_k{k}_n{n}_s{side}"),
                "input_features": k,
                "output_features": n,
                "sharded_side": side,
                "codebook": book,
                "bits": bits,
                "native_program": native,
                "native_input": input,
                "output_program": output,
            });
            if !head {
                let prefill = format!("{native}_a8");
                add(
                    &dense(&prefill),
                    4096,
                    &list(&["x", "suh", "payload", "scratch", "output"]),
                    2,
                    json!({"scratch": fitq_a8_scratch_bytes(4096, k).unwrap()}),
                    with(with(int8(k, n, 4096), core(side)), json!({"fused_h128_ingress": true})),
                );
                policy["a8_program"] = json!(prefill);
                if include_a8_decode {
                    let step = format!("trellis_input_k{k}_n{n}_{book}_a8_decode");
                    let decode = format!("{native}_a8_decode");
                    add(
                        &dense(&step),
                        DECODE,
                        &list(&["x", "suh", "scratch"]),
                        2,
                        json!({"scratch": fitq_a8_decode_scratch_bytes(DECODE, k, n).unwrap()}),
                        int8(k, n, DECODE),
                    );
                    add(
                        &dense(&decode),
                        DECODE,
                        &list(&["payload", "scratch", "output"]),
                        2,
                        json!({"scratch": fitq_a8_decode_core_scratch_bytes(DECODE, k, n, true).unwrap()}),
                        with(with(int8(k, n, DECODE), core(side)), json!({"prequant_input": true, "counter_owner": true})),
                    );
                    policy["a8_decode_input"] = json!(step);
                    policy["a8_decode_program"] = json!(decode);
                }
            }
            policies.push(policy);
        }
        if include_a8_decode {
            for (k, widths) in &stacks {
                let total_out: usize = widths.iter().sum();
                let count = widths.len();
                let tag = format!("k{k}_w{count}x{}", widths[0]);
                let step = format!("trellis_input_ling33_{tag}_{book}_a8_decode");
                let core_name = format!("trellis_ling33_{tag}_{book}_a8_decode");
                let output = format!("trellis_output_ling33_{tag}");
                let scratch = json!({"scratch": fitq_a8_decode_scratch_bytes(DECODE, *k, total_out).unwrap()});
                let mut core_ptrs: Vec<String> = (0..count).map(|i| format!("payload_{i}")).collect();
                core_ptrs.extend(["scratch".into(), "output".into()]);
                let mut out_ptrs = vec!["input".into()];
                out_ptrs.extend((0..count).map(|i| format!("svh_{i}")));
                out_ptrs.push("output".into());
                add(&dense(&step), DECODE, &list(&["x", "suh", "scratch"]), 2, scratch.clone(), int8(*k, total_out, DECODE));
                add(
                    &dense(&core_name),
                    DECODE,
                    &core_ptrs,
                    2,
                    scratch,
                    with(
                        with(int8(*k, total_out, DECODE), core(1)),
                        json!({"prequant_input": true, "counter_owner": true, "output_widths": widths}),
                    ),
                );
                add(
                    &dense(&output),
                    DECODE,
                    &out_ptrs,
                    2,
                    json!({}),
                    json!({
                        "features": total_out,
                        "widths": widths,
                        "output_dtype": "bf16",
                        "max_rows": DECODE,
                        "exact_row_cap": DECODE,
                    }),
                );
                stack_records.push(json!({
                    "stack": format!("ling33_{tag}"),
                    "input_features": k,
                    "output_widths": widths,
                    "bits": bits,
                    "codebook": book,
                    "input_program": step,
                    "input_owner": total_out,
                    "core_program": core_name,
                    "output_program": output,
                }));
            }
        }
    }

    json!({
        "families": {
            "dense_trellis_k6": {
                "abi_version": 1,
                "fitq_abi": 1,
                "row_policies": policies,
                "a8_decode_stacks": stack_records,
            }
        },
        "programs": programs.into_values().collect::<Vec<_>>(),
    })
}

/// Write both `ling33_unclamped` and `ling33_clamp10` routed FITQ 2.0 slot packages beside `PROGRAMS.json`.
pub fn write_routed_packages(
    dir: &Path,
    routed_programs: SlotPrograms,
    cards: &[usize],
    sparks: &[usize],
    include_a8_decode: bool,
) -> PathBuf {
    let programs_path = dir.join("PROGRAMS.json");
    if !programs_path.is_file() {
        std::fs::write(&programs_path, b"{\"programs\":[]}").unwrap();
    }
    let policies: Vec<cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms> = if include_a8_decode {
        vec![
            routed::PROGRAMS,
            cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
                prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8,
                decode: cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
                c6_decode: false,
            },
        ]
    } else {
        vec![cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
            prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8,
            decode: cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
            c6_decode: false,
        }]
    };

    for class in ActivationClass::ALL {
        let geom = class.geometry();
        let pkg_name = routed::package_name(class, routed_programs);
        let layouts: Vec<(String, usize, usize, bool)> = cards
            .iter()
            .map(|&c| (format!("rtx-tp{c}"), 1, c, false))
            .chain(sparks.iter().flat_map(|&world| {
                let (ep, tp) = routed::ep_tp(world).unwrap();
                (0..world).map(move |rank| (format!("tp{world}-rank{rank}"), ep, tp, true))
            }))
            .collect();

        for (layout_name, ep_groups, routed_tp, spark) in layouts {
            let layout_dir = dir.join("exl3").join(&pkg_name).join(layout_name);
            let local_width = geom.intermediate as usize / routed_tp;
            let local_experts =
                cuteafd_core::tp_units::fitq_ep_compiled_experts(geom.experts as usize, ep_groups)
                    .unwrap();
            write_routed_layout_manifests(
                &layout_dir,
                class,
                routed_programs,
                spark,
                local_width,
                local_experts,
                &policies,
            );
        }
    }
    programs_path
}

/// Write Spark routed slot manifests using explicit `(world, local_width, compiled_experts)` specs
/// independent of Rust's `routed::ep_tp` / `fitq_ep_compiled_experts` helpers.
fn write_routed_spark_manifests_independent(
    dir: &Path,
    routed_programs: SlotPrograms,
    spark_specs: &[(usize, usize, usize)],
    include_a8_decode: bool,
) {
    let policies: Vec<cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms> = if include_a8_decode {
        vec![
            routed::PROGRAMS,
            cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
                prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8,
                decode: cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
                c6_decode: false,
            },
        ]
    } else {
        vec![cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
            prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8,
            decode: cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
            c6_decode: false,
        }]
    };
    for class in ActivationClass::ALL {
        let pkg_name = routed::package_name(class, routed_programs);
        for &(world, local_width, local_experts) in spark_specs {
            for rank in 0..world {
                let layout_dir = dir
                    .join("exl3")
                    .join(&pkg_name)
                    .join(format!("tp{world}-rank{rank}"));
                write_routed_layout_manifests(
                    &layout_dir,
                    class,
                    routed_programs,
                    true,
                    local_width,
                    local_experts,
                    &policies,
                );
            }
        }
    }
}

fn write_routed_layout_manifests(
    layout_dir: &Path,
    class: ActivationClass,
    routed_programs: SlotPrograms,
    spark: bool,
    local_width: usize,
    local_experts: usize,
    policies: &[cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms],
) {
    let geom = class.geometry();
    let activation = match class {
        ActivationClass::Unclamped => "silu",
        ActivationClass::Clamp10 => "silu_post_clamp",
    };
    let swiglu_limit = match class {
        ActivationClass::Unclamped => Value::Null,
        ActivationClass::Clamp10 => json!(10.0),
    };
    for policy in policies {
        for capacity in policy.capacities(Exl3RowPolicy::Nearest, 4096).unwrap() {
            let kernel = policy.slot_kernel(capacity);
            let prefill = capacity > 128;
            let a8 = kernel.a8();
            let mut manifest = offline_capacity_manifest(
                geom,
                spark,
                local_width,
                local_experts,
                capacity,
                prefill && a8,
            );
            let program_class = routed_programs.class;
            for (k, v) in json!({
                "intermediate": local_width,
                "experts": local_experts,
                "top_k": geom.topk,
                "activation": activation,
                "swiglu_limit": swiglu_limit,
                "compute": [12, u8::from(spark)],
                "sms": if spark { 48 } else { 188 },
                "output_dtype": if spark { "bf16" } else { "fp32" },
                "codebook": "fitq",
                "fitq_abi": 1,
                "fitq2_routed_layout": "option_c_input_major",
                "bits": routed_programs.class.menu(),
                "decode_capacity": !prefill,
                "direct": false,
                "activations": if a8 { "a8" } else { "a16" },
                "native_info_version": cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
                "fitq2_slots": {
                    "abi_version": 1,
                    "slot_count": 4,
                    "slot_class": program_class.name(),
                    "menu": kernel.menu(program_class),
                    "fitq_code_menu": kernel.menu_mask(program_class),
                    "tile_order": "input_major",
                    "path": kernel.path(),
                    "kernel": kernel.kernel(),
                },
            })
            .as_object()
            .unwrap()
            {
                if k == "fitq2_slots" {
                    let mut obj = v.clone();
                    if obj["kernel"].is_null() {
                        obj.as_object_mut().unwrap().remove("kernel");
                    }
                    manifest[k] = obj;
                } else {
                    manifest[k] = v.clone();
                }
            }
            if prefill && a8 {
                manifest["fitq_ws_a8"] = json!({"shared_fc1_rotation": spark});
            } else if !prefill && a8 {
                manifest["a8_decode"] = json!(true);
            }
            let export_dir = layout_dir.join(policy.export(capacity));
            std::fs::create_dir_all(&export_dir).unwrap();
            std::fs::write(
                export_dir.join("v41_exl3.json"),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
            // The plan reads the size of a card's program library; a test that runs programs installs its own.
            let library = export_dir.join("libcuteafd_exl3.so");
            if !spark && !library.exists() {
                std::fs::File::create(&library).unwrap().set_len(if prefill { 3 << 20 } else { 400 << 10 }).unwrap();
            }
        }
    }
}

/// Install a complete `PROGRAMS.json` (all step programs + all dense programs) and both routed packages
/// into `dir`, returning the path to `PROGRAMS.json`.
pub fn install(
    dir: &Path,
    cfg: &Ling33Config,
    routed_programs: SlotPrograms,
    sparks: &[usize],
    include_a8_decode: bool,
    scratch: impl Fn(&str) -> usize,
) -> PathBuf {
    let path = write_routed_packages(dir, routed_programs, &[1, 2], sparks, include_a8_decode);
    write_programs(&path, cfg, include_a8_decode, Vec::new(), scratch);
    path
}

/// `PROGRAMS.json` with the dense FITQ and BF16 programs, those of a step, and `more`.
fn write_programs(path: &Path, cfg: &Ling33Config, include_a8_decode: bool, more: Vec<Value>, scratch: impl Fn(&str) -> usize) {
    let mut all = dense_programs_of(cfg, include_a8_decode);
    all["programs"].as_array_mut().unwrap().extend(more);
    let list = all["programs"].as_array_mut().unwrap();
    let mut names = BTreeSet::new();
    for kv in [
        MlaKvLayout::Fp8,
        MlaKvLayout::Bf16,
        MlaKvLayout::I8,
        MlaKvLayout::I8RopeI8,
        MlaKvLayout::I4,
        MlaKvLayout::I4RopeI8,
        MlaKvLayout::I4m,
        MlaKvLayout::I4mRopeI8,
    ] {
        let decode_caps: &[usize] = if kv.is_bms() { &[64] } else { &[64, 128] };
        for kda_state in [KdaState::F32, KdaState::Bf16] {
            for gpus in [1, 2] {
                for &decode_rows in decode_caps {
                    for program in programs::manifest(cfg, kv, kda_state, gpus, decode_rows, &scratch)
                        ["programs"]
                        .as_array()
                        .unwrap()
                    {
                        if names.insert(program["name"].to_string()) {
                            list.push(program.clone());
                        }
                    }
                }
            }
        }
    }
    std::fs::write(path, serde_json::to_vec(&all).unwrap()).unwrap();
}

/// `N`, `K` and output type of the dense FP8 programs, as `fp8_shapes` of `live_programs/ling33.py` lists them.
pub const FP8_SHAPES: [(usize, usize, bool); 15] = [
    (1536, 4096, false), (576, 4096, false), (12288, 1536, false), (4096, 8192, false), (8192, 4096, false),
    (10240, 4096, false), (4096, 10240, false), (1280, 4096, false), (4096, 1280, false), (4096, 4096, false),
    (4096, 4096, true), (5120, 4096, false), (4096, 5120, true), (640, 4096, false), (4096, 640, true),
];

/// The 75 dense FP8 programs of an export for the official checkpoint.
pub fn fp8_programs() -> Vec<Value> { fp8_programs_of(&FP8_SHAPES) }

/// As [`fp8_programs`], for matrices of `shapes`.
pub fn fp8_programs_of(shapes: &[(usize, usize, bool)]) -> Vec<Value> {
    let mut out = Vec::new();
    for &(n, k, f32_output) in shapes {
        let (tag, dtype) = if f32_output { ("_f32", "torch.float32") } else { ("", "torch.bfloat16") };
        for (rows, suffix) in [(64, ""), (64, "_live"), (128, ""), (128, "_live"), (4096, "_static")] {
            let mut geometry = json!({"input_features": k, "output_features": n, "output_dtype": dtype, "max_rows": rows,
                "scale_block": 128, "storage": "row_major_e4m3"});
            if suffix == "_static" {
                geometry["reduction"] = json!("canonical_fp8_static_w8a16");
                geometry["exact_row_cap"] = json!(4096);
                geometry["decode_route_thresholds"] = json!([]);
            } else {
                geometry["reduction"] = json!(format!("canonical_fp8_gemv{rows}_w8a16"));
                geometry["decode_rows"] = json!(rows);
            }
            let mut pointers = vec!["x", "weight", "scales", "out", "scratch"];
            if suffix == "_live" {
                pointers.push(cuteafd_ffi::LIVE_ROWS_POINTER);
                geometry["live_rows"] = json!(true);
            }
            out.push(json!({"name": format!("native_attention_n{n}_k{k}_m{rows}{tag}{suffix}"), "family": "native_attention",
                "capacity_rows": rows, "geometry": geometry, "scalars": [{"name": "rows", "type": "int32"}],
                "pointers": pointers.into_iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
                "scratch_bytes_at_capacity": {"scratch": 256}}));
        }
    }
    out
}

/// Scratch of the SM120 programs of `fp8-ling33` and `fp8-ling33_post10` (the same in both), as codex's export of #1393
/// recorded it: `(rows, whole experts, halves)`.
const FP8_CARD_SCRATCH: [(u64, u64, u64); 4] = [
    (64, 8_137_728, 6_171_648),
    (128, 16_268_288, 12_336_128),
    (2752, 869_849_088, 659_478_528),
    (4096, 1_040_591_872, 788_933_632),
];

/// The two FP8 expert packages beside `programs`, with what the planner reads of them.
pub fn write_fp8_packages(programs: &Path) {
    for class in ActivationClass::ALL {
        let dir = programs.join("fp8").join(format!("fp8-{}", class.fp8_family()));
        std::fs::create_dir_all(&dir).unwrap();
        let (activation, limit) = match class {
            ActivationClass::Unclamped => ("silu_fp32_once", 0.0),
            ActivationClass::Clamp10 => ("silu_post_clamp_fp32_product", 10.0),
        };
        let layout = |scratch: fn(&(u64, u64, u64)) -> u64| {
            json!({"abi_version": cuteafd_ffi::fp8_moe::FP8_MOE_ABI, "weights": "fp8", "projection": "bf16",
                "activation": activation, "swiglu_limit": limit, "swiglu_alpha": 1.0, "swiglu_beta": 0.0,
                "capacities": FP8_CARD_SCRATCH.iter().map(|row| json!({"capacity": row.0, "scratch_bytes": scratch(row)})).collect::<Vec<_>>()})
        };
        let manifest = json!({"layouts": {"tp1": layout(|row| row.1), "tp2": layout(|row| row.2)}});
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    }
}

/// The official checkpoint as headers over a hole in `dir`, and a build that runs it. Gives its `PROGRAMS.json`.
pub fn write_official_planner_inputs(dir: &Path) -> PathBuf {
    write_official_snapshot(dir);
    write_official_programs(dir)
}

/// A build that runs the official checkpoint, in `dir/programs`. Gives its `PROGRAMS.json`.
pub fn write_official_programs(dir: &Path) -> PathBuf {
    let programs = dir.join("programs");
    std::fs::create_dir_all(&programs).unwrap();
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    let path = programs.join("PROGRAMS.json");
    write_programs(&path, &cfg, true, fp8_programs(), exported_scratch);
    write_fp8_packages(&programs);
    path
}

/// Default test scratch matching T2's measured SM120 receipt ceilings.
pub fn exported_scratch(name: &str) -> usize {
    if name.starts_with("ling33_kda_core_m4096") || name.starts_with("ling332_kda_core_m4096") {
        813_693_952
    } else if name == "ling33_index_topk_prefill_m4096" {
        591_561_728
    } else if name.starts_with("ling33_sparse_mla_decode_") && name.contains("_m128") {
        277_905_408
    } else if name.starts_with("ling33_sparse_mla_decode_") && name.contains("_m64") {
        138_952_704
    } else {
        1 << 20
    }
}

/// Write a complete stock Ling-3.3 FITQ 2.0 package and matching `PROGRAMS.json` + routed packages into `dir`.
pub fn write_planner_inputs(
    dir: &Path,
    dense_code: fn(&str) -> &'static str,
    expert_code: fn(usize) -> &'static str,
) -> PathBuf {
    write_stock_package(dir, dense_code, expert_code, |_| {});
    let programs_dir = dir.join("programs");
    std::fs::create_dir_all(&programs_dir).unwrap();
    let view = CheckpointView::select(dir, CoreView::Original).unwrap();
    let catalog = catalog::Catalog::open(&view).unwrap();
    install(
        &programs_dir,
        &catalog.cfg,
        catalog.routed_programs(&view).unwrap(),
        &[1, 2, 4],
        true,
        exported_scratch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ling33::{
        admission,
        cache::{
            host_cache_geometry, index_page_for_kv_page, index_pages, owned_mla_layers,
            pool_index_pages, CacheLayout, KdaState, MarkLayout, MlaOwners, StateLayout, CSA_REPLAY_ROW_BYTES,
            CSA_TAIL_BYTES, INDEX_PAGE_BYTES, INDEX_TOKENS_PER_PAGE,
        },
        catalog::{Catalog, Role, Stored},
        dense::{DenseCard, DenseCore, DensePrecision},
        launch::{Launch, LaunchRequest},
        programs::{Purpose, StepPrograms, Twins},
        routed_fp8,
        routed::{ep_tp, spark_rank_partition, ActivationClass, RoutedBank, RoutedRequest},
        step::StepShape,
        Ling33Attention,
    };
    use cuteafd_core::{DType, FfnActivation, MlaKvLayout};
    use cuteafd_loader_io::formats::fitq2::Bf16Rows;
    use cuteafd_loader_placement::formats::fitq2::verify_fitq2_ep_expert_block;
    use cuteafd_loader_placement::plan::fitq_decode;
    use cuteafd_loader_placement::plan::fitq_prefill::{self, Policy};
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions,
        testing::SimulatedHost,
        ExpertPlacement, Family, MediaMode, PlanOptions,
    };
    use std::sync::Arc;

    fn fnv1a_128(bytes: &[u8]) -> u128 {
        let mut hash: u128 = 0x6c62272e07bb014262b821756295c58d;
        for &b in bytes {
            hash ^= u128::from(b);
            hash = hash.wrapping_mul(0x0000000001000000000000000000013b);
        }
        hash
    }

    fn is_representative_official_tensor(name: &str) -> bool {
        !name.ends_with("_scale_inv")
            && ((!name.starts_with("model.layers.")
                && (!name.starts_with("model.visual.blocks.")
                    || name.starts_with("model.visual.blocks.0.")))
                || ((name.starts_with("model.layers.0.")
                    || name.starts_with("model.layers.4.")
                    || name.starts_with("model.layers.7.")
                    || name.starts_with("model.layers.64."))
                    && (!name.contains(".mlp.experts.") || name.contains(".mlp.experts.0."))))
    }

    /// The tensors of the original checkpoint, where a routed expert has `gate_proj`, `up_proj` and `down_proj`.
    fn official(cfg: &Ling33Config) -> BTreeMap<String, catalog::Expected> {
        let mut out = BTreeMap::new();
        for (name, tensor) in catalog::expected(cfg) {
            let Role::Expert { operand, .. } = tensor.role else {
                out.insert(name, tensor);
                continue;
            };
            let expert = name.rsplit_once('.').unwrap().0;
            let (leaves, rows): (&[&str], _) = match operand {
                Operand::GateUp => (&["gate_proj", "up_proj"], tensor.shape[0] / 2),
                _ => (&["down_proj"], tensor.shape[0]),
            };
            for leaf in leaves {
                out.insert(format!("{expert}.{leaf}.weight"), catalog::Expected { shape: vec![rows, tensor.shape[1]], ..tensor });
            }
        }
        out
    }

    /// Names, kinds, shapes, rotations and shared signs of a package that FITQ has written, against the catalog and the
    /// package that all other tests load. The package's own bytes are 152 GB, so this is a cut of its manifest.
    #[test]
    fn a_package_that_fitq_wrote_has_the_records_of_the_catalog_and_of_the_test_package() {
        let real: Value = serde_json::from_str(include_str!("fitq-records.json")).unwrap();
        let cfg = Ling33Config::from_hf(&fitq2_config()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        write_stock_package(dir.path(), full_dense_ladder_code, expert_code_2bpw, |_| {});
        let written: Value = serde_json::from_slice(&std::fs::read(dir.path().join(MANIFEST)).unwrap()).unwrap();

        let cut = |name: &str| match name.strip_prefix(catalog::LAYERS).and_then(|rest| rest.split_once('.')) {
            Some((layer, rest)) => {
                let expert = rest.strip_prefix("mlp.experts.").and_then(|rest| rest.split_once('.'));
                ["0", "4", "7", "64"].contains(&layer) && expert.is_none_or(|(expert, _)| ["0", "511"].contains(&expert))
            }
            None => !name.starts_with("model.visual.blocks.") || name.starts_with("model.visual.blocks.0."),
        };
        let expected = catalog::expected(&cfg).into_iter().filter(|(name, _)| cut(name)).map(|(name, tensor)| (name, tensor.shape));
        let records = real["records"].as_array().unwrap();
        let shapes = records.iter().map(|record| (record[0].as_str().unwrap().to_owned(), serde_json::from_value(record[3].clone()).unwrap()));
        assert_eq!(shapes.collect::<BTreeMap<String, Vec<usize>>>(), expected.collect());

        for record in records {
            let (name, ours) = (record[0].as_str().unwrap(), &written["tensors"][record[0].as_str().unwrap()]);
            let rotation = |side: &str| ours.get(side).cloned().unwrap_or(json!(1));
            assert_eq!(
                (&ours["kind"], &ours["shape"], json!([rotation("rot_in"), rotation("rot_out")]), &ours["sign_in"]),
                (&record[1], &record[3], record[4].clone(), &record[5]),
                "{name}"
            );
            if record[1] == "exact" {
                assert_eq!(ours["dtype"], record[2], "{name}");
            }
        }
        for signs in real["signs"].as_array().unwrap() {
            let ours = &written["tensors"][signs[0].as_str().unwrap()];
            assert_eq!((&ours["n"], &ours["block"]), (&signs[1], &signs[2]), "{signs}");
        }

        // The codes of each layer's experts, from 0.75 to 3 bits: one class of programs decodes them all.
        let ladder = BTreeMap::from(FITQ2_CODE_LADDER);
        let layers: BTreeMap<String, BTreeSet<usize>> = real["expert_codes"].as_array().unwrap().iter().zip(4..)
            .map(|(codes, layer)| (layer.to_string(), codes.as_str().unwrap().split(' ').map(|name| ladder[name]).collect()))
            .collect();
        assert_eq!(layers.len(), 68);
        let programs = cuteafd_loader_placement::formats::fitq2::fitq2_routed_programs_of(&layers, true).unwrap();
        assert_eq!(routed::package_name(ActivationClass::Clamp10, programs), "exl3-ling33_clamp10-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq");
        for (layer, codes) in &layers {
            cuteafd_loader_placement::formats::fitq2::slot_layer_tiers(programs, codes).unwrap_or_else(|error| panic!("layer {layer}: {error:#}"));
        }
    }

    /// Checked-in 128-bit FNV-1a digest over all 114 representative non-scale `(name|dtype|shape)` entries
    /// from `inclusionAI/Ling-3.3-flash` (`dc830a57e4d00d675978946b7a48f33115a6af6c`): envelope, L0 dense KDA,
    /// L4 MoE KDA (+ expert 0), L7 Sparse CSA-MLA (+ expert 0), L64 clamp10 MoE KDA (+ expert 0), and vision.
    /// Always runs offline without any mount dependency (#45838).
    const OFFICIAL_REPRESENTATIVE_HEADER_DIGEST: u128 = 0xefafab4213783ca7da75c7cc80a99380_u128;

    #[test]
    fn official_header_digest_names_shapes_dtypes_per_layer_kind() {
        let cfg = Ling33Config::from_hf(&official_config()).unwrap();
        // Their `gate` and `up` in one record each, as FITQ writes the experts.
        assert_eq!(catalog::expected(&cfg).len(), 106_243 - 68 * 512);
        let expected = official(&cfg);
        assert_eq!(expected.len(), 106_243);
        let mut lines = Vec::new();
        for (name, spec) in &expected {
            if !is_representative_official_tensor(name) {
                continue;
            }
            let official_dtype = match spec.role {
                Role::Layer { layer, operand } => match (cfg.attention[layer], operand, spec.forms) {
                    (_, _, catalog::Forms::F32) => "F32",
                    (_, _, catalog::Forms::Core) => "F8_E4M3",
                    (crate::families::ling33::Ling33Attention::Kda, Operand::F | Operand::G, _) => "F8_E4M3",
                    (crate::families::ling33::Ling33Attention::SparseMla, Operand::KvA, _) => "F8_E4M3",
                    _ => "BF16",
                },
                Role::Expert { .. } => "F8_E4M3",
                Role::Embedding | Role::FinalNorm | Role::Head | Role::Vision => "BF16",
            };
            lines.push(format!("{name}|{official_dtype}|{:?}", spec.shape));
        }
        assert_eq!(lines.len(), 114);
        let digest = fnv1a_128(lines.join("\n").as_bytes());
        assert_eq!(
            digest, OFFICIAL_REPRESENTATIVE_HEADER_DIGEST,
            "the catalog's representative (name, dtype, shape) digest drifted from official Ling-3.3-flash"
        );
    }

    #[test]
    fn real_mounted_ling33_headers_and_config_if_present() {
        let snapshot = Path::new(
            "/mnt/sparknest/hf-home/hub/models--inclusionAI--Ling-3.3-flash/snapshots/dc830a57e4d00d675978946b7a48f33115a6af6c",
        );
        let cfg_path = snapshot.join("config.json");
        let idx_path = snapshot.join("model.safetensors.index.json");
        if !cfg_path.is_file() || !idx_path.is_file() {
            return;
        }
        let cfg_val: Value = serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();
        let cfg = Ling33Config::from_hf(&cfg_val).unwrap();
        assert_eq!(cfg.layers, 72);
        assert_eq!(cfg.kda_layers().len(), 63);
        assert_eq!(cfg.mla_layers(), vec![7, 15, 23, 31, 39, 47, 55, 63, 71]);
        assert_eq!(cfg.routed_layers().len(), 68);
        let idx: Value = serde_json::from_slice(&std::fs::read(&idx_path).unwrap()).unwrap();
        let weight_map = idx["weight_map"].as_object().unwrap();
        let actual: BTreeSet<String> = weight_map
            .keys()
            .filter(|name| !name.ends_with("_scale_inv"))
            .cloned()
            .collect();
        let expected: BTreeSet<String> = official(&cfg).into_keys().collect();
        assert_eq!(actual.len(), 106_243);
        assert_eq!(actual, expected, "mounted Ling-3.3-flash tensor inventory must match the catalog 1:1");

        // Also read real safetensors JSON headers for the 114 representative tensors and verify exact digest.
        let selected: Vec<&String> = actual.iter().filter(|n| is_representative_official_tensor(n)).collect();
        assert_eq!(selected.len(), 114);
        let mut headers: BTreeMap<String, Value> = BTreeMap::new();
        for name in &selected {
            let shard = weight_map[name.as_str()].as_str().unwrap().to_owned();
            if !headers.contains_key(&shard) {
                let mut f = std::fs::File::open(snapshot.join(&shard)).unwrap();
                let mut len_buf = [0u8; 8];
                std::io::Read::read_exact(&mut f, &mut len_buf).unwrap();
                let header_len = u64::from_le_bytes(len_buf) as usize;
                let mut raw = vec![0u8; header_len];
                std::io::Read::read_exact(&mut f, &mut raw).unwrap();
                headers.insert(shard, serde_json::from_slice(&raw).unwrap());
            }
        }
        let disk_lines: Vec<String> = selected
            .iter()
            .map(|name| {
                let shard = weight_map[name.as_str()].as_str().unwrap();
                let meta = &headers[shard][name.as_str()];
                let dt = meta["dtype"].as_str().unwrap();
                let shape: Vec<usize> = meta["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                format!("{name}|{dt}|{shape:?}")
            })
            .collect();
        assert_eq!(
            fnv1a_128(disk_lines.join("\n").as_bytes()),
            OFFICIAL_REPRESENTATIVE_HEADER_DIGEST,
            "on-disk safetensors header digest must match checked-in official digest"
        );
    }

    #[test]
    fn stock_fitq2_catalog_full_dense_ladder_decoded_kva_and_111_vision() {
        let dir = tempfile::tempdir().unwrap();
        let programs_path = write_planner_inputs(dir.path(), full_dense_ladder_code, expert_code_4bpw);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        let manifest = view.fitq2().unwrap();

        // Embedding is model.word_embeddings.weight (int8row); lm_head is Decoded plain8 rot_in=128 rot_out=1.
        assert_eq!(catalog.get(catalog::EMBEDDING).unwrap().stored, Stored::Int8Row);
        assert_eq!(
            catalog.get(catalog::HEAD).unwrap().stored,
            Stored::Decoded { code: 8, rot_in: 128, rot_out: 1 }
        );

        // All 9 kv_a matrices stay Stored::Decoded (NOT Stored::Exact), exposing Bf16 on device.
        let mut total_kva_device = 0usize;
        for layer in catalog.cfg.mla_layers() {
            let name = catalog::layer_tensor(&catalog.cfg, layer, Operand::KvA);
            let tensor = catalog.get(&name).unwrap();
            assert_eq!(
                tensor.stored,
                Stored::Decoded { code: 8, rot_in: 128, rot_out: 64 },
                "{name}"
            );
            assert_eq!(tensor.stored.device_dtype(), Some(DType::Bf16));
            assert_eq!(tensor.shape, vec![576, 4096]);
            let dev_bytes = tensor.shape.iter().product::<usize>() * 2;
            assert_eq!(dev_bytes, 2 * 576 * 4096);
            total_kva_device += dev_bytes;
        }
        assert_eq!(total_kva_device, 9 * 2 * 576 * 4096);

        // Verify Bf16Rows::host_bytes accounting for kv_a + all 111 stock fq6 vision matrices.
        let kva_names: Vec<String> = catalog
            .cfg
            .mla_layers()
            .into_iter()
            .map(|l| catalog::layer_tensor(&catalog.cfg, l, Operand::KvA))
            .collect();
        let kva0_rec = &manifest.records[&kva_names[0]];
        assert_eq!(
            catalog.decoded_host_bytes(&view, kva_names.iter().map(String::as_str)).unwrap(),
            Bf16Rows::host_bytes(&kva0_rec.kind, [kva0_rec.shape[0], kva0_rec.shape[1]]).unwrap()
        );
        let decoded_vision: Vec<String> = catalog
            .vision()
            .filter(|(name, tensor)| matches!(tensor.stored, Stored::Decoded { .. }) && catalog::is_decoded_vision_matrix(name))
            .map(|(name, _)| name.to_owned())
            .collect();
        assert_eq!(decoded_vision.len(), 111);
        assert_eq!(
            catalog.get("model.visual.blocks.0.mlp.linear_fc2.weight").unwrap().stored,
            Stored::Decoded { code: cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6, rot_in: 16, rot_out: 1 }
        );
        let (vis_weights, _) = catalog::vision_arena_and_scratch(catalog::VISION_MAX_MERGED_ROWS).unwrap();
        assert_eq!(vis_weights.bytes(), 903_927_880);
        let expected_vision_host = decoded_vision
            .iter()
            .map(|name| {
                let rec = &manifest.records[name];
                Bf16Rows::host_bytes(&rec.kind, [rec.shape[0], rec.shape[1]]).unwrap()
            })
            .max()
            .unwrap();
        assert_eq!(
            catalog.decoded_host_bytes(&view, decoded_vision.iter().map(String::as_str)).unwrap(),
            expected_vision_host
        );

        // Every FITQ 2.0 dense code is in the core catalog.
        let dense_codes_seen: BTreeSet<usize> = catalog
            .tensors
            .values()
            .filter(|t| matches!(t.role, Role::Layer { .. }))
            .filter_map(|t| match t.stored {
                Stored::Fitq { code } => Some(code),
                _ => None,
            })
            .collect();
        assert_eq!(dense_codes_seen, FITQ2_CODE_LADDER.iter().map(|(_, code)| *code).chain([8]).collect());

        // Verify DenseCore arena layout on TP1 and TP2 (f_proj/g_proj output-sharded BF16,
        // conv_w FP32 [3W, 4], indexer.w_ikw BF16 [288, 4096], w_kc_t/w_vc_t, inv_freq, stacks).
        let programs_json: Value = serde_json::from_slice(&std::fs::read(&programs_path).unwrap()).unwrap();
        let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        for gpus in [1usize, 2] {
            let shape = StepShape {
                gpus,
                gpu: 0,
                owners: MlaOwners::ByTurns,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 2,
                context: 32768,
                sequences: 8,
            };
            let core = DenseCore::resolve(&catalog, &view, &programs_json, &shape, precision).unwrap();
            assert_eq!(core.cards.len(), gpus);
            for (gpu, card) in core.cards.iter().enumerate() {
                assert!(card.arena.view("inv_freq").unwrap().bytes() == 32 * 4);
                // Layer 0 (KDA): f_proj & g_proj BF16 output-sharded ([8192/gpus, 4096] * 2); conv_w FP32 [3 * 8192/gpus, 4].
                let f_bytes = card.arena.view("model.layers.0.attention.f_proj.weight").unwrap().bytes();
                let g_bytes = card.arena.view("model.layers.0.attention.g_proj.weight").unwrap().bytes();
                let conv_bytes = card.arena.view("model.layers.0.attention.conv_w").unwrap().bytes();
                assert_eq!(f_bytes, (8192 / gpus) * 4096 * 2);
                assert_eq!(g_bytes, (8192 / gpus) * 4096 * 2);
                assert_eq!(conv_bytes, 3 * (8192 / gpus) * 4 * 4);
                // Individual q/k/v conv weights have no separate region.
                assert!(card.arena.view("model.layers.0.attention.q_conv1d.weight").is_none());
                // Alternating whole MLA ownership on TP2: L7 on GPU 0, L15 on GPU 1.
                let owns_7 = gpu == 0;
                let owns_15 = gpus == 1 || gpu == 1;
                assert_eq!(card.arena.view("model.layers.7.attention.kv_a_proj_with_mqa.weight").is_some(), owns_7);
                assert_eq!(card.arena.view("model.layers.7.attention.indexer.w_ikw").is_some(), owns_7);
                assert_eq!(card.arena.view("model.layers.7.attention.w_kc_t").is_some(), owns_7);
                assert_eq!(card.arena.view("model.layers.7.attention.w_vc_t").is_some(), owns_7);
                assert_eq!(card.arena.view("model.layers.15.attention.indexer.w_ikw").is_some(), owns_15);
                if owns_7 {
                    assert_eq!(card.arena.view("model.layers.7.attention.kv_a_proj_with_mqa.weight").unwrap().bytes(), 2 * 576 * 4096);
                    assert_eq!(card.arena.view("model.layers.7.attention.indexer.w_ikw").unwrap().bytes(), 288 * 4096 * 2);
                    assert!(card.arena.view("model.layers.7.attention.indexer.wk.weight").is_none());
                    assert!(card.arena.view("model.layers.7.attention.w_kc").is_none());
                }
                assert_eq!(card.stacks.len(), 63 + 72);
                for layer in catalog.cfg.kda_layers() {
                    let pair = &card.stacks[&format!("model.layers.{layer}.attention.q_proj")];
                    assert_eq!(pair.input(), 4096);
                    assert_eq!(pair.widths(), &[8192 / gpus; 2]);
                }
                assert!(card.stacks.contains_key("model.layers.0.mlp.gate_proj"));
                assert!(card.stacks.contains_key("model.layers.4.mlp.shared_experts.gate_proj"));
                // Exact mounted host charge includes exact staging lanes + up-to-4 MiB widen/transpose scratch (#45714).
                assert!(
                    card.exact_mount_host_bytes > (4 << 20),
                    "expected exact_mount_host_bytes > 4 MiB on card {gpu}, got {}",
                    card.exact_mount_host_bytes
                );
                assert!(card.unstacked_pairs.is_empty(), "fixture provides all pairs");
            }

            // An older union package can have GLM Flash's exact Q+K stack and a shared live input step,
            // but no live core or output. Keep the individual live projections for that case.
            let card = &core.cards[0];
            let staged = |name: &str| card.staging.iter().find(|s| s.stem == name).unwrap().clone();
            let q = staged("model.layers.0.attention.q_proj");
            let k = staged("model.layers.0.attention.k_proj");
            let shape = StepShape { decode_rows: 128, ..shape };
            let resolve = |pair: &[_], programs: &Value, decode| {
                DenseCard::resolve_staging(pair, programs, &shape, DensePrecision { decode, ..precision }, Twins::Listed).unwrap()
            };
            let pair = [q.clone(), k.clone()];
            let int8 = resolve(&pair, &programs_json, Policy::Int8);
            assert_eq!(int8.joined_bytes, 128 * 2 * (8192 / gpus) * 2);
            let stack = &int8.stacks[&q.stem];
            let live = cuteafd_ffi::dense_trellis::package_a8_stack_live(&programs_json, stack, 64).unwrap().unwrap();
            assert!(live.programs.iter().all(|p| int8.programs.contains(p)));
            let mut old = programs_json.clone();
            old["programs"].as_array_mut().unwrap().retain(|p| p["name"] != live.programs[1] && p["name"] != live.programs[2]);
            let fallback = resolve(&pair, &old, Policy::Int8);
            assert!(fallback.stacks.is_empty() && fallback.joined_bytes == 0);
            assert!(fallback.unstacked_pairs[0].contains("q_proj+k_proj"));
            assert!(fallback.programs.iter().any(|p| p.ends_with("_a8_decode_live")));
            let exact = resolve(&pair, &programs_json, Policy::Exact);
            assert!(exact.stacks.is_empty() && exact.unstacked_pairs.is_empty() && exact.joined_bytes == 0);
            let mut other_signs = k.clone();
            other_signs.sign_in_record.push_str(".other");
            let mut other_code = k.clone();
            other_code.marker = staged("model.layers.1.attention.k_proj").marker;
            assert_ne!(q.marker, other_code.marker);
            for mixed in [vec![q.clone()], vec![q.clone(), other_signs], vec![q, other_code]] {
                let single = resolve(&mixed, &programs_json, Policy::Int8);
                assert!(single.stacks.is_empty() && single.unstacked_pairs.is_empty() && single.joined_bytes == 0);
            }

            // Pin exact per-card byte totals for one KDA layer (L0, fq2) and alternating whole MLA layers
            // (L7 fq5p5 on card 0, L15 fq1p75 on card 1), so a matrix left unsplit on TP2 fails immediately (#4984).
            let layer_bytes = |gpu: usize, prefix: &str| -> usize {
                core.cards[gpu]
                    .arena
                    .views()
                    .iter()
                    .filter(|(name, _)| name.starts_with(prefix))
                    .map(|(_, view)| view.bytes())
                    .sum()
            };
            if gpus == 2 {
                // L0 KDA: attention splits 168,935,936 -> 84,492,672/card; dense MLP splits 31,641,600 -> 15,841,280/card;
                // layernorms replicate (16,384/card) -> 100,350,336 B per card.
                assert_eq!(layer_bytes(0, "model.layers.0.attention."), 84_492_672);
                assert_eq!(layer_bytes(1, "model.layers.0.attention."), 84_492_672);
                assert_eq!(layer_bytes(0, "model.layers.0.mlp."), 15_841_280);
                assert_eq!(layer_bytes(1, "model.layers.0.mlp."), 15_841_280);
                assert_eq!(layer_bytes(0, "model.layers.0."), 100_350_336);
                assert_eq!(layer_bytes(1, "model.layers.0."), 100_350_336);
                // L10 is a KDA layer in fq0p5: the four matrices of L0 with 16 bytes a tile instead of 64.
                assert_eq!(layer_bytes(0, "model.layers.10.attention."), 84_492_672 - 4 * 65_536 * 48);
                assert_eq!(layer_bytes(1, "model.layers.10.attention."), 84_492_672 - 4 * 65_536 * 48);
                // L7 MLA attention (fq5p5 + plain8 q_a + decoded kv_a + exact) lives whole on card 0 (0 on card 1);
                // L15 MLA attention (fq1p75 + plain8 q_a + decoded kv_a + exact) lives whole on card 1 (0 on card 0).
                assert_eq!(layer_bytes(0, "model.layers.7.attention."), 79_439_360);
                assert_eq!(layer_bytes(1, "model.layers.7.attention."), 0);
                assert_eq!(layer_bytes(0, "model.layers.15.attention."), 0);
                assert_eq!(layer_bytes(1, "model.layers.15.attention."), 54_863_360);
                // Shared FFN (plain8, split) + router (BF16+F32, replicated) = 12,110,592/card.
                assert_eq!(layer_bytes(0, "model.layers.7.mlp."), 12_110_592);
                assert_eq!(layer_bytes(1, "model.layers.7.mlp."), 12_110_592);
                assert_eq!(layer_bytes(0, "model.layers.15.mlp."), 12_110_592);
                assert_eq!(layer_bytes(1, "model.layers.15.mlp."), 12_110_592);
                assert_eq!(layer_bytes(0, "model.layers.7."), 79_439_360 + 12_110_592 + 16_384);
                assert_eq!(layer_bytes(1, "model.layers.7."), 12_110_592 + 16_384);
                assert_eq!(layer_bytes(0, "model.layers.15."), 12_110_592 + 16_384);
                assert_eq!(layer_bytes(1, "model.layers.15."), 54_863_360 + 12_110_592 + 16_384);
            } else {
                // Single card owns full unsplit L0, L7, and L15 bytes.
                assert_eq!(layer_bytes(0, "model.layers.0.attention."), 168_935_936);
                assert_eq!(layer_bytes(0, "model.layers.0.mlp."), 31_641_600);
                assert_eq!(layer_bytes(0, "model.layers.0."), 200_593_920);
                assert_eq!(layer_bytes(0, "model.layers.10.attention."), 168_935_936 - 4 * 131_072 * 48);
                assert_eq!(layer_bytes(0, "model.layers.7.attention."), 79_439_360);
                assert_eq!(layer_bytes(0, "model.layers.7.mlp."), 19_983_872);
                assert_eq!(layer_bytes(0, "model.layers.15.attention."), 54_863_360);
                assert_eq!(layer_bytes(0, "model.layers.15.mlp."), 19_983_872);
            }
        }

        // Missing pair programs fall back cleanly (non-silent: populates
        // `unstacked_pairs`, logs via `log_dense_stack_fallback`, and surfaces in `PlanReport::notes`, #4984).
        let mut no_stacks = programs_json.clone();
        no_stacks["families"]["dense_trellis_k6"]["a8_decode_stacks"] = json!([]);
        let shape_fallback = StepShape {
            gpus: 1,
            gpu: 0,
            owners: MlaOwners::ByTurns,
            decode_rows: 64,
            prefill_rows: 4096,
            waves: 1,
            context: 32768,
            sequences: 8,
        };
        let fallback_core = DenseCore::resolve(&catalog, &view, &no_stacks, &shape_fallback, precision).unwrap();
        assert!(fallback_core.cards[0].stacks.is_empty());
        let notes = &fallback_core.cards[0].unstacked_pairs;
        assert!(notes.iter().all(|n| n.contains("fell back")));
        for pair in ["q_proj+k_proj", "gate_proj+up_proj"] {
            assert!(notes.iter().any(|n| n.contains(pair)), "expected {pair} fallback, got {notes:?}");
        }
        let no_stacks_dir = tempfile::tempdir().unwrap();
        let no_stacks_path = write_routed_packages(
            no_stacks_dir.path(),
            catalog.routed_programs(&view).unwrap(),
            &[1, 2],
            &[2],
            true,
        );
        std::fs::write(&no_stacks_path, serde_json::to_vec(&no_stacks).unwrap()).unwrap();
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let plan_input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let fallback_report = plan_input
            .plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 2 },
                vision: MediaMode::Off,
                layout: Some(LayoutOptions {
                    host_memory: Some(SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![96 << 30],
                    workspace_manifest: Some(no_stacks_path),
                    context_tokens: 32768,
                    concurrency: 8,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        assert!(fallback_report.fits);
        for pair in ["q_proj+k_proj", "gate_proj+up_proj"] {
            assert!(fallback_report.memory_layout.as_ref().unwrap().notes.iter()
                .any(|n| n.contains("dense stack fallback") && n.contains(pair)), "missing {pair} fallback");
        }
    }

    /// A core that is below 2 bits everywhere: its bytes and programs on one and two cards, and what a build says that
    /// lacks a code or its INT8 decode.
    #[test]
    fn a_core_below_two_bits_plans_on_one_and_two_cards() {
        let dir = tempfile::tempdir().unwrap();
        write_stock_package(dir.path(), low_dense_code, expert_code_2bpw, |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        let programs = dense_programs_of(&catalog.cfg, true);
        let int8 = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        let exact = DensePrecision { prefill: Policy::Exact, decode: Policy::Exact };
        // The list without the programs of one code whose name contains `part`.
        let without = |book: &str, part: &str| {
            let gone = |name: &Value| name.as_str().is_some_and(|name| name.contains(&format!("_{book}_")) && name.contains(part));
            let mut programs = programs.clone();
            let family = &mut programs["families"]["dense_trellis_k6"];
            if part.is_empty() {
                family["row_policies"].as_array_mut().unwrap().retain(|row| row["codebook"] != book);
            }
            for row in family["row_policies"].as_array_mut().unwrap() {
                row.as_object_mut().unwrap().retain(|_, name| !gone(name));
            }
            family["a8_decode_stacks"].as_array_mut().unwrap().retain(|row| row["codebook"] != book);
            programs["programs"].as_array_mut().unwrap().retain(|program| !gone(&program["name"]));
            programs
        };
        for gpus in [1usize, 2] {
            let shape = StepShape { gpus, gpu: 0, owners: MlaOwners::ByTurns, decode_rows: 64, prefill_rows: 4096, waves: 2, context: 32768, sequences: 8 };
            let core = DenseCore::resolve(&catalog, &view, &programs, &shape, int8).unwrap();
            let mut seen = BTreeSet::new();
            for matrix in core.cards.iter().flat_map(|card| &card.staging) {
                if catalog.get(&matrix.record_name).unwrap().role == Role::Head { continue; }
                let code = low_dense_code(&matrix.record_name);
                let tile = [16, 24, 32, 40, 48, 56][LOW_CODES.iter().position(|low| *low == code).unwrap()];
                let [n, k] = matrix.local_shape;
                assert_eq!((matrix.tile_bytes, matrix.tiles_bytes), (tile, n * k / 256 * tile), "{}", matrix.record_name);
                seen.insert((code, matrix.stem.rsplit('.').next().unwrap()));
            }
            for code in LOW_CODES {
                for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "q_b_proj", "dense", "gate_proj", "up_proj", "down_proj"] {
                    assert!(seen.contains(&(code, name)), "{gpus} card(s): no {name} in {code}");
                }
                let book = format!("fitq_{code}");
                assert!(core.cards.iter().all(|card| card.unstacked_pairs.is_empty() && card.stacks.values().any(|stack| stack.codebook() == book)));
                for end in ["", "_a8", "_a8_decode", "_a8_decode_live"] {
                    assert!(core.programs.iter().any(|name| name.ends_with(&format!("_{book}_{code}{end}"))), "{gpus} card(s): no {book}{end}");
                }
            }
            let plain = DenseCore::resolve(&catalog, &view, &programs, &shape, exact).unwrap();
            assert!(plain.cards.iter().all(|card| card.stacks.is_empty()) && !plain.programs.iter().any(|name| name.contains("_a8")));

            let error = DenseCore::resolve(&catalog, &view, &without("fitq_fq1p5", ""), &shape, int8).unwrap_err().to_string();
            assert!(error.contains("cannot run Ling-3.3-flash's dense weights: model.layers.") && error.contains("(fitq_fq1p5 K")
                && error.contains("CUTEAFD_FITQ_DENSE_CODES=\"fq0p5;fq0p75;fq1;fq1p25;fq1p5;fq1p75\""), "{error}");
            let no_decode = without("fitq_fq1p5", "_a8_decode");
            let error = DenseCore::resolve(&catalog, &view, &no_decode, &shape, int8).unwrap_err();
            assert!(error.is::<fitq_decode::NoInt8>() && error.to_string().contains("no INT8 dense decode program for fitq_fq1p5 K"), "{error:#}");
            DenseCore::resolve(&catalog, &view, &no_decode, &shape, DensePrecision { decode: Policy::Exact, ..int8 }).unwrap();
        }
    }

    #[test]
    fn dense_card_resolve_staging_small_fixture_without_catalog_and_vocab_collision() {
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        use cuteafd_loader_placement::formats::fitq2::{
            DenseProjectionStaging, DenseTileTransform, PhysicalPart,
        };

        // Tiny synthetic config where vocab == hidden (256) so `dense_programs_of` would have
        // misclassified `down_proj` ([256, 512]) as the LM head if it checked `n == cfg.vocab` (#45898).
        let mut tiny_cfg = Ling33Config::from_hf(&official_config()).unwrap();
        tiny_cfg.vocab = 256;
        tiny_cfg.hidden = 256;
        tiny_cfg.dense_intermediate = 512;
        tiny_cfg.moe_intermediate = 256;
        tiny_cfg.shared_intermediate = 256;
        tiny_cfg.layers = 2;
        tiny_cfg.first_dense = 1;
        tiny_cfg.attention = vec![
            crate::families::ling33::Ling33Attention::Kda,
            crate::families::ling33::Ling33Attention::SparseMla,
        ];
        tiny_cfg.heads = 4;
        tiny_cfg.experts = 4;
        tiny_cfg.topk = 2;
        tiny_cfg.n_group = 2;
        tiny_cfg.topk_group = 1;
        tiny_cfg.q_lora_rank = 256;
        tiny_cfg.routed_limits = vec![0.0, 0.0];
        tiny_cfg.shared_limits = vec![0.0, 0.0];
        let tiny_programs = dense_programs_of(&tiny_cfg, true);

        let part = || PhysicalPart {
            shard: "tiny.safetensors".into(),
            tensor_name: "p".into(),
            byte_offset: 0,
            byte_length: 0,
        };
        let make_staging = |stem: &str, shape: [usize; 2], sign_in: &str| DenseProjectionStaging {
            record_name: format!("{stem}.weight"),
            stem: stem.to_owned(),
            marker: cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6 as u32,
            tile_transform: DenseTileTransform::Fq6StagedOrder,
            side: TrellisSide::Output,
            rank: 0,
            ranks: 1,
            global_shape: shape,
            local_shape: shape,
            input_range: 0..shape[1],
            output_bands: vec![0..shape[0]],
            sign_in_record: sign_in.to_owned(),
            weights_part: part(),
            s_row_part: part(),
            out_signs_part: part(),
            in_signs_part: part(),
            tile_bytes: 192,
            tiles_bytes: shape[0] * shape[1] * 6 / 8,
            row_scales_bytes: shape[0] * 4,
            payload_bytes: shape[0] * shape[1] * 6 / 8 + shape[0] * 4,
            input_signs_bytes: shape[1] * 2,
            output_signs_bytes: shape[0] * 2,
            resident_bytes: shape[0] * shape[1] * 6 / 8 + shape[0] * 6 + shape[1] * 2,
            transient_staging_bytes: 0,
        };
        // Includes `down_proj` with `n = 256 == tiny_cfg.vocab`, plus a 2-way `gate_proj+up_proj` pair.
        let staging = vec![
            make_staging("model.layers.0.mlp.gate_proj", [512, 256], "L0.in.mlp"),
            make_staging("model.layers.0.mlp.up_proj", [512, 256], "L0.in.mlp"),
            make_staging("model.layers.0.mlp.down_proj", [256, 512], "L0.in.down"),
        ];
        let shape = StepShape {
            gpus: 1,
            gpu: 0,
            owners: MlaOwners::ByTurns,
            decode_rows: 64,
            prefill_rows: 4096,
            waves: 1,
            context: 4096,
            sequences: 4,
        };
        let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        let resolved = cuteafd_ffi::program_index::without_search(||
            DenseCard::resolve_staging(&staging, &tiny_programs, &shape, precision, Twins::Listed)).unwrap();
        assert!(resolved.scratch.is_some());
        assert!(resolved.head_scratch.is_none());
        assert!(resolved.stacks.contains_key("model.layers.0.mlp.gate_proj"));
        assert!(resolved.unstacked_pairs.is_empty());
        assert_eq!(resolved.joined_bytes, 64 * 1024 * 2);
        assert!(
            resolved.programs.iter().any(|p| p.contains("k512_n256") && p.ends_with("_a8_decode")),
            "down_proj (n == vocab == 256) must bind BF16 + INT8 decode, not lm_head F32"
        );

        // Removing the 2-way stack from `tiny_programs` surfaces `unstacked_pairs` cleanly.
        let mut unstacked_programs = tiny_programs;
        unstacked_programs["families"]["dense_trellis_k6"]["a8_decode_stacks"] = json!([]);
        let fallback =
            DenseCard::resolve_staging(&staging, &unstacked_programs, &shape, precision, Twins::Listed).unwrap();
        assert!(fallback.stacks.is_empty());
        assert_eq!(fallback.unstacked_pairs.len(), 1);
        assert!(fallback.unstacked_pairs[0].contains("gate_proj+up_proj"));
    }

    #[test]
    fn csa_cache_state_step_buffers_and_sm120_card_plans() {
        let cfg = Ling33Config::from_hf(&official_config()).unwrap();
        assert_eq!(INDEX_PAGE_BYTES, 8_448);
        assert_eq!(CSA_TAIL_BYTES, 1_680);
        assert_eq!(CSA_REPLAY_ROW_BYTES, 640);
        assert_eq!(index_pages(1), 1);
        assert_eq!(index_pages(4), 1);
        assert_eq!(index_pages(5), 2);
        // 256-token cache units pair record pages 4u..=4u+3 with index page u, so history_pages.div_ceil(4) is exact (#45909).
        assert_eq!(pool_index_pages(320, 64), 80);
        assert_eq!(index_page_for_kv_page(0), (0, 0));
        assert_eq!(index_page_for_kv_page(3), (0, 48));
        assert_eq!(index_page_for_kv_page(4), (1, 0));
        assert_eq!(owned_mla_layers(&cfg, 0, 2, MlaOwners::ByTurns), vec![7, 23, 39, 55, 71]);
        assert_eq!(owned_mla_layers(&cfg, 1, 2, MlaOwners::ByTurns), vec![15, 31, 47, 63]);

        let c_single = CacheLayout::new(&cfg, 1, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, 8, 16).unwrap();
        let c0 = CacheLayout::new(&cfg, 2, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, 8, 16).unwrap();
        let c1 = CacheLayout::new(&cfg, 2, MlaOwners::ByTurns, 1, MlaKvLayout::Fp8, 8, 16).unwrap();
        assert_eq!((c0.banks, c1.banks), (5, 4));
        assert_eq!(c0.index_history_pages, 2);
        assert_eq!(c0.index_bytes().unwrap(), 5 * (2 + 1) * 8_448);
        assert_eq!(c0.pool_logical_bytes().unwrap(), (2 + 1) * 4);
        assert_eq!(c1.index_bytes().unwrap(), 4 * (2 + 1) * 8_448);
        // One 256-token unit = 4 record pages + 1 index page per owned MLA layer (plan.md §1, #45909).
        assert_eq!(c_single.unit_bytes().unwrap(), 1_587_456);
        assert_eq!(c0.unit_bytes().unwrap(), 881_920);
        assert_eq!(c1.unit_bytes().unwrap(), 705_536);
        assert_eq!(c0.unit_bytes().unwrap() + c1.unit_bytes().unwrap(), 1_587_456);
        for gpus in [1usize, 2] {
            let geom_f32 = host_cache_geometry(&cfg, gpus, MlaKvLayout::Fp8, KdaState::F32, 0).unwrap();
            assert_eq!(geom_f32.unit_rows, INDEX_TOKENS_PER_PAGE as u64);
            assert_eq!(geom_f32.page_bytes, 1_587_456);
            assert_eq!(geom_f32.mark_bytes, 273_546_000);
            let geom_bf16 = host_cache_geometry(&cfg, gpus, MlaKvLayout::Fp8, KdaState::Bf16, 0).unwrap();
            assert_eq!(geom_bf16.unit_rows, 256);
            assert_eq!(geom_bf16.page_bytes, 1_587_456);
            assert_eq!(geom_bf16.mark_bytes, 141_425_424);
        }

        // Exact KDA replay bytes match T2's measured receipts (9,453,568 B at m64, 18,907,136 B at m128).
        let s64 = StateLayout::new(&cfg, 1, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, KdaState::F32, 8, 2, 64).unwrap();
        let s128 = StateLayout::new(&cfg, 1, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, KdaState::F32, 8, 2, 128).unwrap();
        assert_eq!(s64.kda.replay_layer_bytes(64).unwrap(), 9_453_568);
        assert_eq!(s128.kda.replay_layer_bytes(128).unwrap(), 18_907_136);
        assert_eq!(s64.tails_bytes().unwrap(), 9 * 8 * 1_680);
        assert_eq!(s64.index_replay_bytes().unwrap(), 9 * 64 * 640);
        let s_bf16 = StateLayout::new(&cfg, 1, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, KdaState::Bf16, 8, 2, 64).unwrap();
        assert_eq!(s64.kda_state_bytes().unwrap(), 2 * s_bf16.kda_state_bytes().unwrap());

        // Explicit mark byte ranges in fixed order: KDA states, convolution tails, CSA tails, BMS rows (#45909).
        let check_marks = |state: &StateLayout, exp_state: usize, exp_conv: usize, exp_tails: usize, exp_bms: usize| {
            let ml = state.mark_layout().unwrap();
            let stride = exp_state + exp_conv + exp_tails + exp_bms;
            assert_eq!(ml.bytes().unwrap(), stride);
            assert_eq!(state.mark_bytes().unwrap(), stride);
            assert_eq!(state.marks_bytes().unwrap(), state.marks * stride);
            for slot in 0..state.marks {
                let base = slot * stride;
                assert_eq!(state.mark(slot), base..base + stride);
                let parts = state.mark_parts(slot);
                assert_eq!(parts, ml.mark_parts(slot));
                assert_eq!(parts.total, base..base + stride);
                assert_eq!(parts.kda_state, base..base + exp_state);
                assert_eq!(parts.kda_conv, parts.kda_state.end..parts.kda_state.end + exp_conv);
                assert_eq!(parts.csa_tails, parts.kda_conv.end..parts.kda_conv.end + exp_tails);
                assert_eq!(parts.bms_rows, parts.csa_tails.end..parts.csa_tails.end + exp_bms);
                assert_eq!(parts.bms_rows.end, parts.total.end);
                // Per-layer ranges tile each part contiguously.
                assert_eq!(state.mark_kda_state(slot, 0).start, parts.kda_state.start);
                assert_eq!(state.mark_kda_state(slot, 62).end, parts.kda_state.end);
                assert_eq!(state.mark_kda_conv(slot, 0).start, parts.kda_conv.start);
                assert_eq!(state.mark_kda_conv(slot, 62).end, parts.kda_conv.end);
                assert_eq!(state.mark_csa_tail(slot, 0).start, parts.csa_tails.start);
                assert_eq!(state.mark_csa_tail(slot, state.mla_layers - 1).end, parts.csa_tails.end);
                assert_eq!(state.mark_bms_rows(slot, 0).start, parts.bms_rows.start);
                assert_eq!(state.mark_bms_rows(slot, state.mla_layers - 1).end, parts.bms_rows.end);
            }
        };
        check_marks(&s64, 264_241_152, 9_289_728, 15_120, 0);
        check_marks(&s_bf16, 132_120_576, 9_289_728, 15_120, 0);
        let s_tp2_0 = StateLayout::new(&cfg, 2, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, KdaState::F32, 8, 2, 64).unwrap();
        let s_tp2_1 = StateLayout::new(&cfg, 2, MlaOwners::ByTurns, 1, MlaKvLayout::Fp8, KdaState::F32, 8, 2, 64).unwrap();
        check_marks(&s_tp2_0, 132_120_576, 4_644_864, 8_400, 0);
        check_marks(&s_tp2_1, 132_120_576, 4_644_864, 6_720, 0);
        assert_eq!(s_tp2_0.mark_bytes().unwrap(), 136_773_840);
        assert_eq!(s_tp2_1.mark_bytes().unwrap(), 136_772_160);
        assert_eq!(s_tp2_0.mark_bytes().unwrap() + s_tp2_1.mark_bytes().unwrap(), 273_546_000);
        assert_eq!(
            MarkLayout::new(&cfg, 2, MlaOwners::ByTurns, 0, MlaKvLayout::Fp8, KdaState::F32).unwrap().parts().total,
            0..136_773_840
        );
        let s_bms_0 = StateLayout::new(&cfg, 2, MlaOwners::ByTurns, 0, MlaKvLayout::I4m, KdaState::F32, 8, 2, 64).unwrap();
        check_marks(&s_bms_0, 132_120_576, 4_644_864, 8_400, 5 * 64 * cuteafd_core::KV_BMS_MLA_CHANNELS * 2);

        // StepLayout matches step-buffers.md names & widths on 1 and 2 GPUs (both card 0 and card 1),
        // at both decode_rows=64 and decode_rows=128; `half` and `reduction` exist on 2 cards only (#45838).
        for (gpus, gpu, decode_rows) in [(1usize, 0usize, 64usize), (2, 0, 64), (2, 1, 64), (2, 1, 128)] {
            let layout = StepShape {
                gpus,
                gpu,
                owners: MlaOwners::ByTurns,
                decode_rows,
                prefill_rows: 4096,
                waves: 1,
                context: 4096,
                sequences: 4,
            }
            .layout(&cfg)
            .unwrap();
            for (name, bpr) in [
                ("kda_q", 16384 / gpus),
                ("kda_k", 16384 / gpus),
                ("kda_v", 16384 / gpus),
                ("kda_decay", 16384 / gpus),
                ("kda_gate", 16384 / gpus),
                ("kda_beta", 128 / gpus),
                ("kda_out", 16384 / gpus),
                ("gate", 20480 / gpus),
                ("up", 20480 / gpus),
                ("activated", 20480 / gpus),
                ("router_logits", 2048),
                ("q_a", 3072),
                ("kv_a", 1152),
                ("query_residual", 3072),
                ("query_raw", 24576),
                ("query", 73728),
                ("index_fp8", 4096),
                ("index_weights", 128),
                ("pools", 2048),
                ("indices", 8448),
                ("lengths", 4),
                ("attention", 65536),
                ("gate_logits", 128),
                ("values", 16384),
            ] {
                assert_eq!(layout.step.view(name).unwrap().bytes(), 4096 * bpr, "step.{name} gpus={gpus} gpu={gpu}");
            }
            if gpus == 2 {
                assert_eq!(layout.step.view("half").unwrap().bytes(), 4096 * 8192);
                assert_eq!(layout.step.view("reduction").unwrap().bytes(), 4096 * 16384);
            } else {
                assert!(layout.step.view("half").is_none(), "1-card step arena must omit `half`");
                assert!(layout.step.view("reduction").is_none(), "1-card step arena must omit `reduction`");
            }
            assert_eq!(layout.step.view("logits").is_some(), gpu == 0);
            let decode_wave = &layout.waves[0].1;
            for (name, bpr) in [
                ("hidden", 8192),
                ("delta", 8192),
                ("input", 8192),
                ("wire", 4224),
                ("shared", 8192),
                ("kda_slots", 4),
                ("seq_first", 4),
                ("kv_slots", 8),
                ("positions_3d", 24),
                ("pool_slots", 8),
                ("seq_positions", 8),
                ("pool_lengths", 4),
            ] {
                assert_eq!(
                    decode_wave.view(name).unwrap().bytes(),
                    decode_rows * bpr,
                    "wave.{name} gpus={gpus} gpu={gpu} decode_rows={decode_rows}"
                );
            }
            assert!(decode_wave.view("pool_table").is_some());
            assert!(decode_wave.view("page_table").is_some());
        }
        // StepPrograms at decode_rows=128 requires m128 KDA/CSA/Sparse-MLA programs on both cards.
        let m128 = programs::manifest(&cfg, MlaKvLayout::Fp8, KdaState::F32, 2, 128, exported_scratch);
        let r128 = StepPrograms::resolve(&cfg, MlaKvLayout::Fp8, KdaState::F32, &m128, &[170, 188], 128).unwrap();
        assert!(r128.names.contains("ling332_kda_core_m128_live"));
        assert!(r128.names.contains("ling332_kda_commit_c_m128"));
        assert_eq!(
            r128.binaries[0]["ling33_sparse_mla_decode_h64_fp8_m128_live"],
            "ling33_sparse_mla_decode_h64_fp8_m128_live_sm170"
        );
        assert_eq!(
            r128.binaries[1]["ling33_sparse_mla_decode_h64_fp8_m128_live"],
            "ling33_sparse_mla_decode_h64_fp8_m128_live_sm188"
        );

        // StepPrograms SM120 _sm170 / _sm188 card-plan resolution (both card_plans and explicit entries) + BMS m128 refusal.
        let m64 = programs::manifest(&cfg, MlaKvLayout::Fp8, KdaState::F32, 1, 64, exported_scratch);
        assert_eq!(programs::required(&cfg, MlaKvLayout::Fp8, KdaState::F32, 1, 64).len(), 28);
        let r170 = StepPrograms::resolve(&cfg, MlaKvLayout::Fp8, KdaState::F32, &m64, &[170], 64).unwrap();
        let r188 = StepPrograms::resolve(&cfg, MlaKvLayout::Fp8, KdaState::F32, &m64, &[188], 64).unwrap();
        assert_eq!(
            r170.binaries[0]["ling33_sparse_mla_decode_h64_fp8_m64_live"],
            "ling33_sparse_mla_decode_h64_fp8_m64_live_sm170"
        );
        assert_eq!(
            r188.binaries[0]["ling33_sparse_mla_decode_h64_fp8_m64_live"],
            "ling33_sparse_mla_decode_h64_fp8_m64_live_sm188"
        );
        assert_eq!(r188.scratch, 813_693_952);

        // Explicit base_program + card_sm_count format (T2 receipts) resolves and fails closed if _sm188 is missing.
        let mut explicit = m64.clone();
        let list = explicit["programs"].as_array_mut().unwrap();
        list.retain(|p| p["name"].as_str() != Some("ling33_sparse_mla_decode_h64_fp8_m64_live"));
        for sm in [170u32, 188] {
            list.push(json!({
                "name": format!("ling33_sparse_mla_decode_h64_fp8_m64_live_sm{sm}"),
                "base_program": "ling33_sparse_mla_decode_h64_fp8_m64_live",
                "card_sm_count": sm,
                "scratch_bytes": { "scratch": 138_952_704 },
            }));
        }
        let r_exp = StepPrograms::resolve(&cfg, MlaKvLayout::Fp8, KdaState::F32, &explicit, &[170], 64).unwrap();
        assert_eq!(
            r_exp.binaries[0]["ling33_sparse_mla_decode_h64_fp8_m64_live"],
            "ling33_sparse_mla_decode_h64_fp8_m64_live_sm170"
        );
        explicit["programs"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["name"].as_str() != Some("ling33_sparse_mla_decode_h64_fp8_m64_live_sm188"));
        assert!(StepPrograms::resolve(&cfg, MlaKvLayout::Fp8, KdaState::F32, &explicit, &[170], 64).is_err());

        // BMS m64 succeeds (card-independent); BMS m128 refuses.
        let bms = programs::manifest(&cfg, MlaKvLayout::I4m, KdaState::F32, 1, 64, exported_scratch);
        StepPrograms::resolve_with(&cfg, MlaKvLayout::I4m, KdaState::F32, &bms, &[188], 64, Twins::Listed).unwrap();
        assert!(StepPrograms::resolve(&cfg, MlaKvLayout::I4m, KdaState::F32, &bms, &[188], 128).is_err());
    }

    #[test]
    fn routed_dual_activation_any_spark_split_and_int8_decode_resolve() {
        assert_eq!(ep_tp(1).unwrap(), (1, 1));
        assert_eq!(ep_tp(2).unwrap(), (1, 2));
        assert_eq!(ep_tp(3).unwrap(), (3, 1));
        assert_eq!(ep_tp(4).unwrap(), (2, 2));
        assert_eq!(ep_tp(5).unwrap(), (1, 5));
        assert_eq!(ep_tp(6).unwrap(), (3, 2));
        assert_eq!(ep_tp(7).unwrap(), (7, 1));
        assert_eq!(ep_tp(8).unwrap(), (4, 2));
        for (rank, expected) in [(0, (2, 0, 2, 0)), (1, (2, 0, 2, 1)), (2, (2, 1, 2, 0)), (3, (2, 1, 2, 1))] {
            assert_eq!(spark_rank_partition(4, rank).unwrap(), expected);
        }
        assert!(ep_tp(0).is_err() && ep_tp(9).is_err());

        let dir = tempfile::tempdir().unwrap();
        let programs_path = write_planner_inputs(dir.path(), dense_code_4bpw, expert_code_4bpw);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        for layer in 4..64 {
            assert_eq!(ActivationClass::for_layer(&catalog.cfg, layer), Some(ActivationClass::Unclamped));
        }
        for layer in 64..72 {
            assert_eq!(ActivationClass::for_layer(&catalog.cfg, layer), Some(ActivationClass::Clamp10));
        }

        // INT8 decode default via Request::resolve works at BOTH 64 AND 128 decode rows (NO m128 INT8 decode!).
        let catalog_arc = Arc::new(catalog.clone());
        for decode_rows in [64usize, 128] {
            let launch = Launch::open(
                &view,
                catalog_arc.clone(),
                &LaunchRequest {
                    purpose: Purpose::Serve,
                    programs: &programs_path,
                    sms: &[188, 188],
                    sparks: 4,
                    drafts: false,
                    kv_cache: MlaKvLayout::Fp8,
                    kda_state: KdaState::F32,
                    decode_rows,
                    prefill_rows: 4096,
                    waves: 2,
                    context: 32768,
                    sequences: 8,
                    prefill: fitq_prefill::Request::Auto,
                    decode: fitq_decode::Request::AUTO,
                },
            )
            .unwrap();
            assert_eq!(launch.decode_decision.as_ref().unwrap().decode, fitq_decode::Decode::INT8);
            assert!(launch.decode_decision.as_ref().unwrap().why_exact.is_none());
            // Verify EP2xTP2 staging across ALL 4 ranks 0..=3 (`ep_rank = rank / 2`, `tp_rank = rank % 2`, #45838).
            for rank in 0..4usize {
                let expected_ep = rank / 2;
                let expected_tp = rank % 2;
                let staged = launch.bank.fitq().unwrap().spark_layers(&view, rank, &[4, 64]).unwrap();
                for (_, plan) in staged {
                    assert_eq!(
                        (plan.experts, plan.local_intermediate, plan.intermediate_start),
                        (256, 640, expected_tp * 640),
                        "EP2xTP2 rank {rank} partition mismatch"
                    );
                    verify_fitq2_ep_expert_block(&plan, expected_ep, 2, 512).unwrap();
                }
            }
        }

        // Negative test: missing INT8 decode falls back cleanly on Auto and fails closed on explicit Int8.
        let no_a8_dir = tempfile::tempdir().unwrap();
        let no_a8_prog = install(
            no_a8_dir.path(),
            &catalog.cfg,
            catalog.routed_programs(&view).unwrap(),
            &[1, 2, 4],
            false,
            exported_scratch,
        );
        let fallback = Launch::open(
            &view,
            catalog_arc.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &no_a8_prog,
                sms: &[188],
                sparks: 2,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        assert_eq!(fallback.decode_decision.as_ref().unwrap().decode, fitq_decode::Decode::EXACT);
        assert!(fallback.decode_decision.as_ref().unwrap().why_exact.is_some());
        assert!(Launch::open(
            &view,
            catalog_arc,
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &no_a8_prog,
                sms: &[188],
                sparks: 2,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::INT8,
            },
        )
        .is_err());

        // Negative test: swapping unclamped activation into clamp10 package fails closed.
        let clamp_m1 = programs_path
            .parent()
            .unwrap()
            .join("exl3")
            .join(routed::package_name(ActivationClass::Clamp10, catalog.routed_programs(&view).unwrap()))
            .join("rtx-tp1/m1-a8-decode/v41_exl3.json");
        let original = std::fs::read(&clamp_m1).unwrap();
        let mut bad: Value = serde_json::from_slice(&original).unwrap();
        bad["activation"] = json!("silu");
        std::fs::write(&clamp_m1, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(RoutedBank::open(
            &view,
            &catalog,
            &RoutedRequest {
                programs: &programs_path,
                cards: 1,
                sparks: 2,
                rows: 4096,
                decode_rows: 64,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::INT8,
            },
        )
        .is_err());
        std::fs::write(&clamp_m1, original).unwrap();

        // Unclamped programs may leave their activation out, but not give one that is no name.
        let plain_m1 = programs_path
            .parent()
            .unwrap()
            .join("exl3")
            .join(routed::package_name(ActivationClass::Unclamped, catalog.routed_programs(&view).unwrap()))
            .join("rtx-tp1/m1-a8-decode/v41_exl3.json");
        let original = std::fs::read(&plain_m1).unwrap();
        let open = || {
            RoutedBank::open(
                &view,
                &catalog,
                &RoutedRequest {
                    programs: &programs_path,
                    cards: 1,
                    sparks: 2,
                    rows: 4096,
                    decode_rows: 64,
                    prefill: fitq_prefill::Request::Auto,
                    decode: fitq_decode::Request::INT8,
                },
            )
        };
        for wrong in [Value::Null, json!(1), json!({"name": "silu"})] {
            let mut bad: Value = serde_json::from_slice(&original).unwrap();
            bad["activation"] = wrong.clone();
            std::fs::write(&plain_m1, serde_json::to_vec(&bad).unwrap()).unwrap();
            let error = format!("{:#}", open().err().expect("an activation that is no name"));
            assert!(error.contains(&format!("activation {wrong} differs")), "{error}");
        }
        std::fs::write(&plain_m1, original).unwrap();
        open().unwrap();
    }

    /// What the worker's packages recorded on four Sparks (384 of 1280 rows) against what the planner charges for them.
    #[test]
    fn fp8_spark_scratch_bound_covers_the_exported_programs() {
        for (rows, exported) in [(1, 93_184u64), (64, 5_385_216), (128, 10_763_264), (2752, 247_780_352), (4096, 344_205_312), (8192, 638_069_760)] {
            let bound = routed_fp8::spark_scratch_bound(rows, 384);
            assert!(bound >= exported && bound - exported < 160 << 20, "{rows} rows: {bound} for {exported}");
        }
    }

    /// Only the settings that ran on the hardware are planned without a warning; one other setting brings it back.
    #[test]
    fn only_what_ran_of_the_official_checkpoint_is_not_called_untested() {
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let host = SimulatedHost::raptor();
        let dir = tempfile::tempdir().unwrap();
        let programs = write_official_planner_inputs(dir.path());
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let warned = |pool: Option<u64>, concurrency: u64, vision: MediaMode, decode_graphs: bool, sparks: usize| {
            let layout = LayoutOptions { host_memory: Some(host.host_ram), rtx_bytes: vec![101_973_278_720; 2],
                spark_bytes: 115 << 30, workspace_manifest: Some(programs.clone()), pool_tokens: pool, concurrency, mimo_prefix_entries: 0, decode_graphs,
                ..Default::default() };
            let report = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(sparks), vision, coordinator_budget_bytes: 101_973_278_720, layout: Some(layout),
                ..Default::default() }).unwrap();
            assert!(report.fits, "{:?}", report.hints);
            report.memory_layout.unwrap().notes.iter().any(|note| note.contains(&format!("untested on 2 RTX and {sparks} Spark(s) with these settings")))
        };
        // The runs: four sequences with a small pool, and the default of 16 with the plan's own pool, with the image tower on a Spark.
        assert!(!warned(Some(1 << 20), 4, MediaMode::Off, false, 4));
        assert!(!warned(None, 16, MediaMode::Off, false, 4));
        assert!(!warned(None, 16, MediaMode::Spark(None), false, 4));
        // More sequences, a tower on a card, decode graphs, another number of Sparks.
        assert!(warned(None, 32, MediaMode::Off, false, 4));
        assert!(warned(None, 16, MediaMode::Rtx(None), false, 4));
        assert!(warned(None, 16, MediaMode::Off, true, 4));
        assert!(warned(None, 16, MediaMode::Off, false, 5));
    }

    /// An MLA layer's FP8 matrices are on the card that has the layer: seven of nine on the first beside a drafter without Sparks, five otherwise.
    #[test]
    fn fp8_matrices_of_an_mla_layer_are_on_its_card() {
        let dir = tempfile::tempdir().unwrap();
        let programs = write_official_planner_inputs(dir.path());
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        for (sparks, drafts, wanted) in [(0, true, [7, 2]), (0, false, [5, 4]), (4, true, [5, 4])] {
            let launch = Launch::open(&view, catalog.clone(), &LaunchRequest { purpose: Purpose::Plan, programs: &programs, sms: &[188, 188], sparks, drafts,
                kv_cache: MlaKvLayout::Fp8, kda_state: KdaState::F32, decode_rows: 64, prefill_rows: 4096, waves: 1, context: 32768, sequences: 8,
                prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO }).unwrap();
            let layers = [0, 1].map(|gpu| launch.dense.cards[gpu].fp8.iter().filter(|matrix| matrix.name.contains(".attention.")).filter_map(|matrix| match catalog.get(&matrix.name).unwrap().role {
                Role::Layer { layer, .. } if catalog.cfg.attention[layer] == Ling33Attention::SparseMla => Some(layer),
                _ => None,
            }).collect::<BTreeSet<_>>());
            assert_eq!(layers.each_ref().map(BTreeSet::len), wanted, "{sparks} Sparks, drafter {drafts}: {layers:?}");
            assert!(layers[0].is_disjoint(&layers[1]), "{layers:?}");
        }
    }

    /// The vendor's checkpoint through the planner a user calls, on cards with 94.97 GiB and Sparks with 115 GiB.
    #[test]
    fn official_fp8_checkpoint_plans_on_two_cards_and_four_sparks() {
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        const GIB: u64 = 1 << 30;
        let host = SimulatedHost::raptor();
        let dir = tempfile::tempdir().unwrap();
        let programs = write_official_planner_inputs(dir.path());
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let plan = |cards: usize, sparks: usize, pool: u64| {
            let options = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(sparks),
                vision: MediaMode::Auto,
                layout: Some(LayoutOptions {
                    host_memory: Some(host.host_ram),
                    rtx_bytes: vec![101_973_278_720; cards],
                    spark_bytes: 115 * GIB,
                    workspace_manifest: Some(programs.clone()),
                    pool_tokens: Some(pool),
                    ..Default::default()
                }),
                ..Default::default()
            };
            input.plan(&options).unwrap()
        };
        for (cards, sparks, pool, held) in [(2, 4, 1u64 << 20, 19), (2, 4, 2 << 20, 19), (1, 5, 1 << 20, 8), (1, 6, 1 << 20, 8)] {
            let case = format!("{cards} RTX, {sparks} Sparks, {pool} tokens");
            let report = plan(cards, sparks, pool);
            assert!(report.fits && report.placement_supported, "{case}: {:?}", report.hints);
            assert_eq!(report.experts.as_ref().unwrap().package, "ling33:fp8 + ling33_post10:fp8");
            let placed = report.solver_placement.as_ref().unwrap();
            // The limit of weights is the memory of the card, so what the cards hold beside the pool decides.
            assert_eq!((placed.onboard_layers, placed.pool_tokens), (held, pool), "{case}");
            let layout = report.memory_layout.as_ref().unwrap();
            assert!(layout.notes.iter().any(|note| note.contains(&format!("untested on {cards} RTX and {sparks} Spark(s)"))), "{:?}", layout.notes);
            // The halves of `o_proj` and `down_proj` go over in FP32: 4096 values for each of 2752 rows, in two places on each card.
            let exchange: u64 = layout.devices.iter().flat_map(|device| &device.items).filter(|item| item.group == "TP2 peer exchange").map(|item| item.bytes).sum();
            let halves = if cards == 2 { 2 * 2 * 2752 * 4096 * 4 } else { 0 };
            assert!(exchange >= halves && exchange - halves <= 4096, "{case}: {exchange} for {halves}");
            // Every weight byte is on a card or a Spark once: 512 experts of three 4096 x 1280 matrices with 320 scales each.
            let experts: u64 = layout.devices.iter().flat_map(|device| &device.items).filter(|item| item.group == "routed experts" || item.group == "weight arena" && item.category == cuteafd_core::memory_layout::Category::Experts)
                .map(|item| item.bytes).sum();
            let exact = 68 * 512 * 3 * (4096 * 1280 + 320 * 4) as u64;
            assert!(experts >= exact && experts - exact < 64 << 20, "{case}: {experts} for {exact}");
            let ledger = report.phase_ledger.as_ref().unwrap();
            for phase in ledger.phases.iter().filter(|phase| phase.budget.starts_with("spark")) {
                assert!(phase.owned + phase.opaque <= 100 * GIB, "{case}: {phase:?}");
            }
        }
        for (cards, sparks, short) in [(1, 4, "spark0 lacks"), (2, 3, "spark0 lacks"), (2, 2, "spark1 lacks")] {
            let report = plan(cards, sparks, 1 << 20);
            assert!(!report.fits, "{cards} RTX and {sparks} Sparks");
            assert!(report.hints.iter().any(|hint| hint.what.contains(short)), "{cards} RTX and {sparks} Sparks: {:?}", report.hints);
        }
        // The Spark worker reads the same experts, each layer with its own activation.
        let catalog = crate::plan::Ling33.read_expert_catalog(dir.path(), &official_config(), None).unwrap().unwrap();
        let experts = catalog.fp8().unwrap();
        for (layer, activation) in [(4, FfnActivation::SiluFp32Once), (63, FfnActivation::SiluFp32Once),
            (64, FfnActivation::SiluPostClampFp32Product { limit: 10.0 }), (71, FfnActivation::SiluPostClampFp32Product { limit: 10.0 })] {
            assert_eq!(experts.activation(layer), Some(activation), "layer {layer}");
        }
    }

    /// KDA `f_proj` and `g_proj` of a package as the vendor has them, or one layer's only (#1666): the plan charges what is
    /// stored, the same programs as for the vendor's checkpoint run them, and all else in the plan stays.
    #[test]
    fn a_package_with_fp8_gates_is_charged_what_it_stores() {
        let some = |name: &str| kda_gate(name) && (name.contains("layers.5.") || name.contains("layers.6.attention.g_"));
        let build = |fp8: &dyn Fn(&str) -> bool| {
            let dir = tempfile::tempdir().unwrap();
            let programs = write_planner_inputs(dir.path(), full_dense_ladder_code, expert_code_4bpw);
            write_gated_package(dir.path(), full_dense_ladder_code, expert_code_4bpw, fp8, |_| {});
            (dir, programs)
        };
        let shape = |gpus| StepShape { gpus, gpu: 0, owners: MlaOwners::ByTurns, decode_rows: 64, prefill_rows: 4096, waves: 2, context: 32768, sequences: 8 };
        let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        let (plain, programs) = build(&|_| false);
        let list: Value = serde_json::from_slice(&std::fs::read(&programs).unwrap()).unwrap();
        let mut with_fp8 = list.clone();
        with_fp8["programs"].as_array_mut().unwrap().extend(fp8_programs_of(&[(8192, 4096, false), (4096, 4096, false)]));
        let open = |dir: &tempfile::TempDir| {
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            (Catalog::open(&view).unwrap(), view)
        };
        let (old, old_view) = open(&plain);
        for (fp8, count) in [(&kda_gate as &dyn Fn(&str) -> bool, 126), (&some, 3)] {
            let (gated, _) = build(fp8);
            let (catalog, view) = open(&gated);
            assert_eq!(catalog.format, catalog::Format::Fitq2);
            let names = catalog.tensors.iter().filter(|(_, tensor)| tensor.stored == Stored::Fp8).map(|(name, _)| name.clone()).collect::<BTreeSet<_>>();
            assert_eq!(names.len(), count);
            for (name, tensor) in &old.tensors {
                if !names.contains(name) { assert_eq!(catalog.get(name).unwrap(), tensor); }
            }
            for gpus in [1, 2] {
                let case = format!("{count} matrices on {gpus} cards");
                let error = DenseCore::resolve(&catalog, &view, &list, &shape(gpus), precision).unwrap_err().to_string();
                assert!(error.contains(&format!("_proj.weight (FP8 K4096 N{})", 8192 / gpus)) && error.contains(&format!("native_attention_n{}_k4096_m", 8192 / gpus)), "{error}");
                let core = DenseCore::resolve(&catalog, &view, &with_fp8, &shape(gpus), precision).unwrap();
                let before = DenseCore::resolve(&old, &old_view, &with_fp8, &shape(gpus), precision).unwrap();
                let added = core.programs.difference(&before.programs).cloned().collect::<BTreeSet<_>>();
                assert_eq!(added, ["m64", "m64_live", "m4096_static"].map(|stage| format!("native_attention_n{}_k4096_{stage}", 8192 / gpus)).into(), "{case}");
                for (gpu, (card, before)) in core.cards.iter().zip(&before.cards).enumerate() {
                    assert_eq!((card.fp8.len(), card.fp8_scratch, card.half_bytes()), (count, 256, 2), "{case}");
                    assert_eq!((before.fp8.len(), before.fp8_scratch, before.half_bytes()), (0, 0, 2), "{case}");
                    // The other matrices as before; only their place in the smaller file differs.
                    let staged = |card: &DenseCard| card.staging.iter().map(|part| (part.record_name.clone(), part.marker, part.local_shape, part.output_bands.clone(), part.resident_bytes)).collect::<Vec<_>>();
                    assert_eq!(staged(card), staged(before), "{case}");
                    assert_eq!((&card.stacks, card.joined_bytes), (&before.stacks, before.joined_bytes), "{case}");
                    // What the card is charged for a matrix is what is read for it.
                    let stored = |name: &str| catalog.part(&view, name).unwrap().byte_length as usize;
                    for (name, extent) in card.arena.views() {
                        let matrix = name.strip_suffix("_scale_inv").unwrap_or(name);
                        let wanted = if names.contains(matrix) { stored(name) / gpus } else { before.arena.view(name).unwrap().bytes() };
                        assert_eq!(extent.bytes(), wanted, "{case}, card {gpu}: {name}");
                    }
                    assert_eq!(card.arena.views().len(), before.arena.views().len() + count);
                    assert_eq!(before.arena.view_bytes() - card.arena.view_bytes(), count * (8192 * 4096 - 64 * 32 * 4) / gpus, "{case}");
                }
            }
        }

        // The planner a user calls: a layer more on the card of 1 RTX + 2 Sparks.
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let host = SimulatedHost::raptor();
        let (gated, gated_programs) = build(&kda_gate);
        for path in [&programs, &gated_programs] { std::fs::write(path, serde_json::to_vec(&with_fp8).unwrap()).unwrap(); }
        let held = [(&plain, &programs), (&gated, &gated_programs)].map(|(dir, programs)| {
            let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
            let report = input.plan(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(2),
                vision: MediaMode::Auto,
                layout: Some(LayoutOptions { host_memory: Some(host.host_ram), rtx_bytes: vec![101_973_278_720], spark_bytes: 115 << 30,
                    workspace_manifest: Some(programs.clone()), pool_tokens: Some(1 << 20), ..Default::default() }),
                ..Default::default()
            }).unwrap();
            assert!(report.fits && report.placement_supported, "{:?}", report.hints);
            report.solver_placement.unwrap().onboard_layers
        });
        assert!(held[1] > held[0], "{held:?}");
    }

    /// What no program runs in FP8, or what names its scales in another way, is refused with its name.
    #[test]
    fn fp8_with_block_scales_is_for_the_gates_of_kda_only() {
        let refuse = |fp8: &dyn Fn(&str) -> bool, edit: &dyn Fn(&mut Value), wanted: &str| {
            let dir = tempfile::tempdir().unwrap();
            write_gated_package(dir.path(), |_| "fq6", |_| "fq4", fp8, edit);
            let error = match CheckpointView::select(dir.path(), CoreView::Original) {
                Ok(view) => Catalog::open(&view).map(|_| ()).expect_err(wanted),
                Err(error) => error,
            };
            assert!(format!("{error:#}").contains(wanted), "{error:#}\nwithout: {wanted}");
        };
        const GATE: &str = "model.layers.5.attention.f_proj.weight";
        const FREE: &str = "model.layers.5.attention.g_proj.weight";
        let gate = |name: &str| name == GATE;
        refuse(&gate, &|root| root["meta"]["required_features"] = json!(["exact_block_float", "unheard_of"]), "unsupported required_features");
        refuse(&gate, &|root| root["meta"]["required_features"] = json!([]), "block_float without");
        // Another matrix with scales as they should be.
        const BETA: &str = "model.layers.5.attention.b_proj.weight";
        refuse(&|name| name == GATE || name == BETA, &|_| {}, &format!("{BETA}: Ling-3.3-flash has no program for this tensor stored as BlockFloat"));
        // FP8 without the key that says where its scales are.
        refuse(&|name| name == GATE || name == FREE, &|root| { root["tensors"][FREE].as_object_mut().unwrap().remove("block_float"); },
            &format!("{FREE}: expected Bf16, found F8E4M3"));
        // The scales under another name than the vendor's.
        refuse(&gate, &|root| {
            let tensors = root["tensors"].as_object_mut().unwrap();
            let scales = tensors.remove(&catalog::scale_name(GATE)).unwrap();
            tensors.insert("scales".into(), scales);
            tensors[GATE]["block_float"]["scale"] = json!("scales");
        }, "its block scales are in scales");
        // Scales that belong to no matrix.
        refuse(&gate, &|root| {
            let mut other = root["tensors"][GATE].clone();
            other["shape"] = json!([8192, 4096]);
            root["tensors"].as_object_mut().unwrap().remove(GATE);
            root["tensors"]["model.layers.5.attention.x_proj.weight"] = other;
        }, "x_proj.weight is not a tensor of Ling-3.3-flash");
    }

    #[test]
    fn planner_2bpw_zero_spark_2rtx_and_ep1_tp1() {
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let host = SimulatedHost::raptor();
        let dir = tempfile::tempdir().unwrap();
        let programs = write_planner_inputs(dir.path(), full_dense_ladder_code, expert_code_2bpw);
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let cp = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();

        // 1. 2bpw on 0 Sparks / 2x RTX PRO 6000 (all 68 routed layers local + vision on GPU 0).
        let options = PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(0),
            vision: MediaMode::Auto,
            layout: Some(LayoutOptions {
                host_memory: Some(host.host_ram),
                rtx_bytes: vec![96 << 30; 2],
                workspace_manifest: Some(programs.clone()),
                context_tokens: 32768,
                concurrency: 8,
                ..Default::default()
            }),
            ..Default::default()
        };
        let report = input.plan(&options).unwrap();
        assert!(report.fits && report.placement_supported, "2bpw 0-Spark 2xRTX refused: {:?}", report.hints);
        assert_eq!(report.solver_placement.as_ref().unwrap().onboard_layers, 68);
        for dev in &report.memory_layout.as_ref().unwrap().devices {
            assert!(dev.items.iter().all(|i| i.group != "other"), "found forbidden 'other' scope on {:?}", dev.name());
        }

        // Verify 0-Spark gather + admit_by_route run cleanly (no Sparks required, per T7 §1.5!).
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let fitq_catalog_err = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
            &view,
            &FAMILIES,
        )
        .unwrap_err()
        .to_string();
        assert!(
            fitq_catalog_err.contains("Ling-3.3-flash FITQ 2.0") && !fitq_catalog_err.contains("Ling-3.2-flash"),
            "unexpected FITQ generic catalog error: {fitq_catalog_err}"
        );
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        let launch = Launch::open(
            &view,
            catalog,
            &LaunchRequest {
                purpose: Purpose::Plan,
                programs: &programs,
                sms: &[188, 188],
                sparks: 0,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        let inputs = admission::gather(&admission::FactsRequest {
            checkpoint: &cp,
            launch: &launch,
            cards: admission::Cards::Planned(vec![96 << 30; 2]),
            sparks: Vec::new(),
            explicit_context: false,
            pool_tokens: None,
            target_pool_tokens: Some(2_097_152),
            vision: MediaMode::Auto,
            vision_replicas: 1,
            media_cache_bytes: None,
            host: host.host_ram,
            host_cache_bytes: Some(0),
            prefix_entries: 0,
            prefix_mark_budget: 0,
            prefix_slots: None,
            prefix_min_tokens: None,
            replies: Default::default(),
            decode_graphs: true,
            expert_usage: false,
            resident_weight_limit: None,
            draft: None,
            kv_tier: Default::default(),
        })
        .unwrap();
        assert!(!inputs.weight_load.is_empty());
        // Verify planned logical allocation bytes match CacheLayout::bytes / index_bytes / pool_logical_bytes
        // to the exact byte at multiple explicit pool sizes (#45725).
        for pool_tokens in [32_768u64, 65_536, 131_072] {
            let mut pinned = inputs.clone();
            pinned.pool_facts.requested = Some(pool_tokens);
            pinned.pool = cuteafd_loader_placement::placement::prepare_pool(pinned.pool_facts.clone()).unwrap();
            let req = pinned.request(Default::default(), Default::default());
            let admitted = pinned.admit(req).unwrap();
            let pages = (admitted.solved.pool_tokens / 64) as usize;
            for gpu in 0..2 {
                let expected = pinned.cache(gpu, pages).unwrap();
                let find = |suffix: &str| {
                    let id = format!("ling33.cache.{gpu}.{suffix}");
                    admitted
                        .solved
                        .facts
                        .allocations
                        .iter()
                        .find(|a| a.id == id)
                        .unwrap_or_else(|| panic!("missing planned allocation {id}"))
                        .bytes
                };
                let rounded = |bytes: usize| {
                    cuteafd_loader_placement::placement::planner::sm120_request_backing(bytes as u64).unwrap()
                };
                assert_eq!(find("kv"), rounded(expected.bytes().unwrap()), "gpu={gpu} pool={pool_tokens}");
                assert_eq!(find("index"), rounded(expected.index_bytes().unwrap()), "gpu={gpu} pool={pool_tokens}");
                assert_eq!(
                    find("index_pages"),
                    rounded(expected.pool_logical_bytes().unwrap()),
                    "gpu={gpu} pool={pool_tokens}"
                );
                assert_eq!(
                    find("index_pages.upload"),
                    expected.pool_logical_bytes().unwrap() as u64,
                    "gpu={gpu} pool={pool_tokens}"
                );
            }
        }
        let transferred = admission::admit_by_route(&launch, &inputs, Default::default(), Default::default()).unwrap();
        assert_eq!(transferred.placement.onboard_layers, 68);

        // The two cards of job #38962 as its server sampled them: the tables plan a larger pool than that sample gives,
        // the plan command does not.
        let sample = |rank: usize, total: u64, free: u64| format!(
            "runtime inventory device={rank} family=\"ling33\" total_bytes={total} free_bytes={free} sms=188 phase=PreWeight\n\
             loaded code reserved beside admission device={rank} family=\"ling33\" pending_bytes=71303168\n");
        let log = sample(0, 101_973_491_712, 101_278_023_680) + &sample(1, 101_970_345_984, 101_266_489_344);
        let pool = |sampled: bool| {
            let mut options = options.clone();
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![101_973_491_712, 101_970_345_984];
            layout.card_memory_samples = sampled.then(||
                cuteafd_loader_plan::plan::card_memory::CardMemorySamples::parse_log("server.log", &log).unwrap());
            let report = input.plan(&options).unwrap();
            assert!(report.fits, "{:?}", report.hints);
            assert_eq!(report.card_memory_sample.is_some(), sampled);
            report.solver_placement.unwrap().pool_tokens
        };
        let (tables, server) = (pool(false), pool(true));
        let command = cuteafd_core::memory_policy::MemoryPolicy { unsampled_cards: true, ..Default::default() }.scoped(|| pool(false));
        assert!(command <= server && server < tables, "command {command}, server {server}, tables {tables}");

        // 2. 2bpw also fits 1xRTX + 1 Spark (EP1xTP1)!
        let ep1tp1 = input
            .plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 1 },
                vision: MediaMode::Auto,
                layout: Some(LayoutOptions {
                    host_memory: Some(host.host_ram),
                    rtx_bytes: vec![96 << 30],
                    workspace_manifest: Some(programs),
                    context_tokens: 32768,
                    concurrency: 8,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        assert!(ep1tp1.fits && ep1tp1.placement_supported, "2bpw 1xRTX+1Sp refused: {:?}", ep1tp1.hints);
    }

    /// A plan with the cards of an earlier start has their budgets and the code that start had yet to load, as the server's
    /// [`admission::Cards::Measured`]; without a sample, or with one that lacks the code, nothing passes for measured.
    #[test]
    fn a_sample_of_an_earlier_start_is_what_the_plan_counts_with() {
        use cuteafd_core::memory_layout::DeviceKind;
        use cuteafd_loader_plan::plan::card_memory::CardMemorySamples;
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        const TOTAL: u64 = 101_973_491_712;
        let dir = tempfile::tempdir().unwrap();
        let programs = write_planner_inputs(dir.path(), full_dense_ladder_code, expert_code_2bpw);
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let log = |free: [u64; 2], pending: Option<u64>| (0..2).map(|gpu| {
            let sample = format!("INFO inv: runtime inventory device={gpu} family=\"ling33\" total_bytes={TOTAL} free_bytes={} sms=188 phase=PreWeight\n", free[gpu]);
            let code = pending.map(|bytes| format!("INFO inv: loaded code reserved beside admission device={gpu} family=\"ling33\" pending_bytes={bytes}\n"));
            sample + &code.unwrap_or_default()
        }).collect::<String>();
        let plan = |log: Option<String>| input.plan(&PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(0),
            vision: MediaMode::Off,
            layout: Some(LayoutOptions {
                host_memory: Some(SimulatedHost::raptor().host_ram),
                // What the launcher asks for may be more than the cards have.
                rtx_bytes: vec![96 << 30; 2],
                workspace_manifest: Some(programs.clone()),
                context_tokens: 32768,
                concurrency: 8,
                card_memory_samples: log.map(|log| CardMemorySamples::parse_log("server.log", &log).unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        });
        const FREE: [u64; 2] = [101_292_703_744, 101_100_000_000];
        const PENDING: u64 = 71_303_168;
        let measured = plan(Some(log(FREE, Some(PENDING)))).unwrap();
        assert!(measured.fits, "{:?}", measured.hints);
        assert!(measured.card_memory_sample.as_ref().unwrap().contains("family ling33"));
        let ledger = measured.phase_ledger.as_ref().unwrap();
        let cards = measured.memory_layout.as_ref().unwrap().devices.iter().filter(|device| device.kind == DeviceKind::Rtx).collect::<Vec<_>>();
        for gpu in 0..2 {
            assert_eq!((ledger.budgets[gpu].physical_bytes, cards[gpu].capacity_bytes), (TOTAL, TOTAL));
        }
        // The code still to load and the memory in use elsewhere are both taken from the pool.
        let pool = |log| plan(Some(log)).unwrap().solver_placement.unwrap().pool_tokens;
        let full = measured.solver_placement.as_ref().unwrap().pool_tokens;
        assert!(pool(log(FREE, Some(PENDING + (2 << 30)))) < full && pool(log(FREE.map(|free| free - (2 << 30)), Some(PENDING))) < full);

        let planned = plan(None).unwrap();
        assert!(planned.card_memory_sample.is_none() && planned.phase_ledger.as_ref().unwrap().budgets[0].physical_bytes == 96 << 30);
        let error = plan(Some(log(FREE, None))).err().expect("a sample without the code to load").to_string();
        assert!(error.contains("missing 'loaded code reserved beside admission'"), "{error}");
    }

    #[test]
    fn planner_4bpw_any_spark_split_shortfall_and_nine_spark_refusal() {
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let host = SimulatedHost::raptor();
        let dir = tempfile::tempdir().unwrap();
        let programs = write_planner_inputs(dir.path(), dense_code_4bpw, expert_code_4bpw);
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();

        // 1. 4bpw (~264 GiB) exceeds 1xRTX (96 GiB) + 1 Spark (128 GiB) -> reports clean Shortfall naming spark0.
        let too_small = input
            .plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 1 },
                vision: MediaMode::Auto,
                layout: Some(LayoutOptions {
                    host_memory: Some(host.host_ram),
                    rtx_bytes: vec![96 << 30],
                    workspace_manifest: Some(programs.clone()),
                    context_tokens: 32768,
                    concurrency: 8,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        assert!(!too_small.fits, "4bpw must not falsely fit 1xRTX+1Sp");
        assert!(too_small.hints.iter().any(|h| h.what.contains("spark0")));

        // 2. 4bpw fits 1xRTX+2Sp (EP1xTP2) and 2xRTX+4Sp (EP2xTP2) with Spark-first vision & exact CSA owners.
        for (gpus, sparks) in [(1usize, 2usize), (2, 4)] {
            let options = PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: sparks },
                vision: MediaMode::Auto,
                layout: Some(LayoutOptions {
                    host_memory: Some(host.host_ram),
                    rtx_bytes: vec![96 << 30; gpus],
                    workspace_manifest: Some(programs.clone()),
                    context_tokens: 32768,
                    concurrency: 8,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let report = input
                .plan(&options)
                .unwrap_or_else(|e| panic!("{gpus}xRTX+{sparks}Sp failed: {e:#}"));
            assert!(report.fits && report.placement_supported, "{gpus}xRTX+{sparks}Sp refused: {:?}", report.hints);
            let ml = report.memory_layout.as_ref().unwrap();
            for dev in &ml.devices {
                assert!(dev.items.iter().all(|i| i.group != "other"), "{gpus}xRTX+{sparks}Sp found 'other'");
            }
            let rtx0 = ml
                .devices
                .iter()
                .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx && d.index == 0)
                .unwrap();
            assert!(rtx0.items.iter().any(|i| i.group.contains("8448 B/page")));
            assert!(rtx0.items.iter().any(|i| i.group.contains("1680 B/slot")));
            assert!(rtx0.items.iter().any(|i| i.group.contains("pool logical")));
            assert!(
                ml.devices
                    .iter()
                    .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
                    .any(|d| d.items.iter().any(|i| i.group.contains("vision"))),
                "{gpus}xRTX+{sparks}Sp should place vision Spark-first under VISION=auto"
            );
            // #4984 Finding 10: ExpertContract & DeploymentSpec name BOTH unclamped and clamp10 Spark packages.
            let view_pkg = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let routed_progs = Catalog::open(&view_pkg).unwrap().routed_programs(&view_pkg).unwrap();
            let unclamped_pkg = routed::package_name(ActivationClass::Unclamped, routed_progs);
            let clamp10_pkg = routed::package_name(ActivationClass::Clamp10, routed_progs);
            let expected_unclamped =
                unclamped_pkg.replacen("exl3-ling33_unclamped-", "ling33_unclamped:exl3-", 1);
            let expected_clamp10 =
                clamp10_pkg.replacen("exl3-ling33_clamp10-", "ling33_clamp10:exl3-", 1);
            let contract = report.experts.as_ref().expect("4bpw plan must emit ExpertContract");
            assert_eq!(
                contract.package,
                format!("{expected_unclamped} + {expected_clamp10}"),
                "ExpertContract.package must name both activation packages"
            );
            let deploy_opts = cuteafd_loader_plan::plan::deployment::DeploymentOptions {
                rtx_gpus: gpus,
                speculator: "off".into(),
                ..Default::default()
            };
            let deployment =
                cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &deploy_opts).unwrap();
            assert!(
                deployment
                    .artifact_requirements
                    .spark_packages
                    .contains_key(&format!("exl3/{unclamped_pkg}"))
                    && deployment
                        .artifact_requirements
                        .spark_packages
                        .contains_key(&format!("exl3/{clamp10_pkg}")),
                "DeploymentSpec.spark_packages must require both activation packages: {:?}",
                deployment.artifact_requirements.spark_packages.keys().collect::<Vec<_>>()
            );
        }

        // #45770: Spark-placed vision decodes `fq6` on that Spark's unified memory (NOT coordinator HOST),
        // while RTX-placed vision keeps `vision Bf16Rows host decode` on coordinator HOST.
        let view_vis = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog_vis = Arc::new(Catalog::open(&view_vis).unwrap());
        let launch_vis = Launch::open(
            &view_vis,
            catalog_vis.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188],
                sparks: 2,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        let cp_vis = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let solve_vision = |mode: MediaMode| {
            let inputs = admission::gather(&admission::FactsRequest {
                checkpoint: &cp_vis,
                launch: &launch_vis,
                cards: admission::Cards::Planned(vec![96 << 30]),
                sparks: vec![128 << 30; 2],
                explicit_context: false,
                pool_tokens: None,
                target_pool_tokens: Some(2_097_152),
                vision: mode,
                vision_replicas: 1,
                media_cache_bytes: Some(256 << 20),
                host: host.host_ram,
                host_cache_bytes: Some(0),
                prefix_entries: 64,
                prefix_mark_budget: 0,
                prefix_slots: None,
                prefix_min_tokens: None,
                replies: Default::default(),
                decode_graphs: true,
                expert_usage: false,
                resident_weight_limit: None,
                draft: None,
                kv_tier: Default::default(),
            })
            .unwrap();
            let req = inputs.request(cuteafd_loader_placement::placement::Onboard::Auto, Default::default());
            inputs.admit(req).unwrap()
        };
        let spark_vis = solve_vision(MediaMode::Auto);
        assert!(
            spark_vis.solved.facts.allocations.iter().any(|a| {
                a.id.ends_with(".decode")
                    && matches!(a.location.device, cuteafd_loader_placement::placement::planner::Device::Spark(_))
                    && a.group == "vision Bf16Rows host decode"
            }) && !spark_vis.solved.facts.allocations.iter().any(|a| {
                a.location == cuteafd_loader_placement::placement::planner::Location::HOST
                    && a.group == "vision Bf16Rows host decode"
            }),
            "VISION=auto (Spark-placed) must charge vision Bf16Rows host decode on Spark, not coordinator HOST"
        );
        let rtx_vis = solve_vision(MediaMode::Rtx(None));
        assert!(
            rtx_vis.solved.facts.allocations.iter().any(|a| {
                a.location == cuteafd_loader_placement::placement::planner::Location::HOST
                    && a.group == "vision Bf16Rows host decode"
            }) && !rtx_vis.solved.facts.allocations.iter().any(|a| {
                matches!(a.location.device, cuteafd_loader_placement::placement::planner::Device::Spark(_))
                    && a.group == "vision Bf16Rows host decode"
            }),
            "VISION=rtx must charge vision Bf16Rows host decode on coordinator HOST, not Spark"
        );

        // #45767 / #45787: CardExperts and SparkCharge workspaces follow exact bound activation packages:
        // - cards: held <= 60 binds [Unclamped] (1 pkg), held >= 61 binds [Unclamped, Clamp10] (2 pkgs: +private owners)
        // - Sparks: held <= 59 binds [Unclamped, Clamp10] (2 pkgs), held >= 60 binds [Clamp10] (1 pkg)
        let view_ws = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog_ws = Arc::new(Catalog::open(&view_ws).unwrap());
        let launch_ws = Launch::open(
            &view_ws,
            catalog_ws.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188, 188],
                sparks: 4,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        let card_pkgs = launch_ws.bank.fitq().unwrap().card_packages(&catalog_ws.cfg);
        let spark_pkgs = launch_ws.bank.fitq().unwrap().spark_packages(&catalog_ws.cfg, 0);
        cuteafd_core::ExpertPackage::check_cover(&card_pkgs, &launch_ws.order()).unwrap();
        cuteafd_core::ExpertPackage::check_cover(&spark_pkgs, &launch_ws.order()).unwrap();
        let card_experts = launch_ws.card_experts().unwrap();
        assert_eq!(card_experts.workspace[0], card_experts.workspace[59]); // held=1..=60 all bind [Unclamped] only
        assert!(
            card_experts.workspace[60][0] > card_experts.workspace[59][0],
            "held=61 must add Clamp10 private workspace above held=60 ({} vs {})",
            card_experts.workspace[60][0],
            card_experts.workspace[59][0]
        );
        assert_eq!(card_experts.workspace[60][1], card_experts.workspace[59][1]); // one shared output buffer
        assert_eq!(card_experts.workspace[60], card_experts.workspace[67]); // held=61..=68 all bind both packages
        assert!(card_experts.scratch[60].len() > card_experts.scratch[59].len());
        let spark_charges = launch_ws.spark_charges().unwrap();
        assert_eq!(spark_charges[0][0].owners, spark_charges[59][0].owners); // Sparks hold both classes for held=0..=59
        assert!(
            spark_charges[59][0].owners > spark_charges[60][0].owners,
            "Sparks at held=59 (2 packages) must charge more workspace than held=60 (Clamp10 only): {} vs {}",
            spark_charges[59][0].owners,
            spark_charges[60][0].owners
        );
        assert_eq!(spark_charges[60][0].owners, spark_charges[67][0].owners); // held=60..=67 Sparks hold [Clamp10] only

        // 3. Odd & EPxTP Spark counts (3, 5, 6, 7, 8) all plan cleanly under gcd(N, 10) (#1505);
        //    9 Sparks fails closed in both PlanInput::plan and Launch::open.
        for (sparks, want_ep, want_tp) in [(3usize, 3usize, 1usize), (5, 1, 5), (6, 3, 2), (7, 7, 1), (8, 4, 2)] {
            let rep = input.plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: sparks },
                spark_budget_bytes: Some(128 << 30),
                layout: Some(LayoutOptions {
                    host_memory: Some(host.host_ram),
                    rtx_bytes: vec![96 << 30; 2],
                    workspace_manifest: Some(programs.clone()),
                    context_tokens: 32768,
                    concurrency: 8,
                    ..Default::default()
                }),
                ..Default::default()
            }).unwrap_or_else(|e| panic!("Ling-3.3 {sparks} Sparks failed: {e:#}"));
            let inv = rep.fitq2.as_ref().unwrap();
            assert_eq!((inv.routed_ep, inv.routed_tp), (want_ep, want_tp), "{sparks} Sparks");
            assert!(rep.fits && rep.placement_supported, "{sparks} Sparks: {:?}", rep.hints);
            let mem = rep.memory_layout.as_ref().expect("memory layout");
            assert!(mem.devices.iter().all(|d| d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other"))),
                "{sparks} Sparks non-zero other_bytes");
        }
        let bad9 = input.plan(&PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 9 },
            layout: Some(LayoutOptions {
                host_memory: Some(host.host_ram),
                rtx_bytes: vec![96 << 30; 2],
                workspace_manifest: Some(programs.clone()),
                context_tokens: 32768,
                concurrency: 8,
                ..Default::default()
            }),
            ..Default::default()
        });
        let err9 = format!("{:#}", bad9.unwrap_err());
        assert!(err9.contains("invalid spark ranks: 9"), "9-Spark FITQ 2.0 plan refusal mismatch: {err9}");
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        // Independent (world, local_width, compiled_experts) table pinned directly from
        // python/tools/aot/package_exl3_aot.py::profiles_for_role("spark", "ling33_{unclamped,clamp10}", codebook="fitq")
        // so Launch::open validates real on-disk manifests rather than reusing Rust's ep_tp/compiled_experts helpers.
        const PACKAGER_NEW_SPARK_LAYOUTS: [(usize, usize, usize); 5] = [
            (3, 1280, 171),
            (5, 256, 512),
            (6, 640, 171),
            (7, 1280, 74),
            (8, 640, 128),
        ];
        let routed_programs = catalog.routed_programs(&view).unwrap();
        write_routed_spark_manifests_independent(
            programs.parent().unwrap(),
            routed_programs,
            &PACKAGER_NEW_SPARK_LAYOUTS,
            true,
        );
        for &(sparks, expected_width, expected_experts) in &PACKAGER_NEW_SPARK_LAYOUTS {
            let ok_launch = Launch::open(
                &view,
                catalog.clone(),
                &LaunchRequest {
                    purpose: Purpose::Serve,
                    programs: &programs,
                    sms: &[188, 188],
                    sparks,
                    drafts: false,
                    kv_cache: MlaKvLayout::Fp8,
                    kda_state: KdaState::F32,
                    decode_rows: 64,
                    prefill_rows: 4096,
                    waves: 1,
                    context: 32768,
                    sequences: 8,
                    prefill: fitq_prefill::Request::Auto,
                    decode: fitq_decode::Request::AUTO,
                },
            )
            .unwrap_or_else(|e| {
                panic!(
                    "{sparks}-Spark Ling-3.3 launch (width={expected_width}, experts={expected_experts}) failed: {e:#}"
                )
            });
            assert_eq!(ok_launch.bank.sparks(), sparks);
            assert!(
                ok_launch.bank.fitq().expect("fitq bank").sparks_installed,
                "{sparks}-Spark launch must actually validate installed tp{sparks}-rank* manifests"
            );
        }
        // Negative control: tampering a shipped manifest's compiled expert count must fail closed in Launch::open.
        let tampered_dir = programs
            .parent()
            .unwrap()
            .join("exl3")
            .join(routed::package_name(ActivationClass::Unclamped, routed_programs))
            .join("tp3-rank0")
            .join(routed::PROGRAMS.export(64));
        let tampered_manifest = tampered_dir.join("v41_exl3.json");
        let mut bad_json: Value =
            serde_json::from_slice(&std::fs::read(&tampered_manifest).unwrap()).unwrap();
        assert_eq!(bad_json["intermediate"], 1280);
        assert_eq!(bad_json["experts"], 171);
        bad_json["experts"] = json!(170);
        std::fs::write(&tampered_manifest, serde_json::to_vec(&bad_json).unwrap()).unwrap();
        let err_mismatch = Launch::open(
            &view,
            catalog.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188, 188],
                sparks: 3,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap_err();
        let err_mismatch = format!("{err_mismatch:#}");
        let tampered_path = tampered_manifest.display().to_string();
        assert!(
            err_mismatch.contains(&tampered_path)
                && err_mismatch.contains("geometry mismatch")
                && err_mismatch.contains("E=171"),
            "tampered 3-Spark manifest must fail closed with path + geometry mismatch + E=171: {err_mismatch}"
        );
        let bad9_launch = format!(
            "{:#}",
            Launch::open(
                &view,
                catalog,
                &LaunchRequest {
                    purpose: Purpose::Serve,
                    programs: &programs,
                    sms: &[188, 188],
                    sparks: 9,
                    drafts: false,
                    kv_cache: MlaKvLayout::Fp8,
                    kda_state: KdaState::F32,
                    decode_rows: 64,
                    prefill_rows: 4096,
                    waves: 1,
                    context: 32768,
                    sequences: 8,
                    prefill: fitq_prefill::Request::Auto,
                    decode: fitq_decode::Request::AUTO,
                },
            )
            .unwrap_err()
        );
        assert!(
            bad9_launch.contains("not on 9"),
            "9-Spark FITQ 2.0 launch refusal mismatch: {bad9_launch}"
        );
    }

    #[test]
    fn tp2_peer_bf16_exact_owner_ids_no_hops_full_scale_1m_and_refusals() {
        use cuteafd_loader_placement::placement::planner::Location;
        use cuteafd_loader_placement::serving_capacity::{peer_wait_diagnostics, PeerStorageLayout};

        let dir = tempfile::tempdir().unwrap();
        let programs = write_planner_inputs(dir.path(), dense_code_4bpw, expert_code_4bpw);
        let cp = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        let host = SimulatedHost::raptor();

        // 1. Two cards (2xRTX + 4 Sparks): assert peer slot = rows * 4096 * 2 (BF16), zero `ling33.hops.*`,
        //    and exact expected set of `ling33.*` device owners on card 0 and card 1 (#45838).
        let launch_tp2 = Launch::open(
            &view,
            catalog.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188, 188],
                sparks: 4,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        let inputs_tp2 = admission::gather(&admission::FactsRequest {
            checkpoint: &cp,
            launch: &launch_tp2,
            cards: admission::Cards::Planned(vec![96 << 30; 2]),
            sparks: vec![128 << 30; 4],
            explicit_context: false,
            pool_tokens: Some(32768),
            target_pool_tokens: Some(32768),
            vision: MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            host: host.host_ram,
            host_cache_bytes: Some(0),
            prefix_entries: 64,
            prefix_mark_budget: 0,
            prefix_slots: Some(8),
            prefix_min_tokens: None,
            replies: Default::default(),
            decode_graphs: true,
            expert_usage: false,
            resident_weight_limit: None,
            draft: None,
            kv_tier: Default::default(),
        })
        .unwrap();
        let admitted_tp2 = inputs_tp2
            .admit(inputs_tp2.request(
                cuteafd_loader_placement::placement::Onboard::Layers(0),
                Default::default(),
            ))
            .unwrap();
        let expected_peer = PeerStorageLayout::new(2, 4096 * 4096 * 2, peer_wait_diagnostics()).unwrap();
        assert!(
            !admitted_tp2
                .solved
                .facts
                .allocations
                .iter()
                .any(|a| a.id.starts_with("ling33.hops.")),
            "engine has no dedicated ling33.hops.* buffers"
        );
        for gpu in 0..2usize {
            let loc = Location::coordinator(gpu as u8);
            for slot in ["recv.0", "recv.1"] {
                let id = format!("ling33.peer.{gpu}.{slot}");
                let alloc = admitted_tp2
                    .solved
                    .facts
                    .allocations
                    .iter()
                    .find(|a| a.id == id && a.location == loc)
                    .unwrap_or_else(|| panic!("missing {id}"));
                assert_eq!(alloc.bytes, expected_peer.receive_bytes as u64, "{id} must be BF16 (rows*4096*2)");
            }
            // Exact set of root (non-view) `ling33.*` device owner IDs on card `gpu` (with held=0).
            let actual_roots: BTreeSet<String> = admitted_tp2
                .solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.location == loc && a.view.is_none() && a.id.starts_with("ling33."))
                .map(|a| a.id.clone())
                .collect();
            let mut expected_roots: BTreeSet<String> = [
                format!("ling33.dense.{gpu}.scratch"),
                format!("ling33.dense.{gpu}.joined"),
                format!("ling33.scratch.{gpu}"),
                format!("ling33.r{gpu}.kda.state"),
                format!("ling33.r{gpu}.kda.conv"),
                format!("ling33.r{gpu}.csa.tails"),
                format!("ling33.r{gpu}.kda.replay"),
                format!("ling33.r{gpu}.csa.replay"),
                format!("ling33.r{gpu}.marks"),
                format!("ling33.peer.{gpu}.recv.0"),
                format!("ling33.peer.{gpu}.recv.1"),
                format!("ling33.peer.{gpu}.control"),
                format!("ling33.peer.{gpu}.abort"),
                format!("ling33.step.{gpu}"),
                format!("ling33.wave.{gpu}.decode"),
                format!("ling33.wave.{gpu}.prefill.0"),
                format!("ling33.weights.{gpu}"),
                format!("ling33.cache.{gpu}.kv"),
                format!("ling33.cache.{gpu}.index"),
                format!("ling33.cache.{gpu}.index_pages"),
            ]
            .into_iter()
            .collect();
            if expected_peer.progress_bytes > 0 {
                expected_roots.insert(format!("ling33.peer.{gpu}.progress"));
            }
            if gpu == 0 {
                for rank in 0..4usize {
                    expected_roots.insert(format!("ling33.spark.intake.rank.{rank}.storage"));
                }
                // Card 0 holds no head_scratch for Decoded plain8 head; confirm exact match either way.
                if let Some(hs) = &launch_tp2.dense.cards[0].head_scratch {
                    for (name, _) in hs.storage().unwrap().owners {
                        expected_roots.insert(format!("ling33.head.0.scratch.{}", name.replace(' ', "_")));
                    }
                }
            }
            assert_eq!(actual_roots, expected_roots, "card {gpu} exact ling33.* root owner ID mismatch");
        }

        // #45909: TP2 mark slot count uses sum-over-cards mark bytes (273,546,000 B):
        // 2 marks with host cache on, 7 marks (not 15) under the default 2,048 MiB budget with host cache off.
        let gather_marks = |host_cache_bytes: Option<u64>| {
            admission::gather(&admission::FactsRequest {
                checkpoint: &cp,
                launch: &launch_tp2,
                cards: admission::Cards::Planned(vec![96 << 30; 2]),
                sparks: vec![128 << 30; 4],
                explicit_context: false,
                pool_tokens: Some(32768),
                target_pool_tokens: Some(32768),
                vision: MediaMode::Off,
                vision_replicas: 1,
                media_cache_bytes: None,
                host: host.host_ram,
                host_cache_bytes,
                prefix_entries: 64,
                prefix_mark_budget: 2 << 30,
                prefix_slots: None,
                prefix_min_tokens: None,
                replies: Default::default(),
                decode_graphs: true,
                expert_usage: false,
                resident_weight_limit: None,
                draft: None,
                kv_tier: Default::default(),
            })
            .unwrap()
        };
        let marks_host_on = gather_marks(None);
        assert_eq!(marks_host_on.mark_slots, 2, "TP2 with host cache on keeps 2 marks in flight");
        assert!(marks_host_on.host_prefix.quota_bytes > 0);
        let marks_host_off = gather_marks(Some(0));
        assert_eq!(
            marks_host_off.mark_slots, 7,
            "TP2 with host cache off and 2 GiB mark budget uses sum-over-cards (7 marks, not 15)"
        );
        assert_eq!(marks_host_off.host_prefix.quota_bytes, 0);

        // 2. Full-size launch: decode_rows=128, concurrency=64, context=1_048_576 on 2xRTX + 4 Sparks (#45838).
        let launch_1m = Launch::open(
            &view,
            catalog.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188, 188],
                sparks: 4,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 128,
                prefill_rows: 4096,
                waves: 1,
                context: 1_048_576,
                sequences: 64,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        let inputs_1m = admission::gather(&admission::FactsRequest {
            checkpoint: &cp,
            launch: &launch_1m,
            cards: admission::Cards::Planned(vec![96 << 30; 2]),
            sparks: vec![128 << 30; 4],
            explicit_context: false,
            pool_tokens: None,
            target_pool_tokens: Some(2_097_152),
            vision: MediaMode::Auto,
            vision_replicas: 1,
            media_cache_bytes: Some(256 << 20),
            host: host.host_ram,
            host_cache_bytes: Some(0),
            prefix_entries: 64,
            prefix_mark_budget: 0,
            prefix_slots: Some(8),
            prefix_min_tokens: None,
            replies: Default::default(),
            decode_graphs: true,
            expert_usage: false,
            resident_weight_limit: None,
            draft: None,
            kv_tier: Default::default(),
        })
        .unwrap();
        let admitted_1m = inputs_1m
            .admit(inputs_1m.request(
                cuteafd_loader_placement::placement::Onboard::Auto,
                Default::default(),
            ))
            .unwrap();
        assert!(
            admitted_1m.placement.pool_tokens >= 1_048_576,
            "full-size 1M context launch must admit >= 1M KV tokens, got {}",
            admitted_1m.placement.pool_tokens
        );

        // 3. Clear diagnostic refusal when concurrency > decode_rows (64 requests vs 32 decode rows).
        let bad_step_err = format!(
            "{:#}",
            StepShape {
                gpus: 2,
                gpu: 0,
                owners: MlaOwners::ByTurns,
                decode_rows: 32,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 64,
            }
            .layout(&catalog.cfg)
            .unwrap_err()
        );
        assert!(
            bad_step_err.contains("64") && bad_step_err.contains("32"),
            "concurrency > decode_rows refusal must name both 64 and 32: {bad_step_err}"
        );
        let mut bad_inputs = inputs_tp2.clone();
        bad_inputs.shape.sequences = 64;
        bad_inputs.shape.decode_rows = 32;
        let bad_place_err = format!(
            "{:#}",
            bad_inputs
                .admit(inputs_tp2.request(
                    cuteafd_loader_placement::placement::Onboard::Layers(0),
                    Default::default(),
                ))
                .unwrap_err()
        );
        assert!(
            bad_place_err.contains("64") && bad_place_err.contains("32"),
            "Ling33Inputs::check concurrency > decode_rows must name both 64 and 32: {bad_place_err}"
        );

        // 4. Undersized launch fails with clear shortfall diagnostic naming the tight device.
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let too_tight = input
            .plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 2 },
                vision: MediaMode::Off,
                layout: Some(LayoutOptions {
                    host_memory: Some(host.host_ram),
                    rtx_bytes: vec![12 << 30], // far below dense core weights + state
                    workspace_manifest: Some(programs),
                    context_tokens: 32768,
                    concurrency: 8,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        assert!(!too_tight.fits, "12 GiB RTX card must not fit Ling-3.3-flash");
        assert!(
            too_tight.hints.iter().any(|h| h.what.contains("rtx0")),
            "undersized launch must clearly name rtx0 in hints: {:?}",
            too_tight.hints
        );
    }

    /// A layer gets all its 512 experts only with the workspace and the programs for prefill (#1775). A launch that completes none
    /// pays for neither, with and without pinned layers, and every layer leaves an expert to the Sparks.
    #[test]
    fn complete_layers_bring_the_workspace_for_prefill() -> anyhow::Result<()> {
        use crate::families::ling33::{
            admission::{admit_with_boundary, gather, Cards, ExpertSwapOptions, FactsRequest, TRIED},
            launch::{Launch, LaunchRequest},
            placement::{Admitted, Ling33Inputs},
            programs::Purpose,
            routed::CardClass,
        };
        use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary};
        use cuteafd_loader_placement::placement::{expert_cache::{complete_layers, workspace_note, CacheWorkspace}, Onboard};
        const SPARKS: usize = 4;
        let dir = tempfile::tempdir()?;
        let programs = write_planner_inputs(dir.path(), dense_code_4bpw, expert_code_4bpw);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = std::sync::Arc::new(Catalog::open(&view)?);
        let open = |prefill_rows| Launch::open(&view, catalog.clone(), &LaunchRequest { purpose: Purpose::Plan, programs: &programs, sms: &[188],
            sparks: SPARKS, drafts: false, kv_cache: MlaKvLayout::Fp8, kda_state: KdaState::F32, decode_rows: 64, prefill_rows, waves: 1,
            context: 131_072, sequences: 4, prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Auto,
            decode: cuteafd_loader_placement::plan::fitq_decode::Request::AUTO });
        let launch = open(2752)?;
        let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
        let gathered = |launch: &Launch, bytes: u64| gather(&FactsRequest { checkpoint: &cuteafd_loader_placement::plan::Checkpoint::open_view(&view)?, launch,
            cards: Cards::Planned(vec![bytes]), sparks: vec![120 << 30; SPARKS], explicit_context: true, pool_tokens: Some(262_144),
            target_pool_tokens: None, vision: MediaMode::Off, vision_replicas: 1, media_cache_bytes: Some(0),
            host: cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, host_cache_bytes: Some(0), prefix_entries: 16,
            prefix_mark_budget: 0, prefix_slots: None, prefix_min_tokens: None, replies, decode_graphs: false, expert_usage: false,
            resident_weight_limit: None, draft: None, kv_tier: Default::default() });
        let on_card = |bytes| gathered(&launch, bytes);
        let admit = |inputs: &Ling33Inputs, pinned, boundary| admit_with_boundary(&launch, inputs.clone(), Onboard::Layers(pinned), replies,
            &ExpertSwapOptions { boundary, ..Default::default() }).map(|(_, admitted)| admitted);

        let (bank, decode_rows, most_rows) = (launch.bank.fitq().unwrap(), launch.shape.decode_rows, launch.shape.most_rows());
        // The bytes of the workspace and of further code, where unclamped and clamped layers run prefill programs or not.
        let taken = |rows: usize, prefills: [bool; 2]| -> anyhow::Result<([u64; 2], u64)> {
            let classes = [0, 1].map(|n| CardClass { class: ActivationClass::ALL[n], decode_only: !prefills[n] });
            Ok((bank.card_workspace_for_rows(&classes, rows)?.map(|bytes| bytes as u64), bank.further_code_bytes(&classes, rows)?))
        };
        let check = |admitted: &Admitted, rows: usize, prefills: [bool; 2], label: &str| -> anyhow::Result<()> {
            let (cache, (workspace, code)) = (admitted.partial_expert_cache.as_ref().unwrap(), taken(rows, prefills)?);
            assert_eq!((cache.workspace_rows, cache.card_workspace), (rows, workspace), "{label}");
            let held = bank.card_classes(&catalog.cfg, cache.rtx_layers.iter().map(|(layer, plan)| (*layer, plan.runs_ws_a8_prefill())));
            assert_eq!(held.iter().map(|class| !class.decode_only).collect::<Vec<_>>(), prefills, "{label}");
            let counted = admitted.solved.facts.allowances.iter().filter(|a| a.source.starts_with("ling33/further-expert-package-code"))
                .map(|a| a.bytes).sum::<u64>();
            assert_eq!(counted, code, "{label}");
            Ok(())
        };
        let on_rtx = |admitted: &Admitted| admitted.solved.phases.iter().filter(|phase| phase.budget == "rtx0")
            .map(|phase| (phase.owned + phase.opaque, phase.available)).collect::<Vec<_>>();
        let free = |admitted: &Admitted| on_rtx(admitted).into_iter().map(|(used, available)| available - used).min().unwrap();

        let big = on_card(400 << 30)?;
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let all = admit(&big, 0, boundary)?;
            let cache = all.partial_expert_cache.as_ref().unwrap();
            assert_eq!(complete_layers(&cache.plan).count(), 68, "{boundary}");
            assert!(cache.rtx_layers.iter().all(|(_, plan)| plan.resident_count() == 512 && !plan.is_partial_residency()));
            assert!(cache.online.is_none());
            check(&all, most_rows, [true; 2], &format!("{boundary}: all"))?;
            let note = workspace_note(cache);
            assert!(note.contains(&format!("for prefill: {most_rows} rows")) && note.contains("68 layers of the cache are complete"), "{note}");

            // What the last expert of every layer takes.
            let last = cache.rtx_layers.iter().map(|(_, plan)| plan.projections.iter().filter(|p| p.expert == 511)
                .map(|p| (p.tiles_bytes + p.row_scales_bytes) as u64).sum::<u64>()).collect::<Vec<_>>();
            let (largest, (used, available)) = (*last.iter().max().unwrap(), on_rtx(&all).into_iter().max().unwrap());
            // A card whose fill may take so many bytes less than all experts need. The budget keeps 0.5% of the free memory back.
            let needed = cache.plan.ledger.total_card_bytes;
            let smaller = |missing: u64| {
                let mut small = big.clone();
                let budget = small.budgets.iter_mut().find(|budget| budget.id == "rtx0").unwrap();
                budget.physical_bytes = budget.physical_bytes - available + used - needed + (needed - missing) * 1000 / 995 + 2;
                budget.logical_bytes = budget.physical_bytes;
                small
            };
            // Half of what prefill takes more on the card is missing beside those experts. The smaller workspace has room for
            // some of them, and still they stay on the Sparks.
            let [(prefill, prefill_code), (decode, decode_code)] = [taken(most_rows, [true; 2])?, taken(decode_rows, [false; 2])?];
            let extra = prefill.iter().sum::<u64>() + prefill_code - decode.iter().sum::<u64>() - decode_code;
            assert!(extra / 2 > largest, "{extra} bytes are no room for an expert of {largest}, so this shows nothing");
            let none = admit(&smaller(last.iter().sum::<u64>() + extra / 2), 0, boundary)?;
            let cache = none.partial_expert_cache.as_ref().unwrap();
            assert!(cache.plan.layers.iter().all(|layer| layer.resident_count == 511 && !layer.skip_spark_wave), "{boundary}");
            assert!(cache.rtx_layers.iter().all(|(_, plan)| plan.is_partial_residency() && !plan.runs_ws_a8_prefill()), "{boundary}");
            assert_eq!(CacheWorkspace::of(cache), CacheWorkspace::Decode, "{boundary}");
            check(&none, decode_rows, [false; 2], &format!("{boundary}: none"))?;
            if boundary == ExpertSwapBoundary::Static {
                // Without the last expert of each of the 8 clamped layers, no clamped program for prefill is bound.
                // The MiB is for what the plan counts besides the experts.
                let some = admit(&smaller(last.iter().rev().take(8).sum::<u64>() - (1 << 20)), 0, boundary)?;
                let complete = complete_layers(&some.partial_expert_cache.as_ref().unwrap().plan).collect::<Vec<_>>();
                assert_eq!(complete, (4..64).collect::<Vec<_>>());
                check(&some, most_rows, [true, false], "the unclamped layers")?;
            }

            // A pinned layer prefills with the programs of its class. Without a complete layer nobody needs those of the other, and
            // the cache has their bytes.
            let pinned = admit(&on_card(96 << 30)?, 1, boundary)?;
            let cache = pinned.partial_expert_cache.as_ref().unwrap();
            assert_eq!((cache.plan.pinned_layer_count, complete_layers(&cache.plan).count()), (1, 0));
            check(&pinned, most_rows, [true, false], &format!("{boundary}: one pinned"))?;
            let saved = taken(most_rows, [true; 2])?.0.iter().sum::<u64>() + prefill_code
                - taken(most_rows, [true, false])?.0.iter().sum::<u64>() - taken(most_rows, [true, false])?.1;
            let filled = cache.plan.ledger.total_card_bytes;
            let left = (free(&pinned) + filled) * 995 / 1000 - filled;
            assert!(saved > 2 * largest, "{saved} bytes are no experts of {largest}, so this shows nothing");
            assert!(left < 2 * largest, "{boundary}: the fill left {left} bytes, room for experts of {largest}");

            // Without a complete layer the launch is solved again only if that saves something. Split layers need the workspace and
            // the programs for prefill of both packages anyway.
            for (on_card_too, tried) in [(ExpertPrefillOnCard::None, &[CacheWorkspace::Prefill, CacheWorkspace::Decode][..]),
                (ExpertPrefillOnCard::All, &[CacheWorkspace::Prefill])] {
                for whole in [0, 1] {
                    TRIED.take();
                    let (_, admitted) = admit_with_boundary(&launch, on_card(96 << 30)?, Onboard::Layers(whole), replies,
                        &ExpertSwapOptions { boundary, prefill_on_card: on_card_too, ..Default::default() })?;
                    let cache = admitted.partial_expert_cache.as_ref().unwrap();
                    assert_eq!(complete_layers(&cache.plan).count(), 0);
                    assert_eq!(TRIED.take(), tried, "{boundary}, {on_card_too}, {whole} pinned");
                    let prefills = whole > 0 || on_card_too == ExpertPrefillOnCard::All;
                    assert_eq!(CacheWorkspace::of(cache) == CacheWorkspace::Prefill, prefills, "{boundary}, {on_card_too}, {whole} pinned");
                }
            }
        }

        // Complete layers prefill on the card also where a prefill unit has no more rows than a decode step.
        let small = open(64)?;
        assert_eq!(small.shape.most_rows(), decode_rows);
        let (_, all) = admit_with_boundary(&small, gathered(&small, 400 << 30)?, Onboard::Layers(0), replies,
            &ExpertSwapOptions { boundary: ExpertSwapBoundary::Static, ..Default::default() })?;
        let note = workspace_note(all.partial_expert_cache.as_ref().unwrap());
        assert!(note.contains("for prefill: 64 rows") && note.contains("68 layers of the cache are complete"), "{note}");
        Ok(())
    }

    #[test]
    fn expert_paging_admission_and_plan_contract() {
        use crate::families::ling33::{
            admission::{admit_with_boundary, ExpertSwapOptions},
            launch::{Launch, LaunchRequest},
            placement::PartialCacheFallback,
            programs::Purpose,
        };
        use cuteafd_core::expert_cache::{
            ExpertPrefillOnCard, ExpertSwapBoundary, OWNER_LANE_META, OWNER_LANE_META_STAGE, OWNER_PULL_AREA,
            OWNER_PULL_WORDS, OWNER_SPLIT_WORK,
        };
        use cuteafd_core::remote_arena::{
            OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION,
        };
        use cuteafd_loader_placement::placement::{Onboard, OnboardSetting};
        use cuteafd_loader_plan::plan::{
            layout::LayoutOptions, testing::SimulatedHost, ExpertPlacement, Family, MediaMode,
            PlanInput, PlanOptions,
        };

        let dir = tempfile::tempdir().unwrap();
        let programs = write_planner_inputs(dir.path(), dense_code_4bpw, expert_code_4bpw);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = std::sync::Arc::new(Catalog::open(&view).unwrap());
        let cp = cuteafd_loader_placement::plan::Checkpoint::open_view(&view).unwrap();
        let host = SimulatedHost::raptor();
        let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();

        // Test both 2 Sparks (EP1xTP2) and 4 Sparks (EP2xTP2) on 1x RTX PRO 6000 (96 GiB).
        let mut spark_charges_4 = Vec::new();
        for (sparks, expected_tp) in [(2usize, 2usize), (4usize, 2usize)] {
            let mut launch = Launch::open(
                &view,
                catalog.clone(),
                &LaunchRequest {
                    purpose: Purpose::Plan,
                    programs: &programs,
                    sms: &[188],
                    sparks,
                    drafts: false,
                    kv_cache: MlaKvLayout::Fp8,
                    kda_state: KdaState::F32,
                    decode_rows: 64,
                    prefill_rows: 2752,
                    waves: 1,
                    context: 131_072,
                    sequences: 4,
                    prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Auto,
                    decode: cuteafd_loader_placement::plan::fitq_decode::Request::AUTO,
                },
            )
            .unwrap();
            let base_inputs = crate::families::ling33::admission::gather(
                &crate::families::ling33::admission::FactsRequest {
                    checkpoint: &cp,
                    launch: &launch,
                    cards: crate::families::ling33::admission::Cards::Planned(vec![96 << 30]),
                    sparks: vec![120 << 30; sparks],
                    explicit_context: true,
                    pool_tokens: Some(262_144),
                    target_pool_tokens: None,
                    vision: MediaMode::Off,
                    vision_replicas: 1,
                    media_cache_bytes: Some(0),
                    host: host.host_ram,
                    host_cache_bytes: Some(0),
                    prefix_entries: 16,
                    prefix_mark_budget: 0,
                    prefix_slots: None,
                    prefix_min_tokens: None,
                    replies,
                    decode_graphs: false,
                    expert_usage: false,
                    resident_weight_limit: None,
                    draft: None,
                    kv_tier: Default::default(),
                },
            )
            .unwrap();

            // 1) Default `Off` matches plain `admit` bit-for-bit.
            let plain = crate::families::ling33::admission::admit(
                &launch,
                &base_inputs,
                Onboard::Auto,
                replies,
            )
            .unwrap();
            let (_, off) = admit_with_boundary(
                &launch,
                base_inputs.clone(),
                Onboard::Auto,
                replies,
                &ExpertSwapOptions::default(),
            )
            .unwrap();
            assert!(off.partial_expert_cache.is_none());
            assert_eq!(off.placement.pool_tokens, plain.placement.pool_tokens);
            assert_eq!(off.placement.onboard_layers, plain.placement.onboard_layers);

            // 2) `Static`: admits balanced partial fill with `other_bytes == 0`, exact dual-class
            //    workspace, locked KV pool, and ZERO online pull/export owners.
            let (_, st) = admit_with_boundary(
                &launch,
                base_inputs.clone(),
                Onboard::Auto,
                replies,
                &ExpertSwapOptions {
                    boundary: ExpertSwapBoundary::Static,
                    budget_bytes: Some(2 << 30),
                    ranking: None,
                    ..Default::default()
                },
            )
            .unwrap();
            let st_cache = st
                .partial_expert_cache
                .as_ref()
                .expect("static mode must admit partial_expert_cache");
            assert_eq!(st.placement.pool_tokens, plain.placement.pool_tokens);
            assert_eq!(st_cache.plan.ledger.other_bytes, 0);
            assert!(st_cache.online.is_none());
            if st.placement.onboard_layers == 0 {
                assert_eq!(st_cache.workspace_rows, launch.shape.decode_rows);
            }
            let st_allocs = &st.solved.facts.allocations;
            assert!(st_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.bitsets" && a.group == OWNER_LANE_META));
            assert!(st_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.split_rtx_ids" && a.group == OWNER_SPLIT_WORK));
            assert!(st_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.split_cold_masks" && a.group == OWNER_SPLIT_WORK));
            assert!(st_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.split_hot_shared" && a.group == OWNER_SPLIT_WORK));
            assert!(!st_allocs.iter().any(|a| a.group == OWNER_PULL_AREA || a.group == OWNER_LANE_META_STAGE || a.group == OWNER_PULL_WORDS));

            // 2b) The use a server saved fills the partial layers, in `static` and `on` (#1744).
            for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
                use cuteafd_loader_placement::placement::saved_use::testing::{self, check_family};
                let dir = tempfile::tempdir().unwrap();
                check_family(dir.path(), &launch.view, &base_inputs.routed, launch.catalog.cfg.experts, |saved_use, ranking| {
                    let swap = ExpertSwapOptions { boundary, budget_bytes: Some(2 << 30), ranking, saved_use, ..Default::default() };
                    let (_, adm) = admit_with_boundary(&launch, base_inputs.clone(), Onboard::Auto, replies, &swap).unwrap();
                    testing::admitted(adm.partial_expert_cache.as_ref().unwrap())
                });
                // `off` never looks for the file.
                let off = ExpertSwapOptions { saved_use: Some(cuteafd_loader_placement::placement::saved_use::SavedUseDir::new(dir.path())), ..Default::default() };
                let (_, adm) = admit_with_boundary(&launch, base_inputs.clone(), Onboard::Auto, replies, &off).unwrap();
                assert!(adm.partial_expert_cache.is_none() && adm.solved == plain.solved);
            }

            // 3) `On`: admits partial layers with exact EP×TP `OnlinePullPlanSizing` (`routed_tp == 2`)
            //    and exact named card + pinned + Spark export owners.
            let (on_inputs, on) = admit_with_boundary(
                &launch,
                base_inputs.clone(),
                Onboard::Auto,
                replies,
                &ExpertSwapOptions {
                    boundary: ExpertSwapBoundary::On,
                    budget_bytes: Some(2 << 30),
                    ranking: None,
                    ..Default::default()
                },
            )
            .unwrap();
            let on_cache = on
                .partial_expert_cache
                .as_ref()
                .expect("online mode must admit partial_expert_cache");
            let on_meta = on_cache
                .online
                .as_ref()
                .expect("online mode must emit online metadata on partial layers");
            assert_eq!(on_meta.sizing.spark_world, sparks);
            assert_eq!(on_meta.sizing.routed_tp, expected_tp);
            assert_eq!(on.placement.pool_tokens, plain.placement.pool_tokens);
            assert_eq!(on_cache.plan.ledger.other_bytes, 0);
            assert!(!on_meta.expert_codes.is_empty());
            for &layer_id in on_meta.expert_codes.keys() {
                let (_, staging) = on_cache.rtx_layers.iter().find(|(id, _)| *id == layer_id).unwrap();
                assert!(staging.resident_experts.is_some());
            }
            let on_allocs = &on.solved.facts.allocations;
            assert!(on_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.pull_area" && a.group == OWNER_PULL_AREA && a.bytes == on_meta.sizing.pull_area_raw_bytes));
            assert!(on_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.lane_meta_stage" && a.group == OWNER_LANE_META_STAGE && a.bytes == on_meta.sizing.lane_meta_stage_bytes));
            assert!(on_allocs.iter().any(|a| a.id == "ling33.expert_cache.0.pull_words" && a.group == OWNER_PULL_WORDS && a.bytes == on_meta.sizing.pull_words_bytes));
            let held_on = on.placement.onboard_layers;
            for rank in 0..sparks {
                assert!(on_allocs.iter().any(|a| a.id == format!("ling33.spark.{rank}.expert_export.{held_on}") && a.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT));
                assert!(on_allocs.iter().any(|a| a.id == format!("ling33.spark.{rank}.expert_export_reg.{held_on}") && a.group == OWNER_REMOTE_ARENA_REGISTRATION));
            }

            // 3b) #1659: a class held only partially binds its decode programs. The plan counts their workspace, and as
            //     a named owner the code of the package beyond the first; `off` has no such owner.
            let bank = launch.bank.fitq().unwrap();
            let further_code = |solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan| -> u64 {
                solved.facts.allowances.iter().filter(|a| a.source.starts_with("ling33/further-expert-package-code")).map(|a| a.bytes).sum()
            };
            assert_eq!(further_code(&off.solved), 0);
            for (admitted, cache) in [(&st, st_cache), (&on, on_cache)] {
                let classes = bank.card_classes(&catalog.cfg,
                    cache.rtx_layers.iter().map(|(layer, plan)| (*layer, plan.runs_ws_a8_prefill())));
                assert_eq!(cache.card_workspace,
                    bank.card_workspace_for_rows(&classes, cache.workspace_rows).unwrap().map(|bytes| bytes as u64));
                assert_eq!(classes.len(), 2);
                assert!(classes[1].decode_only);
                assert_eq!(further_code(&admitted.solved), 2 << 20);
            }
            // The online cache repacks on one more stream than `static` runs. Seven and eight streams take the same slabs.
            let streams = |solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan| -> u64 {
                let slabs = "ling33/driver-stream-slabs/gpu0 (";
                let source = solved.facts.allowances.iter().find_map(|a| a.source.strip_prefix(slabs)).unwrap();
                source.strip_suffix(" streams)").unwrap().parse().unwrap()
            };
            assert_eq!(streams(&st.solved), streams(&off.solved));
            assert_eq!(streams(&on.solved), streams(&st.solved) + 1);
            let class = |class, decode_only| crate::families::ling33::routed::CardClass { class, decode_only };
            let [plain, clamped] = ActivationClass::ALL;
            let every = [class(plain, false), class(clamped, false)];
            let decoding = [class(plain, false), class(clamped, true)];
            let rows = launch.shape.most_rows();
            assert_eq!(bank.further_code_bytes(&every[..1], rows).unwrap(), 0);
            assert_eq!(bank.further_code_bytes(&every, rows).unwrap(), 14 << 20);
            assert_eq!(bank.further_code_bytes(&decoding, rows).unwrap(), 2 << 20);
            let [all, some] = [&every, &decoding].map(|classes| bank.card_workspace_for_rows(classes, rows).unwrap());
            assert!(some[0] < all[0] && some[1] == all[1]);

            // 3c) #1685: with EXPERT_PREFILL_ON_CARD=all the partial layers prefill on the card too. Both the budget of the
            //     cache and its plan then count the prefill programs of both classes, and the plan has the split's buffers.
            for (boundary, none) in [(ExpertSwapBoundary::Static, &st), (ExpertSwapBoundary::On, &on)] {
                let (_, split) = admit_with_boundary(&launch, base_inputs.clone(), Onboard::Auto, replies,
                    &ExpertSwapOptions { boundary, budget_bytes: Some(2 << 30), prefill_on_card: ExpertPrefillOnCard::All, ..Default::default() }).unwrap();
                let (cache, before) = (split.partial_expert_cache.as_ref().unwrap(), none.partial_expert_cache.as_ref().unwrap());
                assert!(before.split.prefill.is_none() && cache.split.prefill.is_some(), "{boundary}");
                assert!(before.rtx_layers.iter().all(|(_, plan)| plan.runs_ws_a8_prefill() != plan.is_partial_residency()));
                assert!(cache.rtx_layers.iter().all(|(_, plan)| plan.runs_ws_a8_prefill()), "{boundary}");
                assert_eq!(split.placement.pool_tokens, none.placement.pool_tokens);
                assert_eq!(cache.workspace_rows, rows);
                assert_eq!(cache.card_workspace, all.map(|bytes| bytes as u64), "{boundary}");
                assert_eq!(further_code(&split.solved), 14 << 20, "{boundary}");

                let bytes = |admitted: &crate::families::ling33::placement::Admitted, name: &str| admitted.solved.facts.allocations.iter()
                    .find(|a| a.id == format!("ling33.expert_cache.0.{name}")).map(|a| a.bytes);
                let (prefill_rows, slots, topk, hidden) = (launch.shape.prefill_rows as u64, launch.shape.waves as u64,
                    catalog.cfg.topk as u64, catalog.cfg.hidden as u64);
                for (name, needed) in [("prefill_rtx_ids", prefill_rows * topk * 4), ("prefill_cold_masks", prefill_rows * 4),
                    ("prefill_hot", slots * prefill_rows * hidden * 2)] {
                    assert_eq!(bytes(none, name), None, "{boundary}: {name}");
                    let planned = bytes(&split, name).unwrap_or_else(|| panic!("{boundary}: no {name}"));
                    assert!((needed..needed + slots * (64 << 10)).contains(&planned), "{boundary}: {name} of {planned}, rows take {needed}");
                }
                // One table of residents and one of the card's share, and the stage of `on` carries both.
                assert_eq!(bytes(&split, "bitsets").unwrap(), 2 * cache.partial_layer_ids.len() as u64 * cache.split.bitset_stride_bytes as u64);
                assert_eq!(bytes(&split, "lane_meta_stage").is_some(), boundary.is_online());
                let stage = before.online.as_ref().map(|online| online.sizing.with_prefill_bitsets(catalog.cfg.experts, cache.partial_layer_ids.len()).unwrap().lane_meta_stage_bytes);
                assert_eq!(bytes(&split, "lane_meta_stage"), stage);
                assert!(stage.is_none() || stage > bytes(none, "lane_meta_stage"));
                assert_eq!(bytes(&split, "prefill_hot_reduced"), None);
            }

            let mut bad_ws = on_inputs;
            bad_ws.partial_expert_cache.as_mut().unwrap().workspace_rows = 0;
            assert!(bad_ws.admit(bad_ws.request(Onboard::Layers(held_on), replies)).is_err());

            // 4) Fail-closed `admit_with_boundary` checks: 0 Sparks, all 68 pinned, off + diagnostic
            //    override, and non-InputMajor (`N64Major`) tile order for BOTH `static` and `on`.
            let mut zero_spark_inputs = base_inputs.clone();
            zero_spark_inputs.sparks = 0;
            let zero_err = admit_with_boundary(
                &launch,
                zero_spark_inputs,
                Onboard::Auto,
                replies,
                &ExpertSwapOptions { boundary: ExpertSwapBoundary::Static, ..Default::default() },
            )
            .unwrap_err()
            .to_string();
            assert!(zero_err.contains("requires active Sparks (1 to 8 Sparks)"), "{zero_err}");

            let all_err = admit_with_boundary(
                &launch,
                base_inputs.clone(),
                Onboard::Layers(68),
                replies,
                &ExpertSwapOptions { boundary: ExpertSwapBoundary::Static, ..Default::default() },
            )
            .unwrap_err()
            .to_string();
            assert!(all_err.contains("requires at least one Spark-backed remote layer"), "{all_err}");

            let diag_err = admit_with_boundary(
                &launch,
                base_inputs.clone(),
                Onboard::Auto,
                replies,
                &ExpertSwapOptions {
                    boundary: ExpertSwapBoundary::Off,
                    budget_bytes: Some(1 << 20),
                    ranking: None,
                    ..Default::default()
                },
            )
            .unwrap_err()
            .to_string();
            assert!(diag_err.contains("require EXPERT_SWAP_BOUNDARY=static or on"), "{diag_err}");

            {
                use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
                let crate::families::ling33::launch::Bank::Fitq(ref mut bank) = launch.bank else { panic!("expected FITQ bank") };
                bank.tile_order = ExpertTileOrder::N64Major;
                for (mode, label) in [
                    (ExpertSwapBoundary::Static, "EXPERT_SWAP_BOUNDARY=static"),
                    (ExpertSwapBoundary::On, "EXPERT_SWAP_BOUNDARY=on"),
                ] {
                    let err = admit_with_boundary(
                        &launch,
                        base_inputs.clone(),
                        Onboard::Auto,
                        replies,
                        &ExpertSwapOptions { boundary: mode, ..Default::default() },
                    )
                    .unwrap_err()
                    .to_string();
                    assert!(
                        err.contains(label)
                            && err.contains("requires InputMajor tile order")
                            && err.contains("N64Major"),
                        "mode={mode}: unexpected N64Major refusal: {err}"
                    );
                }
                // Default `off` remains unaffected by the paging tile-order gate.
                assert!(admit_with_boundary(
                    &launch,
                    base_inputs.clone(),
                    Onboard::Auto,
                    replies,
                    &ExpertSwapOptions::default(),
                )
                .is_ok());
                let crate::families::ling33::launch::Bank::Fitq(ref mut bank) = launch.bank else { panic!("expected FITQ bank") };
                bank.tile_order = ExpertTileOrder::InputMajor;
            }

            if sparks == 4 {
                spark_charges_4 = launch.spark_charges().unwrap();
            }

            // 5) Spark-tight `on` falls back cleanly to `Off` preserving `SparkCapacityShortfall`,
            //    and card-tight Pass-2 capacity retries fall back cleanly to `Off` preserving
            //    `CardVramShortfall` (never blocking startup with a convergence error)!
            if sparks == 4 {
                let off0 = base_inputs.admit(base_inputs.request(Onboard::Layers(0), replies)).unwrap();
                let mut tight_spark_inputs = base_inputs.clone();
                for rank in 0..sparks {
                    let id = format!("spark{rank}");
                    let peak = off0
                        .solved
                        .phases
                        .iter()
                        .filter(|p| p.budget == id)
                        .map(|p| p.owned.saturating_add(p.opaque))
                        .max()
                        .unwrap();
                    let budget = tight_spark_inputs.budgets.iter_mut().find(|b| b.id == id).unwrap();
                    let tight = peak.saturating_add(budget.headroom).saturating_add(2 << 20);
                    budget.physical_bytes = tight;
                    budget.logical_bytes = tight;
                }
                // The start has loaded no expert program yet, so a plan equal to `off`'s has nothing left to release (#1685).
                let (_, tight_off) = admit_with_boundary(&launch, tight_spark_inputs.clone(), Onboard::Layers(0), replies,
                    &ExpertSwapOptions::default()).unwrap();
                for prefill_on_card in [ExpertPrefillOnCard::None, ExpertPrefillOnCard::All] {
                    let (_, fb) = admit_with_boundary(
                        &launch,
                        tight_spark_inputs.clone(),
                        Onboard::Layers(0),
                        replies,
                        &ExpertSwapOptions {
                            boundary: ExpertSwapBoundary::On,
                            budget_bytes: Some(1 << 30),
                            prefill_on_card,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert!(fb.partial_expert_cache.is_none());
                    assert!(
                        matches!(fb.partial_cache_fallback, Some(PartialCacheFallback::SparkCapacityShortfall { .. })),
                        "expected SparkCapacityShortfall, got {:?}",
                        fb.partial_cache_fallback
                    );
                    assert_eq!(format!("{:?}", fb.solved), format!("{:?}", tight_off.solved), "prefill_on_card={prefill_on_card}");
                }

                // Card-tight Pass-2 retry boundary:
                // (a) tight `rtx0` VRAM margins above `off0` peak (using exact phase slack so
                //     `pass1` always fits) AND
                // (b) tight `resident_weight_limit` margins above `off0`'s resident weights (so
                //     Pass-1b dry run succeeds with small slack, Pass-2 stages experts, hits
                //     capacity retry, shrinks budget to 0 staged experts, and MUST fall back
                //     cleanly to `pass1` with `CardVramShortfall` instead of blocking startup!).
                let rtx_slack = off0
                    .solved
                    .phases
                    .iter()
                    .filter(|p| p.budget == "rtx0")
                    .map(|p| p.available.saturating_sub(p.owned.saturating_add(p.opaque)))
                    .min()
                    .unwrap();
                let (mut saw_vram_fallback, mut split_fell_back) = (false, false);
                for extra_mib in [16u64, 64, 128, 256] {
                    let mut tight_card = base_inputs.clone();
                    let trim = rtx_slack.saturating_sub(extra_mib << 20);
                    let budget = tight_card.budgets.iter_mut().find(|b| b.id == "rtx0").unwrap();
                    budget.physical_bytes = budget.physical_bytes.saturating_sub(trim);
                    budget.logical_bytes = budget.logical_bytes.saturating_sub(trim);
                    // The split needs more of the card, so it has to give way in the same manner. Whether the dry pass or
                    // the retries of Pass 2 refuse it does not matter here: both have to end in the plan of `off`.
                    let (_, split) = admit_with_boundary(&launch, tight_card.clone(), Onboard::Layers(0), replies,
                        &ExpertSwapOptions { boundary: ExpertSwapBoundary::Static, prefill_on_card: ExpertPrefillOnCard::All, ..Default::default() })
                        .unwrap_or_else(|e| panic!("card-tight split, extra_mib={extra_mib}: {e:#}"));
                    if split.partial_expert_cache.is_none() {
                        assert!(
                            matches!(split.partial_cache_fallback, Some(PartialCacheFallback::CardVramShortfall { .. })),
                            "split, extra_mib={extra_mib}: expected CardVramShortfall, got {:?}",
                            split.partial_cache_fallback
                        );
                        let (_, off) = admit_with_boundary(&launch, tight_card.clone(), Onboard::Layers(0), replies,
                            &ExpertSwapOptions::default()).unwrap();
                        assert_eq!(format!("{:?}", split.solved), format!("{:?}", off.solved), "extra_mib={extra_mib}");
                        split_fell_back = true;
                    }
                    let (_, res) = admit_with_boundary(
                        &launch,
                        tight_card,
                        Onboard::Layers(0),
                        replies,
                        &ExpertSwapOptions {
                            boundary: ExpertSwapBoundary::Static,
                            budget_bytes: None,
                            ranking: None,
                            ..Default::default()
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("card-tight extra_mib={extra_mib} must fall back cleanly instead of blocking startup: {e:#}")
                    });
                    if res.partial_expert_cache.is_none() {
                        saw_vram_fallback = true;
                        assert!(
                            matches!(res.partial_cache_fallback, Some(PartialCacheFallback::CardVramShortfall { .. })),
                            "extra_mib={extra_mib}: expected CardVramShortfall, got {:?}",
                            res.partial_cache_fallback
                        );
                    }
                }
                assert!(split_fell_back, "card-tight VRAM sweep must exercise the split's fallback");
                assert!(saw_vram_fallback, "card-tight VRAM sweep must exercise clean CardVramShortfall fallback");

                let base_rw: u64 = off0
                    .solved
                    .facts
                    .resident_weights
                    .iter()
                    .filter(|rw| rw.location == cuteafd_loader_placement::placement::planner::Location::coordinator(0))
                    .map(|rw| rw.weights.0)
                    .sum();
                let mut saw_rw_fallback = false;
                for extra_mib in [1u64, 4, 8, 9, 10, 12, 16, 24] {
                    let mut tight_rw = base_inputs.clone();
                    tight_rw.resident_weight_limit = Some(
                        cuteafd_loader_placement::placement::ResidentWeights(
                            base_rw.saturating_add(extra_mib << 20),
                        ),
                    );
                    let (_, res) = admit_with_boundary(
                        &launch,
                        tight_rw,
                        Onboard::Layers(0),
                        replies,
                        &ExpertSwapOptions {
                            boundary: ExpertSwapBoundary::Static,
                            budget_bytes: None,
                            ranking: None,
                            ..Default::default()
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!("rw-tight extra_mib={extra_mib} must fall back cleanly instead of blocking startup: {e:#}")
                    });
                    if res.partial_expert_cache.is_none() {
                        saw_rw_fallback = true;
                        assert!(
                            matches!(res.partial_cache_fallback, Some(PartialCacheFallback::CardVramShortfall { .. })),
                            "rw extra_mib={extra_mib}: expected CardVramShortfall, got {:?}",
                            res.partial_cache_fallback
                        );
                    }
                }
                assert!(saw_rw_fallback, "resident_weight_limit sweep must exercise clean Pass-2 retry fallback");
            }
        }

        // 6) `cuteafd plan --layout` contract (`PlanInput::plan`): `[UNQUALIFIED_WORK]` warnings,
        //    supported cells, Spark shortfall note, and fail-closed refusals!
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let input = PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let run_plan = |gpus: usize, sparks: usize, tweak: &dyn Fn(&mut LayoutOptions)| {
            let mut lo = LayoutOptions {
                host_memory: Some(host.host_ram),
                rtx_bytes: vec![96 << 30; gpus],
                workspace_manifest: Some(programs.clone()),
                context_tokens: 131_072,
                pool_tokens: Some(262_144),
                concurrency: 4,
                ..Default::default()
            };
            tweak(&mut lo);
            input
                .plan(&PlanOptions {
                    placement: ExpertPlacement::from_spark_ranks(sparks),
                    vision: MediaMode::Off,
                    layout: Some(lo),
                    ..Default::default()
                })
                .unwrap()
        };

        // `off` emits zero `[UNQUALIFIED_WORK]` warnings.
        let off_report = run_plan(1, 4, &|_| {});
        assert!(off_report.fits, "{:?}", off_report.hints);
        assert!(off_report.unqualified_work_warnings.is_empty());

        let assert_share_matches_routed_total = |rep: &cuteafd_loader_plan::plan::PlanReport, label: &str| {
            let held = rep.solver_placement.as_ref().unwrap().onboard_layers;
            let widest = spark_charges_4[held].iter().map(|r| r.experts).max().unwrap();
            let routed_total = *rep
                .bytes_by_owner
                .get("routed expert weights")
                .unwrap_or_else(|| panic!("{label}: missing routed expert weights"));
            assert!(routed_total > 0, "{label}: expected nonzero routed_total");
            assert_eq!(
                rep.spark_rank_share,
                widest as f64 / routed_total as f64,
                "{label}: spark_rank_share must divide widest Spark rank ({widest}) by routed_total ({routed_total})"
            );
            (held, widest, routed_total)
        };
        assert_share_matches_routed_total(&off_report, "off auto");

        // Qualified `#1571` `1xRTX + 2xSpark` cells (`static` and `on` without `dSpark`) emit
        // zero `[UNQUALIFIED_WORK]` warnings in `cuteafd plan --layout`.
        for (mode, tag) in [
            (ExpertSwapBoundary::Static, "EXPERT_SWAP_BOUNDARY=static:"),
            (ExpertSwapBoundary::On, "EXPERT_SWAP_BOUNDARY=on:"),
        ] {
            let rep_2 = run_plan(1, 2, &|lo| {
                lo.expert_swap_boundary = mode;
                lo.spark_bytes = 120 << 30;
            });
            assert!(rep_2.fits, "1x2 {mode}: {:?}", rep_2.hints);
            assert!(
                rep_2.unqualified_work_warnings.is_empty(),
                "qualified 1xRTX+2xSpark {mode} must emit 0 [UNQUALIFIED_WORK] warnings: {:?}",
                rep_2.unqualified_work_warnings
            );
            let notes = &rep_2.memory_layout.as_ref().unwrap().notes;
            assert!(notes.iter().any(|n| n.contains(tag)), "{notes:?}");
            assert!(notes.iter().all(|n| !n.contains("prefill_on_card")), "{notes:?}");
            let split = run_plan(1, 2, &|lo| {
                lo.expert_swap_boundary = mode;
                lo.expert_prefill_on_card = ExpertPrefillOnCard::All;
                lo.spark_bytes = 120 << 30;
            });
            assert!(split.fits, "1x2 {mode} split: {:?}", split.hints);
            let notes = &split.memory_layout.as_ref().unwrap().notes;
            assert!(notes.iter().any(|n| n.contains(tag) && n.contains("prefill_on_card=all")), "{notes:?}");
        }

        // Still-unmeasured Spark counts (`1xRTX + 4xSpark`, `1xRTX + 3xSpark`) retain
        // `[UNQUALIFIED_WORK]` (`area="expert_swap_boundary"`, `family="ling33"`, `#1571`)
        // and compute `spark_rank_share` using the same unified-arena `routed_total`!
        let off_l0 = run_plan(1, 4, &|lo| {
            lo.onboard = Some(OnboardSetting::Layers(0));
        });
        assert!(off_l0.fits);
        let (_, widest_l0, off_l0_routed_total) = assert_share_matches_routed_total(&off_l0, "off l0");
        for (mode, tag) in [
            (ExpertSwapBoundary::Static, "EXPERT_SWAP_BOUNDARY=static:"),
            (ExpertSwapBoundary::On, "EXPERT_SWAP_BOUNDARY=on:"),
        ] {
            let rep = run_plan(1, 4, &|lo| {
                lo.expert_swap_boundary = mode;
            });
            assert!(rep.fits, "{mode}: {:?}", rep.hints);
            assert_eq!(rep.unqualified_work_warnings.len(), 1);
            let w = &rep.unqualified_work_warnings[0];
            assert_eq!((w.area, w.family), ("expert_swap_boundary", "ling33"));
            assert_eq!(w.cell, format!("boundary={mode}/1xRTX+4xSpark"));
            assert!(w.detail.contains("#1571"), "{}", w.detail);
            let notes = &rep.memory_layout.as_ref().unwrap().notes;
            assert!(notes.iter().any(|n| n.contains(tag)), "{notes:?}");
            assert_share_matches_routed_total(&rep, &format!("{mode} auto"));

            let rep_3 = run_plan(1, 3, &|lo| {
                lo.expert_swap_boundary = mode;
            });
            assert!(rep_3.fits, "1x3 {mode}: {:?}", rep_3.hints);
            let w3 = rep_3
                .unqualified_work_warnings
                .iter()
                .find(|w| w.area == "expert_swap_boundary")
                .unwrap_or_else(|| {
                    panic!(
                        "unmeasured 1xRTX+3xSpark {mode} must emit expert_swap_boundary warning: {:?}",
                        rep_3.unqualified_work_warnings
                    )
                });
            assert_eq!(w3.family, "ling33");
            assert_eq!(w3.cell, format!("boundary={mode}/1xRTX+3xSpark"));
            assert!(w3.detail.contains("#1571"), "{}", w3.detail);

            // With `Layers(0)` held, paging adds RTX cached experts onto GPU 0 while keeping the
            // same Spark charges, so `routed_total` grows and `spark_rank_share` must decrease!
            let rep_l0 = run_plan(1, 4, &|lo| {
                lo.expert_swap_boundary = mode;
                lo.onboard = Some(OnboardSetting::Layers(0));
            });
            assert!(rep_l0.fits, "{mode} l0: {:?}", rep_l0.hints);
            let (held_l0, w_l0, paged_l0_routed_total) =
                assert_share_matches_routed_total(&rep_l0, &format!("{mode} l0"));
            assert_eq!((held_l0, w_l0), (0, widest_l0));
            let notes = &rep_l0.memory_layout.as_ref().unwrap().notes;
            let note = notes.iter().find(|n| n.starts_with(tag)).unwrap_or_else(|| panic!("{notes:?}"));
            assert!(note.contains("pinned_layers=0,"), "{note}");
            assert_eq!(note.contains("pull_area_bytes="), mode.is_online(), "{note}");
            assert_eq!(note.contains("k_stage="), mode.is_online(), "{note}");
            assert!(
                paged_l0_routed_total > off_l0_routed_total,
                "{mode} l0: cached RTX experts must increase routed_total ({paged_l0_routed_total} > {off_l0_routed_total})"
            );
            assert!(
                rep_l0.spark_rank_share < off_l0.spark_rank_share,
                "{mode} l0: spark_rank_share ({}) must be strictly below whole-layer share ({})",
                rep_l0.spark_rank_share,
                off_l0.spark_rank_share
            );
        }

        // Spark-tight `on` plan note attributes Spark capacity, NEVER falsely blaming card VRAM or POOL_TOKENS!
        let ledger = off_l0.phase_ledger.as_ref().unwrap();
        let max_spark_need = (0..4)
            .map(|rank| {
                let id = format!("spark{rank}");
                let headroom = ledger.budgets.iter().find(|b| b.id == id).unwrap().headroom;
                let peak = ledger
                    .phases
                    .iter()
                    .filter(|p| p.budget == id)
                    .map(|p| p.owned.saturating_add(p.opaque))
                    .max()
                    .unwrap();
                peak.saturating_add(headroom)
            })
            .max()
            .unwrap();
        let spark_tight = run_plan(1, 4, &|lo| {
            lo.expert_swap_boundary = ExpertSwapBoundary::On;
            lo.onboard = Some(OnboardSetting::Layers(0));
            lo.spark_bytes = max_spark_need + (2 << 20);
        });
        assert!(spark_tight.fits, "{:?}", spark_tight.hints);
        let notes = &spark_tight.memory_layout.as_ref().unwrap().notes;
        assert!(
            notes.iter().any(|n| n.contains("Spark capacity could not fit online expert export allocations")),
            "{notes:?}"
        );
        assert!(
            notes.iter().all(|n| !n.contains("POOL_TOKENS") && !n.contains("insufficient card VRAM")),
            "{notes:?}"
        );

        // Fail-closed plan refusals: TP2, 0 Sparks, `RTX_EXPERT_LAYERS=all`, `on` + drafter.
        let refusal = |r: &cuteafd_loader_plan::plan::PlanReport| {
            r.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ")
        };
        let tp2 = run_plan(2, 4, &|lo| lo.expert_swap_boundary = ExpertSwapBoundary::Static);
        assert!(!tp2.fits && refusal(&tp2).contains("1 coordinator GPU"), "{}", refusal(&tp2));

        let no_sparks = run_plan(1, 0, &|lo| lo.expert_swap_boundary = ExpertSwapBoundary::Static);
        assert!(
            !no_sparks.fits && refusal(&no_sparks).contains("requires active Sparks (1 to 8 Sparks)"),
            "{}",
            refusal(&no_sparks)
        );

        let all_pinned = run_plan(1, 4, &|lo| {
            lo.expert_swap_boundary = ExpertSwapBoundary::Static;
            lo.onboard = Some(OnboardSetting::All);
        });
        assert!(!all_pinned.fits && refusal(&all_pinned).contains("RTX_EXPERT_LAYERS="), "{}", refusal(&all_pinned));

        let on_draft = run_plan(1, 4, &|lo| {
            lo.expert_swap_boundary = ExpertSwapBoundary::On;
            lo.ling33_drafter_snapshot = Some(std::path::PathBuf::from("/tmp/ling33-dspark"));
        });
        // Option C3 (`#1520` Step 4, Decision #455): `on` + drafter no longer fails on the
        // online-paging speculative refusal (only fails on the dummy nonexistent drafter path).
        assert!(
            !refusal(&on_draft).contains("refuses speculative drafting"),
            "{}",
            refusal(&on_draft)
        );
    }

    fn append_ling33_plain8_rot64_programs(programs: &mut Value) {
        use cuteafd_ffi::fitq2_plain8::{
            program_name, scratch_bytes, Fitq2Plain8Phase, Fitq2Plain8Rot64Spec,
            PLAIN8_ROT64_DECODE_MAX_ROWS_A16,
        };
        let (k, n) = (4096usize, 576usize);
        let arr = programs["programs"].as_array_mut().unwrap();
        for (phase, precision, max_rows, live_rows) in [
            (Fitq2Plain8Phase::Decode, "a16", PLAIN8_ROT64_DECODE_MAX_ROWS_A16, false),
            (Fitq2Plain8Phase::Decode, "a16", PLAIN8_ROT64_DECODE_MAX_ROWS_A16, true),
            (Fitq2Plain8Phase::Prefill, "a8", 4096usize, false),
            (Fitq2Plain8Phase::Prefill, "a16", 4096usize, false),
        ] {
            let spec = Fitq2Plain8Rot64Spec {
                k,
                n,
                phase,
                min_rows: max_rows,
                precision,
                output_dtype: "bf16",
                prerotated: false,
                live_rows,
            };
            let mut ptrs = vec!["x", "payload", "suh", "svh", "scratch", "output"];
            if live_rows {
                ptrs.push("live_rows_ptr");
            }
            let scratch = scratch_bytes(max_rows, k, n, phase, precision, false).unwrap();
            let mut geom = json!({
                "abi_version": 1,
                "kind": "plain8",
                "rot_in": 128,
                "rot_out": 64,
                "phase": phase.as_str(),
                "precision": precision,
                "input_features": k,
                "output_features": n,
                "max_rows": max_rows,
                "output_dtype": "bf16",
                "prerotated": false,
                "exact_row_cap": max_rows,
            });
            if live_rows {
                geom["live_rows"] = json!(true);
            }
            arr.push(json!({
                "name": program_name(spec),
                "capacity_rows": max_rows,
                "geometry": geom,
                "pointers": ptrs.into_iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                "scratch_bytes_at_capacity": {"scratch": scratch},
            }));
        }
    }

    #[test]
    fn native_non128_ling33_reconciles_admission_saves_551_mib_and_fails_closed() {
        use cuteafd_loader_io::formats::fitq2::{plain8_rot64_payload_bytes, Kind};
        use cuteafd_loader_placement::plan::fitq_prefill::Policy;

        let cfg = Ling33Config::from_hf(&official_config()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        write_stock_package(dir.path(), |_| "fq6", |_| "fq4", |_| {});

        // 1. Default view keeps Bf16Rows unchanged (`has_native_non128 == false`).
        let legacy_view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let legacy_cat = Catalog::open(&legacy_view).unwrap();
        assert!(!legacy_cat.has_native_non128());

        // 2. Native `#1405` view routes 9 kv_a -> Plain8Rot64 and 110 vision GEMMs -> NativeVisionFq6
        //    (including `linear_fc2` rot_in=16), keeping `pos_embed.weight` as Decoded lookup table.
        let native_view =
            CheckpointView::select_with_native_non128(dir.path(), CoreView::Original, true).unwrap();
        let native_cat = Catalog::open(&native_view).unwrap();
        assert!(native_cat.has_native_non128());
        let records = &native_view.fitq2().unwrap().records;
        let kva7 = "model.layers.7.attention.kv_a_proj_with_mqa.weight";
        assert!(matches!(records[kva7].kind, Kind::Plain8Rot64 { .. }));
        assert!(matches!(
            records["model.visual.blocks.0.mlp.linear_fc2.weight"].kind,
            Kind::NativeVisionFq6 { rot_in: 16, .. }
        ));
        assert!(matches!(
            records["model.visual.blocks.0.attn.qkv.weight"].kind,
            Kind::NativeVisionFq6 { rot_in: 128, .. }
        ));
        assert!(matches!(
            records["model.visual.pos_embed.weight"].kind,
            Kind::Decoded { .. }
        ));

        let base_programs = dense_programs_of(&cfg, true);
        let mut native_programs = base_programs.clone();
        append_ling33_plain8_rot64_programs(&mut native_programs);
        let precision = crate::families::ling33::dense::DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        let step_shape = |gpus: usize, owners: MlaOwners| StepShape {
            gpus,
            gpu: 0,
            owners,
            decode_rows: 64,
            prefill_rows: 4096,
            waves: 1,
            context: 32768,
            sequences: 8,
        };

        // 3. Fail-closed when `fitq2_plain8_rot64_*` symbols are missing from PROGRAMS.json.
        let err = DenseCore::resolve(
            &native_cat,
            &native_view,
            &base_programs,
            &step_shape(1, MlaOwners::ByTurns),
            precision,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("fitq2_plain8_rot64_decode_k4096_n576_a16"),
            "missing plain8_rot64 program must fail closed with canonical name: {err}"
        );

        // 4. Exact packed arena savings (-20.22 MiB kv_a + -531.05 MiB vision = -551.27 MiB)
        //    and exact named admission (`other_bytes == 0`) on TP1 and TP2.
        let legacy_tp1 = DenseCore::resolve(
            &legacy_cat,
            &legacy_view,
            &base_programs,
            &step_shape(1, MlaOwners::ByTurns),
            precision,
        )
        .unwrap();
        let native_tp1 = DenseCore::resolve(
            &native_cat,
            &native_view,
            &native_programs,
            &step_shape(1, MlaOwners::ByTurns),
            precision,
        )
        .unwrap();
        assert_eq!(native_tp1.cards[0].plain8_rot64.len(), 9);
        assert!(native_tp1.cards[0].plain8_rot64_scratch > 0);
        // Zero BF16 kv_a retained; packed .trellis/.suh/.svh present instead.
        assert!(native_tp1.cards[0].arena.view(kva7).is_none());
        let stem = kva7.strip_suffix(".weight").unwrap();
        assert_eq!(
            native_tp1.cards[0].arena.view(&format!("{stem}.trellis")).unwrap().bytes(),
            plain8_rot64_payload_bytes(4096, 576).unwrap()
        );
        assert_eq!(native_tp1.cards[0].arena.view(&format!("{stem}.suh")).unwrap().bytes(), 4096 * 2);
        assert_eq!(native_tp1.cards[0].arena.view(&format!("{stem}.svh")).unwrap().bytes(), 576 * 2);

        let kva_saved_bytes = legacy_tp1.cards[0].arena.bytes() - native_tp1.cards[0].arena.bytes();
        let kva_saved_mib = kva_saved_bytes as f64 / (1024.0 * 1024.0);
        assert!(
            (kva_saved_mib - 20.22).abs() < 0.15,
            "Ling-3.3 kv_a packed arena savings must be ~20.22 MiB, got {kva_saved_mib:.2} MiB"
        );

        let (legacy_vis, legacy_vis_scratch) =
            crate::families::ling33::catalog::vision_arena_and_scratch_for_view(Some(&legacy_view), 4096).unwrap();
        let (native_vis, native_vis_scratch) =
            crate::families::ling33::catalog::vision_arena_and_scratch_for_view(Some(&native_view), 4096).unwrap();
        let vis_saved_bytes = legacy_vis.bytes() - native_vis.bytes();
        let vis_saved_mib = vis_saved_bytes as f64 / (1024.0 * 1024.0);
        assert!(
            (vis_saved_mib - 531.05).abs() < 0.25,
            "Ling-3.3 vision fq6 arena savings must be ~531.05 MiB, got {vis_saved_mib:.2} MiB"
        );
        let total_saved_mib = (kva_saved_bytes + vis_saved_bytes) as f64 / (1024.0 * 1024.0);
        assert!(
            (total_saved_mib - 551.27).abs() < 0.35,
            "Ling-3.3 combined #1405 VRAM savings must match REPORT.md (~551.27 MiB), got {total_saved_mib:.2} MiB"
        );
        assert!(native_vis_scratch.view("fitq2_scratch").is_some());
        assert!(legacy_vis_scratch.view("fitq2_scratch").is_none());

        // Exact named memory admission reconciliation (`total_resident_bytes == arena.bytes()`, zero unaccounted bytes) on TP1 and TP2.
        for gpus in [1, 2] {
            let owners = MlaOwners::ByTurns;
            let core = DenseCore::resolve(
                &native_cat,
                &native_view,
                &native_programs,
                &step_shape(gpus, owners),
                precision,
            )
            .unwrap();
            for (gpu, card) in core.cards.iter().enumerate() {
                assert!(card.plain8_rot64_scratch > 0, "TP{gpus} card {gpu} missing plain8_rot64_scratch");
                let accounting = cuteafd_loader_placement::placement::fitq2_admission::card_accounting_with_plain8_rot64(
                    &card.arena,
                    &card.staging,
                    &card.plain8_rot64,
                    &[],
                    "undersized Ling-3.3 dense arena",
                )
                .unwrap();
                assert_eq!(accounting.total_resident_bytes, card.arena.bytes() as u64);
                assert!(accounting.dense_matrix_bytes.tiles > 0);
            }
        }

        // 5. Non-FITQ official FP8 checkpoint stays clean with `select_with_native_non128(..., true)`.
        let fp8_dir = tempfile::tempdir().unwrap();
        write_official_snapshot(fp8_dir.path());
        let fp8_view = CheckpointView::select_with_native_non128(fp8_dir.path(), CoreView::Original, true).unwrap();
        let fp8_cat = Catalog::open(&fp8_view).unwrap();
        assert!(!fp8_cat.has_native_non128());

        // 6. Rotation mismatch on native fq6 vision GEMM: QKV with rot_in=16 fails closed in Catalog
        //    and vision arena sizing, while stock linear_fc2 with rot_in=16 succeeds above.
        let mut bad_manifest = native_view.fitq2().unwrap().clone();
        let qkv_name = "model.visual.blocks.0.attn.qkv.weight";
        let sign_in = match &bad_manifest.records[qkv_name].kind {
            Kind::NativeVisionFq6 { sign_in, .. } => sign_in.clone(),
            other => panic!("expected NativeVisionFq6 for {qkv_name}, got {other:?}"),
        };
        bad_manifest.records.get_mut(qkv_name).unwrap().kind = Kind::NativeVisionFq6 {
            marker: cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_MARKER,
            rot_in: 16,
            sign_in,
        };
        let cat_err = Catalog::from_manifest(cfg, &bad_manifest).unwrap_err().to_string();
        assert!(
            cat_err.contains(qkv_name) && cat_err.contains("rot_in=128") && cat_err.contains("rot_in=16"),
            "Catalog must reject QKV rot_in=16 mismatch, got: {cat_err}"
        );
        let vis_err = cuteafd_loader_placement::media::ling::vision_arena_and_scratch_from_manifest(
            Some(&bad_manifest),
            4096,
            "ling33.vision.weights",
            "ling33.vision.scratch",
            "Ling-3.3 vision merged",
        )
        .unwrap_err()
        .to_string();
        assert!(
            vis_err.contains(qkv_name) && vis_err.contains("rot_in=128") && vis_err.contains("rot_in=16"),
            "vision arena sizing must reject QKV rot_in=16 mismatch, got: {vis_err}"
        );
    }

    /// `#1521` PR 8: Ling-3.3-flash KV-tier admission, `dmabuf_kv` exact curve sizing (`other_bytes == 0`),
    /// full device mark retention, Spark `#1519` vault attachment, and fail-closed guards.
    #[test]
    fn ling33_kv_tier_admission_spark_vault_and_fail_closed_contracts() {
        use cuteafd_core::memory_layout::DeviceKind;
        use cuteafd_core::prefix::KvTierPlanMode;
        use cuteafd_core::remote_arena::{
            DMABUF_AFFINE_OVERALLOC_BYTES, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
        };
        use cuteafd_loader_placement::placement::planner::sm120_request_backing;
        use cuteafd_loader_placement::placement::OnboardSetting;

        let dir = tempfile::tempdir().unwrap();
        let programs = write_planner_inputs(dir.path(), dense_code_4bpw, expert_code_4bpw);
        let cp = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        let host = SimulatedHost::raptor();

        let launch_4 = Launch::open(
            &view,
            catalog.clone(),
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188, 188],
                sparks: 4,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();

        let gather = |launch: &Launch,
                      sparks: usize,
                      kv_tier: KvTierPlanMode,
                      host_cache_bytes: Option<u64>,
                      prefix_entries: u64,
                      prefix_slots: Option<u64>| {
            admission::gather(&admission::FactsRequest {
                checkpoint: &cp,
                launch,
                cards: admission::Cards::Planned(vec![96 << 30; launch.shape.gpus]),
                sparks: vec![128 << 30; sparks],
                explicit_context: false,
                pool_tokens: Some(32768),
                target_pool_tokens: Some(32768),
                vision: MediaMode::Off,
                vision_replicas: 1,
                media_cache_bytes: None,
                host: host.host_ram,
                host_cache_bytes,
                prefix_entries,
                prefix_mark_budget: 2 << 30,
                prefix_slots,
                prefix_min_tokens: None,
                replies: Default::default(),
                decode_graphs: true,
                expert_usage: false,
                resident_weight_limit: None,
                draft: None,
                kv_tier,
            })
        };

        // 1. Default Off keeps dmabuf_kv=false and 2 HostStore staging marks.
        let off = gather(&launch_4, 4, KvTierPlanMode::Off, None, 64, None).unwrap();
        assert!(!off.dmabuf_kv);
        assert_eq!(off.mark_slots, 2);

        // 2. HostDdr5 keeps dmabuf_kv=false and retains full device mark slots (> 2).
        let ddr5 = gather(&launch_4, 4, KvTierPlanMode::HostDdr5, None, 64, None).unwrap();
        assert!(!ddr5.dmabuf_kv);
        assert!(ddr5.mark_slots > 2, "expected full device marks, got {}", ddr5.mark_slots);
        assert!(ddr5.host_prefix.quota_bytes > 0);

        // 3. Spark & SparkDdr5 set dmabuf_kv=true, retain full device marks, and charge exact
        //    rounded(logical + DMABUF_AFFINE_OVERALLOC_BYTES) for kv & index (NOT index_pages).
        let spark = gather(&launch_4, 4, KvTierPlanMode::Spark, None, 64, None).unwrap();
        assert!(spark.dmabuf_kv);
        assert!(spark.mark_slots > 2);
        let admitted = spark
            .admit(spark.request(cuteafd_loader_placement::placement::Onboard::Layers(0), Default::default()))
            .unwrap();
        let pages = (admitted.solved.pool_tokens / 64) as usize;
        let rounded = |b: usize| sm120_request_backing(b as u64).unwrap();
        for gpu in 0..2 {
            let expected = spark.cache(gpu, pages).unwrap();
            let find = |suffix: &str| {
                let id = format!("ling33.cache.{gpu}.{suffix}");
                admitted.solved.facts.allocations.iter().find(|a| a.id == id).unwrap().bytes
            };
            assert_eq!(find("kv"), rounded(expected.bytes().unwrap() + DMABUF_AFFINE_OVERALLOC_BYTES));
            assert_eq!(find("index"), rounded(expected.index_bytes().unwrap() + DMABUF_AFFINE_OVERALLOC_BYTES));
            assert_eq!(find("index_pages"), rounded(expected.pool_logical_bytes().unwrap()));
        }

        // 4. Fail-closed guards: HOST_CACHE_BYTES=0, prefix_entries=0, prefix_slots=0, 0 Sparks on Spark mode.
        assert!(gather(&launch_4, 4, KvTierPlanMode::HostDdr5, Some(0), 64, None).is_err());
        assert!(gather(&launch_4, 4, KvTierPlanMode::Spark, Some(0), 64, None).is_err());
        assert!(gather(&launch_4, 4, KvTierPlanMode::HostDdr5, None, 0, None).is_err());
        assert!(gather(&launch_4, 4, KvTierPlanMode::HostDdr5, None, 64, Some(0)).is_err());
        let launch_0 = Launch::open(
            &view,
            catalog,
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &programs,
                sms: &[188, 188],
                sparks: 0,
                drafts: false,
                kv_cache: MlaKvLayout::Fp8,
                kda_state: KdaState::F32,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 32768,
                sequences: 8,
                prefill: fitq_prefill::Request::Auto,
                decode: fitq_decode::Request::AUTO,
            },
        )
        .unwrap();
        assert!(gather(&launch_0, 0, KvTierPlanMode::Spark, None, 64, None).is_err());
        assert!(gather(&launch_0, 0, KvTierPlanMode::SparkDdr5, None, 64, None).is_err());
        assert!(gather(&launch_0, 0, KvTierPlanMode::HostDdr5, None, 64, None).is_ok());

        // 5. Planner integration: attaches remote-arena/kv + remote-arena/registration on Spark devices,
        //    refuses 0 Sparks and RTX_EXPERT_LAYERS=all under KV_TIER=spark.
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let plan_for = |kv_tier: KvTierPlanMode, sparks: usize, onboard: Option<OnboardSetting>| {
            input
                .plan(&PlanOptions {
                    placement: if sparks == 0 {
                        ExpertPlacement::Local
                    } else {
                        ExpertPlacement::Sparks { ranks: sparks }
                    },
                    vision: MediaMode::Off,
                    layout: Some(LayoutOptions {
                        host_memory: Some(host.host_ram),
                        rtx_bytes: vec![96 << 30; 2],
                        workspace_manifest: Some(programs.clone()),
                        context_tokens: 32768,
                        concurrency: 8,
                        kv_tier,
                        onboard,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .unwrap()
        };
        let rep_spark = plan_for(KvTierPlanMode::Spark, 4, None);
        assert!(rep_spark.fits && rep_spark.placement_supported, "{:?}", rep_spark.hints);
        let spark0 = rep_spark
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
            .unwrap();
        assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV && i.bytes > 0));
        assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0));
        assert!(rep_spark.memory_layout.as_ref().unwrap().notes.iter().any(|n| n.contains("KV_TIER=spark:")));

        assert!(!plan_for(KvTierPlanMode::Spark, 0, None).placement_supported);
        assert!(!plan_for(KvTierPlanMode::Spark, 4, Some(OnboardSetting::Layers(68))).placement_supported);

        // 6. `#1623` byte-based mark sizing + planner/admission exact-byte parity across BOTH
        //    Ling-3.3 F32 KDA (260.87 MiB/mark) and BF16 KDA (134.87 MiB/mark):
        //    - Under `KV_TIER=spark` + `HOST_CACHE_BYTES=auto`, planner charges <= 4 GiB
        //      (`AUTO_SPARK_MARK_MAX_BYTES`), NEVER the full 32 GiB auto host quota!
        //    - `report.host_budget_bytes == host_ledger.host_budget_bytes == expected_plan.total_pinned_bytes`
        //      AND `admitted.solved` `host.prefix.*` allocations match exact chunk bytes!
        //    - Explicit `HOST_CACHE_BYTES=16 GiB` overrides the 4 GiB auto cap up to the
        //      exact byte-aligned slot count.
        use cuteafd_core::prefix::{
            plan_kv_tier_host_vault, KvTierHostVaultRequest, KvTierMarkSizingMode,
            AUTO_SPARK_MARK_MAX_BYTES, DEFAULT_KV_TIER_MIN_TOKENS,
        };
        use cuteafd_core::remote_arena::spark_kv_tier_capacity_units;
        for kda in [
            cuteafd_loader_placement::family_options::KdaStateStorage::F32,
            cuteafd_loader_placement::family_options::KdaStateStorage::Bf16,
        ] {
            let plan_kda = |host_cache_bytes: Option<u64>, kv_tier: KvTierPlanMode| {
                input
                    .plan(&PlanOptions {
                        placement: ExpertPlacement::Sparks { ranks: 4 },
                        vision: MediaMode::Off,
                        layout: Some(LayoutOptions {
                            host_memory: Some(host.host_ram),
                            rtx_bytes: vec![96 << 30; 2],
                            workspace_manifest: Some(programs.clone()),
                            context_tokens: 32768,
                            concurrency: 8,
                            kda_state: kda,
                            host_cache_bytes,
                            kv_tier,
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
                    .unwrap()
            };
            let rep_auto = plan_kda(None, KvTierPlanMode::Spark);
            assert!(rep_auto.fits && rep_auto.placement_supported, "{kda:?} auto: {:?}", rep_auto.hints);
            let kda_state = KdaState::from_storage(kda).unwrap();
            let launch_kda = Launch::open(
                &view,
                Arc::new(Catalog::open(&view).unwrap()),
                &LaunchRequest {
                    purpose: Purpose::Serve,
                    programs: &programs,
                    sms: &[188, 188],
                    sparks: 4,
                    drafts: false,
                    kv_cache: MlaKvLayout::Fp8,
                    kda_state,
                    decode_rows: 64,
                    prefill_rows: 4096,
                    waves: 1,
                    context: 32768,
                    sequences: 8,
                    prefill: fitq_prefill::Request::Auto,
                    decode: fitq_decode::Request::AUTO,
                },
            )
            .unwrap();
            let gathered = gather(&launch_kda, 4, KvTierPlanMode::Spark, None, 64, None).unwrap();
            let spark0 = rep_auto
                .memory_layout
                .as_ref()
                .unwrap()
                .devices
                .iter()
                .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
                .unwrap();
            let per_rank_arena: u64 = spark0
                .items
                .iter()
                .filter(|i| i.group == OWNER_REMOTE_ARENA_KV)
                .map(|i| i.bytes)
                .sum();
            let spark_units = spark_kv_tier_capacity_units(
                per_rank_arena,
                4,
                &gathered.spark_kv_components().unwrap(),
            )
            .unwrap();
            let expected_auto = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::Spark,
                host_quota_bytes: gathered.raw_host_quota_bytes,
                explicit_host_budget: false,
                spark_vault_units: spark_units,
                native_unit_rows: 64,
                min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
                page_bytes: gathered.host_geometry.page_bytes,
                mark_bytes: gathered.host_geometry.mark_bytes,
                cache_max_entries: 64,
            })
            .unwrap();
            assert_eq!(expected_auto.sizing_mode, KvTierMarkSizingMode::AutoByteBounded);
            assert!(
                expected_auto.total_pinned_bytes > 0
                    && expected_auto.total_pinned_bytes <= AUTO_SPARK_MARK_MAX_BYTES,
                "Ling-3.3 {kda:?} auto must stay <= 4 GiB, got {} B",
                expected_auto.total_pinned_bytes
            );
            assert!(
                expected_auto.total_pinned_bytes < gathered.raw_host_quota_bytes / 4,
                "Ling-3.3 {kda:?} auto must not pin the full 32 GiB host quota"
            );
            assert_eq!(rep_auto.host_budget_bytes, expected_auto.total_pinned_bytes);
            assert_eq!(
                rep_auto.host_ledger.as_ref().unwrap().host_budget_bytes,
                expected_auto.total_pinned_bytes
            );

            // Explicit 16 GiB override exceeds 4 GiB auto cap and charges exact slot-aligned bytes.
            let rep_explicit = plan_kda(Some(16 << 30), KvTierPlanMode::Spark);
            assert!(rep_explicit.fits && rep_explicit.placement_supported, "{kda:?} explicit: {:?}", rep_explicit.hints);
            assert!(
                rep_explicit.host_budget_bytes > AUTO_SPARK_MARK_MAX_BYTES
                    && rep_explicit.host_budget_bytes <= (16 << 30),
                "Ling-3.3 {kda:?} explicit 16 GiB override got {} B",
                rep_explicit.host_budget_bytes
            );
            assert_eq!(
                rep_explicit.host_ledger.as_ref().unwrap().host_budget_bytes,
                rep_explicit.host_budget_bytes
            );
        }
        // Solver `host.prefix.*` allocations match exact planned `kv_tier_host` bytes (zero slack).
        let solved_prefix_bytes: u64 = admitted
            .solved
            .facts
            .allocations
            .iter()
            .filter(|a| a.id.starts_with("host.prefix."))
            .map(|a| a.bytes)
            .sum();
        assert_eq!(
            solved_prefix_bytes,
            spark.kv_tier_host.unwrap().total_pinned_bytes
        );
    }

    /// #1505 R3 Point 2: automatic Spark count selection on Ling-3.3 FITQ 2.0 stays within `[1, 2, 4]`,
    /// while explicit `SPARK_COUNT=3|5|6|7|8` succeeds and emits `[UNQUALIFIED_WORK]`.
    #[test]
    fn ling33_fitq2_auto_spark_count_stays_qualified_and_explicit_uneven_emits_unqualified_work() {
        let host = SimulatedHost::raptor();
        let dir = tempfile::tempdir().unwrap();
        write_stock_package(dir.path(), |_| "fq6", expert_code_4bpw, |_| {});
        let programs_dir = dir.path().join("programs");
        std::fs::create_dir_all(&programs_dir).unwrap();
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = catalog::Catalog::open(&view).unwrap();
        let programs = install(
            &programs_dir,
            &catalog.cfg,
            catalog.routed_programs(&view).unwrap(),
            &cuteafd_core::tp_units::FITQ_SPARK_WORLDS,
            true,
            exported_scratch,
        );
        static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), &FAMILIES).unwrap();
        let base_options = || PlanOptions {
            placement: ExpertPlacement::Local,
            vision: MediaMode::Off,
            spark_budget_bytes: Some(128 << 30),
            layout: Some(LayoutOptions {
                host_memory: Some(host.host_ram),
                rtx_bytes: vec![96 << 30],
                spark_bytes: 128 << 30,
                workspace_manifest: Some(programs.clone()),
                context_tokens: 32768,
                concurrency: 8,
                ..Default::default()
            }),
            ..Default::default()
        };
        for (available, want) in [(8usize, 4usize), (6, 4), (5, 4), (4, 4), (3, 2), (2, 2)] {
            let report = input.plan_spark_count(&base_options(), available, None).unwrap();
            assert!(report.fits && report.placement_supported, "auto {available}: {:?}", report.hints);
            assert_eq!(report.spark_ranks, want, "auto {available}");
            assert_eq!(report.spark_count_warning.is_some(), available != want, "auto {available}");
            assert!(
                report.unqualified_work_warnings.iter().all(|w| w.area != "fitq2_spark_world"),
                "auto {available} must not emit fitq2_spark_world: {:?}",
                report.unqualified_work_warnings
            );
        }
        for sparks in [3usize, 5, 6, 7, 8] {
            let report = input.plan_spark_count(&base_options(), 8, Some(sparks)).unwrap();
            assert!(report.fits && report.placement_supported, "explicit {sparks}: {:?}", report.hints);
            assert_eq!(report.spark_ranks, sparks, "explicit {sparks}");
            assert!(
                report
                    .unqualified_work_warnings
                    .iter()
                    .any(|w| w.area == "fitq2_spark_world" && w.family == "ling33"),
                "explicit {sparks} Sparks must emit fitq2_spark_world warning: {:?}",
                report.unqualified_work_warnings
            );
        }
    }
}
