//! Ling-3.3-flash config fixtures and stock `fitq v2.0.1` package/program generators for CPU tests.
use super::{
    cache::KdaState,
    catalog::{self, Forms, Operand, Role},
    programs,
    routed::{self, ActivationClass},
    Ling33Config,
};
use cuteafd_core::{Exl3RowPolicy, MlaKvLayout};
use cuteafd_loader_io::formats::fitq2::{
    fixture::{linear_extents, signs_record, write_package, PartSpec},
    MANIFEST,
};
use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use cuteafd_loader_plan::plan::fitq_bank::{offline_capacity_manifest, OfflineRecipe};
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

/// Representative dense code ladder exercising ALL 10 FITQ 2.0 dense codes (`fq2..fq6 + plain8`).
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
    const LADDER: [&str; 10] = [
        "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8",
    ];
    LADDER[layer % LADDER.len()]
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

/// Write a full-size header-only stock `fitq v2.0.1` Ling-3.3-flash package into `dir`:
/// - `model.word_embeddings.weight` as `int8row`
/// - `lm_head.weight` as `plain8` `rot_in=128, rot_out=1` (`Kind::InputRotated`)
/// - `attention.kv_a_proj_with_mqa.weight` as `plain8` `rot_in=128, rot_out=64` (`Kind::Decoded`)
/// - all 111 vision matrices as `fq6` `rot_out=1` (`linear_fc2` `rot_in=16`, others `rot_in=128`, `Kind::Decoded`)
/// - `f_proj`, `g_proj`, `b_proj`, `w_kc`, `w_vc`, `indexer.*`, conv1d, norms as `exact` BF16/F32
/// - dense core linears using `dense_code`
/// - all 68 × 512 routed experts using `expert_code`
pub fn write_stock_package(
    dir: &Path,
    dense_code: fn(&str) -> &'static str,
    expert_code: fn(usize) -> &'static str,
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
        let (layer, group) = match tensor.role {
            Role::Layer { layer, .. } => (layer as i64, "core"),
            Role::Expert { layer, .. } => (layer as i64, "experts"),
            Role::Vision => (-1, "vision"),
            _ => (-1, "core"),
        };
        let mut ensure_sign = |k: usize, rot_in: usize| -> String {
            let sign = if layer < 0 {
                format!("{group}.in.k{k}.r{rot_in}")
            } else {
                format!("L{layer}.in.{group}.k{k}.r{rot_in}")
            };
            if signs.insert(sign.clone()) {
                let (rec, mut parts) = signs_record(k, rot_in, (layer.max(0) as u32) * 31 + k as u32);
                parts[0].3.clear();
                records.push((sign.clone(), layer, (rec, parts)));
            }
            sign
        };
        let record = match (tensor.forms, tensor.role) {
            (Forms::Bf16, _) => exact("BF16"),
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
            (Forms::DecodedBf16, Role::Layer { operand: Operand::KvA, .. }) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                linear_extents("plain8", [n, k], [128, 64], &sign)
            }
            (Forms::DecodedBf16, Role::Vision) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let rot_in = if name.ends_with("mlp.linear_fc2.weight") { 16 } else { 128 };
                let sign = ensure_sign(k, rot_in);
                linear_extents("fq6", [n, k], [rot_in, 1], &sign)
            }
            (Forms::DecodedBf16, _) => exact("BF16"),
            (Forms::Core, _) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                linear_extents(dense_code(&name), [n, k], [128, 128], &sign)
            }
            (Forms::Expert, Role::Expert { expert, .. }) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = ensure_sign(k, 128);
                linear_extents(expert_code(expert), [n, k], [128, 128], &sign)
            }
            (Forms::Expert, _) => unreachable!("{name}"),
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

/// All 10 dense FITQ 2.0 codes in `(codebook_name, core_width_bits, suffix)` form.
const DENSE_CODE_SPECS: [(&str, usize, &str); 10] = [
    ("fitq_fq2", cuteafd_loader_io::formats::exl3_storage::FITQ_FQ2, "_fq2"),
    ("fitq_q3k2p5", cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K2P5, "_fq2p5"),
    ("fitq_fq3", cuteafd_loader_io::formats::exl3_storage::FITQ_FQ3, "_fq3"),
    ("fitq_q2k3p5", cuteafd_loader_io::formats::exl3_storage::FITQ_Q2K3P5, "_fq3p5"),
    ("fitq_t4", 4, "_fq4"),
    ("fitq_q3k4p5", cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K4P5, "_fq4p5"),
    ("fitq_q3k5", cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5, "_fq5"),
    ("fitq_q3k5p5", cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5P5, "_fq5p5"),
    ("fitq_q4k6", 6, ""),
    ("fitq_plain8", 8, "_k8"),
];

/// Generate `PROGRAMS.json` covering every Ling-3.3 dense FITQ (`fq2..fq6 + plain8`, 64-row max INT8 decode,
/// `q+k+v` & `gate+up` stacks) and BF16 GEMM shape on 1 and 2 cards.
pub fn dense_programs_of(cfg: &Ling33Config, include_a8_decode: bool) -> Value {
    use cuteafd_ffi::dense_trellis::{
        fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes, fitq_a8_scratch_bytes,
        FITQ_A8_DECODE_MAX_ROWS,
    };
    use cuteafd_loader_placement::{formats::trellis_core::CoreSplit, placement::AttentionPlacement};
    const DECODE: usize = FITQ_A8_DECODE_MAX_ROWS;

    let (mut encoded, mut exact, mut stacks) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for (name, tensor) in catalog::expected(cfg) {
        let [n, k] = tensor.shape[..] else { continue };
        if name == catalog::HEAD {
            encoded.insert((k, n, 1));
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
                    encoded.insert((k, n, 1));
                    exact.insert((k, n));
                }
                (_, Some(CoreSplit::Output)) => {
                    encoded.insert((k, n / gpus, 1));
                    exact.insert((k, n / gpus));
                    if operand == Operand::Gate {
                        stacks.insert((k, vec![n / gpus, n / gpus]));
                    } else if operand == Operand::Q {
                        stacks.insert((k, vec![n / gpus, n / gpus, n / gpus]));
                    }
                }
                (_, Some(CoreSplit::Input)) => {
                    encoded.insert((k / gpus, n, gpus));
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
    for (book, bits, suffix) in DENSE_CODE_SPECS {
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
        for &(k, n, side) in &encoded {
            let head = n == cfg.vocab;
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
    routed_programs: Fitq2RoutedPrograms,
    cards: &[usize],
    sparks: &[usize],
    include_a8_decode: bool,
) -> PathBuf {
    let Fitq2RoutedPrograms::Slots(slots) = routed_programs else {
        panic!("Ling-3.3-flash uses FITQ 2.0 slot programs only");
    };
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
        let activation = match class {
            ActivationClass::Unclamped => "silu",
            ActivationClass::Clamp10 => "silu_post_clamp",
        };
        let swiglu_limit = match class {
            ActivationClass::Unclamped => Value::Null,
            ActivationClass::Clamp10 => json!(10.0),
        };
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
            let local_experts = geom.experts as usize / ep_groups;
            for policy in &policies {
                for capacity in policy.capacities(Exl3RowPolicy::Nearest, 4096).unwrap() {
                    let kernel = policy.slot_kernel(capacity);
                    let prefill = capacity > 128;
                    let a8 = kernel.a8();
                    let mut manifest = offline_capacity_manifest(
                        geom,
                        OfflineRecipe::Slots { spark },
                        local_width,
                        local_experts,
                        capacity,
                        prefill && a8,
                    );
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
                        "bits": routed_programs.bits(),
                        "decode_capacity": !prefill,
                        "direct": false,
                        "activations": if a8 { "a8" } else { "a16" },
                        "native_info_version": cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
                        "fitq2_slots": {
                            "abi_version": 1,
                            "slot_count": 4,
                            "slot_class": slots.class.name(),
                            "menu": kernel.menu(slots.class),
                            "fitq_code_menu": kernel.menu_mask(slots.class),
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
                }
            }
        }
    }
    programs_path
}

/// Install a complete `PROGRAMS.json` (all step programs + all dense programs) and both routed packages
/// into `dir`, returning the path to `PROGRAMS.json`.
pub fn install(
    dir: &Path,
    cfg: &Ling33Config,
    routed_programs: Fitq2RoutedPrograms,
    sparks: &[usize],
    include_a8_decode: bool,
    scratch: impl Fn(&str) -> usize,
) -> PathBuf {
    let path = write_routed_packages(dir, routed_programs, &[1, 2], sparks, include_a8_decode);
    let mut all = dense_programs_of(cfg, include_a8_decode);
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
    std::fs::write(&path, serde_json::to_vec(&all).unwrap()).unwrap();
    path
}

/// Default test scratch matching T2's CSA top-k prefill ceiling.
pub fn exported_scratch(name: &str) -> usize {
    match name {
        "ling33_index_topk_prefill_m4096" => 256 << 20,
        _ => 1 << 20,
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
