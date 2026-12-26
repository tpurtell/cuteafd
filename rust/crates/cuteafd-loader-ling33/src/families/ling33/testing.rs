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
                    let program_class = if slots.class == cuteafd_loader_io::formats::fitq2::slots::SlotClass::H
                        && kernel == cuteafd_loader_io::formats::fitq2::slots::SlotKernel::A8Decode
                    {
                        cuteafd_loader_io::formats::fitq2::slots::SlotClass::X
                    } else {
                        slots.class
                    };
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
            index_page_for_kv_page, index_pages, owned_mla_layers, pool_index_pages, CacheLayout,
            KdaState, StateLayout, CSA_REPLAY_ROW_BYTES, CSA_TAIL_BYTES, INDEX_PAGE_BYTES,
        },
        catalog::{Catalog, Stored},
        dense::{DenseCore, DensePrecision},
        launch::{Launch, LaunchRequest},
        programs::{Purpose, StepPrograms, Twins},
        routed::{ep_tp, spark_rank_partition, ActivationClass, RoutedBank, RoutedRequest},
        step::StepShape,
    };
    use cuteafd_core::{DType, MlaKvLayout};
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
        let actual: BTreeSet<String> = idx["weight_map"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|name| !name.ends_with("_scale_inv"))
            .cloned()
            .collect();
        let expected: BTreeSet<String> = catalog::expected(&cfg).into_keys().collect();
        assert_eq!(actual.len(), 106_243);
        assert_eq!(actual, expected, "mounted Ling-3.3-flash tensor inventory must match catalog::expected 1:1");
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

        // Confirm ALL 10 FITQ 2.0 dense codes (fq2..fq6 + plain8) are present in the core catalog.
        let dense_codes_seen: BTreeSet<usize> = catalog
            .tensors
            .values()
            .filter(|t| matches!(t.role, Role::Layer { .. }))
            .filter_map(|t| match t.stored {
                Stored::Fitq { code } => Some(code),
                _ => None,
            })
            .collect();
        assert_eq!(dense_codes_seen.len(), 10, "expected all 10 fq2..fq6+plain8 dense codes, saw {dense_codes_seen:?}");

        // Verify DenseCore arena layout on TP1 and TP2 (f_proj/g_proj output-sharded BF16,
        // conv_w FP32 [3W, 4], indexer.w_ikw BF16 [288, 4096], w_kc_t/w_vc_t, inv_freq, stacks).
        let programs_json: Value = serde_json::from_slice(&std::fs::read(&programs_path).unwrap()).unwrap();
        let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        for gpus in [1usize, 2] {
            let shape = StepShape {
                gpus,
                gpu: 0,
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
                // Stacks keyed by q_proj and gate_proj stems (T8a Update 1).
                assert!(card.stacks.contains_key("model.layers.0.attention.q_proj"));
                assert!(card.stacks.contains_key("model.layers.0.mlp.gate_proj"));
                assert!(card.stacks.contains_key("model.layers.4.mlp.shared_experts.gate_proj"));
                // Exact mounted host charge includes exact staging lanes + up-to-4 MiB widen/transpose scratch (#45714).
                assert!(
                    card.exact_mount_host_bytes > (4 << 20),
                    "expected exact_mount_host_bytes > 4 MiB on card {gpu}, got {}",
                    card.exact_mount_host_bytes
                );
            }
        }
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
        // 64 sequences of 300 tokens = 320 KV pages need 128 index pages; pool_index_pages reserves 144 >= 128 (#45725).
        assert_eq!(pool_index_pages(320, 64), 144);
        assert_eq!(index_page_for_kv_page(0), (0, 0));
        assert_eq!(index_page_for_kv_page(3), (0, 48));
        assert_eq!(index_page_for_kv_page(4), (1, 0));
        assert_eq!(owned_mla_layers(&cfg, 0, 2), vec![7, 23, 39, 55, 71]);
        assert_eq!(owned_mla_layers(&cfg, 1, 2), vec![15, 31, 47, 63]);

        let c0 = CacheLayout::new(&cfg, 2, 0, MlaKvLayout::Fp8, 8, 16).unwrap();
        let c1 = CacheLayout::new(&cfg, 2, 1, MlaKvLayout::Fp8, 8, 16).unwrap();
        assert_eq!((c0.banks, c1.banks), (5, 4));
        assert_eq!(c0.index_history_pages, 2 + 16);
        assert_eq!(c0.index_bytes().unwrap(), 5 * (18 + 1) * 8_448);
        assert_eq!(c0.pool_logical_bytes().unwrap(), (18 + 1) * 4);
        assert_eq!(c1.index_bytes().unwrap(), 4 * (18 + 1) * 8_448);

        // Exact KDA replay bytes match T2's measured receipts (9,453,568 B at m64, 18,907,136 B at m128).
        let s64 = StateLayout::new(&cfg, 1, 0, MlaKvLayout::Fp8, KdaState::F32, 8, 2, 64).unwrap();
        let s128 = StateLayout::new(&cfg, 1, 0, MlaKvLayout::Fp8, KdaState::F32, 8, 2, 128).unwrap();
        assert_eq!(s64.kda.replay_layer_bytes(64).unwrap(), 9_453_568);
        assert_eq!(s128.kda.replay_layer_bytes(128).unwrap(), 18_907_136);
        assert_eq!(s64.tails_bytes().unwrap(), 9 * 8 * 1_680);
        assert_eq!(s64.index_replay_bytes().unwrap(), 9 * 64 * 640);
        let s_bf16 = StateLayout::new(&cfg, 1, 0, MlaKvLayout::Fp8, KdaState::Bf16, 8, 2, 64).unwrap();
        assert_eq!(s64.kda_state_bytes().unwrap(), 2 * s_bf16.kda_state_bytes().unwrap());

        // StepLayout matches all 39 step-buffers.md names and per-row widths on 1 and 2 GPUs.
        for gpus in [1usize, 2] {
            let layout = StepShape {
                gpus,
                gpu: 0,
                decode_rows: 64,
                prefill_rows: 4096,
                waves: 1,
                context: 4096,
                sequences: 4,
            }
            .layout(&cfg)
            .unwrap();
            let scale = 1usize / gpus;
            let _ = scale;
            for (name, bpr) in [
                ("kda_q", 16384 / gpus),
                ("kda_k", 16384 / gpus),
                ("kda_v", 16384 / gpus),
                ("kda_decay", 16384 / gpus),
                ("kda_gate", 16384 / gpus),
                ("kda_beta", 128 / gpus),
                ("kda_out", 16384 / gpus),
                ("half", 8192),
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
                assert_eq!(layout.step.view(name).unwrap().bytes(), 4096 * bpr, "step.{name} gpus={gpus}");
            }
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
                assert_eq!(decode_wave.view(name).unwrap().bytes(), 64 * bpr, "wave.{name} gpus={gpus}");
            }
            assert!(decode_wave.view("pool_table").is_some());
            assert!(decode_wave.view("page_table").is_some());
        }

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
    fn routed_dual_activation_ep2_tp2_six_spark_refusal_and_int8_decode_resolve() {
        assert_eq!(ep_tp(1).unwrap(), (1, 1));
        assert_eq!(ep_tp(2).unwrap(), (1, 2));
        assert_eq!(ep_tp(4).unwrap(), (2, 2));
        for (rank, expected) in [(0, (2, 0, 2, 0)), (1, (2, 0, 2, 1)), (2, (2, 1, 2, 0)), (3, (2, 1, 2, 1))] {
            assert_eq!(spark_rank_partition(4, rank).unwrap(), expected);
        }
        let err6 = format!("{:#}", ep_tp(6).unwrap_err());
        assert!(err6.contains("1280 % 6 != 0") && err6.contains("512 % 6 != 0") && err6.contains("2 Sparks") && err6.contains("4 Sparks"));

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
            assert_eq!(launch.decode_decision.decode, fitq_decode::Decode::INT8);
            assert!(launch.decode_decision.why_exact.is_none());
            // Verify EP2xTP2 staging on rank 3 -> ep_rank=1 (experts 256..512), tp_rank=1 (cols 640..1280).
            let staged = launch.bank.spark_layers(&view, 3, &[4, 64]).unwrap();
            for (_, plan) in staged {
                assert_eq!((plan.experts, plan.local_intermediate, plan.intermediate_start), (256, 640, 640));
                verify_fitq2_ep_expert_block(&plan, 1, 2, 512).unwrap();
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
        assert_eq!(fallback.decode_decision.decode, fitq_decode::Decode::EXACT);
        assert!(fallback.decode_decision.why_exact.is_some());
        assert!(Launch::open(
            &view,
            catalog_arc,
            &LaunchRequest {
                purpose: Purpose::Serve,
                programs: &no_a8_prog,
                sms: &[188],
                sparks: 2,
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

        // Verify 0-Spark gather + admit + plan_transfer run cleanly (no Sparks required, per T7 §1.5!).
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        let launch = Launch::open(
            &view,
            catalog,
            &LaunchRequest {
                purpose: Purpose::Plan,
                programs: &programs,
                sms: &[188, 188],
                sparks: 0,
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
            replies: Default::default(),
            decode_graphs: true,
            expert_usage: false,
            resident_weight_limit: None,
        })
        .unwrap();
        assert!(!inputs.weight_load.is_empty());
        let prior = admission::admit(&launch, &inputs, Default::default(), Default::default()).unwrap();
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
        let transferred = admission::plan_transfer(&launch, &inputs, prior).unwrap();
        assert_eq!(transferred.placement.onboard_layers, 68);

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

    #[test]
    fn planner_4bpw_ep1_tp2_ep2_tp2_shortfall_and_six_spark_refusal() {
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
        }

        // 3. 6 Sparks FITQ 2.0 must fail closed in both PlanInput::plan and Launch::open.
        let bad6 = input.plan(&PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 6 },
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
        let err6 = format!("{:#}", bad6.unwrap_err());
        assert!(
            err6.contains("6 Sparks") && err6.contains("1280"),
            "6-Spark FITQ 2.0 plan refusal message mismatch: {err6}"
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        let bad6_launch = format!(
            "{:#}",
            Launch::open(
                &view,
                catalog,
                &LaunchRequest {
                    purpose: Purpose::Serve,
                    programs: &programs,
                    sms: &[188, 188],
                    sparks: 6,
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
            bad6_launch.contains("1280 % 6 != 0") && bad6_launch.contains("512 % 6 != 0"),
            "6-Spark FITQ 2.0 launch refusal mismatch: {bad6_launch}"
        );

        // 4. Phase-2 official FP8 refusal hook fails closed cleanly without blocking FITQ 2.0.
        let fp8_err = crate::plan::Ling33
            .read_expert_catalog(dir.path(), &official_config(), None)
            .unwrap()
            .unwrap_err();
        assert!(fp8_err.to_string().contains("Phase-2") || fp8_err.to_string().contains("FITQ 2.0"));
    }
}
