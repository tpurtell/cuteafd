//! A GLM-5.4 FITQ 2.0 package in full size: real names, shapes and headers, no data.
use super::{catalog::{self, Forms, Operand, Role}, live, routed, GlmLoopConfig};
use cuteafd_core::Exl3RowPolicy;
use cuteafd_loader_io::formats::fitq2::{fixture::{linear_extents, linear_record, signs_record, write_package, PartSpec}, MANIFEST};
use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
use cuteafd_loader_plan::plan::fitq_bank::{offline_capacity_manifest, OfflineRecipe};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// `config.json` of zai-org/GLM-5.4-BF16.
pub fn official_config() -> Value {
    serde_json::from_str(include_str!("../../../tests/a546af7b-config.json")).unwrap()
}

pub fn config() -> Value {
    let mut config = official_config();
    config["quantization_config"] = json!({"quant_method": "fitq", "version": "2.0", "tile_order": "input_major",
        "manifest": MANIFEST});
    config
}

/// `config.json` of Inferact/GLM-5.4-DFlash2.
pub fn drafter_config() -> Value {
    serde_json::from_str(include_str!("../../../tests/428b7939-dflash2-config.json")).unwrap()
}

/// The code of a routed expert's matrices: about 4 bits, in two codes per layer.
pub fn expert_code(expert: usize) -> &'static str {
    if expert % 2 == 0 { "fq4" } else { "fq3p5" }
}

/// Write the package as the encoder does: a 6-bit core, [`expert_code`] experts, the embedding as `int8row`, and
/// one set of input signs per layer and width. `edit` changes the manifest before it is written.
pub fn write(dir: &Path, edit: impl Fn(&mut Value)) {
    write_with(dir, |_| false, edit);
}

/// [`write`], with the tensors that `keep` names left in BF16.
pub fn write_with(dir: &Path, keep: impl Fn(&str) -> bool, edit: impl Fn(&mut Value)) {
    write_package_with(dir, keep, expert_code, &[], edit);
}

/// [`write`], with `code` for each expert's matrices.
pub fn write_experts(dir: &Path, code: fn(usize) -> &'static str) {
    write_package_with(dir, |_| false, code, &[], |_| {});
}

/// [`write_experts`] with real codes in [`live::EXPERTS`] of `layers`. Everything else is a hole in the file and reads
/// as zeros. [`live::reference`] belongs to [`live::code`].
pub fn write_live(dir: &Path, layers: &[usize], code: fn(usize) -> &'static str) {
    write_package_with(dir, |_| false, code, layers, |_| {});
}

fn write_package_with(dir: &Path, keep: impl Fn(&str) -> bool, code: fn(usize) -> &'static str, live: &[usize],
    edit: impl Fn(&mut Value)) {
    let config = config();
    let cfg = GlmLoopConfig::from_hf(&config).unwrap();
    let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
    let mut signs = BTreeSet::new();
    for (name, tensor) in catalog::expected(&cfg) {
        let shape = tensor.shape;
        let exact = |dtype| (json!({"kind":"exact","dtype":dtype,"role":"exact","shape":shape}),
            vec![PartSpec("data", dtype, shape.clone(), Vec::new())]);
        let (layer, group) = match tensor.role {
            Role::Layer { layer, .. } => (layer as i64, "core"),
            Role::Expert { layer, .. } => (layer as i64, "experts"),
            _ => (-1, "core"),
        };
        let filled = |expert: Option<usize>| layer >= 0 && live.contains(&(layer as usize)) && group == "experts"
            && expert.is_none_or(|expert| live::EXPERTS.contains(&expert));
        let mut linear = |code| {
            let [n, k] = shape[..] else { unreachable!("{name}") };
            let sign = if layer < 0 { format!("head.in.{group}.k{k}") } else { format!("L{layer}.in.{group}.k{k}") };
            if signs.insert(sign.clone()) {
                let (record, mut parts) = signs_record(k, 128, live::sign_seed(layer.max(0) as usize, k));
                if !filled(None) { parts[0].3.clear(); }
                records.push((sign.clone(), layer, (record, parts)));
            }
            match tensor.role {
                Role::Expert { layer, expert, operand } if filled(Some(expert)) =>
                    linear_record(code, [n, k], [128, 128], &sign, live::seed(layer, expert, operand)),
                _ => linear_extents(code, [n, k], [128, 128], &sign),
            }
        };
        let record = match (tensor.forms, tensor.role) {
            _ if keep(&name) => exact("BF16"),
            (Forms::Bf16, _) => exact("BF16"),
            (Forms::F32, _) => exact("F32"),
            (Forms::Embedding, _) => (json!({"kind":"int8row","role":"embedding","shape":shape}),
                vec![PartSpec("scale", "F16", vec![shape[0]], Vec::new()), PartSpec("u8", "U8", shape.clone(), Vec::new())]),
            (Forms::Expert, Role::Expert { expert, .. }) => linear(code(expert)),
            (Forms::Expert | Forms::Core, _) => linear("fq6"),
        };
        records.push((name, layer, record));
    }
    write_package(dir, config, records, |manifest| {
        manifest["meta"]["names"] = json!({"embedding": catalog::EMBEDDING, "head": catalog::HEAD, "layers": catalog::LAYERS,
            "experts": "mlp.experts"});
        edit(manifest);
    });
}

/// `PROGRAMS.json` with every dense program of GLM-5.4 on one and two cards, as the exporter writes them: FITQ `fq6` and
/// `plain8`, each in 16 bits, as INT8 prefill and as INT8 decode, `gate` and `up` also stacked, and the BF16 programs.
pub fn dense_programs() -> Value {
    use cuteafd_ffi::dense_trellis::{fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes, fitq_a8_scratch_bytes,
        FITQ_A8_DECODE_MAX_ROWS};
    use cuteafd_loader_placement::{formats::trellis_core::CoreSplit, placement::AttentionPlacement};
    const DECODE: usize = FITQ_A8_DECODE_MAX_ROWS;
    let cfg = GlmLoopConfig::from_hf(&config()).unwrap();
    // Inputs, outputs, and 2 if the inputs are split.
    let (mut encoded, mut exact, mut stacks) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for (name, tensor) in catalog::expected(&cfg) {
        let [n, k] = tensor.shape[..] else { continue };
        if name == catalog::HEAD { encoded.insert((k, n, 1)); continue; }
        let Role::Layer { layer, operand } = tensor.role else { continue };
        if layer == cfg.layers { continue; }
        for gpus in [1, 2] {
            match (operand, catalog::core_split(name.strip_suffix(".weight").unwrap_or(&name), AttentionPlacement::Context)) {
                (_, Some(CoreSplit::Whole)) => { encoded.insert((k, n, 1)); exact.insert((k, n)); }
                (_, Some(CoreSplit::Output)) => {
                    encoded.insert((k, n / gpus, 1));
                    exact.insert((k, n / gpus));
                    if operand == Operand::Gate { stacks.insert((k, n / gpus)); }
                }
                (_, Some(CoreSplit::Input)) => { encoded.insert((k / gpus, n, gpus)); exact.insert((k / gpus, n)); }
                (Operand::KvA | Operand::IndexQ, None) => { exact.insert((k, n)); }
                (Operand::IndexK, None) => { exact.insert((k, n + cfg.index_heads)); }
                _ => {}
            }
        }
    }
    let mut programs = std::collections::BTreeMap::<String, Value>::new();
    let mut add = |name: &str, rows: usize, pointers: &[String], scalars: usize, scratch: Value, geometry: Value| {
        programs.insert(name.to_owned(), json!({"name":name,"capacity_rows":rows,"geometry":geometry,
            "pointers":pointers.iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
            "scalars":vec![json!({"type":"int32"}); scalars],"scratch_bytes_at_capacity":scratch}));
    };
    let list = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
    for (k, n) in exact {
        add(&format!("draft_bf16_k{k}_n{n}"), 4096, &list(&["x", "w", "out"]), 1, json!({}),
            json!({"width":k,"outputs":n,"output_dtype":"torch.bfloat16","reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]}));
    }
    let dense = |name: &str| format!("dense_trellis_k6_{name}");
    let (mut policies, mut records) = (Vec::new(), Vec::new());
    for (book, bits, suffix) in [("fitq_q4k6", 6, ""), ("fitq_plain8", 8, "_k8")] {
        let int8 = |k: usize, n: usize, rows: usize| json!({"input_features":k,"output_features":n,"codebook":book,
            "max_rows":rows,"exact_row_cap":rows,"activation_precision":"int8_k128"});
        let with = |mut geometry: Value, more: Value| {
            geometry.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            geometry
        };
        let core = |side: usize| json!({"abi_version":1,"fitq_abi":1,"bits":bits,"sharded_side":side,"rotation_count":1,"input_dtype":"bf16"});
        for &(k, n, side) in &encoded {
            let head = n == cfg.vocab_size;
            let dtype = if head { "f32" } else { "bf16" };
            let native = format!("trellis_glm_k{k}_n{n}_s{side}_{book}{suffix}");
            let (input, output) = (format!("trellis_input_k{k}_bf16_fitq2"), format!("trellis_output_n{n}_{dtype}"));
            let splits = k.div_ceil(1024);
            let geometry = json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,"max_rows":4096,
                "sharded_side":side,"split_k_blocks":8,"splits":splits,"input_dtype":"bf16","ctas_per_sm":4,"fitq_abi":1,"rotation_count":1});
            add(&dense(&input), 4096, &list(&["input", "suh", "rotated", "input_block_scales"]), 2, json!({}),
                json!({"features":k,"input_dtype":"bf16","output_dtype":"bf16","k_order":"fitq2","max_rows":4096}));
            add(&dense(&output), 4096, &list(&["input", "svh", "output"]), 2, json!({}),
                json!({"features":n,"output_dtype":dtype,"max_rows":4096}));
            add(&dense(&native), 4096, &list(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]), 3,
                json!({"partial":4096 * splits * n * 4}), geometry);
            let mut policy = json!({"shape":format!("glm_k{k}_n{n}_s{side}"),"input_features":k,"output_features":n,"sharded_side":side,
                "codebook":book,"bits":bits,"native_program":native,"native_input":input,"output_program":output});
            if !head {
                let (prefill, step, decode) = (format!("{native}_a8"), format!("trellis_input_k{k}_n{n}_{book}_a8_decode"),
                    format!("{native}_a8_decode"));
                add(&dense(&prefill), 4096, &list(&["x", "suh", "payload", "scratch", "output"]), 2,
                    json!({"scratch":fitq_a8_scratch_bytes(4096, k).unwrap()}),
                    with(with(int8(k, n, 4096), core(side)), json!({"fused_h128_ingress":true})));
                add(&dense(&step), DECODE, &list(&["x", "suh", "scratch"]), 2,
                    json!({"scratch":fitq_a8_decode_scratch_bytes(DECODE, k, n).unwrap()}), int8(k, n, DECODE));
                add(&dense(&decode), DECODE, &list(&["payload", "scratch", "output"]), 2,
                    json!({"scratch":fitq_a8_decode_core_scratch_bytes(DECODE, k, n, true).unwrap()}),
                    with(with(int8(k, n, DECODE), core(side)), json!({"prequant_input":true,"counter_owner":true})));
                policy["a8_program"] = json!(prefill);
                policy["a8_decode_input"] = json!(step);
                policy["a8_decode_program"] = json!(decode);
            }
            policies.push(policy);
        }
        for &(k, n) in &stacks {
            let (step, core_name, output) = (format!("trellis_input_glm_gate_up_n{n}_{book}_a8_decode"),
                format!("trellis_glm_gate_up_n{n}_{book}_a8_decode"), format!("trellis_output_glm_gate_up_n{n}"));
            let scratch = json!({"scratch":fitq_a8_decode_scratch_bytes(DECODE, k, 2 * n).unwrap()});
            add(&dense(&step), DECODE, &list(&["x", "suh", "scratch"]), 2, scratch.clone(), int8(k, 2 * n, DECODE));
            add(&dense(&core_name), DECODE, &list(&["payload_0", "payload_1", "scratch", "output"]), 2, scratch,
                with(with(int8(k, 2 * n, DECODE), core(1)), json!({"prequant_input":true,"counter_owner":true,"output_widths":[n, n]})));
            add(&dense(&output), DECODE, &list(&["input", "svh_0", "svh_1", "output"]), 2, json!({}),
                json!({"features":2 * n,"widths":[n, n],"output_dtype":"bf16","max_rows":DECODE,"exact_row_cap":DECODE}));
            records.push(json!({"stack":format!("glm_gate_up_n{n}"),"input_features":k,"output_widths":[n, n],"bits":bits,"codebook":book,
                "input_program":step,"input_owner":2 * n,"core_program":core_name,"output_program":output}));
        }
    }
    json!({"families":{"dense_trellis_k6":{"abi_version":1,"fitq_abi":1,"row_policies":policies,"a8_decode_stacks":records}},
        "programs":programs.into_values().collect::<Vec<_>>()})
}

/// The matrices of a layer that a package may encode, but for the experts.
pub const CORE: [Operand; 6] = [Operand::QA, Operand::QB, Operand::O, Operand::Gate, Operand::Up, Operand::Down];

/// Install the INT8 programs of `routed` for each number of `cards` and for every rank of `sparks` beside an empty
/// `PROGRAMS.json`, and return the path of that file. The records are complete; the buffers are those of the
/// exporter's recipe.
pub fn write_programs(dir: &Path, routed: Fitq2RoutedPrograms, cards: &[usize], sparks: &[usize]) -> PathBuf {
    let Fitq2RoutedPrograms::Slots(slots) = routed else { panic!("GLM-5.4 has slot programs only") };
    let programs = dir.join("PROGRAMS.json");
    std::fs::write(&programs, b"{\"programs\":[]}").unwrap();
    let layouts = cards.iter().map(|&cards| (format!("rtx-tp{cards}"), cards, false))
        .chain(sparks.iter().flat_map(|&world| (0..world).map(move |rank| (format!("tp{world}-rank{rank}"), world, true))));
    for (layout, world, spark) in layouts {
        let layout = dir.join("exl3").join(routed::package_name(routed)).join(layout);
        for capacity in routed::PROGRAMS.capacities(Exl3RowPolicy::Nearest, 4096).unwrap() {
            let (kernel, prefill) = (routed::PROGRAMS.slot_kernel(capacity), capacity > 128);
            let mut manifest = offline_capacity_manifest(routed::GEOMETRY, OfflineRecipe::Slots { spark },
                2048 / world, 256, capacity, prefill);
            for (key, value) in json!({
                "intermediate":2048 / world, "experts":256, "top_k":8, "swiglu_limit":null, "compute":[12, u8::from(spark)],
                "sms":if spark { 48 } else { 188 }, "output_dtype":if spark { "bf16" } else { "fp32" }, "codebook":"fitq", "fitq_abi":1, "fitq2_routed_layout":"option_c_input_major",
                "bits":routed.bits(), "decode_capacity":!prefill, "direct":false, "activations":"a8",
                "native_info_version":cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
                "fitq2_slots":{"abi_version":1, "slot_count":4, "slot_class":slots.class.name(), "menu":kernel.menu(slots.class),
                    "fitq_code_menu":kernel.menu_mask(slots.class), "tile_order":"input_major", "path":kernel.path()},
            }).as_object().unwrap() {
                manifest[key] = value.clone();
            }
            if prefill { manifest["fitq_ws_a8"] = json!({"shared_fc1_rotation":spark}); }
            else { manifest["a8_decode"] = true.into(); }
            let dir = layout.join(routed::PROGRAMS.export(capacity));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        }
    }
    programs
}
