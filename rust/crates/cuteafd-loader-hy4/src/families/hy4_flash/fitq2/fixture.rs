//! A Hy4-flash FITQ 2.0 package in full size: real shapes and headers, no data. The code mix is invented.
use std::path::Path;

use cuteafd_ffi::dense_trellis::{fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes};
use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, write_package, PartSpec};
use cuteafd_loader_io::formats::fitq2::slots::{SlotKernel, FITQ2_CODE_LADDER};
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use cuteafd_loader_plan::plan::fitq_bank::offline_capacity_manifest;
use serde_json::{json, Value};

use super::*;

/// `config.json` of the release with invented Engram tables of 160 rows.
pub fn config() -> Value {
    let sparse = |layer: usize| layer == 0 || layer % 4 == 1;
    let rope = |theta: f64| json!({"rope_type":"default","rope_theta":theta,"mrope_interleaved":true,"mrope_section":[12,10,10]});
    let rows = vec![vec![10; 8]; 2];
    let vision = json!({"hidden_size":1152,"num_hidden_layers":27,"num_attention_heads":16,"num_key_value_heads":16,
            "intermediate_size":4304,"out_hidden_size":3072,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":1,
            "spatial_patch_size":1,"num_channels":3,"max_image_size":2048,"cat_extra_token":0,"learnable_mlp_pooling_size":0,
            "hidden_act":"gelu","interpolate_mode":"bilinear","projector_type":"rmsnorm_mlp_adapter","rms_norm_eps":1e-5});
    // In parts: one `json!` of this size exceeds the macro recursion limit.
    let text = [json!({
            "vocab_size":120832, "hidden_size":3072, "num_hidden_layers":42, "intermediate_size":13824,
            "max_position_embeddings":1048576, "rms_norm_eps":1e-5, "hidden_act":"silu", "attention_bias":false,
            "enable_ihc":true, "use_mla":true, "gated_mla":true, "enable_lm_head_fp32":true,
            "moe_router_enable_expert_bias":true, "moe_router_use_sigmoid":true,
            "compressed_indexer_key_pooling":"gated", "compressed_indexer_skip_fine_select":true, "learnable_sink":true,
            "sandwich_norm":true, "use_compressed_indexer":true, "use_dsa":true, "dsa_skip_attn_post_norm":false
    }), json!({
            "hc_mult":4, "hc_eps":1e-6, "hc_magnitude":2.0, "q_lora_rank":1024, "kv_lora_rank":512,
            "qk_nope_head_dim":192, "qk_rope_head_dim":64, "v_head_dim":256, "num_attention_heads":32,
            "swa_num_attention_heads":64, "swa_qk_nope_head_dim":192, "swa_qk_rope_head_dim":64, "swa_v_head_dim":256,
            "sliding_window":512, "compressed_indexer_head_dim":128, "compressed_indexer_num_attention_heads":16,
            "compressed_indexer_compress_ratio":4, "compressed_indexer_group_topk":512,
            "compressed_indexer_candidate_topk":2048, "n_routed_experts":512, "num_experts_per_tok":16,
            "moe_intermediate_size":1536, "routed_expert_hidden_size":1536, "n_shared_experts":1, "n_group":1,
            "topk_group":1, "norm_topk_prob":true, "routed_scaling_factor":3.998, "swiglu_limit":10.0
    }), json!({
            "engram_layer_ids":[2,12,22,32], "engram_max_ngram_size":3, "engram_n_embed_per_ngram":768,
            "engram_n_head_per_ngram":8, "engram_pad_id":120002, "engram_seed":0, "engram_fp8_embedding":true,
            "engram_lookup_table_size":120818,
            "engram_layer_head_vocab_sizes":{"2":rows,"12":rows,"22":rows,"32":rows},
            "layer_types":(0..42).map(|l| if sparse(l) { "deepseek_sparse_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
            "mlp_layer_types":(0..42).map(|l| if l == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>(),
            "rope_parameters":{"deepseek_sparse_attention":rope(1e7),"sliding_attention":rope(1e4)}
    })];
    let text: serde_json::Map<_, _> = text.into_iter().flat_map(|part| part.as_object().unwrap().clone()).collect();
    json!({
        "model_type":"hy_v4_flash", "architectures":["HYV4FlashForConditionalGeneration"],
        "eos_token_id":120025, "image_token_id":120120, "video_token_id":120124, "image_start_token_id":120118,
        "image_end_token_id":120119, "vision_start_token_id":120118,
        "dfly_num_hidden_layers":5, "dfly_target_kv_layers":[25,29,33,37,41], "dfly_target_index_layer":[25,29,33,37,41],
        "dfly_target_index_topk":2048, "dfly_mask_token_id":120009, "dfly_enable_hidden_correction":true,
        "dfly_mtp_fusion":"slot0", "speculative_config":{"method":"dfly", "num_speculative_tokens":5},
        "vision_config":vision, "text_config":text
    })
}

/// The code of an expert's gate/up or down matrix. Every layer has three codes, the package has every code a
/// routed program decodes.
pub fn expert_code(layer: usize, expert: usize, down: bool) -> &'static str {
    let codes = || FITQ2_CODE_LADDER.iter().filter(|(_, code)| SlotPrograms::for_codes([*code], true).is_ok());
    codes().cycle().nth(layer + (expert + usize::from(down)) % 3).unwrap().0
}

/// The code of a dense matrix of the target: attention `fq6`, the rest `plain8`.
pub fn dense_code(stem: &str) -> &'static str {
    if stem.contains(".self_attn.") { "fq6" } else { "plain8" }
}

fn exact(dtype: &'static str, shape: &[usize]) -> (Value, Vec<PartSpec>) {
    (json!({"kind":"exact","dtype":dtype,"role":"exact","shape":shape}), vec![PartSpec("data", dtype, shape.to_vec(), Vec::new())])
}

fn signs(n: usize, block: usize) -> (Value, Vec<PartSpec>) {
    let (record, mut parts) = signs_record(n, block, 1);
    parts[0].3.clear();
    (record, parts)
}

/// The record of input signs of a dense matrix: matrices that read the same rows share one.
pub fn sign_record(stem: &str) -> String {
    const GROUPS: [(&str, &[&str]); 4] = [
        ("self_attn.linear_gate", &["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"]),
        ("mlp.gate_proj", &["mlp.up_proj"]),
        ("mlp.shared_experts.gate_proj", &["mlp.shared_experts.up_proj", "mlp.routed_expert_down_proj"]),
        ("engram_layer.value_proj", &["engram_layer.key_projs.0", "engram_layer.key_projs.1", "engram_layer.key_projs.2",
            "engram_layer.key_projs.3"]),
    ];
    let first = GROUPS.iter().find_map(|(first, others)| others.iter()
        .find_map(|other| Some(format!("{}{first}", stem.strip_suffix(other)?))));
    format!("in.{}", first.as_deref().unwrap_or(stem))
}

/// Write the package. `edit` changes the manifest before it is written.
pub fn write(dir: &Path, edit: impl Fn(&mut Value)) {
    write_with(dir, |_| None, edit);
}

/// [`write`] with another code for the matrices `code` names.
pub fn write_with(dir: &Path, code: impl Fn(&str) -> Option<&'static str>, edit: impl Fn(&mut Value)) {
    write_config(dir, config(), code, edit);
}

pub fn write_config(dir: &Path, config: Value, code: impl Fn(&str) -> Option<&'static str>, edit: impl Fn(&mut Value)) {
    let cfg = Hy4FlashConfig::from_hf(&config).unwrap();
    let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
    for (name, tensor) in expected_target(&cfg).unwrap() {
        let layer = tensor.layer;
        let record = match tensor.storage {
            Storage::F32 => exact("F32", &tensor.shape),
            Storage::I32 => exact("I32", &tensor.shape),
            Storage::MappedEngram => exact("BF16", &tensor.shape),
            Storage::Bf16 if name == EMBEDDING => {
                let [rows, cols] = tensor.shape[..] else { unreachable!() };
                (json!({"kind":"int8row","role":"embedding","shape":[rows,cols]}),
                    vec![PartSpec("scale", "F16", vec![rows], Vec::new()), PartSpec("u8", "U8", vec![rows, cols], Vec::new())])
            }
            Storage::Bf16 if name.ends_with(".weight") && tensor.shape.len() == 2
                && (name == HEAD_WEIGHT || runs_encoded(&tensor.stem) && !name.ends_with(".q_a_proj.weight")
                    || decoded_view(&cfg, &tensor.stem).is_some()) =>
            {
                let [n, k] = tensor.shape[..] else { unreachable!() };
                let sign = sign_record(&tensor.stem);
                if !records.iter().any(|(name, ..)| *name == sign) { records.push((sign.clone(), layer, signs(k, 128))); }
                let (default, rot_out) = if name == HEAD_WEIGHT { ("fq6", 1) } else { (dense_code(&tensor.stem), 128) };
                linear_extents(code(&name).unwrap_or(default), [n, k], [128, rot_out], &sign)
            }
            Storage::Bf16 => exact("BF16", &tensor.shape),
        };
        records.push((name, layer, record));
    }
    let (latent, inner) = (cfg.routed_expert_hidden, cfg.moe_intermediate);
    for layer in cfg.routed_layers() {
        let prefix = format!("model.layers.{layer}.mlp.experts");
        let shared = format!("in.{prefix}.gate_up");
        records.push((shared.clone(), layer as i64, signs(latent, 128)));
        for expert in 0..cfg.experts {
            let sign = format!("in.{prefix}.{expert}.down");
            records.push((sign.clone(), layer as i64, signs(inner, 128)));
            for (name, shape, sign, down) in [("gate_up", [2 * inner, latent], &shared, false), ("down", [latent, inner], &sign, true)] {
                let name = format!("{prefix}.{expert}.{name}");
                let code = code(&name).unwrap_or(expert_code(layer, expert, down));
                records.push((name, layer as i64, linear_extents(code, shape, [128, 128], sign)));
            }
        }
    }
    let dfly = Hy4DflyConfig::from_hf(&config, &cfg).unwrap().unwrap();
    for (name, shape) in draft::tensor_shapes(&cfg, &dfly) {
        let record = match code(&name) {
            Some(code) => {
                let sign = format!("in.{name}");
                records.push((sign.clone(), -1, signs(shape[1], 128)));
                let rot_out = if name.ends_with(".kv_a_proj_with_mqa.weight") { 64 } else { 128 };
                let (mut record, parts) = linear_extents(code, [shape[0], shape[1]], [128, rot_out], &sign);
                record["role"] = json!("mtp");
                (record, parts)
            }
            None => exact("BF16", &shape),
        };
        records.push((name, -1, record));
    }
    records.push((format!("{}proj.weight", draft::CONFIDENCE_HEAD), -1, exact("BF16", &[1, cfg.hidden])));
    for (name, shape) in VisionContract::from_config(&config).unwrap().tensor_shapes() {
        let record = match shape[..] {
            [n, k] if VisionContract::is_native_fq6_matrix(&name) => {
                let sign = format!("in.{name}");
                let rot_in = VisionContract::expected_native_fq6_rot_in(&name).unwrap();
                records.push((sign.clone(), -1, signs(k, rot_in)));
                let (mut rec, parts) = linear_extents("fq6", [n, k], [rot_in, 1], &sign);
                rec["role"] = json!("vision");
                (rec, parts)
            }
            _ => exact("BF16", &shape),
        };
        records.push((name, -1, record));
    }
    write_package(dir, config, records, edit);
}

/// The dense shapes with FITQ programs: name, inputs, outputs, and 2 for split inputs.
pub const PROGRAM_SHAPES: [(&str, usize, usize, usize); 22] = [
    ("q_a", 3072, 1024, 1),
    ("q_b_dsa", 1024, 8192, 1),
    ("q_b_dsa_tp2", 1024, 4096, 1),
    ("q_b_swa", 1024, 16384, 1),
    ("kv_b_dsa", 512, 14336, 1),
    ("kv_b_dsa_tp2", 512, 7168, 1),
    ("kv_b_swa", 512, 28672, 1),
    ("gate_dsa", 3072, 8192, 1),
    ("gate_dsa_tp2", 3072, 4096, 1),
    ("gate_swa", 3072, 16384, 1),
    ("o_dsa", 8192, 3072, 1),
    ("o_dsa_tp2", 4096, 3072, 2),
    ("o_swa", 16384, 3072, 1),
    ("o_swa_tp2", 8192, 3072, 2),
    ("dense_gate_up", 3072, 13824, 1),
    ("dense_gate_up_tp2", 3072, 6912, 1),
    ("dense_down", 13824, 3072, 1),
    ("dense_down_tp2", 6912, 3072, 2),
    ("shared_gate_up", 3072, 1536, 1),
    ("shared_gate_up_tp2", 3072, 768, 1),
    ("shared_down", 1536, 3072, 1),
    ("shared_down_tp2", 768, 3072, 2),
];

const DRAFT_SHAPES: [(&str, usize, usize, usize); 6] = [("draft_gate_up", 3072, 9216, 1), ("draft_gate_up_tp2", 3072, 4608, 1),
        ("draft_down", 9216, 3072, 1), ("draft_down_tp2", 4608, 3072, 2),
        ("draft_join", 6144, 3072, 1), ("draft_logit_down", 3072, 128, 1)];

/// The codes a build adds with `CUTEAFD_FITQ_DENSE_CODES`.
pub const EXTRA_CODES: [&str; 4] = ["fq4", "fq4p5", "fq5", "fq5p5"];

/// The dense part of `PROGRAMS.json` as the exporter writes it for [`PROGRAM_SHAPES`]: `fq6` and `plain8`, INT8
/// prefill for all but `kv_b`, and a fused decode program for `plain8`. `edit` changes it.
pub fn programs(edit: impl Fn(&mut Value)) -> Value {
    programs_with(&[], edit)
}

/// [`programs`] of a build with some of the [`EXTRA_CODES`].
pub fn programs_with(extra: &[&str], edit: impl Fn(&mut Value)) -> Value {
    build(extra, false, edit)
}

/// The outputs that the INT8 decode input step of `k` inputs is compiled for: those of the widest matrix, whose core
/// counts arrivals.
pub fn int8_input_owner(k: usize) -> usize {
    PROGRAM_SHAPES.iter().chain(&DRAFT_SHAPES).filter(|shape| shape.1 == k && !shape.0.starts_with("kv_b")).map(|shape| shape.2).max().unwrap()
}

/// The pairs that INT8 decode runs in one launch: name, outputs of each matrix, and whether it has its own input step.
const STACKS: [(&str, usize, bool); 4] = [("dense_gate_up_stack", 13824, true), ("dense_gate_up_stack_tp2", 6912, true),
    ("shared_gate_up_stack", 1536, false), ("shared_gate_up_stack_tp2", 768, false)];

/// [`programs_with`] of a build with `hy4f` in `CUTEAFD_FITQ_A8_DECODE` if `int8_decode` is set.
pub fn build(extra: &[&str], int8_decode: bool, edit: impl Fn(&mut Value)) -> Value {
    let extra = extra.iter().map(|code| {
        let bits = FITQ2_CODE_LADDER.iter().find(|(name, _)| name == code).unwrap().1;
        (Exl3Codebook::FitqF32.native_name(bits), bits, "")
    });
    let codes: Vec<_> = [("fitq_q4k6", 6, ""), ("fitq_plain8", 8, "_k8")].into_iter().chain(extra).collect();
    let pointers = |names: &[&str]| names.iter().map(|name| json!({"name":name})).collect::<Vec<_>>();
    let mut programs = BTreeMap::<String, Value>::new();
    let mut add = |name: &str, rows: usize, points: &[&str], scalars: usize, scratch: Value, mut geometry: Value| {
        let name = format!("dense_trellis_k6_{name}");
        geometry["max_rows"] = json!(rows);
        programs.insert(name.clone(), json!({"name":name,"capacity_rows":rows,"geometry":geometry,
            "pointers":pointers(points),"scalars":vec![json!({"type":"int32"}); scalars],"scratch_bytes_at_capacity":scratch}));
    };
    let (mut policies, mut stacks) = (Vec::new(), Vec::new());
    let decoded = |shape: &str| shape.starts_with("kv_b");
    let owner = int8_input_owner;
    let int8 = |k: usize, n: usize, book: &str| json!({"input_features":k,"output_features":n,"codebook":book,
        "activation_precision":"int8_k128","exact_row_cap":64});
    let int8_core = |k: usize, n: usize, (book, bits): (&str, usize), side: usize, counters: bool| {
        let mut geometry = int8(k, n, book);
        geometry.as_object_mut().unwrap().extend(json!({"abi_version":1,"fitq_abi":1,"bits":bits,"sharded_side":side,
            "rotation_count":1,"input_dtype":"bf16","prequant_input":true,"counter_owner":counters}).as_object().unwrap().clone());
        geometry
    };
    let input_step = |k: usize, book: &str| format!("trellis_input_k{k}_{book}_a8_decode");
    for &(book, bits, suffix) in codes.iter().filter(|_| int8_decode) {
        for (name, n, counters) in STACKS {
            let (k, both) = (3072, 2 * n);
            let (input, wide) = if counters { (format!("trellis_input_hy4f_{name}_{book}_a8_decode"), both) }
                else { (input_step(k, book), owner(k)) };
            add(&input, 64, &["x", "suh", "scratch"], 2, json!({"scratch":fitq_a8_decode_scratch_bytes(64, k, wide).unwrap()}),
                int8(k, wide, book));
            let (core, output) = (format!("trellis_hy4f_{name}_{book}{suffix}_a8_decode"), format!("trellis_output_hy4f_{name}"));
            let mut geometry = int8_core(k, both, (book, bits), 1, counters);
            geometry["output_widths"] = json!([n, n]);
            add(&core, 64, &["payload_0", "payload_1", "scratch", "output"], 2,
                json!({"scratch":fitq_a8_decode_core_scratch_bytes(64, k, both, counters).unwrap()}), geometry);
            add(&output, 64, &["input", "svh_0", "svh_1", "output"], 2, json!({}),
                json!({"features":both,"output_dtype":"bf16","widths":[n, n],"exact_row_cap":64}));
            stacks.push(json!({"stack":name,"input_features":k,"output_widths":[n, n],"bits":bits,"codebook":book,
                "input_program":input,"input_owner":wide,"core_program":core,"output_program":output}));
        }
    }
    for (shape, k, n, side) in PROGRAM_SHAPES.into_iter().chain(DRAFT_SHAPES) {
        for &(book, bits, suffix) in &codes {
            if shape.starts_with("draft_") && book != "fitq_q4k6" { continue; }
            let native = format!("trellis_hy4f_{shape}_{book}{suffix}");
            let (input, output) = (format!("trellis_input_k{k}_bf16_fitq2"), format!("trellis_output_n{n}_bf16"));
            let splits = k.div_ceil(1024);
            let geometry = json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,
                "sharded_side":side,"split_k_blocks":8,"splits":splits,"input_dtype":"bf16","ctas_per_sm":4,"fitq_abi":1});
            let with = |more: Value| {
                let mut geometry = geometry.clone();
                geometry.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
                geometry
            };
            add(&input, 4096, &["input", "suh", "rotated", "input_block_scales"], 2, json!({}),
                json!({"features":k,"input_dtype":"bf16","output_dtype":"bf16","k_order":"fitq2"}));
            add(&output, 4096, &["input", "svh", "output"], 2, json!({}), json!({"features":n,"output_dtype":"bf16"}));
            add(&native, 4096, &["rotated_inputs", "payload", "input_block_scales", "partial", "output"], 3,
                json!({"partial":4096 * splits * n * 4}), with(json!({"rotation_count":1})));
            let mut policy = json!({"shape":format!("hy4f_{shape}"),"input_features":k,"output_features":n,
                "sharded_side":side,"codebook":book,"bits":bits,"native_program":native,"native_input":input,
                "output_program":output});
            if bits == 8 {
                let name = format!("{native}_fused");
                let (points, dtype): (&[&str], _) = if side == 2 { (&["x", "payload", "suh", "scratch", "output"], "raw_f32") }
                    else { (&["x", "payload", "suh", "svh", "scratch", "output"], "bf16") };
                add(&name, 129, points, 2, json!({"scratch":129 * (splits * n * 4 + k * 2)}),
                    with(json!({"fused_transform":true,"output_dtype":dtype,"exact_row_cap":129})));
                policy["fused_program"] = json!(name);
            }
            if !decoded(shape) {
                let name = format!("{native}_a8");
                // INT8 rows, a scale per 128 inputs, a bias per row, and the partial sums of up to 160 tiles.
                let splits = if k >= 1024 { 4 } else { 2 };
                let scratch = 4096 * k + 4096 * (k / 128) * 4 + 4096 * 4 + 160 * splits * 64 * 64 * 4;
                add(&name, 4096, &["x", "suh", "payload", "scratch", "output"], 2, json!({"scratch":scratch}),
                    with(json!({"rotation_count":1,"activation_precision":"int8_k128","fused_h128_ingress":true,"exact_row_cap":4096})));
                policy["a8_program"] = json!(name);
            }
            if int8_decode && !decoded(shape) {
                let (input, core, wide) = (input_step(k, book), format!("{native}_a8_decode"), owner(k));
                add(&input, 64, &["x", "suh", "scratch"], 2,
                    json!({"scratch":fitq_a8_decode_scratch_bytes(64, k, wide).unwrap()}), int8(k, wide, book));
                add(&core, 64, &["payload", "scratch", "output"], 2,
                    json!({"scratch":fitq_a8_decode_core_scratch_bytes(64, k, n, n == wide).unwrap()}),
                    int8_core(k, n, (book, bits), side, n == wide));
                policy["a8_decode_input"] = json!(input);
                policy["a8_decode_program"] = json!(core);
            }
            policies.push(policy);
        }
    }
    let mut out = json!({"families":{"dense_trellis_k6":{"abi_version":1,"fitq_abi":1,"row_policies":policies}},
        "programs":programs.into_values().collect::<Vec<_>>()});
    if int8_decode { out["families"]["dense_trellis_k6"]["a8_decode_stacks"] = stacks.into(); }
    edit(&mut out);
    out
}

/// Buffers of the exports of SparkInfer 36ae6875 for Hy4-flash, one row per program.
#[derive(serde::Deserialize)]
pub struct RecordedExports {
    pub buffers: Vec<String>,
    pub programs: Vec<RecordedExport>,
}

#[derive(serde::Deserialize)]
pub struct RecordedExport {
    pub spark: bool,
    pub width: usize,
    pub capacity: u32,
    pub path: String,
    /// By [`RecordedExports::buffers`].
    pub bytes: Vec<u64>,
    /// The buffers that live in another one.
    pub aliased: Vec<String>,
}

pub fn recorded_exports() -> RecordedExports {
    serde_json::from_str(include_str!("export_buffers.json")).unwrap()
}

/// Install the programs of `routed` for `cards` and for every rank of `sparks`, with the recorded buffers. Returns the
/// path of `PROGRAMS.json`, which is empty: only the experts' package is written.
pub fn write_programs(dir: &Path, routed: SlotPrograms, cards: &[usize], sparks: &[usize]) -> std::path::PathBuf {
    let programs = dir.join("PROGRAMS.json");
    std::fs::write(&programs, b"{\"programs\":[]}").unwrap();
    let package = dir.join("exl3").join(routed::package_name(routed));
    let layouts = cards.iter().map(|&cards| (format!("rtx-tp{cards}"), 1536 / cards, 512usize, false))
        .chain(sparks.iter().flat_map(|&world| {
            let split = cuteafd_core::tp_units::fitq_spark_split(world, 1536).unwrap();
            let experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(512, split.ep).unwrap();
            (0..world).map(move |rank| (format!("tp{world}-rank{rank}"), split.width, experts, true))
        }));
    for (layout, width, experts, spark) in layouts {
        for capacity in [1, 16, 64, 80, 128, 256, 1024, 2048, 2752, 4096] {
            for (suffix, kernel) in [("-a8-decode", SlotKernel::A8Decode), ("", if capacity <= 128 { SlotKernel::A16Decode } else { SlotKernel::A16Prefill }),
                ("-c6", SlotKernel::C6Decode), ("-a8", SlotKernel::A8Prefill)] {
                let Some(manifest) = export(routed, width, experts, spark, capacity, kernel) else { continue };
                let dir = package.join(&layout).join(format!("m{capacity}{suffix}"));
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
            }
        }
    }
    programs
}

/// The record of one export, or `None` where the exporter makes none.
fn export(routed: SlotPrograms, width: usize, experts: usize, spark: bool, capacity: u32, kernel: SlotKernel) -> Option<Value> {
    assert!(matches!(routed, _), "Hy4-flash has slot programs only");
    let c6 = kernel == SlotKernel::C6Decode;
    if kernel.prefill() != (capacity > 128) || c6 && (spark || capacity > 80) || !kernel.serves(routed.class) { return None; }
    static RECORDED: std::sync::OnceLock<RecordedExports> = std::sync::OnceLock::new();
    let recorded = RECORDED.get_or_init(recorded_exports);
    let a8_decode = kernel == SlotKernel::A8Decode;
    if a8_decode && capacity > 64 { return None; }
    if !a8_decode && capacity == 64 { return None; }
    let dtype = |name: &str| if name.contains("scratch") { "torch.float32" } else { "torch.float16" };
    let has_recorded_width = recorded.programs.iter().any(|row| (row.spark, row.width) == (spark, width));
    let buffers = if a8_decode {
        // The buffers of the 16-bit decode, which the recipe gives for every recorded capacity.
        let mut buffers = offline_capacity_manifest(routed::GEOMETRY, spark, width, experts, capacity, false)
            ["buffers"].take();
        for (name, buffer) in buffers.as_object_mut().unwrap() { buffer["dtype"] = dtype(name).into(); }
        buffers
    } else if experts == 512 && has_recorded_width {
        let row = recorded.programs.iter().find(|row| (row.spark, row.width, row.capacity, row.path.as_str())
            == (spark, width, capacity, kernel.path()))?;
        recorded.buffers.iter().zip(&row.bytes).map(|(name, bytes)| {
            (name.clone(), json!({"bytes":bytes,"dtype":dtype(name),
                "allocation":if row.aliased.contains(name) { "rotation_gate" } else { name }, "zero_on_create":name == "workspace"}))
        }).collect::<serde_json::Map<_, _>>().into()
    } else {
        // Unrecorded Spark widths (512, 256) or EP-sharded expert counts (< 512) use the exporter recipe.
        let mut buffers = offline_capacity_manifest(routed::GEOMETRY, spark, width, experts, capacity, kernel == SlotKernel::A8Prefill)
            ["buffers"].take();
        for (name, buffer) in buffers.as_object_mut().unwrap() { buffer["dtype"] = dtype(name).into(); }
        buffers
    };
    let mut manifest = json!({
        "capacity":capacity, "hidden":1536, "intermediate":width, "experts":experts, "top_k":16, "swiglu_limit":10.0,
        "compute":[12, u8::from(spark)], "sms":if spark { 48 } else { 188 }, "output_dtype":if spark { "bf16" } else { "fp32" },
        "codebook":"fitq", "fitq_abi":1, "fitq2_routed_layout":"option_c_input_major", "bits":routed.class.menu(),
        "decode_capacity":capacity <= 128, "direct":false, "trellis_lut":{"bytes":4096}, "buffers":buffers
    });
    if kernel.a8() {
        manifest["activations"] = "a8".into();
        if a8_decode { manifest["a8_decode"] = true.into(); }
        else { manifest["fitq_ws_a8"] = json!({"shared_fc1_rotation":spark}); }
    }
    let class = routed.class;
    manifest["native_info_version"] = cuteafd_ffi::SLOT_NATIVE_INFO_VERSION.into();
    manifest["fitq2_slots"] = json!({"abi_version":1, "slot_count":4, "slot_class":class.name(), "menu":kernel.menu(class),
        "fitq_code_menu":kernel.menu_mask(class), "tile_order":"input_major", "path":kernel.path()});
    if let Some(name) = kernel.kernel() { manifest["fitq2_slots"]["kernel"] = name.into(); }
    Some(manifest)
}

/// A package with its second checkpoint and a build that runs it, for whole plans.
pub struct Installed {
    pub view: CheckpointView,
    /// `PROGRAMS.json`, with the experts' programs beside it.
    pub programs: std::path::PathBuf,
}

/// [`write_with`] and a build that has the programs of the package for one and two cards and for 1, 2 and 4 Sparks,
/// INT8 decode of the core included.
pub fn install(dir: &Path, code: impl Fn(&str) -> Option<&'static str>) -> Installed {
    use crate::families::hy4_flash::records::{record_programs_for_rows, DEFAULT_KV};
    use crate::families::hy4_records::{exported_manifest, wide_hy4_flash_manifest, RecordScope};
    let view = package_with_source(dir, code, true);
    let routed = Catalog::open(&view).unwrap().routed_programs().unwrap();
    let programs = write_programs(dir, routed, &[1, 2], &[1, 2, 4]);
    let mut all = BTreeMap::new();
    let mut manifest = build(&[], true, |_| {});
    for (gpus, context_split, draft_tp) in [(1, false, None), (1, false, Some(1)), (2, true, None), (2, true, Some(2)), (2, false, None)] {
        let scope = RecordScope { gpus, context_split, draft_tp };
        let records = record_programs_for_rows(DEFAULT_KV, scope, 64);
        for part in [exported_manifest(&records), wide_hy4_flash_manifest(DEFAULT_KV, scope, &[])] {
            for program in part["programs"].as_array().unwrap() {
                all.insert(program["name"].as_str().unwrap().to_owned(), program.clone());
            }
        }
    }
    manifest["programs"].as_array_mut().unwrap().extend(all.into_values());
    std::fs::write(&programs, manifest.to_string()).unwrap();
    Installed { view, programs }
}

/// [`write_with`], with the FP8 tables and, if asked, the unencoded vision tower in a second checkpoint.
pub fn package_with_source(dir: &Path, code: impl Fn(&str) -> Option<&'static str>, tower: bool) -> CheckpointView {
    use crate::families::hy4_flash::{engram_remote::test_fixture::write_hy4_fp8_engram_source, second_source};
    use std::os::unix::fs::FileExt;
    let (package, source) = (dir.join("package"), dir.join("source"));
    for dir in [&package, &source] { std::fs::create_dir_all(dir).unwrap(); }
    write_with(&package, code, |_| {});
    let view = CheckpointView::select(&package, CoreView::Original).unwrap();
    // Both checkpoints must hash alike.
    let ids: Vec<u8> = (0..120_818i32).flat_map(i32::to_le_bytes).collect();
    for (name, record) in view.fitq2().unwrap().records.iter().filter(|(name, _)| name.ends_with(".lookup_table")) {
        let part = &record.parts["data"];
        assert_eq!(part.byte_length, ids.len() as u64, "{name}");
        std::fs::File::options().write(true).open(package.join(&record.shard)).unwrap().write_all_at(&ids, part.byte_offset).unwrap();
    }
    // And the tables must be the package's own.
    for (name, record) in view.fitq2().unwrap().records.iter().filter(|(name, _)| name.ends_with(".multi_head_embedding.embedding.weight")) {
        let rows = record.parts["data"].shape[0].min(1024);
        second_source::test_fixture::write_own_rows(&package, name, rows as usize, |row| row);
    }
    let config = config();
    let shapes = if tower { VisionContract::from_config(&config).unwrap().tensor_shapes() } else { Default::default() };
    write_hy4_fp8_engram_source(&source, &config, 2, &shapes).unwrap();
    second_source::with_source(view, Some(&source), cuteafd_loader_plan::plan::MediaMode::Auto).unwrap()
}

/// The package of [`package_with_source`] in `dir`, now with those FP8 tables as its own.
pub fn with_own_tables(dir: &Path) -> CheckpointView {
    use crate::families::hy4_flash::second_source::{test_fixture::{encoded_from, own_tables}, with_source};
    let (package, source) = (dir.join("package"), dir.join("source"));
    encoded_from(&package, "synthetic/hy4-flash", &"a".repeat(40));
    own_tables(&package, &source);
    let view = CheckpointView::select(&package, CoreView::Original).unwrap();
    with_source(view, None, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap()
}
