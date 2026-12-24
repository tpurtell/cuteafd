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
