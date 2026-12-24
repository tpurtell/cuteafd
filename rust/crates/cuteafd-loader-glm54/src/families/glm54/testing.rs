//! A GLM-5.4 FITQ 2.0 package in full size: real names, shapes and headers, no data.
use super::{catalog::{self, Forms, Operand, Role}, GlmLoopConfig};
use cuteafd_loader_io::formats::fitq2::{fixture::{linear_extents, signs_record, write_package, PartSpec}, MANIFEST};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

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
        let mut linear = |code| {
            let [n, k] = shape[..] else { unreachable!("{name}") };
            let sign = if layer < 0 { format!("head.in.{group}.k{k}") } else { format!("L{layer}.in.{group}.k{k}") };
            if signs.insert(sign.clone()) {
                let (record, mut parts) = signs_record(k, 128, 1);
                parts[0].3.clear();
                records.push((sign.clone(), layer, (record, parts)));
            }
            linear_extents(code, [n, k], [128, 128], &sign)
        };
        let record = match (tensor.forms, tensor.role) {
            _ if keep(&name) => exact("BF16"),
            (Forms::Bf16, _) => exact("BF16"),
            (Forms::F32, _) => exact("F32"),
            (Forms::Embedding, _) => (json!({"kind":"int8row","role":"embedding","shape":shape}),
                vec![PartSpec("scale", "F16", vec![shape[0]], Vec::new()), PartSpec("u8", "U8", shape.clone(), Vec::new())]),
            (Forms::Expert, Role::Expert { expert, .. }) => linear(expert_code(expert)),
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
