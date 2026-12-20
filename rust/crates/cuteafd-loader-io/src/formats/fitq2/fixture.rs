//! Metadata fixture generator. Sparse files provide extents only, never numeric references.
use super::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Write,
};

pub fn sign(root: &mut Value) -> Vec<u8> {
    root["meta"]["signature"] = "0".repeat(64).into();
    let hash = Sha256::digest(integrity::canonical(root).unwrap());
    root["meta"]["signature"] = format!("{hash:x}").into();
    integrity::canonical(root).unwrap()
}

pub fn seal(root: &mut Value) -> Vec<u8> {
    root["meta"]["weights_sha256"] = integrity::weights(root).unwrap().into();
    sign(root)
}

pub fn generate(dir: &Path, split: bool) -> Value {
    generate_with(dir, split, |_| {})
}
pub(super) fn generate_with(dir: &Path, split: bool, edit: impl Fn(&mut Value)) -> Value {
    let names = json!({"embedding":"embed_tokens","head":"lm_head","layers":"model.layers","experts":"experts"});
    let mut tensors = json!({
        "model.layers.0.q_proj.weight":{"kind":"packed","layer":0,"role":"q_proj","shape":[128,256],"shard":0,"parts":{"streams":"a","s_row":"b","out_signs":"c"},"rot_in":128,"rot_out":128,"sign_in":"input","tile_order":"input_major","code":"fq6","effort":"default","unit":f32::from_bits(0x3d116618) as f64},
        "model.layers.0.k_proj.weight":{"kind":"plain8","layer":0,"role":"k_proj","shape":[128,256],"shard":0,"parts":{"u8":"d","s_row":"e","out_signs":"f"},"rot_in":128,"rot_out":128,"sign_in":"input"},
        "input":{"kind":"signs","n":256,"block":128,"shape":[256],"layer":0,"role":"signs","shard":0,"parts":{"bits":"g"}},
        "model.norm.weight":{"kind":"exact","dtype":"BF16","shape":[256],"layer":-1,"role":"norm","shard":0,"parts":{"data":"h"}}
    });
    if split {
        tensors["model.norm.weight"]["shard"] = 1.into();
    }
    let mut hashes = json!({});
    for k in tensors.as_object().unwrap().keys() {
        hashes[k] = format!("{:x}", Sha256::digest(k.as_bytes())).into();
    }
    let mut shards = Vec::new();
    let mut map = json!({});
    for i in 0..=usize::from(split) {
        let name = if split {
            format!("model-0000{}-of-00002.safetensors", i + 1)
        } else {
            "model.safetensors".into()
        };
        let mut header = json!({"__metadata__":{"format":"fitq","version":VERSION,"tile_order":"input_major","manifest":MANIFEST}});
        let mut end = 0usize;
        for (key, dtype, shape, len) in [
            ("a", "U32", vec![16, 8, 48], 24576),
            ("b", "F32", vec![128], 512),
            ("d", "U8", vec![128, 256], 32768),
            ("e", "F32", vec![128], 512),
            ("h", "BF16", vec![256], 512),
            ("c", "U32", vec![4], 16),
            ("f", "U32", vec![4], 16),
            ("g", "U32", vec![8], 32),
        ] {
            if usize::from(key == "h" && split) != i {
                continue;
            }
            header[key] = json!({"dtype":dtype,"shape":shape,"data_offsets":[end,end+len]});
            map[key] = name.clone().into();
            end += len;
        }
        let mut offset = 256;
        loop {
            let bytes = (end + offset).next_multiple_of(16384);
            header["__fitq_shard_pad"] =
                json!({"dtype":"U8","shape":[bytes-end-offset],"data_offsets":[end,bytes-offset]});
            if serde_json::to_vec(&header).unwrap().len() + 8 > offset {
                offset += 256;
                continue;
            }
            edit(&mut header);
            let mut raw = serde_json::to_vec(&header).unwrap();
            assert!(raw.len() <= offset - 8);
            raw.resize(offset - 8, b' ');
            let mut f = File::create(dir.join(&name)).unwrap();
            f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&raw).unwrap();
            f.set_len(bytes as u64).unwrap();
            shards.push(
                json!({"file":name,"bytes":bytes,"data_offset":offset,"sha256":"0".repeat(64)}),
            );
            break;
        }
    }
    let mut root = json!({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"snapshot":VERSION,"partial":null,"names":names,"shards":shards,"tensor_sha256":hashes},"tensors":tensors});
    fs::write(dir.join(MANIFEST), seal(&mut root)).unwrap();
    fs::write(
        dir.join(INDEX),
        json!({"metadata":{},"weight_map":map}).to_string(),
    )
    .unwrap();
    fs::write(dir.join("config.json"),json!({"model_type":"qwen4_moe","num_hidden_layers":1,"quantization_config":{"quant_method":"fitq","version":VERSION,"manifest":MANIFEST,"tile_order":"input_major"}}).to_string()).unwrap();
    root
}
