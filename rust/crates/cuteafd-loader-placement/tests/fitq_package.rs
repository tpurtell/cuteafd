//! Run with cargo test -p cuteafd-loader-placement --test fitq_package -- --include-ignored.
//! HF_HOME contains the pinned Qwen4 snapshots. FITQ_3P5_SAMPLES contains the
//! encoder's matrix and pkg-* samples, encoded with 128-wide input and output rotations. The default tile tests use raw decode
//! fields from GPTQModel 01bd662a2 (Q3 streams) and 81a86d202 (Q2 3.5).
//! The 2.5-bit projection is extracted byte
//! for byte from pkg-flat-2p5 with only the shard offsets rebased.
#[path = "fitq_3p5/experts.rs"]
mod experts;
#[path = "fitq_3p5/reference.rs"]
mod reference;

use anyhow::Result;
use cuteafd_loader_io::{
    formats::exl3_storage::fitq_package::checked_map, read_safetensors_metadata,
};
use cuteafd_loader_placement::formats::fitq_package::plan_file;
use serde_json::{Value, json};
use std::fs;

const STEM: &str = "model.layers.0.mlp.experts.0.up_proj";

#[test]
#[ignore = "requires FITQ_3P5_SAMPLES and the loader test dependencies"]
fn decode_stored_matrix() -> Result<()> {
    let index: Value = serde_json::from_slice(&reference::samples("index.json"))?;
    let root = tempfile::tempdir()?;
    let weights = root.path().join("model.safetensors");
    let config = root.path().join("quantize_config.json");
    assert_eq!(index["files"]["matrix.fitq.i32"]["shape"], json!([]));
    for scalar in [true, false] {
        // Change payload order as well as marker shape to catch readers
        // that assume a fixed offset for a particular tensor.
        let mut fields = ["svh", "fitq", "trellis", "fitq_srow", "suh"];
        if scalar {
            fields.reverse();
        }
        let mut header = json!({});
        let mut stored = json!({});
        let mut payload = Vec::new();
        for suffix in fields {
            let (dtype, kind) = match suffix {
                "fitq" => ("I32", "int32"),
                "trellis" => ("I16", "int16"),
                _ => ("F16", "float16"),
            };
            let name = format!("{STEM}.{suffix}");
            let file = format!("matrix.{suffix}.{}", dtype.to_lowercase());
            let shape = if !scalar && suffix == "fitq" {
                json!([1])
            } else {
                index["files"][&file]["shape"].clone()
            };
            let start = payload.len();
            payload.extend(reference::samples(&file));
            header[&name] =
                json!({"dtype":dtype,"shape":shape,"data_offsets":[start,payload.len()]});
            stored[&name] = json!({"dtype":kind,"shape":shape,"n_bytes":payload.len()-start});
        }
        let mut bytes = serde_json::to_vec(&header)?;
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let offset = 8 + bytes.len();
        let mut data = (bytes.len() as u64).to_le_bytes().to_vec();
        data.extend(bytes);
        data.extend(payload);
        fs::write(&weights, data)?;
        fs::write(
            &config,
            serde_json::to_vec(&json!({
                "codebook":"fitq","bits":3.5,"fitq_format":2,
                "tensor_storage":{(STEM):{
                    "quant_format":"exl3","bits_per_weight":3.5,"codebook":index["code"],
                    "rotation":{"input":128,"output":128},"stored_tensors":stored
                }}
            }))?,
        )?;

        let plan = plan_file(&weights, &config, 1)?;
        let layer = &plan["model.layers.0.mlp"];
        assert_eq!(layer.codes, [10235]);
        let headers = read_safetensors_metadata(&weights)?;
        let modules = checked_map(&headers, &serde_json::from_slice(&fs::read(&config)?)?)?;
        let module = &modules[STEM];
        let shape = &module.tensors["fitq"].shape;
        assert_eq!(shape.as_slice(), if scalar { &[][..] } else { &[1][..] });
        let mut file = fs::read(&weights)?;
        assert_eq!(layer.stored_bytes as usize, file.len() - offset);
        let range = |suffix: &str| {
            let name = format!("{STEM}.{suffix}");
            let h = headers.iter().find(|h| h.name == name).unwrap();
            assert_eq!(h.shape, module.tensors[suffix].shape);
            h.byte_offset as usize..(h.byte_offset + h.byte_length) as usize
        };
        println!(
            "validated marker shape={shape:?} trellis={:?} bytes={}",
            range("trellis"),
            layer.stored_bytes
        );
        reference::check_matrix(
            module.input_features,
            module.output_features,
            [128, 128],
            |suffix| file[range(suffix)].to_vec(),
        );

        // A shape-correct but wrong marker must fail before any decode.
        file[range("fitq")].copy_from_slice(&1023u32.to_le_bytes());
        fs::write(&weights, file)?;
        let error = plan_file(&weights, &config, 1).unwrap_err();
        assert!(
            format!("{error:#}").contains("marker 1023 disagrees"),
            "{error:#}"
        );
    }
    Ok(())
}
