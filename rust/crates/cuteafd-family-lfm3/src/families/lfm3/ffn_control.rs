//! Independent, real-token first-layer ModelOpt qualification for the private golden runner.
use super::engine::Engine;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Deserialize)]
struct Receipt {
    target: String,
    producer: String,
    vendor_code_sha256: String,
    quantizer_sha256: String,
    set_sha256: String,
    window: String,
    token_ids: Vec<u32>,
    layer: usize,
    rows: usize,
    width: usize,
    input_sha256: String,
    output_sha256: String,
}

pub(super) struct Control {
    input: Vec<u8>,
    expected: Vec<u8>,
    receipt: Receipt,
}

impl Control {
    pub(super) fn open(dir: &Path, set: &str, window: &str, ids: &[u32]) -> Result<Self> {
        let receipt: Receipt = serde_json::from_slice(&std::fs::read(dir.join("reference.json"))?)?;
        ensure!(
            receipt.target == "cfe4b5eabe33e828256f760f72c0af600ceff0ad"
                && receipt.producer == "4c1f813828cb9dd07b0d842d60ba35e3946237dc"
                && receipt.vendor_code_sha256
                    == "25239bba6323a7a8663c2c6b646be154c7b9882a33fcf8e6069dba8d452349f1"
                && receipt.quantizer_sha256
                    == "e128fd62f0d0c4aa179e057b53a615bccf42f30f8ed9ef7c8f7e3dc84c5eb61e"
                && receipt.set_sha256 == set
                && receipt.window == window
                && receipt.layer == 0
                && receipt.width == 2048
                && (2..=4096).contains(&receipt.rows)
                && receipt.rows == receipt.token_ids.len()
                && ids.starts_with(&receipt.token_ids),
            "LFM3 FFN control source, dimensions or token IDs differ from the requested window"
        );
        let array = |name: &str, hash: &str| -> Result<Vec<u8>> {
            let bytes = std::fs::read(dir.join(name)).with_context(|| name.to_owned())?;
            ensure!(
                bytes.len() == receipt.rows * 4096
                    && format!("{:x}", Sha256::digest(&bytes)) == hash,
                "invalid LFM3 FFN control file {name}"
            );
            Ok(bytes)
        };
        let input = array("input.bf16", &receipt.input_sha256)?;
        let expected = array("output.bf16", &receipt.output_sha256)?;
        Ok(Self {
            input,
            expected,
            receipt,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.receipt.rows
    }

    pub(super) fn compare(&self, engine: &Engine<'_>) -> Result<serde_json::Value> {
        let packed = engine.first_ffn(&self.input)?;
        for (idx, (x, y)) in self
            .input
            .chunks_exact(4096)
            .zip(packed.chunks_exact(4096))
            .enumerate()
        {
            ensure!(
                engine.first_ffn(x)? == y,
                "LFM3 W4A4 rebatch mismatch at input row {idx}"
            );
        }
        let bf16 =
            |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64;
        let (mut error, mut norm, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        let mut exact = 0;
        for (native, reference) in packed.chunks_exact(2).zip(self.expected.chunks_exact(2)) {
            let (v, r) = (bf16(native), bf16(reference));
            ensure!(v.is_finite() && r.is_finite(), "nonfinite LFM3 FFN value");
            let diff = v - r;
            error += diff * diff;
            norm += r * r;
            max_abs = max_abs.max(diff.abs());
            exact += usize::from(native == reference);
        }
        ensure!(norm > 0.0, "LFM3 FFN reference has zero norm");
        Ok(serde_json::json!({
            "layer": 0, "rows": self.rows(), "single_rows_bitwise_match": true,
            "modelopt_producer": self.receipt.producer, "expected_sha256": self.receipt.output_sha256,
            "native_sha256": format!("{:x}", Sha256::digest(&packed)), "relative_l2": (error/norm).sqrt(),
            "max_abs": max_abs, "bitwise_equal_elements": exact, "elements": packed.len()/2
        }))
    }
}
