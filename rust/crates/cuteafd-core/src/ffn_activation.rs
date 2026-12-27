//! FFN arithmetic is part of the checkpoint contract, not a kernel tuning knob.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FfnActivation {
    /// Existing kernels: clamp gate before SiLU, round SiLU to BF16, multiply.
    SiluBf16Product { limit: Option<f32> },
    /// Step-5: clamp SiLU(gate) from above and up symmetrically in FP32,
    /// multiply in FP32, then round once to BF16.
    SiluPostClampFp32Product { limit: f32 },
    /// Gate capped above limit, up clamped symmetrically, then FP32
    /// gate * sigmoid(alpha * gate) * (up + beta), rounded once to BF16.
    SwigluOai { alpha: f32, beta: f32, limit: f32 },
    /// Kimi K3 (`hidden_act=situ`): in FP32,
    /// `beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)`,
    /// rounded once to BF16. `linear_beta` absent leaves `up` unbounded.
    Situ { beta: f32, linear_beta: Option<f32> },
    /// Ergo: ungated two-projection squared ReLU (`bf16(max(bf16(up), 0)^2)`).
    Relu2,
    /// NemoChonk (Mistral Large 5): ungated two-projection tanh-clamped squared
    /// ReLU (`max(bf16(limit * tanh(bf16(up) / limit)), 0)^2`, `limit = 16.0`),
    /// producing the FP32 square directly before downstream MXFP8 quantization.
    ClampedRelu2 { limit: f32 },
    /// Unclamped FP32 SiLU/product, rounded once at the BF16 activation store.
    /// This is a distinct arithmetic contract from the plain BF16 intermediate.
    SiluFp32Once,
}

impl FfnActivation {
    pub const fn is_gated(self) -> bool {
        !matches!(self, Self::Relu2 | Self::ClampedRelu2 { .. })
    }

    /// The EXL3 manifest's `activation` field. Plain SiLU and Ling's once0 banks
    /// share a name despite their different rounding contracts.
    pub const fn exl3_manifest_name(self) -> &'static str {
        match self {
            Self::SiluBf16Product { .. } | Self::SiluFp32Once => "silu",
            Self::SiluPostClampFp32Product { .. } => "silu_post_clamp",
            Self::SwigluOai { .. } => "swigluoai",
            Self::Situ { .. } => "situ",
            Self::Relu2 => "relu2",
            Self::ClampedRelu2 { .. } => "clamped_relu2",
        }
    }

    pub fn validate(self) -> Result<Self, &'static str> {
        let bad = |value: f32| !value.is_finite() || value <= 0.0;
        match self {
            Self::SiluBf16Product { limit } if limit.is_some_and(bad) =>
                Err("FFN activation limit must be finite and positive"),
            Self::SiluPostClampFp32Product { limit } if bad(limit) =>
                Err("FFN activation limit must be finite and positive"),
            Self::SwigluOai { alpha, beta, limit } if bad(alpha) || !beta.is_finite() || bad(limit) =>
                Err("SwiGLU-OAI requires finite beta and positive finite alpha/limit"),
            Self::Situ { beta, linear_beta } if bad(beta) || linear_beta.is_some_and(bad) =>
                Err("Situ beta values must be finite and positive"),
            Self::ClampedRelu2 { limit } if bad(limit) =>
                Err("ClampedRelu2 limit must be finite and positive"),
            _ => Ok(self),
        }
    }

    /// CPU oracle with the same explicit rounding boundaries as the exports.
    /// Inputs are projection outputs (already rounded by their producer).
    pub fn evaluate(self, gate: f32, up: f32) -> f32 {
        match self {
            Self::SiluBf16Product { limit } => {
                let (gate, up) = limit.map_or((gate, up), |limit|
                    (gate.min(limit), up.clamp(-limit, limit)));
                bf16(bf16(gate / (1.0 + (-gate).exp())) * up)
            }
            Self::SiluFp32Once => bf16((gate / (1.0 + (-gate).exp())) * up),
            Self::SiluPostClampFp32Product { limit } => {
                bf16((gate / (1.0 + (-gate).exp())).min(limit) * up.clamp(-limit, limit))
            }
            Self::SwigluOai { alpha, beta, limit } => {
                let gate = gate.min(limit);
                bf16(gate / (1.0 + (-alpha * gate).exp()) * (up.clamp(-limit, limit) + beta))
            }
            Self::Situ { beta, linear_beta } => {
                let gate = beta * (gate / beta).tanh() / (1.0 + (-gate).exp());
                let up = linear_beta.map_or(up, |b| b * (up / b).tanh());
                bf16(gate * up)
            }
            Self::Relu2 | Self::ClampedRelu2 { .. } => self.evaluate_ungated(up),
        }
    }

    /// CPU oracle for ungated two-projection activations (single projection input `up`).
    pub fn evaluate_ungated(self, up: f32) -> f32 {
        match self {
            Self::Relu2 => {
                let r = bf16(up).max(0.0);
                bf16(r * r)
            }
            Self::ClampedRelu2 { limit } => {
                let x = bf16(up);
                let clamped = bf16(limit * (x / limit).tanh());
                let r = if clamped.is_nan() { clamped } else { clamped.max(0.0) };
                r * r
            }
            _ => self.evaluate(up, up),
        }
    }
}

fn bf16(value: f32) -> f32 {
    let bits = u64::from(value.to_bits());
    f32::from_bits((((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn existing_arithmetic_stays_bit_identical() {
        let legacy_bf16 = |value: f32| {
            let bits = u64::from(value.to_bits());
            f32::from_bits((((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16) as u32)
        };
        for bits in [0, 1, 0x8000_0000, 0x3f80_8000, 0x3f81_8000,
            0x7f7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffff_ffff] {
            assert_eq!(bf16(f32::from_bits(bits)).to_bits(), legacy_bf16(f32::from_bits(bits)).to_bits());
        }
        for limit in [None, Some(10.0)] {
            let contract = FfnActivation::SiluBf16Product { limit };
            for g in -256..=256 {
                for u in [-19.0f32, -7.125, -0.01, 0.0, 0.01, 3.14, 19.0] {
                    let (mut gate, mut up) = (g as f32 / 16.0, u);
                    if let Some(limit) = limit { gate = gate.min(limit); up = up.clamp(-limit, limit); }
                    let expected = bf16(bf16(gate / (1.0 + (-gate).exp())) * up);
                    assert_eq!(contract.evaluate(g as f32 / 16.0, u).to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn unclamped_fp32_once_is_not_plain_bf16_product() {
        let once = FfnActivation::SiluFp32Once;
        let plain = FfnActivation::SiluBf16Product { limit: None };
        assert_eq!(once.exl3_manifest_name(), "silu");
        assert_eq!(plain.exl3_manifest_name(), "silu");
        assert_eq!(once.validate(), Ok(once));
        assert!(once.is_gated());
        let mut distinct = false;
        for gate in (-64..=64).map(|g| g as f32 / 8.0) {
            for up in [-17.0f32, -1.125, 0.0, 1.0, 3.0, 17.0] {
                assert_eq!(once.evaluate(gate, up).to_bits(), bf16(gate / (1.0 + (-gate).exp()) * up).to_bits());
                distinct |= once.evaluate(gate, up).to_bits() != plain.evaluate(gate, up).to_bits();
            }
        }
        assert!(distinct);
    }

    #[test]
    fn post_clamp_and_single_rounding_are_distinct() {
        let step5 = FfnActivation::SiluPostClampFp32Product { limit: 7.0 };
        assert_eq!(step5.exl3_manifest_name(), "silu_post_clamp");
        assert_eq!(step5.evaluate(8.0, 1.0), 7.0);
        assert_eq!(step5.evaluate(8.0, 9.0), 49.0);
        assert_eq!(step5.evaluate(8.0, -9.0), -49.0);
        // At limit 7, BF16 can hide the clamp-order difference for saturated
        // gates. A lower limit isolates clamp order independently of rounding.
        assert_ne!(FfnActivation::SiluPostClampFp32Product { limit: 2.0 }.evaluate(8.0, 1.0),
            FfnActivation::SiluBf16Product { limit: Some(2.0) }.evaluate(8.0, 1.0));
        assert!((-128..128).any(|g| (-128..128).any(|u| {
            let (gate, up) = (g as f32 / 32.0, u as f32 / 32.0);
            step5.evaluate(gate, up).to_bits() != FfnActivation::SiluBf16Product { limit: None }.evaluate(gate, up).to_bits()
        })));
    }

    #[test]
    fn invalid_limits_fail_closed() {
        for limit in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(FfnActivation::SiluPostClampFp32Product { limit }.validate().is_err());
            assert!(FfnActivation::Situ { beta: limit, linear_beta: None }.validate().is_err());
            assert!(FfnActivation::Situ { beta: 4.0, linear_beta: Some(limit) }.validate().is_err());
        }
        assert!(FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) }.validate().is_ok());
    }

    #[test]
    fn oai_matches_clamped_reference_and_validates_parameters() {
        let oai = FfnActivation::SwigluOai { alpha: 1.702, beta: 1.0, limit: 7.0 };
        assert_eq!(oai.exl3_manifest_name(), "swigluoai");
        for gate in [-80.0f32, -8.0, -1.0, 0.0, 1.0, 7.0, 80.0] {
            for up in [-80.0f32, -7.0, -1.0, 0.0, 7.0, 80.0] {
                let g = gate.min(7.0);
                let expected = bf16(g / (1.0 + (-1.702 * g).exp()) * (up.clamp(-7.0, 7.0) + 1.0));
                assert_eq!(oai.evaluate(gate, up).to_bits(), expected.to_bits());
            }
        }
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(FfnActivation::SwigluOai { alpha: bad, beta: 1.0, limit: 7.0 }.validate().is_err());
            assert!(FfnActivation::SwigluOai { alpha: 1.702, beta: 1.0, limit: bad }.validate().is_err());
        }
        for bad in [f32::NAN, f32::INFINITY] {
            assert!(FfnActivation::SwigluOai { alpha: 1.702, beta: bad, limit: 7.0 }.validate().is_err());
        }
        assert!(FfnActivation::SwigluOai { alpha: 1.702, beta: -1.0, limit: 7.0 }.validate().is_ok());
    }

    #[test]
    fn situ_matches_reference_formula() {
        let situ = FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) };
        assert_eq!(situ.exl3_manifest_name(), "situ");
        // Values from the pinned reference SituAndMul, evaluated in FP64 then
        // rounded once to BF16 (FP32 intermediates agree at BF16 output).
        let reference = |a: f64, b: f64| {
            let v = 4.0 * (a / 4.0).tanh() / (1.0 + (-a).exp()) * 25.0 * (b / 25.0).tanh();
            bf16(v as f32)
        };
        for a in [-40.0, -6.0, -1.0, -0.125, 0.0, 0.5, 3.0, 9.0, 80.0] {
            for b in [-300.0, -30.0, -1.5, 0.0, 0.75, 12.0, 60.0, 1000.0] {
                assert_eq!(situ.evaluate(a as f32, b as f32).to_bits(), reference(a, b).to_bits(), "a={a} b={b}");
            }
        }
        // Both arms saturate: the gate at beta, up at linear_beta.
        assert_eq!(situ.evaluate(80.0, 1000.0), bf16(100.0));
        // Distinct from plain SiLU product.
        assert_ne!(situ.evaluate(9.0, 60.0), FfnActivation::SiluBf16Product { limit: None }.evaluate(9.0, 60.0));
    }

    #[test]
    fn relu2_is_ungated_and_squares_bf16_relu() {
        let act = FfnActivation::Relu2;
        assert_eq!(act.exl3_manifest_name(), "relu2");
        assert!(!act.is_gated());
        assert!(FfnActivation::SiluBf16Product { limit: None }.is_gated());
        assert!(act.validate().is_ok());
        for up in [-12.5f32, -1.0, -0.001, 0.0, 0.25, 1.5, 3.14, 17.0] {
            let r = bf16(up).max(0.0);
            let expected = bf16(r * r);
            assert_eq!(act.evaluate_ungated(up).to_bits(), expected.to_bits(), "up={up}");
            assert_eq!(act.evaluate(-99.0, up).to_bits(), expected.to_bits(), "up={up}");
        }
        assert_eq!(act.evaluate_ungated(-3.0), 0.0);
        assert_eq!(act.evaluate_ungated(3.0), 9.0);
    }

    #[test]
    fn clamped_relu2_is_ungated_validates_limit_and_matches_formula() {
        let act = FfnActivation::ClampedRelu2 { limit: 16.0 };
        assert_eq!(act.exl3_manifest_name(), "clamped_relu2");
        assert!(!act.is_gated());
        assert_eq!(act.validate(), Ok(act));
        for bad in [0.0, -16.0, f32::NAN, f32::INFINITY] {
            assert!(FfnActivation::ClampedRelu2 { limit: bad }.validate().is_err());
        }
        for up in [-100.0f32, -3.5, -0.001, 0.0, 0.25, 1.5, 8.0, 16.0, 64.0, 1000.0] {
            let x = bf16(up);
            let clamped = bf16(16.0 * (x / 16.0).tanh());
            let r = clamped.max(0.0);
            let expected = r * r;
            assert_eq!(act.evaluate_ungated(up).to_bits(), expected.to_bits(), "up={up}");
            assert_eq!(act.evaluate(-99.0, up).to_bits(), expected.to_bits(), "up={up}");
        }
        assert_eq!(act.evaluate_ungated(-10.0), 0.0);
        assert_eq!(act.evaluate_ungated(1000.0), 256.0);
        assert!(act.evaluate_ungated(f32::NAN).is_nan());
        let encoded = serde_json::to_string(&act).unwrap();
        assert_eq!(serde_json::from_str::<FfnActivation>(&encoded).unwrap(), act);
    }
}
