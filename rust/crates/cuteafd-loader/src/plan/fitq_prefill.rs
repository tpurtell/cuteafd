//! FITQ prefill activation precision (#491, #587). FITQ exists for speed, so its prefill runs A8
//! by default: the dense core on the A8 route (per (row, K128) INT8 activations on INT8 IMMA,
//! FITQ weights decoded with no weight error) and the routed experts of every lane (the 2-RTX
//! TP2 ranks, the 1-RTX whole layer and the Spark workers) on the #490 FITQ WS A8 fused
//! direct-reduce exports; `exact` keeps A16 for all of them. Decode and verify always run
//! exact. The routed part covers both FITQ trellis families: split t4/t6 and SyAv t2/t3
//! (#619, #629). FITQ t2p5/t3 packages (#631) run the cooperative kernel only, so their
//! routed prefill is A16 whatever the setting; other codebooks (MCG, MUL1) and non-trellis
//! cores ignore it too ([`Policy::routed_for`]).
use std::{fmt, str::FromStr};

pub const ENV: &str = "CUTEAFD_FITQ_PREFILL";
pub const KEY: &str = "FITQ_PREFILL";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub enum Policy {
    /// A8 prefill on every FITQ dense core projection (default).
    #[default]
    Int8,
    /// Exact A16 prefill.
    Exact,
}
impl FromStr for Policy {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "int8" => Ok(Self::Int8),
            "exact" => Ok(Self::Exact),
            _ => Err(format!("{KEY} must be int8 or exact, got {value:?}")),
        }
    }
}
impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self { Self::Int8 => "int8", Self::Exact => "exact" })
    }
}
impl Policy {
    /// Whether FITQ dense core projections (attention, dense and shared FFN; never the LM
    /// head) take the A8 prefill route.
    pub fn dense(self) -> bool { self == Self::Int8 }
    /// Whether FITQ routed-expert prefill steps (above [`ROUTED_DECODE_ROWS`]) run the
    /// `m<capacity>-a8` FITQ WS A8 exports, on the coordinator and on the Sparks alike.
    pub fn routed(self) -> bool { self == Self::Int8 }
    /// The routed prefill policy of a checkpoint whose experts are `codebook` at decoder
    /// `tiers`: this policy for FITQ's split t4/t6 and SyAv t2/t3 tiers (#629), whose
    /// packages ship the WS A8 prefill siblings; exact (A16) for every other routed family,
    /// FITQ's t2p5/t3 tiers (#631, cooperative A16 only) included.
    pub fn routed_for(self, codebook: crate::Exl3Codebook, tiers: &[usize]) -> Self {
        use crate::formats::exl3_storage::{FITQ_SPLIT_TIERS, FITQ_SYAV_TIERS};
        if codebook == crate::Exl3Codebook::Fitq && (tiers == FITQ_SPLIT_TIERS || tiers == FITQ_SYAV_TIERS) {
            self
        } else {
            Self::Exact
        }
    }
    /// Whether a routed EXL3 capacity of a `codebook` checkpoint runs its A8 sibling.
    pub fn routed_a8(self, codebook: crate::Exl3Codebook, capacity: u32) -> bool {
        self.routed() && codebook == crate::Exl3Codebook::Fitq && capacity > ROUTED_DECODE_ROWS
    }
    /// The export directory name of a routed EXL3 capacity: `m<capacity>` or its A8 sibling.
    pub fn routed_export(self, codebook: crate::Exl3Codebook, capacity: u32) -> String {
        if self.routed_a8(codebook, capacity) { format!("m{capacity}-a8") } else { format!("m{capacity}") }
    }
}

/// The widest decode or verify step (`--decode-rows 128`): the last routed capacity that is
/// always A16.
pub const ROUTED_DECODE_ROWS: u32 = 128;

/// Whether an EXL3 export manifest (`v41_exl3.json`) records A8 activations, in the
/// encodings the runtime binds: an absent or null field or `"a16"` is A16, `"a8"` is A8.
/// Any other string or type is refused, so placement never sizes an export the engine
/// rejects at startup.
pub fn manifest_a8(manifest: &serde_json::Value) -> anyhow::Result<bool> {
    match manifest.get("activations") {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::String(value)) if value == "a16" => Ok(false),
        Some(serde_json::Value::String(value)) if value == "a8" => Ok(true),
        Some(other) => anyhow::bail!("invalid EXL3 export activations {other}"),
    }
}

/// The FITQ WS A8 fused direct-reduce writes BF16 token sums and leaves no rotated FC2
/// rows, so Spark workers running it cannot produce a compressed prefill reply. Shared by
/// the offline plan and engine startup, on the solved placement: a launch whose routed
/// layers all end up on the RTX lanes is not refused. `experts` is the routed EXL3
/// codebook and decoder tiers; the check uses the tier-resolved policy
/// ([`Policy::routed_for`]).
pub fn check_spark_replies(policy: Policy, experts: Option<(crate::Exl3Codebook, &[usize])>, spark_layers: bool,
    prefill_reply: cuteafd_core::SparkReplyFormat) -> anyhow::Result<()> {
    let a8 = experts.is_some_and(|(codebook, tiers)|
        codebook == crate::Exl3Codebook::Fitq && policy.routed_for(codebook, tiers).routed());
    anyhow::ensure!(!(a8 && spark_layers) || prefill_reply == cuteafd_core::SparkReplyFormat::Bf16,
        "SPARK_PREFILL_REPLY_FORMAT compresses Spark prefill replies, which FITQ routed int8 prefill \
         cannot produce; set {KEY}=exact or leave the prefill reply format unset (BF16)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_is_the_default_and_exact_is_the_opt_out() {
        assert_eq!(Policy::default(), Policy::Int8);
        assert!(Policy::default().dense() && !Policy::Exact.dense());
        use crate::Exl3Codebook::{Fitq, Mcg, Mul1};
        // Routed A8 is FITQ prefill only: decode capacities and other codebooks keep `m<c>`.
        for (policy, codebook, capacity, directory) in [(Policy::Int8, Fitq, 256, "m256-a8"),
            (Policy::Int8, Fitq, 4096, "m4096-a8"), (Policy::Int8, Fitq, 128, "m128"), (Policy::Int8, Fitq, 1, "m1"),
            (Policy::Exact, Fitq, 4096, "m4096"), (Policy::Int8, Mcg, 4096, "m4096"), (Policy::Int8, Mul1, 256, "m256")] {
            assert_eq!(policy.routed_export(codebook, capacity), directory);
            assert_eq!(policy.routed_a8(codebook, capacity), directory.ends_with("-a8"));
        }
        assert!(Policy::default().routed() && !Policy::Exact.routed());
        // FITQ's split t4/t6 and SyAv t2/t3 (#629) packages carry A8 siblings: MCG and MUL1
        // resolve exact whatever the policy.
        for policy in [Policy::Int8, Policy::Exact] {
            assert_eq!(policy.routed_for(Fitq, &[4, 6]), policy);
            assert_eq!(policy.routed_for(Fitq, &[2, 3]), policy);
            // FITQ t2p5/t3 (#631) packages are cooperative A16: no A8 siblings to bind.
            let t2p5 = policy.routed_for(Fitq, &crate::formats::exl3_storage::FITQ_SYAV_T2P5_TIERS);
            assert_eq!(t2p5, Policy::Exact);
            assert!(!t2p5.routed_a8(Fitq, 4096) && !t2p5.routed());
            for (codebook, tiers) in [(Mcg, &[4, 5][..]), (Mcg, &[2, 3]), (Mul1, &[4, 5]), (Mul1, &[2, 3])] {
                let resolved = policy.routed_for(codebook, tiers);
                assert_eq!(resolved, Policy::Exact, "{codebook:?} {tiers:?}");
                assert!(!resolved.routed_a8(codebook, 4096));
            }
        }
        for value in ["int8", "exact"] {
            assert_eq!(value.parse::<Policy>().unwrap().to_string(), value);
        }
        for value in ["", "on", "off", "auto", "INT8", "a8"] {
            assert!(value.parse::<Policy>().unwrap_err().contains("FITQ_PREFILL must be int8 or exact"));
        }
    }

    #[test]
    fn manifest_activations_accept_only_the_runtime_encodings() {
        use serde_json::json;
        for (manifest, a8) in [(json!({}), false), (json!({"activations": null}), false),
            (json!({"activations": "a16"}), false), (json!({"activations": "a8"}), true)] {
            assert_eq!(manifest_a8(&manifest).unwrap(), a8, "{manifest}");
        }
        for manifest in [json!({"activations": "A8"}), json!({"activations": "int8"}), json!({"activations": ""}),
            json!({"activations": 8}), json!({"activations": true}), json!({"activations": ["a8"]})] {
            assert!(manifest_a8(&manifest).unwrap_err().to_string().contains("invalid EXL3 export activations"), "{manifest}");
        }
    }

    /// FITQ int8 with routed layers on the Sparks refuses `SPARK_PREFILL_REPLY_FORMAT=fp8|nvfp4`
    /// before anything starts (plan and engine startup call this on the solved placement).
    #[test]
    fn fitq_int8_refuses_compressed_spark_prefill_replies_only_with_spark_layers() {
        use crate::Exl3Codebook::{Fitq, Mcg, Mul1};
        use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
        for fitq in [Some((Fitq, &[4, 6][..])), Some((Fitq, &[2, 3][..]))] {
            for format in [Fp8, Nvfp4] {
                let error = check_spark_replies(Policy::Int8, fitq, true, format).unwrap_err().to_string();
                assert!(error.contains("SPARK_PREFILL_REPLY_FORMAT") && error.contains("FITQ_PREFILL=exact"), "{error}");
                // The opt-out, a placement with no routed layer on a Spark, and other codebooks.
                check_spark_replies(Policy::Exact, fitq, true, format).unwrap();
                check_spark_replies(Policy::Int8, fitq, false, format).unwrap();
                for experts in [Some((Mcg, &[4, 5][..])), Some((Mul1, &[4, 5][..])), None,
                    Some((Fitq, &crate::formats::exl3_storage::FITQ_SYAV_T2P5_TIERS[..]))] {
                    check_spark_replies(Policy::Int8, experts, true, format).unwrap();
                }
            }
            check_spark_replies(Policy::Int8, fitq, true, Bf16).unwrap();
        }
    }
}
