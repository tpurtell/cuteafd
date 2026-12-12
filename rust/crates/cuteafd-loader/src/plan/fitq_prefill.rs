//! FITQ prefill activation precision (#491, #587). FITQ exists for speed, so its prefill runs A8
//! by default: the dense core on the A8 route (per (row, K128) INT8 activations on INT8 IMMA,
//! FITQ weights decoded with no weight error) and the routed experts of every lane (the 2-RTX
//! TP2 ranks, the 1-RTX whole layer and the Spark workers) on the #490 FITQ WS A8 fused
//! direct-reduce exports; `exact` keeps A16 for all of them. Decode and verify always run
//! exact. The routed part covers every FITQ package that ships the A8 prefill programs (split
//! t4/t6 and SyAv t2/t3, #619, #629); a FITQ package without them prefills A16. Other codebooks
//! (MCG, MUL1) and non-trellis cores ignore the setting ([`Policy::routed_for`]).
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
    /// The routed prefill policy of a checkpoint whose experts are `codebook` and whose routed
    /// package `ships_a8` (carries `m<capacity>-a8` FITQ WS A8 prefill programs): this policy
    /// for a FITQ package with A8 programs, whatever its decoder tiers (split t4/t6, SyAv t2/t3
    /// since #629, any later width that ships them); exact (A16) for a FITQ package without
    /// them (t2p5, #631) and for every other routed family. The package, not a width list,
    /// decides, so a width that gains A8 programs is never silently run A16 (#680).
    pub fn routed_for(self, codebook: crate::Exl3Codebook, ships_a8: bool) -> Self {
        if codebook == crate::Exl3Codebook::Fitq && ships_a8 { self } else { Self::Exact }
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
/// layers all end up on the RTX lanes is not refused. Every FITQ package with Spark layouts
/// ships the Spark A8 siblings (GLM Flash and Qwen4 MoE FITQ t4/t6), so `int8` with a FITQ
/// `codebook` is A8 there.
pub fn check_spark_replies(policy: Policy, codebook: Option<crate::Exl3Codebook>, spark_layers: bool,
    prefill_reply: cuteafd_core::SparkReplyFormat) -> anyhow::Result<()> {
    let a8 = policy.routed() && codebook == Some(crate::Exl3Codebook::Fitq);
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
        // The package decides (#680): a FITQ package with A8 programs passes the policy through,
        // whatever its tiers; one without them (t2p5, #631) and MCG/MUL1 resolve exact.
        for policy in [Policy::Int8, Policy::Exact] {
            assert_eq!(policy.routed_for(Fitq, true), policy);
            assert_eq!(policy.routed_for(Fitq, false), Policy::Exact);
            for codebook in [Mcg, Mul1] {
                for ships_a8 in [false, true] {
                    let resolved = policy.routed_for(codebook, ships_a8);
                    assert_eq!(resolved, Policy::Exact, "{codebook:?} {ships_a8}");
                    assert!(!resolved.routed_a8(codebook, 4096));
                }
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
        for format in [Fp8, Nvfp4] {
            let error = check_spark_replies(Policy::Int8, Some(Fitq), true, format).unwrap_err().to_string();
            assert!(error.contains("SPARK_PREFILL_REPLY_FORMAT") && error.contains("FITQ_PREFILL=exact"), "{error}");
            // The opt-out, a placement with no routed layer on a Spark, and other codebooks.
            check_spark_replies(Policy::Exact, Some(Fitq), true, format).unwrap();
            check_spark_replies(Policy::Int8, Some(Fitq), false, format).unwrap();
            for codebook in [Some(Mcg), Some(Mul1), None] {
                check_spark_replies(Policy::Int8, codebook, true, format).unwrap();
            }
        }
        check_spark_replies(Policy::Int8, Some(Fitq), true, Bf16).unwrap();
    }
}
