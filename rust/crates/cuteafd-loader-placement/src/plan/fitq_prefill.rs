//! Int8 prefill of EXL3 checkpoints (`EXL3_PREFILL`, #491, #587): prefill steps run INT8 activations (A8), decode
//! and verify always run exact (A16). Two places take it: FITQ's dense core (per (row, K128) INT8 activations on
//! INT8 IMMA, FITQ weights decoded with no weight error), and the routed experts of every lane (the 2-RTX TP2
//! ranks, the 1-RTX whole layer and the Spark workers) on the #490 FITQ WS A8 fused direct-reduce exports.
//!
//! A launch asks for a [`Request`]; each routed package resolves it to the [`Policy`] that is priced, sealed into
//! the Spark workers' selection and bound ([`Request::routed_for`]). The package, not a width list, decides (#680):
//! `auto` runs int8 for a FITQ package that has the programs (split t4/t6 and SyAv t2/t3, #619, #629), else A16;
//! `int8` refuses a package without them; `exact` is always A16.
use std::{fmt, str::FromStr};

pub const ENV: &str = "CUTEAFD_EXL3_PREFILL";
pub const KEY: &str = "EXL3_PREFILL";

/// What a launch asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Request {
    /// Int8 wherever the checkpoint and its package have it.
    #[default]
    Auto,
    /// Int8, or no launch.
    Int8,
    Exact,
}
impl FromStr for Request {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "int8" => Ok(Self::Int8),
            "exact" => Ok(Self::Exact),
            _ => Err(format!("{KEY} must be auto, int8 or exact, got {value:?}")),
        }
    }
}
impl fmt::Display for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self { Self::Auto => "auto", Self::Int8 => "int8", Self::Exact => "exact" })
    }
}
impl Request {
    /// What a FITQ dense core runs. No other core has int8 programs.
    pub fn fitq_core(self) -> Policy {
        if self == Self::Exact { Policy::Exact } else { Policy::Int8 }
    }
    /// What the routed experts of a checkpoint run: `codebook` of its EXL3 experts (`None`: it has none), from a
    /// package that `ships_a8` (carries `m<capacity>-a8` prefill programs). Only FITQ has an int8 form, whatever
    /// another package claims.
    pub fn routed_for(self, codebook: Option<cuteafd_loader_io::Exl3Codebook>, ships_a8: bool) -> anyhow::Result<Policy> {
        let runs = ships_a8 && codebook == Some(cuteafd_loader_io::Exl3Codebook::Fitq);
        match self {
            Self::Auto | Self::Int8 if runs => Ok(Policy::Int8),
            Self::Auto | Self::Exact => Ok(Policy::Exact),
            Self::Int8 => anyhow::bail!("{KEY}=int8 needs int8 prefill programs, and {} none; leave {KEY} at auto \
                or set it to exact to prefill at 16 bits", match codebook {
                    Some(codebook) => format!("the {} expert package this layout runs has", codebook.marker().to_uppercase()),
                    None => "this checkpoint's experts (not EXL3) have".into(),
                }),
        }
    }
}

/// What a package runs: a resolved [`Request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Policy {
    /// A8 prefill.
    Int8,
    /// Exact A16 prefill.
    Exact,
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
    /// Whether a routed EXL3 capacity of a `codebook` checkpoint runs its A8 sibling.
    pub fn routed_a8(self, codebook: cuteafd_loader_io::Exl3Codebook, capacity: u32) -> bool {
        self.routed() && codebook == cuteafd_loader_io::Exl3Codebook::Fitq && capacity > ROUTED_DECODE_ROWS
    }
    /// The export directory name of a routed EXL3 capacity: `m<capacity>` or its A8 sibling.
    pub fn routed_export(self, codebook: cuteafd_loader_io::Exl3Codebook, capacity: u32) -> String {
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

/// Spark FITQ prefill programs write the token sums in their core and leave no rotated FC2
/// rows, so Spark workers cannot produce a compressed prefill reply from them: the FITQ WS A8
/// fused direct-reduce (`int8`), and on SM121 the FITQ WS A16 arrive-finalize FC2 (#647,
/// `exact`, at the prefill capacities its FC2 fits). Shared by the offline plan and engine
/// startup, on the solved placement: a launch whose routed layers all end up on the RTX lanes
/// is not refused.
pub fn check_spark_replies(policy: Request, codebook: Option<cuteafd_loader_io::Exl3Codebook>, spark_layers: bool,
    prefill_reply: cuteafd_core::SparkReplyFormat) -> anyhow::Result<()> {
    let fitq = codebook == Some(cuteafd_loader_io::Exl3Codebook::Fitq);
    anyhow::ensure!(!(fitq && spark_layers) || prefill_reply == cuteafd_core::SparkReplyFormat::Bf16,
        "SPARK_PREFILL_REPLY_FORMAT compresses Spark prefill replies, which FITQ routed prefill \
         ({KEY}={policy}) cannot produce: its Spark programs write token sums in the core and keep \
         no FC2 rows; leave the prefill reply format unset (BF16)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `auto`, the default, runs what `int8` ran before it existed, package by package: int8 for a FITQ package with
    /// the programs, A16 for one without (t2p5, #631) and for MCG and MUL1. `int8` now refuses all but the first.
    #[test]
    fn auto_runs_int8_where_the_package_has_it_and_int8_refuses_the_rest() {
        use cuteafd_loader_io::Exl3Codebook::{Fitq, Mcg, Mul1};
        assert_eq!(Request::default(), Request::Auto);
        for (codebook, ships_a8, auto) in [(Some(Fitq), true, Policy::Int8), (Some(Fitq), false, Policy::Exact),
            (Some(Mul1), true, Policy::Exact), (Some(Mul1), false, Policy::Exact),
            (Some(Mcg), true, Policy::Exact), (Some(Mcg), false, Policy::Exact), (None, false, Policy::Exact)] {
            assert_eq!(Request::Auto.routed_for(codebook, ships_a8).unwrap(), auto, "{codebook:?} {ships_a8}");
            assert_eq!(Request::Exact.routed_for(codebook, ships_a8).unwrap(), Policy::Exact, "{codebook:?}");
            let asked = Request::Int8.routed_for(codebook, ships_a8);
            if auto == Policy::Int8 { assert_eq!(asked.unwrap(), Policy::Int8); continue; }
            let error = asked.unwrap_err().to_string();
            assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs")
                && error.contains("leave EXL3_PREFILL at auto or set it to exact"), "{error}");
            assert!(error.contains(codebook.map_or("not EXL3".into(), |c| c.marker().to_uppercase()).as_str()), "{error}");
        }
        // FITQ's dense core: no package choice, and only `exact` keeps it at 16 bits.
        for (request, core) in [(Request::Auto, Policy::Int8), (Request::Int8, Policy::Int8), (Request::Exact, Policy::Exact)] {
            assert_eq!(request.fitq_core(), core);
            assert_eq!((core.dense(), core.routed()), (core == Policy::Int8, core == Policy::Int8));
        }
        // Routed A8 is FITQ prefill only: decode capacities and other codebooks keep `m<c>`.
        for (policy, codebook, capacity, directory) in [(Policy::Int8, Fitq, 256, "m256-a8"),
            (Policy::Int8, Fitq, 4096, "m4096-a8"), (Policy::Int8, Fitq, 128, "m128"), (Policy::Int8, Fitq, 1, "m1"),
            (Policy::Exact, Fitq, 4096, "m4096"), (Policy::Int8, Mcg, 4096, "m4096"), (Policy::Int8, Mul1, 256, "m256")] {
            assert_eq!(policy.routed_export(codebook, capacity), directory);
            assert_eq!(policy.routed_a8(codebook, capacity), directory.ends_with("-a8"));
        }
        for value in ["auto", "int8", "exact"] {
            assert_eq!(value.parse::<Request>().unwrap().to_string(), value);
        }
        for value in ["", "on", "off", "AUTO", "INT8", "a8"] {
            assert!(value.parse::<Request>().unwrap_err().contains("EXL3_PREFILL must be auto, int8 or exact"));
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

    /// FITQ with routed layers on the Sparks refuses `SPARK_PREFILL_REPLY_FORMAT=fp8|nvfp4`
    /// before anything starts (plan and engine startup call this on the solved placement), under
    /// both policies: int8 runs the A8 direct-reduce, and exact runs the SM121 A16 programs whose
    /// FC2 finalizes the top-k sum (#647). Neither leaves FC2 rows for a compressed reply.
    #[test]
    fn fitq_refuses_compressed_spark_prefill_replies_only_with_spark_layers() {
        use cuteafd_loader_io::Exl3Codebook::{Fitq, Mcg, Mul1};
        use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
        for format in [Fp8, Nvfp4] {
            for policy in [Request::Auto, Request::Int8, Request::Exact] {
                let error = check_spark_replies(policy, Some(Fitq), true, format).unwrap_err().to_string();
                assert!(error.contains("SPARK_PREFILL_REPLY_FORMAT") && error.contains(&format!("EXL3_PREFILL={policy}"))
                    && error.contains("no FC2 rows"), "{error}");
                // A placement with no routed layer on a Spark, and other codebooks.
                check_spark_replies(policy, Some(Fitq), false, format).unwrap();
                for codebook in [Some(Mcg), Some(Mul1), None] {
                    check_spark_replies(policy, codebook, true, format).unwrap();
                }
            }
        }
        for policy in [Request::Auto, Request::Int8, Request::Exact] {
            check_spark_replies(policy, Some(Fitq), true, Bf16).unwrap();
        }
    }
}
