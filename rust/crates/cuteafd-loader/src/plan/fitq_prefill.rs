//! FITQ prefill activation precision (#491, #587). FITQ exists for speed, so its prefill runs A8
//! by default: the dense core on the A8 route (per (row, K128) INT8 activations on INT8 IMMA,
//! FITQ weights decoded with no weight error) and the routed experts of every lane (the 2-RTX
//! TP2 ranks, the 1-RTX whole layer and the Spark workers) on the #490 FITQ WS A8 fused
//! direct-reduce exports; `exact` keeps A16 for all of them. Decode and verify always run
//! exact. Other codebooks (MCG, MUL1) and non-trellis cores ignore the setting.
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
        for value in ["int8", "exact"] {
            assert_eq!(value.parse::<Policy>().unwrap().to_string(), value);
        }
        for value in ["", "on", "off", "auto", "INT8", "a8"] {
            assert!(value.parse::<Policy>().unwrap_err().contains("FITQ_PREFILL must be int8 or exact"));
        }
    }
}
