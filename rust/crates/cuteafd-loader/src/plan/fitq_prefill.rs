//! FITQ prefill activation precision (#491). FITQ exists for speed, so its prefill runs A8 by
//! default: the dense core on the A8 route (per (row, K128) INT8 activations on INT8 IMMA, FITQ
//! weights decoded with no weight error) and the coordinator RTX routed experts on the #490 FITQ
//! WS A8 fused direct-reduce exports; `exact` keeps A16 for both. Decode and verify always run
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
    /// Whether FITQ routed-expert prefill steps (above the 128 decode/verify rows) on the
    /// coordinator RTX EXL3 lanes run the `m<capacity>-a8` FITQ WS A8 exports.
    pub fn routed(self) -> bool { self == Self::Int8 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_is_the_default_and_exact_is_the_opt_out() {
        assert_eq!(Policy::default(), Policy::Int8);
        assert!(Policy::default().dense() && !Policy::Exact.dense());
        assert!(Policy::default().routed() && !Policy::Exact.routed());
        for value in ["int8", "exact"] {
            assert_eq!(value.parse::<Policy>().unwrap().to_string(), value);
        }
        for value in ["", "on", "off", "auto", "INT8", "a8"] {
            assert!(value.parse::<Policy>().unwrap_err().contains("FITQ_PREFILL must be int8 or exact"));
        }
    }
}
