//! FITQ prefill activation precision (#491). FITQ exists for speed, so its dense core prefill
//! runs the A8 route (per (row, K128) INT8 activations on INT8 IMMA, FITQ weights decoded with
//! no weight error) by default; `exact` keeps A16. Decode and verify always run exact. Other
//! codebooks (MCG, MUL1) and non-trellis cores ignore the setting.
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
    // Routed experts: the #490 duel winner adds `routed()` here and its selector where
    // `shared/experts/exl3/execution.rs` picks the FITQ WS kernel. Until then routed FITQ
    // prefill stays exact under either value.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_is_the_default_and_exact_is_the_opt_out() {
        assert_eq!(Policy::default(), Policy::Int8);
        assert!(Policy::default().dense() && !Policy::Exact.dense());
        for value in ["int8", "exact"] {
            assert_eq!(value.parse::<Policy>().unwrap().to_string(), value);
        }
        for value in ["", "on", "off", "auto", "INT8", "a8"] {
            assert!(value.parse::<Policy>().unwrap_err().contains("FITQ_PREFILL must be int8 or exact"));
        }
    }
}
