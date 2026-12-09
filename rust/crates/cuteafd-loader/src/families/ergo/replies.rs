//! Explicit phase-static Ergo Spark partial-reply policy and wire bounds.
//!
//! Every prefill step selects the prefill phase wire format and every
//! decode/verify step selects the decode phase wire format; both default to
//! `Bf16`. Ergo normalizes each expert after the reply, so its NVFP4 reply is
//! the row-scaled record (`cuteafd_core::nvfp4_row`), never plain NVFP4.
//! Format choice never depends on per-request segment
//! length, batch composition, or batch row count, preserving strict
//! decode/speculative invariance and exact prefix-cache restores.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialFormat {
    Bf16,
    Nvfp4,
    Fp8,
    /// K1 v1 per-64 `i8` groups (`cuteafd_core::i8_row`).
    I8,
}

impl PartialFormat {
    /// Bytes of one `width`-element partial record (`8192` -> BF16 `16384`, FP8 `8448`,
    /// `i8` `8576`, row-scaled NVFP4 `4624`).
    pub const fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::Bf16 => width * 2,
            Self::Nvfp4 => width / 2 + width / 16 + cuteafd_core::nvfp4_row::ROW_SCALE_BYTES,
            Self::Fp8 => width + width / 32,
            Self::I8 => width + width / 32 + width / 64,
        }
    }
}

impl From<cuteafd_core::SparkReplyFormat> for PartialFormat {
    fn from(format: cuteafd_core::SparkReplyFormat) -> Self {
        match format {
            cuteafd_core::SparkReplyFormat::Bf16 => Self::Bf16,
            cuteafd_core::SparkReplyFormat::Fp8 => Self::Fp8,
            cuteafd_core::SparkReplyFormat::Nvfp4 => Self::Nvfp4,
            cuteafd_core::SparkReplyFormat::I8 => Self::I8,
        }
    }
}

impl From<PartialFormat> for cuteafd_core::SparkReplyFormat {
    fn from(format: PartialFormat) -> Self {
        match format {
            PartialFormat::Bf16 => Self::Bf16,
            PartialFormat::Nvfp4 => Self::Nvfp4,
            PartialFormat::Fp8 => Self::Fp8,
            PartialFormat::I8 => Self::I8,
        }
    }
}

/// Phase-static partial reply configuration shared by admission, planner, and runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoPartialPolicy {
    pub prefill: PartialFormat,
    pub decode: PartialFormat,
}

impl Default for ErgoPartialPolicy {
    fn default() -> Self {
        Self::from_formats(cuteafd_core::spark_reply::SparkReplyFormats::default())
    }
}

impl ErgoPartialPolicy {
    pub fn from_formats(formats: cuteafd_core::spark_reply::SparkReplyFormats) -> Self {
        Self {
            // BF16 unless SPARK_PREFILL_REPLY_FORMAT asks otherwise.
            prefill: formats.prefill(false).into(),
            decode: formats.decode().into(),
        }
    }

    pub fn prefill_format_core(self) -> cuteafd_core::SparkReplyFormat {
        self.prefill.into()
    }

    pub fn decode_format_core(self) -> cuteafd_core::SparkReplyFormat {
        self.decode.into()
    }

    pub const fn phase_format(self, prefill: bool) -> PartialFormat {
        if prefill {
            self.prefill
        } else {
            self.decode
        }
    }

    /// Maximum single-rank partial reply payload across prefill and decode phases.
    /// `decode_rows` bounds the decode/verify step rows (e.g. `decode_rows` or `slots * 64`).
    pub fn max_rank_bytes(
        self,
        unit_rows: usize,
        decode_rows: usize,
        topk: usize,
        width: usize,
    ) -> usize {
        let prefill_bytes = topk * unit_rows * self.prefill.row_bytes(width);
        let decode_bytes = topk * unit_rows.min(decode_rows) * self.decode.row_bytes(width);
        prefill_bytes.max(decode_bytes)
    }

    /// 16-byte-aligned per-row intake plane width sized to cover `max_rank_bytes` over `unit_rows`.
    pub fn intake_row_bytes(
        self,
        unit_rows: usize,
        decode_rows: usize,
        topk: usize,
        width: usize,
    ) -> usize {
        self.max_rank_bytes(unit_rows, decode_rows, topk, width)
            .div_ceil(unit_rows.max(1))
            .next_multiple_of(16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{spark_reply::SparkReplyFormats, SparkReplyFormat};

    /// Unset reply formats are BF16 in both phases; NVFP4 (row-scaled) is an explicit request.
    #[test]
    fn unset_prefill_replies_stay_bf16_and_nvfp4_is_opt_in() {
        let unset = ErgoPartialPolicy::from_formats(SparkReplyFormats::default());
        assert_eq!((unset.prefill, unset.decode), (PartialFormat::Bf16, PartialFormat::Bf16));
        assert_eq!(ErgoPartialPolicy::default(), unset);
        let nvfp4 = ErgoPartialPolicy::from_formats(SparkReplyFormats {
            prefill: Some(SparkReplyFormat::Nvfp4),
            decode: None,
        });
        assert_eq!((nvfp4.prefill, nvfp4.decode), (PartialFormat::Nvfp4, PartialFormat::Bf16));
    }

    #[test]
    fn phase_static_policy_ignores_segment_lengths_and_covers_all_pairs() {
        let default = ErgoPartialPolicy::default();
        assert_eq!(default.prefill, PartialFormat::Bf16);
        assert_eq!(default.decode, PartialFormat::Bf16);
        assert_eq!(PartialFormat::Bf16.row_bytes(8192), 16384);
        assert_eq!(PartialFormat::Fp8.row_bytes(8192), 8448);
        assert_eq!(PartialFormat::Nvfp4.row_bytes(8192), 4624);
        assert_eq!(Some(PartialFormat::I8.row_bytes(8192)), cuteafd_core::i8_row::record_bytes(8192));
        assert_eq!(PartialFormat::from(SparkReplyFormat::I8), PartialFormat::I8);
        assert_eq!(cuteafd_core::nvfp4_row::record_bytes(8192), Some(4624));

        for prefill in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4] {
            for decode in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4] {
                let policy = ErgoPartialPolicy::from_formats(SparkReplyFormats {
                    prefill: Some(prefill),
                    decode: Some(decode),
                });
                assert_eq!(policy.phase_format(true), PartialFormat::from(prefill));
                assert_eq!(policy.phase_format(false), PartialFormat::from(decode));
                let bound = policy.max_rank_bytes(2752, 1024, 8, 8192);
                let expected = (8 * 2752 * PartialFormat::from(prefill).row_bytes(8192))
                    .max(8 * 1024 * PartialFormat::from(decode).row_bytes(8192));
                assert_eq!(bound, expected);
                let row = policy.intake_row_bytes(2752, 1024, 8, 8192);
                assert!(row * 2752 >= bound && row % 16 == 0);
            }
        }
    }
}
