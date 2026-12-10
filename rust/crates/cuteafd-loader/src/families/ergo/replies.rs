//! Explicit phase-static Ergo Spark partial-reply policy and wire bounds.
//!
//! Every prefill step selects the prefill phase wire format and every
//! decode/verify step selects the decode phase wire format. Omitted, prefill is
//! `I8` on both expert formats; decode is `Bf16`. EXL3 `i8` passes the
//! extra-optimization gate against BF16 replies. MXFP4 `i8` fails it (prefill
//! ΔKL +0.0041, KL upper95 0.0084) and is the default anyway by operator
//! decision #214 for its 1.50x 8K prefill; `bf16` opts out. Ergo normalizes
//! each expert after the reply, so its
//! NVFP4 reply is the row-scaled record (`cuteafd_core::nvfp4_row`), never plain
//! NVFP4.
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

impl ErgoPartialPolicy {
    /// The prefill format when `SPARK_PREFILL_REPLY_FORMAT` is omitted. The Spark
    /// worker and the coordinator resolve it from the same expert format.
    pub const fn default_prefill(experts: super::NativeSparkFormat) -> PartialFormat {
        match experts {
            super::NativeSparkFormat::Exl3 | super::NativeSparkFormat::Mxfp4 => PartialFormat::I8,
        }
    }

    pub fn from_formats(
        formats: cuteafd_core::spark_reply::SparkReplyFormats,
        experts: super::NativeSparkFormat,
    ) -> Self {
        Self {
            prefill: formats.prefill.map_or(Self::default_prefill(experts), Into::into),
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
    use crate::families::ergo::NativeSparkFormat;
    use cuteafd_core::{spark_reply::SparkReplyFormats, SparkReplyFormat};

    /// Omitted, EXL3 and MXFP4 prefill replies are `i8`; decode is BF16 on both. An
    /// explicit selection always wins.
    #[test]
    fn omitted_prefill_follows_the_experts_and_explicit_formats_override() {
        let unset = SparkReplyFormats::default();
        let exl3 = ErgoPartialPolicy::from_formats(unset, NativeSparkFormat::Exl3);
        assert_eq!((exl3.prefill, exl3.decode), (PartialFormat::I8, PartialFormat::Bf16));
        let mxfp4 = ErgoPartialPolicy::from_formats(unset, NativeSparkFormat::Mxfp4);
        assert_eq!((mxfp4.prefill, mxfp4.decode), (PartialFormat::I8, PartialFormat::Bf16));
        // Decision #214's opt-out: an explicit bf16 restores BF16 MXFP4 prefill replies.
        let opt_out = ErgoPartialPolicy::from_formats(
            SparkReplyFormats { prefill: Some(SparkReplyFormat::Bf16), decode: None }, NativeSparkFormat::Mxfp4);
        assert_eq!((opt_out.prefill, opt_out.decode), (PartialFormat::Bf16, PartialFormat::Bf16));
        for experts in [NativeSparkFormat::Exl3, NativeSparkFormat::Mxfp4] {
            for prefill in [SparkReplyFormat::Bf16, SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4, SparkReplyFormat::I8] {
                let explicit = ErgoPartialPolicy::from_formats(
                    SparkReplyFormats { prefill: Some(prefill), decode: None }, experts);
                assert_eq!((explicit.prefill, explicit.decode), (PartialFormat::from(prefill), PartialFormat::Bf16));
            }
            let decode = ErgoPartialPolicy::from_formats(
                SparkReplyFormats { prefill: None, decode: Some(SparkReplyFormat::I8) }, experts);
            assert_eq!((decode.prefill, decode.decode), (ErgoPartialPolicy::default_prefill(experts), PartialFormat::I8));
        }
    }

    #[test]
    fn phase_static_policy_ignores_segment_lengths_and_covers_all_pairs() {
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
                }, NativeSparkFormat::Exl3);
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
