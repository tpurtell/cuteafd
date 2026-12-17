//! Pure-Rust planner/runtime scratch sizing for SM120 fused MUL1 dense decode (`mul1_programs`).
//!
//! Computes exact 64 KiB-aligned `x_rot` + `partial` scratch and separate zero-initialized
//! `counters` extents from [`cuteafd_ffi::mul1_dense::fused_decode_policy`], matching both
//! `v41_mul1_decode.py` and [`cuteafd_core::aligned_device::aligned_64k_raw_bytes`] byte-for-byte.
use crate::formats::trellis_core::ProjectionScratchLayout;
use anyhow::{ensure, Context, Result};
use cuteafd_core::aligned_device::aligned_64k_raw_bytes;
use cuteafd_ffi::mul1_dense::{
    fused_decode_policy, mul1_decode_full_name, mul1_decode_stem, Mul1FusedDecodePolicy,
    Mul1Output, FUSED_DECODE_PARTIAL_ALIGN, FUSED_DECODE_ROWS, FUSED_DECODE_SCRATCH_ALIGN,
};

/// One dense MUL1 matrix geometry for non-V4.1 fused decode planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mul1DenseMatrix {
    pub k: usize,
    pub n: usize,
    pub bits: usize,
    pub side: usize,
    pub output: Mul1Output,
}

/// Exact planner and runtime scratch layout for one fused MUL1 dense decode owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedDecodeScratchPlan {
    /// Maximum rows per single fused kernel launch (`rows.min(128)`).
    pub scratch_rows: usize,
    /// Offset of `x_rot` inside the 64 KiB-aligned scratch backing (always `0`).
    pub x_rot_offset: usize,
    /// Logical byte extent of `x_rot` at `scratch_rows`.
    pub x_rot_bytes: usize,
    /// Offset of `partial` inside the 64 KiB-aligned scratch backing (`x_rot_bytes` rounded up to 64 KiB).
    pub partial_offset: usize,
    /// Logical byte extent of `partial` at `scratch_rows`.
    pub partial_bytes: usize,
    /// Logical interior bytes passed to `Allocation::aligned_64k`.
    pub scratch_logical_bytes: usize,
    /// Exact physical `cudaMalloc` bytes of `Allocation::aligned_64k(device, scratch_logical_bytes)`.
    pub scratch_raw_bytes: usize,
    /// Exact physical `cudaMalloc` bytes of the separate zero-initialized `counters` backing.
    pub fixed_bytes: usize,
}

impl FusedDecodeScratchPlan {
    /// Total physical device bytes across both owners (`mul1_scratch + mul1_fixed`).
    pub fn total_bytes(&self) -> Result<usize> {
        self.scratch_raw_bytes
            .checked_add(self.fixed_bytes)
            .context("fused MUL1 decode scratch total overflow")
    }
}

impl Mul1DenseMatrix {
    pub fn policy(self) -> Result<Mul1FusedDecodePolicy> {
        fused_decode_policy(self.k, self.n, self.bits, self.side, self.output)
            .with_context(|| format!("unsupported fused MUL1 dense geometry {self:?}"))
    }

    pub fn stem(self) -> String {
        mul1_decode_stem(self.k, self.n, self.bits, self.side, self.output)
    }

    pub fn full_name(self) -> String {
        mul1_decode_full_name(self.k, self.n, self.bits, self.side, self.output)
    }

    /// Compute the exact 64 KiB-aligned scratch and non-aliased counter plan for serving up to
    /// `rows` rows (larger capacities run in bounded `<= 128`-row pieces over `rows.min(128)` scratch).
    pub fn fused_decode_scratch_plan(self, rows: usize) -> Result<FusedDecodeScratchPlan> {
        ensure!(
            (1..=4096).contains(&rows),
            "fused MUL1 decode row capacity {rows} outside 1..=4096"
        );
        let policy = self.policy()?;
        let scratch_rows = rows.min(FUSED_DECODE_ROWS);
        let x_rot_bytes = policy.x_rot_bytes(scratch_rows, self.k)?;
        let partial_offset = x_rot_bytes
            .checked_next_multiple_of(FUSED_DECODE_SCRATCH_ALIGN)
            .context("fused MUL1 decode partial offset overflow")?;
        let partial_bytes = policy.partial_bytes(scratch_rows, self.n)?;
        let partial_aligned = partial_bytes
            .checked_next_multiple_of(FUSED_DECODE_PARTIAL_ALIGN)
            .context("fused MUL1 decode partial extent overflow")?;
        let scratch_logical_bytes = partial_offset
            .checked_add(partial_aligned)
            .context("fused MUL1 decode logical scratch overflow")?;
        let scratch_raw_bytes = aligned_64k_raw_bytes(scratch_logical_bytes)
            .context("fused MUL1 decode raw 64 KiB scratch overflow")?;
        let fixed_bytes = policy.counter_bytes(FUSED_DECODE_ROWS, self.n)?;
        Ok(FusedDecodeScratchPlan {
            scratch_rows,
            x_rot_offset: 0,
            x_rot_bytes,
            partial_offset,
            partial_bytes,
            scratch_logical_bytes,
            scratch_raw_bytes,
            fixed_bytes,
        })
    }

    /// Planner [`ProjectionScratchLayout`] carrying exact physical `mul1_scratch` and `mul1_fixed` owners.
    pub fn fused_decode_head_layout(self, rows: usize) -> Result<ProjectionScratchLayout> {
        let plan = self.fused_decode_scratch_plan(rows)?;
        ProjectionScratchLayout::for_mul1_fused(plan.scratch_raw_bytes, plan.fixed_bytes, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::trellis_core::{MUL1_FIXED_OWNER, MUL1_SCRATCH_OWNER};

    #[test]
    fn stage2_lm_heads_achieve_expected_vram_savings_across_all_four_families() -> Result<()> {
        // (label, k, n, rows, legacy_uses_packed, min_saving_mib)
        let cases = [
            ("glm5_flash r64", 4096, 154880, 64, false, 189.0),
            ("glm5_flash r128", 4096, 154880, 128, false, 378.0),
            ("qwen4_moe r64", 2048, 248320, 64, false, 181.8),
            ("qwen4_moe r128", 2048, 248320, 128, false, 363.7),
            ("hy4_flash TP1 r64", 3072, 120832, 64, true, 117.9),
            ("hy4_flash TP2 r64", 3072, 60416, 64, true, 58.9),
            ("hy4 TP1 r64", 6144, 120832, 64, true, 206.4),
            ("hy4 TP2 r64", 6144, 60416, 64, true, 103.2),
        ];
        for (label, k, n, rows, packed, min_saving_mib) in cases {
            for bits in [6usize, 8] {
                let matrix = Mul1DenseMatrix {
                    k,
                    n,
                    bits,
                    side: 1,
                    output: Mul1Output::F32,
                };
                let plan = matrix.fused_decode_scratch_plan(rows)?;
                assert_eq!(plan.scratch_rows, rows.min(FUSED_DECODE_ROWS));
                assert_eq!(plan.x_rot_offset, 0);
                assert_eq!(plan.partial_offset % FUSED_DECODE_SCRATCH_ALIGN, 0);
                assert_eq!(plan.fixed_bytes, 4);
                let fused_layout = matrix.fused_decode_head_layout(rows)?;
                assert!(fused_layout.is_mul1_fused());
                assert_eq!(fused_layout.extents[MUL1_SCRATCH_OWNER], plan.scratch_raw_bytes);
                assert_eq!(fused_layout.extents[MUL1_FIXED_OWNER], plan.fixed_bytes);
                assert_eq!(fused_layout.bytes()?, plan.total_bytes()?);

                let legacy_has_fused = ProjectionScratchLayout::has_fused_k8_route(k, n, 1, bits);
                let legacy = ProjectionScratchLayout::new_with_fused(k, n, rows, legacy_has_fused)?;
                let legacy_bytes = if packed { legacy.packed_bytes()? } else { legacy.bytes()? };
                let fused_bytes = fused_layout.bytes()?;
                let saving_mib = (legacy_bytes - fused_bytes) as f64 / (1024.0 * 1024.0);
                assert!(
                    saving_mib >= min_saving_mib,
                    "{label} K{bits}: expected >= {min_saving_mib:.1} MiB savings, got {saving_mib:.2} MiB (legacy={legacy_bytes}, fused={fused_bytes})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rows_above_128_cap_scratch_to_128_and_refuse_mixed_merge() -> Result<()> {
        let matrix = Mul1DenseMatrix {
            k: 4096,
            n: 154880,
            bits: 6,
            side: 1,
            output: Mul1Output::F32,
        };
        let p128 = matrix.fused_decode_scratch_plan(128)?;
        let p256 = matrix.fused_decode_scratch_plan(256)?;
        assert_eq!(p256.scratch_rows, 128);
        assert_eq!(p256.scratch_raw_bytes, p128.scratch_raw_bytes);
        assert_eq!(p256.fixed_bytes, p128.fixed_bytes);

        let mut fused = matrix.fused_decode_head_layout(64)?;
        let legacy = ProjectionScratchLayout::new(4096, 154880, 64)?;
        assert!(fused.merge(&legacy).is_err());
        Ok(())
    }
}
