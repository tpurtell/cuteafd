//! Native MXFP4 execution over the resident mounted/pushed expert arena. A phase
//! binds its reply program once. The wire descriptors select a single region
//! containing all rows, so a compact row map is the ascending wave row indices.
use crate::shared::experts::fp8::Fp8Layer;
use anyhow::{ensure, Result};
use cuteafd_core::SparkReplyFormat;
use cuteafd_ffi::{
    ergo::{
        Mxfp4InputFormat, Mxfp4Partials, Mxfp4PartialsBatch, PartialFormat, TpCombine,
        TpCombineBatch, EXPERTS, HIDDEN, MAX_ROWS,
    },
    programs::Programs,
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader::families::ergo::replies::ErgoPartialPolicy;
use cuteafd_transport::{PartialReplyPlan, PartialWire};
use std::ffi::c_void;

/// Exactly one occupied protocol-v2 partial region per unit. Can also be used by
/// local RTX onboarding, where both phases always bind BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reply(SparkReplyFormat);

impl Reply {
    pub(crate) const LOCAL: Self = Self(SparkReplyFormat::Bf16);

    pub(crate) fn spark(policy: ErgoPartialPolicy, prefill: bool) -> Self {
        Self(policy.phase_format(prefill).into())
    }

    pub(crate) fn native_format(self) -> Result<PartialFormat> {
        PartialFormat::from_reply_format(self.0)
    }

    fn region(self) -> (PartialWire, u8) {
        match self.0 {
            SparkReplyFormat::Bf16 => (PartialWire::Nvfp4, 0),
            SparkReplyFormat::Nvfp4 => (PartialWire::Nvfp4, 1),
            SparkReplyFormat::Fp8 => (PartialWire::Fp8, 1),
        }
    }

    pub(crate) fn wire(self, rows: usize) -> Result<PartialReplyPlan> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "Ergo rows exceed the partial protocol capacity"
        );
        let (wide, region) = self.region();
        Ok(PartialReplyPlan {
            wide,
            regions: vec![region; rows],
        })
    }

    /// Validate the received plan against this phase before issuing device work.
    pub(crate) fn validate_wire(self, plan: &PartialReplyPlan, rows: usize) -> Result<()> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "invalid Ergo reply row count"
        );
        plan.validate(rows)?;
        let (wide, region) = self.region();
        ensure!(
            (region == 0 || plan.wide == wide) && plan.regions.iter().all(|&r| r == region),
            "Ergo wire regions differ from the phase-bound partial format"
        );
        Ok(())
    }
}

pub(crate) struct Mxfp4Rank<'a> {
    kernel: Mxfp4Partials<'a>,
    width: usize,
    admitted_rows: usize,
    scratch_bytes: usize,
}

pub(crate) struct RankRows {
    pub rows: usize,
    pub x: Buffer,
    pub ids: Buffer,
    pub identity_map: Buffer,
    pub partials: Buffer,
    pub scratch: Buffer,
}

impl<'a> Mxfp4Rank<'a> {
    pub(crate) fn load(
        programs: &'a Programs<'a>,
        width: usize,
        input: Mxfp4InputFormat,
        reply: Reply,
        capacity: usize,
    ) -> Result<Self> {
        let format = reply.native_format()?;
        let name = format!(
            "ergo_mxfp4_{}_w{width}_partials_{}",
            input.label(),
            format.label()
        );
        let compiled_rows = programs.spec(&name)?.capacity_rows as usize;
        ensure!(
            (1..=compiled_rows).contains(&capacity),
            "Ergo admitted rank exceeds compiled capacity"
        );
        let kernel = Mxfp4Partials::load(programs, width, input, format, compiled_rows)?;
        let scratch_bytes = cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width, capacity)?;
        Ok(Self {
            kernel,
            width,
            admitted_rows: capacity,
            scratch_bytes,
        })
    }

    pub(crate) fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// # Safety
    /// The caller keeps all arena/row/graph owners live on the active stream device.
    /// `identity_map` must be the ascending U32 indexes 0..rows. IDs are U32.
    pub(crate) unsafe fn launch(
        &self,
        layer: &Fp8Layer<'_>,
        b: &RankRows,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=self.admitted_rows).contains(&b.rows),
            "Ergo rank exceeds admitted row capacity"
        );
        ensure!(
            layer.slice.width as usize == self.width
                && layer.slice.stored_width == layer.slice.width,
            "Ergo MXFP4 rank width differs from the exact packed arena"
        );
        let [up, up_scale, down, down_scale] = layer.up_down_planes()?;
        let batch = Mxfp4PartialsBatch {
            region_rows: b.rows,
            rows: b.rows,
            x: b.x,
            ids: b.ids,
            up,
            up_scale,
            down,
            down_scale,
            row_map: b.identity_map,
            out: b.partials,
            scratch: b.scratch,
        };
        // SAFETY: kernel checks the four packed-plane extents and all device/alias contracts.
        unsafe { self.kernel.launch(&batch, stream) }
    }
}

/// The rank pointer table addresses the start of each rank's sole occupied region.
/// Wire alignment never adds a prefix before that region.
pub(crate) struct CoordinatorCombine<'a> {
    kernel: TpCombine<'a>,
}

impl<'a> CoordinatorCombine<'a> {
    pub(crate) fn load(programs: &'a Programs<'a>, reply: Reply) -> Result<Self> {
        Ok(Self {
            kernel: TpCombine::load(programs, reply.native_format()?)?,
        })
    }

    /// # Safety
    /// Every pointer in the device table must reference the valid rank-ordered,
    /// unweighted plane of [rows,8] records on the coordinator device. The
    /// producer and transfers must precede the launch on this stream.
    pub(crate) unsafe fn launch(&self, b: &TpCombineBatch, stream: *mut c_void) -> Result<()> {
        ensure!(
            b.region_rows == b.rows && b.scale.bytes >= EXPERTS * HIDDEN * 4,
            "Ergo combine requires every row and all direct learned expert scales"
        );
        // SAFETY: E1 checks scalar bounds and validates every visible buffer.
        unsafe { self.kernel.launch(b, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::spark_reply::SparkReplyFormats;
    use cuteafd_ffi::ergo::TOPK;

    #[test]
    fn wire_replays_each_selected_phase_over_every_row() -> Result<()> {
        let formats = [
            SparkReplyFormat::Bf16,
            SparkReplyFormat::Nvfp4,
            SparkReplyFormat::Fp8,
        ];
        for prefill in formats {
            for decode in formats {
                let policy = ErgoPartialPolicy::from_formats(SparkReplyFormats {
                    prefill: Some(prefill),
                    decode: Some(decode),
                });
                for (phase, expected) in [(true, prefill), (false, decode)] {
                    let reply = Reply::spark(policy, phase);
                    for rows in [1, 64, 65, 2752, 4096] {
                        let mut wire = reply.wire(rows)?;
                        reply.validate_wire(&wire, rows)?;
                        assert_eq!(
                            wire.payload(TOPK, HIDDEN)?.3,
                            rows * TOPK * expected.row_bytes(HIDDEN).unwrap()
                        );
                        wire.regions[0] = 2;
                        assert!(reply.validate_wire(&wire, rows).is_err());
                    }
                }
            }
        }
        Ok(())
    }
}
