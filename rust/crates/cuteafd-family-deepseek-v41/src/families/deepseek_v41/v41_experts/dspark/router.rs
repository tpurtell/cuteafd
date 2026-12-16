//! Per-stage router scratch; writes directly into the expert wave's stable inputs.
use super::DsparkWeights;
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::shared::memory::Tag;
use crate::shared::memory::DeviceAllocation;
use anyhow::{ensure, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, V41Router};
use std::ffi::c_void;

/// Resolve `mtp.{stage}.ffn.gate.bias_vl`, falling back cleanly to
/// `mtp.{stage}.ffn.gate.bias` when a checkpoint omits `bias_vl` (e.g. Mia EXL3).
pub fn resolve_router_bias_vl(tensors: &NativeRtxTensors<'_>, stage: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(stage < 3, "invalid dSpark router stage");
    match tensors.get(&format!("mtp.{stage}.ffn.gate.bias_vl")) {
        Ok(bias_vl) => Ok(bias_vl),
        Err(_) => tensors.get(&format!("mtp.{stage}.ffn.gate.bias")),
    }
}

pub struct DsparkRouter<'weights, 'library> {
    // Keep the complete checkpoint owner borrowed while retaining tensor views.
    _weights: &'weights DsparkWeights<'library>,
    tensors: [CuteafdDeviceBuffer; 3],
    kernel: V41Router<'library>,
    scores: DeviceAllocation<'library>,
    stage: usize,
    capacity: usize,
}
impl<'library> DsparkWeights<'library> {
    pub fn router(
        &self,
        stage: usize,
        capacity: usize,
        budget: usize,
    ) -> Result<DsparkRouter<'_, 'library>> {
        ensure!(stage < 3, "invalid dSpark router stage");
        let bytes = DsparkRouter::device_bytes(capacity)?;
        ensure!(bytes <= budget, "dSpark router exceeds budget");
        let tensors = [
            self.tensor(&format!("mtp.{stage}.ffn.gate.weight"))?,
            self.tensor(&format!("mtp.{stage}.ffn.gate.bias"))?,
            resolve_router_bias_vl(&self.auxiliary, stage)?,
        ];
        let library = self.library;
        Ok(DsparkRouter {
            _weights: self,
            tensors,
            kernel: library.v41_router()?,
            scores: DeviceAllocation::new(library, bytes, Tag::drafter_workspace("v41/draft-router"))?,
            stage,
            capacity,
        })
    }
}
impl DsparkRouter<'_, '_> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid dSpark router capacity"
        );
        Ok(capacity * 128 * 4)
    }
    pub(super) fn matches_stage(&self, weights: &DsparkWeights<'_>, stage: usize) -> bool {
        self.stage == stage && std::ptr::addr_eq(self._weights, weights)
    }
    pub(in crate::families::deepseek_v41::v41_experts) fn matches(
        &self,
        weights: &crate::families::deepseek_v41::v41_experts::ExpertWeights<'_>,
    ) -> bool {
        self._weights.full_expert(self.stage).is_some_and(|stage| std::ptr::eq(stage, weights))
    }
    /// Caller must drain the stream, including on launch failure, before releasing
    /// this borrow: the first kernel may already be using scores scratch.
    pub(in crate::families::deepseek_v41::v41_experts) unsafe fn enqueue(
        &mut self,
        inputs: [CuteafdDeviceBuffer; 3],
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.capacity,
            "dSpark router rows exceed capacity"
        );
        unsafe {
            self.kernel.launch(
                inputs[0],
                self.tensors[0],
                self.tensors[1],
                self.tensors[2],
                None,
                self.scores.buffer,
                inputs[1],
                inputs[2],
                rows,
                128,
                stream,
            )
        }
    }
}

#[cfg(test)]
mod router_bias_vl_tests {
    use super::*;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    #[test]
    fn router_uses_bias_vl_when_present_and_falls_back_to_bias_when_absent() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 64 << 20)?;

        // Official checkpoint: both bias and bias_vl present -> distinct device addresses.
        let with_vl = NativeRtxTensors::test_fixture(
            &library,
            &[
                ("mtp.0.ffn.gate.bias", 512),
                ("mtp.0.ffn.gate.bias_vl", 512),
            ],
        )?;
        let bias = with_vl.get("mtp.0.ffn.gate.bias")?;
        let bias_vl = with_vl.get("mtp.0.ffn.gate.bias_vl")?;
        let resolved = resolve_router_bias_vl(&with_vl, 0)?;
        assert_eq!(resolved.ptr, bias_vl.ptr);
        assert_ne!(resolved.ptr, bias.ptr);

        // Mia EXL3 checkpoint: mtp.*.ffn.gate.bias_vl omitted -> falls back cleanly to plain bias.
        let without_vl = NativeRtxTensors::test_fixture(
            &library,
            &[
                ("mtp.0.ffn.gate.bias", 512),
                ("mtp.1.ffn.gate.bias", 512),
                ("mtp.2.ffn.gate.bias", 512),
            ],
        )?;
        for stage in 0..3 {
            let expected = without_vl.get(&format!("mtp.{stage}.ffn.gate.bias"))?;
            let resolved = resolve_router_bias_vl(&without_vl, stage)?;
            assert_eq!(resolved.ptr, expected.ptr);
            assert_eq!(resolved.bytes, 512);
        }

        // Invalid stage or missing both bias and bias_vl must fail closed.
        assert!(resolve_router_bias_vl(&without_vl, 3).is_err());
        let missing = NativeRtxTensors::test_fixture(&library, &[("mtp.0.ffn.gate.weight", 512)])?;
        assert!(resolve_router_bias_vl(&missing, 0).is_err());
        Ok(())
    }
}
