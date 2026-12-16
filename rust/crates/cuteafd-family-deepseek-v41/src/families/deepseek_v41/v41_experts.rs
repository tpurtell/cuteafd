//! Native V4.1 expert family: coordinator exchange, local and TP2 waves,
//! and the dSpark drafter. The layer, resident-weight, execution,
//! host-exchange and EXL3 types live in `shared::experts`; the re-exports below
//! keep the family's paths for one step.
use crate::shared::memory::{DeviceAllocation, LoadStream};
pub mod coordinator;
pub mod local;
pub mod tp2;
pub mod tp2_ffn;
pub mod dspark;
#[cfg(test)]
pub(super) mod exl3_tests;
pub use crate::shared::experts::exl3;
pub use crate::shared::experts::execution::ExpertExecution;
pub use crate::shared::experts::layer::{ExpertFormat, ExpertLayer, ExpertLoadBudget, ExpertWeights};

use anyhow::{ensure, Context, Result};
use std::ffi::c_void;

fn rtx_layout(cards: usize) -> Result<&'static str> {
    match cards {
        1 => Ok("rtx-tp1"),
        2 => Ok("rtx-tp2"),
        _ => anyhow::bail!("V4.1 coordinator experts run on one or two RTX, got {cards}"),
    }
}
/// The package running this checkpoint's target experts on `cards` RTX, installed under
/// `root` (`NativeLibrary::artifact_root`).
pub fn exl3_package(root: &std::path::Path, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    cards: usize) -> Result<std::path::PathBuf> {
    let manifest = catalog.exl3().context("V4.1 EXL3 package requires an EXL3 checkpoint")?;
    Ok(exl3::aot_package_layout(root, &manifest.codebook().package_name("v41", manifest.decoder_tiers()),
        rtx_layout(cards)?))
}
/// The package running its dSpark experts (their own tiers and geometry) on `cards` RTX.
pub fn exl3_draft_package(root: &std::path::Path, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    cards: usize) -> Result<std::path::PathBuf> {
    let manifest = catalog.exl3().context("dSpark EXL3 package requires an EXL3 checkpoint")?;
    // Without a selected drafter the manifest still answers with the target's tiers.
    ensure!(catalog.routed_experts().draft_stages > 0, "dSpark EXL3 package requires a selected drafter");
    Ok(exl3::aot_package_layout(root, &manifest.draft_package_name("v41_dspark"), rtx_layout(cards)?))
}

/// Experts and router must agree on the input rows: a router that sends BF16 leaves its FP8 K32
/// rows unwritten, and experts reading those would run on stale data.
pub fn check_router_rows(router_bf16: bool, experts_bf16: bool) -> Result<()> {
    let name = |bf16| if bf16 { "BF16" } else { "FP8 K32" };
    ensure!(router_bf16 == experts_bf16, "V4.1 router writes {} expert rows but the RTX experts read {}",
        name(router_bf16), name(experts_bf16));
    Ok(())
}

/// The dSpark stage FFN on a native expert wave: the drafter's router and
/// shared expert are family code, the routed experts the shared execution.
pub trait DraftExpertExecution {
    /// Run routing, shared FFN and the three routed experts on one wave stream.
    /// The existing reducer adds shared BF16 output after expert accumulation.
    /// # Safety
    /// Hidden states must be finite and initialized with producer writes ordered
    /// on this stream; serialize wave use and finish external readers before reuse.
    unsafe fn ffn_draft(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
    ) -> Result<()>;

    /// Caller must drain this wave's stream before releasing router/shared scratch.
    unsafe fn enqueue_draft_ffn(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
    ) -> Result<()>;

    /// Containing owner must drain the supplied stream before releasing scratch.
    unsafe fn enqueue_draft_ffn_on(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Compute the dSpark shared expert directly into this wave's shared output.
    /// # Safety
    /// Hidden states must be finite and initialized, with producer writes ordered
    /// on this stream; external consumers must finish before output reuse.
    unsafe fn shared_draft(
        &mut self,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
    ) -> Result<()>;

    /// Route the current hidden states through this exact dSpark stage's gate.
    /// Drains the stream before returning so the router scratch can be reused.
    /// # Safety
    /// Hidden states must be initialized with finite router logits on this device;
    /// external producers/readers must finish or be ordered on this stream.
    unsafe fn route_draft(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        rows: u32,
    ) -> Result<()>;
}

impl DraftExpertExecution for ExpertExecution<'_, '_> {
    unsafe fn ffn_draft(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
    ) -> Result<()> {
        let launched = unsafe { self.enqueue_draft_ffn(router, shared, rows) };
        let drained = self.synchronize();
        launched.and(drained)
    }

    unsafe fn enqueue_draft_ffn(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
    ) -> Result<()> {
        unsafe { self.enqueue_draft_ffn_on(router, shared, rows, self.stream()) }
    }

    unsafe fn enqueue_draft_ffn_on(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            router.matches(self._weights) && shared.matches(self._weights),
            "dSpark FFN stage owners differ"
        );
        ensure!(
            rows > 0 && rows <= self.kernel.info().capacity_rows,
            "invalid dSpark FFN rows"
        );
        let output = self
            .shared
            .as_ref()
            .context("dSpark FFN requires coordinator output")?
            .buffer;
        unsafe {
            router.enqueue(self.inputs(), rows as usize, stream)?;
            shared.enqueue(self.hidden.buffer, output, rows, stream)?;
            self.launch_on(rows, true, stream)
        }
    }

    unsafe fn shared_draft(
        &mut self,
        shared: &mut dspark::DsparkSharedFfn<'_, '_>,
        rows: u32,
    ) -> Result<()> {
        ensure!(
            shared.matches(self._weights),
            "shared FFN and expert stage weights differ"
        );
        ensure!(
            rows > 0 && rows <= self.kernel.info().capacity_rows,
            "invalid shared FFN rows"
        );
        let output = self
            .shared
            .as_ref()
            .context("shared FFN requires coordinator output")?
            .buffer;
        let launched = unsafe { shared.enqueue(self.hidden.buffer, output, rows, self.stream()) };
        let drained = self.synchronize();
        launched.and(drained)
    }

    unsafe fn route_draft(
        &mut self,
        router: &mut dspark::DsparkRouter<'_, '_>,
        rows: u32,
    ) -> Result<()> {
        ensure!(
            router.matches(self._weights),
            "router and expert stage weights differ"
        );
        ensure!(
            rows > 0 && rows <= self.kernel.info().capacity_rows,
            "invalid router rows"
        );
        let launched = unsafe { router.enqueue(self.inputs(), rows as usize, self.stream()) };
        let drained = self.synchronize();
        launched.and(drained)
    }
}
