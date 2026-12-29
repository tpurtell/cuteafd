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
/// FITQ slot weights bind the EXL3 execution lanes, with a separate rank loader.
pub fn routed_format(catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> ExpertFormat {
    if catalog.fitq2().is_some() { ExpertFormat::Exl3 } else { ExpertFormat::of(catalog) }
}

pub fn routed_package(root: &std::path::Path, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    cards: usize) -> Result<Option<std::path::PathBuf>> {
    routed_format(catalog).is_exl3().then(|| exl3_package(root, catalog, cards)).transpose()
}

/// The package running this checkpoint's target experts on `cards` RTX, installed under
/// `root` (`NativeLibrary::artifact_root`).
pub fn exl3_package(root: &std::path::Path, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    cards: usize) -> Result<std::path::PathBuf> {
    if let Some(slots) = catalog.fitq2() {
        let package = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", slots.routed_programs()?.class.menu());
        return Ok(exl3::aot_package_layout(root, &package, rtx_layout(cards)?));
    }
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

use cuteafd_loader_placement::plan::fitq_decode::{Decode, RoutedPrograms};

pub fn launch_decode(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog)
    -> Result<Decode> {
    cuteafd_loader_deepseek::placement::families::deepseek_v41::launch_decode(catalog, args.fitq_decode, args.resolved_decode_rows(), args.peers.len())
}

pub fn routed_programs(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog)
    -> Result<RoutedPrograms> {
    Ok(RoutedPrograms { prefill: routed_prefill(args, catalog)?, decode: launch_decode(args, catalog)?.routed, c6_decode: false })
}

fn selection(programs: RoutedPrograms) -> crate::shared::experts::rtx::RtxSelectionPolicy {
    use crate::shared::experts::rtx::RtxSelectionPolicy;
    if programs.decode.routed() { RtxSelectionPolicy::Int8Decode } else { RtxSelectionPolicy::CanonicalDecode }
}

/// What the routed target experts prefill with under this launch's `EXL3_PREFILL`, on the RTX cards and on the
/// Sparks alike (#898): the installed RTX package decides. Experts that are not EXL3 have no int8 programs, and
/// the drafter always runs exact, whatever this says.
pub fn routed_prefill(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog)
    -> Result<cuteafd_loader_placement::plan::fitq_prefill::Policy> {
    routed_prefill_for(args, catalog, args.fitq_prefill)
}

/// `request` as the decode lanes and the Sparks of this launch leave it: what the lanes and the plan are priced with.
pub fn launch_prefill(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    request: cuteafd_loader_placement::plan::fitq_prefill::Request) -> Result<cuteafd_loader_placement::plan::fitq_prefill::Request> {
    cuteafd_loader_deepseek::placement::families::deepseek_v41::launch_prefill(catalog, request, args.resolved_decode_rows(), args.peers.len())
        .with_context(|| catalog.model_name())
}

fn routed_prefill_for(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    request: cuteafd_loader_placement::plan::fitq_prefill::Request) -> Result<cuteafd_loader_placement::plan::fitq_prefill::Policy> {
    let request = launch_prefill(args, catalog, request)?.routed();
    if catalog.fitq2().is_some() {
        return Ok(request.v41_fitq2_routed());
    }
    if catalog.exl3().is_none() { return catalog.routed_prefill(request, false); }
    cuteafd_loader_placement::placement::rtx_onboard::exl3_routed_prefill(catalog, Some(&args.native_lib),
        args.rtx_gpus as usize, request)
}

pub fn publish_programs(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog)
    -> Result<RoutedPrograms> {
    let decode = launch_decode(args, catalog)?;
    publish_decode(decode, catalog.fitq2().is_some());
    Ok(RoutedPrograms { prefill: publish_routed_prefill(args, catalog)?, decode: decode.routed, c6_decode: false })
}

fn publish_decode(decode: Decode, fitq2: bool) {
    if fitq2 {
        let default = cuteafd_loader_placement::plan::fitq_decode::Request::AUTO.v41_fitq2();
        tracing::info!(%decode, "V4.1 FITQ decode");
        cuteafd_bench::context::set_resolved_with_default("exl3-decode", &decode.to_string(), &default.to_string());
    } else if decode.int8() {
        tracing::info!(%decode, "V4.1 MUL1 routed decode");
        cuteafd_bench::context::set_resolved_with_default("exl3-decode", &decode.to_string(), "exact");
    }
}

#[test]
fn reports_fitq_decode_even_when_exact() {
    use cuteafd_loader_placement::plan::fitq_decode::Request;
    for (request, shown) in [("auto", "int8"), ("exact", "exact"), ("rtx:auto", "core:exact,rtx:int8")] {
        let decode = request.parse::<Request>().unwrap().v41_fitq2();
        let (_, settings) = cuteafd_bench::context::capture_resolved(|| publish_decode(decode, true));
        assert_eq!(settings.0, [("exl3-decode".into(), shown.into())]);
    }
}

/// [`routed_prefill`] of the launch being served, reported beside its settings with what `auto` would run. Says so when `auto` leaves
/// installed int8 programs unused.
pub fn publish_routed_prefill(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog)
    -> Result<cuteafd_loader_placement::plan::fitq_prefill::Policy> {
    use cuteafd_loader_placement::{placement::rtx_onboard, plan::fitq_prefill::{reported, Policy, Request}};
    let resolved = routed_prefill(args, catalog)?;
    let (value, default) = reported(args.fitq_prefill, |request| {
        let experts = routed_prefill_for(args, catalog, request)?;
        if catalog.fitq2().is_some() {
            Ok(vec![("core", request.fitq_core()), ("rtx", experts)])
        } else {
            Ok(vec![("experts", experts)])
        }
    })?;
    cuteafd_bench::context::set_resolved_with_default("exl3-prefill", &value, &default);
    if catalog.exl3().is_some() {
        let package = rtx_onboard::exl3_rank_package(catalog, Some(&args.native_lib), args.rtx_gpus as usize)?;
        let unused = resolved == Policy::Exact && args.fitq_prefill.routed() == Request::Auto && rtx_onboard::package_ships_a8(&package)?;
        tracing::info!(requested = %args.fitq_prefill, %resolved, package = %package.display(),
            "V4.1 routed expert prefill{}", routed_prefill_note(resolved, unused));
    }
    Ok(resolved)
}

/// What the startup line adds to the resolved prefill. Under int8 it names the parts that still run in 16 bits.
fn routed_prefill_note(resolved: cuteafd_loader_placement::plan::fitq_prefill::Policy, unused: bool) -> &'static str {
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    match (resolved, unused) {
        (Policy::Int8, _) => ": int8 for the routed experts only, the core and the drafter run in 16 bits",
        (Policy::Exact, true) => ": the package has int8 programs, which auto leaves unused on a launch with Sparks or \
            with more than 128 decode rows (EXL3_PREFILL=int8 asks for them)",
        (Policy::Exact, false) => "",
    }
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
