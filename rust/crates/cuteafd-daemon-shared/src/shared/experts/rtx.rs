//! Shared whole-layer and TP2 RTX routed experts. For TP2 shards, each GPU runs half of every resident expert (split on
//! the intermediate dimension) on its own bitwise-identical copy of the FFN
//! input and routes, and the halves meet in the head split's existing FFN
//! exchange ([`Combine::FusedAllReduce`]) or, for layer-range engines (V4.1),
//! on the owner ([`Combine::OwnerReduce`]).
//!
//! - [`RtxShard`], [`RtxExpertLayer`]: one rank's half of a set of routed
//!   layers and what it computes (no shared add, no inter-rank reduce).
//! - [`native::NativeTp2`]: the native FP8-K32 `rtx_tp2` kernels over any
//!   [`cuteafd_core::ExpertGeometry`] (V4.1, V4 Flash, V4 Pro), moved from
//!   V4.1's `RankWeights`/`RankWave`.
//! - [`exl3::Exl3Tp2`]: EXL3 `rtx-tp2` packages, raw FP32 partials.
//! - [`combine::Combine`]: how the two halves meet; [`combine::FusedCombine`]
//!   runs the fused all-reduce's two kernels.
//! - [`routes::RouteIdentity`]: replicated routers are checked byte-for-byte
//!   at startup, with the broadcast fallback.
use anyhow::Result;
use std::ffi::c_void;

pub mod combine;
/// Coordinator dense operands (class 2 and staged class 3) as push-group ranks.
pub mod dense;
pub mod draft;
pub mod exl3;
pub mod fp8moe;
pub mod landed;
pub mod native;
pub mod pair;
pub mod owner_tp2;
pub mod push;
pub mod qwen4_moe;
pub mod routes;
pub mod whole;

pub use combine::{Combine, ExchangeDtype, FusedCombine, SharedHalf};
pub use landed::Tp2Weights;
pub use routes::{RouteCheck, RouteIdentity, RouteSource};

/// Which part of each routed expert a resident layer set holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtxShard {
    /// Complete experts on one GPU, independent of the attention ownership.
    Whole,
    /// Half the intermediate dimension of every expert; rank 0 holds the
    /// first half of the gate/up rows and the matching down-projection columns.
    Tp2 { rank: u8 },
}

/// Kernel selection is part of the caller's arithmetic contract, not placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtxSelectionPolicy {
    FirstCapacity,
    CanonicalDecode,
    /// [`Self::CanonicalDecode`] over the opt-in FITQ INT8 decode exports (`EXL3_DECODE`, #1057), which replace the
    /// 16-bit decode capacities.
    Int8Decode,
    /// [`Self::CanonicalDecode`] over a FITQ 2.0 slot package's C6 decode exports, which replace the 16-bit ones up
    /// to 80 rows (#1053). Every 16-bit slot decode shares one reduction tile, so the wider ones join the plan.
    C6Decode,
    /// Pin every runtime row count (`1..=max_rows`) to the single admitted
    /// compiled capacity covering `max_rows`, passing active rows strictly as
    /// the runtime launch argument so live wave width never switches kernels
    /// or reduction geometry.
    FixedCapacity,
}

impl RtxSelectionPolicy {
    pub(super) fn execution_index(
        self,
        rows: usize,
        required: usize,
        capacities: impl Iterator<Item = usize>,
        canonical: impl FnOnce() -> Result<usize>,
    ) -> Result<usize> {
        anyhow::ensure!(
            rows > 0 && required >= rows,
            "invalid expert selection rows"
        );
        match self {
            Self::FirstCapacity => capacities
                .enumerate()
                .find(|&(_, capacity)| capacity >= required)
                .map(|(index, _)| index)
                .ok_or_else(|| anyhow::anyhow!("no expert execution for admitted rows")),
            Self::CanonicalDecode | Self::Int8Decode | Self::C6Decode => canonical(),
            Self::FixedCapacity => capacities
                .enumerate()
                .last()
                .filter(|&(_, capacity)| capacity >= required)
                .map(|(index, _)| index)
                .ok_or_else(|| anyhow::anyhow!("no fixed expert execution for admitted rows")),
        }
    }
}

/// Shape of a rank partial; dtype alone cannot distinguish token and route sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialLayout {
    Tokens,
    Routes { topk: usize },
}

/// Element type of a rank's routed partial as its kernels publish it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialDtype {
    /// FP32 token sums or route planes, as identified by PartialLayout.
    F32,
    /// BF16 `[rows, hidden]` (FP8 MoE packages today).
    Bf16,
}

/// One rank's expert input: FP8-K32 wire rows (native, EXL3) or BF16 hidden
/// rows (FP8 MoE, W4A4), already on this rank's device.
#[derive(Debug, Clone, Copy)]
pub enum ExpertInput {
    /// `rows * (hidden + hidden / 32)` bytes: FP8 values then UE8M0 K32 scales.
    Fp8K32(*mut c_void),
    Bf16(*mut c_void),
}

/// Routes for `rows` rows: `[rows, topk]` U32 expert ids and FP32 weights,
/// on the executing rank's device.
#[derive(Debug, Clone, Copy)]
pub struct Routes {
    pub ids: *mut c_void,
    pub weights: *mut c_void,
}

/// Resident slot of an absolute backbone ID; gaps are never resident layers.
pub(super) fn resident_index(layers: &[usize], layer: usize) -> Result<usize> {
    layers.binary_search(&layer).map_err(|_| anyhow::anyhow!("TP2 layer {layer} not resident in {layers:?}"))
}

/// One rank's routed half of an exact ordered set of backbone layers.
pub trait RtxExpertLayer {
    fn allocation_receipts(&self, _inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        _name: &str) -> Result<()> {
        anyhow::bail!("expert backend has no passive owner inventory")
    }
    fn shard(&self) -> RtxShard;
    /// Element type of [`Self::output`].
    fn partial(&self) -> PartialDtype;
    /// Input and output dtypes are independent (e.g. FP8 wire input with BF16 or FP32 output).
    fn uses_fp8_input(&self) -> bool;
    fn partial_layout(&self, _rows: usize) -> Result<PartialLayout> {
        Ok(PartialLayout::Tokens)
    }
    /// Strictly increasing absolute backbone layer IDs this rank holds.
    fn layers(&self) -> &[usize];
    /// One layer for each set of programs this rank binds, the first of all layers first. Startup runs each of them
    /// once, so that no program is launched for the first time while a peer waits.
    fn prime_layers(&self) -> Vec<usize> {
        self.layers().first().copied().into_iter().collect()
    }
    /// Steps of up to `rows` rows that between them launch every program this rank binds for one layer. One full step
    /// serves a backend of one program, and one whose [`Self::prime`] launches them all.
    fn prime_steps(&self, rows: usize) -> Vec<(cuteafd_ffi::expert_usage::UsagePhase, usize)> {
        vec![(cuteafd_ffi::expert_usage::UsagePhase::Prefill, rows)]
    }
    /// Steps of up to `rows` rows that between them launch every program this rank binds and may run for `layer`.
    /// Defaults to [`Self::prime_steps`]; multi-package backends override this when a package's representative layer
    /// omits programs that cannot launch on it (for example FITQ WS A8 prefill on an all-partial-residency package).
    fn prime_steps_for_layer(&self, _layer: usize, rows: usize) -> Vec<(cuteafd_ffi::expert_usage::UsagePhase, usize)> {
        self.prime_steps(rows)
    }
    /// The device this rank executes on.
    fn device(&self) -> i32;
    /// Exact device bytes of the execution workspace (scratch and the routed
    /// output) for up to `rows` rows; feeds `ExpertCost`.
    fn workspace_bytes(&self) -> usize;
    /// Maximum rows per invariant decode launch; larger decode batches are chunked by callers.
    fn decode_chunk_rows(&self) -> usize {
        usize::MAX
    }
    /// Route grouping of the selected live-row package; zero queries the compiled maximum.
    fn group_rows(&self, _rows: usize) -> Result<usize> {
        anyhow::bail!("expert backend does not publish installed grouping metadata")
    }
    /// One expert's installed FP8-family weight and scale read extent, excluding scratch.
    fn weight_read_bytes(&self) -> Result<usize> {
        anyhow::bail!("expert backend does not publish installed read-byte metadata")
    }
    /// This rank's routed partial of [`Self::partial`] and [`Self::partial_layout`],
    /// valid after the last [`Self::enqueue`] completes on its stream and
    /// until the next one.
    fn output(&self) -> *mut c_void;
    /// Rows of its input and routes that [`Self::prime`] reads, whatever a step's rows. A backend with a `prime` of its
    /// own names them here, and [`prime_programs`] refuses operands of fewer rows.
    fn prime_rows(&self) -> usize { 0 }
    /// Initialize first-use kernels before queuing any peer waits. Native and
    /// EXL3 callers already prewarm their step packages; FP8 primes capacities.
    ///
    /// # Safety
    /// The input/routes contain the backend's maximum initialized row count on
    /// this rank; the startup stream has no pending peer waits and is drained.
    unsafe fn prime(
        &mut self,
        _input: ExpertInput,
        _routes: Routes,
        _stream: *mut c_void,
    ) -> Result<()> {
        Ok(())
    }
    /// This rank's routed sum for `rows` rows of `layer` into [`Self::output`]:
    /// no shared add, no inter-rank reduce, no finish or copy.
    ///
    /// # Safety
    /// `input` and `routes` hold `rows` complete rows on this rank's device,
    /// ordered before `stream` (which belongs to this rank's device) and
    /// unchanged until it drains; the previous use of the output is complete.
    /// On any error, `abort` publishes every associated peer exchange's abort
    /// words before returning (or terminates if publication fails). It must not
    /// wait on a compute stream. The caller then drains all consumers before
    /// releasing storage; a failed drain must terminate, not release owners.
    /// An independent qualification stream with no peer waits may use a no-op.
    unsafe fn enqueue(
        &mut self,
        layer: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()>;
    /// Phase-aware enqueue for families with separate decode and prefill programs.
    /// The caller observes the same device-buffer and stream lifetime contract as
    /// `enqueue`; verify and ordinary decode both use the decode program.
    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_phase(&mut self, _phase: cuteafd_ffi::expert_usage::UsagePhase, layer: usize,
        rows: usize, input: ExpertInput, routes: Routes, stream: *mut c_void,
        abort: &mut dyn FnMut()) -> Result<()> {
        // SAFETY: all requirements of enqueue are inherited by this method.
        unsafe { self.enqueue(layer, rows, input, routes, stream, abort) }
    }

    /// Fixed FITQ 2.0 device buffers for `#1520` Step 3 online step-boundary expert swapping.
    fn fitq2_swap_target(
        &self,
        _layer: usize,
    ) -> Result<Option<crate::shared::experts::cache::Fitq2LayerDeviceTarget>> {
        Ok(None)
    }

}

/// Launches every program `experts` binds for steps of up to `rows` rows: the
/// [`RtxExpertLayer::prime_steps_for_layer`] of one layer of each set of programs
/// ([`RtxExpertLayer::prime_layers`]). CUDA may load a program at its first launch, which must not
/// happen inside a graph capture or while the other GPU waits.
///
/// `rows` are the most the backend is admitted for: with fewer, its wider programs stay unlaunched, or it is an error where
/// the backend's own `prime` would read past the operands.
///
/// # Safety
/// `input` and `routes` hold `rows` initialized rows on the backend's device. No peer wait is queued on `stream`, which the
/// caller drains before it changes them.
pub unsafe fn prime_programs(experts: &mut dyn RtxExpertLayer, input: ExpertInput, routes: Routes, rows: usize,
    stream: *mut c_void) -> Result<()> {
    anyhow::ensure!(experts.prime_rows() <= rows, "the routed experts' warm-up reads {} rows, and its operands hold {rows}",
        experts.prime_rows());
    // SAFETY: forwarded caller obligations, and `prime` reads no row past `rows`; without a peer wait a failed launch has
    // nothing to abort.
    unsafe {
        experts.prime(input, routes, stream)?;
        for layer in experts.prime_layers() {
            for (phase, rows) in experts.prime_steps_for_layer(layer, rows) {
                experts.enqueue_phase(phase, layer, rows, input, routes, stream, &mut || {})?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    /// A backend whose `prime` reads more rows than the operands hold is refused before it launches anything.
    #[test]
    fn a_warm_up_never_reads_past_its_operands() {
        struct Lane(Vec<usize>);
        impl RtxExpertLayer for Lane {
            fn shard(&self) -> RtxShard { RtxShard::Whole }
            fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
            fn uses_fp8_input(&self) -> bool { false }
            fn layers(&self) -> &[usize] { &[3] }
            fn device(&self) -> i32 { 0 }
            fn workspace_bytes(&self) -> usize { 0 }
            fn output(&self) -> *mut c_void { std::ptr::null_mut() }
            fn prime_rows(&self) -> usize { 128 }
            unsafe fn prime(&mut self, _: ExpertInput, _: Routes, _: *mut c_void) -> Result<()> { self.0.push(128); Ok(()) }
            unsafe fn enqueue(&mut self, _: usize, rows: usize, _: ExpertInput, _: Routes, _: *mut c_void,
                _: &mut dyn FnMut()) -> Result<()> { self.0.push(rows); Ok(()) }
        }
        let null = std::ptr::null_mut();
        for (rows, ran) in [(64, vec![]), (127, vec![]), (128, vec![128, 128]), (4096, vec![128, 4096])] {
            let mut lane = Lane(Vec::new());
            // SAFETY: the lane reads none of its operands.
            let primed = unsafe { prime_programs(&mut lane, ExpertInput::Bf16(null), Routes { ids: null, weights: null }, rows, null) };
            assert_eq!((primed.is_ok(), lane.0), (!ran.is_empty(), ran), "{rows} rows");
        }
    }

    #[test]
    fn prime_programs_uses_layer_specific_steps() -> Result<()> {
        use cuteafd_ffi::expert_usage::UsagePhase;
        struct MultiPackage(Vec<(usize, UsagePhase, usize)>);
        impl RtxExpertLayer for MultiPackage {
            fn shard(&self) -> RtxShard { RtxShard::Whole }
            fn partial(&self) -> PartialDtype { PartialDtype::F32 }
            fn uses_fp8_input(&self) -> bool { true }
            fn layers(&self) -> &[usize] { &[4, 64] }
            fn prime_layers(&self) -> Vec<usize> { vec![4, 64] }
            fn prime_steps(&self, rows: usize) -> Vec<(UsagePhase, usize)> {
                vec![(UsagePhase::Decode, 1), (UsagePhase::Decode, 64.min(rows)), (UsagePhase::Prefill, rows)]
            }
            fn prime_steps_for_layer(&self, layer: usize, rows: usize) -> Vec<(UsagePhase, usize)> {
                if layer == 64 {
                    vec![(UsagePhase::Decode, 1), (UsagePhase::Decode, 64.min(rows))]
                } else {
                    self.prime_steps(rows)
                }
            }
            fn device(&self) -> i32 { 0 }
            fn workspace_bytes(&self) -> usize { 0 }
            fn output(&self) -> *mut c_void { std::ptr::null_mut() }
            unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes, _: *mut c_void,
                _: &mut dyn FnMut()) -> Result<()> { unreachable!() }
            unsafe fn enqueue_phase(&mut self, phase: UsagePhase, layer: usize, rows: usize, _: ExpertInput,
                _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
                self.0.push((layer, phase, rows));
                Ok(())
            }
        }
        let null = std::ptr::null_mut();
        let mut lane = MultiPackage(Vec::new());
        // SAFETY: test mock reads none of its operands.
        unsafe { prime_programs(&mut lane, ExpertInput::Fp8K32(null), Routes { ids: null, weights: null }, 256, null)?; }
        assert_eq!(
            lane.0,
            vec![
                (4, UsagePhase::Decode, 1),
                (4, UsagePhase::Decode, 64),
                (4, UsagePhase::Prefill, 256),
                (64, UsagePhase::Decode, 1),
                (64, UsagePhase::Decode, 64),
            ]
        );
        Ok(())
    }

    #[test]
    fn sparse_inventory_maps_absolute_ids_without_filling_gaps() -> Result<()> {
        let ids = [2, 5, 9];
        for (index, layer) in ids.into_iter().enumerate() {
            assert_eq!(resident_index(&ids, layer)?, index);
        }
        for missing in [0, 1, 3, 4, 6, 8, 10] {
            assert!(resident_index(&ids, missing).is_err());
        }
        assert!(resident_index(&[], 0).is_err());
        Ok(())
    }

    #[test]
    fn nearest_capacity_never_consults_canonical_reduction() -> Result<()> {
        for rows in 1..=256 {
            let capacities = [1, 16, 80, 256];
            let index = RtxSelectionPolicy::FirstCapacity.execution_index(
                rows,
                rows,
                capacities.into_iter(),
                || panic!("nearest consulted canonical"),
            )?;
            assert_eq!(
                index,
                capacities
                    .iter()
                    .position(|&capacity| capacity >= rows)
                    .unwrap()
            );
        }
        assert!(RtxSelectionPolicy::FirstCapacity
            .execution_index(0, 0, [1].into_iter(), || Ok(0))
            .is_err());
        assert!(RtxSelectionPolicy::FirstCapacity
            .execution_index(81, 81, [1, 16, 80].into_iter(), || Ok(0))
            .is_err());
        Ok(())
    }

    #[test]
    fn canonical_selection_remains_distinct_from_nearest_capacity() -> Result<()> {
        let variants = [(1, 64), (16, 192), (80, 64), (256, 192)];
        let plan = crate::shared::experts::ExpertReductionPlan::new(&variants, 80)?;
        for rows in 1..=256 {
            let expected = plan.execution_index(rows, rows, variants.iter().map(|v| v.0))?;
            assert_eq!(
                RtxSelectionPolicy::CanonicalDecode.execution_index(
                    rows,
                    rows,
                    variants.iter().map(|v| v.0),
                    || Ok(expected)
                )?,
                expected
            );
        }
        assert_eq!(
            RtxSelectionPolicy::FirstCapacity.execution_index(
                16,
                16,
                variants.iter().map(|v| v.0),
                || Ok(2)
            )?,
            1
        );
        assert_eq!(
            RtxSelectionPolicy::CanonicalDecode.execution_index(
                16,
                16,
                variants.iter().map(|v| v.0),
                || plan.execution_index(16, 16, variants.iter().map(|v| v.0))
            )?,
            2
        );
        Ok(())
    }
}
