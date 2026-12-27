//! Resident Qwen4 MoE W8A8 ranks behind the shared RTX expert interface.
use super::native::RankCompletion;
use super::{ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard};
use crate::shared::experts::qwen4_moe::{ExpertSlot, ResidentExperts};
use crate::shared::memory::{device::Event, receipts::Inventory};
use anyhow::{bail, Context, Result};
use cuteafd_ffi::{expert_usage::UsagePhase, CuteafdDeviceBuffer};
use std::ffi::c_void;

/// One coordinator rank's resident layers on one serialized stream. The shared router
/// publishes F32 selected weights; the slot narrows them to the checkpoint's BF16
/// selected weights. Decode-phase launches (decode and verify) run the narrowest bound
/// program, prefill and phase-less launches the slot's widest: selection is static per
/// phase, never by live row count. Completion is the first field: it drains before the
/// slot, programs or weights retire.
pub struct Qwen4MoeRank<'a, 'p> {
    completion: RankCompletion<Event<'a>>,
    shard: RtxShard,
    layers: Vec<usize>,
    slot: ExpertSlot<'a>,
    /// Capacity of the program decode-phase launches run.
    decode: usize,
    /// The slot's own rank-combined result plane.
    output: CuteafdDeviceBuffer,
    resident: ResidentExperts<'a, 'p>,
}

impl<'a, 'p> Qwen4MoeRank<'a, 'p> {
    pub fn new(resident: ResidentExperts<'a, 'p>) -> Result<Self> {
        let shard = match resident.rank() {
            (1, 0) => RtxShard::Whole,
            (2, rank @ 0..=1) => RtxShard::Tp2 { rank: rank as u8 },
            (world, rank) => bail!("Qwen4 MoE rank {rank} of {world} is not a coordinator shard"),
        };
        let completion = RankCompletion::new(Event::new(resident.device())?);
        let slot = ExpertSlot::allocate(&[&resident], true)?;
        let output = slot.output()?;
        let decode = resident.narrowest_capacity();
        Ok(Self { completion, shard, layers: resident.layers(), slot, decode, output, resident })
    }

    /// # Safety
    /// As [`RtxExpertLayer::enqueue`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn submit(&mut self, program: usize, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        let geometry = self.resident.geometry();
        let base = self.output;
        let view = |ptr: *mut c_void, row_bytes: usize| -> Result<CuteafdDeviceBuffer> {
            Ok(CuteafdDeviceBuffer { ptr, bytes: rows.checked_mul(row_bytes)
                .context("Qwen4 MoE rank row extent overflow")?, ..base })
        };
        let result = (|| match input {
            // SAFETY: the trait's retained rank-local operand contract; the slot checks
            // every extent against the selected program's capacity before queuing.
            ExpertInput::Bf16(x) => unsafe {
                self.slot.launch_f32_routes(&self.resident, program, layer, rows, view(x, geometry.row_bytes() as usize)?,
                    view(routes.ids, geometry.topk as usize * size_of::<i32>())?, view(routes.weights, geometry.topk as usize * size_of::<f32>())?, stream)
            }.map(|_| ()),
            ExpertInput::Fp8K32(_) => Err(anyhow::anyhow!("Qwen4 MoE experts take BF16 hidden rows")),
        })();
        self.completion.finish(result, stream, abort)
    }
}

impl RtxExpertLayer for Qwen4MoeRank<'_, '_> {
    fn allocation_receipts(&self, inventory: &mut Inventory<'_>, name: &str) -> Result<()> {
        self.resident.inventory(inventory)?;
        self.slot.inventory(inventory, name)
    }
    fn shard(&self) -> RtxShard { self.shard }
    fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
    fn uses_fp8_input(&self) -> bool { false }
    fn layers(&self) -> &[usize] { &self.layers }
    fn prime_steps(&self, rows: usize) -> Vec<(UsagePhase, usize)> {
        let prefill = (UsagePhase::Prefill, rows);
        if self.decode == self.slot.capacity() { return vec![prefill]; }
        vec![(UsagePhase::Decode, self.decode.min(rows)), prefill]
    }
    fn device(&self) -> i32 { self.resident.device().id }
    fn workspace_bytes(&self) -> usize { self.slot.workspace_bytes() }
    fn output(&self) -> *mut c_void { self.output.ptr }

    unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        // SAFETY: forwarded caller obligations.
        unsafe { self.submit(self.slot.capacity(), layer, rows, input, routes, stream, abort) }
    }

    unsafe fn enqueue_phase(&mut self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput,
        routes: Routes, stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        let program = match phase {
            UsagePhase::Decode => self.decode,
            UsagePhase::Prefill => self.slot.capacity(),
        };
        // SAFETY: forwarded caller obligations.
        unsafe { self.submit(program, layer, rows, input, routes, stream, abort) }
    }
}
