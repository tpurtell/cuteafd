//! Resident Qwen4 MoE W8A8 ranks behind the shared RTX expert interface.
use super::native::RankCompletion;
use super::{ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard};
use crate::shared::experts::qwen4_moe::{ExpertSlot, ResidentExperts};
use crate::shared::memory::{device::Event, receipts::Inventory};
use anyhow::{bail, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use std::ffi::c_void;

/// One coordinator rank's resident layers on one serialized stream. The shared router
/// publishes F32 selected weights; the slot narrows them to the checkpoint's BF16
/// selected weights. Completion is the first field: it drains before the slot,
/// programs or weights retire.
pub(crate) struct Qwen4MoeRank<'a, 'p> {
    completion: RankCompletion<Event<'a>>,
    shard: RtxShard,
    layers: Vec<usize>,
    slot: ExpertSlot<'a>,
    /// The slot's own rank-combined result plane.
    output: CuteafdDeviceBuffer,
    resident: ResidentExperts<'a, 'p>,
}

impl<'a, 'p> Qwen4MoeRank<'a, 'p> {
    pub(crate) fn new(resident: ResidentExperts<'a, 'p>) -> Result<Self> {
        let shard = match resident.rank() {
            (1, 0) => RtxShard::Whole,
            (2, rank @ 0..=1) => RtxShard::Tp2 { rank: rank as u8 },
            (world, rank) => bail!("Qwen4 MoE rank {rank} of {world} is not a coordinator shard"),
        };
        let completion = RankCompletion::new(Event::new(resident.device())?);
        let slot = ExpertSlot::allocate(&[&resident], true)?;
        let output = slot.output()?;
        Ok(Self { completion, shard, layers: resident.layers(), slot, output, resident })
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
    fn device(&self) -> i32 { self.resident.device().id }
    fn workspace_bytes(&self) -> usize { self.slot.workspace_bytes() }
    fn output(&self) -> *mut c_void { self.output.ptr }

    unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
        let base = self.output;
        let view = |ptr: *mut c_void, row_bytes: usize| -> Result<CuteafdDeviceBuffer> {
            Ok(CuteafdDeviceBuffer { ptr, bytes: rows.checked_mul(row_bytes)
                .context("Qwen4 MoE rank row extent overflow")?, ..base })
        };
        let result = (|| match input {
            // SAFETY: the trait's retained rank-local operand contract; the slot checks
            // every extent against its admitted capacity before queuing.
            ExpertInput::Bf16(x) => unsafe {
                self.slot.launch_f32_routes(&self.resident, layer, rows, view(x, geometry.row_bytes() as usize)?,
                    view(routes.ids, geometry.topk as usize * size_of::<i32>())?, view(routes.weights, geometry.topk as usize * size_of::<f32>())?, stream)
            }.map(|_| ()),
            ExpertInput::Fp8K32(_) => Err(anyhow::anyhow!("Qwen4 MoE experts take BF16 hidden rows")),
        })();
        self.completion.finish(result, stream, abort)
    }
}
