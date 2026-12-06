//! Whole and TP2 Kimi PMUL1x ranks publish FP32 latent token sums.
use super::{
    ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard, native::RankCompletion,
    resident_index,
};
use crate::shared::{
    experts::pmul1x::{Arena, weights::PmulWeights},
    memory::{
        Tag,
        device::{Allocation, Device, Event},
        receipts::Inventory,
    },
};
use anyhow::{Context, Result, bail, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, KimiExpertInput,
    expert_usage::UsagePhase,
    pmul1x::{Role, Schedule},
    programs::Programs,
};
use std::{ffi::c_void, rc::Rc};

const TOPK: usize = 16;
const OUTPUT_ROW: usize = 3584 * size_of::<f32>();

/// Select once by submission phase. A live decode/verify tail uses the same
/// program as a full chunk. Offsets index the original contiguous row planes.
fn chunks(
    phase: UsagePhase,
    rows: usize,
    decode_rows: usize,
    prefill_rows: usize,
) -> Result<impl Iterator<Item = std::ops::Range<usize>>> {
    let (capacity, step) = match phase {
        UsagePhase::Decode => (decode_rows, Schedule::Decode.max_rows()),
        UsagePhase::Prefill => (prefill_rows, Schedule::Prefill.max_rows()),
    };
    ensure!(
        rows > 0 && rows <= capacity,
        "Kimi PMUL1x live rows exceed the {phase:?} owner"
    );
    Ok((0..rows)
        .step_by(step)
        .map(move |start| start..rows.min(start + step)))
}

pub(crate) struct PmulRank<'a> {
    // Drain the producing stream before releasing its operands and workspaces.
    completion: RankCompletion<Event<'a>>,
    device: Device<'a>,
    shard: RtxShard,
    layers: Vec<usize>,
    weights: Vec<Rc<PmulWeights<'a>>>,
    decode: Arena<'a>,
    prefill: Arena<'a>,
    decode_rows: usize,
    unit_rows: usize,
    output: Allocation<'a>,
    workspace_bytes: usize,
}

impl<'a> PmulRank<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        weights: &[Rc<PmulWeights<'a>>],
        world: usize,
        rank: usize,
        decode_rows: usize,
        unit_rows: usize,
        budget: usize,
    ) -> Result<Self> {
        ensure!(
            !weights.is_empty() && (1..=2).contains(&world) && rank < world,
            "Kimi PMUL1x needs a resident whole or TP2 rank"
        );
        ensure!(
            (1..=128).contains(&decode_rows) && (1..=4096).contains(&unit_rows),
            "Kimi PMUL1x coordinator row admission exceeds the native schedules"
        );
        let layers = weights.iter().map(|w| w.layer()).collect::<Vec<_>>();
        ensure!(
            layers.windows(2).all(|pair| pair[0] < pair[1]),
            "Kimi PMUL1x resident layers are unordered"
        );
        let seal = programs.pmul1x_role(Role::Rtx)?.seal();
        ensure!(
            weights.iter().all(|w| w.device() == device.id
                && w.role() == Role::Rtx
                && w.world() == world
                && w.rank() == rank
                && w.program_seal() == seal),
            "Kimi PMUL1x rank differs from its device, placement or program seal"
        );
        let unit_limit = weights
            .iter()
            .map(|w| w.unit_limit())
            .max()
            .context("empty PMUL1x rank")?;
        let buffers = cuteafd_loader::families::kimi_k3::pmul::RtxBuffers::new(
            unit_limit,
            unit_rows,
            decode_rows,
        )?;
        let workspace_bytes = buffers.bytes()?;
        let required = weights
            .iter()
            .try_fold(workspace_bytes, |n, w| n.checked_add(w.resident_bytes()))
            .context("PMUL1x rank total overflow")?;
        ensure!(
            required <= budget,
            "Kimi PMUL1x rank needs {required} bytes, admitted {budget}"
        );
        let decode = Arena::new(device, programs, Role::Rtx, Schedule::Decode, unit_limit)?;
        let prefill = Arena::new(device, programs, Role::Rtx, Schedule::Prefill, unit_limit)?;
        let output = Allocation::new(
            device,
            buffers.output,
            Tag::workspace("experts/rtx-kimi-pmul1x-f32-output"),
        )?;
        let completion = RankCompletion::new(Event::new(device)?);
        let shard = if world == 1 {
            RtxShard::Whole
        } else {
            RtxShard::Tp2 { rank: rank as u8 }
        };
        Ok(Self {
            completion,
            device,
            shard,
            layers,
            weights: weights.to_vec(),
            decode,
            prefill,
            decode_rows,
            unit_rows,
            output,
            workspace_bytes,
        })
    }
}

impl RtxExpertLayer for PmulRank<'_> {
    fn allocation_receipts(&self, inventory: &mut Inventory<'_>, name: &str) -> Result<()> {
        for weight in &self.weights {
            weight.allocation_receipts(inventory, &format!("{name}.weight.{}", weight.layer()))?;
        }
        self.decode
            .allocation_receipts(inventory, &format!("{name}.decode"))?;
        self.prefill
            .allocation_receipts(inventory, &format!("{name}.prefill"))?;
        self.output.inventory(inventory, &format!("{name}.output"))
    }
    fn shard(&self) -> RtxShard {
        self.shard
    }
    fn partial(&self) -> PartialDtype {
        PartialDtype::F32
    }
    fn uses_fp8_input(&self) -> bool {
        true
    }
    fn layers(&self) -> &[usize] {
        &self.layers
    }
    fn device(&self) -> i32 {
        self.device.id
    }
    fn output(&self) -> *mut c_void {
        self.output.buffer.ptr
    }
    fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    unsafe fn enqueue(
        &mut self,
        _layer: usize,
        _rows: usize,
        _input: ExpertInput,
        _routes: Routes,
        _stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        abort();
        bail!("Kimi PMUL1x needs the scheduled prefill or decode owner")
    }
    unsafe fn enqueue_phase(
        &mut self,
        phase: UsagePhase,
        layer: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        let work = self.device.run(|| {
            let arena = match phase {
                UsagePhase::Decode => &self.decode,
                UsagePhase::Prefill => &self.prefill,
            };
            let chunks = chunks(phase, rows, self.decode_rows, self.unit_rows)?;
            let weight = &self.weights[resident_index(&self.layers, layer)?];
            let ExpertInput::Fp8K32(wire) = input else {
                bail!("Kimi PMUL1x requires latent FP8 K32 input")
            };
            let buffer = |ptr: *mut c_void, stride: usize| -> Result<Buffer> {
                ensure!(!ptr.is_null(), "null Kimi PMUL1x rank operand");
                Ok(Buffer {
                    ptr,
                    bytes: rows * stride,
                    device_id: self.device.id,
                    flags: 0,
                })
            };
            let input = buffer(wire, KimiExpertInput::ROW_BYTES)?;
            let ids = buffer(routes.ids, TOPK * 4)?;
            let gates = buffer(routes.weights, TOPK * 4)?;
            for range in chunks {
                let (first, n) = (range.start, range.len());
                let view =
                    |buf, stride| crate::shared::prefix::view(buf, first * stride, n * stride);
                // SAFETY: all inputs were published to this rank's stream; each
                // contiguous chunk writes a disjoint range of the retained output.
                unsafe {
                    arena.launch(
                        weight,
                        n,
                        view(ids, TOPK * 4)?,
                        view(input, KimiExpertInput::ROW_BYTES)?,
                        view(gates, TOPK * 4)?,
                        view(self.output.buffer, OUTPUT_ROW)?,
                        stream,
                    )?;
                }
            }
            Ok(())
        });
        self.completion.finish(work, stream, abort)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_chunks_cover_only_live_routed_rows_in_order() -> Result<()> {
        for rows in [1, 7, 8, 15, 16, 63, 64, 65, 127, 128] {
            let decode = chunks(UsagePhase::Decode, rows, 128, 4096)?.collect::<Vec<_>>();
            assert_eq!(decode.len(), rows.div_ceil(64));
            assert!(decode.iter().all(|range| range.len() <= 64));
            assert_eq!(
                decode.into_iter().flatten().collect::<Vec<_>>(),
                (0..rows).collect::<Vec<_>>()
            );
            assert_eq!(
                chunks(UsagePhase::Prefill, rows, 128, 4096)?.collect::<Vec<_>>(),
                [0..rows]
            );
        }
        for rows in [0, 129] {
            assert!(chunks(UsagePhase::Decode, rows, 128, 4096).is_err());
        }
        assert!(chunks(UsagePhase::Prefill, 65, 128, 64).is_err());
        Ok(())
    }
}
