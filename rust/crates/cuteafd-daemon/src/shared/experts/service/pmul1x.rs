//! Source-bound Kimi Spark execution on one admitted decode or prefill owner.
use super::{HostExpertExchange, NativeExpertServiceConfig, routes::RouteStaging};
use crate::shared::{
    experts::{
        execution::{
            timing::{PendingUnits, UnitPace, WorkerTiming},
            waves::{Arrival, Wave, WaveStaging},
        },
        pmul1x::{Arena, weights::PmulWeights},
    },
    memory::{DeviceAllocation, LoadStream, Tag, device::Device},
    prefix::view,
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
    pmul1x::{Role, Schedule},
    programs::Programs,
};
use cuteafd_transport::{
    ExpertProtocolV2DeviceResponseRef, ExpertProtocolV2ResponseRef, ExpertV2Dtype,
    expert::BackboneRequest,
    worker_selection::{InstalledExpertGrouping, WorkerSelection},
};
use std::{collections::VecDeque, rc::Rc};

const GEOMETRY: ExpertGeometry = ExpertGeometry::KIMI_K3;
const TOPK: usize = GEOMETRY.topk as usize;
const INPUT_BYTES: usize = GEOMETRY.hidden as usize * 33 / 32;
const OUTPUT_BYTES: usize = GEOMETRY.hidden as usize * 2;

fn packet_rows(
    extent: OwnerExtent,
    rows: u32,
    input: ExpertV2Dtype,
    output: ExpertV2Dtype,
    partial: bool,
) -> Result<usize> {
    ensure!(
        input == ExpertV2Dtype::Fp8E4m3Ue8m0K32 && output == ExpertV2Dtype::Bf16 && !partial,
        "PMUL1x Spark requires FP8 K32 ingress and compact BF16 token sums"
    );
    ensure!(
        (1..=extent.staging_rows).contains(&rows),
        "PMUL1x request exceeds the admitted unit"
    );
    Ok(rows as usize)
}

pub(super) struct Worker<'w, 'a> {
    // Drain both streams before releasing scratch, routed planes or response views.
    stream: LoadStream<'a>,
    waves: Option<WaveStaging<'a>>,
    staged_plane: Option<DeviceAllocation<'a>>,
    execution: Arena<'a>,
    segments: Option<Arena<'a>>,
    weights: &'w [Rc<PmulWeights<'a>>],
    selected: usize,
    executor_id: u64,
    extent: OwnerExtent,
    routes: RouteStaging<'a>,
    ids: DeviceAllocation<'a>,
    gates: DeviceAllocation<'a>,
    input: DeviceAllocation<'a>,
    output: DeviceAllocation<'a>,
    pending: PendingUnits<'a>,
    timing: Option<WorkerTiming<'a>>,
    timed: VecDeque<bool>,
}

impl<'w, 'a> Worker<'w, 'a> {
    pub(super) fn new(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        weights: &'w [Rc<PmulWeights<'a>>],
        config: &NativeExpertServiceConfig,
        extent: OwnerExtent,
        remaining: usize,
    ) -> Result<Self> {
        ensure!(
            cuteafd_core::expert_geometry() == GEOMETRY,
            "Kimi PMUL1x requires the Kimi expert geometry"
        );
        let device = Device {
            library,
            id: library.cuda_get_device()?,
        };
        let seal = programs.pmul1x_role(Role::Spark)?.seal().to_owned();
        ensure!(
            weights.iter().all(|w| w.role() == Role::Spark
                && w.device() == device.id
                && w.program_seal() == seal),
            "Kimi Spark weights differ from the installed device role"
        );
        let unit_limit = weights
            .iter()
            .map(|w| w.unit_limit())
            .max()
            .context("Kimi Spark has no resident weights")?;
        let budget =
            cuteafd_loader::families::kimi_k3::spark::pmul_owner_bytes(extent, unit_limit)?;
        ensure!(
            budget
                .scratch
                .checked_add(budget.io)
                .is_some_and(|bytes| bytes <= remaining as u64),
            "Kimi Spark workspace exceeds admitted device memory"
        );
        let schedule = match extent.owner {
            ExecutionOwner::Decode(_) => Schedule::Decode,
            ExecutionOwner::Prefill => Schedule::Prefill,
        };
        let execution = Arena::new(device, programs, Role::Spark, schedule, unit_limit)?;
        let segments = extent
            .segment_rows()
            .map(|_| {
                Arena::new(
                    device,
                    programs,
                    Role::Spark,
                    Schedule::Segments,
                    unit_limit,
                )
            })
            .transpose()?;
        let capacity = extent.capacity as usize;
        let units = usize::from(extent.buffered_units);
        let alloc = |stride, scope| {
            DeviceAllocation::new(library, capacity * stride, Tag::workspace(scope))
        };
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        Ok(Self {
            stream,
            execution,
            segments,
            weights,
            selected: 0,
            extent,
            executor_id: config.spark_world()?.topology().executor_id(config.rank)?,
            waves: None,
            staged_plane: None,
            ids: alloc(TOPK * 4, "experts/workspace/kimi_pmul1x_ids")?,
            gates: alloc(TOPK * 4, "experts/workspace/kimi_pmul1x_gates")?,
            input: alloc(INPUT_BYTES, "experts/workspace/kimi_pmul1x_input")?,
            output: alloc(OUTPUT_BYTES, "experts/workspace/kimi_pmul1x_output")?,
            routes: RouteStaging::new(library, units, extent.staging_rows as usize)?,
            pending: PendingUnits::for_owner(library, units, extent.owner)?,
            timing: WorkerTiming::from_env(library, config.rank)?,
            timed: VecDeque::with_capacity(units),
        })
    }

    pub(super) fn defer(&mut self, units: usize, rows: usize, owner: ExecutionOwner) -> Result<()> {
        ensure!(
            self.extent.owner == owner
                && usize::from(self.extent.buffered_units) == units
                && self.extent.staging_rows as usize == rows,
            "Kimi PMUL1x queue differs from its admission"
        );
        Ok(())
    }

    pub(super) fn prepare_waves(&mut self, extent: OwnerExtent) -> Result<()> {
        ensure!(
            extent == self.extent && self.staged_plane.is_none(),
            "invalid Kimi Spark wave allocation"
        );
        let layout = cuteafd_loader::serving_capacity::spark_waves::staging_for_input(
            extent,
            GEOMETRY,
            INPUT_BYTES as u32,
        )?;
        if layout.rows == 0 {
            return Ok(());
        }
        let plane = DeviceAllocation::new(
            self.stream.library,
            layout.plane_bytes.try_into()?,
            Tag::workspace("experts/workspace/staged_units"),
        )?;
        self.waves = WaveStaging::new(self.stream.library, extent, plane.buffer, INPUT_BYTES, 1)?;
        self.staged_plane = Some(plane);
        Ok(())
    }

    pub(super) fn bind_layer(&mut self, index: usize) -> Result<()> {
        ensure!(
            index < self.weights.len(),
            "Kimi Spark layer is outside mounted weights"
        );
        if self.selected != index {
            self.flush_staged()?;
        }
        self.selected = index;
        Ok(())
    }

    pub(super) fn grouping(
        &self,
        loaded: WorkerSelection,
        rank: usize,
    ) -> Result<InstalledExpertGrouping> {
        use cuteafd_loader::plan::exlr8::pmul1x::UNIT_BYTES;
        let units = self
            .weights
            .iter()
            .map(|w| w.unit_limit())
            .max()
            .context("empty Kimi rank")?;
        // One 128-column channel scale per output, 28 block scales shared by all
        // of an expert's units, and gate/up/down trellises for every local unit.
        let read_bytes = 3 * (units * (UNIT_BYTES + 128 * 2) + GEOMETRY.hidden as usize / 128 * 2);
        // A phase-independent traffic descriptor cannot express g16 decode and
        // g64 prefill at the same live row count. Charge each routed occurrence.
        let capacity = loaded
            .model()
            .context("Kimi Spark traffic report requires admission")?
            .capacity() as usize;
        super::backend::conservative_grouping(loaded, rank, capacity, read_bytes)
    }

    fn validate(&self, request: &BackboneRequest<'_>, executor_id: u64) -> Result<usize> {
        ensure!(
            executor_id == self.executor_id
                && request.layer() as usize == self.weights[self.selected].layer(),
            "PMUL1x request differs from mounted layer or executor"
        );
        let rows = packet_rows(
            self.extent,
            request.rows(),
            request.input_dtype(),
            request.output_dtype(),
            request.partial_plan()?.is_some(),
        )?;
        ensure!(
            request.hidden().len() == rows * INPUT_BYTES
                && request.plane_bytes()? == rows * OUTPUT_BYTES,
            "PMUL1x request differs from its live row byte extent"
        );
        Ok(rows)
    }

    fn dispatch_waves(&mut self, arrival: Option<Arrival<'_, '_>>) -> Result<bool> {
        let Some(waves) = &mut self.waves else {
            return Ok(false);
        };
        let stream = self.stream.raw;
        let mut launch = |wave: &Wave<'_>| -> Result<()> {
            let arena = if wave.segmented {
                self.segments
                    .as_ref()
                    .context("missing PMUL1x segments arena")?
            } else {
                &self.execution
            };
            let weight = self
                .weights
                .get(wave.layer)
                .context("PMUL1x wave layer is not mounted")?;
            // SAFETY: staging and all member request/reply frames are retained until their queue fences.
            unsafe {
                if let Some(timing) = &self.timing {
                    timing.record(0, stream)?;
                }
                arena.launch(
                    weight,
                    wave.rows,
                    wave.ids,
                    wave.input,
                    wave.weights,
                    wave.output,
                    stream,
                )?;
                if let Some(timing) = &self.timing {
                    timing.record(1, stream)?;
                }
            }
            self.timed
                .extend((0..wave.members.len()).map(|index| index == 0));
            Ok(())
        };
        let result = match arrival {
            Some(unit) => waves.stage(
                unit,
                &mut self.pending,
                &mut self.routes,
                stream,
                &mut launch,
            ),
            None => waves
                .flush(&mut self.pending, &self.routes, stream, &mut launch)
                .map(|()| false),
        };
        self.drain_on_error(result)
    }

    pub(super) fn has_staged(&self) -> bool {
        self.waves.as_ref().is_some_and(WaveStaging::has_staged)
    }
    pub(super) fn cancel_staged(&mut self, address: usize) -> Result<bool> {
        match &mut self.waves {
            Some(waves) => waves.cancel(&mut self.pending, address),
            None => Ok(false),
        }
    }
    pub(super) fn flush_staged(&mut self) -> Result<()> {
        self.dispatch_waves(None).map(|_| ())
    }
    pub(super) fn unit_ready(&self) -> Result<bool> {
        self.pending.ready()
    }
    pub(super) fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owner retains the stream.
        unsafe { self.stream.library.cuda_stream_query(self.stream.raw) }
    }
    pub(super) fn synchronize(&self) -> Result<()> {
        // SAFETY: the owner retains both streams and all queued views through this drain.
        unsafe {
            if let Some(waves) = &self.waves {
                self.stream
                    .library
                    .cuda_stream_synchronize(waves.copy_stream())?;
            }
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }
    }
    fn drain_on_error<T>(&self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            crate::shared::decode_graph::fatal_drain(
                self.synchronize(),
                "Kimi PMUL1x Spark request",
            );
        }
        result
    }
    pub(super) fn complete(&mut self) -> Result<Option<UnitPace>> {
        let Some(((request, layer, rows, executor), pace)) = self.pending.pop()? else {
            return Ok(None);
        };
        let publish = self
            .timed
            .pop_front()
            .context("missing Kimi Spark timing identity")?;
        if let Some(timing) = self.timing.as_mut().filter(|_| publish) {
            // SAFETY: the owner's oldest unit fence has completed.
            unsafe {
                timing.publish(request, layer, rows, executor, "pmul1x-k1p5")?;
            }
        }
        Ok(Some(pace))
    }

    /// # Safety
    /// The transport holds both mapped slots until the unit fence and response send complete.
    pub(super) unsafe fn execute_mapped_request(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        destination: Option<Buffer>,
        hidden: Option<Buffer>,
    ) -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        let rows = self.validate(request, executor_id)?;
        let (Some(destination), Some(hidden)) = (destination, hidden) else {
            return Ok(None);
        };
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        if !request.permits_device_response() || destination.bytes < prefix + rows * OUTPUT_BYTES {
            return Ok(None);
        }
        let output = view(destination, prefix, rows * OUTPUT_BYTES)?;
        let input = view(hidden, 0, rows * INPUT_BYTES)?;
        let response = request.response_device(executor_id, output)?;
        if self.dispatch_waves(Some(Arrival {
            request,
            input,
            output,
            layer: self.selected,
            executor_id,
        }))? {
            return Ok(Some(response));
        }
        self.flush_staged()?;
        let slot = self.pending.next_slot()?;
        self.routes.pack(slot, request)?;
        let stream = self.stream.raw;
        let work = (|| -> Result<()> {
            // SAFETY: all operands are on the owner stream and live through this request's fence.
            unsafe {
                self.pending.arrive(stream)?;
                self.routes.upload(
                    slot,
                    0,
                    rows * TOPK,
                    self.ids.buffer,
                    self.gates.buffer,
                    stream,
                )?;
                if let Some(timing) = &self.timing {
                    timing.record(0, stream)?;
                }
                self.execution.launch(
                    &self.weights[self.selected],
                    rows,
                    self.ids.buffer,
                    input,
                    self.gates.buffer,
                    output,
                    stream,
                )?;
                if let Some(timing) = &self.timing {
                    timing.record(1, stream)?;
                }
                self.pending.record(
                    (
                        request.request_id(),
                        request.layer(),
                        request.rows(),
                        executor_id,
                    ),
                    stream,
                )?;
            }
            Ok(())
        })();
        self.drain_on_error(work)?;
        self.timed.push_back(true);
        Ok(Some(response))
    }

    pub(super) fn execute_host_chunks<F>(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        row_indices: &mut [u32],
        max_frame_bytes: usize,
        mut sink: F,
    ) -> Result<()>
    where
        F: FnMut(ExpertProtocolV2ResponseRef<'_>) -> Result<()>,
    {
        let rows = self.validate(request, executor_id)?;
        let chunk = request.response_chunk_rows(max_frame_bytes)? as usize;
        ensure!(
            row_indices.len() >= chunk && exchange.partials.len() >= rows * OUTPUT_BYTES,
            "insufficient Kimi Spark host response staging"
        );
        self.flush_staged()?;
        let slot = self.pending.next_slot()?;
        self.routes.pack(slot, request)?;
        let stream = self.stream.raw;
        let partials = &mut exchange.partials[..rows * OUTPUT_BYTES];
        let work = (|| -> Result<()> {
            // SAFETY: request, pinned routes, host response and device storage remain live through the drain.
            unsafe {
                self.stream
                    .library
                    .copy_h2d_async(self.input.buffer, request.hidden(), stream)?;
                self.routes.upload(
                    slot,
                    0,
                    rows * TOPK,
                    self.ids.buffer,
                    self.gates.buffer,
                    stream,
                )?;
                self.execution.launch(
                    &self.weights[self.selected],
                    rows,
                    self.ids.buffer,
                    self.input.buffer,
                    self.gates.buffer,
                    self.output.buffer,
                    stream,
                )?;
                self.stream
                    .library
                    .copy_d2h_async(partials, self.output.buffer, stream)?;
            }
            self.synchronize()
        })();
        self.drain_on_error(work)?;
        for first in (0..rows).step_by(chunk) {
            let end = (first + chunk).min(rows);
            sink(request.response_chunk(
                executor_id,
                first as u32,
                &partials[first * OUTPUT_BYTES..end * OUTPUT_BYTES],
                row_indices,
                max_frame_bytes,
            )?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spark_packets_require_live_owner_rows_and_exact_wire_types() -> Result<()> {
        let decode = OwnerExtent {
            owner: ExecutionOwner::Decode(0),
            capacity: 64,
            compiled: 64,
            staging_rows: 64,
            buffered_units: 1,
        };
        let prefill = OwnerExtent {
            owner: ExecutionOwner::Prefill,
            capacity: 1024,
            compiled: 4096,
            staging_rows: 384,
            buffered_units: 2,
        };
        let wire = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
        let bf16 = ExpertV2Dtype::Bf16;
        for rows in [1, 16, 63, 64] {
            assert_eq!(packet_rows(decode, rows, wire, bf16, false)?, rows as usize);
        }
        for rows in [0, 65, 128] {
            assert!(packet_rows(decode, rows, wire, bf16, false).is_err());
        }
        assert_eq!(packet_rows(prefill, 384, wire, bf16, false)?, 384);
        assert!(packet_rows(prefill, 385, wire, bf16, false).is_err());
        assert!(packet_rows(prefill, 1, bf16, bf16, false).is_err());
        assert!(packet_rows(prefill, 1, wire, wire, false).is_err());
        assert!(packet_rows(prefill, 1, wire, bf16, true).is_err());
        Ok(())
    }
}
