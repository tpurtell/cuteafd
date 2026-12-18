//! Spark wave merging (#844), shared by every expert backend.
//!
//! Units for the same layer that arrive while the owner stream is busy are
//! copied from their retained RDMA frames into per-slot device slices on a
//! copy stream (GB10 has no GPUDirect RDMA; FC1 gathering mapped host rows in
//! place measured 4.9x slower). They flush as one launch of at most
//! [`MAX_MERGED_UNITS`] units when compute is idle, the layer or dtype changes,
//! intake is blocked, or the wave is full. A merged launch reads every member
//! row and writes every member reply through row-address tables, so output is
//! byte-identical to singleton launches.
//!
//! The component is dtype-generic: a staged slot holds `unit_rows` rows of at
//! most `row_bytes` each, and every request stages at its own ingress row
//! stride (FP8 K32, BF16, or a packed NVFP4 wire row). Backends decide whether
//! a request is eligible and supply only the launch of a [`Wave`]; staging
//! owns the copies, the address and route tables, the flush policy, cancel and
//! each member's completion fence on the backend's owner queue.
use crate::shared::experts::execution::timing::PendingUnits;
use crate::shared::experts::service::routes::RouteStaging;

/// Per-slot packed route staging a backend owns: ids then FP32 gate weights
/// for each queued unit, retained until that unit's fence.
pub trait UnitRoutes<'a> {
    /// Pack `request`'s routes into staging slot `slot`.
    fn pack(&mut self, slot: usize, request: &BackboneRequest<'_>) -> Result<()>;
    /// Queue the upload of `count` packed routes of `slot` into `ids`/`weights`.
    /// # Safety
    /// The slot and both destinations stay owned until the unit's fence.
    unsafe fn upload(&self, slot: usize, count: usize, ids: CuteafdDeviceBuffer, weights: CuteafdDeviceBuffer,
        stream: *mut c_void) -> Result<()>;
}

impl<'a> UnitRoutes<'a> for RouteStaging<'a> {
    fn pack(&mut self, slot: usize, request: &BackboneRequest<'_>) -> Result<()> {
        RouteStaging::pack(self, slot, request)
    }
    unsafe fn upload(&self, slot: usize, count: usize, ids: CuteafdDeviceBuffer, weights: CuteafdDeviceBuffer,
        stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract.
        unsafe { RouteStaging::upload(self, slot, 0, count, ids, weights, stream) }
    }
}
use crate::shared::memory::{device, DeviceAllocation, HostAllocation, LoadStream, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::spark_executions::MAX_MERGED_UNITS;
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_transport::{expert::BackboneRequest, ExpertV2Dtype};
use std::ffi::c_void;
use std::rc::Rc;

/// (request id, layer id, rows, executor id): a member's reply identity.
pub type UnitIdentity = (u64, u32, u32, u64);

pub struct StagedUnit {
    pub slot: usize,
    pub layer: usize,
    pub identity: UnitIdentity,
    /// The retained mapped frame this unit was copied from (cancel key).
    pub source_address: usize,
    /// The unit's device slice (never the mapped frame).
    pub input: CuteafdDeviceBuffer,
    pub output: CuteafdDeviceBuffer,
    pub input_dtype: ExpertV2Dtype,
    pub output_dtype: ExpertV2Dtype,
    /// With a decoded plane: the first plane row this member's input addresses
    /// name (the backend decodes its slice there before a merged launch).
    pub plane_row: usize,
    /// The member's per-expert partial-reply regions; `output` is its whole
    /// partial payload. Backends with a row-addressed partial epilogue (Ergo
    /// MXFP4) write directly through `Wave::output` (populated per region row),
    /// while multi-region backends (Muse, Ergo EXL3) run per-member partial
    /// epilogues over `member.output`.
    pub partial: Option<cuteafd_transport::PartialReplyPlan>,
}

/// A backend plane the row-address table names instead of the staged slices:
/// a merged program that reads another row format (FITQ: BF16 rows decoded from
/// each member's staged FP8 K32 rows, #659). Members take consecutive rows in
/// staging order; a lone member still runs its own slice.
#[derive(Clone, Copy)]
pub struct DecodedPlane {
    pub plane: CuteafdDeviceBuffer,
    pub row_bytes: usize,
}

/// One launch over staged members, in staging order.
pub struct Wave<'w> {
    pub layer: usize,
    pub rows: usize,
    pub members: &'w [StagedUnit],
    /// Row-address tables (`segmented`), else the lone member's contiguous
    /// device slice and reply rows.
    pub input: CuteafdDeviceBuffer,
    pub output: CuteafdDeviceBuffer,
    pub ids: CuteafdDeviceBuffer,
    pub weights: CuteafdDeviceBuffer,
    pub segmented: bool,
    pub input_dtype: ExpertV2Dtype,
    pub output_dtype: ExpertV2Dtype,
}

impl Wave<'_> {
    /// Every member with its first wave row and row count: members occupy
    /// contiguous wave rows in staging order.
    pub fn member_rows(&self) -> impl Iterator<Item = (&StagedUnit, usize, usize)> + '_ {
        self.members.iter().scan(0usize, |first, member| {
            let rows = member.identity.2 as usize;
            let start = *first;
            *first += rows;
            Some((member, start, rows))
        })
    }

    /// One member's `topk` routes of a wave route table (ids or weights,
    /// 4 bytes per route).
    pub fn member_routes(table: CuteafdDeviceBuffer, first: usize, rows: usize, topk: usize)
        -> Result<CuteafdDeviceBuffer> {
        let at = |rows: usize| rows.checked_mul(topk).and_then(|n| n.checked_mul(4)).context("wave route extent overflow");
        device_part(table, at(first)?, at(rows)?)
    }
}

/// A staged request: the routed rows, their landed input and the reply rows.
pub struct Arrival<'r, 'b> {
    pub request: &'r BackboneRequest<'b>,
    /// The retained mapped request rows.
    pub input: CuteafdDeviceBuffer,
    /// The retained mapped reply rows.
    pub output: CuteafdDeviceBuffer,
    /// The backend's resident layer index for this request.
    pub layer: usize,
    pub executor_id: u64,
}

pub struct WaveStaging<'a> {
    library: &'a NativeLibrary,
    copy_stream: Rc<LoadStream<'a>>,
    copied: Vec<device::Event<'a>>,
    /// Per-slot device slices, `unit_rows * row_bytes` apart.
    plane: CuteafdDeviceBuffer,
    row_bytes: usize,
    /// Minimum row-stride alignment (`16` for existing families, `8` for
    /// 8-byte-aligned `ClampedRelu2` MXFP4 W4A8 wire rows such as Nano `792 B`).
    row_align: usize,
    unit_rows: usize,
    /// Rows of the widest merged wave (the address/route table extent).
    rows: usize,
    /// Rows one merged launch may hold (at most `rows`; a program bound).
    merge_rows: usize,
    decoded: Option<DecodedPlane>,
    /// Members below this many rows launch alone (the package's recipe bound).
    minimum_rows: usize,
    max_units: usize,
    topk: usize,
    /// When `true`, merged partial-reply waves require every member to share
    /// one [`PartialWire`] format (Ergo MXFP4 writes directly through
    /// [`Wave::output`]). When `false`, partial-reply backends that launch a
    /// per-member epilogue over `member.output` (Muse EXL3) may merge members
    /// with different `PartialWire` formats (#950).
    row_addressed_partials: bool,
    /// Per slot: `unit_rows` input addresses, then `unit_rows` output addresses.
    descriptors: Vec<HostAllocation<'a>>,
    /// Input address table, route ids, route weights, output address table.
    device: [DeviceAllocation<'a>; 4],
    pub staged: Vec<StagedUnit>,
    poisoned: bool,
    pub staged_units: u64,
    pub flushes: u64,
    /// Flushes that launched two or more members through row addresses.
    pub merged: u64,
    /// Prefill units that ran as singletons without staging, by reason.
    pub bypassed: u64,
}

/// Why a prefill unit ran alone without staging (flush telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bypass {
    /// The backend has no row-addressed program for this ingress dtype.
    Ingress,
    /// Rows exceed one staged slice or the stride is not addressable.
    Extent,
    /// A reply mode this owner does not merge: partial replies on a backend
    /// without a per-member partial epilogue, or a combined reply on a
    /// partial-reply owner.
    PartialReply,
    /// Combined replies at a precision this owner does not merge (BF16 vs
    /// native FP32, or compressed FP8/NVFP4 without a reply producer / merging
    /// core; merged compressed members run the core once, then the singleton
    /// unit's producer over their own rows).
    CompressedReply,
}
impl Bypass {
    fn name(self) -> &'static str {
        match self { Self::Ingress => "ingress", Self::Extent => "incompatible_input_or_capacity",
            Self::PartialReply => "partial_reply", Self::CompressedReply => "compressed_reply" }
    }
}

fn partial_output_row_addresses(
    plan: &cuteafd_transport::PartialReplyPlan,
    base: usize,
    output_bytes: usize,
    topk: usize,
    hidden: usize,
    reference: bool,
) -> Result<Vec<u64>> {
    ensure!(
        !reference,
        "merged-wave partial replies do not support PARTIAL_REFERENCE trailers"
    );
    let layout = plan.layout_with(topk, hidden, false)?;
    ensure!(output_bytes >= layout.total, "staged mapped row extent is too small");
    let records = cuteafd_transport::partial_region_records(
        plan.wide, plan.used_regions(), hidden, false,
    )?;
    let mut cursor = layout.offsets;
    let mut addresses = Vec::with_capacity(plan.regions.len());
    for &region in &plan.regions {
        let region = region as usize;
        let offset = cursor[region];
        let stride = topk.checked_mul(records[region]).context("partial row stride overflow")?;
        cursor[region] = offset.checked_add(stride).context("partial row cursor overflow")?;
        let address = base.checked_add(offset).context("output row address overflow")?;
        ensure!(address % 16 == 0, "staged partial output row address must be 16-byte aligned");
        addresses.push(address as u64);
    }
    Ok(addresses)
}

fn output_row_addresses(
    request: &BackboneRequest<'_>,
    partial: Option<&cuteafd_transport::PartialReplyPlan>,
    output: CuteafdDeviceBuffer,
    rows: usize,
    topk: usize,
) -> Result<Vec<u64>> {
    let base = output.ptr as usize;
    if let Some(plan) = partial {
        let hidden = cuteafd_core::expert_geometry().hidden as usize;
        return partial_output_row_addresses(plan, base, output.bytes, topk, hidden, request.partial_reference());
    }
    let output_stride = request.output_row_bytes()? as usize;
    ensure!(output.bytes >= rows * output_stride, "staged mapped row extent is too small");
    let mut addresses = Vec::with_capacity(rows);
    for row in 0..rows {
        let address = base.checked_add(row * output_stride).context("output row address overflow")?;
        addresses.push(address as u64);
    }
    Ok(addresses)
}

fn device_part(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes), "wave staging device extent overflow");
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })
}

impl<'a> WaveStaging<'a> {
    /// Pinned row-address descriptors one staged unit retains.
    pub fn pinned_bytes(extent: cuteafd_core::OwnerExtent) -> usize {
        extent.staging_rows as usize * 16
    }

    /// Device address and route tables at the widest merged wave.
    pub fn table_bytes(extent: cuteafd_core::OwnerExtent, topk: usize) -> Option<usize> {
        (extent.segment_rows()? as usize).checked_mul(16 + topk * 8)
    }

    /// Staging for a prefill owner whose package has a row-addressed program,
    /// or `None` when this owner never merges (decode, one buffered unit).
    /// `plane` holds every buffered unit's slice of `row_bytes`-wide rows.
    pub fn new(library: &'a NativeLibrary, extent: cuteafd_core::OwnerExtent, plane: CuteafdDeviceBuffer,
        row_bytes: usize, minimum_rows: usize) -> Result<Option<Self>> {
        Self::with_max_units_aligned(library, extent, plane, row_bytes, minimum_rows, MAX_MERGED_UNITS, 16)
    }

    pub fn new_aligned(library: &'a NativeLibrary, extent: cuteafd_core::OwnerExtent, plane: CuteafdDeviceBuffer,
        row_bytes: usize, minimum_rows: usize, row_align: usize) -> Result<Option<Self>> {
        Self::with_max_units_aligned(library, extent, plane, row_bytes, minimum_rows, MAX_MERGED_UNITS, row_align)
    }

    pub fn with_max_units(library: &'a NativeLibrary, extent: cuteafd_core::OwnerExtent,
        plane: CuteafdDeviceBuffer, row_bytes: usize, minimum_rows: usize, max_units: u32) -> Result<Option<Self>> {
        Self::with_max_units_aligned(library, extent, plane, row_bytes, minimum_rows, max_units, 16)
    }

    pub fn with_max_units_aligned(library: &'a NativeLibrary, extent: cuteafd_core::OwnerExtent,
        plane: CuteafdDeviceBuffer, row_bytes: usize, minimum_rows: usize, max_units: u32,
        row_align: usize) -> Result<Option<Self>> {
        ensure!(matches!(row_align, 8 | 16), "staged row alignment must be 8 or 16 bytes");
        let topk = cuteafd_core::expert_geometry().topk as usize;
        let layout = cuteafd_core::spark_executions::wave_staging_layout(extent, row_bytes.try_into()?,
            topk.try_into()?, max_units).context("invalid wave staging layout")?;
        if layout.rows == 0 { return Ok(None); }
        let (rows, unit_rows) = (layout.rows as usize, extent.staging_rows as usize);
        ensure!(row_bytes > 0 && row_bytes % row_align == 0,
            "staged rows must be a nonzero multiple of {row_align} bytes");
        ensure!(usize::try_from(layout.plane_bytes).is_ok_and(|bytes| bytes <= plane.bytes),
            "staged input plane is smaller than every buffered unit");
        let device = device::Device { library, id: library.cuda_get_device()? };
        let units = extent.buffered_units as usize;
        let descriptors = (0..units).map(|_| HostAllocation::new(library, Self::pinned_bytes(extent),
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/row_addresses")))
            .collect::<Result<Vec<_>>>()?;
        let table = |bytes| DeviceAllocation::new(library, bytes, Tag::workspace("experts/wave-tables"));
        Ok(Some(Self {
            library,
            copy_stream: Rc::new(LoadStream { library, raw: library.cuda_stream_create()? }),
            copied: (0..units).map(|_| device::Event::new(device)).collect::<Result<_>>()?,
            plane, row_bytes, row_align, unit_rows, rows, merge_rows: rows, decoded: None,
            minimum_rows: minimum_rows.max(1), max_units: max_units as usize, topk,
            row_addressed_partials: false, descriptors,
            device: [table(rows * 8)?, table(rows * topk * 4)?, table(rows * topk * 4)?, table(rows * 8)?],
            staged: Vec::with_capacity(units), poisoned: false, staged_units: 0, flushes: 0, merged: 0, bypassed: 0,
        }))
    }

    /// Address merged members in `decoded` and cap a merged launch at
    /// `merge_rows` rows (the program's own bound, at most the table extent).
    pub fn decode_into(&mut self, decoded: Option<DecodedPlane>, merge_rows: usize) -> Result<()> {
        ensure!(merge_rows > 0 && merge_rows <= self.rows, "merged-wave row bound exceeds the staged table extent");
        if let Some(plane) = decoded {
            ensure!(plane.row_bytes > 0 && plane.row_bytes % 16 == 0 && plane.plane.ptr as usize % 16 == 0
                && plane.plane.bytes >= merge_rows * plane.row_bytes, "decoded wave plane is smaller than a merged wave");
        }
        (self.decoded, self.merge_rows) = (decoded, merge_rows);
        Ok(())
    }

    /// Require merged partial-reply members to share one [`PartialWire`] format
    /// (for backends that write partial replies through [`Wave::output`], such
    /// as Ergo MXFP4).
    pub fn with_row_addressed_partials(mut self) -> Self {
        self.row_addressed_partials = true;
        self
    }

    /// Groups on one owner stream share one copy stream.
    pub fn share_copy_stream(&mut self, other: &Self) {
        self.copy_stream = other.copy_stream.clone();
    }

    pub fn copy_stream(&self) -> *mut c_void { self.copy_stream.raw }

    /// Rows of the widest merged wave.
    pub fn rows(&self) -> usize { self.rows }

    /// The staged slices' device plane.
    pub fn plane(&self) -> CuteafdDeviceBuffer { self.plane }

    pub fn table_bytes_allocated(&self) -> usize {
        self.device.iter().map(|allocation| allocation.buffer.bytes).sum()
    }

    pub fn descriptor_bytes_allocated(&self) -> usize {
        self.descriptors.iter().map(|allocation| allocation.buffer.bytes).sum()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn device_tables(&self) -> [CuteafdDeviceBuffer; 4] {
        [
            self.device[0].buffer,
            self.device[1].buffer,
            self.device[2].buffer,
            self.device[3].buffer,
        ]
    }

    pub fn has_staged(&self) -> bool { !self.staged.is_empty() }

    /// Record a prefill unit the backend runs alone without staging.
    pub fn bypass(&mut self, rows: u32, reason: Bypass) {
        self.bypassed += 1;
        tracing::debug!(target: "cuteafd::spark_coalesce", rows, reason = reason.name(), bypassed = self.bypassed,
            "Spark staging bypass");
    }

    /// The request's ingress row stride when it can stage here: its rows fit
    /// one unit slice at an aligned stride (`self.row_align`). The backend has
    /// already matched its dtype to a row-addressed program.
    fn stride(&self, request: &BackboneRequest<'_>) -> Option<usize> {
        let rows = request.rows() as usize;
        let stride = request.input_dtype().row_bytes(cuteafd_core::expert_geometry().hidden as usize).ok()?;
        (rows > 0 && rows <= self.unit_rows && stride <= self.row_bytes && stride % self.row_align == 0
            && request.hidden().len() >= rows * stride).then_some(stride)
    }

    /// Retire a staged unit whose peer is removed. Its copy completes first,
    /// so the caller may release the mapped frame and reuse the slot.
    pub fn cancel(&mut self, pending: &mut PendingUnits<'a>, input_address: usize) -> Result<bool> {
        let Some(index) = self.staged.iter().position(|unit| unit.source_address == input_address) else { return Ok(false) };
        // SAFETY: cancellation retires the already-issued copy before the
        // caller can release the mapped frame or reuse this device slot.
        unsafe { self.library.cuda_event_synchronize(self.copied[self.staged[index].slot].raw)?; }
        let unit = self.staged.remove(index);
        pending.cancel_reserved(unit.slot)?;
        Ok(true)
    }

    /// Launch every staged unit as one wave on `stream`; each member keeps
    /// its own completion fence. `launch` queues the expert math only.
    pub fn flush(&mut self, pending: &mut PendingUnits<'a>, routes: &dyn UnitRoutes<'a>, stream: *mut c_void,
        launch: &mut dyn FnMut(&Wave<'_>) -> Result<()>) -> Result<()> {
        ensure!(!self.poisoned, "Spark wave staging poisoned after failed flush; retire the owner");
        if self.staged.is_empty() { return Ok(()) }
        // Any failure, including a partial route upload or fence record, is
        // terminal for this owner. Retain all storage but never resubmit it.
        self.poisoned = true;
        let rows: usize = self.staged.iter().map(|unit| unit.identity.2 as usize).sum();
        ensure!((self.staged.len() == 1 || rows <= self.merge_rows) && rows <= self.rows
            && self.staged.len() <= self.max_units, "staged wave exceeds admitted rows");
        self.flushes += 1;
        tracing::debug!(target: "cuteafd::spark_coalesce", staged_units = self.staged_units,
            flushes = self.flushes, segments = self.staged.len(), rows, "Spark staged flush");
        let first_unit = &self.staged[0];
        let (layer, input_dtype, output_dtype) = (first_unit.layer, first_unit.input_dtype, first_unit.output_dtype);
        let segmented = self.staged.len() > 1;
        self.merged += u64::from(segmented);
        let topk = self.topk;
        let mut first = 0;
        for unit in &self.staged {
            ensure!(unit.layer == layer && unit.input_dtype == input_dtype && unit.output_dtype == output_dtype
                && partial_modes_compatible(self.row_addressed_partials, unit.partial.as_ref(), first_unit.partial.as_ref()),
                "staged units have different layers, dtypes or reply modes");
            let count = unit.identity.2 as usize;
            // SAFETY: every member's slice and mapped reply stay retained until
            // its fence below; the tables are overwritten only in stream order.
            unsafe {
                self.library.cuda_stream_wait_event(stream, self.copied[unit.slot].raw)?;
                routes.upload(unit.slot, count * topk,
                    device_part(self.device[1].buffer, first * topk * 4, count * topk * 4)?,
                    device_part(self.device[2].buffer, first * topk * 4, count * topk * 4)?, stream)?;
                if segmented {
                    let source = self.descriptors[unit.slot].buffer;
                    let outputs = CuteafdHostBuffer { ptr: source.ptr.cast::<u8>()
                        .wrapping_add(self.unit_rows * 8).cast(), bytes: count * 8, ..source };
                    self.library.copy_host_buffers_h2d_batch_async(&[
                        device_part(self.device[0].buffer, first * 8, count * 8)?,
                        device_part(self.device[3].buffer, first * 8, count * 8)?],
                        &[source, outputs], &[count * 8, count * 8], stream)?;
                }
            }
            first += count;
        }
        let wave = Wave { layer, rows, members: &self.staged,
            input: if segmented { self.device[0].buffer } else { first_unit.input },
            output: if segmented { self.device[3].buffer } else { first_unit.output },
            ids: self.device[1].buffer, weights: self.device[2].buffer, segmented, input_dtype, output_dtype };
        launch(&wave)?;
        for unit in &self.staged {
            // SAFETY: the shared launch precedes every member fence on `stream`.
            unsafe { pending.record_reserved(unit.slot, unit.identity, stream)?; }
        }
        self.staged.clear();
        self.poisoned = false;
        Ok(())
    }

    /// Stage `arrival` (copy it now, launch later) and return whether it was
    /// taken. Ineligible requests return `false` after nothing was queued.
    pub fn stage(&mut self, arrival: Arrival<'_, '_>, pending: &mut PendingUnits<'a>,
        routes: &mut dyn UnitRoutes<'a>, stream: *mut c_void, launch: &mut dyn FnMut(&Wave<'_>) -> Result<()>)
        -> Result<bool> {
        self.stage_with_merge(arrival, pending, routes, stream, launch, true)
    }

    /// Recipe-ineligible units still stage, but flush on both sides so mixed
    /// recipes can never share a row-addressed launch.
    pub fn stage_with_merge(&mut self, arrival: Arrival<'_, '_>, pending: &mut PendingUnits<'a>,
        routes: &mut dyn UnitRoutes<'a>, stream: *mut c_void, launch: &mut dyn FnMut(&Wave<'_>) -> Result<()>,
        merge_eligible: bool) -> Result<bool> {
        ensure!(!self.poisoned, "Spark wave staging poisoned after failed flush; retire the owner");
        let request = arrival.request;
        let rows = request.rows() as usize;
        let Some(stride) = self.stride(request) else {
            self.bypass(request.rows(), Bypass::Extent);
            return Ok(false)
        };
        let (input_dtype, output_dtype) = (request.input_dtype(), request.output_dtype());
        let singleton = singleton_boundary(rows, self.minimum_rows, merge_eligible);
        if singleton {
            tracing::debug!(target: "cuteafd::spark_coalesce", rows, reason = "singleton_recipe", "Spark staged boundary");
            self.flush(pending, routes, stream, launch)?;
        }
        let partial = request.partial_plan()?;
        if self.staged.first().is_some_and(|unit| unit.layer != arrival.layer
            || unit.input_dtype != input_dtype || unit.output_dtype != output_dtype
            || !partial_modes_compatible(self.row_addressed_partials, unit.partial.as_ref(), partial.as_ref())) {
            tracing::debug!(target: "cuteafd::spark_coalesce", reason = "different_layer", "Spark staged boundary");
            self.flush(pending, routes, stream, launch)?;
        }
        let staged_rows: usize = self.staged.iter().map(|unit| unit.identity.2 as usize).sum();
        if staged_rows + rows > self.merge_rows { self.flush(pending, routes, stream, launch)?; }
        let plane_row = staged_rows_after(&self.staged);
        let (input, output) = (arrival.input, arrival.output);
        ensure!((input.ptr as usize) % 16 == 0 && (output.ptr as usize) % 16 == 0,
            "segmented mapped rows require 16-byte aligned input/output payloads");
        ensure!(input.bytes >= rows * stride, "staged mapped row extent is too small");
        let output_addresses = output_row_addresses(request, partial.as_ref(), output, rows, self.topk)?;
        let slot = pending.next_slot()?;
        routes.pack(slot, request)?;
        let resident = device_part(self.plane, slot * self.unit_rows * self.row_bytes, rows * stride)?;
        let bytes = self.descriptors[slot].bytes_mut();
        for (row, &output_address) in output_addresses.iter().enumerate() {
            let input_address = match self.decoded {
                Some(decoded) => (decoded.plane.ptr as usize).checked_add((plane_row + row) * decoded.row_bytes),
                None => (resident.ptr as usize).checked_add(row * stride),
            }.context("input row address overflow")?;
            bytes[row * 8..row * 8 + 8].copy_from_slice(&(input_address as u64).to_le_bytes());
            let at = self.unit_rows * 8 + row * 8;
            bytes[at..at + 8].copy_from_slice(&output_address.to_le_bytes());
        }
        ensure!(pending.reserve()? == slot, "staged slot reservation changed");
        self.staged.push(StagedUnit { slot, layer: arrival.layer, source_address: input.ptr as usize,
            identity: (request.request_id(), request.layer(), request.rows(), arrival.executor_id),
            input: resident, output, partial, input_dtype, output_dtype, plane_row });
        let copy = self.copy_stream.raw;
        // SAFETY: the reserved unit retains its mapped source, device slice and
        // event. The copy is host-triggered now, with no wait on future compute.
        unsafe {
            pending.arrive_reserved(slot, copy)?;
            self.library.copy_d2d_async(resident, input, rows * stride, copy)?;
            self.library.cuda_event_record(self.copied[slot].raw, copy)?;
        }
        self.staged_units += 1;
        tracing::debug!(target: "cuteafd::spark_coalesce", staged_units = self.staged_units,
            staged = self.staged.len(), rows, slot, "Spark unit copied and staged");
        let staged_rows = staged_rows_after(&self.staged);
        let full = self.staged.len() == self.copied.len().min(self.max_units) || staged_rows >= self.merge_rows;
        if singleton || full { self.flush(pending, routes, stream, launch)?; }
        Ok(true)
    }
}

pub(super) fn singleton_boundary(rows: usize, minimum_rows: usize, merge_eligible: bool) -> bool {
    !merge_eligible || rows < minimum_rows
}

fn staged_rows_after(staged: &[StagedUnit]) -> usize {
    staged.iter().map(|unit| unit.identity.2 as usize).sum()
}

fn partial_modes_compatible(
    row_addressed_partials: bool,
    a: Option<&cuteafd_transport::PartialReplyPlan>,
    b: Option<&cuteafd_transport::PartialReplyPlan>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => !row_addressed_partials || a.wide == b.wide,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn members_take_contiguous_wave_rows_and_their_own_routes() {
        use super::*;
        let buffer = |ptr: usize, bytes| CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes, device_id: 0, flags: 0 };
        let unit = |slot, rows| StagedUnit { slot, layer: 3, identity: (slot as u64, 3, rows, 9), source_address: 0,
            input: buffer(0x1000, 16), output: buffer(0x2000, 16), input_dtype: ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            output_dtype: ExpertV2Dtype::Nvfp4E2m1Fp8E4m3, partial: None, plane_row: 0 };
        let members = [unit(2, 2487), unit(0, 4096), unit(1, 333)];
        let ids = buffer(0x10_0000, 6916 * 6 * 4);
        let wave = Wave { layer: 3, rows: 6916, members: &members, input: ids, output: ids, ids, weights: ids,
            segmented: true, input_dtype: ExpertV2Dtype::Fp8E4m3Ue8m0K32, output_dtype: ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 };
        let spans = wave.member_rows().map(|(member, first, rows)| (member.slot, first, rows)).collect::<Vec<_>>();
        assert_eq!(spans, [(2, 0, 2487), (0, 2487, 4096), (1, 6583, 333)]);
        // topk 6: a member's routes start at any row, so only 8-byte offsets are guaranteed.
        let routes = Wave::member_routes(ids, 2487, 4096, 6).unwrap();
        assert_eq!((routes.ptr as usize - ids.ptr as usize, routes.bytes), (2487 * 24, 4096 * 24));
        assert_eq!(Wave::member_routes(ids, 6583, 333, 6).unwrap().bytes, 333 * 24);
        assert!(Wave::member_routes(ids, 6583, 334, 6).is_err());
        assert!(Wave::member_routes(ids, usize::MAX / 8, 1, 6).is_err());
    }

    #[test]
    fn failed_flush_is_terminal_before_any_upload_or_launch_can_repeat() {
        let source = include_str!("waves.rs");
        let flush = source.split("    pub fn flush(").nth(1).unwrap().split("    pub fn stage(").next().unwrap();
        let check = flush.find("ensure!(!self.poisoned").unwrap();
        let poison = flush.find("self.poisoned = true").unwrap();
        assert!(check < poison && poison < flush.find("routes.upload(").unwrap());
        assert!(poison < flush.find("launch(&wave)?").unwrap());
        assert!(flush.find("pending.record_reserved(").unwrap() < flush.find("self.poisoned = false").unwrap());
        assert!(!flush.contains("unwrap_or") && !flush.contains("let _ ="));
    }

    #[test]
    fn mixed_recipe_units_flush_before_and_after_the_singleton() {
        use super::singleton_boundary;
        // STREAM, slice fallback, STREAM, STREAM: only the last pair can merge.
        let mut staged = 0;
        let mut launches = Vec::new();
        for eligible in [true, false, true, true] {
            let singleton = singleton_boundary(2752, 1, eligible);
            if singleton && staged > 0 { launches.push(staged); staged = 0; }
            staged += 1;
            if singleton || staged == 2 { launches.push(staged); staged = 0; }
        }
        assert_eq!(launches, [1, 1, 2]);
        assert_eq!(staged, 0);
    }

    #[test]
    fn staging_boundaries_flush_without_waiting_for_stream_idle() {
        let source = include_str!("waves.rs");
        let stage = source.split("    pub fn stage(").nth(1).unwrap().split("\nfn staged_rows_after").next().unwrap();
        assert!(!stage.contains("stream_idle") && !stage.contains("stream_query"));
        assert!(stage.contains("if singleton {\n            tracing::debug!"));
        assert!(stage.contains("unit.layer != arrival.layer"));
        assert!(stage.contains("if staged_rows + rows > self.merge_rows { self.flush("));
        assert!(stage.contains("self.staged.len() == self.copied.len().min(self.max_units)"));
        assert!(stage.contains("staged_rows >= self.merge_rows"));
        assert!(stage.contains("if singleton || full { self.flush("));
    }

    #[test]
    fn staged_input_copy_is_host_triggered_and_compute_waits_on_recorded_event() {
        let source = include_str!("waves.rs");
        let stage = source.split("    pub fn stage(").nth(1).unwrap().split("\nfn staged_rows_after").next().unwrap();
        assert!(stage.find("copy_d2d_async(resident").unwrap() < stage.find("cuda_event_record(self.copied").unwrap());
        assert!(!stage.contains("cuda_stream_wait_event"));
        let flush = source.split("    pub fn flush(").nth(1).unwrap().split("    pub fn stage(").next().unwrap();
        assert!(flush.find("cuda_stream_wait_event").unwrap() < flush.find("launch(&wave)").unwrap());
        assert!(flush.contains("first_unit.input"));
        assert!(stage.contains("(resident.ptr as usize)"));
    }

    #[test]
    fn a_decoded_plane_addresses_members_in_wave_order_and_lone_units_keep_their_slice() {
        let source = include_str!("waves.rs");
        let stage = source.split("    pub fn stage(").nth(1).unwrap().split("\nfn staged_rows_after").next().unwrap();
        // Each member names consecutive decoded rows after the members staged before it
        // (computed after any boundary flush), and records them for the backend's decode.
        let plane_row = stage.find("let plane_row = staged_rows_after(&self.staged);").unwrap();
        assert!(stage.find("if staged_rows + rows > self.merge_rows { self.flush(").unwrap() < plane_row);
        assert!(stage.contains("Some(decoded) => (decoded.plane.ptr as usize).checked_add((plane_row + row) * decoded.row_bytes)"));
        assert!(stage.contains("output_dtype, plane_row });"));
        // A lone member still launches its own staged slice, never the plane.
        let flush = source.split("    pub fn flush(").nth(1).unwrap().split("    pub fn stage(").next().unwrap();
        assert!(flush.contains("input: if segmented { self.device[0].buffer } else { first_unit.input }"));
        assert!(flush.contains("(self.staged.len() == 1 || rows <= self.merge_rows)"));
    }

    #[test]
    fn partial_output_addresses_cover_uniform_ergo_and_mixed_regions() -> anyhow::Result<()> {
        use super::partial_output_row_addresses;
        use cuteafd_transport::{PartialReplyPlan, PartialWire};
        let base = 0x10_0000_0000usize; // > 4 GiB base to exercise 64-bit pointer arithmetic
        for (wide, region, rec) in [
            (PartialWire::Nvfp4, 0u8, 16384usize), // Ergo BF16
            (PartialWire::Fp8, 1u8, 8448usize),    // Ergo FP8
            (PartialWire::I8, 1u8, 8576usize),     // Ergo i8
        ] {
            let rows = 3usize;
            let stride = 8 * rec;
            let plan = PartialReplyPlan { wide, regions: vec![region; rows] };
            let addrs = partial_output_row_addresses(&plan, base, rows * stride, 8, 8192, false)?;
            assert_eq!(addrs, vec![base as u64, (base + stride) as u64, (base + 2 * stride) as u64]);
            assert!(partial_output_row_addresses(&plan, base, rows * stride - 1, 8, 8192, false).is_err());
        }
        // Mixed-region plan (region 0 BF16 + region 1 FP8, aligned to 256 bytes between regions).
        let mixed = PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![0, 1, 0, 1] };
        let layout = mixed.layout(8, 8192)?;
        let addrs = partial_output_row_addresses(&mixed, base, layout.total, 8, 8192, false)?;
        let s0 = 8 * 16384;
        let s1 = 8 * 8448;
        assert_eq!(addrs, vec![
            base as u64,
            (base + layout.offsets[1]) as u64,
            (base + s0) as u64,
            (base + layout.offsets[1] + s1) as u64,
        ]);
        // PARTIAL_REFERENCE trailers are refused before row-address spacing.
        let ref_err = partial_output_row_addresses(&mixed, base, layout.total * 2, 8, 8192, true)
            .unwrap_err();
        assert!(ref_err.to_string().contains("PARTIAL_REFERENCE"), "unexpected error: {ref_err:#}");
        // Unaligned output base is refused.
        assert!(partial_output_row_addresses(&mixed, base + 8, layout.total, 8, 8192, false).is_err());
        Ok(())
    }

    #[test]
    fn mixed_partial_wide_merges_only_when_backend_uses_per_member_epilogues() {
        use super::partial_modes_compatible;
        use cuteafd_transport::{PartialReplyPlan, PartialWire};
        let nvfp4 = PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0, 1] };
        let fp8 = PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![1, 2] };
        // Combined-reply units stay compatible with combined-reply units only.
        assert!(partial_modes_compatible(false, None, None));
        assert!(partial_modes_compatible(true, None, None));
        assert!(!partial_modes_compatible(false, Some(&nvfp4), None));
        assert!(!partial_modes_compatible(true, None, Some(&fp8)));
        // Matching PartialWire is compatible in both modes.
        assert!(partial_modes_compatible(false, Some(&nvfp4), Some(&nvfp4)));
        assert!(partial_modes_compatible(true, Some(&fp8), Some(&fp8)));
        // Mixed NVFP4/FP8 wide formats merge for per-member epilogues (Muse EXL3),
        // and split for row-addressed partial writers (Ergo MXFP4) (#950).
        assert!(partial_modes_compatible(false, Some(&nvfp4), Some(&fp8)));
        assert!(!partial_modes_compatible(true, Some(&nvfp4), Some(&fp8)));
        // Ergo MXFP4 opts in explicitly; EXL3 keeps per-member partial merging.
        let ergo = include_str!("../service/ergo_mxfp4.rs");
        assert!(ergo.contains(".with_row_addressed_partials()"));
        let exl3 = include_str!("../exl3/worker.rs");
        assert!(!exl3.contains("with_row_addressed_partials"));
    }
}
