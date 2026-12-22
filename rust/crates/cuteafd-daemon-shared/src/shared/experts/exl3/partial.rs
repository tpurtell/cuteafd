//! The per-expert partial-reply epilogue on the shared EXL3 worker: for a
//! request flagged `EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES`, the core runs as
//! always and, instead of the weighted top-k sum, the bound epilogue writes
//! each routed `(row, slot)`'s unweighted partial (inverse H128 rotation and
//! `svh`, as the sum's own helper) into the region its row descriptor names.
//!
//! - **Muse**: 6-pointer `expert_partial_{bf16,nvfp4,fp8}` consuming FP16 FC2.
//! - **Ergo Spark grouped**: checked rotated partials (seven pointers, eight for i6 with mean)
//!   consuming rotated BF16 FC2, with a stream-ordered device `u32` `nonfinite_flag`
//!   reset before each unit and stream-ordered D2H readback into a per-FIFO-slot
//!   pinned host status word checked strictly after the unit's GPU fence completes
//!   and strictly before the service publishes the reply.
use super::execution::PartialFc2Dtype;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    ergo::{Exl3RotPartial, Exl3RotPartialBatch, PartialFormat, HIDDEN as ERGO_HIDDEN, TOPK as ERGO_TOPK},
    programs::{Program, Programs, Scalar},
    CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary,
};
use cuteafd_loader_placement::serving_capacity::ErgoPartialOwners;
use cuteafd_transport::{PartialReplyPlan, PartialWire};
use std::ffi::c_void;

const POINTERS: [&str; 6] = ["fc2", "svh", "ids", "expert_map", "row_map", "out"];

/// Typed fail-closed error returned when a completed checked Ergo partial unit
/// observes any non-finite value (`nonfinite_flag != 0`) before publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ErgoPartialError {
    #[error(
        "Ergo checked rotated partial epilogue observed non-finite output \
         (flag={flag:#x}, slot={slot}, request_id={request_id}, layer={layer}, rows={rows})"
    )]
    NonFinite {
        flag: u32,
        slot: usize,
        request_id: u64,
        layer: u32,
        rows: u32,
    },
}

enum Mode<'a> {
    Muse {
        bf16: Program<'a>,
        nvfp4: Program<'a>,
        fp8: Program<'a>,
        /// Per-FIFO-slot pinned row maps (`slots * 3 * capacity * 4` bytes): a
        /// queued unit's upload reads its own slot until that unit's fence.
        staging: crate::shared::memory::HostAllocation<'a>,
        slots: usize,
    },
    ErgoChecked {
        program: Exl3RotPartial<'a>,
        /// Borrowed subviews of the one device table, indexed by resident layer.
        directions: Option<Vec<(usize, CuteafdDeviceBuffer)>>,
        reply: crate::shared::experts::exl3::ergo::Reply,
        /// Per-FIFO-slot pinned row-map staging (`buffered_units * 3 * capacity * 4` bytes).
        staging: crate::shared::memory::HostAllocation<'a>,
        /// Per-FIFO-slot device `u32` non-finite flags (`max(buffered_units * 4, 16)` bytes).
        nonfinite_flags: crate::shared::memory::DeviceAllocation<'a>,
        /// Immutable zeroed device word (`16` bytes) for stream-ordered D2D reset.
        nonfinite_zero: crate::shared::memory::DeviceAllocation<'a>,
        /// Per-FIFO-slot pinned host `u32` completion status (`buffered_units * 4` bytes).
        nonfinite_status: crate::shared::memory::HostAllocation<'a>,
        buffered_units: usize,
        slot_pending: Vec<bool>,
    },
}

/// The bound epilogue programs and the row-map upload / completion-status buffers.
pub struct PartialEpilogue<'a> {
    mode: Mode<'a>,
    /// Device row maps (BF16, wide, then other compressed), `capacity` u32 each,
    /// uploaded stream-ordered from pinned staging before each launch.
    row_maps: crate::shared::memory::DeviceAllocation<'a>,
    capacity: usize,
    library: &'a NativeLibrary,
    identity: bool,
}

/// The three region row maps of a plan, in ascending wave-row order.
pub fn row_maps(plan: &PartialReplyPlan) -> [Vec<u32>; 3] {
    let mut maps = [Vec::new(), Vec::new(), Vec::new()];
    for (row, &region) in plan.regions.iter().enumerate() {
        maps[region as usize].push(row as u32);
    }
    maps
}

/// Pinned Muse row-map staging: three u32 maps of `capacity` rows per FIFO slot.
pub fn muse_staging_bytes(capacity: usize, slots: usize) -> Result<usize> {
    slots.checked_mul(3 * 4).and_then(|bytes| bytes.checked_mul(capacity))
        .context("Muse partial row-map staging overflow")
}

fn identity_image(capacity: usize) -> Result<Vec<u8>> {
    Ok((0..u32::try_from(capacity)?).flat_map(u32::to_le_bytes).collect())
}

impl<'a> PartialEpilogue<'a> {
    pub(super) fn append_census_views(&self, views: &mut Vec<(String, CuteafdDeviceBuffer)>) {
        views.push(("partial.row_maps".into(), self.row_maps.buffer));
        if let Mode::ErgoChecked { nonfinite_flags, nonfinite_zero, .. } = &self.mode {
            views.push(("partial.nonfinite_flags".into(), nonfinite_flags.buffer));
            views.push(("partial.nonfinite_zero".into(), nonfinite_zero.buffer));
        }
    }

    /// Resolve the three 6-pointer Muse programs before accepting requests
    /// (startup refuses a missing or drifted export before any allocation of
    /// the worker). `slots` is the owner's queued-unit depth (`buffered_units`).
    pub fn load(library: &'a NativeLibrary, programs: &'a Programs<'a>, capacity: usize, slots: usize)
        -> Result<Self> {
        ensure!(slots >= 1, "Muse partial epilogue needs at least one FIFO slot");
        let program = |name: &str| programs.program(name, &POINTERS)
            .with_context(|| format!("partial-reply epilogue {name}"));
        let bf16 = program("expert_partial_bf16")?;
        let nvfp4 = program("expert_partial_nvfp4")?;
        let fp8 = program("expert_partial_fp8")?;
        let row_maps = crate::shared::memory::DeviceAllocation::new(
            library,
            3 * capacity * 4,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_row_maps"),
        )?;
        let staging = crate::shared::memory::HostAllocation::new(
            library,
            muse_staging_bytes(capacity, slots)?,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_row_map_staging"),
        )?;
        Ok(Self {
            mode: Mode::Muse { bf16, nvfp4, fp8, staging, slots },
            row_maps,
            capacity,
            library,
            identity: false,
        })
    }

    /// Resolve the checked rotated Ergo partial epilogue for this
    /// phase (`reply`), allocating exact named device and per-FIFO-slot pinned
    /// status owners matching [`ErgoPartialOwners`].
    pub fn load_ergo(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        capacity: usize,
        buffered_units: usize,
        reply: crate::shared::experts::exl3::ergo::Reply,
        table: Option<&super::reply_ref::DirectionTable<'a>>,
    ) -> Result<Self> {
        let owners = ErgoPartialOwners::new(
            u32::try_from(capacity).context("Ergo partial capacity overflow")?,
            u8::try_from(buffered_units).context("Ergo partial buffered_units overflow")?,
        )?;
        let format = reply.native_format()?;
        let directions = if reply.reference() {
            let table = table.context("referenced grouped replies need this rank's direction table")?;
            Some(table.layers.iter().enumerate().map(|(i, &layer)| {
                Ok((layer, table.layer(i)?))
            }).collect::<Result<Vec<_>>>()?)
        } else {
            None
        };
        let program = Exl3RotPartial::load(programs, format, reply.reference())?;
        ensure!(
            capacity <= program.max_region_rows(),
            "Ergo checked partial capacity {capacity} exceeds compiled max_region_rows {}",
            program.max_region_rows()
        );
        let row_maps = crate::shared::memory::DeviceAllocation::new(
            library,
            usize::try_from(owners.row_maps_bytes)?,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_row_maps"),
        )?;
        let nonfinite_flags = crate::shared::memory::DeviceAllocation::new(
            library,
            usize::try_from(owners.nonfinite_flags_bytes)?,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_nonfinite_flags"),
        )?;
        let nonfinite_zero = crate::shared::memory::DeviceAllocation::new(
            library,
            usize::try_from(owners.nonfinite_zero_bytes)?,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_nonfinite_zero"),
        )?;
        let staging = crate::shared::memory::HostAllocation::new(
            library,
            usize::try_from(owners.row_map_staging_total_bytes()?)?,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_row_map_staging"),
        )?;
        let nonfinite_status = crate::shared::memory::HostAllocation::new(
            library,
            usize::try_from(owners.nonfinite_status_total_bytes()?)?,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/partial_nonfinite_status"),
        )?;
        // SAFETY: `nonfinite_status` is exclusively owned by this unpublished
        // epilogue and holds `buffered_units * 4 >= 4` bytes of pinned host RAM.
        unsafe {
            std::ptr::write_bytes(
                nonfinite_status.buffer.ptr.cast::<u8>(),
                0,
                nonfinite_status.buffer.bytes,
            );
        }
        // Seed the immutable 4-byte device zero word directly from our owned
        // pinned status buffer so `load_ergo` allocates zero hidden H2D staging.
        library.copy_host_buffer_h2d(nonfinite_zero.buffer, nonfinite_status.buffer, 4)?;
        Ok(Self {
            mode: Mode::ErgoChecked {
                program,
                directions,
                reply,
                staging,
                nonfinite_flags,
                nonfinite_zero,
                nonfinite_status,
                buffered_units,
                slot_pending: vec![false; buffered_units],
            },
            row_maps,
            capacity,
            library,
            identity: false,
        })
    }

    pub(crate) fn validate_layers(&self, resident: &[usize]) -> Result<()> {
        if let Mode::ErgoChecked { directions: Some(table), .. } = &self.mode {
            ensure!(table.iter().map(|(layer, _)| layer).eq(resident),
                "grouped reply direction layers differ from the resident layers");
        }
        Ok(())
    }

    /// FIFO slots this epilogue owns (per-slot row-map staging, and for a
    /// checked Ergo epilogue its completion status): the owner's queue depth.
    pub fn slots(&self) -> usize {
        match &self.mode {
            Mode::Muse { slots, .. } => *slots,
            Mode::ErgoChecked { buffered_units, .. } => *buffered_units,
        }
    }

    /// Whether merged-wave members may run this epilogue over a shared
    /// row-addressed core ([`Self::launch_member`]): the unchecked Muse mode only.
    pub fn merges_waves(&self) -> bool {
        matches!(self.mode, Mode::Muse { .. })
    }

    /// Checked Ergo Spark workers only serve partial-reply requests.
    pub fn requires_partial_requests(&self) -> bool {
        matches!(self.mode, Mode::ErgoChecked { .. })
    }

    /// Fix this owner's BF16 row map to the identity prefix before any capture.
    /// This mode is exclusive: generic compressed/mixed plans are rejected.
    pub fn initialize_identity(&mut self, stream: *mut c_void) -> Result<()> {
        if let Mode::ErgoChecked { reply, .. } = &self.mode {
            ensure!(
                reply.native_format()? == PartialFormat::Bf16,
                "identity partial epilogue requires a BF16 phase"
            );
        }
        if self.identity { return Ok(()); }
        let image = identity_image(self.capacity)?;
        // SAFETY: ordered staging owns the upload until completion; this map is
        // immutable for the remainder of this owner's lifetime.
        unsafe { self.library.copy_h2d_ordered(self.row_maps.buffer, &image, stream)?; }
        self.identity = true;
        Ok(())
    }

    /// Pre-validate the request's partial plan, wire flags, FC2 dtype, row bounds,
    /// `max_region_rows`, and `row_map` partitioning BEFORE issuing any GPU work.
    pub fn validate_request_before_launch(
        &self,
        plan: &PartialReplyPlan,
        rows: usize,
        partial_reference: bool,
        fc2_dtype: PartialFc2Dtype,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.capacity && plan.regions.len() == rows,
            "partial-reply plan of {} regions for {rows} rows (capacity {})",
            plan.regions.len(),
            self.capacity
        );
        ensure!(
            !self.identity || plan.regions.iter().all(|&region| region == 0),
            "identity partial epilogue requires an all-BF16 plan"
        );
        match &self.mode {
            Mode::Muse { .. } => {
                ensure!(
                    !partial_reference,
                    "Muse partial-reply epilogue refuses partial-reference requests (EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE)"
                );
                ensure!(
                    fc2_dtype == PartialFc2Dtype::Fp16,
                    "Muse 6-pointer partial epilogue requires FP16 rotated FC2"
                );
                ensure!(
                    matches!(plan.wide, PartialWire::Nvfp4 | PartialWire::Fp8),
                    "this EXL3 partial worker exports no {:?} epilogue",
                    plan.wide
                );
            }
            Mode::ErgoChecked { program, reply, .. } => {
                ensure!(
                    fc2_dtype == PartialFc2Dtype::Bf16,
                    "Ergo checked rotated partial epilogue requires BF16 rotated FC2"
                );
                // The phase-bound format and reference, the flag checked both ways.
                reply.validate_wire(plan, rows, partial_reference)?;
                let maps = row_maps(plan);
                let mut total = 0usize;
                for map in &maps {
                    ensure!(
                        map.len() <= program.max_region_rows(),
                        "Ergo checked partial region of {} rows exceeds compiled max_region_rows {}",
                        map.len(),
                        program.max_region_rows()
                    );
                    ensure!(
                        map.iter().all(|&row| (row as usize) < rows),
                        "Ergo checked partial row_map index out of range for {rows} live rows"
                    );
                    total += map.len();
                }
                ensure!(
                    total == rows,
                    "Ergo checked partial row_map partition covers {total} rows, expected {rows}"
                );
            }
        }
        Ok(())
    }

    /// Single-slot convenience wrapper used by non-pipelined Muse RTX onboarding
    /// and screening paths (`slot = 0`, non-referenced).
    ///
    /// # Safety
    /// Same safety contract as [`Self::launch_slot`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &mut self,
        plan: &PartialReplyPlan,
        rows: usize,
        topk: usize,
        width: usize,
        sources: super::execution::PartialSources,
        ids: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract.
        unsafe { self.launch_slot(0, 0, plan, rows, topk, width, false, sources, ids, out, stream) }
    }

    /// Write `plan`'s regions of `rows` rows into `out` (the reply payload) for
    /// pending FIFO `slot`. For checked Ergo epilogues, resets the per-slot
    /// device `nonfinite_flag` before launch and enqueues a stream-ordered D2H
    /// readback into the per-slot pinned host status buffer (zero sync).
    ///
    /// # Safety
    /// `sources` are the core's live FC2/svh/map of this layer on the current
    /// device; `ids` the request's staged route ids; `out` an exclusive device
    /// or mapped-host slot of at least the plan's payload, live through `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_slot(
        &mut self,
        slot: usize,
        layer: usize,
        plan: &PartialReplyPlan,
        rows: usize,
        topk: usize,
        width: usize,
        partial_reference: bool,
        sources: super::execution::PartialSources,
        ids: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract; the unit's rows are the whole source.
        unsafe { self.launch_rows(slot, layer, plan, rows, 0, rows, topk, width, partial_reference, sources, ids, out, stream) }
    }

    /// One member of a merged wave: its `rows` rows are wave rows
    /// `first..first + rows` of the shared row-addressed core's FC2 and route
    /// ids (`source_rows` live rows). The member's region maps name those wave
    /// rows, so each record is the program's own gather of the row it would
    /// read alone, written into the member's own reply payload `out`.
    ///
    /// # Safety
    /// As [`Self::launch_slot`]; `sources` and `ids` span the whole wave.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_member(
        &mut self,
        slot: usize,
        plan: &PartialReplyPlan,
        rows: usize,
        first: usize,
        source_rows: usize,
        topk: usize,
        width: usize,
        sources: super::execution::PartialSources,
        ids: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(self.merges_waves(), "this partial epilogue never runs merged waves");
        // SAFETY: forwarded caller contract.
        unsafe { self.launch_rows(slot, 0, plan, rows, first, source_rows, topk, width, false, sources, ids, out, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_rows(
        &mut self,
        slot: usize,
        layer: usize,
        plan: &PartialReplyPlan,
        rows: usize,
        first: usize,
        source_rows: usize,
        topk: usize,
        width: usize,
        partial_reference: bool,
        sources: super::execution::PartialSources,
        ids: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.validate_request_before_launch(plan, rows, partial_reference, sources.fc2_dtype)?;
        ensure!(first.checked_add(rows).is_some_and(|end| end <= source_rows)
            && u32::try_from(source_rows).is_ok(),
            "partial-reply member rows {first}+{rows} exceed the {source_rows}-row source");
        ensure!(first == 0 || self.merges_waves(), "checked partial epilogues run whole units only");
        let layout = plan.layout_with(topk, width, partial_reference)?;
        ensure!(
            out.bytes >= layout.total,
            "partial-reply slot of {} bytes under the {}-byte payload",
            out.bytes,
            layout.total
        );
        let region_maps = row_maps(plan);
        let maps = self.row_maps.buffer;
        let capacity = self.capacity;
        let identity = self.identity;
        match &mut self.mode {
            Mode::Muse { bf16, nvfp4, fp8, staging, slots } => {
                ensure!(slot < *slots, "Muse partial FIFO slot {slot} exceeds {slots} queued units");
                ensure!(!identity || first == 0, "identity partial maps cover whole units only");
                let slot_base = slot * 3 * capacity * 4;
                let offset = u32::try_from(first)?;
                if !identity {
                    let staged = staging.bytes_mut();
                    for (index, map) in region_maps.iter().enumerate() {
                        for (i, row) in map.iter().enumerate() {
                            staged[slot_base + (index * capacity + i) * 4..][..4]
                                .copy_from_slice(&(row + offset).to_le_bytes());
                        }
                    }
                }
                let (wide_program, other_program) = match plan.wide {
                    PartialWire::Nvfp4 => (nvfp4, fp8),
                    PartialWire::Fp8 => (fp8, nvfp4),
                    PartialWire::Nvfp4Row => anyhow::bail!("this EXL3 partial worker exports no row-scaled NVFP4 epilogue"),
                    PartialWire::I8 => anyhow::bail!("this EXL3 partial worker exports no i8 epilogue"),
                    PartialWire::I6 => anyhow::bail!("this EXL3 partial worker exports no i6 epilogue"),
                };
                for (index, (program, map)) in [bf16, wide_program, other_program].into_iter().zip(region_maps).enumerate() {
                    let (offset, bytes) = (layout.offsets[index], layout.bytes[index]);
                    if map.is_empty() { continue; }
                    let map_buffer = CuteafdDeviceBuffer {
                        ptr: maps.ptr.cast::<u8>().wrapping_add(index * capacity * 4).cast(),
                        bytes: map.len() * 4,
                        ..maps
                    };
                    let source = CuteafdHostBuffer {
                        ptr: staging.buffer.ptr.cast::<u8>()
                            .wrapping_add(slot_base + index * capacity * 4).cast(),
                        bytes: map.len() * 4,
                        ..staging.buffer
                    };
                    // SAFETY: pinned staging and the map buffer are this epilogue's own allocations;
                    // this FIFO slot's staging is rewritten only after its unit fence completed, and
                    // the shared device maps are rewritten only in `stream` order.
                    if !identity {
                        unsafe { self.library.copy_host_buffer_h2d_async(map_buffer, source, map.len() * 4, stream)?; }
                    }
                    let region = CuteafdDeviceBuffer { ptr: out.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..out };
                    let pointers = [sources.fc2.ptr, sources.svh.ptr, ids.ptr, sources.expert_map.ptr, map_buffer.ptr, region.ptr];
                    let scalars = [
                        Scalar::I32(i32::try_from(map.len())?),
                        Scalar::I32(i32::try_from(source_rows)?),
                        Scalar::I32(i32::try_from(sources.local_experts)?),
                        Scalar::I32(i32::try_from(sources.experts)?),
                    ];
                    // SAFETY: forwarded from the caller; counts and scalar kinds are checked by `launch`.
                    unsafe { program.launch(&pointers, &scalars, stream)?; }
                }
            }
            Mode::ErgoChecked {
                program,
                directions,
                staging,
                nonfinite_flags,
                nonfinite_zero,
                nonfinite_status,
                buffered_units,
                slot_pending,
                ..
            } => {
                ensure!(
                    topk == ERGO_TOPK && width == ERGO_HIDDEN,
                    "Ergo checked rotated partial epilogue requires hidden={ERGO_HIDDEN} topk={ERGO_TOPK}, got hidden={width} topk={topk}"
                );
                ensure!(
                    slot < *buffered_units,
                    "Ergo checked partial FIFO slot {slot} exceeds buffered_units {}",
                    *buffered_units
                );
                ensure!(
                    !slot_pending[slot],
                    "Ergo checked partial FIFO slot {slot} already has an unchecked pending unit"
                );
                let q = directions.as_ref().map(|table| table.get(layer).map(|(_, q)| *q)
                    .context("missing grouped direction layer")).transpose()?;
                let slot_map_base = slot * 3 * capacity * 4;
                if !identity {
                    let staged = staging.bytes_mut();
                    for (index, map) in region_maps.iter().enumerate() {
                        for (i, row) in map.iter().enumerate() {
                            staged[slot_map_base + (index * capacity + i) * 4..][..4]
                                .copy_from_slice(&row.to_le_bytes());
                        }
                    }
                }
                let flag_dev_slot = CuteafdDeviceBuffer {
                    ptr: nonfinite_flags.buffer.ptr.cast::<u8>().wrapping_add(slot * 4).cast(),
                    bytes: 4,
                    ..nonfinite_flags.buffer
                };
                let zero_src = CuteafdDeviceBuffer { bytes: 4, ..nonfinite_zero.buffer };
                // SAFETY: immutable zeroed device word and exclusive per-slot device u32 live
                // through stream completion; D2D reset executes stream-ordered before the kernel.
                unsafe { self.library.copy_d2d_async(flag_dev_slot, zero_src, 4, stream)?; }
                for (index, map) in region_maps.into_iter().enumerate() {
                    if map.is_empty() { continue; }
                    let (offset, bytes) = (layout.offsets[index], layout.bytes[index]);
                    let map_buffer = CuteafdDeviceBuffer {
                        ptr: maps.ptr.cast::<u8>().wrapping_add(index * capacity * 4).cast(),
                        bytes: map.len() * 4,
                        ..maps
                    };
                    if !identity {
                        let source = CuteafdHostBuffer {
                            ptr: staging.buffer.ptr.cast::<u8>()
                                .wrapping_add(slot_map_base + index * capacity * 4).cast(),
                            bytes: map.len() * 4,
                            ..staging.buffer
                        };
                        // SAFETY: this FIFO slot's pinned staging is untouched until the slot completes.
                        unsafe { self.library.copy_host_buffer_h2d_async(map_buffer, source, map.len() * 4, stream)?; }
                    }
                    let region = CuteafdDeviceBuffer {
                        ptr: out.ptr.cast::<u8>().wrapping_add(offset).cast(),
                        bytes,
                        ..out
                    };
                    let batch = Exl3RotPartialBatch {
                        region_rows: map.len(),
                        rows,
                        local_experts: sources.local_experts,
                        fc2: sources.fc2,
                        svh: sources.svh,
                        ids,
                        expert_map: sources.expert_map,
                        row_map: map_buffer,
                        out: region,
                        q,
                        nonfinite_flag: flag_dev_slot,
                    };
                    // SAFETY: Exl3RotPartial::launch validates all operands, alignment, device, and disjointness.
                    unsafe { program.launch(&batch, stream)?; }
                }
                let host_status_slot = CuteafdHostBuffer {
                    ptr: nonfinite_status.buffer.ptr.cast::<u8>().wrapping_add(slot * 4).cast(),
                    bytes: 4,
                    ..nonfinite_status.buffer
                };
                // SAFETY: per-FIFO-slot pinned host word stays exclusively owned until check_completed_slot
                // runs strictly after the unit's GPU fence completes.
                unsafe { self.library.copy_d2h_host_buffer_async(host_status_slot, flag_dev_slot, 4, stream)?; }
                slot_pending[slot] = true;
            }
        }
        Ok(())
    }

    /// Check the completed FIFO `slot`'s host non-finite status strictly AFTER
    /// its GPU completion fence (stream query/sync or unit event) and strictly
    /// BEFORE publishing the reply. Fails closed with [`ErgoPartialError::NonFinite`]
    /// if the kernel flagged any non-finite value.
    pub fn check_completed_slot(
        &mut self,
        slot: usize,
        request_id: u64,
        layer: u32,
        rows: u32,
    ) -> Result<()> {
        let Mode::ErgoChecked {
            nonfinite_status,
            buffered_units,
            slot_pending,
            ..
        } = &mut self.mode
        else {
            return Ok(());
        };
        ensure!(
            slot < *buffered_units,
            "Ergo checked partial completion slot {slot} exceeds buffered_units {}",
            *buffered_units
        );
        ensure!(
            slot_pending[slot],
            "Ergo checked partial completion slot {slot} was not launched"
        );
        slot_pending[slot] = false;
        let word = &nonfinite_status.bytes()[slot * 4..slot * 4 + 4];
        let flag = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        if flag != 0 {
            tracing::error!(
                flag,
                slot,
                request_id,
                layer,
                rows,
                "Ergo checked rotated partial epilogue observed non-finite output; failing closed before publish"
            );
            return Err(ErgoPartialError::NonFinite {
                flag,
                slot,
                request_id,
                layer,
                rows,
            }
            .into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sum process-wide ledger rows stamped with this test's thread-local `owner`,
    /// asserting every allocation under that owner carries an `experts/workspace/partial_*`
    /// scope and resides strictly in `(Space::Device, 0)` or `(Space::Pinned, -1)` so no
    /// stray allocation on another device or in another space can escape exact-byte checks.
    fn owned_partial_bytes(owner: &str) -> (usize, usize) {
        use cuteafd_ffi::memory_ledger::Space;
        let rows: Vec<_> = cuteafd_ffi::memory_ledger::snapshot()
            .rows
            .into_iter()
            .filter(|row| row.key.owner == Some(owner))
            .collect();
        let (mut device, mut pinned) = (0usize, 0usize);
        for row in &rows {
            assert!(
                row.key.scope.starts_with("experts/workspace/partial_"),
                "unexpected partial epilogue scope under {owner}: {rows:?}"
            );
            match (row.key.space, row.key.device) {
                (Space::Device, 0) => device += row.bytes,
                (Space::Pinned, -1) => pinned += row.bytes,
                other => panic!(
                    "unexpected partial epilogue space/device {other:?} under {owner}: {rows:?}"
                ),
            }
        }
        (device, pinned)
    }

    #[test]
    fn immutable_identity_map_has_every_bf16_prefix() -> Result<()> {
        let image = identity_image(128)?;
        for rows in [1, 7, 64, 128] {
            assert_eq!(image[..rows * 4], row_maps(&PartialReplyPlan {
                wide: PartialWire::Nvfp4, regions: vec![0; rows] })[0].iter()
                .flat_map(|row| row.to_le_bytes()).collect::<Vec<_>>());
        }
        assert!(identity_image(u32::MAX as usize + 1).is_err());
        Ok(())
    }

    #[test]
    fn muse_members_gather_their_wave_rows_from_their_own_slot_staging() -> Result<()> {
        let entry = |name: &str, record: usize| serde_json::json!({
            "name": name, "op": "expert_partial",
            "pointers": [
                {"name": "fc2", "dtype": "float16", "shape": "[rows,8,4096]", "role": "in"},
                {"name": "svh", "dtype": "float16", "shape": "[local_experts,4096]", "role": "in"},
                {"name": "ids", "dtype": "int32", "shape": "[rows,8]", "role": "in"},
                {"name": "expert_map", "dtype": "int32", "shape": "[experts]", "role": "in"},
                {"name": "row_map", "dtype": "uint32", "shape": "[region_rows]", "role": "in"},
                {"name": "out", "dtype": "uint8", "shape": format!("[region_rows,8,{record}]"), "role": "out"},
            ],
            "scalars": [
                {"name": "region_rows", "type": "int32"}, {"name": "rows", "type": "int32"},
                {"name": "local_experts", "type": "int32"}, {"name": "experts", "type": "int32"},
            ],
            "scratch_bytes_at_capacity": {}, "capacity_rows": 64,
            "geometry": {"width": 4096, "topk": 8},
        });
        let entries = vec![entry("expert_partial_bf16", 8192), entry("expert_partial_nvfp4", 2304),
            entry("expert_partial_fp8", 4224)];
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 256 << 20)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        library.cuda_set_device(0)?;
        fixture.register_programs(&library, &entries)?;
        for index in 0..entries.len() {
            fixture.register_reply(&library, index as u32, 7, b'p')?;
        }
        fixture.record_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({ "programs": entries }))?;
        const OWNER: &str = "test/muse_partial_epilogue";
        let mut epilogue = {
            let _owner = cuteafd_ffi::memory_ledger::owner(OWNER);
            PartialEpilogue::load(&library, &programs, 16, 2)?
        };
        assert!(epilogue.merges_waves() && epilogue.slots() == 2);
        // The backend's charge: device maps once, pinned maps per queued unit
        // (the workspace sum multiplies the per-unit pinned term by the units).
        let per_unit = muse_staging_bytes(16, 1)?;
        assert_eq!(owned_partial_bytes(OWNER), (per_unit, 2 * per_unit));
        let tag = |name| crate::shared::memory::Tag::workspace(name);
        let (rows, topk, width) = (7usize, 8usize, 4096usize);
        let fc2 = crate::shared::memory::DeviceAllocation::new(&library, rows * topk * width * 2, tag("test/fc2"))?;
        library.copy_h2d(fc2.buffer, &7u32.to_le_bytes())?;
        let svh = crate::shared::memory::DeviceAllocation::new(&library, 256 * width * 2, tag("test/svh"))?;
        let ids = crate::shared::memory::DeviceAllocation::new(&library, rows * topk * 4, tag("test/ids"))?;
        let map = crate::shared::memory::DeviceAllocation::new(&library, 256 * 4, tag("test/map"))?;
        let outs = [crate::shared::memory::DeviceAllocation::new(&library, 4 * topk * width * 2 + 4096, tag("test/a"))?,
            crate::shared::memory::DeviceAllocation::new(&library, 3 * topk * width * 2 + 4096, tag("test/b"))?];
        let sources = super::super::execution::PartialSources { fc2: fc2.buffer, fc2_dtype: PartialFc2Dtype::Fp16,
            svh: svh.buffer, expert_map: map.buffer, local_experts: 256, experts: 256 };
        let stream = library.cuda_stream_create()?;
        // Member A: wave rows 0..4 (BF16 and NVFP4); member B: wave rows 4..7 (NVFP4 and FP8).
        let plans = [PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0, 1, 1, 0] },
            PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![1, 1, 2] }];
        for (slot, (plan, first)) in plans.iter().zip([0, 4]).enumerate() {
            // SAFETY: every operand is a live fixture allocation through the stream's end.
            unsafe { epilogue.launch_member(slot, plan, plan.regions.len(), first, rows, topk, width, sources,
                ids.buffer, outs[slot].buffer, stream)?; }
        }
        // Each slot keeps its own maps (wave rows) until its unit fence.
        let Mode::Muse { staging, .. } = &epilogue.mode else { unreachable!() };
        let word = |slot: usize, region: usize, i: usize| {
            let at = slot * 3 * 16 * 4 + (region * 16 + i) * 4;
            u32::from_le_bytes(staging.bytes()[at..at + 4].try_into().unwrap())
        };
        assert_eq!([word(0, 0, 0), word(0, 0, 1), word(0, 1, 0), word(0, 1, 1)], [0, 3, 1, 2]);
        assert_eq!([word(1, 1, 0), word(1, 1, 1), word(1, 2, 0)], [4, 5, 6]);
        let launches = fixture.program_launches(&library)?;
        assert_eq!(launches.len(), 4, "one launch per non-empty member region");
        for (launch, (out, region_rows)) in launches.iter().zip([(0usize, 2u64), (0, 2), (1, 2), (1, 1)]) {
            assert_eq!(launch.ptrs[0], fc2.buffer.ptr as usize, "members read the shared wave FC2");
            assert_eq!(launch.ptrs[2], ids.buffer.ptr as usize, "members read the shared wave routes");
            assert!(launch.ptrs[5] >= outs[out].buffer.ptr as usize
                && launch.ptrs[5] < outs[out].buffer.ptr as usize + outs[out].buffer.bytes);
            assert_eq!(launch.scalars, vec![region_rows, rows as u64, 256, 256]);
        }
        // Rows outside the wave, an unowned slot and a referenced request are refused.
        for (slot, first, reference) in [(0, 5, false), (2, 0, false), (0, 0, true)] {
            // SAFETY: refused before any copy or launch.
            let refused = unsafe { epilogue.launch_rows(slot, 0, &plans[0], 4, first, rows, topk, width, reference,
                sources, ids.buffer, outs[0].buffer, stream) };
            assert!(refused.is_err(), "slot {slot} first {first} reference {reference}");
        }
        assert_eq!(fixture.program_launches(&library)?.len(), 4);
        assert_eq!(muse_staging_bytes(2752, 3)?, 3 * 3 * 2752 * 4);
        unsafe { library.cuda_stream_destroy(stream)?; }
        Ok(())
    }

    #[test]
    fn row_maps_partition_the_wave_by_region() {
        let plan = PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0, 1, 2, 0, 1] };
        assert_eq!(row_maps(&plan), [vec![0, 3], vec![1, 4], vec![2]]);
        let empty = PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![0; 3] };
        assert_eq!(row_maps(&empty), [vec![0, 1, 2], vec![], vec![]]);
    }

    #[test]
    fn ergo_checked_epilogue_prevalidates_wire_and_fails_closed_per_slot() -> Result<()> {
        for format in [PartialFormat::I8, PartialFormat::I6] {
            check_ergo_epilogue(format, false)?;
        }
        check_ergo_epilogue(PartialFormat::I6, true)
    }

    fn check_ergo_epilogue(format: PartialFormat, reference: bool) -> Result<()> {
        use cuteafd_core::{spark_reply::SparkReplyFormats, SparkReplyFormat};
        use cuteafd_ffi::ergo::{Exl3RotPartial, PartialFormat, EXPERTS, HIDDEN, TOPK};
        use cuteafd_core::spark_reply::SparkReplyTransform;
        use cuteafd_loader_ergo::families::ergo::{replies::{ErgoPartialPolicy, ReplyInputs}, NativeSparkFormat};

        let make_entry = |format: PartialFormat, max_region_rows: usize| {
            let out_dtype = if format == PartialFormat::Bf16 { "bfloat16" } else { "uint8" };
            let out_shape = format!(
                "[region_rows,{TOPK},{}]",
                if format == PartialFormat::Bf16 { HIDDEN } else { format.row_bytes() }
            );
            serde_json::json!({
                "name": Exl3RotPartial::program_name(format),
                "op": "ergo_exl3_rot_partial",
                "pointers": [
                    {"name": "fc2", "dtype": "bfloat16", "shape": format!("[rows,{TOPK},{HIDDEN}]"), "role": "in"},
                    {"name": "svh", "dtype": "float16", "shape": format!("[local_experts,{HIDDEN}]"), "role": "in"},
                    {"name": "ids", "dtype": "int32", "shape": format!("[rows,{TOPK}]"), "role": "in"},
                    {"name": "expert_map", "dtype": "int32", "shape": "[experts]", "role": "in"},
                    {"name": "row_map", "dtype": "uint32", "shape": "[region_rows]", "role": "in"},
                    {"name": "out", "dtype": out_dtype, "shape": out_shape, "role": "out"},
                    {"name": "nonfinite_flag", "dtype": "uint32", "shape": "[1]", "role": "inout"},
                ],
                "scalars": [
                    {"name": "region_rows", "type": "int32"},
                    {"name": "rows", "type": "int32"},
                    {"name": "local_experts", "type": "int32"},
                    {"name": "experts", "type": "int32"},
                ],
                "scratch_bytes_at_capacity": {},
                "capacity_rows": 64,
                "geometry": {
                    "width": HIDDEN,
                    "topk": TOPK,
                    "format": format.record(),
                    "rotated": true,
                    "row_bytes": format.row_bytes(),
                    "fc2_dtype": "bf16",
                    "check_nonfinite": true,
                    "max_region_rows": max_region_rows,
                },
            })
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 256 << 20)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        library.cuda_set_device(0)?;
        let mut entries: Vec<_> = PartialFormat::ALL.into_iter().chain([PartialFormat::I6]).map(|f| make_entry(f, 64)).collect();
        let mut mean = make_entry(PartialFormat::I6, 64);
        mean["name"] = "ergo_exl3_rot_partial_i6_ref".into();
        mean["op"] = "ergo_exl3_rot_partial_ref".into();
        mean["geometry"]["reference"] = true.into();
        mean["geometry"]["gain_offset"] = 6404.into();
        mean["pointers"].as_array_mut().unwrap().insert(5, serde_json::json!({
            "name": "q", "dtype": "bfloat16", "shape": "[local_experts,8192]", "role": "in"
        }));
        entries.push(mean);
        fixture.register_programs(&library, &entries)?;
        for index in 0..entries.len() {
            fixture.register_reply(&library, index as u32, 7, b'p')?;
        }
        fixture.record_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({
            "programs": entries
        }))?;

        let resolve = |transform, spark_exl3| ErgoPartialPolicy::resolve(ReplyInputs {
            formats: SparkReplyFormats {
                prefill: Some(if format == PartialFormat::I6 { SparkReplyFormat::I6 } else { SparkReplyFormat::I8 }),
                decode: Some(SparkReplyFormat::Bf16),
            },
            transform: Some(transform),
            experts: NativeSparkFormat::Exl3,
            sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Ready,
            spark_exl3,
        });
        use cuteafd_core::ErgoSparkExl3Mode::{Grouped, Rank};
        let transform = if reference { SparkReplyTransform::Mean } else { SparkReplyTransform::Off };
        let policy = resolve(transform, Grouped)?;
        let decode_reply = crate::shared::experts::exl3::ergo::Reply::spark(policy, false);
        let prefill_reply = crate::shared::experts::exl3::ergo::Reply::spark(policy, true);
        // Referenced phases fail closed without the table.
        let referenced = crate::shared::experts::exl3::ergo::Reply::spark(resolve(SparkReplyTransform::Mean, Rank)?, true);
        assert!(PartialEpilogue::load_ergo(&library, &programs, 16, 1, referenced, None).is_err());

        // Exceeding compiled max_region_rows refuses at load time.
        assert!(PartialEpilogue::load_ergo(&library, &programs, 128, 1, decode_reply, None).is_err());

        // Exact device & pinned memory ledger receipts match ErgoPartialOwners down to 1 byte
        // (stamped with a test-private thread-local owner so parallel `PartialEpilogue::load*`
        // callers in other modules cannot perturb totals).
        const OWNER: &str = "test/ergo_checked_epilogue";
        use super::super::reply_ref::DirectionTable;
        let table = if reference {
            Some(DirectionTable {
                device: crate::shared::memory::DeviceAllocation::new(&library, 2 * DirectionTable::LAYER_BYTES,
                    crate::shared::memory::Tag::workspace("reply-ref/q"))?,
                layers: vec![3, 5], fingerprints: Vec::new(), sha256: String::new(),
            })
        } else { None };
        let planned = cuteafd_loader_ergo::placement::families::ergo::ReplyRefOwners::worker(policy, 6)?;
        let charged = planned.map(|owners| owners.q(2)).transpose()?.unwrap_or_default();
        let measured = table.as_ref().map_or(0, |table| table.device.raw_buffer().bytes);
        assert_eq!(charged, measured as u64);
        assert_eq!(owned_partial_bytes(OWNER), (0, 0));
        let mut epilogue = {
            let _owner = cuteafd_ffi::memory_ledger::owner(OWNER);
            PartialEpilogue::load_ergo(&library, &programs, 16, 3, prefill_reply, table.as_ref())?
        };
        epilogue.validate_layers(&[3, 5])?;
        if reference {
            assert!(epilogue.validate_layers(&[5, 3]).is_err());
            assert!(epilogue.validate_layers(&[3]).is_err());
        }
        let (used_dev, used_pin) = owned_partial_bytes(OWNER);
        let owners = ErgoPartialOwners::new(16, 3)?;
        assert_eq!(used_dev as u64, owners.device_bytes()?);
        assert_eq!(used_pin as u64, owners.pinned_bytes_total()?);
        assert_eq!(epilogue.slots(), 3);
        assert!(epilogue.requires_partial_requests());

        // Compressed phase refuses BF16 identity mode.
        let stream = library.cuda_stream_create()?;
        assert!(epilogue.initialize_identity(stream).is_err());

        // Pre-launch validation refuses a mismatched integer format, partial_reference (#573), wrong fc2_dtype, wrong phase format, and >capacity.
        let valid_plan = prefill_reply.wire(4)?;
        epilogue.validate_request_before_launch(&valid_plan, 4, reference, PartialFc2Dtype::Bf16)?;
        assert!(epilogue.validate_request_before_launch(&valid_plan, 4, !reference, PartialFc2Dtype::Bf16).is_err());
        assert!(epilogue.validate_request_before_launch(&valid_plan, 4, reference, PartialFc2Dtype::Fp16).is_err());
        assert!(epilogue.validate_request_before_launch(
            &PartialReplyPlan { wide: if format == PartialFormat::I6 { PartialWire::I8 } else { PartialWire::I6 }, regions: vec![1; 4] },
            4, reference, PartialFc2Dtype::Bf16,
        ).is_err());
        assert!(epilogue.validate_request_before_launch(&decode_reply.wire(4)?, 4, reference, PartialFc2Dtype::Bf16).is_err());
        assert!(epilogue.validate_request_before_launch(&prefill_reply.wire(20)?, 20, reference, PartialFc2Dtype::Bf16).is_err());

        // Per-FIFO-slot launch + completion-status protocol:
        // allocate real device backing on stub device 0 so operand/alias validation passes.
        let fc2 = crate::shared::memory::DeviceAllocation::new(&library, 4 * TOPK * HIDDEN * 2, crate::shared::memory::Tag::workspace("test/fc2"))?;
        library.copy_h2d(fc2.buffer, &7u32.to_le_bytes())?;
        let svh = crate::shared::memory::DeviceAllocation::new(&library, EXPERTS * HIDDEN * 2, crate::shared::memory::Tag::workspace("test/svh"))?;
        let ids = crate::shared::memory::DeviceAllocation::new(&library, 4 * TOPK * 4, crate::shared::memory::Tag::workspace("test/ids"))?;
        let expert_map = crate::shared::memory::DeviceAllocation::new(&library, EXPERTS * 4, crate::shared::memory::Tag::workspace("test/emap"))?;
        let out = crate::shared::memory::DeviceAllocation::new(&library, 4 * TOPK * format.row_bytes(), crate::shared::memory::Tag::workspace("test/out"))?;
        let sources = super::super::execution::PartialSources {
            fc2: fc2.buffer,
            fc2_dtype: PartialFc2Dtype::Bf16,
            svh: svh.buffer,
            expert_map: expert_map.buffer,
            local_experts: EXPERTS,
            experts: EXPERTS,
        };

        // Launch all 3 independent FIFO slots (0, 1, 2).
        for slot in 0..3 {
            // SAFETY: distinct allocated device buffers live through stream sync below.
            unsafe {
                epilogue.launch_slot(
                    slot, slot % 2, &valid_plan, 4, TOPK, HIDDEN, reference, sources, ids.buffer, out.buffer, stream,
                )?;
            }
        }
        // Verify the phase ABI with distinct per-slot nonfinite_flag addresses and 4 scalars.
        let launches = fixture.program_launches(&library)?;
        assert_eq!(launches.len(), 3);
        let flag = 6 + usize::from(reference);
        let flag_base = launches[0].ptrs[flag];
        for (slot, launch) in launches.iter().enumerate() {
            assert_eq!(launch.ptrs.len(), flag + 1);
            assert_eq!(launch.ptrs[0], fc2.buffer.ptr as usize);
            assert_eq!(launch.ptrs[1], svh.buffer.ptr as usize);
            assert_eq!(launch.ptrs[2], ids.buffer.ptr as usize);
            assert_eq!(launch.ptrs[3], expert_map.buffer.ptr as usize);
            if let Some(table) = &table {
                assert_eq!(launch.ptrs[5], table.layer(slot % 2)?.ptr as usize);
            }
            assert_eq!(launch.ptrs[flag - 1], out.buffer.ptr as usize);
            assert_eq!(launch.ptrs[flag], flag_base + slot * 4);
            assert_eq!(launch.scalars, vec![4, 4, EXPERTS as u64, EXPERTS as u64]);
        }
        // Re-launching an unchecked slot is refused.
        assert!(unsafe {
            epilogue.launch_slot(
                0, 0, &valid_plan, 4, TOPK, HIDDEN, reference, sources, ids.buffer, out.buffer, stream,
            )
        }.is_err());

        // Inject non-finite status flag = 1 into FIFO slot 1 only (simulating kernel-detected NaN/Inf).
        if let Mode::ErgoChecked { nonfinite_status, .. } = &mut epilogue.mode {
            nonfinite_status.bytes_mut()[4..8].copy_from_slice(&1u32.to_le_bytes());
        }

        // Slot 0 succeeds cleanly; slot 1 fails closed with typed ErgoPartialError::NonFinite;
        // slot 2 remains independent and succeeds cleanly.
        epilogue.check_completed_slot(0, 100, 1, 4)?;
        let err = epilogue.check_completed_slot(1, 101, 2, 4).unwrap_err();
        assert_eq!(
            err.downcast_ref::<ErgoPartialError>(),
            Some(&ErgoPartialError::NonFinite {
                flag: 1,
                slot: 1,
                request_id: 101,
                layer: 2,
                rows: 4,
            })
        );
        epilogue.check_completed_slot(2, 102, 3, 4)?;
        // Double-checking a completed slot is refused.
        assert!(epilogue.check_completed_slot(0, 100, 1, 4).is_err());

        unsafe { library.cuda_stream_destroy(stream)?; }
        Ok(())
    }
}
