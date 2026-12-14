//! Admitted K1 workspace: graph-visible routing storage never moves.
use super::{view, Exlr8PrefillActivations, Exlr8Weights};
use crate::shared::memory::DeviceAllocation;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, ProgramSpec, Programs, Scalar};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader::plan::exlr8::residency::ExpertSet;
use std::ffi::c_void;
use cuteafd_ffi::exlr8::KernelFamily;
use cuteafd_loader::plan::exlr8::ExecutionVariant;

const DECODE_CAPACITY: usize = cuteafd_core::expert_geometry::EXLR8_EXECUTION_ROWS;

/// Measured first decode row at which the 64-row grouped instance beats the
/// compact-unit routed serving core, keyed on runtime compute capability and
/// this rank's owned units per expert, never on the SM count.
///
/// Anchors on GB10, one interleaved session per width (rank 0, random and
/// realistic routes, medians of three): TP6 (three owned units) keeps the
/// routed core through 8 rows (1.22-1.26x over K1 against 1.17-1.20x for the
/// grouped instance) and switches at 16 (grouped 1.24-1.28x against
/// 1.12-1.14x); TP4 (four owned units) is a 1-2% tie at 8 rows and the
/// grouped instance leads by 4-8% from 16 rows on.
///
/// Widths outside those anchors take the nearest measured one: two owned
/// units take the three-unit threshold and five or more take the four-unit
/// threshold. A narrow rank wastes more of a fixed grid, which argues for a
/// later switch below four units, so the nearest anchor stays conservative.
/// SM120 TP2 (eight owned units): the routed core wins at every measured row
/// from 8 through 64 (1.042-1.303x); all live rows 1..64 are bit-exact. Keep
/// the grouped switch outside decode capacity. Other widths retain GB10 policy.
pub fn grouped_decode_from_row(unit_limit: usize, capability: (i32, i32)) -> usize {
    if capability == (12, 0) && unit_limit == 8 { DECODE_CAPACITY + 1 }
    else if unit_limit <= 3 { 16 } else { 8 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    /// Shared-expert serving kernel: one K1 launch over all units.
    SharedDecode,
    /// Routed decode below the grouped threshold: the compact-unit routed
    /// serving core, whose grids and scratch cover only this rank's owned
    /// units.
    DecodeCompact,
    /// 64-row grouped instance with F32 FC2 partials: bit-identical to K1.
    DecodeGrouped,
    /// 4096-row grouped prefill.
    Prefill,
    Segments,
}


impl Variant {
    fn owned_units(self) -> bool { self != Self::SharedDecode }
    fn unit_tables(self) -> bool { matches!(self, Self::DecodeGrouped | Self::Prefill | Self::Segments) }
}

fn program_names(
    family: KernelFamily,
    set: ExpertSet,
    variant: Variant,
    activations: Exlr8PrefillActivations,
) -> (&'static str, &'static str) {
    let variant = if set == ExpertSet::Shared { ExecutionVariant::SharedDecode } else {
        match variant {
            Variant::SharedDecode => ExecutionVariant::SharedDecode,
            Variant::DecodeCompact => ExecutionVariant::DecodeCompact,
            Variant::DecodeGrouped => ExecutionVariant::DecodeGrouped,
            Variant::Prefill => ExecutionVariant::Prefill,
            Variant::Segments => ExecutionVariant::Segments,
        }
    };
    (variant.program(family, activations), variant.group(family))
}

const K1_POINTERS: &[&str] = &[
    "x",
    "pointers",
    "bits",
    "group_expert",
    "route_slots",
    "route_group_lane",
    "route_weights",
    "fc1",
    "intermediate",
    "fc2",
    "signs_out",
    "output",
    "group_count",
];

fn pointers(set: ExpertSet, variant: Variant) -> Vec<&'static str> {
    let mut names = K1_POINTERS.to_vec();
    if variant == Variant::Segments { names[11] = "output_rows"; }
    if set == ExpertSet::Routed && variant.unit_tables() {
        names.extend(["unit_count", "unit_map"]);
    }
    names
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RoutingIdentity {
    addresses: [usize; 5],
    rows: usize,
    top_k: usize,
    max_groups: usize,
}

#[derive(Default)]
struct RoutingLifetime {
    captured: Option<RoutingIdentity>,
}
impl RoutingLifetime {
    fn check(&self, candidate: RoutingIdentity) -> Result<()> {
        ensure!(
            self.captured.is_none_or(|bound| bound == candidate),
            "EXLR8 routing storage or shape changed while a graph retains it"
        );
        Ok(())
    }
    fn capture(&mut self, identity: RoutingIdentity) -> Result<()> {
        self.check(identity)?;
        self.captured = Some(identity);
        Ok(())
    }
}

#[derive(Debug)]
struct Workspace {
    ranges: [(usize, usize); 11],
    bytes: usize,
    rows: usize,
    top_k: usize,
    max_groups: usize,
    hidden: usize,
    units: usize,
    unit_limit: usize,
    intermediate_bytes: usize,
    /// Owned-unit instance: FC1 (and, for grouped instances, the activation
    /// scratch) scale with `unit_limit`; the loader owns the exact sizing rule.
    compact: bool,
    /// Registers `unit_count`/`unit_map` and the `unit_limit` scalar.
    unit_tables: bool,
}
impl Workspace {
    fn plan(
        spec: &ProgramSpec,
        rows: usize,
        set: ExpertSet,
        variant: Variant,
        unit_limit: usize,
        activations: Exlr8PrefillActivations,
    ) -> Result<Self> {
        use cuteafd_loader::plan::exlr8::{execution_workspace, ExecutionVariant};
        let variant = match variant {
            Variant::SharedDecode => ExecutionVariant::SharedDecode,
            Variant::DecodeCompact => ExecutionVariant::DecodeCompact,
            Variant::DecodeGrouped => ExecutionVariant::DecodeGrouped,
            Variant::Prefill => ExecutionVariant::Prefill,
            Variant::Segments => ExecutionVariant::Segments,
        };
        let layout = execution_workspace(spec, rows, set, variant, unit_limit, activations)?;
        Ok(Self { ranges: layout.ranges, bytes: layout.bytes, rows: layout.rows,
            top_k: layout.top_k, max_groups: layout.max_groups, hidden: layout.hidden,
            units: layout.units, unit_limit: layout.unit_limit,
            intermediate_bytes: layout.intermediate_bytes, compact: layout.compact,
            unit_tables: layout.unit_tables })
    }
}

pub struct Exlr8Execution<'a> {
    group: Program<'a>,
    k1: Program<'a>,
    reply: Option<[Program<'a>; 2]>,
    reply_core: Option<Program<'a>>,
    reply_epilogue: Option<[Program<'a>; 2]>,
    // Private, fixed storage: no request can resize or replace captured pointers.
    arena: DeviceAllocation<'a>,
    layout: Workspace,
    routing: RoutingLifetime,
    intermediate_bytes: usize,
    cta_limit: i32,
    group_cta_limit: i32,
    l2_bytes: i32,
    set: ExpertSet,
}
impl<'a> Exlr8Execution<'a> {
    pub fn routed_hidden(programs: &'a Programs<'a>, family: KernelFamily) -> Result<usize> {
        let core = programs.program(family.program(cuteafd_ffi::exlr8::KernelKind::Routed),
            &pointers(ExpertSet::Routed, Variant::DecodeCompact))?;
        cuteafd_ffi::exlr8::validate(core.spec())?;
        usize::try_from(core.spec().geometry["hidden"].as_u64().context("EXLR8 hidden missing")?)
            .context("EXLR8 hidden exceeds address space")
    }

    pub fn shared_workspace_bytes(
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
    ) -> Result<usize> {
        Self::workspace_bytes_for(programs, family, rows, ExpertSet::Shared, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16)
    }

    /// Routed decode arena: the compact-unit serving core over owned units.
    pub fn decode_compact_workspace_bytes(
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        unit_limit: usize,
    ) -> Result<usize> {
        Self::workspace_bytes_for(programs, family, rows, ExpertSet::Routed, Variant::DecodeCompact,
            unit_limit, Exlr8PrefillActivations::A16)
    }

    pub fn workspace_bytes_with_limit(
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        set: ExpertSet,
        unit_limit: usize,
        activations: Exlr8PrefillActivations,
    ) -> Result<usize> {
        Self::workspace_bytes_for(programs, family, rows, set, Variant::Prefill, unit_limit, activations)
    }

    /// 64-row grouped decode arena; F32 FC2 partials keep it bit-identical to K1.
    pub fn decode_grouped_workspace_bytes(
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        unit_limit: usize,
    ) -> Result<usize> {
        Self::workspace_bytes_for(programs, family, rows, ExpertSet::Routed, Variant::DecodeGrouped,
            unit_limit, Exlr8PrefillActivations::A16)
    }

    fn workspace_bytes_for(
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        set: ExpertSet,
        variant: Variant,
        unit_limit: usize,
        activations: Exlr8PrefillActivations,
    ) -> Result<usize> {
        let core = programs.program(program_names(family, set, variant, activations).0,
            &pointers(set, variant))?;
        Ok(Workspace::plan(core.spec(), rows, set, variant, unit_limit, activations)?.bytes)
    }

    pub fn new_shared(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        available: usize,
    ) -> Result<Self> {
        Self::new_for(library, programs, family, rows, available, ExpertSet::Shared, Variant::SharedDecode,
            16, Exlr8PrefillActivations::A16)
    }

    pub fn new_decode_compact(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        available: usize,
        unit_limit: usize,
    ) -> Result<Self> {
        Self::new_for(library, programs, family, rows, available, ExpertSet::Routed,
            Variant::DecodeCompact, unit_limit, Exlr8PrefillActivations::A16)
    }

    pub fn new_with_limit(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        available: usize,
        set: ExpertSet,
        unit_limit: usize,
        activations: Exlr8PrefillActivations,
    ) -> Result<Self> {
        Self::new_for(library, programs, family, rows, available, set, Variant::Prefill, unit_limit, activations)
    }

    pub fn new_decode_grouped(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        available: usize,
        unit_limit: usize,
    ) -> Result<Self> {
        Self::new_for(library, programs, family, rows, available, ExpertSet::Routed, Variant::DecodeGrouped,
            unit_limit, Exlr8PrefillActivations::A16)
    }

    fn new_for(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        family: KernelFamily,
        rows: usize,
        available: usize,
        set: ExpertSet,
        variant: Variant,
        unit_limit: usize,
        activations: Exlr8PrefillActivations,
    ) -> Result<Self> {
        let (k1_name, group_name) = program_names(family, set, variant, activations);
        let k1 = programs.program(k1_name, &pointers(set, variant))?;
        let prefix = match family { KernelFamily::Glm => "exlr8", KernelFamily::GlmFlash => "exlr8_glmf" };
        let (reply, reply_core, reply_epilogue) = if variant != Variant::Segments && set == ExpertSet::Routed
            && programs.contains(&format!("{prefix}_a16_serving_core")) {
            if variant == Variant::DecodeCompact {
                let core = programs.program(&format!("{prefix}_a16_serving_core"), &pointers(set, variant))?;
                ensure!(core.spec().scratch == k1.spec().scratch && core.spec().scalar_kinds == k1.spec().scalar_kinds,
                    "EXLR8 core scratch or scalar ABI differs from BF16 producer");
                let bind = |format| programs.program(&format!("{prefix}_reply_{format}"),
                    &["route_group_lane", "route_weights", "fc2", "signs_out", "output", "group_count"]);
                (None, Some(core), Some([bind(1)?, bind(2)?]))
            } else {
                let bind = |format| -> Result<Program<'a>> {
                    let program = programs.program(&format!("{k1_name}_reply{format}"), &pointers(set, variant))?;
                    ensure!(program.spec().scratch == k1.spec().scratch
                        && program.spec().scalar_kinds == k1.spec().scalar_kinds,
                        "EXLR8 compressed producer changed scratch or scalar ABI");
                    Ok(program)
                };
                (Some([bind(1)?, bind(2)?]), None, None)
            }
        } else { (None, None, None) };
        let group = programs.program(
            group_name,
            &[
                "ids",
                if variant == Variant::Segments { "input_rows" } else { "x" },
                "signs_in",
                "group_expert",
                "route_slots",
                "route_group_lane",
                "group_count",
                "activation",
            ],
        )?;
        let layout = Workspace::plan(k1.spec(), rows, set, variant, unit_limit, activations)?;
        ensure!(
            group.spec().geometry["abi_version"] == 2
                && group.spec().geometry["top_k"] == k1.spec().geometry["top_k"]
                && group.spec().geometry["max_groups"] == k1.spec().geometry["max_groups"]
                && group.spec().geometry["hidden"] == k1.spec().geometry["hidden"]
                && group.spec().capacity_rows == k1.spec().capacity_rows
                && cuteafd_ffi::exlr8::group_rows(group.spec())?
                    == cuteafd_ffi::exlr8::group_rows(k1.spec())?
                && group.spec().geometry["input_format"] == match set {
                    ExpertSet::Routed => "fp8_k32",
                    ExpertSet::Shared => "bf16",
                }
                && group.spec().geometry["input_row_bytes"].as_u64()
                    == Some((layout.ranges[0].1 / rows) as u64),
            "EXLR8 grouping and K1 geometry differ"
        );
        ensure!(
            layout.bytes <= available,
            "EXLR8 workspace exceeds admitted device bytes"
        );
        let intermediate_bytes = layout.intermediate_bytes;
        let sms = i32::try_from(library.sm_count()?)?;
        let limit = |spec: &ProgramSpec| -> Result<i32> {
            let ctas = i32::try_from(spec.geometry["ctas_per_sm"].as_u64().context("CTA hint")?)?;
            ensure!((1..=32).contains(&ctas) && sms > 0, "invalid runtime CTA geometry");
            sms.checked_mul(ctas).context("CTA limit overflow")
        };
        let cta_limit = limit(k1.spec())?;
        let group_cta_limit = limit(group.spec())?;
        let l2_bytes = i32::try_from(library.l2_cache_bytes()?).context("EXLR8 runtime L2 exceeds int32")?;
        ensure!(l2_bytes > 0, "EXLR8 runtime L2 must be positive");
        let arena = DeviceAllocation::new(library, layout.bytes, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/exlr8"))?;
        Ok(Self {
            group,
            k1,
            reply, reply_core, reply_epilogue,
            arena,
            layout,
            routing: RoutingLifetime::default(),
            intermediate_bytes,
            cta_limit,
            group_cta_limit,
            l2_bytes,
            set,
        })
    }
    /// Census retained storage and the actual kernel bindings, not forecast records.
    pub fn workspace_receipts(&self, prefix: &str,
        location: cuteafd_loader::placement::planner::Location, physical_device: i32,
        lifetime: cuteafd_loader::placement::planner::Lifetime)
        -> Result<Vec<cuteafd_loader::placement::planner::Receipt>> {
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader::placement::planner::{Allocation, Domain, Receipt, View};
        ensure!(!prefix.is_empty() && location.domain == Domain::Device,
            "invalid EXLR8 workspace census identity");
        let arena = self.arena.buffer;
        let receipt = |name: &str, buffer: CuteafdDeviceBuffer| -> Result<Receipt> {
            ensure!(buffer.device_id == physical_device && !buffer.ptr.is_null() && buffer.bytes > 0,
                "EXLR8 workspace has wrong physical device or empty buffer");
            let mut allocation = Allocation::buffer(format!("{prefix}.{name}"), location,
                u64::try_from(buffer.bytes)?, lifetime, Category::Workspace, "EXLR8 expert workspace");
            allocation.alignment = 256;
            Ok(Receipt { allocation, address: buffer.ptr as u64 })
        };
        let mut out = vec![receipt("arena", arena)?];
        let mut binding = |name: &str, buffer: CuteafdDeviceBuffer| -> Result<()> {
            let mut actual = receipt(name, buffer)?;
            let offset = (buffer.ptr as usize).checked_sub(arena.ptr as usize)
                .context("EXLR8 workspace binding precedes physical owner")?;
            ensure!(offset.checked_add(buffer.bytes).is_some_and(|end| end <= arena.bytes),
                "EXLR8 workspace binding exceeds physical owner");
            actual.allocation.view = Some(View { backing: format!("{prefix}.arena"), offset: u64::try_from(offset)? });
            out.push(actual);
            Ok(())
        };
        for (name, index) in [("input", 0), ("ids", 1), ("route_weights", 2), ("output", 3),
            ("group_expert", 4), ("route_slots", 5), ("route_group_lane", 6), ("group_count", 7),
            ("fc1", 8), ("intermediate_fc2", 9), ("rotated", 10)] {
            binding(name, self.buffer(index)?)?;
        }
        let combined = self.buffer(9)?;
        binding("intermediate", view(combined, 0, self.intermediate_bytes)?)?;
        binding("fc2", view(combined, self.intermediate_bytes,
            combined.bytes.checked_sub(self.intermediate_bytes).context("EXLR8 FC2 split exceeds buffer")?)?)?;
        Ok(out)
    }

    fn buffer(&self, index: usize) -> Result<CuteafdDeviceBuffer> {
        let (offset, bytes) = self.layout.ranges[index];
        view(self.arena.buffer, offset, bytes)
    }
    fn identity(&self) -> Result<RoutingIdentity> {
        Ok(RoutingIdentity {
            addresses: [
                self.buffer(4)?.ptr as usize,
                self.buffer(5)?.ptr as usize,
                self.buffer(6)?.ptr as usize,
                self.buffer(7)?.ptr as usize,
                self.buffer(10)?.ptr as usize,
            ],
            rows: self.layout.rows,
            top_k: self.layout.top_k,
            max_groups: self.layout.max_groups,
        })
    }
    /// Called before capture. Retain this owner until every graph is destroyed
    /// and queued replay work has drained; binding or shape changes are refused.
    pub fn seal_graph_storage(&mut self) -> Result<()> {
        self.routing.capture(self.identity()?)
    }
    pub fn input(&self) -> Result<CuteafdDeviceBuffer> {
        self.buffer(0)
    }
    pub fn ids(&self) -> Result<CuteafdDeviceBuffer> {
        self.buffer(1)
    }
    pub fn route_weights(&self) -> Result<CuteafdDeviceBuffer> {
        self.buffer(2)
    }
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        self.buffer(3)
    }

    /// # Safety
    /// Inputs and weights are retained on this device until the caller drains
    /// `stream`. The caller also retains this workspace through graph replay.
    pub unsafe fn run(
        &self,
        weights: &Exlr8Weights<'_>,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: inherited retained workspace/weights contract; BF16 keeps its original producer.
        unsafe { self.run_to(weights, rows, None, None, stream) }
    }

    /// # Safety
    /// As `run`, with an exclusive registered reply slot retained through the unit fence.
    pub unsafe fn run_reply(&self, weights: &Exlr8Weights<'_>, rows: usize,
        dtype: cuteafd_transport::ExpertV2Dtype, output: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        let hidden = self.layout.hidden;
        let (index, stride) = match dtype {
            cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32 => (0, hidden + hidden / 32),
            cuteafd_transport::ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 => (1, hidden / 2 + hidden / 16),
            _ => anyhow::bail!("EXLR8 fused reply requires compressed output"),
        };
        ensure!(self.set == ExpertSet::Routed && !output.ptr.is_null() && output.ptr as usize % 16 == 0
            && output.device_id == self.arena.buffer.device_id
            && output.bytes >= rows.checked_mul(stride).context("EXLR8 reply extent overflow")?,
            "EXLR8 fused reply buffer mismatch");
        // SAFETY: checked exclusive output, same retained sources as the BF16 path.
        unsafe { self.run_to(weights, rows, Some((index, output)), None, stream) }
    }

    pub fn segment_workspace_bytes(programs: &'a Programs<'a>, family: KernelFamily,
        rows: usize, unit_limit: usize, activations: Exlr8PrefillActivations) -> Result<usize> {
        Self::workspace_bytes_for(programs, family, rows, ExpertSet::Routed, Variant::Segments, unit_limit, activations)
    }

    pub fn new_segments(library: &'a NativeLibrary, programs: &'a Programs<'a>, family: KernelFamily,
        rows: usize, available: usize, unit_limit: usize, activations: Exlr8PrefillActivations) -> Result<Self> {
        Self::new_for(library, programs, family, rows, available, ExpertSet::Routed, Variant::Segments, unit_limit, activations)
    }

    /// # Safety
    /// Caller retains row tables, staged routes, weights and workspace until every member fence.
    pub unsafe fn run_segments(&self, weights: &Exlr8Weights<'_>, wave: &super::super::execution::waves::Wave<'_>,
        stream: *mut c_void) -> Result<()> {
        // SAFETY: retained row tables and arena views match the validated segment ABI.
        unsafe {
            self.group.launch(&[wave.ids.ptr, wave.input.ptr, weights.signs(false)?.ptr,
                self.buffer(4)?.ptr, self.buffer(5)?.ptr, self.buffer(6)?.ptr, self.buffer(7)?.ptr, self.buffer(10)?.ptr],
                &[Scalar::I32(wave.rows.try_into()?), Scalar::I32(self.group_cta_limit)], stream)?;
            let intermediate = view(self.buffer(9)?, 0, self.intermediate_bytes)?;
            let fc2 = view(self.buffer(9)?, self.intermediate_bytes, self.buffer(9)?.bytes - self.intermediate_bytes)?;
            let units = weights.compact()?;
            self.k1.launch(&[self.buffer(10)?.ptr, weights.pointers()?.ptr, weights.bits()?.ptr,
                self.buffer(4)?.ptr, self.buffer(5)?.ptr, self.buffer(6)?.ptr, wave.weights.ptr, self.buffer(8)?.ptr,
                intermediate.ptr, fc2.ptr, weights.signs(true)?.ptr, wave.output.ptr, self.buffer(7)?.ptr,
                units[0].ptr, units[1].ptr],
                &[Scalar::I32(wave.rows.try_into()?), Scalar::I32(self.cta_limit), Scalar::I32(self.layout.unit_limit.try_into()?),
                    Scalar::I32(self.l2_bytes)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// The caller retains the staged input and route buffers, weights, workspace
    /// and stream through the unit's completion fence.
    pub unsafe fn run_staged(&self, weights: &Exlr8Weights<'_>, rows: usize,
        inputs: [CuteafdDeviceBuffer; 3], stream: *mut c_void) -> Result<()> {
        let row = self.layout.hidden * 33 / 32;
        ensure!(inputs[0].bytes >= rows * row && inputs[1].bytes >= rows * self.layout.top_k * 4
            && inputs[2].bytes >= rows * self.layout.top_k * 4, "EXLR8 staged input extent too small");
        // SAFETY: forwarded retained-input contract; ordinary kernels use these pointer overrides.
        unsafe { self.run_to(weights, rows, None, Some(inputs), stream) }
    }

    unsafe fn run_to(&self, weights: &Exlr8Weights<'_>, rows: usize,
        reply: Option<(usize, CuteafdDeviceBuffer)>, inputs: Option<[CuteafdDeviceBuffer; 3]>, stream: *mut c_void) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.layout.rows,
            "EXLR8 live rows exceed admission"
        );
        ensure!(
            weights.layout.hidden == self.layout.hidden
                && weights.layout.units == self.layout.units
                && weights.layout.set == self.set,
            "EXLR8 weights and workspace geometry differ"
        );
        ensure!(
            self.group.spec().geometry["experts"].as_u64() == Some(weights.layout.experts as u64),
            "EXLR8 grouping expert count differs from residency"
        );
        self.routing.check(self.identity()?)?;
        let mut buffers = [
            self.buffer(0)?,
            self.buffer(1)?,
            self.buffer(2)?,
            self.buffer(3)?,
            self.buffer(4)?,
            self.buffer(5)?,
            self.buffer(6)?,
            self.buffer(7)?,
            self.buffer(8)?,
            self.buffer(9)?,
            self.buffer(10)?,
        ];
        if let Some(inputs) = inputs { buffers[..3].copy_from_slice(&inputs); }
        let p = |i: usize| buffers[i].ptr;
        let intermediate = view(buffers[9], 0, self.intermediate_bytes)?;
        let fc2 = view(
            buffers[9],
            self.intermediate_bytes,
            buffers[9].bytes - self.intermediate_bytes,
        )?;
        ensure!(!self.layout.compact
                || weights.layout.compact_unit_limit() <= self.layout.unit_limit,
            "EXLR8 layer ownership exceeds compact arena stride");
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.cta_limit),
            Scalar::I32(self.layout.unit_limit as i32), Scalar::I32(self.l2_bytes)];
        let mut operands = [p(10), weights.pointers()?.ptr, weights.bits()?.ptr,
            p(4), p(5), p(6), p(2), p(8), intermediate.ptr, fc2.ptr,
            weights.signs(true)?.ptr, p(3), p(7), std::ptr::null_mut(), std::ptr::null_mut()];
        if self.layout.unit_tables {
            operands[13..].copy_from_slice(&weights.compact()?.map(|buffer| buffer.ptr));
        }
        // SAFETY: private admitted arena views retain the manifest's exact sizes;
        // weights own all referenced descriptors, and caller retains the stream.
        unsafe {
            self.group.launch(
                &[p(1), p(0), weights.signs(false)?.ptr, p(4), p(5), p(6), p(7), p(10)],
                &[Scalar::I32(rows as i32), Scalar::I32(self.group_cta_limit)],
                stream,
            )?;
            let producer = if let Some((index, output)) = reply {
                operands[11] = output.ptr;
                match &self.reply {
                    Some(programs) => &programs[index],
                    None => self.reply_core.as_ref().context("missing EXLR8 reply core")?,
                }
            } else { &self.k1 };
            producer.launch(&operands[..if self.layout.unit_tables { 15 } else { 13 }],
                &scalars[..if self.layout.unit_tables { 4 } else { 2 }], stream)?;
            if let (Some((index, output)), Some(epilogues)) = (reply, &self.reply_epilogue) {
                epilogues[index].launch(&[p(6), p(2), fc2.ptr, weights.signs(true)?.ptr, output.ptr, p(7)],
                    &scalars[..2], stream)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared_spec() -> ProgramSpec {
        ProgramSpec {
            name: program_names(KernelFamily::Glm, ExpertSet::Shared, Variant::SharedDecode,
                Exlr8PrefillActivations::A16).0.into(),
            pointers: K1_POINTERS.iter().map(|name| (*name).into()).collect(),
            scalar_kinds: b"ii".to_vec(),
            scratch: [
                ("fc1".into(), 4 * 16 * 2 * 6 * 16 * 128 * 4),
                ("intermediate".into(), 4 * 16 * 16 * 128 * 2),
                ("fc2".into(), 4 * 16 * 6144 * 4),
            ]
            .into(),
            capacity_rows: 64,
            geometry: serde_json::json!({"abi_version": 3, "hidden": 6144, "units": 16,
                "top_k": 1, "max_groups": 4, "max_rows": 64,
                "split_k_blocks": 8, "fc1_splits": 6, "ctas_per_sm": 4}),
        }
    }

    /// The routed decode core: the plain serving ABI over owned-unit scratch.
    fn compact_spec() -> ProgramSpec {
        let mut spec = shared_spec();
        spec.name = program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::DecodeCompact,
            Exlr8PrefillActivations::A16).0.into();
        spec.pointers = pointers(ExpertSet::Routed, Variant::DecodeCompact)
            .into_iter().map(String::from).collect();
        assert_eq!(spec.pointers.len(), 13);
        assert_eq!(spec.scalar_kinds, b"ii");
        spec.geometry["top_k"] = serde_json::json!(8);
        spec.geometry["max_groups"] = serde_json::json!(512);
        spec.geometry["serving_variant"] = serde_json::json!("k1_k23_coalesced");
        spec.scratch = [
            ("fc1".into(), 512 * 16 * 2 * 6 * 16 * 128 * 4),
            ("intermediate".into(), 512 * 16 * 16 * 128 * 2),
            ("fc2".into(), 512 * 16 * 6144 * 4),
        ]
        .into();
        spec
    }

    /// The shipped 64-row grouped instance: 16-row groups, F32 FC2 partials.
    fn grouped64_spec() -> ProgramSpec {
        let mut spec = compact_spec();
        spec.name = program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::DecodeGrouped,
            Exlr8PrefillActivations::A16).0.into();
        spec.pointers = pointers(ExpertSet::Routed, Variant::DecodeGrouped)
            .into_iter().map(String::from).collect();
        spec.scalar_kinds = b"iiii".to_vec();
        spec.geometry.as_object_mut().unwrap().remove("serving_variant");
        spec.geometry["group_rows"] = serde_json::json!(cuteafd_ffi::exlr8::COMPACT_GROUP_ROWS);
        spec.geometry["fc2_partials"] = serde_json::json!("f32");
        spec.geometry["ctas_per_sm"] = serde_json::json!(2);
        spec
    }

    #[test]
    fn decode_dispatch_switches_to_grouped_on_the_measured_owned_unit_anchor() {
        for capability in [(12, 1), (11, 0), (13, 0)] {
            assert_eq!(grouped_decode_from_row(1, capability), 16);
            assert_eq!(grouped_decode_from_row(3, capability), 16);
            assert_eq!(grouped_decode_from_row(4, capability), 8);
            assert_eq!(grouped_decode_from_row(8, capability), 8);
        }
        for units in 1..=16 {
            let expected = if units == 8 { DECODE_CAPACITY + 1 } else if units <= 3 { 16 } else { 8 };
            assert_eq!(grouped_decode_from_row(units, (12, 0)), expected);
        }
        for rows in 1..=DECODE_CAPACITY {
            assert!(rows < grouped_decode_from_row(8, (12, 0)));
        }
        for variant in [Variant::DecodeCompact, Variant::DecodeGrouped] {
            assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, variant,
                Exlr8PrefillActivations::A16).1, "exlr8_group");
        }
        assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::DecodeCompact,
            Exlr8PrefillActivations::A16).0, "exlr8_a16_serving");
        assert!(!Variant::DecodeCompact.unit_tables() && Variant::DecodeCompact.owned_units());
        assert!(Variant::DecodeGrouped.unit_tables() && Variant::Prefill.unit_tables());
    }

    #[test]
    fn exlr8_shared_workspace_keeps_exact_aligned_admission() {
        let spec = shared_spec();
        let wide = Workspace::plan(&spec, 64, ExpertSet::Shared, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16).unwrap();
        let single = Workspace::plan(&spec, 1, ExpertSet::Shared, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16).unwrap();
        for layout in [&single, &wide] {
            let mut end = 0;
            for (offset, bytes) in layout.ranges {
                assert_eq!(offset % 256, 0);
                assert!(offset >= end);
                end = offset + bytes;
            }
            assert_eq!(layout.bytes, end);
        }
        assert_eq!(single.ranges[8].1, wide.ranges[8].1);
        assert_eq!(single.ranges[9].1, wide.ranges[9].1);
        assert_eq!(single.ranges[0].1 * 64, wide.ranges[0].1);
        assert_eq!(single.ranges[3].1 * 64, wide.ranges[3].1);
        assert_eq!(single.ranges[10].1 * 64, wide.ranges[10].1);
        assert_eq!(wide.ranges[3].1, 64 * 6144 * 2);
        assert_eq!(wide.ranges[10].1, 64 * 6144 * 2);
        assert_eq!(wide.ranges[0].1, 64 * 12288);
        let mut stale = spec.clone();
        stale.geometry["abi_version"] = serde_json::json!(2);
        assert!(Workspace::plan(&stale, 64, ExpertSet::Shared, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16).is_err());
        assert!(Workspace::plan(&spec, 0, ExpertSet::Shared, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16).is_err());
        assert!(Workspace::plan(&spec, 65, ExpertSet::Shared, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16).is_err());
        assert!(Workspace::plan(&spec, 64, ExpertSet::Routed, Variant::SharedDecode, 16,
            Exlr8PrefillActivations::A16).is_err());
    }

    #[test]
    fn compact_decode_instances_share_streams_and_scale_scratch_with_owned_units() {
        let compact = compact_spec();
        let grouped = grouped64_spec();
        for rows in [1, 4, 17, 64] {
            let full = Workspace::plan(&grouped, rows, ExpertSet::Routed, Variant::DecodeGrouped,
                16, Exlr8PrefillActivations::A16).unwrap();
            let owned = Workspace::plan(&grouped, rows, ExpertSet::Routed, Variant::DecodeGrouped,
                3, Exlr8PrefillActivations::A16).unwrap();
            assert!(full.compact && owned.compact && owned.unit_limit == 3);
            // fc1 and the activation scratch follow owned units; FC2 keeps the
            // full group capacity exactly as K1's arena does.
            assert_eq!(owned.ranges[8].1 * 16, full.ranges[8].1 * 3);
            assert_eq!(owned.intermediate_bytes * 16, full.intermediate_bytes * 3);
            assert_eq!(owned.ranges[9].1 - owned.intermediate_bytes,
                full.ranges[9].1 - full.intermediate_bytes);
            assert!(owned.bytes < full.bytes);
            assert_eq!(full.ranges[4].1, 512 * 4);
            assert_eq!(full.ranges[5].1, 512 * 16 * 4);
            assert_eq!(full.ranges[0].1, rows * 6336);
            // The routed decode core admits the same streams and owned-unit FC1
            // scratch as the grouped instance at the same rows, without the
            // unit tables; its activation scratch keeps the global unit stride
            // its kernels address.
            let routed = Workspace::plan(&compact, rows, ExpertSet::Routed,
                Variant::DecodeCompact, 3, Exlr8PrefillActivations::A16).unwrap();
            assert!(routed.compact && !routed.unit_tables && routed.unit_limit == 3);
            assert_eq!(routed.ranges[..9], owned.ranges[..9]);
            assert_eq!(routed.intermediate_bytes, full.intermediate_bytes);
            assert_eq!(routed.ranges[9].1, full.ranges[9].1);
            assert!(routed.bytes > owned.bytes && routed.bytes < full.bytes);
        }
        for rows in [0, 65] {
            assert!(Workspace::plan(&grouped, rows, ExpertSet::Routed, Variant::DecodeGrouped,
                3, Exlr8PrefillActivations::A16).is_err());
            assert!(Workspace::plan(&compact, rows, ExpertSet::Routed, Variant::DecodeCompact,
                3, Exlr8PrefillActivations::A16).is_err());
        }
        let mut missing_partials = grouped.clone();
        missing_partials.geometry["fc2_partials"] = serde_json::json!("f16");
        assert!(Workspace::plan(&missing_partials, 64, ExpertSet::Routed,
            Variant::DecodeGrouped, 3, Exlr8PrefillActivations::A16).is_err());
        // Neither decode instance accepts the other's program.
        assert!(Workspace::plan(&compact, 64, ExpertSet::Routed,
            Variant::DecodeGrouped, 3, Exlr8PrefillActivations::A16).is_err());
        assert!(Workspace::plan(&grouped, 64, ExpertSet::Routed,
            Variant::DecodeCompact, 3, Exlr8PrefillActivations::A16).is_err());
        // The shared set never admits a routed decode variant.
        assert!(Workspace::plan(&compact, 64, ExpertSet::Shared,
            Variant::DecodeCompact, 3, Exlr8PrefillActivations::A16).is_err());
    }

    /// Highest byte each decode kernel addresses in FC1 and in the activation
    /// `intermediate`, as the fork's kernels index them (475ceec6 `exlr8.py`
    /// `Exlr8RoutedServingKernel`, `exlr8_grouped.py`): the routed core stores
    /// FC1 by live owned-unit task (`task < live_units * 2 * splits`) but the
    /// activation write and FC2 read use `(group * units + unit)` over all
    /// global units; the grouped instance uses `group * unit_limit + local`.
    fn decode_scratch_extent(variant: Variant, groups: usize, live_units: usize,
        unit_limit: usize, last_global_unit: usize) -> (usize, usize) {
        const TILE_F32: usize = 16 * 128 * 4;
        const TILE_F16: usize = 16 * 128 * 2;
        let (units, splits) = (16, 6);
        let fc1 = live_units * 2 * splits * TILE_F32;
        let intermediate = match variant {
            Variant::DecodeCompact => ((groups - 1) * units + last_global_unit + 1) * TILE_F16,
            Variant::DecodeGrouped => groups * unit_limit * TILE_F16,
            _ => unreachable!(),
        };
        (fc1, intermediate)
    }

    #[test]
    fn decode_arenas_cover_every_tp4_and_tp6_owned_unit_kernel_address() {
        // Fails before the fix: the routed core's activation scratch was cut to
        // three owned units at TP6, so 96+ live groups (rows 12-15 below the
        // 16-row grouped switch) wrote over FC2 partials and the next layer's
        // router saw a non-finite gate weight.
        let compact = compact_spec();
        let grouped = grouped64_spec();
        for (world, unit_limit, capability) in [
            (4usize, 4usize, (12, 1)), (6, 3, (12, 1)), (6, 2, (12, 1)),
            (2, 8, (12, 0)),
        ] {
            let switch = grouped_decode_from_row(unit_limit, capability);
            for rows in 1..=64usize {
                let variant = if rows >= switch { Variant::DecodeGrouped } else { Variant::DecodeCompact };
                let spec = if variant == Variant::DecodeGrouped { &grouped } else { &compact };
                let layout = Workspace::plan(spec, 64, ExpertSet::Routed, variant, unit_limit,
                    Exlr8PrefillActivations::A16).unwrap();
                // Distinct experts per route: the most groups this row count makes,
                // each owning `unit_limit` units up to the highest global unit.
                let groups = (rows * 8).min(512);
                let (fc1, intermediate) = decode_scratch_extent(variant, groups,
                    groups * unit_limit, unit_limit, 15);
                assert!(fc1 <= layout.ranges[8].1,
                    "TP{world} u={unit_limit} rows={rows}: FC1 {fc1} > {}", layout.ranges[8].1);
                assert!(intermediate <= layout.intermediate_bytes,
                    "TP{world} u={unit_limit} rows={rows} {variant:?}: intermediate {intermediate} > {}",
                    layout.intermediate_bytes);
            }
        }
    }

    #[test]
    fn grouped_workspace_uses_wide_route_slots_without_changing_decode() {
        let mut grouped = compact_spec();
        grouped.name = program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::Prefill,
            Exlr8PrefillActivations::A16).0.into();
        grouped.capacity_rows = 4096;
        grouped.pointers = pointers(ExpertSet::Routed, Variant::Prefill)
            .into_iter().map(String::from).collect();
        grouped.scalar_kinds = b"iiii".to_vec();
        grouped.geometry["max_rows"] = serde_json::json!(4096);
        grouped.geometry["group_rows"] = serde_json::json!(64);
        grouped.geometry.as_object_mut().unwrap().remove("serving_variant");
        grouped.geometry["ctas_per_sm"] = serde_json::json!(2);
        for bytes in grouped.scratch.values_mut() { *bytes *= 4; }
        for rows in [65, 128, 4095, 4096] {
            let workspace = Workspace::plan(&grouped, rows, ExpertSet::Routed, Variant::Prefill,
                16, Exlr8PrefillActivations::A16).unwrap();
            let compact = Workspace::plan(&grouped, rows, ExpertSet::Routed, Variant::Prefill,
                3, Exlr8PrefillActivations::A16).unwrap();
            assert_eq!(compact.ranges[8].1 * 16, workspace.ranges[8].1 * 3);
            assert_eq!(compact.intermediate_bytes * 16, workspace.intermediate_bytes * 3);
            assert!(compact.bytes < workspace.bytes);
            assert_eq!(workspace.ranges[5].1, 512 * 64 * 4);
            assert_eq!(workspace.ranges[0].1, rows * 6336);
            assert_eq!(workspace.ranges[10].1, rows * 6144 * 2);
            assert!(Workspace::plan(&grouped, rows, ExpertSet::Routed, Variant::Prefill, 16,
                Exlr8PrefillActivations::A8).is_err());
            let mut grouped_a8 = grouped.clone();
            grouped_a8.name = program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::Prefill,
                Exlr8PrefillActivations::A8).0.into();
            grouped_a8.geometry["activations"] = serde_json::json!("a8");
            let workspace_a8 = Workspace::plan(&grouped_a8, rows, ExpertSet::Routed,
                Variant::Prefill, 16, Exlr8PrefillActivations::A8).unwrap();
            assert_eq!(workspace_a8.bytes, workspace.bytes);
            assert!(Workspace::plan(&grouped_a8, rows, ExpertSet::Routed, Variant::Prefill,
                16, Exlr8PrefillActivations::A16).is_err());
        }
        for invalid in [0, 17, usize::MAX] {
            assert!(Workspace::plan(&grouped, 1024, ExpertSet::Routed, Variant::Prefill,
                invalid, Exlr8PrefillActivations::A16).is_err());
        }
        assert!(Workspace::plan(&grouped, 64, ExpertSet::Routed, Variant::Prefill, 16,
            Exlr8PrefillActivations::A16).is_err());
        assert!(Workspace::plan(&grouped, 4097, ExpertSet::Routed, Variant::Prefill, 16,
            Exlr8PrefillActivations::A16).is_err());
        assert!(Workspace::plan(&grouped, 4096, ExpertSet::Shared, Variant::Prefill, 16,
            Exlr8PrefillActivations::A16).is_err());
        for activations in [Exlr8PrefillActivations::A16, Exlr8PrefillActivations::A8] {
                assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::DecodeCompact, activations).0,
                "exlr8_a16_serving");
            assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Shared, Variant::SharedDecode, activations).0,
                "exlr8_shared_a16_serving");
            assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::DecodeGrouped, activations).0,
                "exlr8_a16_grouped64");
        }
        assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::Prefill,
            Exlr8PrefillActivations::A16).0, "exlr8_a16_grouped");
        assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::Prefill,
            Exlr8PrefillActivations::A8).0, "exlr8_a8_grouped");
        assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::DecodeGrouped,
            Exlr8PrefillActivations::A16).1, "exlr8_group");
        assert_eq!(program_names(KernelFamily::Glm, ExpertSet::Routed, Variant::Prefill,
            Exlr8PrefillActivations::A16).1, "exlr8_grouped_group");
    }

    #[test]
    fn refuses_reallocated_route_storage_or_shape_after_capture() {
        let identity = RoutingIdentity {
            addresses: [256, 512, 768, 1024, 1280],
            rows: 64,
            top_k: 8,
            max_groups: 512,
        };
        let mut lifetime = RoutingLifetime::default();
        lifetime.capture(identity).unwrap();
        lifetime.check(identity).unwrap();
        for index in 0..5 {
            let mut replacement = identity;
            replacement.addresses[index] += 4096;
            assert!(lifetime.check(replacement).is_err());
            assert!(lifetime.capture(replacement).is_err());
        }
        let mut changed = identity;
        changed.rows = 32;
        assert!(lifetime.check(changed).is_err());
        let mut changed = identity;
        changed.top_k = 4;
        assert!(lifetime.check(changed).is_err());
        let mut changed = identity;
        changed.max_groups = 1024;
        assert!(lifetime.check(changed).is_err());
        lifetime.check(identity).unwrap();
    }
}
