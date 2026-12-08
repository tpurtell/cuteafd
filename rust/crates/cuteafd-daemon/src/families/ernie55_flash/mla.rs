//! Native MLA-DSA package contracts from E2 and the approved E3 selector.
//! No runtime resolution by batch size or context width. The native package's
//! shared program table resolves the raw exported wrapper behind each name.
use super::StepPhase;
use crate::shared::memory::device::Stream;
use anyhow::{Context, Result, ensure};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    programs::{BoundProgram, Programs, Scalar},
};
use cuteafd_loader::families::ernie55_flash::{execution::SELECTOR_SCRATCH, kv::mla_program_names};
use std::collections::BTreeMap;
#[cfg(test)]
use cuteafd_ffi::programs::ProgramSpec;

use cuteafd_loader::families::ernie55_flash::programs::mla_contracts as contracts;

#[cfg(test)]
pub(super) fn check_all_programs(programs: &Programs<'_>, rows: usize, context: usize, sms: usize) -> Result<()> {
    use cuteafd_core::PhysicalKvLayout;
    for contract in MlaKvLayout::ALL.iter().flat_map(|&format|
        [576, 640].into_iter().flat_map(move |stride| contracts(format, stride))) {
        contract.validate(programs.spec_for_sms(&contract.name, sms)?, rows, context)?;
    }
    Ok(())
}

pub(crate) struct MlaNative<'a> {
    programs: BTreeMap<String, BoundProgram<'a>>,
    live: super::programs::LivePrograms<'a>,
    context_split: bool,
    pub(super) partial_name: String,
    partial_decode_name: String,
    /// The ContextSplit prefill gather: whole BMS units (`ernie55_context_gather_<tag>`, one
    /// `page_count` scalar) or records (`ernie55_context_gather`).
    pub(super) gather_name: String,
    rank_pack: String,
    attention: String,
    attention_decode: Option<String>,
    rows: usize,
    decode_rows: usize,
    context: usize,
    format: MlaKvLayout,
    stride: usize,
}

impl<'a> MlaNative<'a> {
    /// Bind the selected checkpoint's physical KV-A stride and cache format once.
    /// Called on the owning device; no module lookup in an executed row.
    pub fn load(
        programs: &Programs<'a>,
        rows: usize,
        decode_rows: usize,
        context: usize,
        format: MlaKvLayout,
        stride: usize,
        context_split: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows)
                && (1..=128).contains(&decode_rows)
                && decode_rows <= rows
                && (1..=1048576).contains(&context)
                && matches!(stride, 576 | 640),
            "ERNIE MLA binding geometry"
        );
        ensure!(
            !format.is_bms() || decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
            "{}",
            cuteafd_core::BmsError::DecodeRows(decode_rows)
        );
        let mut loaded = BTreeMap::new();
        let [rank_pack, attention] = mla_program_names(format, stride);
        let extra = context_split.then(|| cuteafd_loader::families::ernie55_flash::programs::context_contracts(format));
        // The shared MLA Option (a) programs are validated here like every contract and bound
        // once, through the shared binding (`CacheRank::bind_bms`).
        let shared = cuteafd_loader::families::ernie55_flash::kv::mla_bms_programs(format);
        for c in contracts(format, stride).into_iter().chain(extra.into_iter().flatten()) {
            c.validate(programs.spec(&c.name)?, rows, context)?;
            if shared.as_ref().is_some_and(|names| names.contains(&c.name)) { continue; }
            let program = programs.bound(&c.name, c.pointers)?;
            loaded.insert(c.name, program);
        }
        let wide = decode_rows > 64;
        let partial_name = format!("ernie55_context_partial_{}", format.program_tag());
        let (attention_decode, partial_decode_name) = if wide {
            let wide_mla = cuteafd_loader::families::ernie55_flash::programs::wide_mla_contracts(format);
            let wide_ctx = context_split
                .then(|| cuteafd_loader::families::ernie55_flash::programs::wide_context_contracts(format));
            for c in wide_mla.into_iter().chain(wide_ctx.into_iter().flatten()) {
                c.validate(programs.spec(&c.name)?, decode_rows, context)?;
                let program = programs.bound(&c.name, c.pointers)?;
                loaded.insert(c.name, program);
            }
            (
                Some(format!("ernie55_mla_attention_{}_m128", format.program_tag())),
                format!("ernie55_context_partial_{}_m128", format.program_tag()),
            )
        } else {
            (None, partial_name.clone())
        };
        Ok(Self {
            programs: loaded,
            live: super::programs::LivePrograms::new(),
            rank_pack,
            context_split,
            partial_name,
            partial_decode_name,
            gather_name: if format.is_bms() { format!("ernie55_context_gather_{}", format.program_tag()) }
                else { "ernie55_context_gather".into() },
            attention,
            attention_decode,
            rows,
            decode_rows,
            context,
            format,
            stride,
        })
    }

    pub(super) fn missing_live(&self, programs: &Programs<'a>) -> Vec<String> {
        super::programs::missing_live_variants(programs, self.programs.keys().map(String::as_str).filter(|name| *name != "ernie55_mla_phase"))
    }

    pub(super) fn bind_live(&self, programs: &Programs<'a>) -> Result<()> {
        self.live.bind(programs, self.programs.keys().map(String::as_str)
            .filter(|name| *name != "ernie55_mla_phase"))
    }

    /// # Safety
    /// The aligned device header stays live for this capture and all replay.
    pub(super) unsafe fn with_live<T>(&self, header: *const u32,
        work: impl FnOnce() -> Result<T>) -> Result<T> {
        unsafe { self.live.scoped(header, work) }
    }

    pub fn decode_rows(&self) -> usize {
        self.decode_rows
    }

    pub(super) fn context_decode_name(&self, base: &str) -> String {
        if self.decode_rows > 64 {
            format!("{base}_m128")
        } else {
            base.to_string()
        }
    }

    pub(super) fn partial_decode_name(&self) -> &str {
        &self.partial_decode_name
    }

    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn format(&self) -> MlaKvLayout {
        self.format
    }
    pub fn context(&self) -> usize {
        self.context
    }

    /// # Safety
    /// Phase storage is the retained F32 [context,64] plain MLA table.
    pub unsafe fn phase(&self, phase: Buffer, stream: &Stream<'_>) -> Result<()> {
        ensure!(
            phase.bytes >= self.context * 64 * 4,
            "ERNIE MLA phase extent"
        );
        unsafe {
            self.launch(
                "ernie55_mla_phase",
                [phase],
                &[Scalar::I32(self.context as i32)],
                stream,
            )
        }
    }

    /// # Safety
    /// Views are the named native ABI operands with valid visible records,
    /// initialized positions, and retained nonaliasing workspaces on this stream.
    pub unsafe fn rank_pack(&self, b: [Buffer; 9], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(!self.format.is_bms(), "ERNIE BMS records take the BMS writer");
        unsafe { self.row_launch(&self.rank_pack, b, rows, stream) }
    }

    /// The BMS pre-pass (`ernie55_mla_bms_latent*`): the rank pack's normalization and RoPE,
    /// leaving each row's BF16 latent `[rows, 512]` and RoPE key `[rows, 64]`
    /// ([`cuteafd_loader::families::ernie55_flash::programs::BMS_LATENT_POINTERS`]).
    ///
    /// # Safety
    /// As [`Self::rank_pack`], with `latent` and `rope` in place of the slots and records.
    pub unsafe fn bms_latent(&self, b: [Buffer; 9], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(self.format.is_bms(), "ERNIE BMS pre-pass on a non-BMS record");
        unsafe { self.row_launch(&self.rank_pack, b, rows, stream) }
    }

    /// # Safety
    /// Caller owns documented ABI views until drain, with all producer writes
    /// queued in causal order. Only the listed row-wise programs are called.
    pub unsafe fn row_launch<const N: usize>(
        &self,
        name: &str,
        b: [Buffer; N],
        rows: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!((1..=self.rows).contains(&rows), "ERNIE MLA rows");
        unsafe { self.launch(name, b, &[Scalar::I32(rows as i32)], stream) }
    }

    /// # Safety
    /// Exact E3 fourteen-pointer ABI. Width covers every pruned prefix.
    /// All six scratch planes are disjoint and live at planned row capacity.
    pub unsafe fn select(
        &self,
        b: [Buffer; 14],
        rows: usize,
        phase: StepPhase,
        width: usize,
        table_stride: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&rows)
                && (1..=self.context).contains(&width)
                && table_stride > 0,
            "ERNIE selector extent"
        );
        for (buffer, (_, bytes)) in b[6..12].iter().zip(SELECTOR_SCRATCH) {
            ensure!(
                buffer.bytes >= self.rows * bytes,
                "ERNIE selector scratch extent"
            );
        }
        let name = if phase == StepPhase::Decode && self.decode_rows > 64 {
            ensure!(rows <= self.decode_rows, "ERNIE decode selector rows {rows} > {}", self.decode_rows);
            "ernie55_index_select_m128"
        } else {
            "ernie55_index_select"
        };
        unsafe {
            self.launch(
                name,
                b,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(width as i32),
                    Scalar::I32(i32::try_from(table_stride)?),
                ],
                stream,
            )
        }
    }

    /// # Safety
    /// Cache and selected records use the same page mapping; output is latent
    /// BF16 [rows,64,512], LSE F32 [rows,64], and `b[7]` holds nonaliasing
    /// split-K scratch of at least `rows * MLA_ATTENTION_SCRATCH_PER_ROW` bytes.
    pub unsafe fn attention(&self, b: [Buffer; 8], rows: usize, phase: StepPhase, stream: &Stream<'_>) -> Result<()> {
        let scratch = b[7];
        ensure!(
            !scratch.ptr.is_null()
                && (scratch.ptr as usize).is_multiple_of(16)
                && scratch.bytes
                    >= rows
                        * cuteafd_loader::families::ernie55_flash::execution::MLA_ATTENTION_SCRATCH_PER_ROW,
            "ERNIE MLA attention scratch extent"
        );
        let name = match (phase, &self.attention_decode) {
            (StepPhase::Decode, Some(wide)) => {
                ensure!(rows <= self.decode_rows, "ERNIE decode MLA rows {rows} > {}", self.decode_rows);
                wide.as_str()
            }
            _ => self.attention.as_str(),
        };
        unsafe {
            // dsv4_programs.cc injects device_sm_count for the trailing 's' scalar slot.
            self.row_launch(
                name,
                b,
                rows,
                stream,
            )
        }
    }

    /// # Safety
    /// All operands may be accessed from this stream through the enabled TP2
    /// peer mapping. The caller orders producers and all remote consumers.
    pub(super) unsafe fn launch_context<const N: usize, const M: usize>(
        &self, name: &str, buffers: [Buffer; N], scalars: &[i32; M], stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(self.context_split && buffers.iter().all(|b| !b.ptr.is_null()), "ERNIE context operands");
        let program = self.programs.get(name).with_context(|| format!("missing ERNIE program {name}"))?;
        let values = scalars.map(Scalar::I32);
        stream.device.run(|| unsafe { self.live.launch(name, program, &buffers.map(|b| b.ptr), &values, stream.raw) })
    }

    unsafe fn launch<const N: usize>(
        &self,
        name: &str,
        b: [Buffer; N],
        scalars: &[Scalar],
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            b.iter().all(|b| b.device_id == stream.device.id),
            "ERNIE MLA operand device"
        );
        // SAFETY: the caller retains the documented device operands through drain.
        unsafe {
            let program = self.programs.get(name)
                .with_context(|| format!("missing MLA program {name}"))?;
            self.live.launch(name, program, &b.map(|b| b.ptr), scalars, stream.raw)
        }
    }
}

use super::{
    cache::{HcaBatch, MlaBatch},
    native::NativeTarget,
};
use crate::shared::memory::{
    Tag,
    device::{Allocation, Device},
};

/// Phase tables are immutable after startup, owned separately from row
/// workspaces. Both attention families share the same absolute positions.
pub(crate) struct TargetPhases<'a> {
    pub mla: Allocation<'a>,
    pub hca: Allocation<'a>,
}

impl<'a> TargetPhases<'a> {
    pub fn new(
        device: Device<'a>,
        native: &NativeTarget<'a>,
        mla: &MlaNative<'a>,
        stream: &Stream<'_>,
    ) -> Result<Self> {
        ensure!(
            native.context() == mla.context() && stream.device.id == device.id,
            "ERNIE phase geometry"
        );
        let bytes = mla.context() * 64 * 4;
        let out = Self {
            mla: Allocation::new(device, bytes, Tag::workspace("ernie55_flash/mla-phase"))?,
            hca: Allocation::new(device, bytes, Tag::workspace("ernie55_flash/hca-phase"))?,
        };
        let result = device.run(|| unsafe {
            // SAFETY: both retained tables are exactly sized and on this stream.
            mla.phase(out.mla.buffer, stream)?;
            native.phase(out.hca.buffer, stream)
        });
        // Drain even on error before releasing either written table.
        stream.drain_or_abort("ERNIE target phase initialization");
        result?;
        Ok(out)
    }
}

/// Plain 32-bit host metadata words. Sealed: only i32 and u32 (no padding,
/// every byte initialized) can ever reach the raw byte view below.
pub(super) trait Word: Copy + sealed::Word {}
impl Word for i32 {}
impl Word for u32 {}
mod sealed {
    pub trait Word {}
    impl Word for i32 {}
    impl Word for u32 {}
}

/// The native-endian bytes of host metadata, borrowed in place (the same
/// bytes as `to_ne_bytes` per word). Ordered staging copies them into its
/// retained pinned storage before returning, so an upload needs no heap
/// buffer of its own.
pub(super) fn word_bytes<T: Word>(words: &[T]) -> &[u8] {
    // SAFETY: the sealed `Word` is only implemented for 32-bit integers: no padding,
    // every byte initialized, and u8 has no alignment; the result borrows `words`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

/// Reuse the existing packed workspace arena for one serialized attention section.
/// The owner is permanent for the stage, including reserved metadata staging.
pub(crate) struct AttentionUnit<'a> {
    arena: crate::shared::memory::weight_arena::DeviceArena<
        'a,
        cuteafd_core::memory_layout::arena_class::ReadWrite,
    >,
    layout: cuteafd_loader::families::ernie55_flash::execution::SectionLayout,
    compute: Buffer,
    rows: usize,
    context: usize,
    /// A ContextSplit section: its BMS writer takes one physical slot plane per parity bank.
    split: bool,
    stream: std::rc::Rc<Stream<'a>>,
}

impl<'a> AttentionUnit<'a> {
    pub fn new(
        stream: std::rc::Rc<Stream<'a>>,
        native: &MlaNative<'_>,
        ranks: usize,
        admitted: usize,
        state_slots: usize,
        decode_rows: usize,
    ) -> Result<Self> {
        let (rows, context) = (native.rows, native.context);
        let bms = native.format.is_bms();
        let layout = cuteafd_loader::families::ernie55_flash::execution::SectionLayout::for_placement(
            rows, context, native.stride, ranks, state_slots, native.context_split.then_some((native.format, decode_rows)), bms,
        )?;
        ensure!(layout.backing.bytes() == admitted, "ERNIE section workspace admission");
        let arena = stream.device.run(|| {
            crate::shared::memory::weight_arena::workspace_arena(
                stream.device.library,
                layout.backing.clone(),
                cuteafd_core::memory_layout::ArenaTag::workspace("ernie55_flash/section"),
            )
        })?;
        let compute = arena.view("compute", layout.backing.view("compute").context("ERNIE compute backing")?.bytes())?.buffer;
        let out = Self {
            arena, layout, compute,
            rows,
            context,
            split: native.context_split,
            stream,
        };
        out.stream.device.run(|| {
            if native.context_split {
                let slots: Vec<i32> = (0..i32::try_from(rows)?).collect();
                out.stream.device.library.copy_h2d(out.buffer("pack_slots")?, word_bytes(&slots))?;
            }
            for name in cuteafd_loader::families::ernie55_flash::execution::section_h2d_planes(bms)
                .chain(native.context_split.then_some("gather_pages")) {
                // SAFETY: stable owned arena view on its exclusive stage stream.
                unsafe {
                    out.stream
                        .device
                        .library
                        .reserve_h2d_ordered(out.buffer(name)?, out.stream.raw)?;
                }
            }
            Ok(())
        })?;
        Ok(out)
    }

    pub fn ordinary_compute(&self, name: &str) -> Option<Result<Buffer>> {
        let span = self.layout.hca.view(name).or_else(|| self.layout.ffn.view(name)
            .map(|v| v.offset()..v.offset() + v.bytes()))?;
        Some(crate::families::hy4_common::weights::slice_buf(self.compute, span.start, span.len()))
    }

    pub fn buffer(&self, name: &str) -> Result<Buffer> {
        if let Some(range) = self.layout.mla_operand(name) {
            return crate::families::hy4_common::weights::slice_buf(self.compute, range.start, range.len());
        }
        let bytes = self
            .arena
            .layout()
            .view(name)
            .with_context(|| format!("ERNIE MLA view {name}"))?
            .bytes();
        Ok(self.arena.view(name, bytes)?.buffer)
    }

    pub fn stream(&self) -> &Stream<'a> {
        &self.stream
    }
    pub fn context(&self) -> usize {
        self.context
    }

    pub(super) fn upload_context_table(&self, name: &str, table: &[i32]) -> Result<()> {
        ensure!(matches!(name, "gather_pages" | "pages"), "ERNIE prefill context table");
        self.stream.device.run(|| unsafe {
            self.stream.device.library.copy_h2d_reserved(self.buffer(name)?, word_bytes(table), self.stream.raw)
        })
    }

    /// Upload one persistent graph-step header on the same ordered section
    /// stream as its metadata. Its first word is the native live-row ABI.
    pub(super) fn upload_decode_step(
        &self,
        header: cuteafd_ffi::DecodeStepHeader,
    ) -> Result<Buffer> {
        let buffer = self.buffer("decode_step_header")?;
        ensure!(buffer.bytes == 16 && (buffer.ptr as usize).is_multiple_of(16),
            "ERNIE decode step header extent/alignment");
        self.stream.device.run(|| unsafe {
            // SAFETY: stable section-owned allocation and reserved ordered staging.
            self.stream.device.library.copy_h2d_reserved(buffer, header.as_bytes(), self.stream.raw)
        })?;
        Ok(buffer)
    }

    /// Stage the ordinary HCA metadata before the section.
    pub fn upload_hca(&self, batch: &HcaBatch) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&batch.positions.len())
                && batch.table_stride <= self.context.div_ceil(256),
            "ERNIE HCA unit metadata extent"
        );
        self.stream.device.run(|| {
            let upload = |name, data: &[i32]| -> Result<()> {
                // SAFETY: reserved stream-ordered staging owned by this section.
                unsafe {
                    self.stream.device.library.copy_h2d_reserved(
                        self.buffer(name)?,
                        word_bytes(data),
                        self.stream.raw,
                    )
                }
            };
            upload("positions", &batch.positions)?;
            upload("sequence_ids", &batch.sequence_ids)?;
            upload("pages", &batch.compressed_pages)?;
            upload("compressor", batch.compressor.as_flattened())?;
            upload("swa_write_slots", &batch.swa_write_slots)?;
            upload("swa_read_slots", batch.swa_read_slots.as_flattened())
        })
    }

    /// Stage named row slot planes ([`slot_planes`]): a graphed step's, alongside its pre-layer
    /// HCA metadata uploads.
    pub(super) fn upload_planes(&self, planes: &[(&'static str, Vec<u8>)]) -> Result<()> {
        ensure!(planes.iter().all(|(name, bytes)| matches!(*name, "slots" | "bms_slots" | "staging_slots")
            && !bytes.is_empty()), "ERNIE MLA slot metadata planes");
        self.stream.device.run(|| {
            for (name, bytes) in planes {
                // SAFETY: reserved staging, stream ordered exclusive workspace, copied into
                // retained pinned storage before returning.
                unsafe { self.stream.device.library.copy_h2d_reserved(self.buffer(name)?, bytes, self.stream.raw)? };
            }
            Ok(())
        })
    }

    /// Stage the ordinary MLA metadata before the section. Ordered copies
    /// follow the previous stage reads on this stream.
    pub fn upload(&self, batch: &MlaBatch) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&batch.positions.len())
                && batch.width <= self.context
                && batch.table_stride <= self.context.div_ceil(256),
            "ERNIE MLA unit extent"
        );
        self.stream.device.run(|| {
            for (name, data) in [
                ("positions", &batch.positions),
                ("sequence_ids", &batch.sequence_ids),
                ("pages", &batch.pages),
            ] {
                // SAFETY: reserved staging, stream ordered exclusive workspace,
                // copied into retained pinned storage before returning.
                unsafe {
                    self.stream.device.library.copy_h2d_reserved(
                        self.buffer(name)?,
                        word_bytes(data),
                        self.stream.raw,
                    )?;
                }
            }
            Ok(())
        })?;
        self.upload_planes(&slot_planes(&batch.slots, &batch.staging, self.bms(), self.split)?)
    }

    /// Whether this is a ContextSplit section ([`slot_planes`]).
    pub fn split(&self) -> bool { self.split }

    /// Whether this section carries BMS operands.
    pub fn bms(&self) -> bool { self.layout.backing.view("staging_slots").is_some() }
}

/// The row slot planes an MLA launch uploads, by section view: each row's write slot (`slots`)
/// and, on a BMS section, the open-page writer's `i64` physical slot and staging slot
/// ([`cuteafd_loader::families::ernie55_flash::execution::BMS_H2D_PLANES`]). The eager sections
/// ([`AttentionUnit::upload`]) and the graphed steps (`upload_step_metadata`) both upload
/// exactly these, so a writer never reads another launch's slots.
///
/// On a ContextSplit section (`split`) the physical slots are two planes `[2][rows]`, one per
/// parity bank: a row of global slot `s` (pool unit `s / 256`) is at its parity bank's local slot
/// `s / 512 * 256 + s % 256` in plane `s / 256 % 2` and `-1` in the other.
pub(super) fn slot_planes(slots: &[i32], staging: &[i32], bms: bool, split: bool) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let mut planes = vec![("slots", word_bytes(slots).to_vec())];
    if bms {
        ensure!(staging.len() == slots.len(), "ERNIE BMS staging slots cover {} of {} rows", staging.len(), slots.len());
        let [physical, staged] = cuteafd_loader::families::ernie55_flash::execution::BMS_H2D_PLANES else {
            anyhow::bail!("ERNIE BMS slot planes")
        };
        let unit = cuteafd_loader::families::ernie55_flash::kv::HCA_SOURCE_PAGE as i64;
        let bank = |parity: i64| slots.iter().map(move |&slot| {
            let slot = i64::from(slot);
            match (split, slot) {
                (_, ..0) => -1,
                (false, _) => slot,
                (true, _) if slot / unit % 2 == parity => slot / (2 * unit) * unit + slot % unit,
                (true, _) => -1,
            }
        });
        let parities: &[i64] = if split { &[0, 1] } else { &[0] };
        planes.push((physical, parities.iter().flat_map(|&parity| bank(parity)).flat_map(i64::to_ne_bytes).collect()));
        planes.push((staged, word_bytes(staging).to_vec()));
    }
    Ok(planes)
}

impl Drop for AttentionUnit<'_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.stream.drain(), "ERNIE MLA stage teardown");
    }
}

#[cfg(test)]
mod tests {
    /// The BMS programs an ERNIE rank binds are the landed SparkInfer Option (a) exports
    /// (1a2dfed64f): each passes its loader contract and the shared MLA binding's check of its
    /// operands, `lli` / `li` scalars and page geometry.
    #[test]
    fn bms_ranks_bind_the_landed_option_a_exports() {
        use crate::shared::bms_kernels::{check_mla, mla_fixture, mla_fixture_spec};
        use cuteafd_core::{MlaBmsProgram, MlaKvLayout};
        use cuteafd_loader::families::ernie55_flash::kv::{mla_bms_owner, mla_bms_programs};
        let fixture = mla_fixture();
        let mut bound = 0;
        for format in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let (names, owner) = (mla_bms_programs(format).unwrap(), mla_bms_owner(format).unwrap());
            let contracts = cuteafd_loader::families::ernie55_flash::programs::mla_contracts(format, 640);
            for (name, program) in names.iter().zip(MlaBmsProgram::ALL) {
                let entry = fixture.iter().find(|entry| entry["name"] == name.as_str()).unwrap_or_else(|| panic!("{name} not exported"));
                assert_eq!(entry["family"], "ernie55_flash", "{name}");
                owner.check_entry(program, entry).unwrap();
                let spec = mla_fixture_spec(name);
                check_mla(&spec, name, program, owner, 4096).unwrap();
                let contract = contracts.iter().find(|contract| contract.name == *name).unwrap();
                assert_eq!(contract.pointers, program.pointers(), "{name}");
                contract.validate(&spec, 4096, 65536).unwrap();
                bound += 1;
            }
        }
        assert_eq!(bound, fixture.iter().filter(|entry| entry["family"] == "ernie55_flash").count());
    }

    /// Every BMS program an ERNIE launch binds (both KV-A strides) is a SparkInfer Wave E export
    /// (#418): the pre-pass, the shared Option (a) writer and seals and the sparse MLA-DSA reader
    /// pass their loader contracts, operands, scalars, capacity and page geometry included, and
    /// only the reader takes scratch, within the split-K bytes a row is admitted; the reader
    /// reads the same `selected` / `lengths` as the record readers, so the DSA index and top-k
    /// path is unchanged. Under ContextSplit (#482) the decode partial and the whole-unit page
    /// gather match too; every other context program is the record launch's (the index-only
    /// scatter, scoring, fold, partition and combine), not a Wave E export.
    #[test]
    fn bms_launches_bind_the_wave_e_exports() {
        use crate::shared::bms_wave_e;
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader::families::ernie55_flash::programs::{context_contracts, mla_contracts};
        let exported = bms_wave_e::names("ernie55_flash");
        let mut bound = std::collections::BTreeSet::new();
        for format in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let [_, attention] = mla_program_names(format, 576);
            for stride in [576, 640] {
                let [latent, reader] = mla_program_names(format, stride);
                assert_eq!(reader, attention);
                for contract in mla_contracts(format, stride) {
                    let bms = contract.name == latent || contract.name == reader || contract.name.contains("_mla_bms_");
                    if !bms { assert!(!exported.contains(&contract.name), "{}", contract.name); continue; }
                    let spec = bms_wave_e::spec(&contract.name);
                    contract.validate(&spec, 4096, 1048576).unwrap_or_else(|error| panic!("{}: {error:#}", contract.name));
                    // Only the reader takes scratch, within the split-K bytes a row is admitted.
                    if contract.name == reader {
                        let per_row = cuteafd_loader::families::ernie55_flash::execution::MLA_ATTENTION_SCRATCH_PER_ROW;
                        assert!(spec.scratch.get("scratch").is_some_and(|&bytes| bytes > 0
                            && bytes as usize <= per_row * spec.capacity_rows as usize), "{}: {:?}", contract.name, spec.scratch);
                    } else {
                        assert!(spec.scratch.is_empty(), "{}: {:?}", contract.name, spec.scratch);
                    }
                    bound.insert(contract.name);
                }
            }
            let tag = format.program_tag();
            let context = context_contracts(format);
            for name in [format!("ernie55_context_partial_{tag}"), format!("ernie55_context_gather_{tag}")] {
                let contract = context.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("{name} not bound"));
                contract.validate(&bms_wave_e::spec(&name), 4096, 1048576).unwrap_or_else(|error| panic!("{name}: {error:#}"));
                assert!(exported.contains(&name), "{name}");
            }
            assert!(context.iter().all(|c| c.name != "ernie55_context_gather"), "a BMS launch binds the page gather");
            assert!(context.iter().filter(|c| !c.name.ends_with(tag)).all(|c| !exported.contains(&c.name)));
        }
        // Each pre-pass (two strides), and per record the writer, both seals and the reader.
        assert_eq!(bound.len(), 2 + 2 * 4, "{bound:?}");
        assert!(bound.iter().all(|name| exported.contains(name)));
    }

    use super::*;

    #[test]
    fn metadata_words_borrow_their_native_bytes() {
        let signed = [0, 1, -1, i32::MIN, i32::MAX, 0x0102_0304];
        assert_eq!(word_bytes(&signed), signed.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>());
        let unsigned = [0u32, 7, u32::MAX, 201215];
        assert_eq!(word_bytes(&unsigned), unsigned.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>());
        let pairs = [[1i32, 2], [-3, 4]];
        assert_eq!(word_bytes(pairs.as_flattened()).len(), 16);
        assert!(word_bytes::<i32>(&[]).is_empty());
    }

    #[test]
    #[ignore = "requires an offline ERNIE native export receipt"]
    fn exported_kv_programs_match_selected_record() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        let path = std::env::var("CUTEAFD_ERNIE_KV_RECEIPT")?;
        let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let programs = receipt["programs"].as_array().context("ERNIE native programs")?;
        let rows = receipt["rows"].as_u64().context("row capacity")? as usize;
        for &format in MlaKvLayout::ALL {
            for stride in [576, 640] {
                let names = mla_program_names(format, stride);
                for c in contracts(format, stride).into_iter().filter(|c| names.contains(&c.name)) {
                    let matches: Vec<_> = programs.iter().filter(|p| p["name"] == c.name).collect();
                    let [p] = matches[..] else { anyhow::bail!("expected one export for {}", c.name) };
                    let mut spec = ProgramSpec {
                        name: c.name.clone(),
                        pointers: p["abi"]["pointers"].as_array().context("pointers")?.iter()
                            .map(|v| v[0].as_str().map(String::from).context("pointer name"))
                            .collect::<Result<_>>()?,
                        scalar_kinds: b"i".to_vec(), scratch: serde_json::from_value(p["scratch_bytes_at_capacity"].clone())?,
                        capacity_rows: rows as u32, geometry: p["geometry"].clone(),
                    };
                    let is_attn = c.name.starts_with("ernie55_mla_attention_");
                    let expected_scalars = if is_attn {
                        serde_json::json!([["rows", "int32"], ["device_sm_count", "int32"]])
                    } else {
                        serde_json::json!([["rows", "int32"]])
                    };
                    assert_eq!(p["abi"]["scalars"], expected_scalars);
                    assert_eq!(p["argument_count"], spec.pointers.len() + expected_scalars.as_array().unwrap().len() + 1);
                    c.validate(&spec, rows, 1)?;
                    spec.geometry["record_bytes"] = serde_json::json!(format.record_bytes() + 1);
                    assert!(c.validate(&spec, rows, 1).is_err());
                    spec.geometry = p["geometry"].clone();
                    spec.geometry["kv_cache"] = serde_json::json!(if format == MlaKvLayout::Fp8 { "bf16" } else { "fp8" });
                    assert!(c.validate(&spec, rows, 1).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the native ERNIE Context AOT receipt"]
    fn exported_context_programs_match_runtime_and_fit() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        use cuteafd_loader::families::ernie55_flash::programs::context_contracts;
        let path = std::env::var("CUTEAFD_ERNIE_CONTEXT_RECEIPT")?;
        let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let rows = receipt["rows"].as_u64().context("ERNIE receipt row capacity")? as usize;
        let programs = receipt["programs"].as_array().context("ERNIE receipt entries")?;
        for &format in MlaKvLayout::ALL {
            for c in context_contracts(format) {
                let p = programs.iter().find(|p| p["name"] == c.name).context("missing Context export")?;
                let abi = &p["abi"];
                let pointers = abi["pointers"].as_array().context("Context pointers")?.iter()
                    .map(|v| v[0].as_str().map(String::from).context("Context pointer name")).collect::<Result<Vec<_>>>()?;
                let scalars = abi["scalars"].as_array().context("Context scalars")?;
                assert!(scalars.iter().all(|s| s[1] == "int32"));
                let hidden = p["geometry"]["runtime_sm_count"] == true;
                if hidden { assert_eq!(scalars.last().unwrap()[0], "device_sm_count"); }
                let spec = ProgramSpec { name: c.name.clone(), pointers,
                    scalar_kinds: vec![b'i'; scalars.len() - usize::from(hidden)], capacity_rows: rows.try_into()?,
                    scratch: serde_json::from_value(p["scratch_bytes_at_capacity"].clone())?, geometry: p["geometry"].clone() };
                c.validate(&spec, rows, receipt["context"].as_u64().context("receipt context")? as usize)?;
            }
        }
        Ok(())
    }

    #[test]
    fn mla_attention_contracts_require_split_scratch_and_runtime_sm_count() {
        use cuteafd_core::PhysicalKvLayout;
        let capacity = 128u32;
        for &format in MlaKvLayout::ALL {
            let contract = contracts(format, 640)
                .into_iter()
                .find(|c| c.name.starts_with("ernie55_mla_attention_"))
                .unwrap();
            let mut spec = ProgramSpec {
                name: contract.name.clone(),
                pointers: contract.pointers.iter().map(|s| (*s).to_owned()).collect(),
                scalar_kinds: b"i".to_vec(),
                scratch: [("scratch".into(), 528_384 * u64::from(capacity))].into(),
                capacity_rows: capacity,
                geometry: serde_json::json!({
                    "heads": 64,
                    "latent": 512,
                    "rope": 64,
                    "union": 2176,
                    "scale": 0.0625,
                    "record_bytes": format.record_bytes(),
                    "kv_cache": format.kernel_kv_cache(true),
                    "max_splits": 8,
                    "split_chunk": 288,
                    "partial_fmt": "bf16",
                    "runtime_sm_count": true,
                }),
            };
            contract.validate(&spec, 64, 4096).unwrap();
            spec.geometry["partial_fmt"] = serde_json::json!("fp16");
            assert!(contract.validate(&spec, 64, 4096).is_err());
            spec.geometry["partial_fmt"] = serde_json::json!("bf16");
            spec.scratch.clear();
            assert!(contract.validate(&spec, 64, 4096).is_err());
            spec.scratch.insert("scratch".into(), 528_384 * u64::from(capacity));
            spec.geometry["max_splits"] = serde_json::json!(4);
            assert!(contract.validate(&spec, 64, 4096).is_err());
        }
    }

    // Raw wrapper names are manifest-linker inputs, not dynamic launch names.
    // Verify the archived exports before the master's combined package exists.
    const RECEIPTS: &[(&str, &str, &str)] = &[
        (
            "ernie55_mla_rank_pack_bf16",
            "_mlir_ernie55_mla_rank_pack_bf16__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,576]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","bfloat16","[pool_tokens,576]","inout"]]"#,
        ),
        (
            "ernie55_mla_rank_pack_fp8",
            "_mlir_ernie55_mla_rank_pack_fp8__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,576]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","uint8","[pool_tokens,656]","inout"]]"#,
        ),
        (
            "ernie55_mla_rank_pack_bf16_s640",
            "_mlir_ernie55_mla_rank_pack_bf16_s640__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,640]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","bfloat16","[pool_tokens,576]","inout"]]"#,
        ),
        (
            "ernie55_mla_rank_pack_fp8_s640",
            "_mlir_ernie55_mla_rank_pack_fp8_s640__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,640]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","uint8","[pool_tokens,656]","inout"]]"#,
        ),
        (
            "ernie55_mla_phase",
            "_mlir_ernie55_mla_phase__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_output_Phase_object_at__Ptrgmem__CUstream0x0",
            r#"[["phase","float32","[positions,64]","out"]]"#,
        ),
        (
            "ernie55_mla_q_absorb",
            "_mlir_ernie55_mla_q_absorb__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_QAbsorb_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q","bfloat16","[rows,64,256]","in"],["w_uk","bfloat16","[64,512,192]","in"],["positions","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["query","bfloat16","[rows,64,576]","out"]]"#,
        ),
        (
            "ernie55_index_project",
            "_mlir_ernie55_index_project__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_IndexProject_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["x","bfloat16","[rows,4096]","in"],["q_c","bfloat16","[rows,1024]","in"],["w_iq","bfloat16","[8192,1024]","in"],["w_ik","bfloat16","[128,4096]","in"],["w_iw","bfloat16","[64,4096]","in"],["iq","bfloat16","[rows,64,128]","out"],["ik","bfloat16","[rows,128]","out"],["iw","bfloat16","[rows,64]","out"]]"#,
        ),
        (
            "ernie55_index_post",
            "_mlir_ernie55_index_post__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_IndexPost_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["iq","bfloat16","[rows,64,128]","in"],["ik","bfloat16","[rows,128]","in"],["iw","bfloat16","[rows,64]","in"],["k_weight","bfloat16","[128]","in"],["k_bias","bfloat16","[128]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["query","bfloat16","[rows,64,128]","out"],["weights","float32","[rows,64]","out"],["cache","uint8","[pool_tokens,132]","inout"]]"#,
        ),
        (
            "ernie55_index_select",
            "_mlir_ernie55_index_select__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_Select_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptr",
            r#"[["query","bfloat16","[rows,64,128]","in"],["weights","float32","[rows,64]","in"],["cache","uint8","[pool_tokens,132]","in"],["positions","int32","[rows]","in"],["sequence_ids","int32","[rows]","in"],["pages","int32","[sequences,table_stride]","in"],["logits","float32","[rows,2048]","scratch"],["prefix","int32","[rows]","scratch"],["values","float32","[rows,2048]","scratch"],["indices","int32","[rows,2048]","scratch"],["values_alt","float32","[rows,2048]","scratch"],["indices_alt","int32","[rows,2048]","scratch"],["selected","int32","[rows,2176]","out"],["lengths","int32","[rows]","out"]]"#,
        ),
        (
            "ernie55_mla_attention_bf16",
            "_mlir_ernie55_mla_attention_bf16__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_Attention_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["query","bfloat16","[rows,64,576]","in"],["cache","bfloat16","[pool_tokens,576]","in"],["selected","int32","[rows,2176]","in"],["lengths","int32","[rows]","in"],["sink","bfloat16","[64]","in"],["latent","bfloat16","[rows,64,512]","out"],["lse","float32","[rows,64]","out"]]"#,
        ),
        (
            "ernie55_mla_attention_fp8",
            "_mlir_ernie55_mla_attention_fp8__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_Attention_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["query","bfloat16","[rows,64,576]","in"],["cache","uint8","[pool_tokens,656]","in"],["selected","int32","[rows,2176]","in"],["lengths","int32","[rows]","in"],["sink","bfloat16","[64]","in"],["latent","bfloat16","[rows,64,512]","out"],["lse","float32","[rows,64]","out"]]"#,
        ),
        (
            "ernie55_mla_uv",
            "_mlir_ernie55_mla_uv__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_UV_object_at__Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["latent","bfloat16","[rows,64,512]","in"],["w_uv","bfloat16","[64,256,512]","in"],["out","bfloat16","[rows,64,256]","out"]]"#,
        ),
    ];

    #[test]
    #[ignore = "reads the archived E2 and E3 native receipts; no package or CUDA launch"]
    fn approved_mla_receipts_match_runtime_contracts() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_ERNIE_RECEIPTS")?);
        for arch in [120, 121] {
            for (rows, context) in [(1, 4096), (64, 8192)] {
                let case = format!("sm{arch}-r{rows}-c{context}/objects/receipt.json");
                let read = |task: &str| -> Result<serde_json::Value> {
                    let receipt: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(root.join(task).join(&case))?)?;
                    assert_eq!(receipt["arch"], arch);
                    assert_eq!(receipt["rows"], rows);
                    assert_eq!(receipt["context"], context);
                    Ok(receipt)
                };
                let e2 = read("ernie55-e2-dsa-fork")?;
                let e3 = read("ernie55-e3-selector-fork")?;
                let e2 = e2["programs"].as_array().context("E2 programs")?;
                let e3 = e3["programs"].as_array().context("E3 programs")?;
                let historical: BTreeMap<_, _> = [MlaKvLayout::Fp8, MlaKvLayout::Bf16]
                    .into_iter().flat_map(|format| [576, 640].into_iter().flat_map(move |stride| contracts(format, stride)))
                    .map(|c| (c.name.clone(), c)).collect();
                for c in historical.values() {
                    let is_select = c.name == "ernie55_index_select";
                    let p = (if is_select { e3 } else { e2 })
                        .iter()
                        .find(|p| p["name"] == c.name)
                        .with_context(|| c.name.clone())?;
                    let (_, symbol, pointers) =
                        RECEIPTS.iter().find(|r| r.0 == c.name).with_context(|| c.name.clone())?;
                    assert_eq!(p["symbol"], *symbol);
                    assert_eq!(
                        p["abi"]["pointers"],
                        serde_json::from_str::<serde_json::Value>(pointers)?
                    );
                    let scalars = if is_select {
                        serde_json::json!([
                            ["rows", "int32"],
                            ["width", "int32"],
                            ["table_stride", "int32"]
                        ])
                    } else if c.name == "ernie55_mla_phase" {
                        serde_json::json!([["positions", "int32"]])
                    } else {
                        serde_json::json!([["rows", "int32"]])
                    };
                    assert_eq!(p["abi"]["scalars"], scalars);
                    assert_eq!(p["abi"]["stream"], "stream");
                    assert_eq!(
                        p["argument_count"],
                        c.pointers.len() + scalars.as_array().unwrap().len() + 1
                    );
                    let spec = ProgramSpec {
                        name: c.name.clone(),
                        pointers: p["abi"]["pointers"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v[0].as_str().unwrap().to_owned())
                            .collect(),
                        scalar_kinds: vec![b'i'; scalars.as_array().unwrap().len()],
                        scratch: serde_json::from_value(p["scratch_bytes_at_capacity"].clone())?,
                        capacity_rows: if c.name == "ernie55_mla_phase" {
                            context as u32
                        } else {
                            rows as u32
                        },
                        geometry: p["geometry"].clone(),
                    };
                    c.validate(&spec, rows, context)?;
                }
            }
        }
        Ok(())
    }
}
