//! Shared 16-byte device step header (`native/shared/include/cuteafd_decode_step.h`)
//! uploaded once per bucketed decode/verify step before CUDA graph replay, plus
//! per-requirement probing for native `*_live` ABI symbols in `libcuteafd_native.so`.
//!
//! `live_rows` is fixed at byte offset 0 so the header's device address doubles as
//! `const uint32_t* live_rows_ptr` for every zero-waste CUDA and b12x AOT kernel, and
//! `stripe2_live_rows` is fixed at byte offset 12 (`live_rows.saturating_sub(64)`) for
//! two-stripe (64+64) non-fused `dense_trellis` `*_live` execution.

use std::collections::BTreeSet;

/// `flags` bit set on speculative verify steps (`CUTEAFD_DECODE_STEP_FLAG_SPEC`).
pub const DECODE_STEP_FLAG_SPEC: u32 = 1;

/// Byte offset of `stripe2_live_rows` inside [`DecodeStepHeader`]
/// (`CUTEAFD_DECODE_STEP_HEADER_STRIPE2_OFFSET`).
pub const DECODE_STEP_HEADER_STRIPE2_OFFSET: usize = 12;

/// Maximum 64-row stripes supported by an extended [`DecodeStepStripeHeader`] (`8 * 64 = 512` rows).
pub const DECODE_STEP_MAX_STRIPES: usize = 8;

/// Byte size of an extended [`DecodeStepStripeHeader`] backing up to [`DECODE_STEP_MAX_STRIPES`]
/// 64-row stripes (16-byte [`DecodeStepHeader`] prefix + 6 trailing `u32` stripe counts + 8 B pad).
pub const DECODE_STEP_EXTENDED_HEADER_BYTES: usize = 48;

/// Byte offset of `extra_stripes[0]` (stripe index 2, rows `128..192`) inside
/// [`DecodeStepStripeHeader`].
pub const DECODE_STEP_HEADER_STRIPE3_OFFSET: usize = 16;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStepHeader {
    pub live_rows: u32,
    pub bucket_rows: u32,
    pub flags: u32,
    pub stripe2_live_rows: u32,
}

const _: () = {
    assert!(std::mem::size_of::<DecodeStepHeader>() == 16);
    assert!(std::mem::align_of::<DecodeStepHeader>() == 16);
    assert!(std::mem::offset_of!(DecodeStepHeader, live_rows) == 0);
    assert!(std::mem::offset_of!(DecodeStepHeader, bucket_rows) == 4);
    assert!(std::mem::offset_of!(DecodeStepHeader, flags) == 8);
    assert!(std::mem::offset_of!(DecodeStepHeader, stripe2_live_rows) == DECODE_STEP_HEADER_STRIPE2_OFFSET);
};

impl DecodeStepHeader {
    pub fn new(live_rows: usize, bucket_rows: usize, spec: bool) -> anyhow::Result<Self> {
        anyhow::ensure!(
            live_rows > 0 && live_rows <= bucket_rows,
            "invalid decode step header extent {live_rows}/{bucket_rows}"
        );
        let stripe2 = live_rows.saturating_sub(crate::dense_trellis::TRELLIS_LIVE_MAX_ROWS);
        Ok(Self {
            live_rows: u32::try_from(live_rows)?,
            bucket_rows: u32::try_from(bucket_rows)?,
            flags: if spec { DECODE_STEP_FLAG_SPEC } else { 0 },
            stripe2_live_rows: u32::try_from(stripe2)?,
        })
    }

    /// Test-only zero-live header constructor (`live_rows = 0, stripe2_live_rows = 0`) for
    /// exercising `0..=128` early-exit replay without relaxing the production `live_rows > 0`
    /// invariant of [`Self::new`].
    #[cfg(test)]
    pub(crate) fn new_zero_for_test(bucket_rows: usize, spec: bool) -> anyhow::Result<Self> {
        anyhow::ensure!(bucket_rows > 0, "invalid zero-live decode step header bucket {bucket_rows}");
        Ok(Self {
            live_rows: 0,
            bucket_rows: u32::try_from(bucket_rows)?,
            flags: if spec { DECODE_STEP_FLAG_SPEC } else { 0 },
            stripe2_live_rows: 0,
        })
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        // SAFETY: `DecodeStepHeader` is 16-byte `#[repr(C, align(16))]` POD of four `u32`s with no padding.
        unsafe { &*(self as *const Self).cast::<[u8; 16]>() }
    }
}

/// Extended 48-byte device step header whose first 16 bytes are ABI-identical to
/// [`DecodeStepHeader`] (`live_rows` at `+0`, `stripe2_live_rows` at `+12`), followed by
/// `extra_stripes[0..6]` at `+16..+40` (`live_rows.saturating_sub(64 * (i + 2))`) for
/// multi-stripe (`129..=512`, up to [`DECODE_STEP_MAX_STRIPES`] = 8 × 64-row stripes)
/// zero-waste `dense_trellis` `*_live` launches without changing the 16-byte header ABI
/// used by `<= 128`-row families.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStepStripeHeader {
    pub base: DecodeStepHeader,
    pub extra_stripes: [u32; DECODE_STEP_MAX_STRIPES - 2],
    pub _pad: [u32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<DecodeStepStripeHeader>() == DECODE_STEP_EXTENDED_HEADER_BYTES);
    assert!(std::mem::align_of::<DecodeStepStripeHeader>() == 16);
    assert!(std::mem::offset_of!(DecodeStepStripeHeader, base) == 0);
    assert!(
        std::mem::offset_of!(DecodeStepStripeHeader, extra_stripes)
            == DECODE_STEP_HEADER_STRIPE3_OFFSET
    );
};

impl DecodeStepStripeHeader {
    pub fn new(live_rows: usize, bucket_rows: usize, spec: bool) -> anyhow::Result<Self> {
        let base = DecodeStepHeader::new(live_rows, bucket_rows, spec)?;
        let stripe_rows = crate::dense_trellis::TRELLIS_LIVE_MAX_ROWS;
        let mut extra_stripes = [0u32; DECODE_STEP_MAX_STRIPES - 2];
        for (i, slot) in extra_stripes.iter_mut().enumerate() {
            let offset = stripe_rows * (i + 2);
            *slot = u32::try_from(live_rows.saturating_sub(offset))?;
        }
        Ok(Self {
            base,
            extra_stripes,
            _pad: [0; 2],
        })
    }

    pub fn as_bytes(&self) -> &[u8; DECODE_STEP_EXTENDED_HEADER_BYTES] {
        // SAFETY: `DecodeStepStripeHeader` is 48-byte `#[repr(C, align(16))]` POD with explicit zeroed pad.
        unsafe { &*(self as *const Self).cast::<[u8; DECODE_STEP_EXTENDED_HEADER_BYTES]>() }
    }
}

/// Validated, owner-backed reference to a 16-byte device [`DecodeStepHeader`] allocation.
///
/// Constructed exclusively from an actual device [`crate::CuteafdDeviceBuffer`] via
/// [`Self::from_buffer`] (checking non-null pointer, 16-byte alignment, `bytes >= 16`,
/// valid non-negative `device_id`, `flags == 0`, and non-wrapping address range) so bare
/// 4-byte `*const u32` pointers can never be silently widened or offset to `+12`.
///
/// Lifetime & ordering contract: the caller's backing allocation must remain resident on
/// `self.device_id()` for the full lifetime of every async launch and captured CUDA graph
/// replay, and each step must upload the 16-byte [`DecodeStepHeader`] on the consuming
/// stream before replay.
#[derive(Debug, Clone, Copy)]
pub struct DecodeStepHeaderDeviceRef {
    buffer: crate::CuteafdDeviceBuffer,
}

impl PartialEq for DecodeStepHeaderDeviceRef {
    fn eq(&self, other: &Self) -> bool {
        self.buffer.ptr == other.buffer.ptr
            && self.buffer.bytes == other.buffer.bytes
            && self.buffer.device_id == other.buffer.device_id
            && self.buffer.flags == other.buffer.flags
    }
}

impl Eq for DecodeStepHeaderDeviceRef {}

impl DecodeStepHeaderDeviceRef {
    /// Validate a caller-owned device buffer backing a 16-byte [`DecodeStepHeader`].
    pub fn from_buffer(buffer: crate::CuteafdDeviceBuffer) -> anyhow::Result<Self> {
        let size = std::mem::size_of::<DecodeStepHeader>();
        let align = std::mem::align_of::<DecodeStepHeader>();
        let addr = buffer.ptr as usize;
        anyhow::ensure!(!buffer.ptr.is_null(), "decode step header buffer pointer is null");
        anyhow::ensure!(buffer.device_id >= 0, "decode step header buffer has invalid device_id {}", buffer.device_id);
        anyhow::ensure!(buffer.flags == 0, "decode step header buffer has unsupported flags {}", buffer.flags);
        anyhow::ensure!(
            buffer.bytes >= size,
            "decode step header buffer extent {} is smaller than required {} bytes",
            buffer.bytes,
            size
        );
        anyhow::ensure!(
            addr.is_multiple_of(align),
            "decode step header buffer pointer {addr:#x} is not {align}-byte aligned"
        );
        anyhow::ensure!(
            addr.checked_add(buffer.bytes).is_some(),
            "decode step header buffer address range overflows ({addr:#x} + {})",
            buffer.bytes
        );
        Ok(Self { buffer })
    }

    /// Underlying validated device buffer metadata.
    pub const fn buffer(self) -> crate::CuteafdDeviceBuffer {
        self.buffer
    }

    /// CUDA device ordinal owning this step header allocation.
    pub const fn device_id(self) -> i32 {
        self.buffer.device_id
    }

    /// Byte extent of the owning device allocation (`>= 16`).
    pub const fn bytes(self) -> usize {
        self.buffer.bytes
    }

    /// Base device address of the 16-byte [`DecodeStepHeader`].
    pub fn address(self) -> usize {
        self.buffer.ptr as usize
    }

    /// Typed device pointer to the 16-byte [`DecodeStepHeader`].
    pub const fn as_ptr(self) -> *const DecodeStepHeader {
        self.buffer.ptr.cast_const().cast::<DecodeStepHeader>()
    }

    /// Device pointer to `DecodeStepHeader::live_rows` (byte offset `+0`).
    pub const fn live_rows_ptr(self) -> *const u32 {
        self.buffer.ptr.cast_const().cast::<u32>()
    }

    /// Device pointer to `DecodeStepHeader::stripe2_live_rows` (byte offset `+12`).
    ///
    /// Computes the byte offset with `wrapping_add` rather than `ptr::add` so safe code
    /// never asserts Rust host allocation provenance (e.g., on device addresses or synthetic
    /// test addresses). Callers remain responsible at the `unsafe` launch boundary for
    /// keeping a real, resident 16-byte device allocation backing `self` on `self.device_id()`.
    pub const fn stripe2_live_rows_ptr(self) -> *const u32 {
        self.buffer
            .ptr
            .cast::<u8>()
            .wrapping_add(DECODE_STEP_HEADER_STRIPE2_OFFSET)
            .cast_const()
            .cast::<u32>()
    }

    /// Device pointer to the `u32` live-row count for 64-row `stripe` (`0..DECODE_STEP_MAX_STRIPES`):
    /// - `stripe == 0` -> `+0` (`live_rows`, covered by any 16-byte [`DecodeStepHeader`])
    /// - `stripe == 1` -> `+12` (`stripe2_live_rows`, covered by any 16-byte [`DecodeStepHeader`])
    /// - `stripe in 2..8` -> `+16 + 4 * (stripe - 2)`, failing closed unless the caller allocated
    ///   an extended [`DecodeStepStripeHeader`] covering that word.
    pub fn stripe_live_rows_ptr(self, stripe: usize) -> anyhow::Result<*const u32> {
        anyhow::ensure!(
            stripe < DECODE_STEP_MAX_STRIPES,
            "decode step header stripe index {stripe} exceeds max {DECODE_STEP_MAX_STRIPES}"
        );
        if stripe == 0 {
            return Ok(self.live_rows_ptr());
        }
        if stripe == 1 {
            return Ok(self.stripe2_live_rows_ptr());
        }
        let offset = DECODE_STEP_HEADER_STRIPE3_OFFSET + 4 * (stripe - 2);
        anyhow::ensure!(
            self.buffer.bytes >= offset + 4,
            "decode step header buffer extent {} is too small for stripe {stripe} (needs >= {} bytes; \
             allocate DECODE_STEP_EXTENDED_HEADER_BYTES={} for >128-row striped buckets)",
            self.buffer.bytes,
            offset + 4,
            DECODE_STEP_EXTENDED_HEADER_BYTES
        );
        Ok(self
            .buffer
            .ptr
            .cast::<u8>()
            .wrapping_add(offset)
            .cast_const()
            .cast::<u32>())
    }
}

/// Native C ABI symbols exported by `libcuteafd_native.so` for zero-waste `*live_rows_ptr`
/// decode/verify graph kernels.
///
/// Families probe only the symbols their topology and capture policy actually dispatch
/// inside bucketed decode graphs (via [`crate::NativeLibrary::missing_live_decode_abi`] or
/// [`crate::NativeLibrary::has_live_decode_abi`]) rather than relying on one hardcoded list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LiveDecodeAbiSymbol {
    /// `cuteafd_router_select_live` (sigmoid / bias-routed MoE selection).
    RouterSelect,
    /// `cuteafd_router_select_grouped_live` (group-limited sigmoid / bias-routed MoE selection).
    RouterSelectGrouped,
    /// `cuteafd_router_select_softmax_live` (softmax-routed MoE selection).
    RouterSelectSoftmax,
    /// `cuteafd_cuda_embed_gather_bf16_live_async` (in-graph BF16 token embedding gather).
    EmbedGatherBf16,
    /// `cuteafd_vocab_head_rows_live` (in-graph BF16 vocabulary head projection).
    VocabHeadRows,
    /// `cuteafd_cuda_logits_greedy_f32_live_async` (in-graph FP32 greedy argmax selection).
    LogitsGreedyF32,
    /// `cuteafd_add_tp2_shared_live_async` (TP2 shared-expert BF16 sum).
    AddTp2Shared,
    /// `cuteafd_rtx_tp2_partial_live_async` (TP2 routed + shared partial combine).
    RtxTp2Partial,
    /// `cuteafd_rtx_tp2_sum_live_async` (TP2 rank0 + rank1 combine sum).
    RtxTp2Sum,
    /// `cuteafd_peer_add_bf16_live_async` (peer-exchange BF16 residual add).
    PeerAddBf16,
    /// `cuteafd_load_narrow_f32_bf16_live` (F32->BF16 narrow).
    LoadNarrowF32Bf16,
    /// `cuteafd_bf16_f32_add_live_async` (BF16 + F32 -> F32 fused add).
    Bf16F32Add,
    /// `cuteafd_copy_rows_live_async` (same-device pitched row copy / BF16 gate-up interleave).
    CopyRows,
    /// `cuteafd_zero_rows_live_async` (same-device row zeroing).
    ZeroRows,
}

impl LiveDecodeAbiSymbol {
    /// Every shared zero-waste `*live_rows_ptr` native ABI symbol exported by `libcuteafd_native.so`.
    pub const ALL: [Self; 14] = [
        Self::RouterSelect,
        Self::RouterSelectGrouped,
        Self::RouterSelectSoftmax,
        Self::EmbedGatherBf16,
        Self::VocabHeadRows,
        Self::LogitsGreedyF32,
        Self::AddTp2Shared,
        Self::RtxTp2Partial,
        Self::RtxTp2Sum,
        Self::PeerAddBf16,
        Self::LoadNarrowF32Bf16,
        Self::Bf16F32Add,
        Self::CopyRows,
        Self::ZeroRows,
    ];

    /// Exact C symbol name exported by `libcuteafd_native.so`.
    pub const fn c_name(self) -> &'static str {
        match self {
            Self::RouterSelect => "cuteafd_router_select_live",
            Self::RouterSelectGrouped => "cuteafd_router_select_grouped_live",
            Self::RouterSelectSoftmax => "cuteafd_router_select_softmax_live",
            Self::EmbedGatherBf16 => "cuteafd_cuda_embed_gather_bf16_live_async",
            Self::VocabHeadRows => "cuteafd_vocab_head_rows_live",
            Self::LogitsGreedyF32 => "cuteafd_cuda_logits_greedy_f32_live_async",
            Self::AddTp2Shared => "cuteafd_add_tp2_shared_live_async",
            Self::RtxTp2Partial => "cuteafd_rtx_tp2_partial_live_async",
            Self::RtxTp2Sum => "cuteafd_rtx_tp2_sum_live_async",
            Self::PeerAddBf16 => "cuteafd_peer_add_bf16_live_async",
            Self::LoadNarrowF32Bf16 => "cuteafd_load_narrow_f32_bf16_live",
            Self::Bf16F32Add => "cuteafd_bf16_f32_add_live_async",
            Self::CopyRows => "cuteafd_copy_rows_live_async",
            Self::ZeroRows => "cuteafd_zero_rows_live_async",
        }
    }

    /// Symbol bytes passed to `libloading::Library::get`.
    pub const fn symbol_bytes(self) -> &'static [u8] {
        self.c_name().as_bytes()
    }
}

/// Declarative per-feature set of native `*_live` C ABI symbols required by a caller's
/// bucketed decode graph configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LiveDecodeAbiRequirements {
    pub router_select: bool,
    pub router_select_grouped: bool,
    pub router_select_softmax: bool,
    pub embed_gather_bf16: bool,
    pub vocab_head_rows: bool,
    pub logits_greedy_f32: bool,
    pub add_tp2_shared: bool,
    pub rtx_tp2_partial: bool,
    pub rtx_tp2_sum: bool,
    pub peer_add_bf16: bool,
    pub load_narrow_f32_bf16: bool,
    pub bf16_f32_add: bool,
    pub copy_rows: bool,
    pub zero_rows: bool,
}

impl LiveDecodeAbiRequirements {
    /// Requirement set enabling every shared native `*_live` ABI symbol.
    pub const fn all() -> Self {
        Self {
            router_select: true,
            router_select_grouped: true,
            router_select_softmax: true,
            embed_gather_bf16: true,
            vocab_head_rows: true,
            logits_greedy_f32: true,
            add_tp2_shared: true,
            rtx_tp2_partial: true,
            rtx_tp2_sum: true,
            peer_add_bf16: true,
            load_narrow_f32_bf16: true,
            bf16_f32_add: true,
            copy_rows: true,
            zero_rows: true,
        }
    }

    /// Returns the enabled [`LiveDecodeAbiSymbol`]s in deterministic order.
    pub fn symbols(self) -> Vec<LiveDecodeAbiSymbol> {
        let pairs = [
            (self.router_select, LiveDecodeAbiSymbol::RouterSelect),
            (self.router_select_grouped, LiveDecodeAbiSymbol::RouterSelectGrouped),
            (self.router_select_softmax, LiveDecodeAbiSymbol::RouterSelectSoftmax),
            (self.embed_gather_bf16, LiveDecodeAbiSymbol::EmbedGatherBf16),
            (self.vocab_head_rows, LiveDecodeAbiSymbol::VocabHeadRows),
            (self.logits_greedy_f32, LiveDecodeAbiSymbol::LogitsGreedyF32),
            (self.add_tp2_shared, LiveDecodeAbiSymbol::AddTp2Shared),
            (self.rtx_tp2_partial, LiveDecodeAbiSymbol::RtxTp2Partial),
            (self.rtx_tp2_sum, LiveDecodeAbiSymbol::RtxTp2Sum),
            (self.peer_add_bf16, LiveDecodeAbiSymbol::PeerAddBf16),
            (self.load_narrow_f32_bf16, LiveDecodeAbiSymbol::LoadNarrowF32Bf16),
            (self.bf16_f32_add, LiveDecodeAbiSymbol::Bf16F32Add),
            (self.copy_rows, LiveDecodeAbiSymbol::CopyRows),
            (self.zero_rows, LiveDecodeAbiSymbol::ZeroRows),
        ];
        pairs.into_iter().filter_map(|(enabled, sym)| enabled.then_some(sym)).collect()
    }
}

impl IntoIterator for LiveDecodeAbiRequirements {
    type Item = LiveDecodeAbiSymbol;
    type IntoIter = std::vec::IntoIter<LiveDecodeAbiSymbol>;

    fn into_iter(self) -> Self::IntoIter {
        self.symbols().into_iter()
    }
}

fn collect_missing_live_decode_abi(
    required: impl IntoIterator<Item = LiveDecodeAbiSymbol>,
    mut has_symbol: impl FnMut(LiveDecodeAbiSymbol) -> bool,
) -> Vec<&'static str> {
    let mut checked = BTreeSet::new();
    let mut missing = BTreeSet::new();
    for sym in required {
        if checked.insert(sym) && !has_symbol(sym) {
            missing.insert(sym.c_name());
        }
    }
    missing.into_iter().collect()
}

impl crate::NativeLibrary {
    /// Whether the loaded native library exports one specific zero-waste `*live_rows_ptr` symbol.
    pub fn has_live_decode_symbol(&self, symbol: LiveDecodeAbiSymbol) -> bool {
        // SAFETY: symbol lookup only checks pointer presence without calling it.
        unsafe { self.lib.get::<*const std::ffi::c_void>(symbol.symbol_bytes()).is_ok() }
    }

    /// Returns the sorted C symbol names from `required` that the loaded native library lacks.
    ///
    /// Returns an empty `Vec` when `required` is empty; callers gating bucketed-graph
    /// admission should also ensure their requirement set is non-empty (or use
    /// [`Self::has_live_decode_abi`]).
    pub fn missing_live_decode_abi(
        &self,
        required: impl IntoIterator<Item = LiveDecodeAbiSymbol>,
    ) -> Vec<&'static str> {
        collect_missing_live_decode_abi(required, |sym| self.has_live_decode_symbol(sym))
    }

    /// Whether the loaded native library exports every zero-waste `*live_rows_ptr`
    /// decode kernel ABI symbol in `required`.
    ///
    /// Returns `false` for an empty requirement set so an uninitialized
    /// `LiveDecodeAbiRequirements::default()` can never vacuously pass an ABI gate.
    pub fn has_live_decode_abi(
        &self,
        required: impl IntoIterator<Item = LiveDecodeAbiSymbol>,
    ) -> bool {
        let required: Vec<_> = required.into_iter().collect();
        !required.is_empty() && required.iter().all(|&sym| self.has_live_decode_symbol(sym))
    }
}

/// Trailing pointer every zero-waste `*_live` AOT program appends to its exact-row ABI.
pub const LIVE_ROWS_POINTER: &str = "live_rows_ptr";

/// The `*_live` twin of exact-row program `base` (the name `resolve_live_program` resolves).
pub fn live_program_name(base: &str) -> String {
    format!("{base}_live")
}

/// How a zero-waste twin's scratch bytes relate to its exact program's at the same capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveTwinScratch {
    /// Every scratch operand has the exact program's bytes (the default contract).
    Exact,
    /// The twin lays out its scratch differently, and every operand needs at most the exact
    /// program's bytes (and more than zero), so the twin runs in the scratch the exact program
    /// is charged for. The LFM3 NVFP4 W4A4 FFN twin cuts 16-row chunks (SparkInfer
    /// `A4_LIVE_TILE_ROWS`) where the exact program cuts 128-row chunks.
    WithinExact,
}

/// Checks that `live` is the zero-waste twin of exact-row `base` (#309 shared programs).
///
/// The twin keeps the exact program's pointers in order plus a trailing `live_rows_ptr`,
/// the same scalars and scratch operands, and the same geometry plus `live_rows: true`.
/// `exempt` names geometry keys the twin may change (a trellis core twin is compiled at the
/// 64-row live limit, so its `max_rows` and `exact_row_cap` differ); capacity and scratch
/// bytes may then differ too. Without exemptions both must match exactly.
pub fn validate_live_twin(
    base: &crate::programs::ProgramSpec,
    live: &crate::programs::ProgramSpec,
    exempt: &[&str],
) -> anyhow::Result<()> {
    validate_live_twin_with_scratch(base, live, exempt, LiveTwinScratch::Exact)
}

/// [`validate_live_twin`] with a declared [`LiveTwinScratch`] rule. Without exemptions the
/// capacity must match and every scratch operand must follow `scratch`.
pub fn validate_live_twin_with_scratch(
    base: &crate::programs::ProgramSpec,
    live: &crate::programs::ProgramSpec,
    exempt: &[&str],
    scratch: LiveTwinScratch,
) -> anyhow::Result<()> {
    let name = &live.name;
    anyhow::ensure!(*name == live_program_name(&base.name), "{name}: not the live twin of {}", base.name);
    anyhow::ensure!(
        live.pointers.len() == base.pointers.len() + 1
            && live.pointers[..base.pointers.len()] == base.pointers[..]
            && live.pointers.last().map(String::as_str) == Some(LIVE_ROWS_POINTER),
        "{name}: pointers must be {}'s plus a trailing {LIVE_ROWS_POINTER}",
        base.name
    );
    anyhow::ensure!(live.scalar_kinds == base.scalar_kinds, "{name}: scalar ABI differs from {}", base.name);
    anyhow::ensure!(
        live.scratch.len() == base.scratch.len() && live.scratch.keys().all(|k| base.scratch.contains_key(k)),
        "{name}: scratch operands differ from {}",
        base.name
    );
    if exempt.is_empty() {
        anyhow::ensure!(live.capacity_rows == base.capacity_rows, "{name}: capacity differs from {}", base.name);
        match scratch {
            LiveTwinScratch::Exact => anyhow::ensure!(
                live.scratch == base.scratch,
                "{name}: scratch bytes differ from {}",
                base.name
            ),
            LiveTwinScratch::WithinExact => {
                for (operand, &bytes) in &live.scratch {
                    let exact = base.scratch[operand];
                    anyhow::ensure!(
                        bytes > 0 && bytes <= exact,
                        "{name}: scratch {operand} needs {bytes} bytes, outside the exact program {}'s 1..={exact}",
                        base.name
                    );
                }
            }
        }
    } else {
        anyhow::ensure!(
            live.capacity_rows > 0 && live.capacity_rows <= base.capacity_rows,
            "{name}: capacity {} exceeds {}'s {}",
            live.capacity_rows,
            base.name,
            base.capacity_rows
        );
    }
    anyhow::ensure!(live.geometry["live_rows"] == true, "{name}: geometry lacks live_rows: true");
    let (Some(live_geometry), Some(base_geometry)) = (live.geometry.as_object(), base.geometry.as_object()) else {
        anyhow::bail!("{name}: geometry must be an object");
    };
    anyhow::ensure!(base_geometry.get("live_rows").is_none_or(|v| v == false), "{}: exact-row program is live", base.name);
    let keys: BTreeSet<&str> = live_geometry.keys().chain(base_geometry.keys()).map(String::as_str)
        .filter(|key| *key != "live_rows" && !exempt.contains(key)).collect();
    for key in keys {
        anyhow::ensure!(
            live_geometry.get(key) == base_geometry.get(key),
            "{name}: geometry {key} differs from {}",
            base.name
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn decode_step_header_matches_c_abi() {
        assert_eq!(size_of::<DecodeStepHeader>(), 16);
        assert_eq!(align_of::<DecodeStepHeader>(), 16);
        assert_eq!(offset_of!(DecodeStepHeader, live_rows), 0);
        assert_eq!(offset_of!(DecodeStepHeader, bucket_rows), 4);
        assert_eq!(offset_of!(DecodeStepHeader, flags), 8);
        assert_eq!(offset_of!(DecodeStepHeader, stripe2_live_rows), DECODE_STEP_HEADER_STRIPE2_OFFSET);
        assert_eq!(DECODE_STEP_HEADER_STRIPE2_OFFSET, 12);

        // Verify C header defines matching offset & field name.
        let c_header = include_str!("../../../../../native/shared/include/cuteafd_decode_step.h");
        assert!(c_header.contains("CUTEAFD_DECODE_STEP_HEADER_STRIPE2_OFFSET 12u"));
        assert!(c_header.contains("uint32_t stripe2_live_rows;"));

        let h = DecodeStepHeader::new(5, 8, true).unwrap();
        assert_eq!((h.live_rows, h.bucket_rows, h.flags, h.stripe2_live_rows), (5, 8, DECODE_STEP_FLAG_SPEC, 0));
        assert_eq!(&h.as_bytes()[0..4], &5u32.to_le_bytes());
        assert_eq!(&h.as_bytes()[12..16], &0u32.to_le_bytes());

        // Exhaustive 1..=128 check: stripe2_live_rows == live_rows.saturating_sub(64).
        for live in 1usize..=128 {
            let bucket = if live <= 64 { 64 } else if live <= 96 { 96 } else { 128 };
            let hdr = DecodeStepHeader::new(live, bucket, live > 1).unwrap();
            let expected_s2 = live.saturating_sub(64) as u32;
            assert_eq!(hdr.live_rows, live as u32);
            assert_eq!(hdr.bucket_rows, bucket as u32);
            assert_eq!(hdr.stripe2_live_rows, expected_s2);
            assert_eq!(&hdr.as_bytes()[12..16], &expected_s2.to_le_bytes());
        }

        // Unrelated families constructing >128 headers preserve live_rows/bucket_rows/flags unchanged.
        let wide_unrelated = DecodeStepHeader::new(200, 256, false).unwrap();
        assert_eq!(
            (wide_unrelated.live_rows, wide_unrelated.bucket_rows, wide_unrelated.flags, wide_unrelated.stripe2_live_rows),
            (200, 256, 0, 136)
        );

        // Production constructor keeps rejecting live_rows == 0 and live_rows > bucket_rows.
        assert!(DecodeStepHeader::new(0, 8, false).is_err());
        assert!(DecodeStepHeader::new(9, 8, false).is_err());

        // Test-only constructor supports zero-live replay testing without altering production API.
        let zero = DecodeStepHeader::new_zero_for_test(128, false).unwrap();
        assert_eq!((zero.live_rows, zero.bucket_rows, zero.flags, zero.stripe2_live_rows), (0, 128, 0, 0));
        assert!(DecodeStepHeader::new_zero_for_test(0, false).is_err());
    }

    #[test]
    fn decode_step_header_device_ref_enforces_owner_extent_alignment_and_device() {
        use std::ffi::c_void;
        let mk = |ptr: usize, bytes: usize, device_id: i32, flags: u64| crate::CuteafdDeviceBuffer {
            ptr: ptr as *mut c_void,
            bytes,
            device_id,
            flags,
        };
        let valid16 = DecodeStepHeaderDeviceRef::from_buffer(mk(0x10000, 16, 0, 0)).unwrap();
        assert_eq!(valid16.device_id(), 0);
        assert_eq!(valid16.bytes(), 16);
        assert_eq!(valid16.address(), 0x10000);
        assert_eq!(valid16.live_rows_ptr() as usize, 0x10000);
        assert_eq!(valid16.stripe2_live_rows_ptr() as usize, 0x1000c);
        assert_eq!(valid16.stripe_live_rows_ptr(0).unwrap() as usize, 0x10000);
        assert_eq!(valid16.stripe_live_rows_ptr(1).unwrap() as usize, 0x1000c);
        assert!(valid16.stripe_live_rows_ptr(2).is_err(), "16B buffer must reject stripe 2");
        assert_eq!(valid16.as_ptr() as usize, 0x10000);

        let valid48 = DecodeStepHeaderDeviceRef::from_buffer(mk(0x30000, DECODE_STEP_EXTENDED_HEADER_BYTES, 0, 0)).unwrap();
        assert_eq!(valid48.stripe_live_rows_ptr(0).unwrap() as usize, 0x30000);
        assert_eq!(valid48.stripe_live_rows_ptr(1).unwrap() as usize, 0x3000c);
        for s in 2..DECODE_STEP_MAX_STRIPES {
            assert_eq!(
                valid48.stripe_live_rows_ptr(s).unwrap() as usize,
                0x30000 + DECODE_STEP_HEADER_STRIPE3_OFFSET + 4 * (s - 2),
                "stripe {s}"
            );
        }
        assert!(valid48.stripe_live_rows_ptr(DECODE_STEP_MAX_STRIPES).is_err());

        for live in [1usize, 64, 65, 128, 129, 256, 384, 512] {
            let hdr = DecodeStepStripeHeader::new(live, 512, true).unwrap();
            assert_eq!(hdr.base.live_rows, live as u32);
            assert_eq!(hdr.base.stripe2_live_rows, live.saturating_sub(64) as u32);
            for (i, &val) in hdr.extra_stripes.iter().enumerate() {
                assert_eq!(val, live.saturating_sub(64 * (i + 2)) as u32, "live={live} i={i}");
            }
        }

        let valid256 = DecodeStepHeaderDeviceRef::from_buffer(mk(0x20000, 256, 1, 0)).unwrap();
        assert_eq!(valid256.device_id(), 1);
        assert_eq!(valid256.stripe2_live_rows_ptr() as usize, 0x2000c);

        // Highest 16-byte-aligned non-wrapping synthetic address (no host backing allocation).
        let high_base = usize::MAX - 31;
        let valid_high = DecodeStepHeaderDeviceRef::from_buffer(mk(high_base, 16, 0, 0)).unwrap();
        assert_eq!(valid_high.live_rows_ptr() as usize, high_base);
        assert_eq!(valid_high.stripe2_live_rows_ptr() as usize, high_base + DECODE_STEP_HEADER_STRIPE2_OFFSET);

        // Reject null, short (<16B), misaligned (4B/8B aligned), negative device, nonzero flags, overflow.
        for (label, bad) in [
            ("null", mk(0, 16, 0, 0)),
            ("short_4b", mk(0x10000, 4, 0, 0)),
            ("short_15b", mk(0x10000, 15, 0, 0)),
            ("misaligned_4", mk(0x10004, 16, 0, 0)),
            ("misaligned_8", mk(0x10008, 16, 0, 0)),
            ("neg_device", mk(0x10000, 16, -1, 0)),
            ("nonzero_flags", mk(0x10000, 16, 0, 1)),
            ("overflow", mk(usize::MAX - 15, 32, 0, 0)),
        ] {
            assert!(
                DecodeStepHeaderDeviceRef::from_buffer(bad).is_err(),
                "{label} must be rejected"
            );
        }
    }

    #[test]
    fn every_live_decode_abi_symbol_maps_uniquely_to_requirement_flags() {
        let all = LiveDecodeAbiRequirements::all().symbols();
        assert_eq!(all, LiveDecodeAbiSymbol::ALL);
        assert!(LiveDecodeAbiRequirements::default().symbols().is_empty());

        let names: BTreeSet<&str> = LiveDecodeAbiSymbol::ALL.iter().map(|s| s.c_name()).collect();
        assert_eq!(names.len(), LiveDecodeAbiSymbol::ALL.len());
        for sym in LiveDecodeAbiSymbol::ALL {
            assert_eq!(sym.c_name().as_bytes(), sym.symbol_bytes());
            assert!(
                sym.c_name().ends_with("_live") || sym.c_name().ends_with("_live_async"),
                "{}",
                sym.c_name()
            );
        }

        // Verify each individual requirement flag yields exactly its matching symbol,
        // explicitly including the 3 symbols previously omitted from the fixed probe
        // (`vocab_head_rows`, `logits_greedy_f32`, `router_select_softmax`) and `rtx_tp2_sum`.
        let cases: [(LiveDecodeAbiRequirements, LiveDecodeAbiSymbol, &str); 14] = [
            (
                LiveDecodeAbiRequirements { router_select: true, ..Default::default() },
                LiveDecodeAbiSymbol::RouterSelect,
                "cuteafd_router_select_live",
            ),
            (
                LiveDecodeAbiRequirements { router_select_grouped: true, ..Default::default() },
                LiveDecodeAbiSymbol::RouterSelectGrouped,
                "cuteafd_router_select_grouped_live",
            ),
            (
                LiveDecodeAbiRequirements { router_select_softmax: true, ..Default::default() },
                LiveDecodeAbiSymbol::RouterSelectSoftmax,
                "cuteafd_router_select_softmax_live",
            ),
            (
                LiveDecodeAbiRequirements { embed_gather_bf16: true, ..Default::default() },
                LiveDecodeAbiSymbol::EmbedGatherBf16,
                "cuteafd_cuda_embed_gather_bf16_live_async",
            ),
            (
                LiveDecodeAbiRequirements { vocab_head_rows: true, ..Default::default() },
                LiveDecodeAbiSymbol::VocabHeadRows,
                "cuteafd_vocab_head_rows_live",
            ),
            (
                LiveDecodeAbiRequirements { logits_greedy_f32: true, ..Default::default() },
                LiveDecodeAbiSymbol::LogitsGreedyF32,
                "cuteafd_cuda_logits_greedy_f32_live_async",
            ),
            (
                LiveDecodeAbiRequirements { add_tp2_shared: true, ..Default::default() },
                LiveDecodeAbiSymbol::AddTp2Shared,
                "cuteafd_add_tp2_shared_live_async",
            ),
            (
                LiveDecodeAbiRequirements { rtx_tp2_partial: true, ..Default::default() },
                LiveDecodeAbiSymbol::RtxTp2Partial,
                "cuteafd_rtx_tp2_partial_live_async",
            ),
            (
                LiveDecodeAbiRequirements { rtx_tp2_sum: true, ..Default::default() },
                LiveDecodeAbiSymbol::RtxTp2Sum,
                "cuteafd_rtx_tp2_sum_live_async",
            ),
            (
                LiveDecodeAbiRequirements { peer_add_bf16: true, ..Default::default() },
                LiveDecodeAbiSymbol::PeerAddBf16,
                "cuteafd_peer_add_bf16_live_async",
            ),
            (
                LiveDecodeAbiRequirements { load_narrow_f32_bf16: true, ..Default::default() },
                LiveDecodeAbiSymbol::LoadNarrowF32Bf16,
                "cuteafd_load_narrow_f32_bf16_live",
            ),
            (
                LiveDecodeAbiRequirements { bf16_f32_add: true, ..Default::default() },
                LiveDecodeAbiSymbol::Bf16F32Add,
                "cuteafd_bf16_f32_add_live_async",
            ),
            (
                LiveDecodeAbiRequirements { copy_rows: true, ..Default::default() },
                LiveDecodeAbiSymbol::CopyRows,
                "cuteafd_copy_rows_live_async",
            ),
            (
                LiveDecodeAbiRequirements { zero_rows: true, ..Default::default() },
                LiveDecodeAbiSymbol::ZeroRows,
                "cuteafd_zero_rows_live_async",
            ),
        ];
        for (req, sym, expected_name) in cases {
            assert_eq!(req.symbols(), vec![sym]);
            assert_eq!(sym.c_name(), expected_name);
        }
    }

    #[test]
    fn per_requirement_probe_checks_each_symbol_independently() {
        // Empty requirement passes even when zero symbols exist.
        assert!(collect_missing_live_decode_abi(LiveDecodeAbiRequirements::default(), |_| false).is_empty());

        // Dropping any single symbol causes only queries requiring that symbol to fail.
        for omitted in LiveDecodeAbiSymbol::ALL {
            let has = |sym: LiveDecodeAbiSymbol| sym != omitted;
            assert_eq!(
                collect_missing_live_decode_abi([omitted, omitted], has),
                vec![omitted.c_name()],
                "missing symbol {omitted:?} must be reported once"
            );
            assert_eq!(
                collect_missing_live_decode_abi(LiveDecodeAbiRequirements::all(), has),
                vec![omitted.c_name()],
                "all-symbol probe must catch omitted {omitted:?}"
            );
            let others = LiveDecodeAbiSymbol::ALL.into_iter().filter(|&s| s != omitted);
            assert!(
                collect_missing_live_decode_abi(others, has).is_empty(),
                "probe excluding {omitted:?} must succeed"
            );
        }

        // Multiple missing symbols are reported deduplicated and sorted by C symbol name.
        let missing = collect_missing_live_decode_abi(
            LiveDecodeAbiRequirements {
                vocab_head_rows: true,
                logits_greedy_f32: true,
                router_select_softmax: true,
                router_select: true,
                ..Default::default()
            },
            |sym| sym == LiveDecodeAbiSymbol::RouterSelect,
        );
        assert_eq!(
            missing,
            vec![
                "cuteafd_cuda_logits_greedy_f32_live_async",
                "cuteafd_router_select_softmax_live",
                "cuteafd_vocab_head_rows_live",
            ]
        );
    }

    fn spec(name: &str, pointers: &[&str], capacity: u32, scratch: u64, geometry: serde_json::Value)
        -> crate::programs::ProgramSpec {
        crate::programs::ProgramSpec {
            name: name.into(),
            pointers: pointers.iter().map(|p| p.to_string()).collect(),
            scalar_kinds: b"i".to_vec(),
            scratch: [("scratch".to_string(), scratch)].into_iter().collect(),
            capacity_rows: capacity,
            geometry,
        }
    }

    #[test]
    fn live_twin_validation_requires_trailing_pointer_and_unchanged_geometry() {
        use serde_json::json;
        let base = spec("p", &["x", "out", "scratch"], 64, 256, json!({"n": 8, "max_rows": 64}));
        let live = spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 256,
            json!({"n": 8, "max_rows": 64, "live_rows": true}));
        assert_eq!(live_program_name("p"), "p_live");
        validate_live_twin(&base, &live, &[]).unwrap();

        let reject = |live: crate::programs::ProgramSpec, exempt: &[&str], needle: &str| {
            let err = validate_live_twin(&base, &live, exempt).unwrap_err().to_string();
            assert!(err.contains(needle), "{needle}: {err}");
        };
        reject(crate::programs::ProgramSpec { name: "q_live".into(), ..live.clone() }, &[], "not the live twin");
        reject(spec("p_live", &["x", "out", "scratch"], 64, 256, live.geometry.clone()), &[], "trailing");
        reject(spec("p_live", &["out", "x", "scratch", "live_rows_ptr"], 64, 256, live.geometry.clone()), &[], "trailing");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows"], 64, 256, live.geometry.clone()), &[], "trailing");
        reject(crate::programs::ProgramSpec { scalar_kinds: b"ii".to_vec(), ..live.clone() }, &[], "scalar ABI");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 512, live.geometry.clone()), &[], "scratch bytes");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 128, live.geometry.clone()), &[], "scratch bytes");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 4096, 256, live.geometry.clone()), &[], "capacity");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 256, json!({"n": 8, "max_rows": 64})), &[], "live_rows: true");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 256,
            json!({"n": 16, "max_rows": 64, "live_rows": true})), &[], "geometry n");
        reject(spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 256,
            json!({"n": 8, "max_rows": 64, "route": "w8a8", "live_rows": true})), &[], "geometry route");

        // A 64-row trellis core twin of a 4096-row base: only exempt keys, capacity and scratch bytes move.
        let wide = spec("p", &["x", "out", "scratch"], 4096, 9999, json!({"n": 8, "max_rows": 4096}));
        let narrow = spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 256,
            json!({"n": 8, "max_rows": 64, "live_rows": true}));
        validate_live_twin(&wide, &narrow, &["max_rows"]).unwrap();
        assert!(validate_live_twin(&wide, &narrow, &[]).is_err());
        let over = spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 8192, 256,
            json!({"n": 8, "max_rows": 8192, "live_rows": true}));
        assert!(validate_live_twin(&wide, &over, &["max_rows"]).unwrap_err().to_string().contains("exceeds"));
    }

    #[test]
    fn live_twin_scratch_within_exact_is_declared_and_bounded() {
        use serde_json::json;
        let base = spec("p", &["x", "out", "scratch"], 64, 256, json!({"n": 8, "max_rows": 64}));
        let twin = |capacity, scratch| spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], capacity, scratch,
            json!({"n": 8, "max_rows": 64, "live_rows": true}));
        let within = |live: &crate::programs::ProgramSpec| {
            validate_live_twin_with_scratch(&base, live, &[], LiveTwinScratch::WithinExact)
        };
        // A smaller layout is legal only when declared; equal bytes satisfy both rules.
        within(&twin(64, 128)).unwrap();
        within(&twin(64, 256)).unwrap();
        assert!(validate_live_twin(&base, &twin(64, 128), &[]).unwrap_err().to_string().contains("scratch bytes"));
        // More than the exact program's charge, none at all, or another capacity fails closed.
        let error = within(&twin(64, 257)).unwrap_err().to_string();
        assert!(error.contains("needs 257 bytes") && error.contains("1..=256"), "{error}");
        assert!(within(&twin(64, 0)).unwrap_err().to_string().contains("needs 0 bytes"));
        assert!(within(&twin(4096, 128)).unwrap_err().to_string().contains("capacity"));
        // The rule relaxes only bytes: operands, pointers and geometry still match.
        let renamed = crate::programs::ProgramSpec {
            scratch: [("workspace".to_string(), 128)].into_iter().collect(),
            ..twin(64, 128)
        };
        assert!(within(&renamed).unwrap_err().to_string().contains("scratch operands"));
        let regeometried = spec("p_live", &["x", "out", "scratch", "live_rows_ptr"], 64, 128,
            json!({"n": 16, "max_rows": 64, "live_rows": true}));
        assert!(within(&regeometried).unwrap_err().to_string().contains("geometry n"));
    }

    #[cfg(feature = "test-support")]
    #[test]
    fn native_library_probe_checks_every_symbol_against_real_dso() -> anyhow::Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // The CPU lifetime fixture emulates only the live row copy and zeroing on host
        // memory and exports none of the other CUDA *_live kernels; an empty requirement
        // set must never vacuously open a bucketed-graph gate.
        let emulated = [LiveDecodeAbiSymbol::CopyRows, LiveDecodeAbiSymbol::ZeroRows];
        assert!(!library.has_live_decode_abi(LiveDecodeAbiRequirements::default()));
        assert!(library.has_live_decode_abi(emulated));
        for sym in LiveDecodeAbiSymbol::ALL {
            let present = emulated.contains(&sym);
            assert_eq!(library.has_live_decode_symbol(sym), present, "{sym:?}");
            assert_eq!(library.has_live_decode_abi([sym]), present, "{sym:?}");
            let missing = if present { Vec::new() } else { vec![sym.c_name()] };
            assert_eq!(library.missing_live_decode_abi([sym]), missing, "{sym:?}");
        }
        let all_missing = library.missing_live_decode_abi(LiveDecodeAbiRequirements::all());
        let mut expected: Vec<&str> = LiveDecodeAbiSymbol::ALL.iter().filter(|s| !emulated.contains(s))
            .map(|s| s.c_name()).collect();
        expected.sort_unstable();
        assert_eq!(all_missing, expected);
        Ok(())
    }
}
