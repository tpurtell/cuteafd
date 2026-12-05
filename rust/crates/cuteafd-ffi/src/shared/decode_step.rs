//! Shared 16-byte device step header (`native/shared/include/cuteafd_decode_step.h`)
//! uploaded once per bucketed decode/verify step before CUDA graph replay, plus
//! per-requirement probing for native `*_live` ABI symbols in `libcuteafd_native.so`.
//!
//! `live_rows` is fixed at byte offset 0 so the header's device address doubles as
//! `const uint32_t* live_rows_ptr` for every zero-waste CUDA and b12x AOT kernel.

use std::collections::BTreeSet;

/// `flags` bit set on speculative verify steps (`CUTEAFD_DECODE_STEP_FLAG_SPEC`).
pub const DECODE_STEP_FLAG_SPEC: u32 = 1;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStepHeader {
    pub live_rows: u32,
    pub bucket_rows: u32,
    pub flags: u32,
    pub reserved: u32,
}

impl DecodeStepHeader {
    pub fn new(live_rows: usize, bucket_rows: usize, spec: bool) -> anyhow::Result<Self> {
        anyhow::ensure!(
            live_rows > 0 && live_rows <= bucket_rows,
            "invalid decode step header extent {live_rows}/{bucket_rows}"
        );
        Ok(Self {
            live_rows: u32::try_from(live_rows)?,
            bucket_rows: u32::try_from(bucket_rows)?,
            flags: if spec { DECODE_STEP_FLAG_SPEC } else { 0 },
            reserved: 0,
        })
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        // SAFETY: `DecodeStepHeader` is 16-byte `#[repr(C, align(16))]` POD of four `u32`s with no padding.
        unsafe { &*(self as *const Self).cast::<[u8; 16]>() }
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
}

impl LiveDecodeAbiSymbol {
    /// Every shared zero-waste `*live_rows_ptr` native ABI symbol exported by `libcuteafd_native.so`.
    pub const ALL: [Self; 11] = [
        Self::RouterSelect,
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
    ];

    /// Exact C symbol name exported by `libcuteafd_native.so`.
    pub const fn c_name(self) -> &'static str {
        match self {
            Self::RouterSelect => "cuteafd_router_select_live",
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
}

impl LiveDecodeAbiRequirements {
    /// Requirement set enabling every shared native `*_live` ABI symbol.
    pub const fn all() -> Self {
        Self {
            router_select: true,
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
        }
    }

    /// Returns the enabled [`LiveDecodeAbiSymbol`]s in deterministic order.
    pub fn symbols(self) -> Vec<LiveDecodeAbiSymbol> {
        let pairs = [
            (self.router_select, LiveDecodeAbiSymbol::RouterSelect),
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
        assert_eq!(offset_of!(DecodeStepHeader, reserved), 12);
        let h = DecodeStepHeader::new(5, 8, true).unwrap();
        assert_eq!((h.live_rows, h.bucket_rows, h.flags, h.reserved), (5, 8, DECODE_STEP_FLAG_SPEC, 0));
        assert_eq!(&h.as_bytes()[0..4], &5u32.to_le_bytes());
        assert!(DecodeStepHeader::new(0, 8, false).is_err());
        assert!(DecodeStepHeader::new(9, 8, false).is_err());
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
        let cases: [(LiveDecodeAbiRequirements, LiveDecodeAbiSymbol, &str); 11] = [
            (
                LiveDecodeAbiRequirements { router_select: true, ..Default::default() },
                LiveDecodeAbiSymbol::RouterSelect,
                "cuteafd_router_select_live",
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

    #[cfg(feature = "test-support")]
    #[test]
    fn native_library_probe_checks_every_symbol_against_real_dso() -> anyhow::Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // The CPU lifetime fixture exports none of the CUDA *_live kernels, and an empty
        // requirement set must never vacuously open a bucketed-graph gate.
        assert!(!library.has_live_decode_abi(LiveDecodeAbiRequirements::default()));
        for sym in LiveDecodeAbiSymbol::ALL {
            assert!(!library.has_live_decode_symbol(sym), "{sym:?}");
            assert!(!library.has_live_decode_abi([sym]), "{sym:?}");
            assert_eq!(library.missing_live_decode_abi([sym]), vec![sym.c_name()], "{sym:?}");
        }
        let all_missing = library.missing_live_decode_abi(LiveDecodeAbiRequirements::all());
        let mut expected: Vec<&str> = LiveDecodeAbiSymbol::ALL.iter().map(|s| s.c_name()).collect();
        expected.sort_unstable();
        assert_eq!(all_missing, expected);
        Ok(())
    }
}
