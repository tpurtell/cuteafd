//! V4.1 zero-waste `*d_live_rows` ABI inventory
//! (`native/families/deepseek_v41/include/cuteafd_v41_live_rows.h`).
//!
//! Each `cuteafd_v41_*_live` entry point takes the exact-row arguments plus a
//! device `const uint32_t* live_rows_ptr` (the first word of the per-step
//! header). `rows` still selects the launch shape and arithmetic route; rows at
//! or above `*live_rows_ptr` are skipped whole. A null pointer is the exact-row
//! entry point. The typed wrappers are `*_live` methods on the owning ops
//! (`V41Hc`, `V41AttentionOps`, `V41Kv`, `V41SharedSwiGlu`).
use crate::NativeLibrary;

/// Every V4.1-native zero-waste entry point, in header order.
pub const V41_LIVE_DECODE_SYMBOLS: [&str; 13] = [
    "cuteafd_v41_hc_pre_live",
    "cuteafd_v41_hc_post_live",
    "cuteafd_v41_attention_norm_live",
    "cuteafd_v41_attention_rope_live",
    "cuteafd_v41_attention_kv_live",
    "cuteafd_v41_backbone_frequencies_live",
    "cuteafd_v41_target_embed_live",
    "cuteafd_v41_kv_pack_live",
    "cuteafd_v41_kv_store_live",
    "cuteafd_v41_compressed_kv_pack_live",
    "cuteafd_v41_compressed_kv_store_live",
    "cuteafd_v41_shared_swiglu_live",
    "cuteafd_v41_shared_tp2_swiglu_live",
];

impl NativeLibrary {
    /// The V4.1 zero-waste entry points this library does not export.
    pub fn v41_missing_live_symbols(&self) -> Vec<String> {
        V41_LIVE_DECODE_SYMBOLS.iter().filter(|symbol| {
            // SAFETY: presence lookup only; the pointer is never called.
            unsafe { self.lib.get::<*const std::ffi::c_void>(symbol.as_bytes()).is_err() }
        }).map(|symbol| (*symbol).to_owned()).collect()
    }
}

/// Resolves an optional `*_live` entry point; absent in older libraries.
///
/// # Safety
/// - `T` must be the exact C ABI signature of `symbol` as declared in
///   `cuteafd_v41_live_rows.h`.
/// - The returned function pointer is detached from `library`'s lifetime: the
///   caller must not call it after `library` is dropped (hold it in an owner
///   that borrows `library`).
pub(crate) unsafe fn optional<T: Copy>(library: &NativeLibrary, symbol: &[u8]) -> Option<T> {
    // SAFETY: the caller upholds the signature and lifetime contract above;
    // the lookup itself only reads the dynamic symbol table.
    unsafe { library.lib.get::<T>(symbol).ok().map(|resolved| *resolved) }
}

/// The live entry point for a non-null `live` pointer, failing closed when the
/// library lacks it (a bucketed capture must never silently pad).
pub(crate) fn require<T: Copy>(entry: Option<T>, symbol: &str) -> anyhow::Result<T> {
    entry.ok_or_else(|| anyhow::anyhow!("native library lacks zero-waste entry point {symbol}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_symbols_match_the_native_header_and_sources() {
        let header = include_str!("../../../../../../native/families/deepseek_v41/include/cuteafd_v41_live_rows.h");
        let sources = [
            include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_hc.cu"),
            include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_attention_ops.cu"),
            include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_kv.cu"),
            include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_fp8.cu"),
        ].concat();
        let declared: Vec<&str> = header.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|word| word.starts_with("cuteafd_v41_") && word.ends_with("_live")).collect();
        assert_eq!(declared, V41_LIVE_DECODE_SYMBOLS, "header order and inventory");
        for symbol in V41_LIVE_DECODE_SYMBOLS {
            assert!(sources.contains(&format!("extern \"C\" int32_t {symbol}(")), "{symbol} is not defined");
            // Exact-row fallback on a null pointer is part of the ABI.
            let body = &sources[sources.find(&format!("int32_t {symbol}(")).unwrap()..];
            let body = &body[..body.find("\n}").unwrap()];
            assert!(body.contains("if(!live_rows_ptr)") || body.contains("if (!live_rows_ptr)"),
                "{symbol} lacks the null exact-row fallback");
        }
        // Every live wrapper validates the pointer with the one shared check
        // (aligned, no wrap, disjoint from what the kernel writes).
        assert!(!sources.contains("valid(live"), "a live wrapper bypasses cuteafd_v41_live_ptr_ok");
        assert!(!sources.contains("reinterpret_cast<uintptr_t>(live)"), "a live wrapper bypasses cuteafd_v41_live_ptr_ok");
        assert_eq!(sources.matches("cuteafd_v41_live_ptr_ok(live").count(), 12,
            "one check per live wrapper (fp8 shares one for both widths)");
        assert!(header.contains("static inline bool cuteafd_v41_live_ptr_ok("));
        let exported = sources.matches("_live(").count();
        assert!(exported >= V41_LIVE_DECODE_SYMBOLS.len());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn live_pointer_check_rejects_overlap_and_wrapping_ranges_and_ignores_empty_ones() -> anyhow::Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // SAFETY: the fixture export has exactly this C signature, only reads
        // the three integers it is given, and `library` outlives every call.
        let check = unsafe { *library.lib.get::<unsafe extern "C" fn(*const u32, *const std::ffi::c_void, u64) -> i32>(
            b"fixture_v41_live_ptr_ok")? };
        let ok = |live: usize, written: usize, bytes: u64| unsafe {
            // SAFETY: the check compares addresses only; nothing is dereferenced.
            check(live as *const u32, written as *const std::ffi::c_void, bytes) == 1
        };
        // Disjoint ranges pass; a range ending exactly at the pointer does too.
        assert!(ok(0x1000, 0x2000, 64));
        assert!(ok(0x1000, 0x0f00, 0x100));
        // Overlap at the start, inside and at the last byte is rejected.
        assert!(!ok(0x1000, 0x1000, 4));
        assert!(!ok(0x1000, 0x0f00, 0x101));
        assert!(!ok(0x1000, 0x1003, 1));
        // Null, misaligned and wrapping live pointers are rejected.
        assert!(!ok(0, 0x2000, 64));
        assert!(!ok(0x1002, 0x2000, 64));
        assert!(!ok(usize::MAX - 3, 0x2000, 64));
        // An empty range overlaps nothing, even at the live pointer itself.
        assert!(ok(0x1000, 0x1000, 0));
        assert!(ok(0x1000, 0x1002, 0), "an empty range inside the live word is not an overlap");
        // A range that wraps the address space is invalid, not falsely disjoint.
        assert!(!ok(0x1000, usize::MAX - 15, 64));
        assert!(!ok(0x1000, 0x2000, u64::MAX));
        Ok(())
    }

    #[test]
    fn step_header_layout_matches_the_pilot() {
        let header = include_str!("../../../../../../native/families/deepseek_v41/include/cuteafd_v41_live_rows.h");
        let fields = &header[header.find("typedef struct").unwrap()..header.find("} cuteafd_v41_decode_step_header_t").unwrap()];
        let order: Vec<&str> = ["live_rows", "bucket_rows", "flags", "reserved"].into_iter()
            .filter(|field| fields.contains(&format!("uint32_t {field};"))).collect();
        assert_eq!(order, ["live_rows", "bucket_rows", "flags", "reserved"]);
        assert!(fields.find("live_rows").unwrap() < fields.find("bucket_rows").unwrap());
        assert!(fields.contains("aligned(16)"));
    }
}
