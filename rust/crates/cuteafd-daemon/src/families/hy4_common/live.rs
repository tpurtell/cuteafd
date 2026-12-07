//! HY4 rank-local decode programs. Each live program is bound to the same
//! physical device, KV record, scalar ABI and admitted scratch as its exact sibling.
//!
//! Zero-waste live buckets are a qualification option (`--decode-graph-buckets on`).
//! Unset, `auto` and `off` keep dev's exact-row graphs: no `*_live` module is loaded,
//! the capture header stays null and every [`LivePrograms::launch`] is the exact
//! program's own launch.
use crate::shared::decode_graph::{
    resolve_decode_graph_buckets, DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use std::{cell::Cell, collections::HashMap, ffi::c_void};

/// Whether HY4 and HY4-Flash have cleared bitwise spec == decode, on == off and the ABBA
/// no-regression gate for zero-waste live buckets. Until then unset/`auto` keep exact rows.
pub(crate) const LIVE_QUALIFIED: bool = false;

/// HY4 MLA/DSA decode programs are exported for at most 64 rows.
pub(crate) const LIVE_MAX_ROWS: usize = 64;

/// The distinct zero-waste buckets a `decode_rows` workspace captures.
pub(crate) fn live_ladder(decode_rows: usize) -> Vec<usize> {
    let mut buckets: Vec<_> = (1..=decode_rows)
        .map(|rows| crate::shared::decode_graph::zero_waste_row_bucket(rows, decode_rows))
        .collect();
    buckets.dedup();
    buckets
}

/// The `*_live` twins of `exact` programs absent from the loaded manifest.
pub(crate) fn missing_twins(programs: &Programs<'_>, exact: &[&Program<'_>]) -> Vec<String> {
    exact.iter().map(|p| cuteafd_ffi::live_program_name(&p.spec().name))
        .filter(|name| !matches!(programs.spec_optional(name), Ok(Some(_))))
        .collect()
}

/// The live ladder a HY4 engine captures, or `None` for dev's exact-row graphs.
/// Shared resolver order: `off` and graphs that will not capture (`--decode-graphs
/// false`, or a zero reserve on every rank) keep exact rows; unqualified `auto` keeps
/// them without probing; `on` fails closed on decode rows past the MLA decode export,
/// any `missing` live program, or a projection route threshold the ladder straddles.
pub(crate) fn resolve_live_buckets(
    family: &str, mode: DecodeGraphBuckets, graphs: DecodeGraphState, decode_rows: usize,
    missing: impl FnOnce(&[usize]) -> Vec<String>,
    thresholds: impl FnOnce(&[usize]) -> Result<()>,
) -> Result<Option<Vec<usize>>> {
    let buckets = live_ladder(decode_rows);
    let active = resolve_decode_graph_buckets(family, mode, graphs, &buckets,
        || {
            if mode == DecodeGraphBuckets::Auto && !LIVE_QUALIFIED {
                return LiveDecodeRequirements::ineligible("HY4 live buckets await physical qualification");
            }
            if decode_rows == 0 || decode_rows > LIVE_MAX_ROWS {
                return LiveDecodeRequirements::ineligible(format!(
                    "HY4 MLA decode exports support 1..={LIVE_MAX_ROWS} rows, not {decode_rows}"));
            }
            LiveDecodeRequirements::checked(Vec::new(), missing(&buckets))
        },
        thresholds)?;
    Ok(active.then_some(buckets))
}

#[derive(Default)]
pub(crate) struct LivePrograms<'a> {
    entries: HashMap<String, Program<'a>>,
    header: Cell<*mut c_void>,
}

impl<'a> LivePrograms<'a> {
    pub(crate) fn load(
        programs: &'a Programs<'a>,
        required: &[&Program<'_>],
        max_rows: usize,
    ) -> Result<Self> {
        let mut result = Self::default();
        for exact in required {
            let spec = exact.spec();
            let name = format!("{}_live", spec.name);
            let mut pointers: Vec<_> = spec.pointers.iter().map(String::as_str).collect();
            pointers.push("live_rows_ptr");
            let program = programs.program(&name, &pointers)?;
            let live = program.spec();
            cuteafd_ffi::validate_live_twin(spec, live, &[])?;
            ensure!(
                live.capacity_rows as usize >= max_rows,
                "{name} supports {} decode rows, requested {max_rows}",
                live.capacity_rows
            );
            result.entries.insert(spec.name.clone(), program);
        }
        Ok(result)
    }

    pub(crate) fn header(&self) -> *const u32 {
        self.header.get().cast()
    }

    pub(crate) fn with_header<T>(
        &self,
        header: *mut c_void,
        run: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        ensure!(
            !header.is_null() && self.header.get().is_null(),
            "invalid HY4 capture header scope"
        );
        struct ClearHeader<'a>(&'a Cell<*mut c_void>);
        impl Drop for ClearHeader<'_> {
            fn drop(&mut self) {
                self.0.set(std::ptr::null_mut());
            }
        }

        self.header.set(header);
        let _guard = ClearHeader(&self.header);
        run()
    }

    /// # Safety
    /// The caller retains each pointer's backing allocation through stream drain.
    pub(crate) unsafe fn launch(
        &self,
        exact: &Program<'_>,
        pointers: &[*mut c_void],
        scalars: &[Scalar],
        stream: *mut c_void,
    ) -> Result<()> {
        let header = self.header.get();
        if header.is_null() {
            // SAFETY: the caller supplied the exact program's buffers.
            return unsafe { exact.launch(pointers, scalars, stream) };
        }
        let live = self
            .entries
            .get(&exact.spec().name)
            .with_context(|| format!("missing HY4 live binding for {}", exact.spec().name))?;
        let mut args = pointers.to_vec();
        args.push(header);
        // SAFETY: load verified the trailing header ABI. The wave arena owns its storage.
        unsafe { live.launch(&args, scalars, stream) }
    }
}

/// Extend one rank's row-major DSA page table and write destinations. Zero
/// candidates make the harmless page-table fillers unreachable to attention.
pub(crate) fn pad_dsa_tables(
    live: usize,
    bucket: usize,
    stride: usize,
    slots: &mut Vec<u8>,
    lengths: &mut Vec<u8>,
    pages: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        live > 0 && live <= bucket && stride > 0,
        "invalid HY4 DSA bucket geometry"
    );
    ensure!(
        slots.len() == live * 8 && lengths.len() == live * 4 && pages.len() == live * stride * 4,
        "incomplete HY4 DSA metadata before padding"
    );
    for row in live..bucket {
        let pad = crate::shared::decode_graph::masked_row(row);
        slots.extend_from_slice(&pad.kv_slot.to_le_bytes());
        lengths.extend_from_slice(&pad.cache_length.to_le_bytes());
    }
    pages.resize(bucket * stride * 4, 0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_buckets_resolve_auto_exact_and_fail_on_closed() {
        use DecodeGraphBuckets::{Auto, Off, On};
        use DecodeGraphState::{Captured, NoReserve, Off as Eager};
        let none = |_: &[usize]| Vec::new();
        let aligned = |_: &[usize]| Ok(());
        let ladder = vec![1, 4, 8, 16, 32, 48, 64];
        assert!(!LIVE_QUALIFIED);
        assert_eq!(live_ladder(64), ladder);
        assert_eq!(live_ladder(40), vec![1, 4, 8, 16, 32, 40]);
        // Unqualified auto and off keep exact rows without probing the live programs.
        let probe = |_: &[usize]| -> Vec<String> { panic!("auto/off must not probe live programs") };
        let edges = |_: &[usize]| -> Result<()> { panic!("auto/off must not check route edges") };
        for mode in [Auto, Off] {
            for graphs in [Captured, NoReserve, Eager] {
                assert_eq!(resolve_live_buckets("hy4", mode, graphs, 64, probe, edges).unwrap(), None);
            }
        }
        assert_eq!(resolve_live_buckets("hy4", On, Captured, 64, none, aligned).unwrap(), Some(ladder.clone()));
        let seen = std::cell::RefCell::new(Vec::new());
        resolve_live_buckets("hy4", On, Captured, 64, |b| { seen.borrow_mut().extend_from_slice(b); Vec::new() },
            aligned).unwrap();
        assert_eq!(*seen.borrow(), ladder);
        // On fails closed: eager decode, an all-zero reserve, a missing twin, a straddled
        // route edge, decode rows past the MLA decode export.
        let missing = |_: &[usize]| vec!["hy4_ihc_pre_live".to_owned()];
        let straddled = |_: &[usize]| -> Result<()> { anyhow::bail!("skinny threshold 24 straddled") };
        for (graphs, rows, missing, edges, needle) in [
            (Eager, 64, None, false, "--decode-graphs true"),
            (NoReserve, 64, None, false, "GPU_GRAPH_RESERVE"),
            (Captured, 64, Some(missing), false, "hy4_ihc_pre_live"),
            (Captured, 64, None, true, "24"),
            (Captured, 96, None, false, "1..=64 rows"),
        ] {
            let err = resolve_live_buckets("hy4", On, graphs, rows, |b| missing.map(|m| m(b)).unwrap_or_default(),
                |b| if edges { straddled(b) } else { aligned(b) }).unwrap_err();
            assert!(format!("{err:#}").contains(needle), "{needle}: {err:#}");
        }
    }

    /// Fake-DSO trace: without a capture header (off, auto, prefill, eager decode)
    /// [`LivePrograms::launch`] dispatches the exact program with the exact operands and
    /// loads no `*_live` module; only a header-scoped launch dispatches the twin.
    #[test]
    fn exact_launch_without_header_and_twin_only_inside_capture() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use serde_json::json;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let entry = |name: &str, pointers: &[&str], geometry| json!({"name": name,
            "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
            "scalars": [{"type": "int32"}], "geometry": geometry, "capacity_rows": 64,
            "scratch_bytes_at_capacity": {}});
        let entries = [entry("hy4_ihc_pre", &["x", "out"], json!({"hidden": 6144})),
            entry("hy4_ihc_pre_live", &["x", "out", "live_rows_ptr"], json!({"hidden": 6144, "live_rows": true}))];
        fixture.register_programs(&library, &entries)?;
        let path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&path, json!({"programs": entries}).to_string())?;
        let programs = library.programs()?.with_manifest(&path)?;
        let ready = 0x5eed_u32;
        fixture.register_reply(&library, 0, ready, b'e')?;
        fixture.register_reply(&library, 1, ready, b'l')?;
        fixture.record_program_loads(&library)?;
        let exact = programs.program("hy4_ihc_pre", &["x", "out"])?;
        let mut input = ready;
        let mut out = 0_u32;
        let args = [std::ptr::from_mut(&mut input).cast(), std::ptr::from_mut(&mut out).cast()];
        let before = fixture.events()?;
        // Off/auto: the default (unloaded) set launches the exact program and loads no twin.
        let off = LivePrograms::default();
        // SAFETY: fake DSO; the operands are host words it reads synchronously.
        unsafe { off.launch(&exact, &args, &[Scalar::I32(3)], std::ptr::null_mut())? };
        let trace = |before: &str| -> Result<String> { Ok(fixture.events()?[before.len()..].replace(|c| !matches!(c, 'e' | 'l'), "")) };
        assert_eq!(trace(&before)?, "e");
        assert_eq!(fixture.loaded_programs(&library, &entries)?.into_iter().collect::<Vec<_>>(), ["hy4_ihc_pre"]);
        // On: outside a capture the same set still launches exact; inside, the twin.
        let on = LivePrograms::load(&programs, &[&exact], 64)?;
        let mut header = 3_u32;
        let before = fixture.events()?;
        // SAFETY: as above; the header word outlives the synchronous fake launch.
        unsafe { on.launch(&exact, &args, &[Scalar::I32(3)], std::ptr::null_mut())? };
        on.with_header(std::ptr::from_mut(&mut header).cast(), || unsafe {
            on.launch(&exact, &args, &[Scalar::I32(4)], std::ptr::null_mut())
        })?;
        unsafe { on.launch(&exact, &args, &[Scalar::I32(3)], std::ptr::null_mut())? };
        assert_eq!(trace(&before)?, "ele");
        Ok(())
    }

    #[test]
    fn capture_header_clears_on_unwind_and_can_be_reused() -> Result<()> {
        let programs = LivePrograms::default();
        let mut rows = 3_u32;
        let header = std::ptr::from_mut(&mut rows);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            programs.with_header(header.cast(), || -> Result<()> {
                panic!("interrupted capture")
            })
        }));
        assert_eq!(
            panic.unwrap_err().downcast_ref::<&str>(),
            Some(&"interrupted capture")
        );
        assert!(programs.header().is_null());
        assert_eq!(
            programs.with_header(header.cast(), || Ok(programs.header()))?,
            header.cast_const()
        );
        assert!(programs.header().is_null());
        Ok(())
    }

    #[test]
    fn sparse_metadata_preserves_owner_and_zero_candidate_rows() -> Result<()> {
        let mut slots: Vec<u8> = [68_i64, -1, 130]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let mut lengths: Vec<u8> = [5_i32, 0, 3]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let mut pages: Vec<u8> = [3_i32, 1, 0, 0, 9, 4]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let original = (slots.clone(), lengths.clone(), pages.clone());
        pad_dsa_tables(3, 4, 2, &mut slots, &mut lengths, &mut pages)?;
        assert_eq!(&slots[..24], original.0);
        assert_eq!(&lengths[..12], original.1);
        assert_eq!(&pages[..24], original.2);
        assert_eq!(&slots[24..], (-1_i64).to_le_bytes());
        assert_eq!(&lengths[12..], 0_i32.to_le_bytes());
        assert_eq!(&pages[24..], [0; 8]);
        Ok(())
    }
}
