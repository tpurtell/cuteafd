//! HY4 rank-local decode programs. Each live program is bound to the same
//! physical device, KV record, scalar ABI and admitted scratch as its exact sibling.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use std::{cell::Cell, collections::HashMap, ffi::c_void};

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
