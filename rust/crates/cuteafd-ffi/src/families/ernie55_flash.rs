//! Ordinary ERNIE target rowwise producer bindings (not MLA-DSA).
use crate::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use anyhow::{Result, ensure};
use std::ffi::c_void;

type Situ =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
type Latent =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, *mut c_void) -> i32;

pub struct ErnieTargetOps<'a> {
    _library: &'a NativeLibrary,
    situ: Situ,
    latent: Latent,
}
impl NativeLibrary {
    pub fn ernie_target_ops(&self) -> Result<ErnieTargetOps<'_>> {
        // SAFETY: the two symbols have the target_ops.cu signatures.
        unsafe {
            Ok(ErnieTargetOps {
                _library: self,
                situ: *self.lib.get(b"cuteafd_ernie55_target_situ")?,
                latent: *self.lib.get(b"cuteafd_ernie55_target_latent_norm")?,
            })
        }
    }
}
fn check(rows: usize, output: Buffer, bytes: usize, inputs: &[(Buffer, usize)]) -> Result<()> {
    ensure!(
        (1..=4096).contains(&rows) && !output.ptr.is_null() && output.bytes >= bytes,
        "ERNIE target rowwise output"
    );
    let start = output.ptr as usize;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| anyhow::anyhow!("ERNIE output extent"))?;
    for &(b, size) in inputs {
        let base = b.ptr as usize;
        ensure!(
            !b.ptr.is_null()
                && b.device_id == output.device_id
                && b.bytes >= size
                && (base >= end || base.checked_add(size).is_some_and(|top| top <= start)),
            "ERNIE target rowwise input extent or alias"
        );
    }
    Ok(())
}
impl ErnieTargetOps<'_> {
    /// # Safety
    /// The retained BF16 buffers and stream are on one device.
    pub unsafe fn situ(
        &self,
        gate: Buffer,
        up: Buffer,
        out: Buffer,
        rows: usize,
        width: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            matches!(width, 1024 | 2048 | 7168 | 14336) && rows <= 4096,
            "ERNIE SiTU geometry"
        );
        let bytes = rows * width * 2;
        check(rows, out, bytes, &[(gate, bytes), (up, bytes)])?;
        // SAFETY: validated extents and caller's stream order.
        ensure!(
            unsafe { (self.situ)(gate.ptr, up.ptr, out.ptr, rows as i32, width as i32, stream) }
                == 0,
            "ERNIE SiTU launch"
        );
        Ok(())
    }
    /// # Safety
    /// `sum` is the completed F32 routed sum. All operands/stream retained.
    pub unsafe fn latent_norm(
        &self,
        sum: Buffer,
        weight: Buffer,
        out: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(rows <= 4096, "ERNIE latent rows");
        check(
            rows,
            out,
            rows * 2048 * 2,
            &[(sum, rows * 2048 * 4), (weight, 2048 * 2)],
        )?;
        // SAFETY: validated extents and caller's stream order.
        ensure!(
            unsafe { (self.latent)(sum.ptr, weight.ptr, out.ptr, rows as i32, stream) } == 0,
            "ERNIE latent norm launch"
        );
        Ok(())
    }
}
