use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Context, Result};
use std::{ffi::c_void, marker::PhantomData, ptr::NonNull, rc::Rc};

type Decode = unsafe extern "C" fn(*mut c_void, *const u8, u64, *mut u16, u64, u32, *mut c_void) -> i32;
type DecodeLive = unsafe extern "C" fn(*mut c_void, *const u8, u64, *mut u16, u64, u32,
    *const u32, *mut c_void) -> i32;
pub struct V41Exl3Wire<'a> {
    _library: &'a NativeLibrary,
    context: NonNull<c_void>,
    decode: Decode,
    live: Option<DecodeLive>,
    destroy: unsafe extern "C" fn(*mut c_void),
    _owner_thread: PhantomData<Rc<()>>,
}
impl NativeLibrary {
    /// Pack one exact Ergo K4 rank projection from the shared loader's native
    /// K16/N16 source order to the E2 H128-unit-major rank operand.
    ///
    /// # Safety
    /// Both distinct aligned buffers must belong to the current stream device
    /// and remain live through completion; consumers must wait for the result.
    pub unsafe fn ergo_exl3_pack_units(
        &self, source: CuteafdDeviceBuffer, packed: CuteafdDeviceBuffer,
        width: usize, down: bool, stream: *mut c_void,
    ) -> Result<()> {
        ensure!(crate::ergo::EXL3_WIDTHS.contains(&width), "unsupported Ergo rank width {width}");
        let bytes = crate::ergo::HIDDEN * width / 2;
        ensure!(source.device_id == packed.device_id && source.device_id == self.cuda_get_device()?
            && source.bytes >= bytes && packed.bytes >= bytes,
            "Ergo packed rank buffer extent/device mismatch");
        type Pack = unsafe extern "C" fn(*const u8, u64, *mut u8, u64, u32, u32, *mut c_void) -> i32;
        // SAFETY: the native library owns this typed symbol; caller retains the buffers.
        let pack: Pack = unsafe { *self.lib.get(b"cuteafd_ergo_exl3_pack_units")? };
        let status = unsafe { pack(source.ptr.cast(), source.bytes as u64, packed.ptr.cast(), packed.bytes as u64,
            width as u32, u32::from(down), stream) };
        ensure!(status == 0, "Ergo EXL3 resident packing failed: {status}");
        Ok(())
    }

    pub fn v41_exl3_wire(&self) -> Result<V41Exl3Wire<'_>> {
        let initialize = unsafe { *self.lib.get::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(b"cuteafd_exl3_wire_initialize")? };
        let decode = unsafe { *self.lib.get(b"cuteafd_exl3_wire_decode")? };
        // SAFETY: optional companion to the exact decoder in this retained library.
        let live = unsafe { self.lib.get::<DecodeLive>(b"cuteafd_exl3_wire_decode_live").ok().map(|s| *s) };
        let destroy = unsafe { *self.lib.get(b"cuteafd_exl3_wire_destroy")? };
        let mut context = std::ptr::null_mut();
        let status = unsafe { initialize(&mut context) };
        crate::cuda_status_to_result("EXL3 wire initialization", status)?;
        Ok(V41Exl3Wire { _library: self, context: NonNull::new(context).context("null EXL3 wire context")?,
            decode, live, destroy, _owner_thread: PhantomData })
    }
}
#[cfg(test)]
impl<'a> V41Exl3Wire<'a> {
    /// A decoder whose every launch returns 98, the status the sibling draft reducers inject.
    pub(crate) fn failing_for_test(library: &'a NativeLibrary) -> Self {
        unsafe extern "C" fn decode(_: *mut c_void, _: *const u8, _: u64, _: *mut u16, _: u64, _: u32, _: *mut c_void) -> i32 { 98 }
        unsafe extern "C" fn destroy(_: *mut c_void) {}
        Self { _library: library, context: NonNull::dangling(), decode, live: None, destroy, _owner_thread: PhantomData }
    }
}
impl V41Exl3Wire<'_> {
    pub fn supports_hy4_live(&self) -> bool { self.live.is_some() }

    /// # Safety
    /// As for decode, with 1536 columns, disjoint bucket-sized planes and
    /// a retained header published before every execution on this stream.
    pub unsafe fn decode_hy4_live(&self, input: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        rows: usize, bucket: usize, step: crate::DecodeStepHeaderDeviceRef, stream: *mut c_void) -> Result<()> {
        let launch = self.live.context("missing live EXL3 wire decoder")?;
        crate::DecodeStepHeader::new(rows, bucket, false)?;
        ensure!(step.device_id() == input.device_id && !stream.is_null(), "invalid EXL3 header device or stream");
        let header = step;
        ensure!(input.device_id == output.device_id && (2..=80).contains(&bucket)
            && input.bytes >= bucket * 1584 && output.bytes >= bucket * 3072,
            "invalid live EXL3 wire extent/device");
        // SAFETY: the caller retains these disjoint views and stream.
        let status = unsafe { launch(self.context.as_ptr(), input.ptr.cast(), input.bytes as u64,
            output.ptr.cast(), output.bytes as u64, bucket as u32, header.live_rows_ptr(), stream) };
        crate::cuda_status_to_result("EXL3 live wire decoding", status)
    }

    /// # Safety
    /// Input/output are distinct on the owning current device and must stay
    /// valid through stream completion. Destroy referencing graphs before this
    /// handle. Input is E4M3+UE8M0 K32 in 5280-byte rows; output is BF16.
    pub unsafe fn decode(&self, input: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, rows: usize, stream: *mut c_void) -> Result<()> {
        ensure!((1..=4096).contains(&rows) && input.device_id == output.device_id, "invalid EXL3 wire extent/device");
        let status = (self.decode)(self.context.as_ptr(), input.ptr.cast(), input.bytes as u64,
            output.ptr.cast(), output.bytes as u64, rows as u32, stream);
        crate::cuda_status_to_result("EXL3 wire decoding", status)
    }
}
impl Drop for V41Exl3Wire<'_> {
    fn drop(&mut self) { unsafe { (self.destroy)(self.context.as_ptr()); } }
}
