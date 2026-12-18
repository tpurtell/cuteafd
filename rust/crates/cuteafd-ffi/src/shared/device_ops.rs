//! Pre-resolved operations used by asynchronous dual-device chains.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Context, Result};
use std::ffi::c_void;

pub type AddFn = unsafe extern "C" fn(*const u16, *const u16, *mut u16, usize, *mut c_void) -> i32;
pub type AddLiveFn = unsafe extern "C" fn(*const u16, *const u16, *mut u16, u32, u32, *const u32, *mut c_void) -> i32;
pub struct Bf16Add<'a> { _library: &'a NativeLibrary, launch: AddFn, launch_live: Option<AddLiveFn> }
impl NativeLibrary {
    pub fn bf16_add(&self) -> Result<Bf16Add<'_>> {
        Ok(Bf16Add { _library: self,
            launch: unsafe { *self.lib.get(b"cuteafd_add_tp2_shared_async")? },
            launch_live: unsafe { self.lib.get::<AddLiveFn>(b"cuteafd_add_tp2_shared_live_async").ok().map(|s| *s) } })
    }
}
impl Bf16Add<'_> {
    /// Unit-test hook to attach an instrumented live add spy without exporting
    /// `cuteafd_add_tp2_shared_live_async` from the CPU lifetime fixture DSO.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_live_for_test(&mut self, launch_live: AddLiveFn) {
        self.launch_live = Some(launch_live);
    }

    /// Unit-test hook to attach an instrumented exact-row BF16 add spy on CPU.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_launch_for_test(&mut self, launch: AddFn) {
        self.launch = launch;
    }
    /// # Safety
    /// Buffers must be live on the current stream device, with producers ordered
    /// before this operation. No conflicting aliases may access them until done.
    pub unsafe fn launch(&self, a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, count: usize, stream: *mut c_void) -> Result<()> {
        validate_add_buffers(a, b, output, count)?;
        let status = unsafe {
            (self.launch)(a.ptr.cast(), b.ptr.cast(), output.ptr.cast(), count, stream)
        };
        crate::cuda_status_to_result("shared TP2 addition", status)
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` (when non-null) points to a live 4-byte aligned `u32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(&self, a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, rows: usize, hidden: usize, live_rows_ptr: *const u32,
        stream: *mut c_void) -> Result<()> {
        let launch = self.launch_live.context("native library lacks cuteafd_add_tp2_shared_live_async")?;
        let count = rows.checked_mul(hidden).context("live BF16 addition extent overflow")?;
        validate_add_buffers(a, b, output, count)?;
        let status = unsafe {
            launch(a.ptr.cast(), b.ptr.cast(), output.ptr.cast(), u32::try_from(rows)?,
                u32::try_from(hidden)?, live_rows_ptr, stream)
        };
        crate::cuda_status_to_result("live shared TP2 addition", status)?;
        Ok(())
    }
}

pub type F32AddFn = unsafe extern "C" fn(*const f32, *const f32, *mut f32, usize, *mut c_void) -> i32;
type F32AddLiveFn = unsafe extern "C" fn(*const f32, *const f32, *mut f32, u32, u32, *const u32, *mut c_void) -> i32;
pub struct F32Add<'a> { _library: &'a NativeLibrary, launch: F32AddFn, launch_live: Option<F32AddLiveFn> }
impl NativeLibrary {
    pub fn f32_add(&self) -> Result<F32Add<'_>> {
        // SAFETY: the symbols have the native header's F32 residual-add signatures.
        Ok(F32Add { _library: self,
            launch: unsafe { *self.lib.get(b"cuteafd_cuda_residual_add_f32_async")? },
            launch_live: unsafe { self.lib.get::<F32AddLiveFn>(b"cuteafd_cuda_residual_add_f32_live_async").ok().map(|s| *s) } })
    }
}
#[cfg(any(test, feature = "test-support"))]
impl<'a> F32Add<'a> {
    /// A host function in place of the CUDA kernel, for CPU tests.
    /// # Safety
    /// `launch` must be sound for every call [`F32Add::launch`]'s own contract allows.
    pub unsafe fn from_host_kernel_for_tests(library: &'a NativeLibrary, launch: F32AddFn) -> Self {
        Self { _library: library, launch, launch_live: None }
    }
}
impl F32Add<'_> {
    /// Whether the library exports `cuteafd_cuda_residual_add_f32_live_async`.
    pub fn has_live(&self) -> bool { self.launch_live.is_some() }

    /// # Safety
    /// All operands are live on the current stream device and ordered after
    /// their producers. The caller retains storage through completion/replay.
    pub unsafe fn launch(&self, a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, count: usize, stream: *mut c_void) -> Result<()> {
        validate_f32_add_buffers(a,b,output,count)?;
        // SAFETY: validated F32 extents/devices; caller owns stream/lifetimes.
        let status = unsafe { (self.launch)(a.ptr.cast(),b.ptr.cast(),output.ptr.cast(),count,stream) };
        self._library.status_to_result("shared F32 addition", status)?;
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::launch`] over `rows` x `width`
    /// elements; a null `live_rows_ptr` is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` points to a live 4-byte aligned `u32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(&self, a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, rows: usize, width: usize, live_rows_ptr: *const u32,
        stream: *mut c_void) -> Result<()> {
        let count = rows.checked_mul(width).context("live F32 addition extent overflow")?;
        if live_rows_ptr.is_null() {
            // SAFETY: forwarded caller contract.
            return unsafe { self.launch(a, b, output, count, stream) };
        }
        let launch = self.launch_live.context("native library lacks cuteafd_cuda_residual_add_f32_live_async")?;
        validate_f32_add_buffers(a, b, output, count)?;
        ensure!(live_rows_ptr as usize % 4 == 0, "unaligned live_rows_ptr for F32 addition");
        // SAFETY: validated F32 extents/devices; caller owns stream, lifetimes and the live word.
        let status = unsafe {
            launch(a.ptr.cast(), b.ptr.cast(), output.ptr.cast(), u32::try_from(rows)?,
                u32::try_from(width)?, live_rows_ptr, stream)
        };
        self._library.status_to_result("live shared F32 addition", status)?;
        Ok(())
    }
}
pub(crate) type Bf16F32AddFn = unsafe extern "C" fn(*const u16, *const u16, *mut f32, usize, i32, *mut c_void) -> i32;
pub type Bf16F32AddLiveFn = unsafe extern "C" fn(*const u16, *const u16, *mut f32, u32, u32, i32, *const u32, *mut c_void) -> i32;
pub(crate) type NarrowFn = unsafe extern "C" fn(*const c_void, *mut c_void, i64, i32, *mut c_void) -> i32;
type NarrowLiveFn = unsafe extern "C" fn(*const c_void, *mut c_void, u32, u32, i32, *const u32, *mut c_void) -> i32;
/// Per-device narrowing launch bound once before capture or hot-path execution.
pub struct F32Bf16Narrow<'a> { _library: &'a NativeLibrary, launch: NarrowFn, launch_live: Option<NarrowLiveFn>, sms: i32 }
impl NativeLibrary {
    pub fn f32_bf16_narrow(&self) -> Result<F32Bf16Narrow<'_>> {
        Ok(F32Bf16Narrow { _library: self, launch: self.cuteafd_load_narrow_f32_bf16()?,
            launch_live: unsafe { self.lib.get::<NarrowLiveFn>(b"cuteafd_load_narrow_f32_bf16_live").ok().map(|s| *s) },
            sms: i32::try_from(self.sm_count()?)? })
    }
}
impl F32Bf16Narrow<'_> {
    /// # Safety
    /// Operands and stream belong to the device active at construction and
    /// remain live and disjoint through the ordered launch.
    pub unsafe fn launch(&self, src: *const c_void, dst: *mut c_void, n: usize, stream: *mut c_void) -> Result<()> {
        ensure!(n > 0 && n <= (i64::MAX - 255) as usize, "invalid F32 narrowing extent");
        // SAFETY: caller owns typed extents and ordering; owner retains the DSO.
        let status = unsafe { (self.launch)(src, dst, i64::try_from(n)?, self.sms, stream) };
        ensure!(status == 0, "F32 load narrowing failed with {status}");
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` (when non-null) points to a live 4-byte aligned `u32`.
    pub unsafe fn launch_live(&self, src: *const c_void, dst: *mut c_void, rows: usize, width: usize,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        let launch = self.launch_live.context("native library lacks cuteafd_load_narrow_f32_bf16_live")?;
        ensure!(rows > 0 && width > 0, "invalid live F32 narrowing extent");
        let status = unsafe {
            launch(src, dst, u32::try_from(rows)?, u32::try_from(width)?, self.sms, live_rows_ptr, stream)
        };
        ensure!(status == 0, "live F32 load narrowing failed with {status}");
        Ok(())
    }
}
/// Exact BF16 widening and rank-ordered F32 addition before a single K6 egress.
pub struct Bf16F32Add<'a> { _library: &'a NativeLibrary, launch: Bf16F32AddFn, launch_live: Option<Bf16F32AddLiveFn>, sms: i32 }
impl NativeLibrary {
    pub fn bf16_f32_add(&self) -> Result<Bf16F32Add<'_>> {
        Ok(Bf16F32Add { _library: self, launch: self.cuteafd_bf16_f32_add_async()?,
            launch_live: unsafe { self.lib.get::<Bf16F32AddLiveFn>(b"cuteafd_bf16_f32_add_live_async").ok().map(|s| *s) },
            sms: i32::try_from(self.sm_count()?)? })
    }
}
impl Bf16F32Add<'_> {
    /// Unit-test hook to attach an instrumented live add spy without exporting
    /// `cuteafd_bf16_f32_add_live_async` from the CPU lifetime fixture DSO.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_live_for_test(&mut self, launch_live: Bf16F32AddLiveFn) {
        self.launch_live = Some(launch_live);
    }

    /// # Safety
    /// Producers precede this operation on the current device stream. The
    /// caller retains all allocations until completion, including graph replay.
    pub unsafe fn launch(&self, a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, count: usize, stream: *mut c_void) -> Result<()> {
        validate_bf16_f32_add_buffers(a, b, output, count)?;
        // SAFETY: validated typed extents and disjoint output; caller owns ordering.
        let status = unsafe { (self.launch)(a.ptr.cast(), b.ptr.cast(), output.ptr.cast(), count, self.sms, stream) };
        crate::cuda_status_to_result("shared BF16/F32 addition", status)?;
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` (when non-null) points to a live 4-byte aligned `u32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(&self, a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, rows: usize, width: usize, live_rows_ptr: *const u32,
        stream: *mut c_void) -> Result<()> {
        let launch = self.launch_live.context("native library lacks cuteafd_bf16_f32_add_live_async")?;
        let count = rows.checked_mul(width).context("live BF16/F32 addition extent overflow")?;
        validate_bf16_f32_add_buffers(a, b, output, count)?;
        let status = unsafe {
            launch(a.ptr.cast(), b.ptr.cast(), output.ptr.cast(), u32::try_from(rows)?,
                u32::try_from(width)?, self.sms, live_rows_ptr, stream)
        };
        crate::cuda_status_to_result("live shared BF16/F32 addition", status)?;
        Ok(())
    }
}
fn validate_bf16_f32_add_buffers(a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
    output: CuteafdDeviceBuffer, count: usize) -> Result<()> {
    let input_bytes = count.checked_mul(2).filter(|&n| n > 0).context("invalid BF16/F32 addition extent")?;
    let output_bytes = count.checked_mul(4).context("BF16/F32 addition output overflow")?;
    ensure!(count <= (i64::MAX - 255) as usize, "BF16/F32 addition exceeds native extent");
    ensure!(output.device_id >= 0 && a.device_id == output.device_id && b.device_id == output.device_id,
        "BF16/F32 addition device mismatch");
    for (buffer, bytes, alignment) in [(a, input_bytes, 2), (b, input_bytes, 2), (output, output_bytes, 4)] {
        ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % alignment == 0 && buffer.bytes >= bytes
            && buffer.flags == 0 && (buffer.ptr as usize).checked_add(bytes).is_some(),
            "invalid BF16/F32 addition buffer");
    }
    let out = output.ptr as usize;
    for source in [a, b] {
        let start = source.ptr as usize;
        ensure!(out + output_bytes <= start || start + input_bytes <= out,
            "BF16/F32 addition output overlaps input");
    }
    Ok(())
}

fn validate_f32_add_buffers(a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
    output: CuteafdDeviceBuffer, count: usize) -> Result<()> {
    let bytes=count.checked_mul(4).filter(|&n|n>0).ok_or_else(||anyhow::anyhow!("invalid F32 addition extent"))?;
    ensure!(count.div_ceil(256) <= i32::MAX as usize, "F32 addition grid exceeds native int32");
    ensure!(output.device_id>=0 && a.device_id==output.device_id && b.device_id==output.device_id,
        "F32 addition device mismatch");
    for buffer in [a,b,output] {
        ensure!(!buffer.ptr.is_null() && buffer.ptr as usize%4==0 && buffer.bytes>=bytes
            && buffer.flags==0 && (buffer.ptr as usize).checked_add(bytes).is_some(), "invalid F32 addition buffer");
    }
    let out=output.ptr as usize;
    for source in [a,b] {
        let start=source.ptr as usize;
        ensure!(out.abs_diff(start)>=bytes,"F32 addition output overlaps input");
    }
    Ok(())
}

fn validate_add_buffers(a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer,
    output: CuteafdDeviceBuffer, count: usize) -> Result<()> {
    let bytes = count.checked_mul(2).filter(|n| *n > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid BF16 addition extent"))?;
    ensure!(output.device_id >= 0 && a.device_id == output.device_id && b.device_id == output.device_id,
        "BF16 addition device mismatch");
    for buffer in [a, b, output] {
        ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % 2 == 0 && buffer.bytes >= bytes
            && (buffer.ptr as usize).checked_add(bytes).is_some(), "invalid BF16 addition buffer");
    }
    let out = output.ptr as usize;
    for source in [a, b] {
        let start = source.ptr as usize;
        let distance = if start <= out { out - start } else { start - out };
        ensure!(distance >= bytes, "BF16 addition output overlaps input");
    }
    Ok(())
}

#[cfg(test)]
mod add_tests {
    use super::*;

    fn buffers(count: usize) -> [CuteafdDeviceBuffer; 3] {
        std::array::from_fn(|i| CuteafdDeviceBuffer { ptr: (0x1000 + i * count * 2) as *mut c_void,
            bytes: count * 2, device_id: 0, flags: 0 })
    }

    #[test]
    fn shared_add_accepts_real_buffer_extents_without_a_family_width_limit() -> Result<()> {
        for hidden in [5120, 7168] {
            for rows in [1, 16, 4096] {
                let count = rows * hidden;
                let [a, b, output] = buffers(count);
                validate_add_buffers(a, b, output, count)?;
                validate_add_buffers(a, a, output, count)?;
                assert!(validate_add_buffers(a, b, output, count + 1).is_err());
                for rank in 0..3 {
                    let mut short = [a, b, output];
                    short[rank].bytes -= 1;
                    assert!(validate_add_buffers(short[0], short[1], short[2], count).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn f32_tp_add_preserves_full_width_extents_and_rejects_aliases() {
        let [mut a,mut b,mut out]=buffers(7168);
        a.bytes*=2; b.bytes*=2; out.bytes*=2;
        a.ptr=0x10000usize as *mut c_void;
        b.ptr=0x20000usize as *mut c_void;
        out.ptr=0x30000usize as *mut c_void;
        validate_f32_add_buffers(a,b,out,7168).unwrap();
        assert!(validate_f32_add_buffers(a,b,out,7169).is_err());
        assert!(validate_f32_add_buffers(a,b,a,7168).is_err());
        assert!(validate_f32_add_buffers(a,b,out,usize::MAX).is_err());
        assert!(validate_f32_add_buffers(a,CuteafdDeviceBuffer{device_id:1,..b},out,7168).is_err());
    }

    #[test]
    fn retained_bf16_inputs_require_full_f32_output_and_disjoint_ranges() {
        let [a, b, out] = buffers(16);
        let out = CuteafdDeviceBuffer { bytes: 64, ..out };
        validate_bf16_f32_add_buffers(a, b, out, 16).unwrap();
        validate_bf16_f32_add_buffers(a, a, out, 16).unwrap();
        for count in [0, 17, usize::MAX] {
            assert!(validate_bf16_f32_add_buffers(a, b, out, count).is_err());
        }
        assert!(validate_bf16_f32_add_buffers(a, b, CuteafdDeviceBuffer { bytes: 63, ..out }, 16).is_err());
        // Output starts before an input but its wider F32 range still overlaps it.
        let overlap = CuteafdDeviceBuffer { ptr: (a.ptr as usize - 32) as *mut c_void, ..out };
        assert!(validate_bf16_f32_add_buffers(a, b, overlap, 16).is_err());
        for bad in [CuteafdDeviceBuffer { flags: 1, ..a },
            CuteafdDeviceBuffer { device_id: 1, ..a },
            CuteafdDeviceBuffer { ptr: 1usize as *mut c_void, ..a },
            CuteafdDeviceBuffer { ptr: (usize::MAX - 1) as *mut c_void, ..a }] {
            assert!(validate_bf16_f32_add_buffers(bad, b, out, 16).is_err());
        }
    }

    #[test]
    fn shared_add_rejects_overflow_aliases_and_invalid_devices() {
        let [a, b, output] = buffers(16);
        for count in [0, usize::MAX / 2 + 1, usize::MAX] {
            assert!(validate_add_buffers(a, b, output, count).is_err());
        }
        let wrapped = CuteafdDeviceBuffer { ptr: (usize::MAX - 1) as *mut c_void, ..a };
        assert!(validate_add_buffers(wrapped, b, output, 16).is_err());
        assert!(validate_add_buffers(a, b, a, 16).is_err());
        let overlap = CuteafdDeviceBuffer { ptr: (a.ptr as usize + 2) as *mut c_void, ..output };
        assert!(validate_add_buffers(a, b, overlap, 16).is_err());
        for bad in [CuteafdDeviceBuffer { device_id: -1, ..a },
            CuteafdDeviceBuffer { device_id: 1, ..a },
            CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), ..a },
            CuteafdDeviceBuffer { ptr: 1usize as *mut c_void, ..a }] {
            assert!(validate_add_buffers(bad, b, output, 16).is_err());
        }
    }
}

type PeerCopyFn = unsafe extern "C" fn(*mut c_void,*const c_void,u64,*mut c_void)->i32;
/// Generic SM-issued 1D/2D device row-copy kernel (`cuteafd_peer_copy_*`), avoiding DMA queue
/// coupling across lane-local event waits and keeping captured CUDA graphs kernel-only.
type PeerRowsFn = unsafe extern "C" fn(*mut c_void,*const c_void,u64,u64,u64,u64,*mut c_void)->i32;
type PeerRowsLiveFn = unsafe extern "C" fn(*mut c_void,*const c_void,u64,u64,u64,u64,*const u32,*mut c_void)->i32;
type InterleaveBf16LiveFn = unsafe extern "C" fn(*mut c_void,*const c_void,*const c_void,u64,u64,*const u32,*mut c_void)->i32;
pub struct DeviceRowCopy<'a> {
    _library: &'a NativeLibrary,
    launch: PeerCopyFn,
    rows: PeerRowsFn,
    rows_live: Option<PeerRowsLiveFn>,
    /// Same-device form of `rows_live`, without its system fence; `rows_live` also serves when absent.
    local_rows_live: Option<PeerRowsLiveFn>,
    interleave_bf16_live: Option<InterleaveBf16LiveFn>,
}
/// Compatibility alias for V4.1 and existing callers; physically identical to [`DeviceRowCopy`].
pub type V41PeerCopy<'a> = DeviceRowCopy<'a>;
impl NativeLibrary {
    pub fn device_row_copy(&self) -> Result<DeviceRowCopy<'_>> {
        let initialize=unsafe { *self.lib.get::<unsafe extern "C" fn()->i32>(b"cuteafd_peer_copy_initialize")? };
        ensure!(unsafe { initialize() }==0,"peer copy initialization failed");
        Ok(DeviceRowCopy { _library:self,launch:unsafe { *self.lib.get(b"cuteafd_peer_copy_async")? },
            rows:unsafe { *self.lib.get(b"cuteafd_peer_copy_rows_async")? },
            rows_live:unsafe { self.lib.get::<PeerRowsLiveFn>(b"cuteafd_peer_copy_rows_live_async").ok().map(|s| *s) },
            local_rows_live:unsafe { self.lib.get::<PeerRowsLiveFn>(b"cuteafd_copy_rows_live_async").ok().map(|s| *s) },
            interleave_bf16_live:unsafe { self.lib.get::<InterleaveBf16LiveFn>(b"cuteafd_interleave_bf16_live_async").ok().map(|s| *s) } })
    }

    pub fn v41_peer_copy(&self) -> Result<V41PeerCopy<'_>> {
        self.device_row_copy()
    }
}
impl DeviceRowCopy<'_> {
    pub fn has_live(&self) -> bool { self.rows_live.is_some() }

    fn validate_interleave_bf16(destination: CuteafdDeviceBuffer, gate: CuteafdDeviceBuffer,
        up: CuteafdDeviceBuffer, rows: usize, width: usize) -> Result<(usize, usize, usize, usize)> {
        ensure!((1..=4096).contains(&rows) && width>0,"invalid gate/up interleave shape");
        let row_bytes=width.checked_mul(2).context("gate/up row overflow")?;
        let plane_bytes=rows.checked_mul(row_bytes).context("gate/up plane overflow")?;
        let total=plane_bytes.checked_mul(2).context("gate/up destination overflow")?;
        let pitch=row_bytes.checked_mul(2).context("gate/up pitch overflow")?;
        let mut ranges=[(0,0);3];
        for (i,(buffer,bytes)) in [(destination,total),(gate,plane_bytes),(up,plane_bytes)].into_iter().enumerate() {
            ensure!(buffer.device_id>=0 && buffer.device_id==destination.device_id && buffer.flags==0
                && !buffer.ptr.is_null() && (buffer.ptr as usize)%2==0 && buffer.bytes>=bytes,
                "gate/up interleave device/extent/alignment");
            let start=buffer.ptr as usize;
            let end=start.checked_add(bytes).context("gate/up interleave pointer overflow")?;
            ranges[i]=(start,end);
        }
        ensure!(ranges.iter().enumerate().all(|(i,&(start,end))|ranges[..i].iter()
            .all(|&(other_start,other_end)|end<=other_start || other_end<=start)),"gate/up planes overlap");
        Ok((row_bytes, pitch, ranges[0].0, ranges[0].1))
    }

    /// Interleave independent BF16 gate/up planes on one serialized stream.
    /// The caller retains allocation owners until the stream drains.
    pub fn interleave_bf16(&self, destination:CuteafdDeviceBuffer,gate:CuteafdDeviceBuffer,
        up:CuteafdDeviceBuffer,rows:usize,width:usize,stream:*mut c_void)->Result<()> {
        let (row_bytes, pitch, _, _) = Self::validate_interleave_bf16(destination, gate, up, rows, width)?;
        let second=CuteafdDeviceBuffer {ptr:destination.ptr.wrapping_byte_add(row_bytes),
            bytes:destination.bytes-row_bytes,..destination};
        // SAFETY: disjoint local extents, device, pitches and pointer arithmetic
        // are checked above; the serialized caller retains all stream owners.
        unsafe {
            self.launch_rows(destination,gate,row_bytes,rows,pitch,row_bytes,stream)?;
            self.launch_rows(second,up,row_bytes,rows,pitch,row_bytes,stream)?;
        }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::interleave_bf16`]: copies only rows
    /// `0..min(rows, *live_rows_ptr)` and leaves rows `>= *live_rows_ptr` untouched.
    /// A null `live_rows_ptr` delegates to [`Self::interleave_bf16`].
    ///
    /// # Safety
    /// All device buffers must belong to `stream`'s device, remain live and disjoint through
    /// async completion and every CUDA graph replay, and when `live_rows_ptr` is non-null it
    /// must point to an initialized, readable 4-byte aligned device `u32` (at least 4 bytes,
    /// not aliasing `destination`) whose allocation remains valid through completion and every
    /// graph replay, with its producer ordered before both launches and no concurrent writes
    /// until both launches finish on each execution or replay.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn interleave_bf16_live(&self, destination: CuteafdDeviceBuffer, gate: CuteafdDeviceBuffer,
        up: CuteafdDeviceBuffer, rows: usize, width: usize, live_rows_ptr: *const u32,
        stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() {
            return self.interleave_bf16(destination, gate, up, rows, width, stream);
        }
        let live_addr = live_rows_ptr as usize;
        ensure!(live_addr.is_multiple_of(4) && live_addr.checked_add(4).is_some(),
            "gate/up live interleave live_rows_ptr alignment/overflow");
        let (row_bytes, pitch, dst_start, dst_end) =
            Self::validate_interleave_bf16(destination, gate, up, rows, width)?;
        ensure!(dst_end <= live_addr || live_addr + 4 <= dst_start,
            "gate/up live interleave live_rows_ptr overlaps destination");
        if let Some(fused) = self.interleave_bf16_live {
            // SAFETY: validated local disjoint buffers, alignment, bounds, and caller-guaranteed
            // live device `u32` storage for `live_rows_ptr` through async completion / replay.
            let status = unsafe {
                fused(destination.ptr, gate.ptr, up.ptr, row_bytes as u64, rows as u64, live_rows_ptr, stream)
            };
            crate::cuda_status_to_result("SM fused live interleave", status)?;
            return Ok(());
        }
        let second = CuteafdDeviceBuffer { ptr: destination.ptr.wrapping_byte_add(row_bytes),
            bytes: destination.bytes - row_bytes, ..destination };
        // SAFETY: validated disjoint buffers, pitches, alignment, and caller-guaranteed
        // live device `u32` storage for `live_rows_ptr` through async completion / replay.
        unsafe {
            self.launch_rows_live(destination, gate, row_bytes, rows, pitch, row_bytes, live_rows_ptr, stream)?;
            self.launch_rows_live(second, up, row_bytes, rows, pitch, row_bytes, live_rows_ptr, stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// One buffer is on the current stream device; access to the other peer is
    /// enabled. Either destination-issued reads or source-issued writes are valid.
    /// Producers precede this stream, buffers are disjoint and live through
    /// completion, and no conflicting access occurs. Initialize before capture.
    pub unsafe fn launch(&self,destination: CuteafdDeviceBuffer,source: CuteafdDeviceBuffer,
        bytes: usize,stream:*mut c_void)->Result<()> {
        ensure!(destination.device_id>=0 && source.device_id>=0 && destination.device_id!=source.device_id,
            "peer copy needs distinct device owners");
        ensure!(bytes>0 && bytes<=destination.bytes && bytes<=source.bytes
            && destination.flags==0 && source.flags==0,"invalid peer copy extent or buffer flags");
        let status=unsafe { (self.launch)(destination.ptr,source.ptr,bytes as u64,stream) };
        crate::cuda_status_to_result("SM peer copy", status)?;
        Ok(())
    }
    /// # Safety
    /// Same publication/lifetime rules as launch; local copies are also allowed.
    /// Each row has `width` bytes and begins at its buffer's respective pitch.
    pub unsafe fn launch_rows(&self,destination:CuteafdDeviceBuffer,source:CuteafdDeviceBuffer,
        width:usize,rows:usize,destination_pitch:usize,source_pitch:usize,stream:*mut c_void)->Result<()> {
        ensure!(destination.device_id>=0 && source.device_id>=0 && destination.flags==0 && source.flags==0,
            "invalid pitched copy device owner or flags");
        ensure!((1..=4096).contains(&rows) && width>0,"invalid pitched copy shape");
        for (buffer,pitch) in [(destination,destination_pitch),(source,source_pitch)] {
            let bytes=(rows-1).checked_mul(pitch).and_then(|n|n.checked_add(width));
            ensure!(pitch>=width && bytes.is_some_and(|n|n<=buffer.bytes),"pitched copy exceeds buffer");
        }
        let status=unsafe { (self.rows)(destination.ptr,source.ptr,width as u64,rows as u64,
            destination_pitch as u64,source_pitch as u64,stream) };
        crate::cuda_status_to_result("SM pitched copy", status)?;Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::launch_rows`]. Only a copy between two
    /// devices carries the system fence that a following peer flag publish relies on.
    ///
    /// # Safety
    /// As [`Self::launch_rows`], plus when `live_rows_ptr` is non-null it must point to an
    /// initialized, readable 4-byte aligned device `u32` (at least 4 bytes, disjoint from
    /// `destination`) on the stream's device whose allocation remains valid through async
    /// completion and every CUDA graph replay, with its producer ordered before the launch
    /// and no concurrent writes until execution or replay finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rows_live(&self, destination: CuteafdDeviceBuffer, source: CuteafdDeviceBuffer,
        width: usize, rows: usize, destination_pitch: usize, source_pitch: usize,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() {
            // SAFETY: null `live_rows_ptr` delegates to `launch_rows` under the same preconditions.
            return unsafe { self.launch_rows(destination, source, width, rows, destination_pitch, source_pitch, stream) };
        }
        let local = self.local_rows_live.filter(|_| destination.device_id == source.device_id);
        let launch = local.or(self.rows_live).context("native library lacks cuteafd_peer_copy_rows_live_async")?;
        let live_addr = live_rows_ptr as usize;
        ensure!(live_addr.is_multiple_of(4) && live_addr.checked_add(4).is_some(),
            "live pitched copy live_rows_ptr alignment/overflow");
        ensure!(destination.device_id>=0 && source.device_id>=0 && destination.flags==0 && source.flags==0,
            "invalid pitched copy device owner or flags");
        ensure!((1..=4096).contains(&rows) && width>0,"invalid pitched copy shape");
        for (buffer,pitch) in [(destination,destination_pitch),(source,source_pitch)] {
            let bytes=(rows-1).checked_mul(pitch).and_then(|n|n.checked_add(width));
            ensure!(pitch>=width && bytes.is_some_and(|n|n<=buffer.bytes),"pitched copy exceeds buffer");
        }
        let dst_start = destination.ptr as usize;
        let dst_bytes = (rows - 1) * destination_pitch + width;
        let dst_end = dst_start.checked_add(dst_bytes).context("live pitched copy destination overflow")?;
        ensure!(dst_end <= live_addr || live_addr + 4 <= dst_start,
            "live pitched copy live_rows_ptr overlaps destination");
        let status = unsafe {
            launch(destination.ptr, source.ptr, width as u64, rows as u64,
                destination_pitch as u64, source_pitch as u64, live_rows_ptr, stream)
        };
        crate::cuda_status_to_result("SM live pitched copy", status)?;
        Ok(())
    }

}

/// Checks one zero-waste row launch: `rows` contiguous rows of `row_bytes` on one
/// device, a 4-byte aligned non-null live header, disjoint source and destination.
fn validate_rows_live(destination: CuteafdDeviceBuffer, source: Option<CuteafdDeviceBuffer>,
    row_bytes: usize, rows: usize, live_rows_ptr: *const u32) -> Result<u64> {
    ensure!(!live_rows_ptr.is_null() && (live_rows_ptr as usize) % 4 == 0, "live row launch needs an aligned live header");
    ensure!((1..=4096).contains(&rows) && row_bytes > 0, "invalid live row shape {rows} x {row_bytes}");
    let bytes = rows.checked_mul(row_bytes).context("live row extent overflow")?;
    for buffer in std::iter::once(destination).chain(source) {
        ensure!(buffer.device_id >= 0 && buffer.device_id == destination.device_id && buffer.flags == 0
            && !buffer.ptr.is_null() && bytes <= buffer.bytes && (buffer.ptr as usize).checked_add(bytes).is_some(),
            "live row launch device, flags or extent");
    }
    if let Some(source) = source {
        let (dst, src) = (destination.ptr as usize, source.ptr as usize);
        ensure!(dst + bytes <= src || src + bytes <= dst, "live row copy source and destination overlap");
    }
    u64::try_from(bytes).context("live row extent")
}

type CopyRowsLiveFn = unsafe extern "C" fn(*mut c_void, *const c_void, u64, u64, u64, u64, *const u32, *mut c_void) -> i32;
type ZeroRowsLiveFn = unsafe extern "C" fn(*mut c_void, u64, u64, u64, *const u32, *mut c_void) -> i32;
impl NativeLibrary {
    /// Zero-waste same-device row copy for bucketed decode graphs
    /// (`cuteafd_copy_rows_live_async`): launched at the bucket's `rows`,
    /// each replay copies only the first `min(rows, *live_rows_ptr)` contiguous
    /// rows of `row_bytes`.
    ///
    /// # Safety
    /// Both buffers are live device memory on `stream`'s device with producers
    /// ordered before this launch; `live_rows_ptr` is a device `u32` that
    /// outlives every replay of a capture recording this launch.
    pub unsafe fn copy_rows_live_async(&self, destination: CuteafdDeviceBuffer, source: CuteafdDeviceBuffer,
        row_bytes: usize, rows: usize, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        validate_rows_live(destination, Some(source), row_bytes, rows, live_rows_ptr)?;
        let f = *unsafe { self.lib.get::<CopyRowsLiveFn>(b"cuteafd_copy_rows_live_async") }?;
        let pitch = row_bytes as u64;
        // SAFETY: extents, device, disjointness and header alignment are checked above; the caller's contract.
        let status = unsafe { f(destination.ptr, source.ptr.cast_const(), pitch, rows as u64, pitch, pitch,
            live_rows_ptr, stream) };
        crate::cuda_status_to_result(&format!("live row copy of {rows} x {row_bytes} bytes"), status)?;
        Ok(())
    }

    /// Zero-waste same-device row zeroing (`cuteafd_zero_rows_live_async`), as
    /// [`Self::copy_rows_live_async`] without a source.
    ///
    /// # Safety
    /// As [`Self::copy_rows_live_async`] for `destination`.
    pub unsafe fn zero_rows_live_async(&self, destination: CuteafdDeviceBuffer, row_bytes: usize, rows: usize,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        validate_rows_live(destination, None, row_bytes, rows, live_rows_ptr)?;
        let f = *unsafe { self.lib.get::<ZeroRowsLiveFn>(b"cuteafd_zero_rows_live_async") }?;
        // SAFETY: extent, device and header alignment are checked above; the caller's contract.
        let status = unsafe { f(destination.ptr, row_bytes as u64, rows as u64, row_bytes as u64, live_rows_ptr, stream) };
        crate::cuda_status_to_result(&format!("live row zeroing of {rows} x {row_bytes} bytes"), status)?;
        Ok(())
    }
}

#[cfg(test)]
mod rows_live_tests {
    use super::*;

    #[test]
    fn live_row_launches_need_a_header_disjoint_planes_and_one_device() {
        let header = 0u32;
        let live = &header as *const u32;
        let at = |ptr: usize, bytes: usize| CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes, device_id: 0, flags: 0 };
        let (dst, src) = (at(0x10000, 64 * 32), at(0x20000, 64 * 32));
        assert_eq!(validate_rows_live(dst, Some(src), 32, 64, live).unwrap(), 64 * 32);
        assert_eq!(validate_rows_live(dst, None, 32, 64, live).unwrap(), 64 * 32);
        // No header, an unaligned header, an empty or oversized shape.
        assert!(validate_rows_live(dst, Some(src), 32, 64, std::ptr::null()).is_err());
        assert!(validate_rows_live(dst, Some(src), 32, 64, live.cast::<u8>().wrapping_add(2).cast()).is_err());
        for (row_bytes, rows) in [(0, 4), (32, 0), (32, 4097), (64, 64)] {
            assert!(validate_rows_live(dst, Some(src), row_bytes, rows, live).is_err(), "{rows} x {row_bytes}");
        }
        // Overlap, another device, flags, a null plane.
        assert!(validate_rows_live(dst, Some(at(0x10000 + 32, 64 * 32)), 32, 64, live).is_err());
        assert!(validate_rows_live(dst, Some(CuteafdDeviceBuffer { device_id: 1, ..src }), 32, 64, live).is_err());
        assert!(validate_rows_live(CuteafdDeviceBuffer { flags: 1, ..dst }, None, 32, 64, live).is_err());
        assert!(validate_rows_live(at(0, 64 * 32), None, 32, 64, live).is_err());
    }
}

#[cfg(test)]
mod draft_failure_tests {
    use super::*;

    /// A peer flag publish relies on the fence of the peer entry; a same-device copy must not pay for it.
    #[test]
    fn live_row_copy_takes_the_fenced_entry_only_between_devices() -> Result<()> {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        static PEER: AtomicU32 = AtomicU32::new(0);
        static LOCAL: AtomicU32 = AtomicU32::new(0);
        let library = crate::tests::draft_failure_library()?;
        unsafe extern "C" fn launch(_: *mut c_void, _: *const c_void, _: u64, _: *mut c_void) -> i32 { 98 }
        unsafe extern "C" fn rows(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *mut c_void) -> i32 { 98 }
        unsafe extern "C" fn peer(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *const u32, _: *mut c_void) -> i32 { PEER.fetch_add(1, Relaxed); 0 }
        unsafe extern "C" fn local(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *const u32, _: *mut c_void) -> i32 { LOCAL.fetch_add(1, Relaxed); 0 }
        let mut copy = DeviceRowCopy { _library: &library, launch, rows, rows_live: Some(peer), local_rows_live: Some(local), interleave_bf16_live: None };
        let at = |ptr: usize, device_id| CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes: 64, device_id, flags: 0 };
        let live = 0x4000usize as *const u32;
        // SAFETY: the injected entry points do not dereference synthetic buffers.
        unsafe {
            copy.launch_rows_live(at(0x1000, 0), at(0x2000, 0), 16, 4, 16, 16, live, std::ptr::null_mut())?;
            assert_eq!((PEER.load(Relaxed), LOCAL.load(Relaxed)), (0, 1));
            copy.launch_rows_live(at(0x1000, 1), at(0x2000, 0), 16, 4, 16, 16, live, std::ptr::null_mut())?;
            assert_eq!((PEER.load(Relaxed), LOCAL.load(Relaxed)), (1, 1));
        }
        assert!(copy.has_live());
        // Without the local entry the fenced one copies the same rows. A copy between devices never takes
        // the fence-free entry.
        copy.local_rows_live = None;
        assert!(copy.has_live(), "the peer capability does not depend on the local entry");
        // SAFETY: as above.
        unsafe { copy.launch_rows_live(at(0x1000, 0), at(0x2000, 0), 16, 4, 16, 16, live, std::ptr::null_mut())? };
        assert_eq!((PEER.load(Relaxed), LOCAL.load(Relaxed)), (2, 1));
        copy.local_rows_live = Some(local);
        copy.rows_live = None;
        assert!(!copy.has_live());
        // SAFETY: as above.
        let err = unsafe { copy.launch_rows_live(at(0x1000, 1), at(0x2000, 0), 16, 4, 16, 16, live, std::ptr::null_mut()) }.unwrap_err();
        assert!(err.to_string().contains("cuteafd_peer_copy_rows_live_async"), "{err}");
        assert_eq!((PEER.load(Relaxed), LOCAL.load(Relaxed)), (2, 1));
        Ok(())
    }
    #[test]
    fn peer_copy_native_failure_is_tagged() -> Result<()> {
        let library = crate::tests::draft_failure_library()?;
        unsafe extern "C" fn launch(_: *mut c_void, _: *const c_void, _: u64, _: *mut c_void) -> i32 { 98 }
        unsafe extern "C" fn rows(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *mut c_void) -> i32 { 98 }
        unsafe extern "C" fn rows_live(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *const u32, _: *mut c_void) -> i32 { 98 }
        let copy = DeviceRowCopy { _library: &library, launch, rows, rows_live: Some(rows_live), local_rows_live: Some(rows_live), interleave_bf16_live: None };
        let b = CuteafdDeviceBuffer { ptr: 0x1000usize as *mut c_void, bytes: 16, device_id: 0, flags: 0 };
        let live = 0x2000usize as *const u32;
        // SAFETY: the injected entry points do not dereference synthetic buffers.
        unsafe {
            crate::tests::assert_raw_cuda_failure(copy.launch(b, CuteafdDeviceBuffer { device_id: 1, ..b }, 16, std::ptr::null_mut()));
            crate::tests::assert_raw_cuda_failure(copy.launch_rows(b, b, 8, 2, 8, 8, std::ptr::null_mut()));
            crate::tests::assert_raw_cuda_failure(copy.launch_rows_live(b, b, 8, 2, 8, 8, live, std::ptr::null_mut()));
        }
        Ok(())
    }

    #[test]
    fn live_interleave_rejects_unaligned_overlapping_or_missing_symbol() -> Result<()> {
        let library = crate::tests::draft_failure_library()?;
        unsafe extern "C" fn launch(_: *mut c_void, _: *const c_void, _: u64, _: *mut c_void) -> i32 { 0 }
        unsafe extern "C" fn rows(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *mut c_void) -> i32 { 0 }
        unsafe extern "C" fn rows_live(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *const u32, _: *mut c_void) -> i32 { 0 }
        let dst = CuteafdDeviceBuffer { ptr: 0x10000usize as *mut c_void, bytes: 64, device_id: 0, flags: 0 };
        let gate = CuteafdDeviceBuffer { ptr: 0x20000usize as *mut c_void, bytes: 32, device_id: 0, flags: 0 };
        let up = CuteafdDeviceBuffer { ptr: 0x30000usize as *mut c_void, bytes: 32, device_id: 0, flags: 0 };
        let live = 0x40000usize as *const u32;
        let copy = DeviceRowCopy { _library: &library, launch, rows, rows_live: Some(rows_live), local_rows_live: Some(rows_live), interleave_bf16_live: None };
        let missing = DeviceRowCopy { _library: &library, launch, rows, rows_live: None, local_rows_live: None, interleave_bf16_live: None };
        // SAFETY: synthetic entry points do not dereference buffers.
        unsafe {
            assert!(copy.interleave_bf16_live(dst, gate, up, 4, 4, live, std::ptr::null_mut()).is_ok());
            assert!(copy.interleave_bf16_live(dst, gate, up, 4, 4, std::ptr::null(), std::ptr::null_mut()).is_ok());
            assert!(copy.interleave_bf16_live(dst, gate, up, 4, 4, 0x40002usize as *const u32, std::ptr::null_mut()).is_err());
            assert!(copy.interleave_bf16_live(dst, gate, up, 4, 4, 0x10004usize as *const u32, std::ptr::null_mut()).is_err());
            let err = missing.interleave_bf16_live(dst, gate, up, 4, 4, live, std::ptr::null_mut()).unwrap_err().to_string();
            assert!(err.contains("cuteafd_peer_copy_rows_live_async"), "{err}");
            assert!(missing.interleave_bf16_live(dst, gate, up, 4, 4, std::ptr::null(), std::ptr::null_mut()).is_ok());
        }
        Ok(())
    }

    #[test]
    fn f32_bf16_narrow_live_narrows_only_active_rows_and_fails_closed_without_symbol() -> Result<()> {
        use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
        static BASE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static OBSERVED_SMS: AtomicI32 = AtomicI32::new(0);
        let library = crate::tests::draft_failure_library()?;
        unsafe extern "C" fn base_narrow(_: *const c_void, _: *mut c_void, _: i64, _: i32, _: *mut c_void) -> i32 {
            BASE_CALLS.fetch_add(1, Ordering::Relaxed);
            -1
        }
        unsafe extern "C" fn live_narrow(
            src: *const c_void,
            dst: *mut c_void,
            rows: u32,
            width: u32,
            sms: i32,
            live_rows_ptr: *const u32,
            _: *mut c_void,
        ) -> i32 {
            OBSERVED_SMS.store(sms, Ordering::Relaxed);
            let live = if live_rows_ptr.is_null() { rows } else { rows.min(unsafe { *live_rows_ptr }) };
            let src = src.cast::<u32>();
            let dst = dst.cast::<u16>();
            for i in 0..(live as usize * width as usize) {
                let bits = unsafe { *src.add(i) };
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                unsafe { *dst.add(i) = (rounded >> 16) as u16 };
            }
            0
        }
        BASE_CALLS.store(0, Ordering::Relaxed);
        OBSERVED_SMS.store(0, Ordering::Relaxed);
        let missing_live = F32Bf16Narrow { _library: &library, launch: base_narrow, launch_live: None, sms: 4 };
        let live_word = 2u32;
        let src = [1.0f32, 2.0, 3.0, 4.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let mut dst = [0xBEEFu16; 8];
        // SAFETY: host test buffers stay live across the synchronous mock callback.
        let err = unsafe {
            missing_live.launch_live(src.as_ptr().cast(), dst.as_mut_ptr().cast(), 4, 2, &live_word, std::ptr::null_mut())
        }.unwrap_err();
        assert!(err.to_string().contains("cuteafd_load_narrow_f32_bf16_live"), "{err:#}");
        assert_eq!(BASE_CALLS.load(Ordering::Relaxed), 0, "launch_live must never fall back to full-bucket narrow");

        let narrow = F32Bf16Narrow {
            _library: &library,
            launch: base_narrow,
            launch_live: Some(live_narrow),
            sms: 4,
        };
        // SAFETY: host test buffers stay live; only rows 0..2 are narrowed, leaving rows 2..4 untouched.
        unsafe {
            narrow.launch_live(src.as_ptr().cast(), dst.as_mut_ptr().cast(), 4, 2, &live_word, std::ptr::null_mut())?;
        }
        assert_eq!(BASE_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(OBSERVED_SMS.load(Ordering::Relaxed), 4);
        assert_eq!(&dst[..4], &[0x3f80u16, 0x4000, 0x4040, 0x4080]);
        assert_eq!(&dst[4..], &[0xBEEFu16; 4], "inactive padded rows must not be written");
        // Zero rows or width are rejected before launching.
        assert!(unsafe {
            narrow.launch_live(src.as_ptr().cast(), dst.as_mut_ptr().cast(), 0, 2, &live_word, std::ptr::null_mut())
        }.is_err());
        assert!(unsafe {
            narrow.launch_live(src.as_ptr().cast(), dst.as_mut_ptr().cast(), 4, 0, &live_word, std::ptr::null_mut())
        }.is_err());
        Ok(())
    }

    #[test]
    fn live_interleave_prefers_fused_symbol_when_present() -> Result<()> {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        static FUSED_CALLS: AtomicUsize = AtomicUsize::new(0);
        static FALLBACK_CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_ROW_BYTES: AtomicU64 = AtomicU64::new(0);
        static LAST_ROWS: AtomicU64 = AtomicU64::new(0);
        let library = crate::tests::draft_failure_library()?;
        unsafe extern "C" fn launch(_: *mut c_void, _: *const c_void, _: u64, _: *mut c_void) -> i32 { 0 }
        unsafe extern "C" fn rows(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *mut c_void) -> i32 { 0 }
        unsafe extern "C" fn rows_live(_: *mut c_void, _: *const c_void, _: u64, _: u64, _: u64, _: u64, _: *const u32, _: *mut c_void) -> i32 {
            FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
            0
        }
        unsafe extern "C" fn fused_ok(_: *mut c_void, _: *const c_void, _: *const c_void, row_bytes: u64, r: u64, _: *const u32, _: *mut c_void) -> i32 {
            LAST_ROW_BYTES.store(row_bytes, Ordering::Relaxed);
            LAST_ROWS.store(r, Ordering::Relaxed);
            FUSED_CALLS.fetch_add(1, Ordering::Relaxed);
            0
        }
        unsafe extern "C" fn fused_err(_: *mut c_void, _: *const c_void, _: *const c_void, _: u64, _: u64, _: *const u32, _: *mut c_void) -> i32 { 98 }
        let dst = CuteafdDeviceBuffer { ptr: 0x10000usize as *mut c_void, bytes: 64, device_id: 0, flags: 0 };
        let gate = CuteafdDeviceBuffer { ptr: 0x20000usize as *mut c_void, bytes: 32, device_id: 0, flags: 0 };
        let up = CuteafdDeviceBuffer { ptr: 0x30000usize as *mut c_void, bytes: 32, device_id: 0, flags: 0 };
        let live = 0x40000usize as *const u32;
        FUSED_CALLS.store(0, Ordering::Relaxed);
        FALLBACK_CALLS.store(0, Ordering::Relaxed);
        LAST_ROW_BYTES.store(0, Ordering::Relaxed);
        LAST_ROWS.store(0, Ordering::Relaxed);
        let ok = DeviceRowCopy { _library: &library, launch, rows, rows_live: Some(rows_live), local_rows_live: Some(rows_live), interleave_bf16_live: Some(fused_ok) };
        let fail = DeviceRowCopy { _library: &library, launch, rows, rows_live: Some(rows_live), local_rows_live: Some(rows_live), interleave_bf16_live: Some(fused_err) };
        // SAFETY: synthetic entry points do not dereference buffers.
        unsafe {
            ok.interleave_bf16_live(dst, gate, up, 4, 4, live, std::ptr::null_mut())?;
            assert_eq!(FUSED_CALLS.load(Ordering::Relaxed), 1);
            assert_eq!(FALLBACK_CALLS.load(Ordering::Relaxed), 0);
            assert_eq!((LAST_ROW_BYTES.load(Ordering::Relaxed), LAST_ROWS.load(Ordering::Relaxed)), (8, 4));
            crate::tests::assert_raw_cuda_failure(fail.interleave_bf16_live(dst, gate, up, 4, 4, live, std::ptr::null_mut()));
        }
        Ok(())
    }
}
