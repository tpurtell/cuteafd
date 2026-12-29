use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;
type Mixes = unsafe extern "C" fn(
    *const u16,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut f32,
    i32,
    *mut c_void,
) -> i32;
type MixesWorkspace = unsafe extern "C" fn(
    *const u16,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut c_void,
    u64,
    i32,
    *mut c_void,
) -> i32;
type Begin = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u64,
    i32,
    *mut c_void,
) -> i32;
type Pre = unsafe extern "C" fn(*const u16, *const f32, *mut u16, i32, *mut c_void) -> i32;
type Post = unsafe extern "C" fn(
    *const u16,
    *const u16,
    *const f32,
    *const f32,
    *mut u16,
    i32,
    *mut c_void,
) -> i32;
type PostPre = unsafe extern "C" fn(
    *const u16, *const u16, *const f32, *const f32, *const f32,
    *mut u16, *mut u16, i32, *mut c_void,
) -> i32;
type PreLive = unsafe extern "C" fn(*const u16, *const f32, *mut u16, i32, *const u32, *mut c_void) -> i32;
type PostLive = unsafe extern "C" fn(*const u16, *const u16, *const f32, *const f32, *mut u16, i32,
    *const u32, *mut c_void) -> i32;
pub struct V41Hc<'a> {
    _library: &'a NativeLibrary,
    pre: Pre,
    post: Post,
    post_pre: PostPre,
    mixes: Mixes,
    mixes_workspace: MixesWorkspace,
    begin: Option<Begin>,
    pre_live: Option<PreLive>,
    post_live: Option<PostLive>,
}
impl NativeLibrary {
    pub fn v41_hc(&self) -> Result<V41Hc<'_>> {
        let initialize = unsafe {
            self.lib
                .get::<unsafe extern "C" fn() -> i32>(b"cuteafd_v41_hc_project_initialize")?
        };
        let status = unsafe { initialize() };
        crate::cuda_status_to_result("mHC AOT initialization", status)?;
        Ok(V41Hc {
            _library: self,
            // SAFETY: cuteafd_v41_hc.h ABI. The library outlives this handle.
            post_pre: unsafe { *self.lib.get::<PostPre>(b"cuteafd_v41_hc_post_pre")? },
            begin: unsafe {
                self.lib
                    .get::<Begin>(b"cuteafd_v41_hc_begin")
                    .ok()
                    .map(|symbol| *symbol)
            },
            mixes_workspace: unsafe {
                *self
                    .lib
                    .get::<MixesWorkspace>(b"cuteafd_v41_hc_mixes_workspace")?
            },
            mixes: unsafe { *self.lib.get::<Mixes>(b"cuteafd_v41_hc_mixes")? },
            pre: unsafe { *self.lib.get::<Pre>(b"cuteafd_v41_hc_pre")? },
            post: unsafe { *self.lib.get::<Post>(b"cuteafd_v41_hc_post")? },
            // SAFETY: PreLive and PostLive are the cuteafd_v41_live_rows.h
            // signatures, and V41Hc borrows the library (`_library`) for as
            // long as it can call them.
            pre_live: unsafe { super::v41_live_rows::optional(self, b"cuteafd_v41_hc_pre_live") },
            post_live: unsafe { super::v41_live_rows::optional(self, b"cuteafd_v41_hc_post_live") },
        })
    }
}
fn buffers(rows: usize, views: &[(CuteafdDeviceBuffer, usize)]) -> Result<()> {
    ensure!((1..=4096).contains(&rows), "invalid mHC rows");
    for (view, stride) in views {
        ensure!(
            !view.ptr.is_null() && view.bytes >= rows * stride,
            "invalid mHC buffer"
        );
    }
    Ok(())
}
impl V41Hc<'_> {
    /// # Safety
    /// All inputs are initialized on stream. The two outputs are disjoint from
    /// each other and the inputs. All planes remain live through completion.
    pub unsafe fn post_pre(
        &self, sublayer: CuteafdDeviceBuffer, residual: CuteafdDeviceBuffer,
        post: CuteafdDeviceBuffer, comb: CuteafdDeviceBuffer, pre: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, collapsed: CuteafdDeviceBuffer,
        rows: usize, stream: *mut c_void,
    ) -> Result<()> {
        buffers(rows, &[(sublayer, 10240), (residual, 40960), (post, 16), (comb, 64),
            (pre, 16), (output, 40960), (collapsed, 10240)])?;
        // SAFETY: caller guarantees stream ordering and independent destinations.
        let status = unsafe {
            (self.post_pre)(sublayer.ptr.cast(), residual.ptr.cast(), post.ptr.cast(),
                comb.ptr.cast(), pre.ptr.cast(), output.ptr.cast(), collapsed.ptr.cast(),
                rows as i32, stream)
        };
        crate::cuda_status_to_result("mHC post and lagged pre", status)
    }

    /// # Safety
    /// Inputs are initialized on this device. Outputs and scratch are disjoint
    /// from every input and each other, and remain live through stream completion.
    /// Returns false only when this library or row count uses the legacy path.
    pub unsafe fn try_begin(
        &self,
        residual: CuteafdDeviceBuffer,
        projection: CuteafdDeviceBuffer,
        scale: CuteafdDeviceBuffer,
        base: CuteafdDeviceBuffer,
        incoming: CuteafdDeviceBuffer,
        norm: CuteafdDeviceBuffer,
        predicted: CuteafdDeviceBuffer,
        post: CuteafdDeviceBuffer,
        comb: CuteafdDeviceBuffer,
        normalized: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<bool> {
        let Some(begin) = self.begin else {
            return Ok(false);
        };
        if rows > 256 {
            return Ok(false);
        }
        buffers(
            rows,
            &[
                (residual, 40960),
                (incoming, 16),
                (predicted, 16),
                (post, 16),
                (comb, 64),
                (normalized, 10240),
                (scratch, 8000),
            ],
        )?;
        buffers(
            1,
            &[
                (projection, 24 * 20480 * 4),
                (scale, 12),
                (base, 96),
                (norm, 10240),
            ],
        )?;
        let status = unsafe {
            begin(
                residual.ptr,
                projection.ptr,
                scale.ptr,
                base.ptr,
                incoming.ptr,
                norm.ptr,
                predicted.ptr,
                post.ptr,
                comb.ptr,
                normalized.ptr,
                scratch.ptr,
                scratch.bytes as u64,
                rows as i32,
                stream,
            )
        };
        crate::cuda_status_to_result("mHC begin", status)?;
        Ok(true)
    }

    /// # Safety
    /// Inputs must be initialized on the stream device and all buffers remain
    /// live through completion; outputs must be mutually disjoint and disjoint
    /// from inputs. Coefficients produced here belong to the following sublayer.
    pub unsafe fn mixes(
        &self,
        residual: CuteafdDeviceBuffer,
        projection: CuteafdDeviceBuffer,
        scale: CuteafdDeviceBuffer,
        base: CuteafdDeviceBuffer,
        pre: CuteafdDeviceBuffer,
        post: CuteafdDeviceBuffer,
        comb: CuteafdDeviceBuffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        buffers(
            rows,
            &[(residual, 40960), (pre, 16), (post, 16), (comb, 64)],
        )?;
        buffers(1, &[(projection, 24 * 20480 * 4), (scale, 12), (base, 96)])?;
        let status = unsafe {
            (self.mixes)(
                residual.ptr.cast(),
                projection.ptr.cast(),
                scale.ptr.cast(),
                base.ptr.cast(),
                pre.ptr.cast(),
                post.ptr.cast(),
                comb.ptr.cast(),
                rows as i32,
                stream,
            )
        };
        crate::cuda_status_to_result("mHC mixes", status)?;
        Ok(())
    }

    /// # Safety
    /// Inputs must be initialized on the stream device and all buffers remain
    /// live through completion; outputs must be mutually disjoint and disjoint
    /// from inputs. Scratch must also be disjoint from all inputs and outputs,
    /// and remain live through completion. Coefficients produced here belong to the following sublayer.
    pub unsafe fn mixes_workspace(
        &self,
        residual: CuteafdDeviceBuffer,
        projection: CuteafdDeviceBuffer,
        scale: CuteafdDeviceBuffer,
        base: CuteafdDeviceBuffer,
        pre: CuteafdDeviceBuffer,
        post: CuteafdDeviceBuffer,
        comb: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        buffers(
            rows,
            &[(residual, 40960), (pre, 16), (post, 16), (comb, 64)],
        )?;
        buffers(1, &[(projection, 24 * 20480 * 4), (scale, 12), (base, 96)])?;
        if rows <= 16 {
            buffers(rows, &[(scratch, 1536)])?;
        }
        let status = unsafe {
            (self.mixes_workspace)(
                residual.ptr.cast(),
                projection.ptr.cast(),
                scale.ptr.cast(),
                base.ptr.cast(),
                pre.ptr.cast(),
                post.ptr.cast(),
                comb.ptr.cast(),
                scratch.ptr,
                scratch.bytes as u64,
                rows as i32,
                stream,
            )
        };
        crate::cuda_status_to_result("mHC mixes", status)?;
        Ok(())
    }

    /// # Safety
    /// Inputs must be initialized on the stream's device and all buffers remain
    /// live through completion; output must be disjoint from both inputs.
    pub unsafe fn pre(
        &self,
        residual: CuteafdDeviceBuffer,
        pre: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.pre_live(residual, pre, output, rows, std::ptr::null(), stream) }
    }
    /// # Safety
    /// Same contract as pre; a non-null `live` is a 4-byte-aligned device
    /// live-row count read at replay. Null is the exact-row entry point.
    pub unsafe fn pre_live(
        &self,
        residual: CuteafdDeviceBuffer,
        pre: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: usize,
        live: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        buffers(rows, &[(residual, 40960), (pre, 16), (output, 10240)])?;
        let status = unsafe {
            if live.is_null() {
                (self.pre)(residual.ptr.cast(), pre.ptr.cast(), output.ptr.cast(), rows as i32, stream)
            } else {
                super::v41_live_rows::require(self.pre_live, "cuteafd_v41_hc_pre_live")?(
                    residual.ptr.cast(), pre.ptr.cast(), output.ptr.cast(), rows as i32, live, stream)
            }
        };
        crate::cuda_status_to_result("mHC pre", status)?;
        Ok(())
    }
    /// # Safety
    /// Same device/lifetime/output-disjointness contract as pre. Comb is FP32
    /// [rows,source,destination], not destination-major.
    pub unsafe fn post(
        &self,
        sublayer: CuteafdDeviceBuffer,
        residual: CuteafdDeviceBuffer,
        post: CuteafdDeviceBuffer,
        comb: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.post_live(sublayer, residual, post, comb, output, rows, std::ptr::null(), stream) }
    }
    /// # Safety
    /// Same contract as post; `live` as in pre_live.
    pub unsafe fn post_live(
        &self,
        sublayer: CuteafdDeviceBuffer,
        residual: CuteafdDeviceBuffer,
        post: CuteafdDeviceBuffer,
        comb: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: usize,
        live: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        buffers(
            rows,
            &[
                (sublayer, 10240),
                (residual, 40960),
                (post, 16),
                (comb, 64),
                (output, 40960),
            ],
        )?;
        let status = unsafe {
            if live.is_null() {
                (self.post)(sublayer.ptr.cast(), residual.ptr.cast(), post.ptr.cast(), comb.ptr.cast(),
                    output.ptr.cast(), rows as i32, stream)
            } else {
                super::v41_live_rows::require(self.post_live, "cuteafd_v41_hc_post_live")?(
                    sublayer.ptr.cast(), residual.ptr.cast(), post.ptr.cast(), comb.ptr.cast(),
                    output.ptr.cast(), rows as i32, live, stream)
            }
        };
        crate::cuda_status_to_result("mHC post", status)?;
        Ok(())
    }
}
