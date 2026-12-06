//! Ordinary ERNIE target rowwise producer bindings (not MLA-DSA).
pub mod dspark;
pub mod draft_head;
use crate::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use anyhow::{Result, ensure};
use std::ffi::c_void;

type Situ =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
type Latent =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, *mut c_void) -> i32;

type MaskRoutes = unsafe extern "C" fn(*const i32, *mut i32, *mut f32, i32, *mut c_void) -> i32;

type MoePost = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *mut c_void, i32, *mut c_void,
) -> i32;

pub struct ErnieTargetOps<'a> {
    _library: &'a NativeLibrary,
    situ: Situ,
    latent: Latent,
    moe_post: MoePost,
    mask_routes: MaskRoutes,
}
impl NativeLibrary {
    pub fn ernie_target_ops(&self) -> Result<ErnieTargetOps<'_>> {
        // SAFETY: the symbols have the target_ops.cu signatures.
        unsafe {
            Ok(ErnieTargetOps {
                _library: self,
                situ: *self.lib.get(b"cuteafd_ernie55_target_situ")?,
                latent: *self.lib.get(b"cuteafd_ernie55_target_latent_norm")?,
                moe_post: *self.lib.get(b"cuteafd_ernie55_target_moe_post")?,
                mask_routes: *self.lib.get(b"cuteafd_ernie55_mask_inactive_routes")?,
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
fn check_moe_post(rows: usize, routed: Buffer, shared: Buffer, residual: Buffer,
    post: Buffer, comb: Buffer, out: Buffer) -> Result<()> {
    ensure!((1..=4096).contains(&rows), "ERNIE fused MoE post rows");
    let column_bytes = rows * 4096 * 2;
    ensure!([routed, shared, residual, out].iter().all(|b| (b.ptr as usize).is_multiple_of(2))
        && [post, comb].iter().all(|b| (b.ptr as usize).is_multiple_of(4)),
        "ERNIE fused MoE post alignment");
    check(rows, out, 4 * column_bytes, &[(routed, column_bytes), (shared, column_bytes),
        (residual, 4 * column_bytes), (post, rows * 4 * 4), (comb, rows * 16 * 4)])
}

fn check_mask_routes(rows: usize, slots: Buffer, ids: Buffer, weights: Buffer) -> Result<()> {
    ensure!((1..=4096).contains(&rows), "ERNIE masked route rows");
    let row_bytes = rows * 4;
    let route_bytes = row_bytes * 10;
    ensure!(ids.device_id >= 0 && [slots, ids, weights].iter()
        .all(|b| b.flags == 0 && (b.ptr as usize).is_multiple_of(4)),
        "ERNIE masked route device or alignment");
    check(rows, ids, route_bytes, &[(slots, row_bytes), (weights, route_bytes)])?;
    check(rows, weights, route_bytes, &[(slots, row_bytes), (ids, route_bytes)])
}

impl ErnieTargetOps<'_> {
    /// Mask only rows with negative ordinary HCA write slots. The slot
    /// plane is updated outside graph capture; IDs and weights retain their
    /// bucket shape on every replay.
    /// # Safety
    /// The retained slot metadata and complete router outputs belong to
    /// this stream; no concurrent reader may consume the routes until done.
    pub unsafe fn mask_inactive_routes(
        &self, slots: Buffer, ids: Buffer, weights: Buffer, rows: usize, stream: *mut c_void,
    ) -> Result<()> {
        check_mask_routes(rows, slots, ids, weights)?;
        // SAFETY: validated disjoint extents; caller orders the router and dispatch.
        let status = unsafe { (self.mask_routes)(slots.ptr.cast(), ids.ptr.cast(), weights.ptr.cast(),
            rows as i32, stream) };
        ensure!(status == 0, "ERNIE inactive-route mask launch: CUDA status {status}");
        Ok(())
    }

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
    /// Routed and shared outputs are complete BF16 (after any rank meet
    /// and projection egress). Residual is BF16, post/comb F32. All views
    /// stay live on the stream through completion or graph replay.
    pub unsafe fn moe_post(
        &self,
        routed: Buffer,
        shared: Buffer,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        out: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        check_moe_post(rows, routed, shared, residual, post, comb, out)?;
        // SAFETY: validated extents/devices/aliases; the caller retains
        // stream-ordered complete operands through execution.
        let status = unsafe {
            (self.moe_post)(routed.ptr, shared.ptr, residual.ptr, post.ptr, comb.ptr,
                out.ptr, rows as i32, stream)
        };
        ensure!(status == 0, "ERNIE fused MoE post-mix launch: CUDA status {status}");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_route_mask_validates_complete_disjoint_same_device_planes() {
        let mut storage = vec![0u32; 4 * 21];
        let base = storage.as_mut_ptr();
        let b = |offset, bytes| Buffer {
            ptr: base.wrapping_add(offset).cast(), bytes, device_id: 0, flags: 0,
        };
        let (slots, ids, weights) = (b(0, 16), b(4, 160), b(44, 160));
        assert!(check_mask_routes(4, slots, ids, weights).is_ok());
        assert!(check_mask_routes(5, slots, ids, weights).is_err());
        assert!(check_mask_routes(0, slots, ids, weights).is_err());
        assert!(check_mask_routes(4, slots, ids, b(43, 160)).is_err());
        assert!(check_mask_routes(4, slots, ids, Buffer { device_id: 1, ..weights }).is_err());
        assert!(check_mask_routes(4, slots, ids, Buffer { bytes: 156, ..weights }).is_err());
        assert!(check_mask_routes(4, b(3, 16), ids, weights).is_err());
    }

    #[test]
    fn moe_post_requires_complete_disjoint_rank_local_views() {
        // Geometry only: no GPU call and no data reads. A real allocation
        // lets the test exercise subview overlap, not fabricate pointer values.
        let n = 4096 * 2;
        let mut storage = vec![0u64; (10 * n + 80) / 8];
        let base = storage.as_mut_ptr().cast::<u8>();
        let b = |offset, bytes| Buffer {
            ptr: base.wrapping_add(offset).cast(), bytes, device_id: 0, flags: 0,
        };
        let routed = b(0, n);
        let shared = b(n, n);
        let residual = b(2 * n, 4 * n);
        let out = b(6 * n, 4 * n);
        let post = b(10 * n, 16);
        let comb = b(10 * n + 16, 64);
        assert!(check_moe_post(1, routed, shared, residual, post, comb, out).is_ok());
        assert!(check_moe_post(0, routed, shared, residual, post, comb, out).is_err());
        assert!(check_moe_post(4097, routed, shared, residual, post, comb, out).is_err());
        assert!(check_moe_post(1, routed, shared, residual, post, comb,
            Buffer { bytes: out.bytes - 2, ..out }).is_err());
        assert!(check_moe_post(1, routed, shared, residual, post,
            Buffer { bytes: comb.bytes - 4, ..comb }, out).is_err());
        assert!(check_moe_post(1, routed, shared, residual,
            Buffer { device_id: 1, ..post }, comb, out).is_err());
        // Interior aliases are not made safe by the fused kernel.
        assert!(check_moe_post(1, routed, b(7 * n, n), residual, post, comb, out).is_err());
        assert!(check_moe_post(1, routed, shared, residual, post, comb,
            b(2 * n + 2, 4 * n)).is_err());
        assert!(check_moe_post(1, routed, shared, residual,
            b(10 * n + 2, 16), comb, out).is_err());
    }
}

type SituLive = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void,
    i32, i32, *const u32, *mut c_void) -> i32;
type LatentLive = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void,
    i32, *const u32, *mut c_void) -> i32;
type MoePostLive = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void,
    *const c_void, *const c_void, *mut c_void, i32, *const u32, *mut c_void) -> i32;

/// Separate family-native live symbols. Do not require these on the exact
/// row path and do not silently fall back when a live launch is requested.
pub struct ErnieTargetOpsLive<'a> {
    _library: &'a NativeLibrary,
    situ: SituLive,
    latent: LatentLive,
    moe_post: MoePostLive,
}

impl NativeLibrary {
    pub fn ernie_target_ops_live(&self) -> Result<ErnieTargetOpsLive<'_>> {
        // SAFETY: exact signatures in target_ops.cu.
        unsafe {
            Ok(ErnieTargetOpsLive {
                _library: self,
                situ: *self.lib.get(b"cuteafd_ernie55_target_situ_live")?,
                latent: *self.lib.get(b"cuteafd_ernie55_target_latent_norm_live")?,
                moe_post: *self.lib.get(b"cuteafd_ernie55_target_moe_post_live")?,
            })
        }
    }
}

fn live_header(header: Buffer, out: Buffer) -> Result<*const u32> {
    ensure!(header.device_id == out.device_id && header.bytes == 16
        && !header.ptr.is_null() && (header.ptr as usize).is_multiple_of(16),
        "ERNIE live-row header extent/device");
    Ok(header.ptr.cast::<u32>().cast_const())
}

impl ErnieTargetOpsLive<'_> {
    /// # Safety
    /// All row buffers and the aligned device header remain owned through
    /// stream completion/replay, and the header's live count bounds the bucket.
    pub unsafe fn situ(&self, gate: Buffer, up: Buffer, out: Buffer,
        rows: usize, width: usize, header: Buffer, stream: *mut c_void) -> Result<()> {
        ensure!(matches!(width, 1024 | 2048 | 7168 | 14336) && rows <= 4096,
            "ERNIE live SiTU geometry");
        let bytes = rows * width * 2;
        check(rows, out, bytes, &[(gate, bytes), (up, bytes)])?;
        let live = live_header(header, out)?;
        // SAFETY: checked extents, caller retains operands and orders header upload.
        ensure!(unsafe { (self.situ)(gate.ptr, up.ptr, out.ptr, rows as i32, width as i32, live, stream) } == 0,
            "ERNIE live SiTU launch");
        Ok(())
    }
    /// # Safety
    /// Same header/stream lifetime contract as situ, with complete F32 sum.
    pub unsafe fn latent_norm(&self, sum: Buffer, weight: Buffer, out: Buffer,
        rows: usize, header: Buffer, stream: *mut c_void) -> Result<()> {
        ensure!(rows <= 4096, "ERNIE live latent rows");
        check(rows, out, rows * 2048 * 2, &[(sum, rows * 2048 * 4), (weight, 2048 * 2)])?;
        let live = live_header(header, out)?;
        ensure!(unsafe { (self.latent)(sum.ptr, weight.ptr, out.ptr, rows as i32, live, stream) } == 0,
            "ERNIE live latent norm launch");
        Ok(())
    }
    /// # Safety
    /// Complete sum/retained operands and ordered header as above.
    pub unsafe fn moe_post(&self, routed: Buffer, shared: Buffer, residual: Buffer,
        post: Buffer, comb: Buffer, out: Buffer, rows: usize, header: Buffer,
        stream: *mut c_void) -> Result<()> {
        check_moe_post(rows, routed, shared, residual, post, comb, out)?;
        let live = live_header(header, out)?;
        ensure!(unsafe { (self.moe_post)(routed.ptr, shared.ptr, residual.ptr, post.ptr,
            comb.ptr, out.ptr, rows as i32, live, stream) } == 0, "ERNIE live MoE post launch");
        Ok(())
    }
}
