//! Rust side of native/families/muse_glimmer/cuda/text.cu (Stage B pointwise kernels).
use crate::NativeLibrary;
use anyhow::{ensure, Result};
use std::ffi::c_void;
type Ptr = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub token: u32,
    pub slot: u32,
    /// Optional normalized BF16 vision replacement on this device.
    pub media: *const c_void,
}

impl Row {
    /// Padding zeroes output in `Embed`/`EmbedPre` without touching any table.
    pub const PAD: Self = Self {
        token: 0,
        slot: u32::MAX,
        media: std::ptr::null(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Batch {
    pub rows: *const Row,
    pub count: i32,
    pub hidden: i32,
    pub local_intermediate: i32,
    pub local_vocab: i32,
    pub eps: f32,
    pub post_eps: f32,
    pub multiplier: f32,
    pub cap: f32,
}

const _: () = assert!(size_of::<Row>() == 16 && size_of::<Batch>() == 40);

#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Op {
    Embed = 0,
    Pre = 1,
    PostAdd = 2,
    Final = 3,
    SwiGlu = 4,
    Logits = 5,
    EmbedPre = 6,
    PostAddPre = 7,
    PostAddFinal = 8,
}

impl NativeLibrary {
    /// # Safety
    /// All pointers are on the stream device through completion. Embed takes
    /// [vocab,hidden] -> [rows,hidden], norms use the same hidden width.
    /// EmbedPre takes embed (x), pre_w (w), hidden (y), and pre-norm out (gate).
    /// PostAddPre/PostAddFinal take branch (x), post_w (w), hidden in-place (y),
    /// next_w (gate), and next-norm out (pool).
    /// SwiGlu takes two [rows,local_intermediate] planes. Logits operates
    /// in-place on F32 [rows,local_vocab]. Metadata indices must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glimmer_text(
        &self,
        b: &Batch,
        op: Op,
        x: Ptr,
        w: Ptr,
        y: Ptr,
        gate: Ptr,
        pool: Ptr,
        stream: Ptr,
    ) -> Result<()> {
        type F = unsafe extern "C" fn(*const Batch, Op, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr) -> i32;
        // SAFETY: the exported C entry point has this signature.
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glimmer_text_v6") }?;
        // SAFETY: caller retains the buffers. The entry copies the host descriptor.
        let code = unsafe { f(b, op, x, w, y, gate, pool, stream) };
        ensure!(code == 0, "Glimmer {op:?} failed with CUDA status {code}");
        Ok(())
    }
}
