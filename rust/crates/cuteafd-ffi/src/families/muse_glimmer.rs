//! Rust side of native/families/muse_glimmer/cuda/text.cu.
use crate::NativeLibrary;
use anyhow::{ensure, Result};
use std::ffi::c_void;
type Ptr = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub token: u32,
    pub position: u32,
    pub slot: u32,
    pub page_offset: u32,
    /// Optional normalized BF16 vision replacement on this device.
    pub media: *const c_void,
}

impl Row {
    /// Padding does not touch either cache, even when the page table is empty.
    pub const PAD: Self = Self {
        token: 0,
        position: 0,
        slot: u32::MAX,
        page_offset: 0,
        media: std::ptr::null(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Batch {
    pub rows: *const Row,
    pub pages: *const u32,
    pub count: i32,
    pub kv_heads: i32,
    pub ring: i32,
    pub window: i32,
    pub format: i32,
    pub eps: f32,
    pub post_eps: f32,
    pub q_scale: f32,
    pub multiplier: f32,
    pub cap: f32,
    pub record_bytes: i32,
    pub hidden: i32,
    pub local_intermediate: i32,
    pub local_vocab: i32,
    /// Copied by value into kernel/graph parameters, never a host pointer.
    pub inv_freq: [f32; 64],
    pub staged: Ptr,
    pub k_signs: *const u32,
    pub v_signs: *const u32,
    pub slot_elements: u64,
}

const _: () = assert!(size_of::<Row>() == 24 && size_of::<Batch>() == 360);

#[repr(i32)]
#[derive(Debug, Copy, Clone)]
pub enum Op {
    Embed,
    Pre,
    PostAdd,
    Final,
    Attention,
    SwiGlu,
    Logits,
    Seal,
}

impl NativeLibrary {
    /// # Safety
    /// All pointers are on the stream device through completion. Embed takes
    /// [vocab,hidden] -> [rows,hidden], norms use the same hidden width.
    /// Attention takes Q,K,V,gate (16:1, D=128) and the corresponding layer's
    /// cache. BMS attention also requires the layer's BF16 staging and the
    /// sign tables for rotated heads. Seal takes one complete staged page
    /// in x and one destination page in pool, with no concurrent readers.
    /// SwiGlu takes two [rows,local_intermediate] planes. Logits operates
    /// in-place on F32 [rows,local_vocab]. Metadata indices must be valid.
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
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glimmer_text_v4") }?;
        // SAFETY: caller retains the buffers. The entry copies the host descriptor.
        let code = unsafe { f(b, op, x, w, y, gate, pool, stream) };
        ensure!(code == 0, "Glimmer {op:?} failed with CUDA status {code}");
        Ok(())
    }
}
