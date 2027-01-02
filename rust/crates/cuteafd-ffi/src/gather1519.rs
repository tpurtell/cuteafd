//! Spark responder for the dedicated KV gather qualification grant.
use crate::{memory_ledger, NativeLibrary};
use cuteafd_core::remote_arena::RemoteArenaOwner;
use std::{
    ffi::{c_char, c_void, CString},
    sync::Arc,
};

pub const GRANT: usize = 48 << 20;
pub const RESERVED: usize = 8 << 20;
pub const OUTPUT: usize = 256 << 10;
pub const DONE: usize = 128;
pub const COUNT: usize = 256;
pub const CAP: usize = 8192;

type Register = unsafe extern "C" fn(*mut c_void, usize, u32, *const c_char) -> i32;
type Unregister = unsafe extern "C" fn(*mut c_void) -> i32;

unsafe extern "C" {
    /// # Safety
    /// Hold the exclusive zeroed GRANT-byte host arena until stop returns.
    fn gather1519_start(
        arena: *mut u8,
        pin: Register,
        unpin: Unregister,
        kind: u32,
        owner: *const c_char,
    ) -> *mut c_void;
    fn gather1519_stop(handle: *mut c_void);

}

pub struct Responder {
    handle: usize,
    // Keep the native registration ABI loaded through the worker's final unregister.
    _library: Arc<NativeLibrary>,
}

impl Responder {
    /// # Safety
    /// The caller retains the exclusive fresh GRANT-byte arena and
    /// joins this worker before releasing its registration or backing.
    pub unsafe fn start(library: Arc<NativeLibrary>, arena: usize) -> Option<Self> {
        // ThpHostArena already owns these exact pinned bytes. Register the same
        // backing under its live KV tag, without charging a second allocation.
        let tag = RemoteArenaOwner::Kv.tag();
        if memory_ledger::tag_of(arena) != Some(tag) {
            return None;
        }
        let owner = CString::new(tag.owner).ok()?;
        // SAFETY: resolve both native host mapping ABI functions before pinning.
        // The worker consumes owner during registration before start returns.
        // The library and arena stay live until stop joins the worker.
        let ptr = unsafe {
            let pin = *library
                .lib
                .get::<Register>(b"cuteafd_register_host_mapping")
                .ok()?;
            let unpin = *library
                .lib
                .get::<Unregister>(b"cuteafd_unregister_host_mapping")
                .ok()?;
            gather1519_start(
                arena as *mut u8,
                pin,
                unpin,
                tag.kind.as_raw(),
                owner.as_ptr(),
            )
        };
        (!ptr.is_null()).then(|| Self {
            handle: ptr as usize,
            _library: library,
        })
    }
}

impl Drop for Responder {
    fn drop(&mut self) {
        // SAFETY: sole owner, exactly one join before the arena is released.
        unsafe { gather1519_stop(self.handle as *mut c_void) }
    }
}
