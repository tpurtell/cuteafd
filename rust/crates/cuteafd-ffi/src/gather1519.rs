//! Spark responder for the dedicated KV gather qualification grant.
use std::ffi::c_void;

pub const GRANT: usize = 48 << 20;
pub const RESERVED: usize = 8 << 20;
pub const OUTPUT: usize = 256 << 10;
pub const DONE: usize = 128;
pub const COUNT: usize = 256;
pub const CAP: usize = 8192;

unsafe extern "C" {
    /// # Safety
    /// Hold the exclusive zeroed GRANT-byte host arena until stop returns.
    fn gather1519_start(arena: *mut u8) -> *mut c_void;
    fn gather1519_stop(handle: *mut c_void);

}

pub struct Responder(usize);

impl Responder {
    /// # Safety
    /// The caller retains the exclusive fresh GRANT-byte arena and
    /// joins this worker before releasing its registration or backing.
    pub unsafe fn start(arena: usize) -> Option<Self> {
        // SAFETY: forwarded arena contract.
        let ptr = unsafe { gather1519_start(arena as *mut u8) };
        (!ptr.is_null()).then(|| Self(ptr as usize))
    }
}

impl Drop for Responder {
    fn drop(&mut self) {
        // SAFETY: sole owner, exactly one join before the arena is released.
        unsafe { gather1519_stop(self.0 as *mut c_void) }
    }
}
