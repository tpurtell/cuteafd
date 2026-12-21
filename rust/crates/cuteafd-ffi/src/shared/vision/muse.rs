//! Module-only references for sampling before the tower arenas are admitted.
use super::{check, VisionError};
use crate::NativeLibrary;
use std::ffi::{c_char, c_void};

type Create = unsafe extern "C" fn(i32, i32, *const c_char, *mut *mut c_void) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void) -> i32;

/// Each entry also owns its pointwise programs. NativeVision takes its own
/// references on the encoder thread before startup releases this pair.
pub struct MuseModules<'a> {
    _library: &'a NativeLibrary,
    owners: [*mut c_void; 2],
    destroy: Destroy,
}

impl NativeLibrary {
    /// Retain both attention entries for the current device. The native
    /// registry loads each program once per device, under its own mutex.
    pub fn preload_muse_vision(&self) -> Result<MuseModules<'_>, VisionError> {
        // SAFETY: signatures match cuteafd_vision_attention_internal.h.
        // Resolve destruction before creating either owner. The borrow keeps
        // both symbols live through cleanup, including a failed second load.
        let (create, destroy) = unsafe {
            (
                *self
                    .lib
                    .get::<Create>(b"cuteafd_vision_attention_create_entry")?,
                *self
                    .lib
                    .get::<Destroy>(b"cuteafd_vision_attention_destroy")?,
            )
        };
        let mut modules = MuseModules {
            _library: self,
            owners: [std::ptr::null_mut(); 2],
            destroy,
        };
        for (windowed, owner) in modules.owners.iter_mut().enumerate() {
            // SAFETY: the Muse tower uses 96-wide heads, full and windowed.
            // Native create initializes the unique output slot or leaves it null.
            check(unsafe { create(96, windowed as i32, c"muse".as_ptr(), owner) })?;
        }
        Ok(modules)
    }
}

impl Drop for MuseModules<'_> {
    fn drop(&mut self) {
        for &owner in self.owners.iter().rev() {
            if !owner.is_null() {
                // SAFETY: this reference was never launched and is released once.
                let status = unsafe { (self.destroy)(owner) };
                if status != 0 {
                    tracing::error!(status, "Muse vision module release failed");
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn muse_inventory_handoff_and_partial_load_cleanup() -> anyhow::Result<()> {
    let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let before = fixture.events()?;
    let inventory = library.preload_muse_vision()?;
    let encoder = library.preload_muse_vision()?;
    drop(inventory);
    assert_eq!(fixture.events()?, format!("{before}FW"));
    drop(encoder);
    assert_eq!(fixture.events()?, format!("{before}FWwf"));

    // SAFETY: the private CPU fixture accepts one integer toggle.
    unsafe {
        library
            .lib
            .get::<unsafe extern "C" fn(i32)>(b"fixture_fail_window")?(1);
    }
    assert!(library.preload_muse_vision().is_err());
    assert_eq!(fixture.events()?, format!("{before}FWwfFf"));
    Ok(())
}
