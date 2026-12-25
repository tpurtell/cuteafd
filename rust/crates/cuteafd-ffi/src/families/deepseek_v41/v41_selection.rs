//! Private qualification build only. The native artifact includes the selector DSO.
use crate::{cuda_status_to_result, CuteafdDeviceBuffer as Buffer};
use anyhow::{ensure, Context, Result};
use libloading::Library;
use std::{ffi::c_void, path::Path, ptr::NonNull};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Tokens = 0,
    Source = 1,
    Follower = 2,
}

/// Matches cuteafd_v41_selection_t. The native validator checks every active
/// span, alignment, device and output alias before any work is queued.
#[repr(C)]
pub struct Plan {
    pub mode: Mode,
    pub rows: i32,
    pub width: i32,
    pub slots: i32,
    pub stride: i32,
    pub capacity: u64,
    pub proposal_capacity: u64,
    pub q: Buffer,
    pub qs: Buffer,
    pub weights: Buffer,
    pub keys: Buffer,
    pub ks: Buffer,
    pub pages: Buffer,
    pub lengths: Buffer,
    pub metadata: Buffer,
    pub proposals: Buffer,
    pub ps: Buffer,
    pub tokens: Buffer,
    pub blocks: Buffer,
    pub bases: Buffer,
    pub packed: Buffer,
}

type Stream = *mut c_void;
pub struct Module {
    _library: Library,
    initialize: unsafe extern "C" fn() -> i32,
    bind: unsafe extern "C" fn(Stream, *mut Stream) -> i32,
    unbind: unsafe extern "C" fn(Stream),
    launch: unsafe extern "C" fn(*const Plan, *const c_void) -> i32,
    validate: unsafe extern "C" fn(*const Plan) -> i32,
}

impl crate::NativeLibrary {
    /// Keep the selector pinned through graph retirement, including quarantine
    /// after a failed drain. Device initialization is per binding, outside capture.
    pub fn v41_selector(&self) -> Result<&Module> {
        self.selector
            .get_or_init(|| {
                // golden-run mounts additional read-only files at their host paths.
                let path = std::env::var_os("CUTEAFD_V41_SELECTION_TEST_LIB")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| self.artifact_root().join("libselection_bound.so"));
                // SAFETY: private kits supply this trusted ABI after digest verification.
                unsafe { Module::load(&path) }.map_err(|e| format!("{}: {e:#}", path.display()))
            })
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

impl Module {
    /// # Safety
    /// Supply the trusted, ABI-matched selection library. Keep this module
    /// loaded through the last graph and stream using its kernels.
    pub unsafe fn load(path: &Path) -> Result<Self> {
        ensure!(
            path.is_absolute() && path.is_file(),
            "expected absolute selector DSO path"
        );
        // SAFETY: the caller supplies the matching private C ABI. Every
        // symbol is resolved before device initialization and retained here.
        unsafe {
            let lib = Library::new(path)?;
            Ok(Self {
                initialize: *lib.get(b"cuteafd_v41_selection_initialize")?,
                bind: *lib.get(b"cuteafd_v41_selection_bind")?,
                unbind: *lib.get(b"cuteafd_v41_selection_unbind")?,
                launch: *lib.get(b"cuteafd_v41_selection_launch_bound")?,
                validate: *lib.get(b"cuteafd_v41_selection_validate")?,
                _library: lib,
            })
        }
    }

    /// Load all four kernel variants on this device before measuring residency.
    pub fn preload(&self) -> Result<()> {
        // SAFETY: initialization is idempotent and takes no user pointers.
        cuda_status_to_result("V4.1 selection initialize", unsafe { (self.initialize)() })
    }

    pub fn validate(&self, plan: &Plan) -> Result<()> {
        // SAFETY: validation inspects the host descriptor only.
        cuda_status_to_result("V4.1 selection descriptor", unsafe {
            (self.validate)(plan)
        })
    }

    /// # Safety
    /// Bind outside capture to a live stream on the current device. The
    /// stream must outlive the binding. No device reset while bindings or
    /// captured graphs exist. Initialization publishes readiness once.
    pub unsafe fn bind(&self, stream: Stream) -> Result<Binding<'_>> {
        self.preload()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: live current device and borrowed stream per caller. The
        // native call verifies the stream owner before publishing a handle.
        unsafe {
            cuda_status_to_result("V4.1 selection bind", (self.bind)(stream, &mut raw))?;
        }
        Ok(Binding {
            module: self,
            stream,
            raw: NonNull::new(raw).context("null selector binding")?,
        })
    }
}

pub struct Binding<'a> {
    module: &'a Module,
    stream: Stream,
    raw: NonNull<c_void>,
}

impl Binding<'_> {
    /// # Safety
    /// The caller supplies the actual enqueue/capture stream. All views are
    /// pinned until drain and graph retirement, with valid query and cache
    /// leases, causal metadata, immutable proposals and ordered scratch use.
    pub unsafe fn launch(&self, plan: &Plan, stream: Stream) -> Result<()> {
        ensure!(
            stream == self.stream,
            "V4.1 selection bound and enqueue streams differ"
        );
        // SAFETY: only the verified stream can reach this bound launch. The
        // device, byte ranges and aliases are checked in the native wrapper.
        let status = unsafe { (self.module.launch)(plan, self.raw.as_ptr()) };
        cuda_status_to_result("V4.1 fused selection", status)
    }
}

impl Drop for Binding<'_> {
    fn drop(&mut self) {
        // SAFETY: unique immutable handle, released before stream destruction.
        unsafe { (self.module.unbind)(self.raw.as_ptr()) }
    }
}
