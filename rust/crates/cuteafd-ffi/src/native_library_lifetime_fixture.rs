//! Explicit-slot CPU fake-DSO support; never enabled in production builds.
use crate::*;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;

static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
// Cargo rebuilds this artifact when any fixture source/header changes. Embedding
// it keeps relocated test binaries independent of the build machine's OUT_DIR.
static MODULE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/liblifetime_fixture.so"));
/// The same with the native calls that take a live row count.
static LIVE_MODULE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/liblifetime_fixture_live.so"));
static KERNELS_MODULE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libcuteafd_kernels.so"));

pub struct Fixture {
    module: PathBuf,
    kernels_module: PathBuf,
    events: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedProgramLaunch {
    pub index: u32,
    /// Current device at the launch.
    pub device: i32,
    pub ptrs: Vec<usize>,
    pub scalars: Vec<u64>,
}

/// One launch that a fake EXL3 module took: the wire decode `w`, the routes `r`, the core `c` or the sum `s`, or the local
/// reduction `f`, the two cards' reduction `r` or a BF16 sum `a` of the main library. The core and the sum name no rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedExl3Launch {
    pub kind: char,
    pub rows: usize,
    pub stream: usize,
    pub ptrs: Vec<usize>,
}

/// One queued peer operation of [`Fixture::peer_ordering_model`]: a push (`p`), a wait (`w`) or a copy without a
/// signal (`c`). Fields that the kind doesn't have are 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerOperation { pub stream: usize, pub dst: usize, pub src: usize, pub bytes: usize, pub flag: usize }

/// One recorded CUDA event operation: an `event_record` (`R`, `is_wait == false`) or a `stream_wait_event`
/// (`W`, `is_wait == true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamEventOp { pub stream: usize, pub event: usize, pub is_wait: bool }

/// One recorded `cuteafd_router_select_softmax` call in [`Fixture::peer_ordering_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterSelectOp {
    pub device: i32,
    pub stream: usize,
    pub logits: usize,
    pub ids: usize,
    pub routing: usize,
    pub rows: i32,
    pub experts: i32,
    pub topk: i32,
}

impl Fixture {
    pub fn directory(&self) -> &std::path::Path {
        self.module.parent().expect("fixture module has a directory")
    }

    /// Hermetic CPU fixture beside this test executable, inside its asserted
    /// NVMe Cargo target. No task-specific path or shared mutable DSO is used.
    pub fn build_for_tests() -> Result<Self> {
        Self::build_in(&Self::test_root()?)
    }

    /// [`Self::build_for_tests`] with the native calls of row buckets, which other fixtures lack on purpose.
    pub fn build_with_live_rows() -> Result<Self> { Self::build_with_live_rows_in(&Self::test_root()?) }

    pub fn build_with_live_rows_in(root: &std::path::Path) -> Result<Self> { Self::build_at(root.to_path_buf(), LIVE_MODULE) }

    fn test_root() -> Result<PathBuf> {
        let executable = std::env::current_exe()?;
        Ok(executable.parent().context("test executable has no parent")?.join("native-fixtures"))
    }

    pub fn build() -> Result<Self> {
        let root = PathBuf::from(
            std::env::var_os("CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR")
                .context("set CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR under the CuteAFD builds root")?,
        );
        Self::build_at(root, MODULE)
    }

    /// Instantiate a private DSO from the artifact compiled before tests run.
    pub fn build_in(root: &std::path::Path) -> Result<Self> {
        Self::build_at(root.to_path_buf(), MODULE)
    }

    fn build_at(root: PathBuf, library: &[u8]) -> Result<Self> {
        let allowed_roots = cuteafd_core::paths::allowed_build_roots();
        anyhow::ensure!(
            !allowed_roots.is_empty(),
            "no existing safe CuteAFD builds root found (expected {})",
            cuteafd_core::paths::builds_root()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<unset>".to_string())
        );
        let under_allowed = |path: &std::path::Path| {
            allowed_roots.iter().any(|allowed| path.starts_with(allowed))
        };
        let allowed_list = || {
            allowed_roots
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(" or ")
        };
        anyhow::ensure!(
            root.is_absolute()
                && !root
                    .components()
                    .any(|part| part == std::path::Component::ParentDir),
            "fixture directory must be an absolute path without '..' under {}",
            allowed_list()
        );
        cuteafd_core::paths::assert_safe_build_filesystem(&root)
            .map_err(|reason| anyhow::anyhow!("unsafe fixture build filesystem: {reason}"))?;
        let existing = root
            .ancestors()
            .find(|path| path.exists())
            .context("fixture directory has no existing parent")?;
        let existing_canonical = existing.canonicalize()?;
        cuteafd_core::paths::assert_safe_build_filesystem(&existing_canonical)
            .map_err(|reason| anyhow::anyhow!("unsafe fixture build filesystem: {reason}"))?;
        anyhow::ensure!(
            under_allowed(&existing_canonical),
            "fixture directory must be under {}",
            allowed_list()
        );
        fs::create_dir_all(&root)?;
        let root = root.canonicalize()?;
        cuteafd_core::paths::assert_safe_build_filesystem(&root)
            .map_err(|reason| anyhow::anyhow!("unsafe fixture build filesystem: {reason}"))?;
        anyhow::ensure!(
            under_allowed(&root),
            "fixture directory escapes NVMe build root"
        );
        // Container PID namespaces can reuse the same PID on the next run.
        // Keep all prior evidence and claim a fresh directory atomically.
        let directory = loop {
            let directory = root.join(format!(
                "lifetime-{}-{}",
                std::process::id(),
                NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&directory) {
                Ok(()) => break directory,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        };
        let module = directory.join("liblifetime_fixture.so");
        let kernels_module = directory.join("libcuteafd_kernels.so");
        // A different inode per instance is essential: dlopen shares mutable
        // fake-device globals when callers reuse a pathname or a hard link.
        fs::write(&module, library)?;
        fs::write(&kernels_module, KERNELS_MODULE)?;
        let events = directory.join("events");
        fs::write(&events, [])?;
        Ok(Self { module, kernels_module, events })
    }

    /// Configure static package ABI before loading a CPU expert module.
    pub fn configure_fp8(&self, library: &NativeLibrary, words: &[u32; crate::fp8_moe::FP8_MOE_INFO_WORDS], scratch: &[u64; crate::fp8_moe::FP8_MOE_MAX_CAPACITIES]) -> Result<()> {
        // SAFETY: the CPU-only export copies the two fixed-size arrays synchronously.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(*const u32, *const u64)> =
                library.lib.get(b"fixture_configure_fp8")?;
            configure(words.as_ptr(), scratch.as_ptr());
        }
        Ok(())
    }

    pub fn configure_fp8_segments(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this CPU-only fixture export toggles its static segment metadata.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn()> = library.lib.get(b"fixture_configure_fp8_segments")?;
            configure();
        }
        Ok(())
    }

    /// Make one decode capacity of the stand-in package state another recipe than m1 (0: none).
    pub fn configure_fp8_odd_recipe(&self, library: &NativeLibrary, capacity: u32) -> Result<()> {
        // SAFETY: this CPU-only fixture export sets one static scalar.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(u32)> = library.lib.get(b"fixture_configure_fp8_odd_recipe")?;
            configure(capacity);
        }
        Ok(())
    }

    /// Whether the row-addressed program has a compressed-reply producer (MXFP8 has none).
    pub fn configure_fp8_segment_replies(&self, library: &NativeLibrary, enabled: bool) -> Result<()> {
        // SAFETY: this CPU-only fixture export toggles one static flag.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32)> =
                library.lib.get(b"fixture_configure_fp8_segment_replies")?;
            configure(i32::from(enabled));
        }
        Ok(())
    }

    /// The `(capacity, rows)` arguments passed to the most recent `cuteafd_fp8moe_launch`.
    pub fn last_fp8_launch(&self, library: &NativeLibrary) -> Result<(u32, i32)> {
        let (mut capacity, mut rows) = (0u32, 0i32);
        // SAFETY: this CPU-only fixture export writes two live stack scalars synchronously.
        unsafe {
            let read: Symbol<unsafe extern "C" fn(*mut u32, *mut i32)> =
                library.lib.get(b"fixture_last_fp8_launch")?;
            read(&mut capacity, &mut rows);
        }
        Ok((capacity, rows))
    }

    /// The 11 raw pointer addresses passed to the most recent FP8 MoE launch.
    pub fn last_fp8_launch_pointers(&self, library: &NativeLibrary) -> Result<[usize; 11]> {
        let mut pointers = [0usize; 11];
        // SAFETY: this CPU-only fixture export writes exactly 11 usize addresses synchronously.
        unsafe {
            let read: Symbol<unsafe extern "C" fn(*mut usize)> =
                library.lib.get(b"fixture_last_fp8_launch_pointers")?;
            read(pointers.as_mut_ptr());
        }
        Ok(pointers)
    }

    pub fn load(&self) -> Result<NativeLibrary> {
        // SAFETY: this test just compiled the fixture with the native ABI.
        let library = unsafe { NativeLibrary::load(&self.module)? };
        let path = CString::new(self.events.as_os_str().as_bytes())?;
        // SAFETY: the fixture export copies this valid C string synchronously.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(*const c_char)> =
                library.lib.get(b"fixture_set_event_path")?;
            configure(path.as_ptr());
        }
        Ok(library)
    }

    pub fn quiet_events(&self, library: &NativeLibrary, quiet: bool) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32)> =
                library.lib.get(b"fixture_quiet_events")?;
            configure(i32::from(quiet));
        }
        Ok(())
    }

    /// Opt-in current-device checking; a rejected free leaves its allocation live.
    pub fn strict_device_free(&self, library: &NativeLibrary, enabled: bool) -> Result<()> {
        // SAFETY: the private fixture export updates only its device-free controls.
        unsafe { library.lib.get::<unsafe extern "C" fn(i32)>(b"fixture_strict_device_free")?(i32::from(enabled)); }
        Ok(())
    }

    /// Fault-injection knob: force exact 2 MiB-multiple allocations to return a non-64 KiB-aligned
    /// pointer (`ptr % 65_536 == 256`) so zero-pad fail-closed checks can be tested deterministically.
    pub fn force_unaligned_2m(&self, library: &NativeLibrary, enabled: bool) -> Result<()> {
        // SAFETY: the private fixture export toggles one static fault-injection flag.
        unsafe { library.lib.get::<unsafe extern "C" fn(i32)>(b"fixture_force_unaligned_2m")?(i32::from(enabled)); }
        Ok(())
    }

    /// The fake media tower: every free fails, or scratch allocation fails after weights.
    pub fn media_configure(&self, library: &NativeLibrary, free_fails: bool, fail_after_weights: bool) -> Result<()> {
        // SAFETY: the private fixture export updates only its media controls.
        unsafe { library.lib.get::<unsafe extern "C" fn(i32, i32)>(b"fixture_media_configure")?(
            i32::from(free_fails), i32::from(fail_after_weights)); }
        Ok(())
    }

    /// Number of rejected frees and the last (owning device, current device).
    pub fn device_free_mismatch(&self, library: &NativeLibrary) -> Result<(usize, i32, i32)> {
        let (mut owner, mut current) = (-1, -1);
        // SAFETY: the private export writes two live i32 slots synchronously.
        let count = unsafe {
            library.lib.get::<unsafe extern "C" fn(*mut i32, *mut i32) -> usize>(b"fixture_device_free_mismatch")?(
                &mut owner, &mut current)
        };
        Ok((count, owner, current))
    }

    pub fn block_first_stream(&self, library: &NativeLibrary, block: bool) -> Result<()> {
        // SAFETY: the CPU fixture owns this mutex-protected injection control.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32)> =
                library.lib.get(b"fixture_block_first_stream")?;
            configure(i32::from(block));
        }
        Ok(())
    }

    /// Hold back all CUDA events recorded on streams belonging to `device` until released.
    /// Unrecorded events stay ready (matching real CUDA), so omitting `cuda_event_record` is caught.
    pub fn hold_device_events(&self, library: &NativeLibrary, device: i32, hold: bool) -> Result<()> {
        // SAFETY: the CPU fixture owns this mutex-protected per-device event hold control.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32, i32)> =
                library.lib.get(b"fixture_hold_device_events")?;
            configure(device, i32::from(hold));
        }
        Ok(())
    }

    /// Returns `(currently_waiting, total_waits)` of `cuda_event_synchronize` calls blocked on held
    /// events belonging to `device`.
    pub fn held_event_sync_stats(&self, library: &NativeLibrary, device: i32) -> Result<(usize, usize)> {
        let (mut waiting, mut total) = (0usize, 0usize);
        // SAFETY: the CPU fixture writes two live stack outputs under its mutex.
        unsafe {
            let query: Symbol<unsafe extern "C" fn(i32, *mut usize, *mut usize)> =
                library.lib.get(b"fixture_held_event_sync_stats")?;
            query(device, &mut waiting, &mut total);
        }
        Ok((waiting, total))
    }

    pub fn resident(&self) -> Result<bool> {
        Ok(fs::read_to_string("/proc/self/maps")?
            .lines()
            .any(|line| line.ends_with(self.module.to_str().unwrap())))
    }

    pub fn native_initializations(&self, library: &NativeLibrary) -> Result<i32> {
        // SAFETY: the CPU-only fixture returns its own initialization counter.
        Ok(unsafe { library.lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_native_initializations")?() })
    }

    pub fn events(&self) -> Result<String> {
        Ok(fs::read_to_string(&self.events)?)
    }

    /// Reserve untouched virtual device extents per owner and skip copies/zeroes.
    /// Only allocation/receipt tests may enable this; launching math is unsupported.
    pub fn extent_only(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this export belongs to the private CPU fixture and has no arguments.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_extent_only")?(); }
        Ok(())
    }

    /// Model device-resident descriptors without changing fixture allocation/free behavior.
    pub fn configure_device_flags(&self, library: &NativeLibrary, flags: u64) -> Result<()> {
        // SAFETY: this private CPU fixture export accepts the descriptor flag bits.
        unsafe { library.lib.get::<unsafe extern "C" fn(u64)>(b"fixture_configure_device_flags")?(flags); }
        Ok(())
    }

    /// Allow pair construction while preserving real byte copies; peer launches still fail.
    pub fn peer_abort_initialization(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this private fixture export only enables the no-argument initializer.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_peer_abort_initialization")?(); }
        Ok(())
    }

    /// Opt-in CPU peer ordering/fault model; default binding-only stubs stay closed.
    pub fn peer_ordering_model(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: private fixture hook enables only its host-memory queue model.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_peer_model")?(); }
        Ok(())
    }

    /// CPU values for a split vocabulary head's winners, their join and its row copies, queued with the peer
    /// operations of [`Self::peer_ordering_model`].
    pub fn split_head_model(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: private fixture hook enables only its host-memory queue model.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_split_head_model")?(); }
        Ok(())
    }

    /// Lets `stream` run as far as it can before any other stream takes a step ([`Self::peer_ordering_model`]).
    pub fn peer_runs_ahead(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        // SAFETY: private fixture hook; it only orders the host-memory queue model.
        unsafe { library.lib.get::<unsafe extern "C" fn(*mut std::ffi::c_void)>(b"fixture_peer_model_first")?(stream); }
        Ok(())
    }

    /// Clears the list of peer operations, which a long test would fill. All of them must have run.
    pub fn forget_peer_operations(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: private fixture hook; it only clears the host-memory queue model.
        let status = unsafe { library.lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_peer_model_forget")?() };
        anyhow::ensure!(status == 0, "a peer operation has not run yet");
        Ok(())
    }

    /// Execute peer push/signal/wait and cross-device copies immediately on host memory
    /// (for end-to-end TP2 CPU numerical tests).
    pub fn peer_immediate(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: private fixture hook enables only its host-memory immediate peer mode.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_peer_immediate")?(); }
        Ok(())
    }

    /// Model the device's abortable-wait timeout in this DSO's private record:
    /// a blocked abortable wait at a drain times out as the device's would.
    pub fn peer_wait_timeouts(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: private fixture hook arms only its own host-memory record.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_peer_model_timeouts")?(); }
        Ok(())
    }

    pub fn peer_stream_fault(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        // SAFETY: this private fixture hook records an opaque stream identity;
        // passing null clears the fault after the cancellation assertion.
        unsafe { library.lib.get::<unsafe extern "C" fn(*mut std::ffi::c_void)>(b"fixture_peer_model_fault")?(stream); }
        Ok(())
    }

    pub fn mapped_bytes(&self, library: &NativeLibrary) -> Result<usize> {
        // SAFETY: this private fixture export reads its allocation counter.
        Ok(unsafe { library.lib.get::<unsafe extern "C" fn() -> usize>(b"fixture_mapped_bytes")?() })
    }

    pub fn module_path(&self) -> &std::path::Path { &self.module }

    /// Report a measured device identity: SM count, compute capability and driver text.
    pub fn configure_device_identity(&self, library: &NativeLibrary, sms: i32, major: i32, minor: i32,
        driver: &str) -> Result<()> {
        let driver = CString::new(driver)?;
        // SAFETY: this private fixture export copies the bounded driver text synchronously.
        unsafe {
            library.lib.get::<unsafe extern "C" fn(i32, i32, i32, *const c_char)>(
                b"fixture_configure_device_identity")?(sms, major, minor, driver.as_ptr());
        }
        Ok(())
    }

    fn kernels_lib(&self, library: &NativeLibrary) -> Result<std::sync::Arc<crate::shared::programs::ProgramLibrary>> {
        let kernels = library.open_and_pin_kernel_library(&self.kernels_module)?;
        type GetDeviceFn = unsafe extern "C" fn(*mut i32) -> i32;
        type EmitEventFn = unsafe extern "C" fn(c_char);
        type IsExtentOnlyFn = unsafe extern "C" fn() -> i32;
        type DeviceExtentFn = unsafe extern "C" fn(*const c_void, *mut usize) -> i32;
        type BindFn = unsafe extern "C" fn(GetDeviceFn, EmitEventFn, IsExtentOnlyFn, DeviceExtentFn);
        // SAFETY: both libraries are private CPU fixtures with matching C signatures;
        // `library` pins `kernels` and drops `kernels` before `library.lib`.
        unsafe {
            let get_device = *library.lib.get::<GetDeviceFn>(b"cuteafd_cuda_get_device")?;
            let emit_event = *library.lib.get::<EmitEventFn>(b"fixture_emit_event")?;
            let is_extent_only = *library.lib.get::<IsExtentOnlyFn>(b"fixture_is_extent_only")?;
            let device_extent = *library.lib.get::<DeviceExtentFn>(b"fixture_device_extent")?;
            let bind = *kernels.raw_library().get::<BindFn>(b"fixture_kernels_bind")?;
            bind(get_device, emit_event, is_extent_only, device_extent);
        }
        Ok(kernels)
    }

    /// Register program ABI metadata; launches fail unless a reply behavior is registered.
    pub fn register_programs(&self, library: &NativeLibrary, entries: &[serde_json::Value]) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        for (index, entry) in entries.iter().enumerate() {
            let name = CString::new(entry["name"].as_str().context("fixture program name missing")?)?;
            let pointers = u32::try_from(entry["pointers"].as_array().context("fixture pointers missing")?.len())?;
            let kinds = entry["scalars"].as_array().context("fixture scalars missing")?.iter().map(|scalar| {
                match scalar["type"].as_str() {
                    Some("int32") => Ok(b'i'), Some("int64") => Ok(b'l'), Some("float32") => Ok(b'f'),
                    _ => anyhow::bail!("fixture program scalar type missing"),
                }
            }).collect::<Result<Vec<_>>>()?;
            // SAFETY: fixture copies the bounded name/scalar metadata before returning.
            let status = unsafe {
                kernels.raw_library().get::<unsafe extern "C" fn(u32, *const c_char, u32, *const u8, u32) -> i32>(
                    b"fixture_register_program")?(u32::try_from(index)?, name.as_ptr(), pointers,
                        kinds.as_ptr(), u32::try_from(kinds.len())?)
            };
            anyhow::ensure!(status == 0, "fixture rejected installed program {index}");
        }
        Ok(())
    }

    /// From here on, keep the index of every program the library loads.
    pub fn record_program_loads(&self, library: &NativeLibrary) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: the export only resets fixture-owned state.
        unsafe { kernels.raw_library().get::<unsafe extern "C" fn()>(b"fixture_record_program_loads")?() };
        Ok(())
    }

    /// Names of the registered `entries` loaded since [`Self::record_program_loads`].
    pub fn loaded_programs(&self, library: &NativeLibrary, entries: &[serde_json::Value])
        -> Result<std::collections::BTreeSet<String>> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: the export bounds-checks its index and reads fixture-owned state.
        let loaded = unsafe { kernels.raw_library().get::<unsafe extern "C" fn(u32) -> i32>(b"fixture_program_loaded")? };
        entries.iter().enumerate().filter_map(|(index, entry)| {
            let index = match u32::try_from(index) { Ok(index) => index, Err(error) => return Some(Err(error.into())) };
            (unsafe { loaded(index) } != 0).then(|| Ok(entry["name"].as_str().context("fixture program name missing")?.to_owned()))
        }).collect()
    }

    /// Inject a CUDA load failure status (`status != 0`) for the registered program named `name`
    /// (on `device` when `Some(d)`, or on every device when `None`; pass `status = 0` to clear).
    pub fn fail_program_load(&self, library: &NativeLibrary, entries: &[serde_json::Value],
        name: &str, device: Option<i32>, status: i32) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        let index = entries.iter().position(|entry| entry["name"].as_str() == Some(name))
            .with_context(|| format!("fixture program {name} not registered"))?;
        // SAFETY: the export bounds-checks `index` and updates fixture-owned fault state.
        let rc = unsafe {
            kernels.raw_library().get::<unsafe extern "C" fn(u32, i32, i32) -> i32>(
                b"fixture_fail_program_load")?(u32::try_from(index)?, device.unwrap_or(-1), status)
        };
        anyhow::ensure!(rc == 0, "fixture rejected load fault for {name}");
        Ok(())
    }

    /// Attach an explicit readiness check and dispatch marker to a registered reply program.
    pub fn register_reply(&self, library: &NativeLibrary, index: u32, ready: u32, event: u8) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: the fixture validates the index and copies these scalar values.
        let status = unsafe {
            kernels.raw_library().get::<unsafe extern "C" fn(u32, u32, c_char) -> i32>(
                b"fixture_register_reply")?(index, ready, event as c_char)
        };
        anyhow::ensure!(status == 0, "fixture rejected reply program {index}");
        Ok(())
    }

    /// Opt into recording `+` and succeeding from `cuteafd_cuda_residual_add_f32_async` for
    /// dispatch-ordering tests (default remains fail-closed).
    pub fn enable_f32_add_event(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this CPU-only fixture export toggles one static flag.
        unsafe {
            library.lib.get::<unsafe extern "C" fn()>(b"fixture_enable_f32_add_event")?();
        }
        Ok(())
    }

    /// Make launches of registered program `index` write `floats` ones through its pointer
    /// `pointer` and do nothing else (works on extent-only fixtures). A launch whose pointer is not in a live device
    /// allocation with room for them fails.
    pub fn fill_on_launch(&self, library: &NativeLibrary, index: usize, pointer: usize, floats: usize) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: the fixture validates the index and copies these scalar values.
        let status = unsafe {
            kernels.raw_library().get::<unsafe extern "C" fn(u32, u32, u32) -> i32>(b"fixture_fill_on_launch")?(
                u32::try_from(index)?, u32::try_from(pointer)?, u32::try_from(floats)?)
        };
        anyhow::ensure!(status == 0, "fixture rejected output fill of program {index}");
        Ok(())
    }

    /// Make the next launch of registered program `index` also write `data` through its pointer `pointer`: the result
    /// a card would leave there. Like [`Self::fill_on_launch`], the launch fails where the data does not fit.
    pub fn write_on_launch(&self, library: &NativeLibrary, index: usize, pointer: usize, data: &'static [u8]) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: the fixture validates the index, keeps the address of data that is never freed, and checks the
        // destination of the launch before it copies.
        let status = unsafe {
            kernels.raw_library().get::<unsafe extern "C" fn(u32, u32, *const c_void, usize) -> i32>(b"fixture_write_on_launch")?(
                u32::try_from(index)?, u32::try_from(pointer)?, data.as_ptr().cast(), data.len())
        };
        anyhow::ensure!(status == 0, "fixture rejected the output of program {index}");
        Ok(())
    }

    /// Start (or reset) capturing program launch arguments (pointers and scalars) on the fixture.
    pub fn record_program_launches(&self, library: &NativeLibrary) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: fixture-only export resets a static launch ring.
        unsafe { kernels.raw_library().get::<unsafe extern "C" fn()>(b"fixture_record_program_launches")?(); }
        Ok(())
    }

    /// The bytes allocated on `device` and not freed yet.
    pub fn device_bytes(&self, library: &NativeLibrary, device: i32) -> Result<usize> {
        // SAFETY: this export of the CPU-only fixture sums its own allocation records.
        Ok(unsafe { library.lib.get::<unsafe extern "C" fn(i32) -> usize>(b"fixture_device_bytes")?(device) })
    }

    /// The device whose live allocation holds `ptr`, and the bytes from `ptr` to that allocation's end.
    pub fn device_extent(&self, library: &NativeLibrary, ptr: usize) -> Result<Option<(i32, usize)>> {
        let mut bytes = 0;
        // SAFETY: the export compares the address with its own allocation records and never reads it.
        let device = unsafe { library.lib.get::<unsafe extern "C" fn(*const c_void, *mut usize) -> i32>(b"fixture_device_extent")?(
            ptr as *const c_void, &mut bytes) };
        Ok((device >= 0).then_some((device, bytes)))
    }

    /// From here on every recorded launch is also the event `k`, a graph capture is `[` and `]` around what it records,
    /// and a graph launch is `!`.
    pub fn trace_program_launches(&self, library: &NativeLibrary) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: this private fixture export only sets a flag.
        unsafe { kernels.raw_library().get::<unsafe extern "C" fn()>(b"fixture_trace_program_launches")?(); }
        // SAFETY: as above.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_trace_graphs")?(); }
        Ok(())
    }

    /// Adds `event` to [`Self::events`] when called.
    pub fn event_emitter(library: &NativeLibrary) -> Result<unsafe extern "C" fn(c_char)> {
        // SAFETY: the fixture's export has this signature.
        Ok(unsafe { *library.lib.get::<unsafe extern "C" fn(c_char)>(b"fixture_emit_event")? })
    }

    /// Every peer operation queued so far, in order: one for each `p`, `w` and `c` of [`Self::events`].
    pub fn peer_operations(&self, library: &NativeLibrary) -> Result<Vec<PeerOperation>> {
        type Fetch = unsafe extern "C" fn(usize, *mut *mut c_void, *mut *const c_void, *mut *const c_void, *mut usize, *mut *const c_void) -> i32;
        // SAFETY: the fixture's export has this signature and writes the five outputs when it returns 0.
        let fetch = unsafe { library.lib.get::<Fetch>(b"fixture_peer_operation")? };
        let mut operations = Vec::new();
        loop {
            let (mut stream, mut dst, mut src, mut bytes, mut flag) = (std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), 0, std::ptr::null());
            if unsafe { fetch(operations.len(), &mut stream, &mut dst, &mut src, &mut bytes, &mut flag) } != 0 { return Ok(operations); }
            operations.push(PeerOperation { stream: stream as usize, dst: dst as usize, src: src as usize, bytes, flag: flag as usize });
        }
    }

    /// Every CUDA event record (`R`) and stream-wait-event (`W`) queued so far, in order.
    pub fn stream_events(&self, library: &NativeLibrary) -> Result<Vec<StreamEventOp>> {
        type Fetch = unsafe extern "C" fn(usize, *mut *mut c_void, *mut *mut c_void, *mut i32) -> i32;
        // SAFETY: the fixture's export has this signature and writes the three outputs when it returns 0.
        let fetch = unsafe { library.lib.get::<Fetch>(b"fixture_stream_event")? };
        let mut ops = Vec::new();
        loop {
            let (mut stream, mut event, mut is_wait) = (std::ptr::null_mut(), std::ptr::null_mut(), 0);
            if unsafe { fetch(ops.len(), &mut stream, &mut event, &mut is_wait) } != 0 { return Ok(ops); }
            ops.push(StreamEventOp { stream: stream as usize, event: event as usize, is_wait: is_wait != 0 });
        }
    }

    /// Every peer-model `cuda_stream_synchronize` stream handle so far, in order: one for each `s` of [`Self::events`].
    pub fn peer_syncs(&self, library: &NativeLibrary) -> Result<Vec<usize>> {
        type Fetch = unsafe extern "C" fn(usize, *mut *mut c_void) -> i32;
        // SAFETY: the fixture's export has this signature and writes one stream handle when it returns 0.
        let fetch = unsafe { library.lib.get::<Fetch>(b"fixture_peer_sync")? };
        let mut streams = Vec::new();
        loop {
            let mut stream = std::ptr::null_mut();
            if unsafe { fetch(streams.len(), &mut stream) } != 0 { return Ok(streams); }
            streams.push(stream as usize);
        }
    }

    /// Every freed device buffer base pointer so far, in order: one for each `d` of [`Self::events`].
    pub fn device_frees(&self, library: &NativeLibrary) -> Result<Vec<usize>> {
        type Fetch = unsafe extern "C" fn(usize, *mut *const c_void) -> i32;
        // SAFETY: the fixture's export has this signature and writes one freed pointer when it returns 0.
        let fetch = unsafe { library.lib.get::<Fetch>(b"fixture_device_free")? };
        let mut ptrs = Vec::new();
        loop {
            let mut ptr = std::ptr::null();
            if unsafe { fetch(ptrs.len(), &mut ptr) } != 0 { return Ok(ptrs); }
            ptrs.push(ptr as usize);
        }
    }

    /// Every `cuteafd_router_select_softmax` call recorded in [`Self::peer_ordering_model`], in order.
    pub fn router_select_ops(&self, library: &NativeLibrary) -> Result<Vec<RouterSelectOp>> {
        type Fetch = unsafe extern "C" fn(
            usize, *mut i32, *mut *mut c_void, *mut *const c_void, *mut *mut c_void,
            *mut *mut c_void, *mut i32, *mut i32, *mut i32,
        ) -> i32;
        // SAFETY: the fixture's export has this signature and writes the eight outputs when it returns 0.
        let fetch = unsafe { library.lib.get::<Fetch>(b"fixture_router_select_op")? };
        let mut ops = Vec::new();
        loop {
            let (mut device, mut stream) = (0i32, std::ptr::null_mut());
            let (mut logits, mut ids, mut routing) = (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut());
            let (mut rows, mut experts, mut topk) = (0i32, 0i32, 0i32);
            if unsafe {
                fetch(ops.len(), &mut device, &mut stream, &mut logits, &mut ids, &mut routing,
                    &mut rows, &mut experts, &mut topk)
            } != 0 {
                return Ok(ops);
            }
            ops.push(RouterSelectOp {
                device,
                stream: stream as usize,
                logits: logits as usize,
                ids: ids as usize,
                routing: routing as usize,
                rows,
                experts,
                topk,
            });
        }
    }

    /// The graph behind every `!` of [`Self::events`], counted in capture order from 1.
    pub fn graph_launches(&self, library: &NativeLibrary) -> Result<Vec<i32>> {
        // SAFETY: the fixture's export has this signature.
        let fetch = unsafe { library.lib.get::<unsafe extern "C" fn(usize) -> i32>(b"fixture_graph_launch")? };
        Ok((0..).map(|at| unsafe { fetch(at) }).take_while(|&graph| graph > 0).collect())
    }

    /// Let every registered program launch (computing nothing), without a registered reply.
    pub fn accept_program_launches(&self, library: &NativeLibrary) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: this private fixture export only sets a flag.
        unsafe { kernels.raw_library().get::<unsafe extern "C" fn()>(b"fixture_accept_program_launches")?(); }
        Ok(())
    }

    /// FP8 linear layers succeed without computing anything, for tests of what surrounds them.
    pub fn accept_fp8_linear(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this private fixture export only sets a flag.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_accept_fp8_linear")?(); }
        Ok(())
    }

    /// The kernels of a whole V4.1 target pass succeed without computing anything, for tests of what surrounds them.
    pub fn accept_v41_target(&self, library: &NativeLibrary) -> Result<()> {
        self.accept_fp8_linear(library)?;
        // SAFETY: this private fixture export only sets a flag.
        unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_accept_v41_target")?(); }
        Ok(())
    }

    /// Execute `draft_bf16_k{k}_n{n}` launches as real CPU BF16 GEMMs over host memory.
    pub fn execute_bf16_linear(&self, library: &NativeLibrary) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: this private fixture export only sets a flag.
        unsafe { kernels.raw_library().get::<unsafe extern "C" fn()>(b"fixture_execute_bf16_linear")?(); }
        Ok(())
    }

    /// Return all captured program launches since the last [`Self::record_program_launches`].
    pub fn program_launches(&self, library: &NativeLibrary) -> Result<Vec<RecordedProgramLaunch>> {
        let kernels = self.kernels_lib(library)?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RawRecord {
            index: u32,
            nptrs: u32,
            nscalars: u32,
            device: i32,
            ptrs: [u64; 24],
            scalars: [u64; 8],
        }
        // SAFETY: fixture-only exports copy bounded launch records into `RawRecord`.
        let count = unsafe { kernels.raw_library().get::<unsafe extern "C" fn() -> u32>(b"fixture_program_launch_count")?() };
        let fetch: Symbol<unsafe extern "C" fn(u32, *mut RawRecord) -> i32> =
            unsafe { kernels.raw_library().get(b"fixture_program_launch_record")? };
        let mut out = Vec::with_capacity(count as usize);
        for at in 0..count {
            let mut raw = RawRecord { index: 0, nptrs: 0, nscalars: 0, device: 0, ptrs: [0; 24], scalars: [0; 8] };
            let rc = unsafe { fetch(at, &mut raw) };
            anyhow::ensure!(rc == 0, "fixture rejected launch record query at {at}");
            out.push(RecordedProgramLaunch {
                index: raw.index,
                device: raw.device,
                ptrs: raw.ptrs[..raw.nptrs as usize].iter().map(|&p| p as usize).collect(),
                scalars: raw.scalars[..raw.nscalars as usize].to_vec(),
            });
        }
        Ok(out)
    }

    /// The EXL3 launches that the fixture `module` took since the last call, in order. An error if it took more than it can record.
    pub fn take_exl3_launches(module: &NativeLibrary) -> Result<Vec<RecordedExl3Launch>> {
        #[repr(C)]
        struct Raw { kind: u32, rows: u32, nptrs: u32, stream: u64, ptrs: [u64; 64] }
        let mut out = Vec::new();
        // SAFETY: both exports belong to the fixture; the first copies one record of this layout.
        unsafe {
            let fetch = module.lib.get::<unsafe extern "C" fn(u32, *mut Raw) -> i32>(b"fixture_exl3_launch")?;
            let mut raw = Raw { kind: 0, rows: 0, nptrs: 0, stream: 0, ptrs: [0; 64] };
            let end = loop {
                let status = fetch(out.len() as u32, &mut raw);
                if status != 0 { break status; }
                out.push(RecordedExl3Launch { kind: raw.kind as u8 as char, rows: raw.rows as usize, stream: raw.stream as usize,
                    ptrs: raw.ptrs[..raw.nptrs as usize].iter().map(|&ptr| ptr as usize).collect() });
            };
            module.lib.get::<unsafe extern "C" fn()>(b"fixture_forget_exl3_launches")?();
            anyhow::ensure!(end == 1, "more than {} launches: some were not recorded", out.len());
        }
        Ok(out)
    }

    pub fn configure_exl3(&self, library: &NativeLibrary, words: &[u32; 16]) -> Result<()> {
        // SAFETY: CPU fixture copies this complete fixed-size ABI record synchronously.
        unsafe { library.lib.get::<unsafe extern "C" fn(*const u32)>(b"fixture_configure_exl3")?(words.as_ptr()); }
        Ok(())
    }

    /// Admit a BF16 projection in the allocation-only catalog; launches still fail.
    pub fn draft_projection(&self, library: &NativeLibrary, index: u32, k: u32, n: u32) -> Result<()> {
        let kernels = self.kernels_lib(library)?;
        // SAFETY: the private fixture validates the index and copies only scalar metadata.
        let status = unsafe {
            kernels.raw_library().get::<unsafe extern "C" fn(u32, u32, u32) -> i32>(b"fixture_draft_projection")?(index, k, n)
        };
        anyhow::ensure!(status == 0, "fixture draft projection {index} rejected");
        Ok(())
    }

    /// CPU byte-roundtrip mode; ordinary lifetime fixtures retain deferred uploads.
    pub fn immediate_copies(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this export belongs only to the CPU fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn()> =
                library.lib.get(b"fixture_configure_immediate_copies")?;
            configure();
        }
        Ok(())
    }

    /// Record ready checks only for tests asserting host-wait placement.
    pub fn trace_stream_queries(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: this export toggles recording in the CPU-only fixture above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn()> = library.lib.get(b"fixture_trace_stream_queries")?;
            configure();
        }
        Ok(())
    }

    /// Queue copies and deterministic route-dependent fake expert reads, rather
    /// than executing either at submission. Only explicit advance/drain runs work.
    pub fn queued_experts(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: these exports belong only to the CPU fixture built above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn()> = library.lib.get(b"fixture_configure_queued_experts")?;
            configure();
        }
        Ok(())
    }

    pub fn advance_queued_experts(&self, library: &NativeLibrary, operations: usize) -> Result<()> {
        // SAFETY: the fixture executes at most this many previously queued operations.
        unsafe {
            let advance: Symbol<unsafe extern "C" fn(usize)> = library.lib.get(b"fixture_advance_queued_experts")?;
            advance(operations);
        }
        Ok(())
    }

    pub fn memory_queries(&self, library: &NativeLibrary) -> Result<usize> {
        // SAFETY: this export reads a counter from this CPU-only fixture DSO.
        unsafe {
            let queries: Symbol<unsafe extern "C" fn() -> usize> = library.lib.get(b"fixture_memory_queries")?;
            Ok(queries())
        }
    }

    pub fn configure_memory(&self, library: &NativeLibrary, device: i32, total: usize) -> Result<()> {
        self.configure_memory_usage(library, device, total, 0)
    }

    pub fn configure_memory_usage(&self, library: &NativeLibrary, device: i32, total: usize, used: usize) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32, usize, usize, usize)> =
                library.lib.get(b"fixture_configure_memory")?;
            configure(device, total, used, 0);
        }
        Ok(())
    }

    /// Enable CPU SEND posting and fail the indicated one-based calls (zero disables a fault).
    pub fn configure_qp_faults(&self, library: &NativeLibrary, send: u32, stop: u32) -> Result<()> {
        // SAFETY: the CPU-only fixture export takes two scalar call indices.
        unsafe { library.lib.get::<unsafe extern "C" fn(u32, u32)>(b"fixture_configure_qp_faults")?(send, stop); }
        Ok(())
    }

    pub fn configure_endpoint_failures(&self, library: &NativeLibrary, view: i32, destroy: i32) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32, i32)> =
                library.lib.get(b"fixture_configure_endpoint_failures")?;
            configure(view, destroy);
        }
        Ok(())
    }

    pub fn configure_capture(&self, library: &NativeLibrary, status: i32) -> Result<()> {
        // SAFETY: the CPU-only fixture export only updates its local injected status.
        unsafe { library.lib.get::<unsafe extern "C" fn(i32)>(b"fixture_configure_capture")?(status); }
        Ok(())
    }

    /// V4.1 operations that ran, not those only recorded.
    pub fn ran_operations(&self, library: &NativeLibrary) -> Result<i32> {
        // SAFETY: the CPU-only fixture export only reads its local count.
        Ok(unsafe { library.lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_ran_operations")?() })
    }

    /// Node count each successful topology capture reports (default 1).
    pub fn configure_capture_nodes(&self, library: &NativeLibrary, nodes: usize) -> Result<()> {
        // SAFETY: the CPU-only fixture export only updates its local reported count.
        unsafe { library.lib.get::<unsafe extern "C" fn(usize)>(b"fixture_configure_capture_nodes")?(nodes); }
        Ok(())
    }

    pub fn configure_pack(&self, library: &NativeLibrary, pack: i32, drain: i32) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32, i32)> =
                library.lib.get(b"fixture_configure_pack")?;
            configure(pack, drain);
        }
        Ok(())
    }

    pub fn stage(&self, library: &NativeLibrary) -> Result<()> {
        library
            .sync_h2d_staging
            .lock()
            .unwrap()
            .ensure(library, 64)?;
        Ok(())
    }

    pub fn reserve_ordered_upload(&self, library: &NativeLibrary, dst: CuteafdDeviceBuffer,
        stream: usize) -> Result<()> {
        // SAFETY: the CPU fixture owns this destination and accepts a synthetic
        // stream; reservation records no pending copy or consumer.
        unsafe { library.reserve_h2d_ordered(dst, stream as *mut c_void) }
    }

    pub fn finish_ordered_uploads(&self, library: &NativeLibrary) -> Result<()> {
        library.release_ordered_h2d_staging()
    }

    pub fn configure_drain_after(&self, library: &NativeLibrary, completed: i32) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32)> =
                library.lib.get(b"fixture_configure_drain_after")?;
            configure(completed);
        }
        Ok(())
    }

    /// Fail one synchronous upload after the given number of successful calls.
    pub fn fail_h2d_after(&self, library: &NativeLibrary, successful: i32) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe { library.lib.get::<unsafe extern "C" fn(i32)>(b"fixture_fail_h2d_after")?(successful); }
        Ok(())
    }

    pub fn configure_carveout(&self, library: &NativeLibrary, alloc_status: i32,
        free_fail_once: i32, bad_tail: bool) -> Result<()> {
        // SAFETY: this private CPU fixture export updates its carveout fault toggles.
        unsafe {
            library.lib.get::<unsafe extern "C" fn(i32, i32, i32)>(b"fixture_configure_carveout")?(
                alloc_status, free_fail_once, i32::from(bad_tail));
        }
        Ok(())
    }

    pub fn configure_free_hooks(
        &self,
        library: &NativeLibrary,
        fail_device_once: i32,
        fail_host_once: i32,
        hook: Option<unsafe extern "C" fn(usize, *mut c_void)>,
        ctx: *mut c_void,
    ) -> Result<()> {
        // SAFETY: private CPU fixture test export storing optional free-failure and
        // post-release callback hooks for deterministic address-recycling race tests.
        unsafe {
            library.lib.get::<unsafe extern "C" fn(
                i32,
                i32,
                Option<unsafe extern "C" fn(usize, *mut c_void)>,
                *mut c_void,
            )>(b"fixture_configure_free_hooks")?(fail_device_once, fail_host_once, hook, ctx);
        }
        Ok(())
    }

    /// `(last_range, last_carveout, last_tail, last_freed_range, live_count)` observed by the fake DSO.
    pub fn carveout_stats(&self, library: &NativeLibrary) -> Result<(usize, usize, usize, usize, usize)> {
        let (mut last_range, mut last_carveout, mut last_tail, mut last_freed, mut live) = (0, 0, 0, 0, 0);
        // SAFETY: all five outputs point to live locals for the synchronous query.
        unsafe {
            library.lib.get::<unsafe extern "C" fn(*mut usize, *mut usize, *mut usize, *mut usize, *mut usize)>(
                b"fixture_carveout_stats")?(
                &mut last_range, &mut last_carveout, &mut last_tail, &mut last_freed, &mut live);
        }
        Ok((last_range, last_carveout, last_tail, last_freed, live))
    }

    pub fn configure_bind_after(&self, library: &NativeLibrary, completed: i32) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32)> =
                library.lib.get(b"fixture_configure_bind_after")?;
            configure(completed);
        }
        Ok(())
    }

    /// Status of the binds that [`Self::configure_bind_after`] refuses.
    pub fn configure_bind_status(&self, library: &NativeLibrary, status: i32) -> Result<()> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        unsafe { library.lib.get::<unsafe extern "C" fn(i32)>(b"fixture_configure_bind_status")?(status); }
        Ok(())
    }

    pub fn bind_calls(&self, library: &NativeLibrary) -> Result<i32> {
        // SAFETY: this export belongs to the CPU-only fixture loaded above.
        Ok(unsafe { library.lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_bind_calls")?() })
    }

    pub fn drain(&self, library: &NativeLibrary) -> Result<()> {
        // SAFETY: the fixture's stream synchronizer accepts a null stream and
        // performs no CUDA work. Only use with this fixture's NativeLibrary.
        unsafe { library.cuda_stream_synchronize(std::ptr::null_mut()) }
    }

    pub fn configure_gpu_landing_probe(&self, library: &NativeLibrary, cuda_device: i32,
        probe: Option<&CuteafdRdmaGpuLandingProbe>, return_status: CuteafdStatus) -> Result<()> {
        let ptr = probe.map_or(std::ptr::null(), |p| p as *const CuteafdRdmaGpuLandingProbe);
        // SAFETY: this CPU-only fixture export copies the probe struct synchronously.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32, *const CuteafdRdmaGpuLandingProbe, i32)> =
                library.lib.get(b"fixture_configure_gpu_landing_probe")?;
            configure(cuda_device, ptr, return_status);
        }
        Ok(())
    }

    pub fn gpu_landing_probe_calls(&self, library: &NativeLibrary) -> Result<usize> {
        // SAFETY: this CPU-only fixture export returns its own call counter.
        Ok(unsafe { library.lib.get::<unsafe extern "C" fn() -> usize>(b"fixture_gpu_landing_probe_calls")?() })
    }

    pub fn gpu_landing_probe_layout(&self, library: &NativeLibrary) -> Result<(usize, [usize; 14])> {
        let mut size = 0usize;
        let mut offsets = [0usize; 14];
        // SAFETY: both output pointers are valid writable buffers for the synchronous call.
        unsafe {
            let query: Symbol<unsafe extern "C" fn(*mut usize, *mut usize)> =
                library.lib.get(b"fixture_gpu_landing_probe_layout")?;
            query(&mut size, offsets.as_mut_ptr());
        }
        Ok((size, offsets))
    }

    pub fn extract_pci_root_bus(&self, library: &NativeLibrary, sysfs_realpath: &str) -> Result<String> {
        let path = CString::new(sysfs_realpath)?;
        let mut out = [0 as c_char; 64];
        // SAFETY: `path` is NUL-terminated and `out` is writable for `out.len()` bytes.
        unsafe {
            let call: Symbol<unsafe extern "C" fn(*const c_char, *mut c_char, usize)> =
                library.lib.get(b"fixture_extract_pci_root_bus")?;
            call(path.as_ptr(), out.as_mut_ptr(), out.len());
        }
        Ok(c_char_array_to_string(&out))
    }

    pub fn normalize_pci_bus_id(&self, library: &NativeLibrary, raw_bdf: &str) -> Result<String> {
        let bdf = CString::new(raw_bdf)?;
        let mut out = [0 as c_char; 64];
        // SAFETY: `bdf` is NUL-terminated and `out` is writable for `out.len()` bytes.
        unsafe {
            let call: Symbol<unsafe extern "C" fn(*const c_char, *mut c_char, usize)> =
                library.lib.get(b"fixture_normalize_pci_bus_id")?;
            call(bdf.as_ptr(), out.as_mut_ptr(), out.len());
        }
        Ok(c_char_array_to_string(&out))
    }

    pub fn resolve_rdma_gpu_root_topology(&self, library: &NativeLibrary, sysfs_root: &std::path::Path,
        rdma_device: &str, gpu_pci_bus_id: &str) -> Result<(bool, String, String)> {
        let root = CString::new(sysfs_root.as_os_str().as_bytes())?;
        let rdma = CString::new(rdma_device)?;
        let gpu = CString::new(gpu_pci_bus_id)?;
        let mut rdma_bus = [0 as c_char; 32];
        let mut gpu_bus = [0 as c_char; 32];
        // SAFETY: all input strings are NUL-terminated and both output buffers are writable.
        let same = unsafe {
            let call: Symbol<unsafe extern "C" fn(
                *const c_char, *const c_char, *const c_char, *mut c_char, usize, *mut c_char, usize,
            ) -> i32> = library.lib.get(b"fixture_resolve_rdma_gpu_root_topology")?;
            call(root.as_ptr(), rdma.as_ptr(), gpu.as_ptr(),
                rdma_bus.as_mut_ptr(), rdma_bus.len(), gpu_bus.as_mut_ptr(), gpu_bus.len())
        };
        Ok((same != 0, c_char_array_to_string(&rdma_bus), c_char_array_to_string(&gpu_bus)))
    }
}

#[cfg(test)]
mod device_free_tests {
    use super::*;

    /// Recording changes only what `loaded_programs` returns: the fixture's SM count (its one
    /// `cuteafd_sm_count`, in `native_library_lifetime.c`) and the load results stay the same.
    #[test]
    fn recording_is_off_until_a_test_turns_it_on() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let entries = [serde_json::json!({"name": "first", "pointers": [], "scalars": []}),
            serde_json::json!({"name": "second", "pointers": [], "scalars": []})];
        // Native fixture no longer exports legacy inline program symbols.
        for legacy in [
            "cuteafd_dsv4_program_count",
            "cuteafd_dsv4_program_info",
            "cuteafd_dsv4_program_load",
            "cuteafd_dsv4_program_launch",
        ] {
            assert!(unsafe { library.lib.get::<unsafe extern "C" fn()>(legacy.as_bytes()) }.is_err(), "{legacy}");
        }
        let kernels = fixture.kernels_lib(&library)?;
        // SAFETY: the companion kernel fixture's loader only checks the index.
        let load = unsafe { *kernels.raw_library().get::<unsafe extern "C" fn(u32) -> i32>(b"cuteafd_kernels_program_load")? };
        assert_eq!(unsafe { load(0) }, 1, "no program is registered");
        fixture.register_programs(&library, &entries)?;
        assert_eq!(library.sm_count()?, 1);
        assert_eq!([0, 1, 2].map(|index| unsafe { load(index) }), [0, 0, 1]);
        assert!(fixture.loaded_programs(&library, &entries)?.is_empty(), "recorded a load with recording off");
        // Optional entry points this fixture has never had.
        for name in [
            "cuteafd_compact_bf16_routes_async", "cuteafd_compact_tokens_bf16_async",
            "cuteafd_finish_local_bf16_routes_async", "cuteafd_fp8moe_arithmetic_route",
            "cuteafd_fp8moe_set_options", "cuteafd_fp8moe_weight_read_group",
            "cuteafd_reduce_tp2_bf16_routes_async",
            "cuteafd_reduce_tp2_compact_bf16_async", "cuteafd_sum_rtx_tp2_routes_async",
            "cuteafd_sum_tp2_routes_async", "cuteafd_v41_sparse_attention_batch",
            "cuteafd_v41_sparse_attention_batch_aot", "cuteafd_v41_sparse_attention_batch_validate",
            "cuteafd_v41_sparse_attention_bounded", "cuteafd_v41_sparse_attention_heads32_batch_aot",
            "cuteafd_vocabulary_head_launch_tensor_invariant",
            "cuteafd_l2_prefetch",
        ] {
            assert!(unsafe { library.lib.get::<unsafe extern "C" fn()>(name.as_bytes()) }.is_err(), "{name}");
        }
        fixture.record_program_loads(&library)?;
        assert_eq!(library.sm_count()?, 1);
        assert_eq!([1, 2].map(|index| unsafe { load(index) }), [0, 1]);
        assert_eq!(fixture.loaded_programs(&library, &entries)?, std::collections::BTreeSet::from(["second".to_owned()]));
        // Another library is its own copy: turning one on leaves it off there.
        let (other, entries) = (Fixture::build_for_tests()?, &entries);
        let second = other.load()?;
        other.register_programs(&second, entries)?;
        let second_kernels = other.kernels_lib(&second)?;
        // SAFETY: as above.
        let load = unsafe { *second_kernels.raw_library().get::<unsafe extern "C" fn(u32) -> i32>(b"cuteafd_kernels_program_load")? };
        assert_eq!(unsafe { load(0) }, 0);
        assert!(other.loaded_programs(&second, entries)?.is_empty());
        Ok(())
    }

    #[test]
    fn build_in_accepts_canonical_builds_root_and_rejects_outside_or_parent_escapes() -> Result<()> {
        let builds = cuteafd_core::paths::builds_root().context("CuteAFD builds root unavailable")?;
        cuteafd_core::paths::assert_safe_build_filesystem(&builds).map_err(anyhow::Error::msg)?;
        fs::create_dir_all(&builds)?;
        let temp = tempfile::Builder::new().prefix("fixture-root-check-").tempdir_in(&builds)?;
        let fixture = Fixture::build_in(temp.path())?;
        assert!(fixture.module_path().is_file());

        // Symlinked build-root aliases whose canonical ancestor is inside the approved root pass.
        let alias_holder = tempfile::tempdir_in("/tmp")?;
        let symlink = alias_holder.path().join("builds-alias");
        std::os::unix::fs::symlink(temp.path(), &symlink)?;
        let aliased = Fixture::build_in(&symlink.join("nested-via-symlink"))?;
        assert!(aliased.module_path().is_file());

        let outside = tempfile::tempdir_in("/tmp")?;
        let error = Fixture::build_in(outside.path()).err().context("outside /tmp must be refused")?;
        assert!(error.to_string().contains("fixture directory must be under"), "{error:#}");

        // A symlink inside the approved root that escapes outside must still be refused.
        let escape_link = temp.path().join("escape-link");
        std::os::unix::fs::symlink(outside.path(), &escape_link)?;
        let error = Fixture::build_in(&escape_link.join("nested")).err().context("escaping symlink must be refused")?;
        assert!(error.to_string().contains("fixture directory must be under"), "{error:#}");

        let escape = builds.join("../escape-fixture");
        let error = Fixture::build_in(&escape).err().context("parent dir traversal must be refused")?;
        assert!(error.to_string().contains("without '..'"), "{error:#}");

        // Prohibited /mnt/scratch must be refused by the filesystem guard specifically,
        // before any containment check or directory creation.
        let scratch = std::path::Path::new("/mnt/scratch/fixture-must-fail");
        let error = Fixture::build_in(scratch).err().context("/mnt/scratch must be refused")?;
        assert!(
            error.to_string().contains("unsafe fixture build filesystem")
                && error.to_string().contains("/mnt/scratch"),
            "{error:#}"
        );
        Ok(())
    }

    #[test]
    fn concurrent_fixtures_copy_one_built_module_with_private_state() -> Result<()> {
        use std::os::unix::fs::MetadataExt;
        let fixtures = std::thread::scope(|scope| {
            let handles = (0..16).map(|_| scope.spawn(Fixture::build_for_tests))
                .collect::<Vec<_>>();
            handles.into_iter().map(|handle| handle.join().unwrap()).collect::<Result<Vec<_>>>()
        })?;
        let mut inodes = std::collections::HashSet::new();
        let libraries = fixtures.iter().map(Fixture::load).collect::<Result<Vec<_>>>()?;
        for (index, (fixture, library)) in fixtures.iter().zip(&libraries).enumerate() {
            assert_eq!(fs::read(fixture.module_path())?, MODULE);
            assert!(inodes.insert(fs::metadata(fixture.module_path())?.ino()));
            fixture.configure_memory(library, 0, 4096 + index)?;
        }
        for (index, library) in libraries.iter().enumerate() {
            assert_eq!(library.physical_memory_query()?.sample(0)?, (4096 + index, 4096 + index));
        }
        Ok(())
    }

    #[test]
    fn upload_event_capacity_refuses_overflow_and_reuses_retired_slot() -> Result<()> {
        const CAPACITY: usize = 16384;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut events = (0..CAPACITY).map(|_| library.cuda_event_create_ordering())
            .collect::<Result<Vec<_>>>()?;
        assert!(library.cuda_event_create_ordering().is_err(), "event capacity must fail closed");
        let retired = events.swap_remove(CAPACITY / 2);
        // SAFETY: this private CPU fixture owns the live event; no work was recorded.
        unsafe { library.cuda_event_destroy(retired)?; }
        events.push(library.cuda_event_create_ordering()?);
        assert!(library.cuda_event_create_ordering().is_err(), "reuse must not grow the event table");
        fixture.drain(&library)?;
        for event in events {
            // SAFETY: each live fixture-owned event appears once and has no queued work.
            unsafe { library.cuda_event_destroy(event)?; }
        }
        let event = library.cuda_event_create_ordering()?;
        // SAFETY: the fresh fixture-owned event remains live and unrecorded.
        unsafe { library.cuda_event_destroy(event)?; }
        Ok(())
    }

    #[test]
    fn fold_binding_stubs_always_fail_without_writing_outputs() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let a = [1.0f32];
        let b = [2.0f32];
        let mut output = [37.0f32];
        // SAFETY: private fixture exports use the exact production ABI; all
        // supplied pointers address live typed arrays for the requested count.
        unsafe {
            let add = library.lib.get::<unsafe extern "C" fn(*const f32, *const f32, *mut f32, usize, *mut c_void) -> i32>(b"cuteafd_cuda_residual_add_f32_async")?;
            assert_ne!(add(a.as_ptr(), b.as_ptr(), output.as_mut_ptr(), 1, std::ptr::null_mut()), 0);
        }
        assert_eq!(output, [37.0]);
        Ok(())
    }

    #[test]
    fn zero_flag_device_allocations_free_exact_heap_mapped_and_reused_accounting() -> Result<()> {
        for mode in 0..3 {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 4096)?;
            fixture.configure_device_flags(&library, 0)?;
            if mode == 1 { fixture.extent_only(&library)?; }
            // SAFETY: private fixture exports, with exact native signatures.
            let (allocate, free) = unsafe {
                if mode == 2 { library.lib.get::<unsafe extern "C" fn()>(b"fixture_reuse_device_storage")?(); }
                (*library.lib.get::<unsafe extern "C" fn(usize, *mut CuteafdDeviceBuffer, u32, *const c_char) -> i32>(b"cuteafd_alloc_device_buffer")?,
                 *library.lib.get::<unsafe extern "C" fn(*mut CuteafdDeviceBuffer) -> i32>(b"cuteafd_free_device_buffer")?)
            };
            let mut buffer = CuteafdDeviceBuffer::default();
            // SAFETY: writes one fresh fixture-owned allocation descriptor.
            assert_eq!(unsafe { allocate(256, &mut buffer, crate::memory_ledger::MemoryKind::Workspace.as_raw(), c"test/flags-zero".as_ptr()) }, 0);
            assert_eq!(buffer.flags, 0);
            assert_eq!(library.physical_memory_query()?.sample(0)?, (3840, 4096));
            assert_eq!(fixture.mapped_bytes(&library)?, if mode == 1 { 256 } else { 0 });
            // Changing flags after allocation cannot change its real backing kind.
            fixture.configure_device_flags(&library, 1)?;
            // SAFETY: frees the exact still-live fixture allocation on its device.
            assert_eq!(unsafe { free(&mut buffer) }, 0);
            assert_eq!(fixture.mapped_bytes(&library)?, 0);
            assert_eq!(library.physical_memory_query()?.sample(0)?, (4096, 4096));
            assert!(buffer.ptr.is_null());
        }
        Ok(())
    }

    /// Host RAM backing the mappings that overlap `ranges` (smaps `Rss`, which never
    /// counts the kernel's shared zero page that reads of untouched memory map).
    fn backed_bytes(ranges: &[(usize, usize)]) -> Result<usize> {
        let mut total = 0;
        let mut overlaps = false;
        for line in fs::read_to_string("/proc/self/smaps")?.lines() {
            let head = line.split_whitespace().next().unwrap_or("");
            let span = head.split_once('-').and_then(|(start, end)|
                Some((usize::from_str_radix(start, 16).ok()?, usize::from_str_radix(end, 16).ok()?)));
            if let Some((start, end)) = span {
                overlaps = ranges.iter().any(|&(at, bytes)| start < at + bytes && at < end);
            } else if let (true, Some(kib)) = (overlaps, line.strip_prefix("Rss:")) {
                total += kib.trim().trim_end_matches("kB").trim().parse::<usize>()? << 10;
            }
        }
        Ok(total)
    }

    /// Dry runs allocate, upload, copy and zero whole device footprints on this
    /// fixture; one Ergo dry-run rank once held ~28 GiB, and four OOM-killed the
    /// gate host. Fake device memory costs host RAM only where a test writes
    /// non-zero bytes, and those bytes still round-trip exactly.
    #[test]
    fn untouched_fake_device_memory_costs_no_host_ram() -> Result<()> {
        const BYTES: usize = 128 << 20;
        const WRITTEN: usize = 1 << 20;
        const SLACK: usize = 16 << 20;
        let all_zero = |slice: &[u8]| -> bool {
            // SAFETY: u128 has no invalid bit patterns; prefix/middle/suffix cover the entire slice.
            let (prefix, words, suffix) = unsafe { slice.align_to::<u128>() };
            prefix.iter().all(|&b| b == 0)
                && words.iter().all(|&w| w == 0)
                && suffix.iter().all(|&b| b == 0)
        };
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 4 * BYTES)?;
        fixture.immediate_copies(&library)?;
        // Private DSO calls, not the process-global allocation ledger.
        // SAFETY: exports of this fixture with their exact native signatures.
        let (allocate, free, upload) = unsafe {
            (*library.lib.get::<unsafe extern "C" fn(usize, *mut CuteafdDeviceBuffer, u32, *const c_char) -> i32>(b"cuteafd_alloc_device_buffer")?,
             *library.lib.get::<unsafe extern "C" fn(*mut CuteafdDeviceBuffer) -> i32>(b"cuteafd_free_device_buffer")?,
             *library.lib.get::<unsafe extern "C" fn(CuteafdDeviceBuffer, *const c_void, usize) -> i32>(b"cuteafd_copy_h2d")?)
        };
        /// Frees its live fixture allocation on drop, so a failed step never
        /// leaves a large mapping in the process running the remaining tests.
        struct Allocation(CuteafdDeviceBuffer, unsafe extern "C" fn(*mut CuteafdDeviceBuffer) -> i32);
        impl Drop for Allocation {
            fn drop(&mut self) {
                // SAFETY: frees this exact still-live fixture allocation; declared
                // after the library, so the DSO is still loaded. No assert: a
                // second panic while unwinding would abort the test process.
                let status = unsafe { (self.1)(&mut self.0) };
                if status != 0 && !std::thread::panicking() {
                    panic!("fixture free of a live allocation failed: {status}");
                }
            }
        }
        let allocation = |owner: &std::ffi::CStr| -> Result<Allocation> {
            let mut buffer = CuteafdDeviceBuffer::default();
            // SAFETY: writes one fresh fixture-owned allocation descriptor.
            let status = unsafe { allocate(BYTES, &mut buffer, crate::memory_ledger::MemoryKind::Workspace.as_raw(), owner.as_ptr()) };
            anyhow::ensure!(status == 0, "fixture allocation {owner:?} failed");
            Ok(Allocation(buffer, free))
        };
        let (a_owner, b_owner) = (allocation(c"test/lazy-a")?, allocation(c"test/lazy-b")?);
        let (a, b) = (a_owner.0, b_owner.0);
        let ranges = [(a.ptr as usize, BYTES), (b.ptr as usize, BYTES)];
        let zeros = vec![0u8; BYTES];
        // SAFETY: `zeros` holds BYTES readable bytes for this synchronous upload.
        assert_eq!(unsafe { upload(a, zeros.as_ptr().cast(), BYTES) }, 0);
        library.copy_d2d(b, a, BYTES)?;
        library.cuda_zero_bytes(a, BYTES)?;
        let mut read = vec![0u8; BYTES];
        library.copy_d2h_quiescent(&mut read, b)?;
        assert!(all_zero(&read));
        let untouched = backed_bytes(&ranges)?;
        assert!(untouched < SLACK, "256 MiB of zeroed fake device memory holds {untouched} bytes of host RAM");

        let offset = BYTES / 2 + 123;
        let pattern = (0..WRITTEN).map(|index| (index * 7 + 1) as u8).collect::<Vec<_>>();
        let view = |buffer: CuteafdDeviceBuffer| CuteafdDeviceBuffer {
            // SAFETY: offset + WRITTEN stays inside the BYTES-long allocation.
            ptr: unsafe { buffer.ptr.cast::<u8>().add(offset).cast() }, bytes: WRITTEN, ..buffer };
        // SAFETY: `pattern` holds WRITTEN readable bytes.
        assert_eq!(unsafe { upload(view(a), pattern.as_ptr().cast(), WRITTEN) }, 0);
        library.copy_d2d(view(b), view(a), WRITTEN)?;
        let mut back = vec![0u8; WRITTEN];
        library.copy_d2h_quiescent(&mut back, view(b))?;
        assert_eq!(back, pattern);
        library.copy_d2h_quiescent(&mut back, CuteafdDeviceBuffer { bytes: WRITTEN, ..b })?;
        assert!(all_zero(&back), "bytes outside the written range stay zero");
        let written = backed_bytes(&ranges)?;
        assert!(written >= untouched + 2 * WRITTEN && written < SLACK + 4 * WRITTEN,
            "written fake device memory holds {written} bytes of host RAM (untouched {untouched})");
        library.cuda_zero_bytes(view(b), WRITTEN)?;
        library.copy_d2h_quiescent(&mut back, view(b))?;
        assert!(all_zero(&back), "zeroing a written range clears it");
        drop((a_owner, b_owner));
        Ok(())
    }

    /// The size of the destination is known only at the launch: too little room fails it and writes nothing.
    #[test]
    fn planned_outputs_never_leave_their_allocation() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 20)?;
        fixture.register_programs(&library, &[serde_json::json!({"name": "writer", "pointers": ["out"], "scalars": []})])?;
        fixture.accept_program_launches(&library)?;
        let kernels = fixture.kernels_lib(&library)?;
        // SAFETY: private fixture exports, with exact native signatures. Every launch gets one pointer, and the
        // buffer stays allocated until the last launch.
        unsafe {
            let allocate = library.lib.get::<unsafe extern "C" fn(usize, *mut CuteafdDeviceBuffer, u32, *const c_char) -> i32>(b"cuteafd_alloc_device_buffer")?;
            let free = library.lib.get::<unsafe extern "C" fn(*mut CuteafdDeviceBuffer) -> i32>(b"cuteafd_free_device_buffer")?;
            let launch = kernels.raw_library().get::<unsafe extern "C" fn(u32, *const *mut c_void, *const u64, *mut c_void) -> i32>(
                b"cuteafd_kernels_program_launch")?;
            let mut buffer: CuteafdDeviceBuffer = std::mem::zeroed();
            assert_eq!(allocate(64, &mut buffer, 1, c"test".as_ptr()), 0);
            let run = |offset: usize| launch(0, &buffer.ptr.wrapping_byte_add(offset), &0, std::ptr::null_mut());
            let bytes = || std::slice::from_raw_parts(buffer.ptr.cast::<u8>(), 64).to_vec();
            buffer.ptr.cast::<u8>().write_bytes(7, 64);
            for (data, offset) in [(&[1u8; 65][..], 0), (&[1; 33], 32), (&[1; 1], 64)] {
                fixture.write_on_launch(&library, 0, 0, Box::leak(data.into()))?;
                assert_ne!(run(offset), 0, "{} bytes at {offset}", data.len());
                assert_eq!(bytes(), [7; 64]);
            }
            fixture.write_on_launch(&library, 0, 0, &[1; 32])?;
            assert_eq!(run(32), 0);
            assert_eq!(bytes(), [[7; 32], [1; 32]].concat());
            fixture.fill_on_launch(&library, 0, 0, 9)?;
            assert_ne!(run(32), 0);
            assert_eq!(bytes(), [[7; 32], [1; 32]].concat());
            fixture.fill_on_launch(&library, 0, 0, 8)?;
            assert_eq!(run(32), 0);
            assert_eq!(bytes()[32..], 1f32.to_le_bytes().repeat(8));
            assert_eq!(free(&mut buffer), 0);
        }
        Ok(())
    }

    #[test]
    fn physical_query_restores_device_and_outlives_library() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 4096)?;
        fixture.configure_memory(&library, 1, 8192)?;
        library.cuda_set_device(0)?;
        let query = library.physical_memory_query()?;
        assert_eq!(query.sample(1)?, (8192, 8192));
        assert_eq!(library.cuda_get_device()?, 0);
        fixture.configure_memory(&library, 1, 0)?;
        assert!(query.sample(1).is_err());
        assert_eq!(library.cuda_get_device()?, 0);
        fixture.configure_memory(&library, 1, 8192)?;
        fixture.configure_bind_after(&library, 1)?;
        assert!(query.sample(1).is_err(), "failed device restoration cannot report success");
        fixture.configure_bind_after(&library, -1)?;
        library.cuda_set_device(0)?;
        drop(library);
        assert_eq!(query.sample(0)?, (4096, 4096));
        Ok(())
    }

    #[test]
    fn strict_device_free_records_mismatch_and_preserves_the_live_owner() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // Use private DSO calls, not the process-global allocation ledger.
        // SAFETY: both exports belong to this fixture and the buffer lives until its matching free.
        let (allocate, free) = unsafe {
            (*library.lib.get::<unsafe extern "C" fn(usize, *mut CuteafdDeviceBuffer, u32, *const c_char) -> i32>(b"cuteafd_alloc_device_buffer")?,
             *library.lib.get::<unsafe extern "C" fn(*mut CuteafdDeviceBuffer) -> i32>(b"cuteafd_free_device_buffer")?)
        };
        for strict in [false, true] {
            fixture.strict_device_free(&library, strict)?;
            library.cuda_set_device(1)?;
            let mut buffer = CuteafdDeviceBuffer::default();
            // SAFETY: this CPU fixture writes a fresh host-backed device buffer.
            assert_eq!(unsafe { allocate(256, &mut buffer, crate::memory_ledger::MemoryKind::Workspace.as_raw(), c"test/fixture".as_ptr()) }, 0);
            let pointer = buffer.ptr;
            library.cuda_set_device(0)?;
            // SAFETY: the fixture either frees its own buffer or rejects without modifying it.
            let status = unsafe { free(&mut buffer) };
            if strict {
                assert_ne!(status, 0, "wrong-device free must fail");
                assert_eq!(fixture.device_free_mismatch(&library)?, (1, 1, 0));
                assert_eq!(buffer.ptr, pointer, "failed free must leave its owner live");
                library.cuda_set_device(1)?;
                // SAFETY: the rejected free retained this live allocation; the owning device is current.
                assert_eq!(unsafe { free(&mut buffer) }, 0);
            } else {
                assert_eq!(status, 0, "legacy tests keep permissive frees");
                assert_eq!(fixture.device_free_mismatch(&library)?, (0, -1, -1));
            }
            assert!(buffer.ptr.is_null());
        }
        Ok(())
    }
}
