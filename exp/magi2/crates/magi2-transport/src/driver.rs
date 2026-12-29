//! The sole Rust boundary for the private CUDA driver DSO and owned buffers.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{memory_ledger::Tag, CuteafdDeviceBuffer as Buffer, NativeLibrary as Native};
use libloading::Library;
use magi2_core::{required_scratch_bytes, MagiMoeV1Descriptor as Descriptor};
use sha2::{Digest, Sha256};
use std::{
    ffi::{c_char, c_void, CString},
    fs,
    path::{Path, PathBuf},
};

type Ptr = *mut c_void;
type Open = unsafe extern "C" fn(*const c_char, i32, *mut Ptr) -> i32;
type Close = unsafe extern "C" fn(Ptr) -> i32;
type Bytes = unsafe extern "C" fn(u32, u32) -> usize;
type Launch = unsafe extern "C" fn(Ptr, Ptr, *const Wave, usize, usize, Ptr, usize, u64) -> i32;
type Trailer = unsafe extern "C" fn(Ptr, Ptr, usize, u64, u32, usize) -> i32;

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct Span {
    input: u64,
    output: u64,
    rows: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Default)]
struct Wave {
    spans: [Span; 2],
    weights: [[u64; 6]; 16],
    heads: u32,
    rows: u32,
}

const _: () = assert!(std::mem::size_of::<Wave>() == 824);

pub(crate) struct Allocation<'a>(pub &'a Native, pub Buffer);
impl<'a> Allocation<'a> {
    pub fn new(lib: &'a Native, bytes: usize, tag: Tag) -> Result<Self> {
        let buf = Self(lib, lib.alloc_device_buffer(bytes, tag)?);
        ensure!(
            !buf.1.ptr.is_null() && buf.1.flags == 0 && buf.1.bytes >= bytes,
            "MagiMoeV1 needs a device allocation"
        );
        Ok(buf)
    }
    pub fn view(&self, offset: usize, bytes: usize) -> Result<Buffer> {
        ensure!(
            bytes > 0 && offset.checked_add(bytes).is_some_and(|n| n <= self.1.bytes),
            "arena view out of bounds"
        );
        Ok(Buffer {
            ptr: self.1.ptr.wrapping_byte_add(offset),
            bytes,
            ..self.1
        })
    }
}
impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if self.0.free_device_buffer(&mut self.1).is_err() {
            std::process::abort();
        }
    }
}

fn artifact(dir: &Path, v: &serde_json::Value) -> Result<PathBuf> {
    let p = dir
        .join(v["file"].as_str().context("program missing")?)
        .canonicalize()?;
    ensure!(p.parent() == Some(dir), "program outside private root");
    let digest = format!("{:x}", Sha256::digest(fs::read(&p)?));
    ensure!(
        Some(digest.as_str()) == v["sha256"].as_str(),
        "program digest mismatch"
    );
    Ok(p)
}

fn check(rc: i32) -> Result<()> {
    ensure!(rc == 0, "MagiMoeV1 driver error {rc}");
    Ok(())
}

pub struct Driver<'a> {
    pub(crate) lib: &'a Native,
    _driver: Library,
    module: Ptr,
    pub(crate) stream: Ptr,
    close: Close,
    launch: Launch,
    trailer: Trailer,
    scratch: Option<Allocation<'a>>,
    status: Allocation<'a>,
    pub(crate) capacity: u32,
    heads: u8,
}
impl<'a> Driver<'a> {
    /// # Safety
    /// The directory is a trusted AOT export. Keep the calling CUDA device current.
    pub unsafe fn open(
        lib: &'a Native,
        directory: &Path,
        capacity: u32,
        heads: u8,
    ) -> Result<Self> {
        ensure!(capacity != 0 && heads != 0, "empty compute admission");
        // SAFETY: caller provides a trusted export and owns the CUDA context.
        unsafe { Self::load(lib, directory, capacity, heads) }
    }

    /// # Safety
    /// Same trust and CUDA device requirements as open. For an RTX with
    /// no local routed heads this omits the MoE scratch allocation entirely.
    pub unsafe fn open_link(lib: &'a Native, directory: &Path) -> Result<Self> {
        // SAFETY: caller meets the same trusted AOT and device requirements.
        unsafe { Self::load(lib, directory, 0, 0) }
    }

    unsafe fn load(lib: &'a Native, directory: &Path, capacity: u32, heads: u8) -> Result<Self> {
        let info = lib.cuda_device_info(lib.cuda_get_device()?)?;
        let sm = info.compute_capability_major * 10 + info.compute_capability_minor;
        let dir = directory.canonicalize()?;
        let programs: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("MAGI2_PROGRAMS.json"))?)?;
        let data = &programs["MagiMoeV1"];
        ensure!(data["abi"] == 1, "wrong MagiMoeV1 ABI");
        let driver = artifact(&dir, &data["drivers"][std::env::consts::ARCH])?;
        let cubin = artifact(&dir, &data["cubins"][sm.to_string()])?;
        let path = CString::new(cubin.as_os_str().as_encoded_bytes())?;
        // SAFETY: trusted pinned artifacts. These signatures match native/moe/driver.cc.
        let dso = unsafe { Library::new(driver)? };
        let (open, close, bytes, launch, trailer) = unsafe {
            (
                *dso.get::<Open>(b"m2_open")?,
                *dso.get::<Close>(b"m2_close")?,
                *dso.get::<Bytes>(b"m2_bytes")?,
                *dso.get::<Launch>(b"m2_launch")?,
                *dso.get::<Trailer>(b"m2_trailer")?,
            )
        };
        let scratch = if heads == 0 {
            None
        } else {
            let admitted = usize::try_from(required_scratch_bytes(capacity, heads)?)?;
            // SAFETY: pure size query, no pointers.
            let actual = unsafe { bytes(heads.into(), capacity) };
            ensure!(
                actual > 0 && actual <= admitted,
                "invalid scratch geometry {actual}/{admitted}"
            );
            Some(Allocation::new(
                lib,
                admitted,
                Tag::workspace("magi2/moe-scratch"),
            )?)
        };
        let status = Allocation::new(lib, 32, Tag::workspace("magi2/moe-status"))?;
        let stream = lib.cuda_stream_create_named("magi2/moe")?;
        let mut module = std::ptr::null_mut();
        // SAFETY: module is written only on successful load and the returned handle pins its DSO.
        if let Err(e) = check(unsafe { open(path.as_ptr(), sm, &mut module) }) {
            // SAFETY: no launch issued.
            unsafe { lib.cuda_stream_destroy(stream)? };
            return Err(e);
        }
        Ok(Self {
            lib,
            _driver: dso,
            module,
            stream,
            close,
            launch,
            trailer,
            scratch,
            status,
            capacity,
            heads,
        })
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        // SAFETY: stream and context are owned by this session.
        if unsafe { self.lib.cuda_stream_synchronize(self.stream) }.is_err() {
            // A ring or weight owner must never be dropped with a possible live CUDA reader.
            std::process::abort();
        }
        Ok(())
    }
    fn status(&self, output: &mut [u8]) -> Result<()> {
        // SAFETY: synchronous ordered copy from this driver's private status allocation.
        let view = self.status.view(0, output.len())?;
        let result = unsafe { self.lib.copy_d2h(output, view, self.stream) };
        if result.is_err() {
            self.synchronize()?;
        }
        result
    }
    pub(crate) fn mark(&self, ptr: usize, seq: u64, mode: u32) -> Result<()> {
        // SAFETY: caller holds an exclusive slot credit for this trailer.
        check(unsafe {
            (self.trailer)(
                self.module,
                self.stream,
                ptr,
                seq,
                mode,
                self.status.1.ptr as usize,
            )
        })?;
        if mode == 2 {
            let mut bad = [0; 4];
            self.status(&mut bad)?;
            ensure!(bad == [0; 4], "invalid M2AF trailer");
        } else {
            self.synchronize()?;
        }
        Ok(())
    }

    /// # Safety
    /// All descriptor spans must identify exclusive, live device ranges on this device.
    /// The registered arenas remain immutable until this call and any failed launch drain.
    pub unsafe fn execute(&mut self, mut desc: Descriptor, mask: u16, seq: u64) -> Result<u32> {
        ensure!(
            desc.active_head_count == self.heads,
            "head geometry changed"
        );
        let scratch = self.scratch.as_ref().context("transport-only driver")?;
        desc.scratch_ptr = scratch.1.ptr as u64;
        desc.scratch_bytes = scratch.1.bytes as u64;
        desc.status_ptr = self.status.1.ptr as u64;
        desc.admitted_row_capacity = self.capacity;
        desc.validate(Some(mask))?;
        let mut wave = Wave {
            heads: self.heads.into(),
            ..Default::default()
        };
        for i in 0..desc.span_count as usize {
            let s = desc.spans[i];
            wave.spans[i] = Span {
                input: s.input_ptr,
                output: s.output_ptr,
                rows: s.live_rows,
                reserved: 0,
            };
            wave.rows += s.live_rows;
        }
        for i in 0..self.heads as usize {
            let h = desc.heads[i];
            wave.weights[i] = [
                h.w_gate_up_qweight_ptr,
                h.w_gate_up_scales_ptr,
                h.w_down_qweight_ptr,
                h.w_down_scales_ptr,
                h.router_weight_ptr,
                h.router_bias_ptr,
            ];
        }
        // SAFETY: validated geometry and ranges. CUDA copies the by-value launch view.
        let result = check(unsafe {
            (self.launch)(
                self.module,
                self.stream,
                &wave,
                desc.scratch_ptr as usize,
                desc.scratch_bytes as usize,
                std::ptr::null_mut(),
                desc.status_ptr as usize,
                seq,
            )
        });
        if result.is_err() {
            self.synchronize()?;
        }
        result?;
        let mut status = [0; 32];
        self.status(&mut status)?;
        let fault = u32::from_le_bytes(status[..4].try_into()?);
        ensure!(
            fault == 0 && u64::from_le_bytes(status[16..24].try_into()?) == seq,
            "MagiMoeV1 device status {fault}, expected seq {seq}"
        );
        Ok(u32::from_le_bytes(status[12..16].try_into()?))
    }
}

impl Drop for Driver<'_> {
    fn drop(&mut self) {
        // SAFETY: no caller can issue new launches. Never free memory with outstanding work.
        if self.synchronize().is_err()
            || unsafe { self.lib.cuda_stream_destroy(self.stream) }.is_err()
            || unsafe { (self.close)(self.module) } != 0
        {
            std::process::abort();
        }
    }
}
