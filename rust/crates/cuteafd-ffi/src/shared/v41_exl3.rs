//! Owned mixed EXL3 AOT module. Captured graphs and borrowed device buffers must
//! be released/drained before dropping this owner on its original CUDA thread.

use super::sealed_library::{ModuleLibrary, SealedLibrary};
use anyhow::{ensure, Context, Result};
use libloading::Library;
use std::{ffi::c_void, marker::PhantomData, path::Path, ptr::NonNull, rc::Rc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V41Exl3Info {
    pub version: u32,
    /// Bytes per output element: BF16 (2) or FP32 (4).
    pub output_element_bytes: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub capacity: usize,
    pub topk: usize,
    pub tier_count: usize,
    pub bits: [u32; 4],
    pub core_pointers: usize,
    pub core_scalars: usize,
    /// Both zero for a core that finalizes the top-k sum itself (SM121 FITQ WS
    /// A16, `fitq_ws_a16_fused_sum`): its module has no `cuteafd_exl3_sum`.
    pub sum_pointers: usize,
    pub sum_scalars: usize,
    /// A FITQ 2.0 slot-class binary (`native_info_version` 4, #1053): no concrete tiers
    /// (`tier_count` 0), its class menu and tile order instead.
    pub slots: Option<V41Exl3SlotInfo>,
}

/// Bridge info words 6 and 11..15 of a FITQ 2.0 slot-class binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V41Exl3SlotInfo {
    /// ABI slots bound per layer (word 6, always 4).
    pub slot_count: usize,
    /// Width class: 1 = L, 2 = M, 3 = H, 4 = X (word 11).
    pub class_id: u32,
    /// One bit per FITQ 2.0 code in ladder order (word 12).
    pub menu_mask: u32,
    /// 0 = input-major, 1 = N64-major (word 13).
    pub tile_order: u32,
    /// The slot ABI version (word 14).
    pub abi_version: u32,
}

/// `native_info_version` of a FITQ 2.0 slot-class binary.
pub const SLOT_NATIVE_INFO_VERSION: u32 = 4;
/// Codes a slot menu has bits for (word 12).
pub const SLOT_MENU_CODES: usize = 15;

/// Whether a binary's class (word 11) can have this code menu (word 12): only class X, the last one, decodes fq5p5.
/// The loader's class tables are tested against this rule, and the engine compares the exact menu with the manifest.
pub const fn slot_class_fits_menu(class_id: u32, menu_mask: u32) -> bool {
    const X: u32 = 4;
    const FQ5P5: u32 = 1 << 13;
    class_id >= 1 && class_id <= X && menu_mask != 0 && menu_mask >> SLOT_MENU_CODES == 0
        && (class_id == X) == (menu_mask & FQ5P5 != 0)
}

/// Ordered FITQ 2.0 decoder pairs recorded by the native exporter.
pub const FITQ_ROUTED_PAIRS: &[[usize; 2]] = &[
    [2020, 2030], [2020, 10325], [10325, 2030], [2030, 10235], [2030, 4],
    [10325, 10235], [10235, 4], [10235, 10345], [4, 10345], [4, 1035], [10345, 1035], [4, 1046],
];

/// MUL1 K2.5/K3 and FITQ are the only pairs with keys outside K2..K6.
fn code_key_tiers() -> impl Iterator<Item = [u32; 2]> {
    std::iter::once([25, 3]).chain(FITQ_ROUTED_PAIRS.iter().map(|pair| pair.map(|key| key as u32)))
}

/// Rank shard widths an EXL3 export may carry for `geometry`: whole H128
/// rotation blocks of the intermediate split over the published rank counts,
/// the first ranks owning any extra block. V4.1 (2304) includes a clean TP6
/// split of three H128 blocks per rank (384 rows), alongside TP3's six blocks.
pub fn exl3_shard_widths(geometry: cuteafd_core::ExpertGeometry) -> Vec<u32> {
    let blocks = geometry.intermediate / 128;
    let mut widths: Vec<u32> = (1..=cuteafd_core::MAX_SPARK_WORLD as u32)
        .filter(|&world| geometry.intermediate % 128 == 0 && blocks >= world)
        .flat_map(|world| [blocks / world, blocks.div_ceil(world)])
        .map(|count| count * 128)
        .collect();
    widths.sort_unstable();
    widths.dedup();
    widths
}

impl V41Exl3Info {
    /// A core that finalizes the exact top-k sum itself ships no sum object.
    pub fn fused_sum(&self) -> bool {
        self.sum_pointers == 0 && self.sum_scalars == 0
    }

    #[cfg(test)]
    fn from_words(words: [u32; 16]) -> Result<Self> {
        Self::from_words_for_geometry(words, cuteafd_core::expert_geometry())
    }

    fn from_words_for_geometry(words: [u32; 16], geometry: cuteafd_core::ExpertGeometry) -> Result<Self> {
        if words[0] == SLOT_NATIVE_INFO_VERSION {
            return Self::slot_words(words, geometry);
        }
        ensure!(
            (words[0] == 2 || (words[0] == 3 && words[6] == 2))
                && matches!(words[15], 2 | 4)
                && words[1] == geometry.hidden
                && exl3_shard_widths(geometry).contains(&words[2])
                && words[3] <= 1024
                && words[3] >= words[5]
                && words[4] > 0
                && (1..=16).contains(&words[5])
                && words[6] == 2,
            "invalid EXL3 native geometry: {words:?}"
        );
        let tier_count = words[6] as usize;
        let bits: [u32; 4] = words[11..15].try_into().unwrap();
        ensure!(
            (bits[..tier_count].iter().all(|bit| (2..=6).contains(bit)) || code_key_tiers().any(|pair| bits[..tier_count] == pair))
                && bits[tier_count..].iter().all(|bit| *bit == 0)
                && bits[..tier_count]
                    .iter()
                    .enumerate()
                    .all(|(i, bit)| !bits[..i].contains(bit)),
            "invalid EXL3 native tier bits"
        );
        // A fused-sum core has no sum entry: both sum counts are zero together.
        ensure!(
            words[7..9].iter().all(|count| *count > 0 && *count <= 64)
                && (words[9..11] == [0, 0] || words[9..11].iter().all(|count| *count > 0 && *count <= 64)),
            "invalid EXL3 pointer/scalar ABI"
        );
        Ok(Self {
            version: words[0],
            output_element_bytes: words[15] as usize,
            hidden: words[1] as usize,
            intermediate: words[2] as usize,
            experts: words[3] as usize,
            capacity: words[4] as usize,
            topk: words[5] as usize,
            tier_count,
            bits,
            core_pointers: words[7] as usize,
            core_scalars: words[8] as usize,
            sum_pointers: words[9] as usize,
            sum_scalars: words[10] as usize,
            slots: None,
        })
    }

    /// Version 4: a slot-class binary with its four slots, class, menu bitmask and tile order.
    fn slot_words(words: [u32; 16], geometry: cuteafd_core::ExpertGeometry) -> Result<Self> {
        ensure!(
            matches!(words[15], 2 | 4)
                && words[1] == geometry.hidden
                && exl3_shard_widths(geometry).contains(&words[2])
                && words[3] <= 1024
                && words[3] >= words[5]
                && words[4] > 0
                && (1..=16).contains(&words[5]),
            "invalid EXL3 slot native geometry: {words:?}"
        );
        ensure!(
            words[6] == 4
                && slot_class_fits_menu(words[11], words[12])
                && words[13] <= 1
                && words[14] == 1,
            "invalid EXL3 slot native header (slots {}, class {}, menu {:#x}, tile order {}, ABI {}): {words:?}",
            words[6], words[11], words[12], words[13], words[14]
        );
        ensure!(
            words[7..9].iter().all(|count| *count > 0 && *count <= 64)
                && words[9..11].iter().all(|count| *count > 0 && *count <= 64),
            "invalid EXL3 slot pointer/scalar ABI"
        );
        Ok(Self {
            version: words[0],
            output_element_bytes: words[15] as usize,
            hidden: words[1] as usize,
            intermediate: words[2] as usize,
            experts: words[3] as usize,
            capacity: words[4] as usize,
            topk: words[5] as usize,
            tier_count: 0,
            bits: [0; 4],
            core_pointers: words[7] as usize,
            core_scalars: words[8] as usize,
            sum_pointers: words[9] as usize,
            sum_scalars: words[10] as usize,
            slots: Some(V41Exl3SlotInfo {
                slot_count: words[6] as usize,
                class_id: words[11],
                menu_mask: words[12],
                tile_order: words[13],
                abi_version: words[14],
            }),
        })
    }
}

type Launch = unsafe extern "C" fn(*mut c_void, *const *mut c_void, *const i32, *mut c_void) -> i32;
type HeaderCore = unsafe extern "C" fn(*mut c_void, *const *mut c_void, *const i32, *const u32, i32, *mut c_void) -> i32;
type HeaderSum = unsafe extern "C" fn(*mut c_void, *const *mut c_void, *const i32, *const u32, *mut c_void) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);

pub struct V41Exl3Kernel {
    // Function addresses and context are only valid while the module is loaded.
    _library: ModuleLibrary,
    context: NonNull<c_void>,
    info: V41Exl3Info,
    core: Launch,
    /// Absent exactly when the core finalizes the top-k sum (`sum_pointers == 0`).
    sum: Option<Launch>,
    header_sum: Option<HeaderSum>,
    header_core: Option<HeaderCore>,
    destroy: Destroy,
    _owner_thread: PhantomData<Rc<()>>,
}

impl V41Exl3Kernel {
    /// # Safety
    /// Load only trusted generated code, with a current CUDA device. Caller must
    /// keep that device current during launches and drop, and drain every stream
    /// and destroy graphs referencing this module before dropping it.
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self> {
        let library = Library::new(path.as_ref())?;
        Self::from_module_library(ModuleLibrary::Path(library), cuteafd_core::expert_geometry())
    }

    /// [`Self::load`] from an authenticated sealed image, retained for the
    /// module's lifetime. Native info is validated against the explicit
    /// `geometry` (for Ling, `ExpertGeometry::ling3(class)`), never the
    /// process-global selection. No pathname is reopened.
    ///
    /// # Safety
    /// Same contract as [`Self::load`].
    pub unsafe fn from_sealed_library(library: SealedLibrary, geometry: cuteafd_core::ExpertGeometry) -> Result<Self> {
        Self::from_module_library(ModuleLibrary::Sealed(library), geometry)
    }

    unsafe fn from_module_library(owner: ModuleLibrary, geometry: cuteafd_core::ExpertGeometry) -> Result<Self> {
        let library = owner.get();
        let query =
            *library.get::<unsafe extern "C" fn(*mut u32, u32) -> i32>(b"cuteafd_exl3_info")?;
        let create =
            *library.get::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(b"cuteafd_exl3_create")?;
        let core = *library.get::<Launch>(b"cuteafd_exl3_core")?;
        let destroy = *library.get::<Destroy>(b"cuteafd_exl3_destroy")?;
        let mut words = [0; 16];
        ensure!(query(words.as_mut_ptr(), 16) == 0, "EXL3 native info query failed");
        let info = V41Exl3Info::from_words_for_geometry(words, geometry)?;
        let sum = if info.fused_sum() {
            ensure!(library.get::<Launch>(b"cuteafd_exl3_sum").is_err(),
                "EXL3 fused-sum module exports a top-k sum entry");
            None
        } else {
            Some(*library.get::<Launch>(b"cuteafd_exl3_sum")?)
        };
        let header_sum = library.get::<HeaderSum>(b"cuteafd_exl3_sum_header_cap").ok().map(|s| *s);
        if header_sum.is_some() {
            ensure!(info.hidden == 1536 && matches!(info.intermediate, 768 | 1536)
                && info.experts == 512 && info.topk == 16 && matches!(info.capacity, 16 | 80 | 128)
                && info.bits == [4, 5, 0, 0] && info.output_element_bytes == 4
                && info.sum_pointers == 6 && info.sum_scalars == 3,
                "invalid Hy4-Flash header sum ABI");
        }
        let header_core = library.get::<HeaderCore>(b"cuteafd_exl3_core_header_cap").ok().map(|s| *s);
        if header_core.is_some() {
            ensure!(header_sum.is_some() && info.capacity == 80 && info.core_pointers == 32
                && info.core_scalars == 11, "invalid Hy4-Flash header core ABI");
        }
        let mut context = std::ptr::null_mut();
        let status = create(&mut context);
        ensure!(
            status == 0,
            "EXL3 native initialization failed with CUDA status {status}"
        );
        let context = NonNull::new(context).context("EXL3 initialized a null context")?;
        Ok(Self {
            _library: owner,
            context,
            info,
            core,
            sum,
            header_sum,
            header_core,
            destroy,
            _owner_thread: PhantomData,
        })
    }

    pub fn info(&self) -> V41Exl3Info {
        self.info
    }

    /// The core writes the token output itself; `launch_sum` is refused.
    pub fn fused_sum(&self) -> bool {
        self.sum.is_none()
    }

    /// # Safety
    /// Pointer/scalar order must match the verified export manifest. Device
    /// storage must meet its sizes, types, alignment and non-aliasing contract
    /// and remain alive through stream completion or the last graph replay.
    pub unsafe fn launch_core(
        &self,
        pointers: &[*mut c_void],
        scalars: &[i32],
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            pointers.len() == self.info.core_pointers && scalars.len() == self.info.core_scalars,
            "EXL3 core argument count mismatch"
        );
        let status = (self.core)(
            self.context.as_ptr(),
            pointers.as_ptr(),
            scalars.as_ptr(),
            stream,
        );
        crate::cuda_status_to_result("EXL3 core launch", status)
    }

    /// Only the canonical m80 decode twin may consume this route table.
    /// An exact module, a standalone sum or a different packer stays exact.
    pub fn supports_header_core(&self, routes: &V41Exl3Routes) -> bool {
        self.header_core.is_some() && routes.supports_header() && routes.header_capacity == Some(80)
    }

    /// Prepare packed routes and launch their core with the same published
    /// count. A caller must follow with the matching header sum.
    ///
    /// # Safety
    /// The exact m80 core tables must meet [Self::launch_core]'s contract for
    /// the bucket. The route views must satisfy [V41Exl3Routes::launch_header].
    /// BF16 inputs must already be ready on this stream. Retain the header
    /// and all storage through replay and drain on partial submission errors.
    pub unsafe fn launch_header_core(
        &self,
        routes: &V41Exl3Routes,
        route_views: &[crate::CuteafdDeviceBuffer; 7],
        pointers: &[*mut c_void],
        scalars: &[i32],
        step: crate::DecodeStepHeaderDeviceRef,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(self.supports_header_core(routes), "EXL3 needs paired m80 header routes and core");
        let core = self.header_core.context("missing m80 header core")?;
        ensure!(pointers.len() == 32 && scalars.len() == 11, "EXL3 header core slot mismatch");
        let bucket = usize::try_from(scalars[4])?;
        ensure!((2..=80).contains(&rows) && bucket <= 80 && scalars[5] >= 89
            && [scalars[0], scalars[1], scalars[10]] == [512; 3], "invalid m80 header core bounds");
        let device = route_views[0].device_id;
        crate::DecodeStepHeader::new(rows, bucket, false)?;
        ensure!(step.device_id() == device && !stream.is_null(), "invalid EXL3 header device or stream");
        let header = step;
        ensure!(pointers.iter().all(|p| !p.is_null() && *p != header.buffer().ptr)
            && route_views.iter().all(|b| b.device_id == device && b.flags == 0),
            "invalid EXL3 header core storage");
        // IDs, map, packed indices, block experts and count in manifest order.
        for (view, index) in route_views.iter().zip([19, 23, 18, 20, 21]) {
            ensure!(view.ptr == pointers[index], "EXL3 route/core view mismatch at {index}");
        }
        // SAFETY: Validated paired symbols, shared slots and header. Caller
        // owns both tables for the duration of stream work and replay.
        unsafe {
            routes.launch_header(&route_views.map(|b| b.ptr), &route_views.map(|b| b.bytes as u64),
                rows, bucket, step, device, stream)?;
            let status = core(self.context.as_ptr(), pointers.as_ptr(), scalars.as_ptr(),
                header.live_rows_ptr(), device, stream);
            crate::cuda_status_to_result("EXL3 live core launch", status)?;
        }
        Ok(())
    }

    /// Epilogue capability only. The producing core and route stages
    /// independently need compatible live-row implementations.
    pub fn supports_header_sum(&self) -> bool {
        self.header_sum.is_some()
    }

    /// Launch the mapped, full-rotation Hy4-Flash FP32 epilogue.
    ///
    /// # Safety
    /// Same lifetime and ordering requirements as [Self::launch_sum].
    /// Buffers are FC2, output, weights, route IDs, expert map and SVH.
    /// Retain the step's wave allocation through all captured uses.
    pub unsafe fn launch_header_sum(
        &self,
        buffers: &[crate::CuteafdDeviceBuffer; 6],
        step: crate::DecodeStepHeaderDeviceRef,
        rows: usize,
        bucket: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let sum = self.header_sum.context("EXL3 module has no header sum")?;
        ensure!(bucket <= self.info.capacity, "EXL3 header sum exceeds capacity");
        let device = buffers[0].device_id;
        crate::DecodeStepHeader::new(rows, bucket, false)?;
        ensure!(step.device_id() == device && !stream.is_null(), "invalid EXL3 header device or stream");
        let header = step;
        let mut ranges = [(0usize, 0usize); 7];
        ranges[0] = (header.address(), header.address() + 16);
        let sizes = [bucket * 16 * 1536 * 2, bucket * 1536 * 4, bucket * 16 * 4,
            bucket * 16 * 4, 512 * 4, 1024 * 1536 * 2];
        for (i, (&buf, size)) in buffers.iter().zip(sizes).enumerate() {
            let start = buf.ptr as usize;
            let align = [16, 16, 4, 4, 4, 16][i];
            ensure!(start != 0 && start.is_multiple_of(align) && buf.bytes >= size
                && buf.device_id == device && buf.flags == 0, "invalid EXL3 header sum buffer {i}");
            let end = start.checked_add(size).context("EXL3 header sum buffer overflow")?;
            ensure!(ranges[..=i].iter().all(|&(lo, hi)| start >= hi || end <= lo),
                "overlapping EXL3 header sum buffer {i}");
            ranges[i + 1] = (start, end);
        }
        let pointers = buffers.map(|b| b.ptr);
        let scalars = [1024, 512, bucket as i32];
        // SAFETY: The dedicated symbol takes the exact six pointers and
        // three scalars, followed by the published device header and stream.
        let status = unsafe { sum(self.context.as_ptr(), pointers.as_ptr(), scalars.as_ptr(),
            header.live_rows_ptr(), stream) };
        crate::cuda_status_to_result("EXL3 live sum launch", status)
    }

    /// # Safety
    /// Same buffer lifetime/order requirements as `launch_core`; the epilogue
    /// must follow the producing core on an ordered stream.
    pub unsafe fn launch_sum(
        &self,
        pointers: &[*mut c_void],
        scalars: &[i32],
        stream: *mut c_void,
    ) -> Result<()> {
        let sum = self.sum.context("EXL3 fused-sum module has no top-k sum launch")?;
        ensure!(
            pointers.len() == self.info.sum_pointers && scalars.len() == self.info.sum_scalars,
            "EXL3 sum argument count mismatch"
        );
        let status = sum(
            self.context.as_ptr(),
            pointers.as_ptr(),
            scalars.as_ptr(),
            stream,
        );
        crate::cuda_status_to_result("EXL3 sum launch", status)
    }
}

impl Drop for V41Exl3Kernel {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.context.as_ptr());
        }
    }
}

fn check_route_initialization(status: i32) -> Result<()> {
    ensure!(status != 201,
        "EXL3 route initialization failed: no current CUDA context on the route-creating thread (CUDA_ERROR_INVALID_CONTEXT, 201)");
    ensure!(status == 0, "EXL3 route initialization failed: {status}");
    Ok(())
}

type HeaderRouteLaunch = unsafe extern "C" fn(
    *mut c_void, *const *mut c_void, *const u64, i32, *const u32, *mut c_void,
) -> i32;

/// Native route preparation, owned on the creating CUDA thread/context.
pub struct V41Exl3Routes {
    _library: ModuleLibrary,
    context: NonNull<c_void>,
    launch:
        unsafe extern "C" fn(*mut c_void, *const *mut c_void, *const u64, i32, *mut c_void) -> i32,
    header_launch: Option<HeaderRouteLaunch>,
    header_capacity: Option<i32>,
    destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    _owner_thread: PhantomData<Rc<()>>,
}
impl V41Exl3Routes {
    /// # Safety
    /// Trusted module only; keep its owning context current and drain streams /
    /// destroy referencing graphs before dropping this handle.
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_module_library(ModuleLibrary::Path(Library::new(path.as_ref())?))
    }

    /// [`Self::load`] from an authenticated sealed image, retained for the
    /// handle's lifetime. No pathname is reopened.
    ///
    /// # Safety
    /// Same contract as [`Self::load`].
    pub unsafe fn from_sealed_library(library: SealedLibrary) -> Result<Self> {
        Self::from_module_library(ModuleLibrary::Sealed(library))
    }

    unsafe fn from_module_library(owner: ModuleLibrary) -> Result<Self> {
        let library = owner.get();
        let create = *library
            .get::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(b"cuteafd_exl3_routes_create")?;
        let launch = *library.get(b"cuteafd_exl3_routes_launch")?;
        // Distinct from historical scalar-first route packages. Probe once
        // outside capture and retain the symbol with the authenticated owner.
        let header_launch = library.get::<HeaderRouteLaunch>(b"cuteafd_exl3_routes_launch_header_cap")
            .ok().map(|symbol| *symbol);
        let header_capacity = library.get::<unsafe extern "C" fn() -> i32>(
            b"cuteafd_exl3_routes_header_capacity").ok().map(|query| query());
        let destroy = *library.get(b"cuteafd_exl3_routes_destroy")?;
        let mut context = std::ptr::null_mut();
        let status = create(&mut context);
        check_route_initialization(status)?;
        Ok(Self {
            _library: owner,
            context: NonNull::new(context).context("null EXL3 route context")?,
            launch,
            header_launch,
            header_capacity,
            destroy,
            _owner_thread: PhantomData,
        })
    }
    /// Route preparation only. This says nothing about the wire, core or sum kernels.
    pub fn supports_header(&self) -> bool {
        self.header_launch.is_some()
    }

    /// # Safety
    /// The seven buffers must satisfy [`Self::launch`] for the whole bucket.
    /// The disjoint step header must be on the owning device and remain live
    /// through replay. Publish it on the same stream before consuming routes.
    pub unsafe fn launch_header(
        &self,
        pointers: &[*mut c_void; 7],
        bytes: &[u64; 7],
        live_rows: usize,
        bucket_rows: usize,
        step: crate::DecodeStepHeaderDeviceRef,
        device: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let launch = self.header_launch.context("EXL3 routes have no header/cap entry point")?;
        crate::DecodeStepHeader::new(live_rows, bucket_rows, false)?;
        ensure!(step.device_id() == device && !stream.is_null(), "invalid EXL3 header device or stream");
        let header = step;
        let bucket_rows = i32::try_from(bucket_rows)?;
        // SAFETY: The caller owns the bucket-sized views and validated header.
        let status = unsafe { launch(self.context.as_ptr(), pointers.as_ptr(), bytes.as_ptr(),
            bucket_rows, header.live_rows_ptr(), stream) };
        crate::cuda_status_to_result("EXL3 live route launch", status)
    }

    /// # Safety
    /// Seven int32 buffers in manifest order, correctly sized/aligned, distinct,
    /// on the owning device and alive through all uses of this stream/graph.
    pub unsafe fn launch(
        &self,
        pointers: &[*mut c_void; 7],
        bytes: &[u64; 7],
        rows: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let status = (self.launch)(
            self.context.as_ptr(),
            pointers.as_ptr(),
            bytes.as_ptr(),
            rows,
            stream,
        );
        crate::cuda_status_to_result("EXL3 route launch", status)
    }
}
impl Drop for V41Exl3Routes {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.context.as_ptr());
        }
    }
}

#[cfg(test)]
mod info_tests {
    use super::*;

    #[test]
    fn route_initialization_reports_missing_current_context() {
        assert!(check_route_initialization(0).is_ok());
        let missing = check_route_initialization(201).unwrap_err().to_string();
        assert!(missing.contains("no current CUDA context on the route-creating thread"));
        assert!(missing.contains("201"));
        assert_eq!(check_route_initialization(2).unwrap_err().to_string(),
            "EXL3 route initialization failed: 2");
    }

    #[test]
    fn compact_native_info_requires_two_tiers_and_explicit_version() {
        let base = [3u32, 5120, 384, 384, 16, 6, 2, 44, 18, 7, 3, 3, 4, 0, 0, 2];
        assert_eq!(V41Exl3Info::from_words(base).unwrap().version, 3);
        for version in [0, 1, 4, u32::MAX] {
            let mut words = base;
            words[0] = version;
            assert!(V41Exl3Info::from_words(words).is_err());
        }
        let mut words = base;
        words[6] = 3;
        words[13] = 5;
        assert!(V41Exl3Info::from_words(words).is_err());
    }

    /// #1053 (a3): a slot-class binary records its four slots, class, menu bitmask, tile order and ABI
    /// version in place of concrete tiers, and always ships its separate top-k sum.
    #[test]
    fn slot_native_info_carries_class_menu_and_tile_order() {
        let base = [4u32, 2048, 512, 256, 8, 8, 4, 44, 20, 6, 3, 1, 0xff, 1, 1, 4];
        let info = V41Exl3Info::from_words_for_geometry(base, cuteafd_core::ExpertGeometry::QWEN4_MOE).unwrap();
        assert_eq!((info.tier_count, info.bits), (0, [0; 4]));
        assert_eq!(info.slots, Some(V41Exl3SlotInfo { slot_count: 4, class_id: 1, menu_mask: 0xff, tile_order: 1,
            abi_version: 1 }));
        for (word, bad) in [(6, 2), (6, 3), (11, 0), (11, 4), (11, 5), (12, 0), (12, 1 << 15), (12, 0x20ff), (13, 2), (14, 0), (14, 2),
            (9, 0), (10, 0), (15, 8)] {
            let mut words = base;
            words[word] = bad;
            assert!(V41Exl3Info::from_words_for_geometry(words, cuteafd_core::ExpertGeometry::QWEN4_MOE).is_err(),
                "word {word} = {bad}");
        }
        // The words of a class X program built from SparkInfer 0089dced (hy4f, 1 row).
        let x = [4, 1536, 1536, 512, 1, 16, 4, 44, 20, 6, 3, 4, 0x7fff, 0, 1, 4];
        let read = |words| V41Exl3Info::from_words_for_geometry(words, cuteafd_core::ExpertGeometry::HY4_FLASH);
        assert_eq!(read(x).unwrap().slots, Some(V41Exl3SlotInfo { slot_count: 4, class_id: 4, menu_mask: 0x7fff,
            tile_order: 0, abi_version: 1 }));
        for (word, bad) in [(11, 3), (11, 5), (12, 0x5fff)] {
            let mut words = x;
            words[word] = bad;
            assert!(read(words).is_err(), "word {word} = {bad}");
        }
        // Version 2 and 3 objects never take slot fields.
        let legacy = V41Exl3Info::from_words_for_geometry([2, 2048, 512, 256, 16, 8, 2, 44, 18, 7, 3, 2020, 2030, 0, 0, 2],
            cuteafd_core::ExpertGeometry::QWEN4_MOE).unwrap();
        assert!(legacy.slots.is_none());
    }

    #[test]
    fn native_info_requires_two_distinct_tiers() {
        for bits in [&[2, 5][..], &[2, 3, 5], &[2, 3, 4, 5]] {
            let mut words = [
                2,
                5120,
                512,
                6,
                16,
                6,
                bits.len() as u32,
                44,
                18,
                7,
                3,
                0,
                0,
                0,
                0,
                2,
            ];
            words[11..11 + bits.len()].copy_from_slice(bits);
            let result = V41Exl3Info::from_words(words);
            if bits.len() == 2 {
                let info = result.unwrap();
                assert_eq!(info.tier_count, bits.len());
                assert_eq!(&info.bits[..bits.len()], bits);
            } else {
                assert!(result.is_err());
            }
        }
    }

    /// MUL1 K2.5 and FITQ packages name their tiers by code key (#796): exactly the exporter's ordered pairs
    /// load, and a key in any other pair or order is refused.
    #[test]
    fn native_info_accepts_exactly_the_fitq_code_key_tiers() {
        let read = |pair: [u32; 2]| V41Exl3Info::from_words_for_geometry(
            [2, 2048, 512, 256, 16, 8, 2, 44, 18, 7, 3, pair[0], pair[1], 0, 0, 2], cuteafd_core::ExpertGeometry::QWEN4_MOE);
        for pair in code_key_tiers().chain([[2, 3], [4, 6]]) {
            assert_eq!(read(pair).unwrap().bits, [pair[0], pair[1], 0, 0]);
        }
        for pair in [[2030, 2020], [2020, 4], [2020, 2020], [10235, 10325], [1046, 4], [3, 25], [25, 2], [25, 25], [1032, 1033], [1022, 1023], [1033, 1032], [1032, 1032], [1032, 1023], [1022, 1033], [1032, 3], [2, 1033],
            [1012, 1013], [1034, 1035], [1, 2], [6, 7], [0, 0]] {
            assert!(read(pair).unwrap_err().to_string().contains("tier bits"), "{pair:?}");
        }
    }

    /// Every tier pair outside K2..K6 that the exporter or the packager names (`*_BITS`) is one this loader
    /// takes, and the reverse: a new pair there fails here until `code_key_tiers()` has it (#802). The
    /// exporter exempts only the FITQ and mul1_k2p5 pairs from its own K2..K6 rule; another exemption fails too.
    #[test]
    fn code_key_tiers_are_the_exporters() {
        let aot = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../python/tools/aot");
        let expected: std::collections::BTreeSet<_> = code_key_tiers().collect();
        assert_eq!(expected.len(), FITQ_ROUTED_PAIRS.len() + 1);
        let tiers = std::process::Command::new("python3")
            .current_dir(aot.join("../lib"))
            .args(["-B", "-c", "import json, _fitq_aot as t; print(json.dumps(list(t.FITQ_NATIVE_TAGS) + list(t.FITQ_Q_BITS)))"])
            .output().unwrap();
        assert!(tiers.status.success(), "{}", String::from_utf8_lossy(&tiers.stderr));
        let common: Vec<[u32; 2]> = serde_json::from_slice(&tiers.stdout).unwrap();
        for file in ["export_b12x_exl3_aot.py", "package_exl3_aot.py"] {
            let source = std::fs::read_to_string(aot.join(file)).unwrap();
            let constants: Vec<(&str, &str)> = source.lines().filter(|line| line.starts_with(|c: char| c.is_ascii_uppercase()))
                .filter_map(|line| line.split_once(" = ")).map(|(name, value)| (name, value.split('#').next().unwrap().trim())).collect();
            let number = |text: &str| text.parse::<u32>().ok().or_else(|| constants.iter()
                .find(|(name, _)| *name == text).and_then(|(_, value)| value.parse().ok()))
                .unwrap_or_else(|| panic!("{file}: cannot read the tier {text:?}"));
            assert!(source.contains("from _fitq_aot import"));
            let mut keyed = common.iter().copied().collect::<std::collections::BTreeSet<_>>();
            for (name, value) in constants.iter().filter(|(name, _)| name.ends_with("_BITS")) {
                let pairs: Vec<Vec<u32>> = value.split('[').skip(1)
                    .map(|rest| rest.split(']').next().unwrap().split(',').map(|text| number(text.trim())).collect()).collect();
                assert!(!pairs.is_empty(), "{file}: {name} = {value} lists no tiers on its line");
                for pair in pairs {
                    let pair: [u32; 2] = pair.try_into().unwrap_or_else(|_| panic!("{file}: {name} is not tier pairs"));
                    if !pair.iter().all(|bits| (2..=6).contains(bits)) { keyed.insert(pair); }
                }
            }
            assert_eq!(keyed, expected, "{file}: code-key tiers differ from this loader's code_key_tiers()");
        }
        let exporter = std::fs::read_to_string(aot.join("export_b12x_exl3_aot.py")).unwrap();
        let compact: String = exporter.split_whitespace().collect();
        assert_eq!(compact.matches("(not(fitq_qorfitq_k4ormul1_k2p5)andany(bnotinrange(2,7)forbinbits))").count(), 1,
            "the exporter's exemptions from K2..K6 changed: check code_key_tiers(), then update this test");
    }

    /// Loads real coordinator exports, not written-out words (#802: every Q package was refused here, and no
    /// test opened one). `CUTEAFD_TEST_EXL3_EXPORTS` lists export directories (`v41_exl3.json` beside
    /// `libcuteafd_exl3.so`), separated by `:`, which must cover the K4 package.
    #[test]
    #[ignore = "requires CUTEAFD_TEST_EXL3_EXPORTS with real Qwen4 MoE FITQ K4 exports, and CUDA"]
    fn real_fitq_code_key_exports_load() -> Result<()> {
        let list = std::env::var("CUTEAFD_TEST_EXL3_EXPORTS")?;
        let mut loaded = std::collections::BTreeSet::new();
        for directory in list.split(':').map(Path::new) {
            let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(directory.join("v41_exl3.json"))?)?;
            let library = unsafe { Library::new(directory.join("libcuteafd_exl3.so")) }?;
            let kernel = unsafe { V41Exl3Kernel::from_module_library(ModuleLibrary::Path(library),
                cuteafd_core::ExpertGeometry::QWEN4_MOE) }.with_context(|| directory.display().to_string())?;
            let info = kernel.info();
            let bits = &info.bits[..info.tier_count];
            ensure!(serde_json::json!(bits) == manifest["bits"] && info.capacity as u64 == manifest["capacity"],
                "{}: loaded {info:?}, manifest bits {}", directory.display(), manifest["bits"]);
            println!("loaded {bits:?} m{} width {} from {}", info.capacity, info.intermediate, directory.display());
            loaded.insert(bits.to_vec());
        }
        ensure!(loaded.contains(&vec![4, 1046]), "only {loaded:?} loaded");
        Ok(())
    }

    /// Whole-H128 disjoint shards include TP3's 768 and TP6's 384 rows;
    /// fractional-block TP4 width 576 is still not a valid EXL3 publication.
    #[test]
    fn native_info_accepts_every_published_shard_width() {
        let base = [2u32, 5120, 768, 384, 16, 6, 2, 44, 18, 7, 3, 2, 3, 0, 0, 2];
        for intermediate in [256u32, 384, 512, 640, 768, 1152, 2304] {
            let mut words = base;
            words[2] = intermediate;
            let info = V41Exl3Info::from_words(words)
                .unwrap_or_else(|error| panic!("shard width {intermediate} must be accepted: {error}"));
            assert_eq!(info.intermediate, intermediate as usize);
        }
        for intermediate in [0u32, 128, 576, 896, 1024, 1280] {
            let mut words = base;
            words[2] = intermediate;
            assert!(
                V41Exl3Info::from_words(words).is_err(),
                "shard width {intermediate} must be rejected"
            );
        }
    }

    #[test]
    fn native_info_accepts_published_v41_tp6_abi() {
        let words = [2, 5120, 384, 384, 1, 6, 2, 32, 11, 6, 3, 2, 3, 0, 0, 2];
        let info = V41Exl3Info::from_words(words).unwrap();
        assert_eq!(info.intermediate, 3 * 128);
        assert_eq!(info.hidden, 5120);
        assert_eq!(info.experts, 384);
        assert_eq!(info.capacity, 1);
        assert_eq!(info.topk, 6);
        assert_eq!(info.output_element_bytes, 2);
        assert_eq!(info.bits, [2, 3, 0, 0]);
    }

    #[test]
    fn native_info_accepts_e896_with_explicit_kimi_geometry() {
        let geometry = cuteafd_core::ExpertGeometry::KIMI_K3;
        for width in [512, 3072] {
            for capacity in [1, 16] {
                let words = [2, 3584, width, 896, capacity, 16, 2, 32, 11, 6, 3, 2, 3, 0, 0, 4];
                let info = V41Exl3Info::from_words_for_geometry(words, geometry).unwrap();
                assert_eq!(info.experts, 896);
                assert_eq!(info.intermediate, width as usize);
                assert!(V41Exl3Info::from_words_for_geometry(
                    words, cuteafd_core::ExpertGeometry::DEEPSEEK_V41).is_err());
                for experts in [512, 1024] {
                    let mut valid = words;
                    valid[3] = experts;
                    assert!(V41Exl3Info::from_words_for_geometry(valid, geometry).is_ok());
                }
                for experts in [0, 15, 1025, u32::MAX] {
                    let mut invalid = words;
                    invalid[3] = experts;
                    assert!(V41Exl3Info::from_words_for_geometry(invalid, geometry).is_err());
                }
            }
        }
    }

    #[test]
    fn shard_widths_follow_the_expert_geometry() {
        use cuteafd_core::ExpertGeometry;
        assert_eq!(exl3_shard_widths(ExpertGeometry::DEEPSEEK_V41), [256, 384, 512, 640, 768, 1152, 2304]);
        assert_eq!(exl3_shard_widths(ExpertGeometry::DEEPSEEK_V4_PRO), [384, 512, 640, 768, 1024, 1536, 3072]);
        assert_eq!(exl3_shard_widths(ExpertGeometry::DEEPSEEK_V4_FLASH), [256, 384, 512, 640, 768, 1024, 2048]);
        assert_eq!(exl3_shard_widths(ExpertGeometry::QWEN4), [128, 256, 384, 640]);
    }

    #[test]
    fn native_info_rejects_invalid_tier_headers_before_slicing() {
        let valid = [2, 5120, 512, 6, 16, 6, 2, 32, 11, 6, 3, 2, 3, 0, 0, 2];
        assert!(V41Exl3Info::from_words(valid).is_ok());
        for count in [0, 1, 3, 4, 5, u32::MAX] {
            let mut words = valid;
            words[6] = count;
            assert!(V41Exl3Info::from_words(words).is_err());
        }
        for (index, value) in [(11, 1), (14, 6), (12, 2), (7, 65)] {
            let mut words = valid;
            words[index] = value;
            assert!(V41Exl3Info::from_words(words).is_err());
        }
        let mut nonzero_padding = valid;
        nonzero_padding[13] = 4;
        assert!(V41Exl3Info::from_words(nonzero_padding).is_err());
    }

    #[test]
    fn fused_sum_cores_report_zero_sum_slots_together() {
        let separate = [2, 4096, 1024, 288, 256, 8, 2, 46, 13, 6, 3, 4, 6, 0, 0, 2];
        let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
        assert!(!V41Exl3Info::from_words_for_geometry(separate, geometry).unwrap().fused_sum());
        let mut fused = separate;
        fused[9] = 0;
        fused[10] = 0;
        let info = V41Exl3Info::from_words_for_geometry(fused, geometry).unwrap();
        assert!(info.fused_sum() && info.core_pointers == 46 && info.core_scalars == 13);
        // One zero sum count alone, or a zero core count, is a broken ABI.
        for (index, value) in [(9, 0), (10, 0), (7, 0), (8, 0)] {
            let mut words = separate;
            words[index] = value;
            assert!(V41Exl3Info::from_words_for_geometry(words, geometry).is_err(), "{index}");
        }
    }

    #[test]
    fn native_info_accepts_v41_mul1_k2p53_backbone_and_k34_dspark() {
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        // Backbone: hidden=5120, TP2=1152 / TP6=384, experts=384, topk=6, tiers=[25, 3].
        for width in [1152u32, 384] {
            let words = [2, 5120, width, 384, 16, 6, 2, 44, 18, 7, 3, 25, 3, 0, 0, 2];
            let info = V41Exl3Info::from_words_for_geometry(words, geometry).unwrap();
            assert_eq!((info.intermediate, info.experts, info.topk, info.bits), (width as usize, 384, 6, [25, 3, 0, 0]));
        }
        // dSpark: hidden=5120, TP1=2304 / TP2=1152, experts=128, topk=3, tiers=[3, 4].
        for width in [2304u32, 1152] {
            let words = [2, 5120, width, 128, 16, 3, 2, 44, 18, 7, 3, 3, 4, 0, 0, 2];
            let info = V41Exl3Info::from_words_for_geometry(words, geometry).unwrap();
            assert_eq!((info.intermediate, info.experts, info.topk, info.bits), (width as usize, 128, 3, [3, 4, 0, 0]));
        }
        // Misordered [3, 25], bogus synthesized [25, 26], or invalid [25, 4] fail closed.
        for bad in [[3u32, 25], [25, 26], [25, 4]] {
            let words = [2, 5120, 1152, 384, 16, 6, 2, 44, 18, 7, 3, bad[0], bad[1], 0, 0, 2];
            assert!(V41Exl3Info::from_words_for_geometry(words, geometry).is_err(), "{bad:?}");
        }
    }
}
