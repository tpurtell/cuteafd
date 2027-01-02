//! Native MXFP4 execution over the resident mounted/pushed expert arena. A phase
//! binds its reply program once. The wire descriptors select a single region
//! containing all rows, so a compact row map is the ascending wave row indices.
use crate::shared::experts::fp8::Fp8Layer;
use anyhow::{ensure, Result};
#[cfg(test)]
use cuteafd_core::SparkReplyFormat;
use cuteafd_ffi::{
    ergo::{
        Mxfp4InputFormat, Mxfp4Partials, Mxfp4PartialsBatch, TpCombine,
        TpCombineBatch, EXPERTS, HIDDEN,
    },
    programs::Programs,
    CuteafdDeviceBuffer as Buffer,
};
#[cfg(test)]
use cuteafd_ffi::ergo::MAX_ROWS;
#[cfg(test)]
use cuteafd_loader_ergo::families::ergo::replies::ErgoPhases;
use std::ffi::c_void;

pub use crate::shared::experts::exl3::ergo::Reply;

thread_local! {
    // Set only while a bucketed Ergo decode section runs on this (engine) thread;
    // every launch inside reads it. Null everywhere else.
    static LIVE: std::cell::Cell<*const u32> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// The `live_rows_ptr` of the bucketed section in progress on this thread, or null.
pub fn live_rows_current() -> *const u32 {
    LIVE.with(std::cell::Cell::get)
}

/// Restores the previous pointer on drop, also on an early return.
#[must_use = "the live pointer resets when the scope drops"]
pub struct LiveRowsScope(*const u32);
impl Drop for LiveRowsScope {
    fn drop(&mut self) {
        LIVE.with(|live| live.set(self.0));
    }
}

/// Points every launch on this thread at `live_rows` until the scope drops.
pub fn live_rows_scope(live_rows: *const u32) -> LiveRowsScope {
    LiveRowsScope(LIVE.with(|live| live.replace(live_rows)))
}

pub struct Mxfp4Rank<'a> {
    kernel: Mxfp4Partials<'a>,
    width: usize,
    admitted_rows: usize,
    scratch_bytes: usize,
}

pub struct RankRows {
    pub rows: usize,
    pub x: Buffer,
    pub ids: Buffer,
    pub identity_map: Buffer,
    pub partials: Buffer,
    pub scratch: Buffer,
}

impl<'a> Mxfp4Rank<'a> {
    pub fn load(
        programs: &'a Programs<'a>,
        width: usize,
        input: Mxfp4InputFormat,
        reply: Reply,
        capacity: usize,
    ) -> Result<Self> {
        let format = reply.native_format()?;
        // `ERGO_EXPERT_ACTIVATIONS`: the coordinator and Spark workers read the same key.
        let activations = cuteafd_ffi::ergo::expert_activations();
        let name = activations.program_name(input, width, format);
        let compiled_rows = programs.spec(&name)?.capacity_rows as usize;
        ensure!(
            (1..=compiled_rows).contains(&capacity),
            "Ergo admitted rank exceeds compiled capacity"
        );
        let kernel = Mxfp4Partials::load(programs, width, input, format, activations, compiled_rows)?;
        let scratch_bytes =
            cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width, capacity, activations)?;
        Ok(Self {
            kernel,
            width,
            admitted_rows: capacity,
            scratch_bytes,
        })
    }

    pub fn load_segments(
        programs: &'a Programs<'a>,
        width: usize,
        input: Mxfp4InputFormat,
        reply: Reply,
        capacity: usize,
    ) -> Result<Self> {
        let format = reply.native_format()?;
        let activations = cuteafd_ffi::ergo::expert_activations();
        let name = activations.segments_program_name(input, width, format);
        let compiled_rows = programs.spec(&name)?.capacity_rows as usize;
        ensure!(
            (1..=compiled_rows).contains(&capacity),
            "Ergo admitted merged wave exceeds compiled segments capacity"
        );
        let kernel = Mxfp4Partials::load_segments(programs, width, input, format, activations, compiled_rows)?;
        let scratch_bytes =
            cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width, capacity, activations)?;
        Ok(Self {
            kernel,
            width,
            admitted_rows: capacity,
            scratch_bytes,
        })
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// The `_live` twin a bucketed local-expert section needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> {
        self.kernel.missing_live()
    }

    /// Loads the `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> {
        self.kernel.bind_live()
    }

    /// # Safety
    /// The caller keeps all arena/row/graph owners live on the active stream device.
    /// `identity_map` must be the ascending U32 indexes 0..rows. IDs are U32.
    pub unsafe fn launch(
        &self,
        layer: &Fp8Layer<'_>,
        b: &RankRows,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=self.admitted_rows).contains(&b.rows),
            "Ergo rank exceeds admitted row capacity"
        );
        ensure!(
            layer.slice.width as usize == self.width
                && layer.slice.stored_width == layer.slice.width,
            "Ergo MXFP4 rank width differs from the exact packed arena"
        );
        let [up, up_scale, down, down_scale] = layer.up_down_planes()?;
        let batch = Mxfp4PartialsBatch {
            region_rows: b.rows,
            rows: b.rows,
            x: b.x,
            ids: b.ids,
            up,
            up_scale,
            down,
            down_scale,
            row_map: b.identity_map,
            out: b.partials,
            scratch: b.scratch,
        };
        // SAFETY: kernel checks the four packed-plane extents and all device/alias contracts;
        // inside a bucketed section the twin skips rows at or above the live count.
        unsafe { self.kernel.launch_live(&batch, live_rows_current(), stream) }
    }
}

/// The rank pointer table addresses the start of each rank's sole occupied region.
/// Wire alignment never adds a prefix before that region.
pub struct CoordinatorCombine<'a> {
    kernel: TpCombine<'a>,
}

impl<'a> CoordinatorCombine<'a> {
    pub fn load(programs: &'a Programs<'a>, reply: Reply) -> Result<Self> {
        Ok(Self {
            kernel: TpCombine::load(programs, reply.native_format()?, reply.reference())?,
        })
    }

    /// The `_live` twin a bucketed local combine needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> {
        self.kernel.missing_live()
    }

    /// Loads the `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> {
        self.kernel.bind_live()
    }

    /// # Safety
    /// Every pointer in the device table must reference the valid rank-ordered,
    /// unweighted plane of [rows,8] records on the coordinator device. The
    /// producer and transfers must precede the launch on this stream.
    pub unsafe fn launch(&self, b: &TpCombineBatch, stream: *mut c_void) -> Result<()> {
        ensure!(
            b.region_rows == b.rows && b.scale.bytes >= EXPERTS * HIDDEN * 4,
            "Ergo combine requires every row and all direct learned expert scales"
        );
        // SAFETY: E1 checks scalar bounds and validates every visible buffer; inside
        // a bucketed section the twin combines only the rows below the live count.
        unsafe { self.kernel.launch_live(b, live_rows_current(), stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::spark_reply::{SparkReplyFormats, SparkReplyTransform};
    use cuteafd_ffi::ergo::TOPK;
    use cuteafd_loader_ergo::families::ergo::{
        replies::{ErgoPartialPolicy, PartialFormat as Format, ReplyInputs},
        NativeSparkFormat,
    };

    fn phases(prefill: SparkReplyFormat, decode: SparkReplyFormat, transform: SparkReplyTransform) -> ErgoPhases {
        ErgoPartialPolicy::resolve(ReplyInputs {
            formats: SparkReplyFormats { prefill: Some(prefill), decode: Some(decode) },
            transform: Some(transform),
            experts: NativeSparkFormat::Exl3,
            sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Ready,
            spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank,
        })
        .unwrap()
    }

    #[test]
    fn wire_replays_each_selected_phase_over_every_row() -> Result<()> {
        let formats = [
            SparkReplyFormat::Bf16,
            SparkReplyFormat::Nvfp4,
            SparkReplyFormat::I8,
            SparkReplyFormat::Fp8,
            SparkReplyFormat::I6,
        ];
        for prefill in formats {
            for decode in formats {
                let policy = phases(prefill, decode, SparkReplyTransform::Off);
                for (phase, expected) in [(true, prefill), (false, decode)] {
                    let reply = Reply::spark(policy, phase);
                    assert!(!reply.reference());
                    for rows in [1, 64, 65, 2752, 4096] {
                        let mut wire = reply.wire(rows)?;
                        reply.validate_wire(&wire, rows, false)?;
                        // A plain phase refuses a referenced request.
                        assert!(reply.validate_wire(&wire, rows, true).is_err());
                        assert_eq!(reply.payload_bytes(rows)?, wire.payload(TOPK, HIDDEN)?.3);
                        assert_eq!(reply.payload_bytes(rows)?, rows * TOPK * Format::from(expected).row_bytes(HIDDEN));
                        wire.regions[0] = 2;
                        assert!(reply.validate_wire(&wire, rows, false).is_err());
                    }
                }
            }
        }
        Ok(())
    }

    /// `mean` on EXL3 i8/i6 prefill: the prefill phase is referenced (i8 records +16 B,
    /// i6 unchanged), decode stays plain, and each refuses the other's flag.
    #[test]
    fn referenced_prefill_phase_sizes_its_trailer_and_checks_the_flag_both_ways() -> Result<()> {
        for (format, record) in [(SparkReplyFormat::I8, 8592), (SparkReplyFormat::I6, 6416)] {
            let policy = phases(format, format, SparkReplyTransform::Mean);
            let (prefill, decode) = (Reply::spark(policy, true), Reply::spark(policy, false));
            assert!(prefill.reference() && !decode.reference());
            for rows in [1, 2752] {
                assert_eq!(prefill.payload_bytes(rows)?, rows * TOPK * record);
                assert_eq!(decode.payload_bytes(rows)?, rows * TOPK * Format::from(format).row_bytes(HIDDEN));
                prefill.validate_wire(&prefill.wire(rows)?, rows, true)?;
                assert!(prefill.validate_wire(&prefill.wire(rows)?, rows, false).is_err());
                decode.validate_wire(&decode.wire(rows)?, rows, false)?;
                assert!(decode.validate_wire(&decode.wire(rows)?, rows, true).is_err());
            }
        }
        assert_eq!(Reply::spark(phases(SparkReplyFormat::I8, SparkReplyFormat::I8, SparkReplyTransform::Mean), false)
            .payload_bytes(1)?, TOPK * 8576);
        Ok(())
    }

    /// Witness #6529: the TP2 rank-0 local combine ran while the scheduler
    /// thread's device was the head GPU. On the CPU stub (thread-local current
    /// device, buffers stamped with their allocating device) the coordinator
    /// combine refuses exactly as on hardware, and the shared device scope that
    /// every Ergo rank segment now enters admits it and restores the caller.
    #[test]
    fn coordinator_combine_launches_only_with_its_operand_device_active() -> Result<()> {
        use cuteafd_ffi::{ergo::NORM_EPS, memory_ledger::Tag, native_library_lifetime_fixture::Fixture};
        use serde_json::json;
        const READY: u32 = 0x6529;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let format = Reply::LOCAL.native_format()?;
        let pointers = ["rank_regions", "row_map", "ids", "weights", "scale", "out"].map(|name| json!({"name": name}));
        let scalars = ["ranks", "region_rows", "rows"].map(|name| json!({"name": name, "type": "int32"}));
        // The image manifest's entry (coordinator PROGRAMS.json), minus its object identity.
        let entry = json!({"name": format!("ergo_tp_combine_{}", format.label()),
            "family": "ergo_tp", "op": "ergo_tp_combine", "params": {"max_rows": MAX_ROWS, "format": format.label()},
            "pointers": pointers, "scalars": scalars,
            "geometry": {"width": HIDDEN, "topk": TOPK, "format": format.label(), "eps": NORM_EPS},
            "capacity_rows": MAX_ROWS, "scratch_bytes_at_capacity": {}});
        fixture.register_programs(&library, &[entry.clone()])?;
        fixture.register_reply(&library, 0, READY, b'C')?;
        let path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": [entry]}))?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        // Plain device storage (the stub's default descriptor carries a host flag).
        fixture.configure_device_flags(&library, 0)?;

        library.cuda_set_device(0)?;
        let combine = CoordinatorCombine::load(&programs, Reply::LOCAL)?;
        let rows = 1;
        let alloc = |bytes: usize| library.alloc_device_buffer(bytes.max(256), Tag::transport("ergo/test-combine"));
        let batch = TpCombineBatch {
            ranks: 2, region_rows: rows, rows,
            rank_regions: alloc(2 * 8)?, row_map: alloc(rows * 4)?,
            ids: alloc(rows * TOPK * 4)?, weights: alloc(rows * TOPK * 4)?,
            scale: alloc(EXPERTS * HIDDEN * 4)?, staging: None, out: alloc(rows * HIDDEN * 2)?,
        };
        // SAFETY: the stub's device storage is host memory of at least 256 bytes.
        unsafe { batch.rank_regions.ptr.cast::<u32>().write(READY) };

        // The scheduler thread runs under the head GPU (serve.rs `last.run`).
        library.cuda_set_device(1)?;
        // SAFETY: stub launch; every operand is a live allocation on device 0.
        let refused = unsafe { combine.launch(&batch, std::ptr::null_mut()) }.unwrap_err();
        assert!(refused.to_string().contains("operands reside on CUDA device 0, active CUDA device is 1"),
            "{refused:#}");
        let rank0 = crate::shared::memory::device::Device { library: &library, id: 0 };
        // SAFETY: as above, now with the operand device active.
        rank0.run(|| unsafe { combine.launch(&batch, std::ptr::null_mut()) })?;
        assert_eq!(library.cuda_get_device()?, 1, "the scope restores the scheduler's device");
        Ok(())
    }
}
