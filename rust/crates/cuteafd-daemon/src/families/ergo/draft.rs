//! Ergo's dSpark drafter (#530): the shared block drafter on the head rank,
//! fed by BF16 casts of Ergo's joined F32 residual at `LayerExit` 1/16/31/46/61.
//!
//! Tap site: a layer's attention segment reads its rank's residual through the
//! pre-norm, and that residual is the previous layer's exit after its final
//! reduction and finish (TP2 ranks hold it identically). The cast of
//! `LayerExit(l)` therefore runs at the start of layer `l + 1`'s attention
//! segment on the head rank, before the pre-norm, in the same captured section
//! on decode/verify. Every write to that residual is ordered on the head rank
//! stream (peer pushes land through `peer.wait` on that stream), and the
//! drafter runs on that same stream, so tap producer and consumer share one
//! stream and need no event.
use crate::shared::{
    memory::{
        Tag,
        device::{Allocation, Device},
    },
    prefix::view,
    speculation::{
        block_dspark::DsparkDrafter,
        dflash::{ContextRow, Draft, DraftSeq, InputLaunch, TAP_ROWS, TargetHead},
        target::HiddenTap,
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
pub(crate) use cuteafd_loader::placement::families::ergo::draft::{TAP_LAYERS, draft_batch, matrices};
use std::ffi::c_void;

/// The tap index whose `LayerExit` feeds `layer`'s attention segment: the cast
/// of `LayerExit(layer - 1)` runs before that segment's pre-norm.
pub(crate) fn tap_before(layer: usize) -> Option<usize> {
    let exit = layer.checked_sub(1)?;
    TAP_LAYERS.iter().position(|&tap| tap == exit)
}

/// Which retained tap owner a wave writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TapPlane {
    /// `ergo.draft.taps.prefill[w]`: prefill units and packed prefill of wave `w`.
    Prefill(usize),
    /// `ergo.draft.taps.decode`: the only owner decode/verify graphs capture.
    Decode,
}

/// Fixed admitted tap owners on the head rank: five `[rows, hidden]` BF16
/// planes each, so captured graph pointers never move.
pub(crate) struct TapOwners<'a> {
    prefill: Vec<Allocation<'a>>,
    decode: Allocation<'a>,
    unit_rows: usize,
    decode_rows: usize,
    hidden: usize,
    stream: *mut c_void,
}

impl<'a> TapOwners<'a> {
    pub(crate) fn allocate(device: Device<'a>, stream: *mut c_void, hidden: usize, unit_rows: usize,
        waves: usize, decode_rows: usize) -> Result<Self> {
        let bytes = |rows: usize| rows.checked_mul(TAP_LAYERS.len() * hidden * 2).context("Ergo tap owner overflow");
        let prefill = (0..waves)
            .map(|_| Allocation::new(device, bytes(unit_rows)?, Tag::drafter_workspace("ergo.draft.taps.prefill")))
            .collect::<Result<_>>()?;
        let decode = Allocation::new(device, bytes(decode_rows)?, Tag::drafter_workspace("ergo.draft.taps.decode"))?;
        Ok(Self { prefill, decode, unit_rows, decode_rows, hidden, stream })
    }

    fn owner(&self, plane: TapPlane) -> Result<(Buffer, usize)> {
        match plane {
            TapPlane::Prefill(wave) => Ok((self.prefill.get(wave).context("Ergo tap wave outside admission")?.buffer,
                self.unit_rows)),
            TapPlane::Decode => Ok((self.decode.buffer, self.decode_rows)),
        }
    }

    /// `index`'s plane of `plane`: `[rows, hidden]` BF16.
    fn plane(&self, plane: TapPlane, index: usize) -> Result<(Buffer, usize)> {
        ensure!(index < TAP_LAYERS.len(), "Ergo tap index outside the checkpoint taps");
        let (owner, rows) = self.owner(plane)?;
        let bytes = rows * self.hidden * 2;
        Ok((view(owner, index * bytes, bytes)?, rows))
    }

    /// BF16 RNE cast of `rows` rows of the joined F32 `residual` into tap `index`.
    pub(crate) fn cast(&self, library: &NativeLibrary, plane: TapPlane, index: usize, residual: Buffer, rows: usize,
        stream: *mut c_void) -> Result<()> {
        ensure!(stream == self.stream, "Ergo taps are produced on the drafter's stream");
        let (dst, capacity) = self.plane(plane, index)?;
        ensure!((1..=capacity).contains(&rows), "Ergo tap rows {rows} outside owner capacity {capacity}");
        let count = rows * self.hidden;
        // SAFETY: both spans are retained device owners on this stream's device;
        // the residual's producers are ordered earlier on this stream.
        unsafe { library.cuda_f32_to_bf16_async(view(residual, 0, count * 4)?, dst, count, stream) }
    }

    /// The five `LayerExit` taps of `plane`, in checkpoint order.
    pub(crate) fn taps(&self, plane: TapPlane) -> Result<Vec<HiddenTap>> {
        TAP_LAYERS.iter().enumerate().map(|(index, &layer)| {
            let (buffer, rows) = self.plane(plane, index)?;
            Ok(HiddenTap { site: cuteafd_core::TapSite::LayerExit(layer), ptr: buffer.ptr.cast_const(), rows,
                hidden: self.hidden, stride: self.hidden, stream: self.stream })
        }).collect()
    }
}

/// Draft-input staging on the embedding rank (GPU 0): token IDs, the F32
/// embedding rows and, on TP2, the BF16 rows a peer copy lands on the head
/// rank. `produced` orders the peer copy after the gather; `consumed` orders
/// the next gather after the copy. No host waits.
pub(crate) struct InputOwners<'a> {
    pub ids: Allocation<'a>,
    pub rows: Allocation<'a>,
    pub peer: Option<PeerInput<'a>>,
}

pub(crate) struct PeerInput<'a> {
    pub bf16: Allocation<'a>,
    pub produced: crate::shared::memory::device::Event<'a>,
    pub consumed: crate::shared::memory::device::Event<'a>,
}

impl<'a> InputOwners<'a> {
    pub(crate) fn allocate(embedding: Device<'a>, home: Device<'a>, rows: usize, hidden: usize) -> Result<Self> {
        let ids = Allocation::new(embedding, (rows * 4).max(256), Tag::drafter_workspace("ergo.draft.input.ids"))?;
        let f32 = Allocation::new(embedding, rows * hidden * 4, Tag::drafter_workspace("ergo.draft.input.f32"))?;
        let peer = (embedding.id != home.id).then(|| -> Result<_> {
            Ok(PeerInput {
                bf16: Allocation::new(embedding, rows * hidden * 2, Tag::drafter_workspace("ergo.draft.input.bf16"))?,
                produced: crate::shared::memory::device::Event::new(embedding)?,
                consumed: crate::shared::memory::device::Event::new(home)?,
            })
        }).transpose()?;
        Ok(Self { ids, rows: f32, peer })
    }
}

/// Ergo's drafter-side owners the mounted ranks write: tap planes on the
/// head rank and input staging on the embedding rank.
pub(crate) struct MountedDraft<'a> {
    pub taps: TapOwners<'a>,
    pub input: InputOwners<'a>,
}

/// Split committed rows into `≤ TAP_ROWS` source spans: each is captured into
/// the drafter's tap staging at row 0 and appended with rows rebased to it.
pub(crate) fn tap_slices(rows: &[ContextRow]) -> Result<Vec<(usize, usize, Vec<ContextRow>)>> {
    let mut slices: Vec<(usize, usize, Vec<ContextRow>)> = Vec::new();
    let mut last = None;
    for row in rows {
        ensure!(last.is_none_or(|last| row.tap_row > last), "Ergo draft tap rows are not ascending");
        last = Some(row.tap_row);
        match slices.last_mut() {
            Some((first, n, rebased)) if row.tap_row - *first < TAP_ROWS => {
                *n = row.tap_row - *first + 1;
                rebased.push(ContextRow { tap_row: row.tap_row - *first, ..*row });
            }
            _ => slices.push((row.tap_row, 1, vec![ContextRow { tap_row: 0, ..*row }])),
        }
    }
    Ok(slices)
}

/// The drafter operations Ergo's scheduler hooks call (`DsparkDrafter` in serving).
pub(crate) trait Drafter {
    /// Capture `rows`' target taps from `taps` and append them to the draft context.
    fn append(&self, taps: &[HiddenTap], rows: &[ContextRow]) -> Result<()>;
    /// One draft step of at most the admitted draft batch.
    fn draft(&self, sequences: &[DraftSeq], input: &InputLaunch<'_>, head: TargetHead<'_>) -> Result<Vec<Draft>>;
    /// Drop the slot's unaccepted context (cancel or release).
    fn discard(&self, slot: usize) -> Result<()>;
    /// Drafted tokens per step (every block row predicts one).
    fn depth(&self) -> usize;
    /// Diagnostic (`ergo-golden --draft-oracle`): append host BF16 tap rows,
    /// `[n, taps * hidden]` in checkpoint order, at `rows` (`tap_row < n`).
    fn append_host(&self, taps: &[u8], rows: &[ContextRow]) -> Result<()>;
    /// Diagnostic: the last draft step's final-norm rows, `[sequences * block, hidden]` BF16.
    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>>;
}

impl Drafter for DsparkDrafter<'_> {
    fn append(&self, taps: &[HiddenTap], rows: &[ContextRow]) -> Result<()> {
        for (first, n, rebased) in tap_slices(rows)? {
            // SAFETY: the tap owners are retained admitted buffers produced on
            // the drafter's stream; validation runs before any copy.
            unsafe { self.capture_target_taps(taps, first, n, 0)? };
            self.update(&rebased)?;
        }
        Ok(())
    }
    fn draft(&self, sequences: &[DraftSeq], input: &InputLaunch<'_>, head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_device_with(sequences, input, head)
    }
    fn discard(&self, slot: usize) -> Result<()> {
        self.discard_context(slot)
    }
    fn depth(&self) -> usize {
        self.cfg.drafts()
    }
    fn append_host(&self, taps: &[u8], rows: &[ContextRow]) -> Result<()> {
        let pitch = TAP_LAYERS.len() * self.cfg.hidden * 2;
        let n = taps.len() / pitch;
        ensure!(taps.len() == n * pitch && (1..=TAP_ROWS).contains(&n), "Ergo host taps are not [1..={TAP_ROWS}] rows");
        ensure!(rows.iter().all(|row| row.tap_row < n), "Ergo host tap rows outside the supplied taps");
        self.put_taps(taps)?;
        self.update(rows)
    }
    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
        DsparkDrafter::last_hidden(self, sequences)
    }
}

/// `ergo-golden --dump-taps`: every `LayerExit` tap row the drafter appends,
/// by absolute position, read back on the tap stream before the append
/// consumes it.
pub(crate) struct TapRecord {
    hidden: usize,
    device_id: i32,
    /// Per checkpoint tap, `[positions, hidden]` BF16.
    layers: std::cell::RefCell<Vec<Vec<u8>>>,
    filled: std::cell::RefCell<Vec<bool>>,
}

impl TapRecord {
    pub(crate) fn new(positions: usize, hidden: usize, device_id: i32) -> Self {
        Self {
            hidden,
            device_id,
            layers: std::cell::RefCell::new(vec![vec![0; positions * hidden * 2]; TAP_LAYERS.len()]),
            filled: std::cell::RefCell::new(vec![false; positions]),
        }
    }

    /// Copy `rows` of `taps` (one tap per checkpoint layer) into the record.
    fn capture(&self, library: &NativeLibrary, taps: &[HiddenTap], rows: &[ContextRow]) -> Result<()> {
        ensure!(taps.len() == TAP_LAYERS.len(), "Ergo tap record takes the checkpoint's {} taps", TAP_LAYERS.len());
        let (Some(first), Some(last)) = (rows.iter().map(|r| r.tap_row).min(), rows.iter().map(|r| r.tap_row).max())
        else { return Ok(()) };
        let row_bytes = self.hidden * 2;
        let mut layers = self.layers.borrow_mut();
        let mut filled = self.filled.borrow_mut();
        for row in rows {
            ensure!(row.position < filled.len(), "Ergo tap record position {} outside {}", row.position, filled.len());
        }
        for (tap, layer) in taps.iter().zip(layers.iter_mut()) {
            ensure!(tap.hidden == self.hidden && tap.stride >= tap.hidden && last < tap.rows,
                "Ergo tap record row {last} outside tap {:?} of {} rows", tap.site, tap.rows);
            let pitch = tap.stride * 2;
            let bytes = (last - first) * pitch + row_bytes;
            let mut host = vec![0u8; bytes];
            let src = Buffer {
                ptr: tap.ptr.cast_mut().cast::<u8>().wrapping_add(first * pitch).cast(),
                bytes,
                device_id: self.device_id,
                ..Buffer::default()
            };
            // SAFETY: the tap is a retained admitted owner whose rows were produced on
            // `tap.stream`; the span lies inside its `rows * stride` extent.
            unsafe { library.copy_d2h(&mut host, src, tap.stream)? };
            for row in rows {
                layer[row.position * row_bytes..][..row_bytes]
                    .copy_from_slice(&host[(row.tap_row - first) * pitch..][..row_bytes]);
            }
        }
        for row in rows {
            filled[row.position] = true;
        }
        Ok(())
    }

    /// Tap `index`'s rows `[positions, hidden]` BF16, refusing a gap.
    pub(crate) fn layer(&self, index: usize) -> Result<Vec<u8>> {
        let missing = self.filled.borrow().iter().position(|filled| !filled);
        ensure!(missing.is_none(), "Ergo tap record has no row at position {}", missing.unwrap_or(0));
        self.layers.borrow().get(index).cloned().context("Ergo tap record index outside the checkpoint taps")
    }

    /// Writes `layerNN.bin` for each checkpoint tap (glmf-golden's tap file layout).
    pub(crate) fn write(&self, dir: &std::path::Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        for (index, layer) in TAP_LAYERS.iter().enumerate() {
            std::fs::write(dir.join(format!("layer{layer:02}.bin")), self.layer(index)?)?;
        }
        Ok(())
    }
}

/// The serving drafter with every appended tap row also captured in a [`TapRecord`].
pub(crate) struct Recording<'d> {
    pub inner: std::rc::Rc<dyn Drafter + 'd>,
    pub record: std::rc::Rc<TapRecord>,
    pub library: &'d NativeLibrary,
}

impl Drafter for Recording<'_> {
    fn append(&self, taps: &[HiddenTap], rows: &[ContextRow]) -> Result<()> {
        self.record.capture(self.library, taps, rows)?;
        self.inner.append(taps, rows)
    }
    fn draft(&self, sequences: &[DraftSeq], input: &InputLaunch<'_>, head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.inner.draft(sequences, input, head)
    }
    fn discard(&self, slot: usize) -> Result<()> {
        self.inner.discard(slot)
    }
    fn depth(&self) -> usize {
        self.inner.depth()
    }
    fn append_host(&self, taps: &[u8], rows: &[ContextRow]) -> Result<()> {
        self.inner.append_host(taps, rows)
    }
    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
        self.inner.last_hidden(sequences)
    }
}

/// Round-to-nearest-even BF16 bits of `value` (NaNs stay quiet NaNs), as the
/// device cast `f32_to_bf16` rounds.
pub(crate) fn bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// The drafter's mask row (`mask_token_id`) from Ergo's F32 embedding row, BF16 RNE.
pub(crate) fn mask_row(f32_row: &[u8]) -> Result<Vec<u8>> {
    ensure!(f32_row.len() % 4 == 0, "Ergo mask row is not F32");
    Ok(f32_row.chunks_exact(4)
        .flat_map(|v| bf16_rne(f32::from_le_bytes([v[0], v[1], v[2], v[3]])).to_le_bytes())
        .collect())
}

/// The draft request a launch admits, mirrored by the loader's owners.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftArgs<'p> {
    pub snapshot: &'p std::path::Path,
    pub kv_cache: cuteafd_core::GqaPlaneKvLayout,
    pub fp8: bool,
}

/// Load the whole drafter on `device` (the head rank) into its own weight
/// arena, with paged draft storage over the served context and its window.
/// Every program, weight, plane and scratch allocation lands on the head
/// rank whatever device earlier startup left current (TP2: GPU 1); the
/// ambient device is restored on success and on error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load<'a>(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>,
    device: Device<'a>, stream: *mut c_void, args: DraftArgs<'_>, owners: &cuteafd_loader::placement::families::ergo::draft::DraftOwners,
    slots: usize, context: usize, target_tokens: usize, mask: Vec<u8>) -> Result<DsparkDrafter<'a>> {
    device.run(|| load_on_home(library, programs, device, stream, args, owners, slots, context, target_tokens, mask))
}

/// [`load`]'s body; it refuses to run unless the head rank is current.
#[allow(clippy::too_many_arguments)]
fn load_on_home<'a>(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>,
    device: Device<'a>, stream: *mut c_void, args: DraftArgs<'_>, owners: &cuteafd_loader::placement::families::ergo::draft::DraftOwners,
    slots: usize, context: usize, target_tokens: usize, mask: Vec<u8>) -> Result<DsparkDrafter<'a>> {
    let current = library.cuda_get_device()?;
    ensure!(current == device.id, "Ergo drafter must load on its head rank GPU {}, not current GPU {current}", device.id);
    use crate::shared::{fp8_linear::{Fp8Rows, Fp8Scales}, memory::weight_arena::DeviceWeightArena,
        speculation::block_dspark};
    use cuteafd_loader::formats::block_dspark::{BlockDsparkConfig, DraftStorage};
    let matrices = matrices(args.fp8);
    let config = BlockDsparkConfig::read(args.snapshot)?;
    let window = config.window.context("Ergo dSpark declares a sliding window")?;
    let mut requests = DsparkDrafter::arena_requests(args.snapshot, matrices, device.id)?;
    let layout = cuteafd_loader::serving_capacity::WeightArenaLayout::new(format!("ergo/dspark/gpu{}", device.id),
        requests.remove(&device.id).context("Ergo dSpark arena lacks the head rank")?)?;
    ensure!(layout.bytes() as u64 == owners.weights,
        "Ergo dSpark weight arena {} B differs from admitted ergo.draft.weights {} B", layout.bytes(), owners.weights);
    // The admitted load-stage transients follow the route `load_alone` takes.
    use crate::shared::experts::rtx::push::PushPolicy;
    use cuteafd_loader::placement::families::ergo::draft::DraftLoad;
    let pushed = PushPolicy::for_snapshot(args.snapshot)? == PushPolicy::Required;
    ensure!(pushed == matches!(owners.load, DraftLoad::Push { .. }),
        "Ergo dSpark load route differs from its admitted ergo.draft.load owners");
    let arena = DeviceWeightArena::new(device, layout,
        cuteafd_core::memory_layout::ArenaTag::drafter_weights("ergo.draft.weights"))?;
    let drafter = crate::shared::experts::rtx::push::load_alone(args.snapshot, &[device], || {
        let tensors = if crate::shared::experts::rtx::dense::is_recording() {
            Default::default()
        } else {
            let tensors = block_dspark::prefetch(args.snapshot).join()
                .map_err(|_| anyhow::anyhow!("Ergo draft loader panicked"))??;
            let prefetched = tensors.values().map(|bytes| bytes.len() as u64).sum::<u64>();
            ensure!(matches!(owners.load, DraftLoad::Mount { prefetch, .. } if prefetch == prefetched),
                "Ergo dSpark prefetched {prefetched} B differ from admitted ergo.draft.load.prefetch");
            tensors
        };
        DsparkDrafter::load_storage_with(library, programs, crate::shared::speculation::dflash::TargetProjection::Native,
            args.snapshot, tensors, stream, slots, draft_batch(slots), mask, matrices, Fp8Scales::Amax,
            Fp8Rows::W8a16, target_tokens, args.kv_cache,
            DraftStorage::Paged { context_limit: context, window: Some(window) },
            |id, name, bytes| {
                ensure!(id == device.id, "Ergo dSpark weight {name} requested on GPU {id}, not {}", device.id);
                arena.view(name, bytes)
            })
    })?;
    drafter.prepare_workspace()?;
    ensure!(drafter.stream_raw() == stream, "Ergo drafter stream differs from the head rank stream");
    Ok(drafter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taps_fire_before_the_attention_after_each_tapped_exit() {
        let fired: Vec<_> = (0..64).filter_map(|layer| tap_before(layer).map(|index| (layer, index))).collect();
        assert_eq!(fired, [(2, 0), (17, 1), (32, 2), (47, 3), (62, 4)]);
        assert_eq!(tap_before(0), None);
        assert_eq!(tap_before(1), None);
    }

    #[test]
    fn bf16_cast_rounds_to_nearest_even_and_keeps_nan_quiet() {
        assert_eq!(bf16_rne(1.0), 0x3f80);
        // Halfway cases round to the even mantissa.
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_7fff)), 0x3f80);
        assert_eq!(bf16_rne(-2.5), 0xc020);
        assert_eq!(bf16_rne(f32::INFINITY), 0x7f80);
        assert_eq!(bf16_rne(f32::from_bits(0x7f80_0001)), 0x7fc0);
        let row = mask_row(&[1.0f32, -0.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        assert_eq!(row, [0x80, 0x3f, 0x00, 0x80]);
        assert!(mask_row(&[0; 3]).is_err());
    }

    /// Review #1482 B3: the TP2 drafter loads in the head rank's device scope
    /// (ambient GPU 0, home GPU 1), restores the ambient device after an error,
    /// and the inner load refuses to run on any other current device.
    #[test]
    fn tp2_drafter_load_runs_on_the_head_rank_and_restores_the_ambient_device() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let programs = library.programs()?;
        let home = Device { library: &library, id: 1 };
        let missing = tempfile::tempdir()?;
        let args = DraftArgs { snapshot: missing.path(), kv_cache: cuteafd_core::GqaPlaneKvLayout::Fp8, fp8: false };
        let owners = cuteafd_loader::placement::families::ergo::draft::DraftOwners {
            home: 1, weights: 0, kv_planes: Vec::new(), page_tables: 0, workspace: Vec::new(), landing: 0,
            staging: Vec::new(), taps_prefill: Vec::new(), taps_decode: 0, input: Vec::new(), input_upload: 0,
            load: cuteafd_loader::placement::families::ergo::draft::DraftLoad::Mount {
                prefetch: 0, sources: Vec::new(), upload: 0 },
        };
        library.cuda_set_device(0)?;
        // Scoped: the head-rank check passes and the load fails later, on the empty snapshot.
        let error = load(&library, &programs, home, std::ptr::null_mut(), args, &owners, 1, 1024, 1024, Vec::new())
            .err().context("an empty snapshot cannot load")?;
        assert!(!format!("{error:#}").contains("head rank GPU"), "{error:#}");
        assert_eq!(library.cuda_get_device()?, 0, "the ambient device is restored after an error");
        // Unscoped: the body refuses before touching anything.
        let error = load_on_home(&library, &programs, home, std::ptr::null_mut(), args, &owners, 1, 1024, 1024,
            Vec::new()).err().context("an unscoped load must refuse")?;
        assert!(format!("{error:#}").contains("must load on its head rank GPU 1, not current GPU 0"), "{error:#}");
        assert_eq!(library.cuda_get_device()?, 0);
        Ok(())
    }

    #[test]
    fn tap_record_refuses_gaps_and_writes_each_tap_layer() -> Result<()> {
        let record = TapRecord::new(4, 8, 0);
        assert!(record.layer(0).is_err(), "an unfilled record has gaps");
        assert!(record.write(tempfile::tempdir()?.path()).is_err());
        record.filled.borrow_mut()[..3].iter_mut().for_each(|f| *f = true);
        assert!(record.layer(0).is_err(), "one missing position still refuses");
        record.filled.borrow_mut()[3] = true;
        assert!(record.layer(TAP_LAYERS.len()).is_err(), "index past the checkpoint taps");
        assert_eq!(record.layer(0)?.len(), 4 * 8 * 2);
        let dir = tempfile::tempdir()?;
        record.write(dir.path())?;
        for layer in TAP_LAYERS {
            assert_eq!(std::fs::read(dir.path().join(format!("layer{layer:02}.bin")))?.len(), 64);
        }
        Ok(())
    }

    #[test]
    fn tap_slices_rebase_kept_rows_and_split_at_the_staging_capacity() {
        let row = |tap_row, position| ContextRow { tap_row, slot: 3, position };
        // Verify: kept rows of two sequences, rejected rows dropped.
        let kept = [row(0, 10), row(1, 11), ContextRow { tap_row: 9, slot: 5, position: 40 }];
        let slices = tap_slices(&kept).unwrap();
        assert_eq!(slices.len(), 1);
        assert_eq!((slices[0].0, slices[0].1), (0, 10));
        assert_eq!(slices[0].2.iter().map(|r| r.tap_row).collect::<Vec<_>>(), [0, 1, 9]);
        // A 2752-row prefill unit: two captures of at most 2048 rows.
        let unit: Vec<_> = (0..2752).map(|r| row(r, 100 + r)).collect();
        let slices = tap_slices(&unit).unwrap();
        assert_eq!(slices.iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), [(0, 2048), (2048, 704)]);
        assert_eq!(slices[1].2[0].tap_row, 0);
        assert_eq!(slices[1].2[0].position, 2148);
        assert!(slices.iter().all(|s| s.2.len() == s.1));
        assert!(tap_slices(&[row(4, 0), row(4, 1)]).is_err());
        assert!(tap_slices(&[]).unwrap().is_empty());
    }
}
