//! One coordinator rank's resident Muse state, loaded after admission in the
//! order admission charged it (weights, KV, the rotary table, the lane, the
//! K6 scratch), every owner bound to the rank's device. The rank's bound
//! programs come from the caller's per-device `Programs` (which own the
//! loaded modules and outlive this state). `RankResources::device` lends the
//! device layer (`RankDevice`) its view for one step.
use super::{core::CorePrograms, device::{RankDevice, RankPrograms, StepPlanes, Tp2Ops}, lane::Lane, step::StepMetadata,
    storage::RankKv, weights::{load_rank, GlobalWeights, LayerWeights}};
use crate::shared::memory::{device::{Allocation, DeviceOwner}, Tag};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::muse_spark::lane::{StepTables, BMS_STAGING_PLANE, STEP_HEADER_BYTES, STEP_HEADER_PLANE};
use crate::shared::bms_kernels::{bind_seals, PreparedProgramSealer, PreparedRankSealer, SealLayer, SealOwner, SealPrograms};
use crate::shared::{memory::device::Device, rope::{RotaryTables, Table}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::Programs;
use cuteafd_loader::families::muse_spark::{lane::LanePlanes, MuseSparkConfig};
use cuteafd_loader::placement::{families::muse_spark::{self as shared, AdmittedMuse}, Placement};
use std::{ffi::c_void, rc::Rc};

/// What one rank's load needs from startup.
pub(crate) struct RankLoad<'c, 'a> {
    pub arena: &'c crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
    pub cfg: &'c MuseSparkConfig,
    pub checkpoint: &'c cuteafd_loader::plan::Checkpoint,
    pub built: &'c AdmittedMuse,
    pub placement: &'c Placement,
    pub rank: usize,
    pub stream: *mut c_void,
    /// Active sequence slots (each owns its sliding rings).
    pub slots: u64,
    /// Resolved per-lane decode/verify row budget (`DECODE_ROWS`, 1..=128).
    pub decode_rows: usize,
    /// Prefill unit rows and waves in flight (the lane's span).
    pub unit_rows: usize,
    pub waves: usize,
    pub span_rows: usize,
    /// The context the rotary table was admitted at (the request's `context`).
    pub context: u64,
}

pub(crate) struct RankResources<'a> {
    pub device: Device<'a>,
    pub programs: RankPrograms<'a>,
    pub core: CorePrograms<'a>,
    pub layers: Vec<LayerWeights<'a>>,
    /// Startup-only rank binding; declared before KV so it drops first if not
    /// yet transferred to the backend's all-rank prepared owner.
    pub bms_sealer: Option<PreparedRankSealer<'a>>,
    pub kv: RankKv<'a>,
    pub lane: Lane<'a>,
    /// Dedicated per-rank attention split-K scratch sized by `decode_rows`.
    pub attention_scratch: Allocation<'a>,
    rope: Rc<Table<'a>>,
    _rotary: RotaryTables<'a>,
    pub tp2: Option<Tp2Ops<'a>>,
    pub ranks: usize,
    pub rank: usize,
    pub wire_grid: crate::shared::launch_grid::Fp8QuantizeGrid,
    pub step: StepStorage<'a>,
    pub globals: GlobalWeights<'a>,
    /// Head rank: F32 rows at the selected head's stored width, then the
    /// softcapped logits trimmed to the vocabulary (`lane::head_planes_for_rows`).
    pub head: Option<(Allocation<'a>, Allocation<'a>)>,
    pub decode_rows: usize,
    // Handle before its retained workspace: destruction must not outlive scratch.
    pub native_head: Option<DeviceOwner<'a, cuteafd_ffi::programs::VocabularyHead<'a>>>,
    _head_workspace: Option<Allocation<'a>>,
    head_stream: *mut c_void,
}

/// The step metadata planes beyond the lane (`StepTables`, as admitted).
pub(crate) struct StepStorage<'a> {
    owner: Allocation<'a>,
    pub tables: StepTables,
}

fn at(base: Buffer, offset: usize, bytes: usize) -> Buffer {
    Buffer { ptr: base.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..base }
}

pub(crate) fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data integers, read as their in-memory bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

impl<'a> StepStorage<'a> {
    pub(crate) fn allocate(device: Device<'a>, tables: StepTables) -> Result<Self> {
        Ok(Self { owner: Allocation::new(device, tables.bytes(), Tag::workspace("muse/step-metadata"))?, tables })
    }

    /// The whole planes of `bank`, by name.
    fn bank(&self, bank: usize) -> Result<std::collections::BTreeMap<&'static str, Buffer>> {
        ensure!(bank < self.tables.banks(), "Muse step bank {bank} of {}", self.tables.banks());
        let base = self.tables.bank_offset(bank);
        Ok(self.tables.planes(bank).into_iter().map(|(name, at, bytes)| (name, self::at(self.owner.buffer, base + at, bytes)))
            .collect())
    }

    /// Upload one step's metadata into `bank` (a prefill unit's slot bank, or
    /// the decode bank) on `stream`, ordered after earlier readers of that bank
    /// and outside capture, and return the planes the layers read.
    pub(crate) fn upload(&self, library: &cuteafd_ffi::NativeLibrary, bank: usize, meta: &StepMetadata,
        prefill: bool, wave: super::experts::WaveStep, stream: *mut c_void) -> Result<StepPlanes> {
        let rows = meta.positions.len();
        ensure!(prefill == (bank != self.tables.decode_bank()), "Muse prefill units use slot banks, decode its own");
        let planes = self.bank(bank)?;
        ensure!(rows <= self.tables.rows && meta.page_table.len() * 4 <= planes["page_table"].bytes
            && meta.table_stride <= self.tables.stride, "Muse step of {rows} rows exceeds its admitted metadata");
        let step_slots = meta.step_slots();
        ensure!(self.tables.bms_staging == meta.staging_slots.is_some(),
            "Muse step BMS staging slots differ from the admitted tables");
        let staging = meta.staging_slots.as_deref().map(|slots| (BMS_STAGING_PLANE, bytes_of(slots)));
        for (name, source) in [("positions", bytes_of(&meta.positions)), ("ring_slots", bytes_of(&meta.ring_slots)),
            ("seq_first", bytes_of(&meta.seq_first)), ("page_slots", bytes_of(&meta.page_slots)),
            ("step_slots", bytes_of(&step_slots)), ("page_table", bytes_of(&meta.page_table))].into_iter().chain(staging) {
            // SAFETY: fixed admitted destinations of this device; every reader of the
            // bank is ordered on `stream`; the ordered upload retains its own staging.
            unsafe { library.copy_h2d_ordered(planes[name], source, stream)?; }
        }
        let rows_of = |name: &str, width: usize| Buffer { bytes: rows * width, ..planes[name] };
        let step = StepPlanes { rows, positions: rows_of("positions", 8), ring_slots: rows_of("ring_slots", 8),
            seq_first: rows_of("seq_first", 4), page_slots: rows_of("page_slots", 8), step_slots: rows_of("step_slots", 8),
            page_table: Buffer { bytes: meta.page_table.len() * 4, ..planes["page_table"] },
            table_stride: meta.table_stride, prefill, wave,
            trace: crate::shared::activation_trace::RowTrace::select(&meta.positions, prefill)?,
            segments: meta.segments.clone(), staging_slots: staging.map(|_| rows_of(BMS_STAGING_PLANE, 4)), seals: None,
            capacity: if prefill { rows } else { self.tables.decode_rows } };
        step.check(meta)?;
        Ok(step)
    }

    /// The decode bank's owner-backed `DecodeStepHeader`: its first word is the
    /// stable `*d_live_rows` address bucketed decode sections capture (#649).
    pub(crate) fn header(&self) -> Result<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        let plane = self.bank(self.tables.decode_bank())?[STEP_HEADER_PLANE];
        ensure!(plane.bytes == STEP_HEADER_BYTES, "Muse step header plane differs from the decode step ABI");
        cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(plane)
    }

    /// Orders `header` on `stream` before every later launch of the step. The next
    /// step's upload is ordered after this step's sections on the same stream, so a
    /// replay never reads another step's live count.
    pub(crate) fn upload_header(&self, library: &cuteafd_ffi::NativeLibrary, header: &cuteafd_ffi::DecodeStepHeader,
        stream: *mut c_void) -> Result<()> {
        let plane = self.header()?.buffer();
        // SAFETY: the rank's admitted plane on this device; every reader is ordered on
        // `stream`, and the ordered upload retains its own staging.
        unsafe { library.copy_h2d_ordered(plane, header.as_bytes(), stream) }
    }
}

impl<'a> RankResources<'a> {
    pub(crate) fn load(device: Device<'a>, programs: &'a Programs<'a>, load: RankLoad<'_, 'a>) -> Result<Self> {
        let RankLoad { cfg, checkpoint, built, placement, rank, slots, decode_rows, unit_rows, waves, span_rows, context, arena, stream } = load;
        let tables = shared::step_tables(unit_rows, usize::try_from(slots)?, context, waves, built.cache.full_format)?;
        let ranks = built.layouts.first().map_or(0, Vec::len);
        ensure!(rank < ranks && placement.items.len() == ranks, "Muse rank {rank} of {ranks} placement ranks");
        let library = device.library;
        let actual_core = cuteafd_loader::families::muse_spark::core::CoreInventory::from_checkpoint(cfg, checkpoint)?;
        let actual_native = (0..cfg.layers).map(|layer|
            cuteafd_loader::families::muse_spark::weight_layout::LayerLayout::ranks(cfg, layer, ranks, &actual_core))
            .collect::<Result<Vec<_>>>()?.into_iter().flat_map(|layouts| layouts[rank].native.values()
                .cloned().map(cuteafd_loader::families::muse_spark::weight_layout::NativeRequest::new)
                .collect::<Vec<_>>()).collect::<Vec<_>>();
        built.projections.get(rank).context("Muse rank projections")?
            .validate_native_owners(&actual_native, unit_rows)?;
        let actual_global = cuteafd_loader::families::muse_spark::weight_layout::GlobalLayout::new(cfg, &actual_core)?;
        let expected_head = if rank + 1 == ranks { actual_global.head_native.as_ref() } else { None };
        ensure!(built.projections[rank].native_head.as_ref() == expected_head,
            "Muse native head ownership differs from admission");
        // Programs before any allocation: a missing export refuses here.
        let bound = device.run(|| RankPrograms::bind_with_formats(programs, ranks, built.cache.full_format, built.cache.sliding_format))?;
        let bms = cuteafd_loader::families::muse_spark::cache::MuseBmsPlan::new(cfg, &built.cache, usize::try_from(slots)?,
            decode_rows, unit_rows, span_rows)?;
        let seal = bms.map(|plan| bind_bms_seal(device, programs, &built.cache, seal_owner(cfg, &built.cache, plan)?))
            .transpose()?;
        let core = CorePrograms::load(programs, device, built.projections.get(rank).context("Muse rank projections")?)?;
        let layers = load_rank(device, cfg, checkpoint, &built.layouts, rank, arena)?;
        let kv = RankKv::allocate(device, cfg, &built.cache, placement, rank, slots, decode_rows, unit_rows, span_rows)?;
        let bms_sealer = seal.map(|program| rank_sealer(device, stream, program, &kv)).transpose()?;
        let plan = shared::rope_tables(cfg, context)?;
        let recipe = *plan.recipes.first().context("Muse rotary plan has no recipe")?;
        let rotary = RotaryTables::load(device, programs, plan, "muse_", u64::MAX, &[])?;
        let rope = rotary.get(recipe)?;
        let lane = Lane::allocate(device, &LanePlanes::with_sliding_format(cfg, ranks, unit_rows, waves, built.cache.sliding_format)?)?;
        let attention_scratch_bytes = cuteafd_loader::families::muse_spark::lane::attention_scratch_for_formats(
            cfg, ranks, decode_rows, built.cache.full_format, built.cache.sliding_format)?;
        let required_full_scratch = cuteafd_loader::families::muse_spark::lane::attention_scratch_bytes(
            cfg.heads / ranks, decode_rows, bound.full_decode_splits().max_splits)?;
        let required_swa_scratch = cuteafd_loader::families::muse_spark::lane::attention_scratch_bytes(
            cfg.heads / ranks, decode_rows, bound.swa_decode_splits().max_splits)?;
        ensure!(attention_scratch_bytes >= required_full_scratch.max(required_swa_scratch),
            "Muse attention scratch {attention_scratch_bytes} B below bound decode requirement {}",
            required_full_scratch.max(required_swa_scratch));
        let attention_scratch = Allocation::new(device, attention_scratch_bytes,
            Tag::workspace("muse/attention-scratch"))?;
        let tp2 = (ranks == 2).then(|| -> Result<Tp2Ops<'a>> {
            Ok(Tp2Ops { narrow: library.f32_bf16_narrow()? })
        }).transpose()?;
        let step = StepStorage::allocate(device, tables)?;
        let global_layout = cuteafd_loader::families::muse_spark::weight_layout::GlobalLayout::new(cfg, &actual_core)?;
        let globals = GlobalWeights::load(device, checkpoint, &global_layout, rank, ranks, arena)?;
        let has_head = globals.head.is_some() || globals.head_bf16.is_some() || globals.head_native.is_some();
        let head = if has_head {
            let (stored, trimmed) = cuteafd_loader::families::muse_spark::lane::head_planes_for_rows(
                decode_rows, globals.stored_head_outputs(cfg.vocab_size), cfg.vocab_size)?;
            Some((Allocation::new(device, stored, Tag::workspace("muse/head-logits"))?,
                Allocation::new(device, trimmed, Tag::workspace("muse/head-logits"))?))
        } else { None };
        let head_workspace = globals.head_bf16.as_ref().map(|_| Allocation::new(device,
            cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE, Tag::workspace("muse/head-workspace"))).transpose()?;
        let native_head = head_workspace.as_ref().map(|workspace| device.own(|| {
            // SAFETY: the rank retains this device's admitted workspace beyond the handle.
            unsafe { library.vocabulary_head_rows(workspace.buffer.ptr, u32::try_from(cfg.hidden)?,
                u32::try_from(cuteafd_loader::families::muse_spark::lane::HEAD_ROWS)?,
                u32::try_from(cfg.vocab_size)?, crate::shared::target_head::TargetHead::configured().native_mode()) }
        })).transpose()?;

        let wire_grid = crate::shared::launch_grid::Fp8QuantizeGrid::new(device.run(|| library.sm_count())?, None)?;
        Ok(Self { device, programs: bound, core, layers, kv, lane, attention_scratch, rope, _rotary: rotary, tp2, ranks, rank, wire_grid, step,
            globals, head, decode_rows, bms_sealer, native_head, _head_workspace: head_workspace, head_stream: stream })
    }

    pub(crate) fn check_head_stream(&self, stream: *mut c_void) -> Result<()> {
        check_head_stream(self.head_stream, stream)
    }

    /// The device layer's view of this rank for one step on `stream`.
    pub(crate) fn device<'w>(&'w self, cfg: &'w MuseSparkConfig, stream: *mut c_void) -> RankDevice<'a, 'w> {
        self.device_with(cfg, stream, &self.lane.views)
    }

    /// The same view over `lane` (a prefill unit's slot views, `LaneViews::slot`).
    pub(crate) fn device_with<'w>(&'w self, cfg: &'w MuseSparkConfig, stream: *mut c_void, lane: &'w super::lane::LaneViews)
        -> RankDevice<'a, 'w> {
        RankDevice { library: self.device.library, cfg, programs: &self.programs, core: &self.core,
            layers: &self.layers, lane, attention_scratch: self.attention_scratch.buffer, rope: self.rope.buffers(), kv: &self.kv.layers,
            ranks: self.ranks, rank: self.rank, tp2: self.tp2.as_ref(), wire_grid: self.wire_grid, stream, graphs: None,
            sealer: None }
    }
}

/// The seal owner one rank's BMS pages and staging have: one `[K|V]` row record of the rank's
/// KV heads per token, so every BMS layer seals one row page with the one export pair the
/// rank binds. Checked against the loader's plan.
pub(crate) fn seal_owner(cfg: &MuseSparkConfig, cache: &cuteafd_loader::families::muse_spark::cache::MuseCacheLayout,
    plan: cuteafd_loader::families::muse_spark::cache::MuseBmsPlan) -> Result<SealOwner> {
    let owner = SealOwner::Rows { layout: plan.layout, kv_heads: cfg.kv_heads / cache.ranks, k_dim: cfg.head_dim,
        v_dim: cfg.head_dim };
    let geometry = owner.geometry();
    ensure!(geometry.page == plan.page && geometry.channels == plan.channels, "Muse BMS plan differs from its seal geometry");
    Ok(owner)
}

/// Bind this rank's two seal programs after checking their exported geometry, before any
/// allocation.
fn bind_bms_seal<'a>(device: Device<'a>, programs: &'a Programs<'a>,
    cache: &cuteafd_loader::families::muse_spark::cache::MuseCacheLayout, owner: SealOwner) -> Result<SealPrograms<'a>> {
    let bms = cache.full_format.bms_layout().context("Muse BMS plan without a BMS format")?;
    bind_seals(device, programs, super::programs::prefix(cache.ranks)?, bms.program_suffix(), owner)
}

/// The seal layers of a rank, in BMS layer order: each BMS layer's staging, the packed launch
/// rows every layer reuses and its one `[K|V]` row pool.
pub(crate) fn seal_layers(layers: &[super::device::LayerKv]) -> Vec<Option<SealLayer>> {
    layers.iter().filter_map(|layer| match layer {
        super::device::LayerKv::Paged { cache, bms: Some(bms) } =>
            Some(Some(SealLayer { staging: bms.staging.ptr, rows: bms.rows.ptr, pools: vec![*cache] })),
        _ => None,
    }).collect()
}

/// The rank's prepared binding, collected into the all-rank owner before serving.
fn rank_sealer<'a>(device: Device<'a>, stream: *mut c_void, programs: SealPrograms<'a>,
    kv: &RankKv<'a>) -> Result<PreparedRankSealer<'a>> {
    let bms = kv.bms.as_ref().context("Muse BMS seal without its open-page storage")?;
    // SAFETY: the stream and these admitted allocations belong to `device`;
    // each plane covers every slot's staging, the widest launch's rows and its
    // pool's whole pages. Programs passed the geometry check. The binding is
    // first retained by RankResources before KV, then moved into the startup
    // prepared owner and finally MuseBackend, which borrows the retained ranks.
    // with_backend declares the owner after `ranks` and the backend after the
    // MuseEngine; the latter proves terminal drain before the ranks' allocations
    // are released. The bank backing retires its ordered pinned mirrors, not
    // the prepared binding's descriptor. See with_backend's drop-order note.
    let [prefill, commit] = bms.seal_views()?;
    unsafe { PreparedRankSealer::new(device, stream, programs, prefill, commit,
        crate::shared::bms_kernels::staging_slot_stride(bms.plan.staging)?, seal_layers(&kv.layers), bms.plan.launch_rows.rows) }
}

/// All ranks are validated before any ordered mirror is reserved; the backend
/// retains the owner and borrows these ranks until terminal drainage.
pub(crate) fn bind_prepared<'a>(ranks: &mut [RankResources<'a>], streams: &[*mut c_void]) -> Result<Option<PreparedProgramSealer<'a>>> {
    use cuteafd_ffi::memory_ledger::{allocations, AllocationRecord, Space};
    ensure!(ranks.len() == streams.len(), "Muse BMS stream count");
    ensure!(ranks.iter().all(|rank| rank.bms_sealer.is_some() == rank.kv.bms.is_some()), "Muse BMS binding/storage mismatch");
    if ranks.iter().all(|rank| rank.bms_sealer.is_none()) { return Ok(None); }
    ensure!(ranks.iter().all(|rank| rank.bms_sealer.is_some()), "Muse mixed BMS ranks");
    let check = |live: &[AllocationRecord], ptr: usize, bytes: usize, space: Space, device: i32, owner: &str| -> Result<()> {
        ensure!(live.iter().filter(|row| row.address == ptr && row.bytes == bytes && row.key.space == space
            && row.key.device == device && row.key.owner == Some(owner)).count() == 1,
            "Muse BMS {owner} backing differs from admission");
        Ok(())
    };
    // Validate every existing backing and both disjoint views before moving
    // any rank binding. If the subsequent startup-only reservation/receipt
    // fails, with_backend's load transaction aborts and retires all ranks;
    // no half-initialized backend or retry on stripped ranks can escape.
    let live = allocations();
    let views = ranks.iter().map(|rank| {
        let bms = rank.kv.bms.as_ref().context("Muse BMS storage")?;
        let backing = bms.seal_list.buffer;
        check(&live, backing.ptr as usize, usize::try_from(bms.plan.seal_list.bytes()?)?, Space::Device, rank.device.id,
            cuteafd_core::KV_BMS_SEAL_LIST_OWNER)?;
        bms.seal_views()
    }).collect::<Result<Vec<_>>>()?;
    let bindings = ranks.iter_mut().map(|rank| rank.bms_sealer.take().context("Muse BMS rank binding already taken"))
        .collect::<Result<Vec<_>>>()?;
    let sealer = PreparedProgramSealer::new(bindings)?;
    let live = allocations();
    let mut mirrors = std::collections::BTreeSet::new();
    for ((rank, &stream), views) in ranks.iter().zip(streams).zip(views) {
        for dest in views {
            let mirror = rank.device.run(|| rank.device.library.ordered_h2d_staging_buffer(dest, stream))?
                .context("Muse BMS mirror absent")?;
            ensure!(mirror.bytes == dest.bytes && mirrors.insert(mirror.ptr as usize), "Muse BMS mirror extent/alias");
            check(&live, mirror.ptr as usize, mirror.bytes, Space::Pinned, -1, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER)?;
        }
    }
    ensure!(mirrors.len() == 2 * ranks.len(), "Muse BMS mirror count");
    Ok(Some(sealer))
}

/// Target and drafter borrow one native handle/workspace, serialized on the rank stream.
fn check_head_stream(owner: *mut c_void, borrower: *mut c_void) -> Result<()> {
    ensure!(owner == borrower, "Muse target/drafter head must share the owning rank stream");
    debug_assert_eq!(owner, borrower);
    Ok(())
}

/// What the Spark link of an admitted Muse layout needs at connect.
pub(crate) struct LinkPlan {
    pub spark: super::admission::SparkPlan,
    pub cutoff: cuteafd_loader::families::muse_spark::replies::Cutoff,
    pub unit_rows: usize,
    pub waves: usize,
    /// Each rank's intake plane row width (`shared::intake`).
    pub intake_row_bytes: usize,
}

/// The running Muse coordinator over its loaded ranks: the pair's exchange
/// and the Spark link on rank 0 (the intake planes' device, where admission
/// charged them). Explicit terminal teardown precedes field destruction.
pub(crate) struct MuseEngine<'r, 'a> {
    pub link: super::spark::MuseSparkPath<'r>,
    pub peer: Option<super::peer::MusePeer<'a>>,
    pub streams: Vec<Rc<crate::shared::memory::device::Stream<'a>>>,
    pub ranks: &'r [RankResources<'a>],
}

impl<'r, 'a: 'r> MuseEngine<'r, 'a> {
    /// Peer exchange (a pair: one slot set per channel, sized at the unit) and
    /// the Spark link: its world, the coordinator frame budget the endpoint
    /// sealed, and every rank's intake plane at the admitted row width.
    pub(crate) fn connect(library_owner: &'r std::sync::Arc<cuteafd_ffi::NativeLibrary>, cfg: &MuseSparkConfig,
        ranks: &'r [RankResources<'a>], streams: Vec<Rc<crate::shared::memory::device::Stream<'a>>>,
        peers: Vec<std::net::SocketAddr>, link: LinkPlan, peer: Option<super::peer::MusePeer<'a>>) -> Result<Self> {
        ensure!(!ranks.is_empty() && ranks.len() == streams.len() && ranks.iter().enumerate()
            .all(|(rank, r)| r.rank == rank && r.ranks == ranks.len() && r.device.id == streams[rank].device.id),
            "Muse engine ranks, streams and devices disagree");
        let world = cuteafd_transport::expert::SparkWorld::canonical(peers.len())?;
        let config = cuteafd_transport::TcpTransportConfig { max_frame_bytes: link.spark.max_frame_bytes,
            timing: cuteafd_transport::protocol_v2_timing_from_env(), ..Default::default() };
        let path = super::spark::MuseSparkPath::connect(library_owner, Rc::clone(&streams[0]), world, peers, config, link.cutoff, link.unit_rows, link.waves, link.intake_row_bytes)?;
        Ok(Self { link: path, peer, streams, ranks })
    }
}

/// Quiescence releases Spark waits before compute drainage. No owner is released
/// unless abort publication, QP quiescence and every consumer drain succeeded.
fn terminal_order(
    abort: impl FnOnce() -> Result<()>,
    quiesce: impl FnOnce() -> Result<()>,
    compute: impl FnOnce() -> Result<()>,
    release: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let aborted = abort();
    let quiesced = quiesce();
    aborted?;
    quiesced?;
    compute()?;
    release()
}

pub(crate) fn shutdown(experts: &mut dyn super::experts::SparkExperts,
    peer: Option<&super::peer::MusePeer<'_>>, ranks: &[RankResources<'_>],
    streams: &[*mut std::ffi::c_void]) -> Result<()> {
    let experts = std::cell::RefCell::new(experts);
    let result = terminal_order(
        || peer.map_or(Ok(()), |peer| peer.exchange().publish_abort()),
        || experts.borrow_mut().quiesce_links(),
        || {
            if let Some(peer) = peer {
                if peer.exchange().terminal_state() != crate::shared::peer_split::TerminalState::Drained {
                    peer.exchange().drain_compute()?;
                }
            } else {
                for (rank, stream) in ranks.iter().zip(streams) {
                    // SAFETY: the engine retains every queued owner and the stream's device.
                    rank.device.run(|| unsafe { rank.device.library.cuda_stream_synchronize(*stream) })?;
                }
            }
            Ok(())
        },
        || experts.borrow_mut().release_payloads(),
    );
    if let Some(peer) = peer { peer.exchange().finish_terminal(result.is_ok()); }
    if result.is_ok() {
        tracing::info!("Muse engine drained: links quiesced, compute drained, payloads released, peer down");
    }
    result
}

impl Drop for MuseEngine<'_, '_> {
    fn drop(&mut self) {
        let streams = self.streams.iter().map(|stream| stream.raw).collect::<Vec<_>>();
        crate::shared::decode_graph::fatal_drain(
            shutdown(&mut self.link, self.peer.as_ref(), self.ranks, &streams), "Muse engine terminal teardown");
    }
}

#[cfg(test)]
mod terminal_tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn shutdown_unblocks_both_peer_and_spark_waits_before_compute_and_release() -> Result<()> {
        let events = RefCell::new(Vec::new());
        terminal_order(|| { events.borrow_mut().push("abort"); Ok(()) },
            || { events.borrow_mut().push("quiesce"); Ok(()) },
            || { assert_eq!(*events.borrow(), ["abort", "quiesce"]); events.borrow_mut().push("drain"); Ok(()) },
            || { assert_eq!(*events.borrow(), ["abort", "quiesce", "drain"]); events.borrow_mut().push("release"); Ok(()) })?;
        assert_eq!(*events.borrow(), ["abort", "quiesce", "drain", "release"]);
        Ok(())
    }

    #[test]
    fn failed_shutdown_never_releases_unsafe_owners() {
        for failed in ["abort", "quiesce", "drain"] {
            let events = RefCell::new(Vec::new());
            let operation = |name| { events.borrow_mut().push(name); anyhow::ensure!(failed != name, "injected {name}"); Ok(()) };
            assert!(terminal_order(|| operation("abort"), || operation("quiesce"),
                || operation("drain"), || operation("release")).is_err());
            assert!(!events.borrow().contains(&"release"));
            assert_eq!(&events.borrow()[..2], &["abort", "quiesce"]);
        }
    }
    #[test]
    fn submission_error_and_unwind_share_terminal_cleanup() {
        for unwind in [false, true] {
            let events = RefCell::new(Vec::new());
            let borrowed = RefCell::new(());
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::shared::experts::rtx::pair::submit(|| Ok(()), || {
                    // The submission body's borrows must be gone before cleanup.
                    let _borrow = borrowed.borrow_mut();
                    terminal_order(|| { events.borrow_mut().push("abort"); Ok(()) },
                        || { events.borrow_mut().push("quiesce"); Ok(()) },
                        || { events.borrow_mut().push("drain"); Ok(()) },
                        || { events.borrow_mut().push("release"); Ok(()) })
                }, || -> Result<()> {
                    let _borrow = borrowed.borrow_mut();
                    if unwind { panic!("injected cancellation"); }
                    anyhow::bail!("injected enqueue failure")
                })
            }));
            if unwind { assert!(result.is_err()); } else { assert!(result.unwrap().is_err()); }
            assert_eq!(*events.borrow(), ["abort", "quiesce", "drain", "release"]);
        }
    }

}

#[cfg(test)]
mod bms_tests {
    use super::*;
    use cuteafd_loader::families::muse_spark::cache::{MuseBmsPlan, MuseCacheLayout};

    /// One seal export per rank: its geometry is the rank's BMS page and staging, and every BMS
    /// layer seals one K|V row plane over its own launch rows, staging layer and pool, in order.
    #[test]
    fn seal_geometry_and_planes_follow_the_rank_storage() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{I4m, I8};
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        let cache = MuseCacheLayout::with_formats(&cfg, 2, I4m, I8)?;
        let plan = MuseBmsPlan::new(&cfg, &cache, 4, 64, 2048, 2048)?.context("BMS plan")?;
        let owner = seal_owner(&cfg, &cache, plan)?;
        let geometry = owner.geometry();
        assert_eq!((geometry.kv_format, geometry.page, geometry.channels), ("i4m", plan.page, 8 * 128));
        assert_eq!((geometry.kv_heads, geometry.k_dim, geometry.v_dim), (cfg.kv_heads / 2, 64, 64));
        let stride = plan.page.stride();
        let buffer = |at: usize| Buffer { ptr: at as *mut c_void, bytes: 4 * stride, device_id: 0, flags: 0 };
        let layers = [super::super::device::LayerKv::Ring { ring: buffer(1) },
            super::super::device::LayerKv::Paged { cache: buffer(10), bms: Some(super::super::device::BmsLayer {
                index: 0, staging: buffer(20), rows: buffer(30), layout: plan.staging }) },
            super::super::device::LayerKv::Paged { cache: buffer(11), bms: Some(super::super::device::BmsLayer {
                index: 1, staging: buffer(21), rows: buffer(30), layout: plan.staging }) }];
        let planes = seal_layers(&layers).into_iter().map(|layer| {
            let layer = layer.context("every listed layer is a BMS layer")?;
            owner.layer_planes(layer.staging, layer.rows, &layer.pools)
        }).collect::<Result<Vec<_>>>()?;
        assert_eq!(planes.len(), 2);
        for (layer, (planes, (pool, staging))) in planes.iter().zip([(10, 20), (11, 21)]).enumerate() {
            assert_eq!(planes.len(), 1, "layer {layer}");
            let plane = planes[0];
            assert_eq!((plane.staging as usize, plane.cache as usize, plane.pages, plane.rows as usize),
                (staging, pool, 4, 30), "every layer reuses the packed launch rows");
        }
        let k1 = [super::super::device::LayerKv::Paged { cache: buffer(10), bms: None }];
        assert!(seal_layers(&k1).is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod head_stream_tests {
    #[test]
    fn shared_target_and_drafter_handle_requires_one_stream() {
        let stream = 0x1000usize as *mut std::ffi::c_void;
        assert!(super::check_head_stream(stream, stream).is_ok());
        assert!(super::check_head_stream(stream, 0x2000usize as *mut std::ffi::c_void).is_err());
    }
}
