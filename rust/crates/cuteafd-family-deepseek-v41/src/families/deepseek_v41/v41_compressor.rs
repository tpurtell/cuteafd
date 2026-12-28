//! CSA2 source weights, immutable proposal execution and accepted-prefix state.
use crate::shared::memory::{device::Device, DeviceAllocation, HostAllocation, LoadStream};
use crate::shared::memory::row_window::RowWindow;
use crate::shared::decode_graph::{GraphBank, GraphOwner};
use crate::shared::dense_trellis::CoreWeights;
use crate::families::deepseek_v41::v41_core_matrix::{owner_rows, CoreMatrix, CoreScratch, CoreSpec, Step};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_trellis_core;
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps, V41Compressor, V41Kv};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_placement::OfficialV41Catalog;
use std::{
    ffi::c_void,
    sync::atomic::{AtomicU64, Ordering},
};
use crate::shared::memory::Tag;
mod source_cache;
mod commit;
use commit::PendingCommit;
mod prefix;
pub use prefix::COMPRESSOR_PREFIX_BYTES;
use source_cache::SourceCache;
pub use source_cache::{IndexCacheView, KvCacheView, SourcePoolExhausted, PAGE_ROWS, SOURCE_ROW_BYTES, DMABUF_PLANE_ROW_BYTES};

/// Exact per-source GPUDirect dma-buf alignment overhead (`dmabuf - base`) for `pages`.
pub fn source_dmabuf_pad_for_pages(pages: usize, page_bytes: usize) -> Result<usize> {
    SourceCache::dmabuf_pad_for_pages(pages, page_bytes)
}

/// Exact worst-case per-source GPUDirect dma-buf alignment overhead across all valid page counts.
pub fn source_max_dmabuf_pad_bytes(page_bytes: usize) -> Result<usize> {
    SourceCache::max_dmabuf_pad_bytes(page_bytes)
}
pub use source_cache::replica::SourceReplica;
static NEXT_PROPOSAL: AtomicU64 = AtomicU64::new(1);
pub fn reserve_source_snapshot() -> Result<u64> {
    NEXT_PROPOSAL.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| anyhow::anyhow!("compressor proposal IDs exhausted"))
}
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
fn ratio(layer: usize) -> Result<usize> {
    match layer {
        2 | 8 | 14 => Ok(2),
        20 => Ok(1),
        _ => anyhow::bail!("layer is not a V4.1 compressor source"),
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressorLease {
    owner: u64,
    slot: usize,
    generation: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct CompressorChunk {
    pub lease: CompressorLease,
    pub position: u64,
    pub tokens: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct CompressorLatentRow {
    pub lease: CompressorLease,
    pub source_row: u32,
    /// First token represented by this latent, for later RoPE/cache addressing.
    pub position: u64,
}
#[derive(Clone, Copy, Default)]
struct Slot {
    generation: u64,
    version: u64,
    request: Option<u64>,
    end: u64,
}
pub struct CompressorState<'a> {
    index: SourceCache<'a>,
    pending: Option<[DeviceAllocation<'a>; 2]>,
    slots: [Slot; cuteafd_core::V41_MAX_REQUESTS],
    slot_count: usize,
    layer: usize,
    owner: u64,
    /// The prefix engine binds every lease's pages (`bind`). Off (component use): a lease gets
    /// its slot's own fixed slab of `pages / slots` pages, the fully provisioned layout.
    engine_pages: bool,
}
impl<'a> CompressorState<'a> {
    pub fn replica(&self) -> Option<std::rc::Rc<SourceReplica<'a>>> {
        self.index.replica.as_ref().map(|r|r.storage.clone())
    }
    pub fn replica_ref(&self)->Option<&SourceReplica<'a>> {
        self.index.replica.as_ref().map(|r|r.storage.as_ref())
    }
    pub fn enable_replica(&mut self,peer:crate::shared::memory::device::Device<'a>)
        ->Result<std::rc::Rc<SourceReplica<'a>>> {
        ensure!(self.slots.iter().all(|slot|slot.request.is_none()),"source replica requires no live requests");
        self.index.enable_replica(peer)
    }
    /// Fully provision every admitted slot, rounding each slot to physical pages.
    pub fn pages_for_context(layer: usize, slots: usize, context: usize) -> Result<usize> {
        ensure!((1..=cuteafd_core::V41_MAX_REQUESTS).contains(&slots), "invalid compressor slot count");
        ensure!((1..=1048576).contains(&context), "invalid compressor context");
        let pages = context.div_ceil(ratio(layer)?).div_ceil(source_cache::PAGE_ROWS) * slots;
        SourceCache::device_bytes(pages, slots)?;
        Ok(pages)
    }

    pub fn device_bytes(layer: usize, slots: usize, index_pages: usize) -> Result<usize> {
        Self::device_bytes_for(layer, slots, index_pages, false)
    }

    pub fn device_bytes_for(
        layer: usize,
        slots: usize,
        index_pages: usize,
        dmabuf: bool,
    ) -> Result<usize> {
        ensure!((1..=cuteafd_core::V41_MAX_REQUESTS).contains(&slots), "invalid compressor slot count");
        Ok(SourceCache::device_bytes_for(index_pages, slots, dmabuf)?
            + if ratio(layer)? == 2 { slots * 4096 } else { 0 })
    }

    #[cfg(test)]
    pub fn new(
        library: &'a NativeLibrary,
        layer: usize,
        slots: usize,
        index_pages: usize,
        budget: usize,
    ) -> Result<Self> {
        Self::new_with_dmabuf(library, layer, slots, index_pages, budget, false)
    }

    pub fn new_with_dmabuf(
        library: &'a NativeLibrary,
        layer: usize,
        slots: usize,
        index_pages: usize,
        budget: usize,
        dmabuf: bool,
    ) -> Result<Self> {
        ensure!(
            Self::device_bytes_for(layer, slots, index_pages, dmabuf)? <= budget,
            "compressor state exceeds budget"
        );
        let owner = NEXT_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| anyhow::anyhow!("compressor owner IDs exhausted"))?;
        Ok(Self {
            index: SourceCache::new_with_dmabuf(library, index_pages, slots, dmabuf)?,
            pending: if ratio(layer)? == 2 {
                Some([
                    DeviceAllocation::new(library, slots * 2048, Tag::kv("v41/compressor-carry"))?,
                    DeviceAllocation::new(library, slots * 2048, Tag::kv("v41/compressor-carry"))?,
                ])
            } else {
                None
            },
            slots: [Slot::default(); cuteafd_core::V41_MAX_REQUESTS],
            slot_count: slots,
            layer,
            owner,
            engine_pages: false,
        })
    }
    /// Leases start unbound; the prefix engine binds their pages ([`CompressorState::bind`]).
    pub fn use_engine_pages(&mut self) -> Result<()> {
        ensure!(self.slots.iter().all(|s| s.request.is_none()), "page ownership changes only before admission");
        self.engine_pages = true;
        Ok(())
    }
    pub fn begin_request(&mut self, slot: usize, request: u64) -> Result<CompressorLease> {
        ensure!(
            slot < self.slot_count && self.slots[slot].request.is_none(),
            "compressor slot unavailable"
        );
        ensure!(
            !self.slots.iter().any(|s| s.request == Some(request)),
            "duplicate compressor request"
        );
        let generation = self.slots[slot]
            .generation
            .checked_add(1)
            .context("compressor generation exhausted")?;
        self.index.reset(slot)?;
        if !self.engine_pages {
            let per_slot = self.index.page_count() / self.slot_count;
            let pages: Vec<u32> = (slot * per_slot..(slot + 1) * per_slot).map(|p| p as u32).collect();
            self.index.bind(slot, &pages, 0)?;
        }
        self.slots[slot] = Slot {
            generation,
            request: Some(request),
            ..Slot::default()
        };
        // New requests start at zero and cannot read stale pending device rows.
        Ok(CompressorLease {
            owner: self.owner,
            slot,
            generation,
        })
    }
    fn validate(&self, lease: CompressorLease) -> Result<usize> {
        let slot = self.validate_identity(lease)?;
        self.index.ensure_idle(slot)?;
        Ok(slot)
    }
    fn validate_identity(&self, lease: CompressorLease) -> Result<usize> {
        ensure!(
            lease.owner == self.owner && lease.slot < self.slot_count,
            "foreign compressor lease"
        );
        let slot = self.slots[lease.slot];
        ensure!(
            slot.request.is_some() && slot.generation == lease.generation,
            "stale compressor lease"
        );
        Ok(lease.slot)
    }
    pub fn request_id(&self, lease: CompressorLease) -> Result<u64> {
        self.slots[self.validate_identity(lease)?]
            .request
            .context("compressor request missing")
    }
    pub fn committed_end(&self, lease: CompressorLease) -> Result<u64> {
        Ok(self.slots[self.validate_identity(lease)?].end)
    }
    pub fn ensure_not_writing(&self, lease: CompressorLease) -> Result<()> {
        self.validate(lease).map(|_| ())
    }
    pub fn check_append_capacity(&self, work: &[(CompressorLease, u32)]) -> Result<()> {
        self.index.reserve(&self.appends(work)?).map(|_| ())
    }
    /// Bind physical `pages` (in row order) to a fresh or growing lease, with `rows` initialized
    /// (rows of pages the prefix engine forked). See `SourceCache::bind`.
    pub fn bind(&mut self, lease: CompressorLease, pages: &[u32], rows: usize) -> Result<()> {
        let slot = self.validate(lease)?;
        self.index.bind(slot, pages, rows)
    }
    /// Pages bound to a lease and its initialized source rows.
    pub fn binding(&self, lease: CompressorLease) -> Result<(&[u32], usize)> {
        Ok(self.index.binding(self.validate_identity(lease)?))
    }
    /// Source rows per model token: 2 tokens per row at the ratio-two sources, 1 at layer 20.
    pub fn ratio(&self) -> usize {
        ratio(self.layer).expect("a compressor source layer")
    }
    /// `work`'s source rows: `(slot, old rows, new rows)` for `SourceCache::reserve`.
    fn appends(&self, work: &[(CompressorLease, u32)]) -> Result<Vec<(usize, usize, usize)>> {
        let ratio = ratio(self.layer)?;
        work.iter().map(|&(lease, tokens)| {
            let slot = self.validate(lease)?;
            let old = self.slots[slot].end as usize;
            Ok((slot, old / ratio, (old + tokens as usize) / ratio))
        }).collect()
    }
    pub fn index_cache(&self, lease: CompressorLease) -> Result<IndexCacheView<'_>> {
        let slot = self.validate(lease)?;
        Ok(self
            .index
            .view(slot, self.slots[slot].end as usize / ratio(self.layer)?))
    }
    pub fn kv_cache(&self, lease: CompressorLease) -> Result<KvCacheView<'_>> {
        let slot = self.validate(lease)?;
        Ok(self
            .index
            .kv_view(slot, self.slots[slot].end as usize / ratio(self.layer)?))
    }
    /// Borrow an immutable committed source range after its producer is published.
    /// No private rows are produced; ratio-two encoder sources and ratio-one
    /// decoder sources retain their per-query causal counts. The caller owns
    /// the snapshot identity across consumers. A committed-only causal prefix
    /// can survive append; its backing rows must remain immutable and all
    /// consumers must drain before request release or restoration.
    pub fn committed_proposal(&self, lease: CompressorLease, positions: std::ops::Range<u64>,
        snapshot: u64) -> Result<IndexProposal<'_>> {
        let end = self.committed_end(lease)?;
        let step = ratio(self.layer)? as u64;
        ensure!(snapshot != 0 && positions.start < positions.end
            && positions.end <= end, "invalid committed source range");
        // Appends only write beyond this committed prefix. Read its published
        // extent even while a follower owns the append reservation; mutation,
        // restoration and release continue to require an idle slot.
        let slot = self.validate_identity(lease)?;
        let rows = end as usize / step as usize;
        let cache = self.index.view(slot, rows);
        let kv_cache = self.index.kv_view(slot, rows);
        // Valid read-only backing for zero-length private overlays. Their
        // metadata count is zero, so no private entry can be selected.
        Ok(IndexProposal {
            binding: IndexBinding { snapshot, lease }, request: self.request_id(lease)?,
            source_layer: self.layer,
            kv_values: kv_cache.values, kv_scales: kv_cache.scales,
            packed: cache.packed, scales: cache.scales, capacity: 1,
            cache, kv_cache, first_token: positions.start, end_token: positions.end,
            start: end / step, count: 0, offset: 0, step,
            committed: true,
            _wave: std::marker::PhantomData,
        })
    }
    /// All device consumers of this request's cache must have finished.
    pub fn release(&mut self, lease: CompressorLease) -> Result<()> {
        let slot = self.validate(lease)?;
        self.slots[slot].request = None;
        self.index.release(slot)
    }
    /// Invalidate participating requests after an external cache transaction fails.
    pub fn invalidate(&mut self, leases: &[CompressorLease]) -> Result<()> {
        let slots = leases
            .iter()
            .map(|&l| self.validate(l))
            .collect::<Result<Vec<_>>>()?;
        let mut result = Ok(());
        for slot in slots {
            self.slots[slot].request = None;
            let released = self.index.release(slot);
            result = result.and(released);
        }
        result
    }
}
enum CompressorWkBackend<'a> {
    Bf16,
    Trellis {
        programs: &'a Programs<'a>,
        wk: CoreWeights<'a>,
    },
}

pub struct CompressorWeights<'a> {
    library: &'a NativeLibrary,
    tensors: NativeRtxTensors<'a>,
    wk: CompressorWkBackend<'a>,
    layer: usize,
    ratio: usize,
    names: Vec<String>,
}
impl<'a> CompressorWeights<'a> {
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.tensors.inventory(inventory)?;
        if let CompressorWkBackend::Trellis { wk, .. } = &self.wk {
            v41_trellis_core::weights_inventory(wk, &format!("layers.{}.attn.indexer.wk", self.layer), inventory)?;
        }
        Ok(())
    }
    pub(super) fn names(layer: usize) -> Result<Vec<String>> {
        let suffixes = if ratio(layer)? == 2 {
            vec!["wkv", "norm", "wgate"]
        } else {
            vec!["wkv", "norm"]
        };
        let mut names = suffixes
            .into_iter()
            .map(|s| format!("layers.{layer}.attn.compressor.{s}.weight"))
            .collect::<Vec<_>>();
        names.extend([
            format!("layers.{layer}.attn.indexer.wk.weight"),
            format!("layers.{layer}.attn.indexer.k_norm.weight"),
        ]);
        Ok(names)
    }
    fn exact_names(layer: usize, wk_trellis: bool) -> Result<Vec<String>> {
        let mut names = Self::names(layer)?;
        if wk_trellis {
            let wk_name = format!("layers.{layer}.attn.indexer.wk.weight");
            names.retain(|name| name != &wk_name);
        }
        Ok(names)
    }
    fn is_wk_trellis(catalog: &OfficialV41Catalog, layer: usize) -> bool {
        v41_trellis_core::has_module(catalog, &format!("layers.{layer}.attn.indexer.wk"))
    }
    pub fn device_bytes(catalog: &OfficialV41Catalog, layer: usize) -> Result<usize> {
        if Self::is_wk_trellis(catalog, layer) {
            let exact = NativeRtxTensors::plan(catalog, &Self::exact_names(layer, true)?)?;
            let wk = v41_trellis_core::module_bytes_from_catalog(
                catalog,
                &format!("layers.{layer}.attn.indexer.wk"),
                CoreSplit::Whole,
                0,
                1,
            )?;
            return exact.checked_add(wk).context("FITQ 2.0 compressor weight bytes overflow");
        }
        NativeRtxTensors::plan(catalog, &Self::names(layer)?)
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
        budget: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, layer, budget, staging_bytes, None)
    }
    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, layer: usize,
        budget: usize, staging_bytes: usize, arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>) -> Result<Self> {
        Self::load_in_with_programs(library, catalog, layer, budget, staging_bytes, arena, None)
    }
    pub fn load_in_with_programs(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
        budget: usize,
        staging_bytes: usize,
        arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
        programs: Option<&'a Programs<'a>>,
    ) -> Result<Self> {
        ensure!(
            Self::device_bytes(catalog, layer)? <= budget,
            "compressor weights exceed budget"
        );
        let names = Self::names(layer)?;
        if Self::is_wk_trellis(catalog, layer) {
            let programs = programs.context("V4.1 FITQ 2.0 compressor indexer.wk requires dense-trellis Programs")?;
            let exact = Self::exact_names(layer, true)?;
            let tensors = NativeRtxTensors::load_in(library, catalog, &exact, budget, staging_bytes, arena)?;
            let device = Device { library, id: library.cuda_get_device()? };
            let wk = v41_trellis_core::load_module_in(
                device,
                catalog,
                &format!("layers.{layer}.attn.indexer.wk"),
                CoreSplit::Whole,
                0,
                1,
                arena,
                ArenaTag::weights("v41/target"),
            )?;
            ensure!(
                wk.shape == [128, 512],
                "layers.{layer}.attn.indexer.wk FITQ 2.0 shape differs: {:?}",
                wk.shape
            );
            return Ok(Self {
                library,
                tensors,
                wk: CompressorWkBackend::Trellis { programs, wk },
                layer,
                ratio: ratio(layer)?,
                names,
            });
        }
        let tensors = NativeRtxTensors::load_in(library, catalog, &names, budget, staging_bytes, arena)?;
        Ok(Self {
            library,
            tensors,
            wk: CompressorWkBackend::Bf16,
            layer,
            ratio: ratio(layer)?,
            names,
        })
    }
    pub fn wave_bytes(&self, rows: usize) -> Result<usize> {
        CompressorStorage::device_bytes_for(self.library, &[self], &[self.layer], rows, rows, Step::Decode)
    }
    /// A wave with its own single-layer storage: rows, unit and capacity are
    /// equal (decode lanes, references, tests).
    pub fn wave(&self, rows: usize, budget: usize) -> Result<CompressorWave<'_, 'a>> {
        ensure!(
            self.wave_bytes(rows)? <= budget,
            "compressor wave exceeds budget"
        );
        self.on_storage(CompressorStorage::new_for(&[self], rows, rows, &[self.layer], Step::Decode)?)
    }
    /// This layer's wave on `storage` (same device).
    pub fn on_storage(&self, storage: std::rc::Rc<CompressorStorage<'a>>) -> Result<CompressorWave<'_, 'a>> {
        let plane = storage.planes.iter().position(|p| p.layer == self.layer)
            .context("compressor storage has no plane for this layer")?;
        ensure!(storage.input.buffer.device_id == self.tensors.get(&self.names[0])?.device_id,
            "compressor weights device differs");
        if let CompressorWkBackend::Trellis { wk, .. } = &self.wk {
            let (matrix, _) = storage
                .wk_trellis
                .as_ref()
                .context("compressor storage lacks FITQ 2.0 indexer.wk trellis scratch")?;
            matrix.ensure_bound(wk)?;
        }
        let unit = storage.unit;
        Ok(CompressorWave {
            own_stream: private_stream_for_test().then(|| -> Result<_> { Ok(LoadStream {
                library: self.library, raw: self.library.cuda_stream_create()? }) }).transpose()?,
            storage,
            plane,
            window: RowWindow::NONE,
            produced: 0,
            kv: self.library.v41_compressed_kv()?,
            norm: self.library.v41_attention_ops()?,
            weights: self,
            staging: HostAllocation::new(self.library, unit * if self.ratio == 2 { 16 } else { 8 }, Tag::staging("v41/compressor"))?,
            capacity: unit,
            graph: None,
            retained_graphs: GraphBank::with_family("deepseek_v41"),
            ready: None,
            pending_query: None,
            pending_commit: None,
            unsettled: Vec::new(),
            replica: None,
            commit_staging: HostAllocation::new(self.library, source_cache::commit_staging_bytes(unit), Tag::staging("v41/compressor"))?,
            commit_destinations: HostAllocation::new(self.library, unit * 8, Tag::staging("v41/compressor"))?,
        })
    }
}
#[cfg(test)]
thread_local! {
    /// Test-only negative control: waves built while set issue on their own
    /// stream instead of their storage's shared one.
    pub static PRIVATE_STREAM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only negative control: skip the commit's carry epoch check.
    pub static SKIP_CARRY_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn private_stream_for_test() -> bool {
    #[cfg(test)]
    { PRIVATE_STREAM.with(|private| private.get()) }
    #[cfg(not(test))]
    { false }
}
/// One source layer's buffers in a [`CompressorStorage`].
pub struct CompressorPlanes<'a> {
    layer: usize,
    ratio: usize,
    /// Row planes at the reserve.
    kv_values: DeviceAllocation<'a>,
    kv_scales: DeviceAllocation<'a>,
    index_packed: DeviceAllocation<'a>,
    index_scales: DeviceAllocation<'a>,
    cache_destinations: DeviceAllocation<'a>,
    /// Carry scratch at the unit cap (see [`CompressorStorage`]).
    projected: DeviceAllocation<'a>,
    scores: Option<DeviceAllocation<'a>>,
    /// Productions of this layer on the storage; a ratio-two commit reads the
    /// carry only while no later production of the layer overwrote it.
    epoch: std::cell::Cell<u64>,
}
/// The compressed-source producers' storage on one GPU
/// (`shared::memory::row_window` contract). One stream orders every wave on
/// it: prefill slots, and the source layers of a lane.
///
/// | Buffer | Class | Why |
/// |---|---|---|
/// | `kv_values`/`kv_scales`, `index_packed`/`index_scales` (per layer) | row plane | sparse attention and index selection read them on their streams; the commit stores them, in a later hook for decode/verify |
/// | `cache_destinations` (per layer) | row plane | the commit's H2D lands there and its stores read them (a later hook for decode/verify) |
/// | `projected`, `scores` (per layer) | carry scratch at the unit cap | consumed by production on this stream; the ratio-two commit then reads one carry row per request (row `accepted - 1`, known only at commit) on this same stream. Stream order protects it until the layer's next production; the commit refuses (epoch check) when another production of the layer came first |
/// | `input`, `positions`, `frequencies`, `descriptors`, `output`, `index_projected`, `index_key`, compressor workspace | plain scratch at the unit cap, shared by every layer | written and consumed by this stream inside one production; nothing else reads them (`CompressorOutput` exposes them to tests only) |
/// | position/descriptor `staging`, `commit_staging`, `commit_destinations` | per slot (on the wave) | pinned and rewritten on the host for each unit (#815) |
pub struct CompressorStorage<'a> {
    stream: LoadStream<'a>,
    kernel: V41Compressor<'a>,
    _workspace: DeviceAllocation<'a>,
    wk_trellis: Option<(CoreMatrix<'a>, Step)>,
    input: DeviceAllocation<'a>,
    descriptors: Option<DeviceAllocation<'a>>,
    positions: DeviceAllocation<'a>,
    frequencies: DeviceAllocation<'a>,
    index_projected: DeviceAllocation<'a>,
    index_key: DeviceAllocation<'a>,
    output: DeviceAllocation<'a>,
    planes: Vec<CompressorPlanes<'a>>,
    /// Rows the planes span (the reserve); scratch runs up to `unit`.
    rows: usize,
    unit: usize,
}
impl<'a> CompressorStorage<'a> {
    /// Shared plain scratch for units of up to `unit` rows over `layers`.
    pub fn scratch_bytes(layers: &[usize], unit: usize) -> Result<usize> {
        let paired = layers.iter().map(|&l| ratio(l)).collect::<Result<Vec<_>>>()?.contains(&2);
        Ok(V41Compressor::WORKSPACE_BYTES + unit * (10240 + 8 + 256 + 256 + 256 + 1024 + if paired { 8 } else { 0 }))
    }
    /// One layer's planes over `rows` rows and carry scratch over `unit`.
    pub fn plane_bytes(layer: usize, rows: usize, unit: usize) -> Result<usize> {
        Ok(rows * (V41Kv::COMPRESSED_ROW_BYTES + 64 + 4 + 8)
            + unit * if ratio(layer)? == 2 { 2048 + 2048 } else { 1024 })
    }
    pub fn device_bytes(layers: &[usize], rows: usize, unit: usize) -> Result<usize> {
        ensure!((1..=4096).contains(&unit) && unit <= rows, "invalid compressor unit {unit} of {rows} rows");
        layers.iter().try_fold(Self::scratch_bytes(layers, unit)?, |total, &layer|
            Ok(total + Self::plane_bytes(layer, rows, unit)?))
    }
    pub fn device_bytes_for(
        library: &NativeLibrary,
        weights: &[&CompressorWeights<'_>],
        layers: &[usize],
        rows: usize,
        unit: usize,
        step: Step,
    ) -> Result<usize> {
        let mut total = Self::device_bytes(layers, rows, unit)?;
        if let Some(wk) = weights.iter().find_map(|w| {
            if !layers.contains(&w.layer) {
                return None;
            }
            match &w.wk {
                CompressorWkBackend::Trellis { wk, .. } => Some(wk),
                CompressorWkBackend::Bf16 => None,
            }
        }) {
            let device = Device { library, id: wk.payload.buffer.device_id };
            let extra = device.run(|| {
                CoreScratch::device_bytes_for(
                    library,
                    &[CoreSpec::of("attn.indexer.wk", wk)?],
                    owner_rows(unit, step),
                )
            })?;
            total = total.checked_add(extra).context("compressor FITQ 2.0 scratch overflow")?;
        }
        Ok(total)
    }
    /// Planes for source `layers` over `rows` reserve rows; scratch for units
    /// of up to `unit` rows. Every wave on it issues on its one stream.
    pub fn new(library: &'a NativeLibrary, rows: usize, unit: usize, layers: &[usize]) -> Result<std::rc::Rc<Self>> {
        Self::new_inner(library, rows, unit, layers, None)
    }
    /// Weight-aware constructor allocating shared FITQ 2.0 `indexer.wk` scratch when any source
    /// layer in `layers` stores `indexer.wk` as a packed FITQ 2.0 projection.
    pub fn new_for(
        weights: &[&CompressorWeights<'a>],
        rows: usize,
        unit: usize,
        layers: &[usize],
        step: Step,
    ) -> Result<std::rc::Rc<Self>> {
        let library = weights
            .first()
            .context("compressor storage requires at least one weight owner")?
            .library;
        let trellis_weights: Vec<(&'a Programs<'a>, &CoreWeights<'a>)> = weights
            .iter()
            .filter(|w| layers.contains(&w.layer))
            .filter_map(|w| match &w.wk {
                CompressorWkBackend::Trellis { programs, wk } => Some((*programs, wk)),
                CompressorWkBackend::Bf16 => None,
            })
            .collect();
        let wk_trellis = if let Some(&(programs, first_wk)) = trellis_weights.first() {
            let shared = CoreScratch::new_for(
                library,
                &[CoreSpec::of("attn.indexer.wk", first_wk)?],
                owner_rows(unit, step),
                Tag::workspace("v41/compressor"),
            )?;
            let matrix = CoreMatrix::new(programs, "attn.indexer.wk", first_wk, &shared)?;
            for &(_, wk) in &trellis_weights[1..] {
                matrix.ensure_bound(wk)?;
            }
            Some((matrix, step))
        } else {
            None
        };
        Self::new_inner(library, rows, unit, layers, wk_trellis)
    }
    fn new_inner(
        library: &'a NativeLibrary,
        rows: usize,
        unit: usize,
        layers: &[usize],
        wk_trellis: Option<(CoreMatrix<'a>, Step)>,
    ) -> Result<std::rc::Rc<Self>> {
        Self::device_bytes(layers, rows, unit)?;
        ensure!(rows <= crate::shared::memory::row_window::MAX_RESERVE_ROWS.max(4096),
            "compressor storage of {rows} rows exceeds the reserve");
        let paired = layers.iter().any(|&l| ratio(l).is_ok_and(|r| r == 2));
        let workspace = DeviceAllocation::new(library, V41Compressor::WORKSPACE_BYTES, Tag::workspace("v41/compressor"))?;
        let kernel = unsafe { library.v41_compressor(workspace.buffer)? };
        Ok(std::rc::Rc::new(Self {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            kernel,
            _workspace: workspace,
            wk_trellis,
            input: DeviceAllocation::new(library, unit * 10240, Tag::workspace("v41/compressor"))?,
            descriptors: paired.then(|| DeviceAllocation::new(library, unit * 8, Tag::workspace("v41/compressor"))).transpose()?,
            positions: DeviceAllocation::new(library, unit * 8, Tag::workspace("v41/compressor"))?,
            frequencies: DeviceAllocation::new(library, unit * 256, Tag::workspace("v41/compressor"))?,
            index_projected: DeviceAllocation::new(library, unit * 256, Tag::workspace("v41/compressor"))?,
            index_key: DeviceAllocation::new(library, unit * 256, Tag::workspace("v41/compressor"))?,
            output: DeviceAllocation::new(library, unit * 1024, Tag::workspace("v41/compressor"))?,
            planes: layers.iter().map(|&layer| {
                let ratio = ratio(layer)?;
                Ok(CompressorPlanes {
                    layer,
                    ratio,
                    kv_values: DeviceAllocation::attention_plane(library, rows, V41Kv::COMPRESSED_VALUE_BYTES, "compressed proposal values", Tag::workspace("v41/compressor-proposal"))?,
                    kv_scales: DeviceAllocation::attention_plane(library, rows, V41Kv::COMPRESSED_SCALE_BYTES, "compressed proposal scales", Tag::workspace("v41/compressor-proposal"))?,
                    index_packed: DeviceAllocation::new(library, rows * 64, Tag::workspace("v41/compressor"))?,
                    index_scales: DeviceAllocation::new(library, rows * 4, Tag::workspace("v41/compressor"))?,
                    cache_destinations: DeviceAllocation::new(library, rows * 8, Tag::workspace("v41/compressor"))?,
                    projected: DeviceAllocation::new(library, unit * 512 * if ratio == 2 { 4 } else { 2 }, Tag::workspace("v41/compressor"))?,
                    scores: (ratio == 2).then(|| DeviceAllocation::new(library, unit * 2048, Tag::workspace("v41/compressor"))).transpose()?,
                    epoch: std::cell::Cell::new(0),
                })
            }).collect::<Result<Vec<_>>>()?,
            rows,
            unit,
        }))
    }
    pub fn rows(&self) -> usize { self.rows }
    pub fn unit(&self) -> usize { self.unit }
}
impl Drop for CompressorStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: owned stream; its queued work reads only this storage.
        crate::shared::decode_graph::fatal_drain(
            unsafe { self.stream.library.cuda_stream_synchronize(self.stream.raw) }, "compressor storage");
    }
}
struct Prepared {
    snapshot: u64,
    owner: u64,
    chunks: Vec<CompressorChunk>,
    versions: Vec<u64>,
    offsets: Vec<usize>,
    descriptors: Vec<u64>,
    completed: Vec<CompressorLatentRow>,
    rows: usize,
}
pub struct CompressorOutput<'a> {
    pub buffer: CuteafdDeviceBuffer,
    pub frequencies: CuteafdDeviceBuffer,
    /// Normalized, rotated index key before FP4 cache encoding.
    pub index_key: CuteafdDeviceBuffer,
    /// E2M1 [rows,64] and E8M0 [rows,4] proposals. Only completed, accepted
    /// rows may enter persistent index storage; rejected suffixes stay private.
    pub index_packed: CuteafdDeviceBuffer,
    pub index_scales: CuteafdDeviceBuffer,
    pub kv_values: CuteafdDeviceBuffer,
    pub kv_scales: CuteafdDeviceBuffer,
    pub completed: &'a [CompressorLatentRow],
}
/// Exact producing execution and request lease for candidate sharing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexBinding {
    snapshot: u64,
    lease: CompressorLease,
}
impl IndexBinding {
    pub fn same_request(self, other: Self) -> bool {
        self.lease == other.lease
    }
    pub fn same_pool(self, other: Self) -> bool {
        self.lease.owner == other.lease.owner
    }
}
/// Stable score-launch allocation geometry, independent of request snapshots.
#[derive(Clone, Copy)]
pub struct IndexScoreGeometry {
    pub packed: CuteafdDeviceBuffer,
    pub scales: CuteafdDeviceBuffer,
    pub pool_pages: CuteafdDeviceBuffer,
    pub pool_rows: CuteafdDeviceBuffer,
    pub proposal_packed: CuteafdDeviceBuffer,
    pub proposal_scales: CuteafdDeviceBuffer,
    pub capacity: usize,
}
impl IndexScoreGeometry {
    pub fn binding(self) -> [usize; 10] {
        [self.packed.ptr as usize, self.scales.ptr as usize, self.pool_pages.ptr as usize,
            self.pool_rows.ptr as usize, self.pool_pages.bytes, self.pool_rows.bytes,
            self.packed.bytes, self.proposal_packed.ptr as usize, self.proposal_scales.ptr as usize,
            self.capacity]
    }
}
/// Borrowed accepted-history and current-wave index view. Consumers must drain
/// before releasing these borrows. No proposed rows are published to the cache.
pub struct IndexProposal<'a> {
    binding: IndexBinding,
    request: u64,
    pub source_layer: usize,
    pub cache: IndexCacheView<'a>,
    pub kv_cache: KvCacheView<'a>,
    pub kv_values: CuteafdDeviceBuffer,
    pub kv_scales: CuteafdDeviceBuffer,
    pub packed: CuteafdDeviceBuffer,
    pub scales: CuteafdDeviceBuffer,
    pub capacity: usize,
    first_token: u64,
    end_token: u64,
    start: u64,
    count: u64,
    offset: u64,
    step: u64,
    committed: bool,
    _wave: std::marker::PhantomData<&'a ()>,
}
impl IndexProposal<'_> {
    pub fn score_geometry(&self) -> IndexScoreGeometry {
        IndexScoreGeometry { packed: self.cache.packed, scales: self.cache.scales,
            pool_pages: self.cache.pool_pages, pool_rows: self.cache.pool_rows,
            proposal_packed: self.packed, proposal_scales: self.scales, capacity: self.capacity }
    }
    /// # Safety
    /// Producer writes are complete or ordered before the replica's stream.
    /// Retain both plane owners until all peer consumers drain.
    pub unsafe fn copy_peer(&self,replica:&crate::shared::memory::proposal_replica::ProposalReplica<'_>,
        stream:*mut c_void)->Result<()> {
        ensure!(replica.format()==crate::shared::memory::proposal_replica::ProposalFormat::CompressedFp4,
            "compressed proposal replica format differs");
        if self.committed { return Ok(()); }
        unsafe { replica.copy_rows(self.kv_values,self.kv_scales,self.offset as usize,
            self.count as usize,self.step as usize,stream) }
    }
    /// Retain authoritative index keys and identity while substituting the peer's
    /// FP4 attention payload. Index selection still runs on the original device.
    /// # Safety
    /// Replica publication for this source and proposal is complete or ordered
    /// before every consumer. Retain both proposal plane owners through consumers
    /// and cold graph preparation; no writes may race these borrowed views.
    /// For a committed-only view, followers may append beyond its causal extent
    /// using ordered replica publication. No private proposal planes are read.
    pub unsafe fn peer_attention<'s>(&'s self, state: &'s CompressorState<'_>,
        replica: &'s SourceReplica<'_>, values: CuteafdDeviceBuffer,
        scales: CuteafdDeviceBuffer) -> Result<IndexProposal<'s>> {
        let slot = if self.committed { state.validate_identity(self.binding.lease)? }
            else { state.validate(self.binding.lease)? };
        ensure!(state.layer == self.source_layer && state.request_id(self.binding.lease)? == self.request
            && if self.committed { self.end_token<=state.slots[slot].end }
                else { state.slots[slot].end == self.first_token },
            "peer compressed proposal snapshot differs");
        let kv_cache = unsafe { if self.committed {
            replica.committed_view(&state.index, slot, self.kv_cache.rows)?
        } else { replica.view(&state.index, slot, self.kv_cache.rows)? } };
        let (values,scales)=if self.committed { (kv_cache.values,kv_cache.scales) } else { (values,scales) };
        ensure!(kv_cache.pages == self.kv_cache.pages && kv_cache.rows == self.start as usize,
            "peer compressed proposal cache differs");
        ensure!(values.device_id == kv_cache.values.device_id && scales.device_id == values.device_id
            && self.capacity.checked_mul(V41Kv::COMPRESSED_VALUE_BYTES).is_some_and(|n| values.bytes >= n)
            && self.capacity.checked_mul(V41Kv::COMPRESSED_SCALE_BYTES).is_some_and(|n| scales.bytes >= n)
            && !values.ptr.is_null() && !scales.ptr.is_null(),
            "peer compressed proposal storage differs");
        Ok(IndexProposal { binding: self.binding, request: self.request, source_layer: self.source_layer,
            cache: IndexCacheView { packed: self.cache.packed, scales: self.cache.scales,
                pages: self.cache.pages, rows: self.cache.rows, device_pages: self.cache.device_pages,
                device_rows: self.cache.device_rows, pool_pages: self.cache.pool_pages,
                pool_rows: self.cache.pool_rows, slot: self.cache.slot },
            kv_cache, kv_values: values, kv_scales: scales, packed: self.packed, scales: self.scales,
            capacity: self.capacity, first_token: self.first_token, end_token: self.end_token,
            start: self.start, count: self.count, offset: self.offset, step: self.step,
            committed: self.committed,
            _wave: std::marker::PhantomData })
    }
    pub fn request_id(&self) -> u64 {
        self.request
    }
    pub fn first_token(&self) -> u64 {
        self.first_token
    }
    pub fn binding(&self) -> IndexBinding {
        self.binding
    }
    /// Metadata uses slot zero because cache is a single-request page-table view.
    pub fn metadata(&self, position: u64) -> Result<[u64; 6]> {
        ensure!(
            position >= self.first_token && position < self.end_token,
            "query position is outside its compressor proposal"
        );
        Ok([
            0,
            (position + 1) / self.step,
            self.start,
            self.count,
            self.offset,
            self.step,
        ])
    }
}
pub struct CompressorWave<'w, 'a> {
    /// Test-only negative control: a stream of its own.
    own_stream: Option<LoadStream<'a>>,
    storage: std::rc::Rc<CompressorStorage<'a>>,
    /// This layer's planes in `storage`.
    plane: usize,
    /// This unit's rows in the planes (`RowWindow::NONE`: from row 0).
    window: RowWindow,
    /// The layer epoch of this wave's last production (carry check).
    produced: u64,
    kv: V41Kv<'a>,
    norm: V41AttentionOps<'a>,
    weights: &'w CompressorWeights<'a>,
    /// Per slot: descriptors and positions rewritten on the host per unit.
    staging: HostAllocation<'a>,
    capacity: usize,
    graph: Option<(usize, u64)>,
    // Lane-local decode shapes; large prefill retains only the current graph.
    retained_graphs: GraphBank<(usize, u64), GraphOwner<'a, &'w CompressorWeights<'a>>>,
    ready: Option<Prepared>,
    pending_query: Option<(Prepared, bool)>,
    pending_commit: Option<PendingCommit>,
    /// Slots a device-ordered direct commit advanced before its queued write
    /// completed (see `WindowWave::unsettled`, hunt C #2).
    unsettled: Vec<usize>,
    replica: Option<(std::rc::Rc<SourceReplica<'a>>,
        crate::shared::memory::peer_publication::PeerPublication<'a>)>,
    commit_staging: HostAllocation<'a>,
    /// Commit destinations: their own pinned buffer. An async H2D reads pinned
    /// staging when it executes, so no two queued uses share one (the producer's
    /// descriptors/positions copy may not have run when a device-ordered commit
    /// is staged, #815).
    commit_destinations: HostAllocation<'a>,
}
impl<'a> CompressorWave<'_, 'a> {
    fn stream(&self) -> &LoadStream<'a> { self.own_stream.as_ref().unwrap_or(&self.storage.stream) }
    fn kernel(&self) -> &V41Compressor<'a> { &self.storage.kernel }
    fn planes(&self) -> &CompressorPlanes<'a> { &self.storage.planes[self.plane] }
    fn kv_values(&self) -> CuteafdDeviceBuffer { self.window.apply(self.planes().kv_values.buffer, V41Kv::COMPRESSED_VALUE_BYTES) }
    fn kv_scales(&self) -> CuteafdDeviceBuffer { self.window.apply(self.planes().kv_scales.buffer, V41Kv::COMPRESSED_SCALE_BYTES) }
    pub fn startup_index_geometry(&self, state: &CompressorState<'_>, rows: usize) -> Result<IndexScoreGeometry> {
        ensure!(self.ready.is_none() && self.pending_query.is_none() && self.pending_commit.is_none()
            && !self.window.is_windowed() && rows > 0 && rows <= self.capacity
            && state.layer == self.weights.layer, "startup index source geometry requires idle matching owner");
        let cache = state.source_cache().view(0, 0);
        let mut proposal_packed = self.index_packed();
        let mut proposal_scales = self.index_scales();
        proposal_packed.bytes = rows * 64;
        proposal_scales.bytes = rows * 4;
        Ok(IndexScoreGeometry { packed: cache.packed, scales: cache.scales,
            pool_pages: cache.pool_pages, pool_rows: cache.pool_rows,
            proposal_packed, proposal_scales, capacity: rows })
    }
    fn index_packed(&self) -> CuteafdDeviceBuffer { self.window.apply(self.planes().index_packed.buffer, 64) }
    fn index_scales(&self) -> CuteafdDeviceBuffer { self.window.apply(self.planes().index_scales.buffer, 4) }
    fn cache_destinations(&self) -> CuteafdDeviceBuffer { self.window.apply(self.planes().cache_destinations.buffer, 8) }
    fn projected(&self) -> CuteafdDeviceBuffer { self.planes().projected.buffer }
    fn scores(&self) -> Option<CuteafdDeviceBuffer> { self.planes().scores.as_ref().map(|s| s.buffer) }
    /// Records this wave's production of the layer (host order = stream order).
    fn mark_produced(&mut self) {
        let epoch = self.planes().epoch.get() + 1;
        self.planes().epoch.set(epoch);
        self.produced = epoch;
    }
    /// The carry scratch still holds this wave's production.
    fn carry_intact(&self) -> bool {
        #[cfg(test)]
        if SKIP_CARRY_CHECK.with(|skip| skip.get()) { return true; }
        self.planes().epoch.get() == self.produced
    }
    /// Selects this slot's unit rows in the storage's planes, at rest
    /// (`shared::memory::row_window`). Windowed production runs eagerly.
    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        crate::shared::memory::row_window::require_rest(self.ready.is_some() || self.pending_query.is_some() || self.pending_commit.is_some(),
            "compressor", "a proposal or commit is pending")?;
        if let Some(range) = window.range() {
            ensure!(range.end <= self.storage.rows && range.len() <= self.capacity,
                "compressor window {range:?} outside {} rows or wider than the {}-row unit",
                self.storage.rows, self.capacity);
        }
        self.window = window;
        Ok(())
    }
}
impl<'w, 'a> CompressorWave<'w, 'a> {
    pub fn device_bytes(layer: usize, rows: usize) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid compressor row capacity"
        );
        CompressorStorage::device_bytes(&[layer], rows, rows)
    }
    /// Packed BF16 [sum(chunk.tokens),5120], in chunk order. Finish all producer
    /// writes before execution, and keep this borrowed storage live until drop.
    pub fn input(&self) -> CuteafdDeviceBuffer {
        self.storage.input.buffer
    }
    fn synchronize(&self) -> Result<()> {
        unsafe { self.stream().library.cuda_stream_synchronize(self.stream().raw) }
    }
    fn prepare(
        &mut self,
        state: &CompressorState<'_>,
        chunks: &[CompressorChunk],
    ) -> Result<Prepared> {
        ensure!(self.pending_query.is_none(), "cache query production pending");
        ensure!(self.pending_commit.is_none(), "compressor commit pending");
        self.ready = None;
        ensure!(
            state.layer == self.weights.layer,
            "compressor source layer differs"
        );
        ensure!(
            !chunks.is_empty() && chunks.len() <= state.slot_count,
            "invalid compressor batch count"
        );
        ensure!(
            state.index.packed.buffer.device_id == self.storage.input.buffer.device_id,
            "compressor index cache device differs"
        );
        if let Some(pending) = &state.pending {
            ensure!(
                pending[0].buffer.device_id == self.storage.input.buffer.device_id,
                "compressor state device differs"
            );
        }
        let snapshot = reserve_source_snapshot()?;
        let mut result = Prepared {
            snapshot,
            owner: state.owner,
            chunks: chunks.to_vec(),
            versions: vec![],
            offsets: vec![],
            descriptors: vec![],
            completed: vec![],
            rows: 0,
        };
        let mut seen = [false; cuteafd_core::V41_MAX_REQUESTS];
        for chunk in chunks {
            let slot = state.validate(chunk.lease)?;
            ensure!(
                !seen[slot] && chunk.tokens > 0,
                "duplicate or empty compressor chunk"
            );
            seen[slot] = true;
            ensure!(
                chunk.position == state.slots[slot].end,
                "compressor position is not the committed end"
            );
            chunk
                .position
                .checked_add(u64::from(chunk.tokens))
                .context("compressor position overflow")?;
            let end = result
                .rows
                .checked_add(chunk.tokens as usize)
                .context("compressor row overflow")?;
            ensure!(
                end <= self.capacity,
                "compressor batch exceeds row capacity"
            );
            ensure!(
                chunk.position + u64::from(chunk.tokens) <= 1048576,
                "compressor chunk exceeds model context"
            );
            result.versions.push(state.slots[slot].version);
            result.offsets.push(result.rows);
            for j in 0..chunk.tokens as usize {
                let pos = chunk.position + j as u64;
                let row = result.rows + j;
                if self.weights.ratio == 1 || pos % 2 == 1 {
                    result.completed.push(CompressorLatentRow {
                        lease: chunk.lease,
                        source_row: row as u32,
                        position: pos + 1 - self.weights.ratio as u64,
                    });
                }
                result.descriptors.push(if pos % 2 == 0 {
                    u64::MAX
                } else if j == 0 {
                    slot as u64
                } else {
                    (state.slot_count + row - 1) as u64
                });
            }
            result.rows = end;
        }
        ensure!(self.window.admits(result.rows), "compressor rows differ from the unit's window");
        // Host prepare order is this stream's production order: a later
        // production of the layer overwrites the carry scratch.
        self.mark_produced();
        Ok(result)
    }
    /// Host-synchronous upload (legacy-stream copies). Those do not order
    /// with the non-blocking producer stream, which other slots may share, so
    /// it drains first: no queued production still reads the shared
    /// positions/descriptors scratch or this slot's staging.
    fn upload(&mut self, prepared: &Prepared) -> Result<()> {
        let library = self.stream().library;
        self.synchronize()?;
        let offset = if self.weights.ratio == 2 { prepared.rows * 8 } else { 0 };
        let bytes = self.staging.bytes_mut();
        if let Some(device) = self.storage.descriptors.as_ref().filter(|_| self.weights.ratio == 2) {
            for (chunk, value) in bytes[..offset]
                .chunks_exact_mut(8)
                .zip(&prepared.descriptors)
            {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
            library.copy_h2d(device.buffer, &bytes[..offset])?;
        }
        let positions = &mut bytes[offset..offset + prepared.rows * 8];
        positions.fill(0);
        for row in &prepared.completed {
            positions[row.source_row as usize * 8..row.source_row as usize * 8 + 8]
                .copy_from_slice(&row.position.to_ne_bytes());
        }
        library.copy_h2d(self.storage.positions.buffer, positions)?;
        Ok(())
    }
    fn upload_queued(&mut self, prepared: &Prepared) -> Result<()> {
        let host = self.staging.buffer;
        let offset = if self.weights.ratio == 2 { prepared.rows * 8 } else { 0 };
        let bytes = self.staging.bytes_mut();
        for (dst, value) in bytes[..offset].chunks_exact_mut(8).zip(&prepared.descriptors) {
            dst.copy_from_slice(&value.to_ne_bytes());
        }
        let positions = &mut bytes[offset..offset + prepared.rows * 8];
        positions.fill(0);
        for row in &prepared.completed {
            positions[row.source_row as usize * 8..row.source_row as usize * 8 + 8]
                .copy_from_slice(&row.position.to_ne_bytes());
        }
        unsafe {
            if let Some(device) = self.storage.descriptors.as_ref().filter(|_| self.weights.ratio == 2) {
                self.stream().library.copy_host_buffer_h2d_async(device.buffer, host, offset, self.stream().raw)?;
            }
            let mut positions = host;
            positions.ptr = host.ptr.cast::<u8>().add(offset).cast();
            positions.bytes = prepared.rows * 8;
            self.stream().library.copy_host_buffer_h2d_async(self.storage.positions.buffer, positions,
                prepared.rows * 8, self.stream().raw)
        }
    }
    unsafe fn enqueue(&self, state: &CompressorState<'_>, rows: usize) -> Result<()> {
        unsafe {
            self.norm.backbone_frequencies(
                self.storage.positions.buffer,
                self.storage.frequencies.buffer,
                rows as u32,
                self.weights.layer as u32,
                self.stream().raw,
            )?;
            self.kernel().project(
                self.storage.input.buffer,
                self.weights.tensors.get(&self.weights.names[0])?,
                self.projected(),
                rows,
                self.weights.ratio,
                self.stream().raw,
            )?;
            if let Some(pending) = &state.pending {
                self.kernel().project(
                    self.storage.input.buffer,
                    self.weights.tensors.get(&self.weights.names[2])?,
                    self.scores().unwrap(),
                    rows,
                    2,
                    self.stream().raw,
                )?;
                self.kernel().pool(
                    self.projected(),
                    self.scores().unwrap(),
                    pending[0].buffer,
                    pending[1].buffer,
                    self.storage.descriptors.as_ref().unwrap().buffer,
                    self.weights.tensors.get(&self.weights.names[1])?,
                    self.storage.output.buffer,
                    rows,
                    state.slot_count,
                    self.stream().raw,
                )?;
            } else {
                self.norm.norm(
                    self.projected(),
                    self.weights.tensors.get(&self.weights.names[1])?,
                    None,
                    self.storage.output.buffer,
                    rows as u32,
                    512,
                    self.stream().raw,
                )?;
            }
            match &self.weights.wk {
                CompressorWkBackend::Bf16 => {
                    self.kernel().index_project(
                        self.storage.output.buffer,
                        self.weights
                            .tensors
                            .get(&self.weights.names[self.weights.names.len() - 2])?,
                        self.storage.index_projected.buffer,
                        rows,
                        self.stream().raw,
                    )?;
                }
                CompressorWkBackend::Trellis { wk, .. } => {
                    let (matrix, step) = self
                        .storage
                        .wk_trellis
                        .as_ref()
                        .context("compressor FITQ 2.0 indexer.wk missing trellis scratch")?;
                    matrix.begin_step(self.stream().raw, *step);
                    matrix.launch(
                        rows,
                        self.storage.output.buffer,
                        wk,
                        self.storage.index_projected.buffer,
                        self.stream().raw,
                    )?;
                }
            }
            self.norm.norm(
                self.storage.index_projected.buffer,
                self.weights
                    .tensors
                    .get(&self.weights.names[self.weights.names.len() - 1])?,
                Some(self.storage.frequencies.buffer),
                self.storage.index_key.buffer,
                rows as u32,
                128,
                self.stream().raw,
            )?;
            self.kernel().index_pack(
                self.storage.index_key.buffer,
                self.index_packed(),
                self.index_scales(),
                rows,
                self.stream().raw,
            )?;
            self.kv.pack(
                self.storage.output.buffer,
                Some(self.storage.frequencies.buffer),
                self.kv_values(),
                self.kv_scales(),
                rows,
                self.stream().raw,
            )?;
        }
        Ok(())
    }
    pub fn capture_startup(&mut self, state: &CompressorState<'_>, rows: &[usize]) -> Result<()> {
        ensure!(self.ready.is_none() && self.pending_query.is_none() && self.pending_commit.is_none()
            && !self.window.is_windowed() && state.layer == self.weights.layer,
            "compressor startup requires an idle matching owner");
        self.stream().require_complete()?;
        let keys: Vec<_> = rows.iter().map(|&row| (row, state.owner)).collect();
        let _ = keys;
        for &row in rows {
            ensure!(row > 0 && row <= self.capacity, "compressor startup row exceeds capacity");
            let library = self.stream().library;
            let stream = self.stream().raw;
            // SAFETY: the real admitted state pins ratio-two pending buffers.
            // Capture records proposal kernels only, without execution/commit.
            let Some(mut ticket) = self.retained_graphs.cache_ticket(&(row, state.owner),
                super::graph_policy::pinned_shape(self.storage.input.buffer.device_id, row as u32), None) else { continue };
            let captured = unsafe { crate::shared::decode_graph::capture(library, stream, &mut ticket,
                || self.enqueue(state, row)) }?;
            if let Some((graph, nodes, width, spans, _)) = captured {
                self.insert_graph(graph, row, state.owner, ticket, nodes as u64, width, spans)?;
            }
            crate::shared::decode_graph::device::observe_device(library, self.storage.input.buffer.device_id)?;
        }

        self.graph = None;
        Ok(())
    }
    /// # Safety
    /// Query and admitted state slots stay alive and immutable until poll_query
    /// completes or abort_query drains. Peer work may use only disjoint slots.
    pub unsafe fn enqueue_query(&mut self, state: &CompressorState<'_>, chunks: &[CompressorChunk],
        query: &crate::families::deepseek_v41::v41_attention_query::AttentionQueryOutput<'_>) -> Result<()> {
        let prepared = self.prepare(state, chunks)?;
        ensure!(query.binding()?.layer() == self.weights.layer && query.layer == self.weights.layer
            && query.rows == prepared.rows && query.hidden.bytes == prepared.rows * 10240
            && query.hidden.device_id == self.storage.input.buffer.device_id
            && query.tokens()?.iter().copied().eq(chunks.iter().flat_map(|c|
                c.position..c.position + u64::from(c.tokens))), "queued cache query differs");
        let forced_eager = crate::shared::decode_graph::census::eager("layer_row")
            || !super::graph_policy::captures_shape(prepared.rows as u32) || self.window.is_windowed();
        if !forced_eager { self.select_graph(prepared.rows, state.owner, false)?; }
        let capture = !forced_eager && self.graph.is_none();
        let result = (|| -> Result<()> {
            // Reads only the normalized layer input: overlap the query projections.
            unsafe { crate::shared::memory::chain::join_fork(self.stream().library, self.stream().raw)?; }
            unsafe { self.stream().library.copy_d2d_async(self.storage.input.buffer, query.hidden,
                query.hidden.bytes, self.stream().raw)?; }
            self.upload_queued(&prepared)?;
            unsafe {
                if crate::shared::decode_graph::census::dispatch(self.stream().library, self.stream().raw, c"layer_row",
                    prepared.rows, if capture || forced_eager { None } else { self.selected_graph().map(|(raw, _, _)| raw) },
                    || self.enqueue(state, prepared.rows))? { self.retained_graphs.record_launch(); }
                Ok(())
            }
        })();
        self.pending_query = Some((prepared, capture));
        if let Err(error) = result { self.abort_query()?; return Err(error); }
        Ok(())
    }
    /// # Safety
    /// Preserve the enqueue_query ownership contract. Capture never suspends.
    pub unsafe fn poll_query(&mut self, state: &CompressorState<'_>) -> Result<bool> {
        let result = (|| -> Result<bool> {
            let (prepared, capture) = self.pending_query.as_ref().context("no queued cache query")?;
            ensure!(prepared.owner == state.owner, "queued cache owner differs");
            let chained = crate::shared::memory::chain::active();
            if !chained && !unsafe { self.stream().library.cuda_stream_query(self.stream().raw)? } { return Ok(false); }
            let ticket = if *capture { self.retained_graphs.cache_ticket(&(prepared.rows, state.owner),
                super::graph_policy::pinned_shape(self.storage.input.buffer.device_id, prepared.rows as u32), None) } else { None };
            if let Some(mut ticket) = ticket {
                // SAFETY: recording queues this wave's own work on its stream and runs nothing.
                let captured = unsafe { crate::shared::decode_graph::capture(self.stream().library, self.stream().raw, &mut ticket,
                    || self.enqueue(state, prepared.rows)) }?;
                if let Some((graph, nodes, width, spans, _)) = captured {
                    self.insert_graph(graph, prepared.rows, state.owner, ticket, nodes as u64, width, spans)?;
                }
                // Eager proposal is complete. Capture records future work without
                // committing cache state; publish the existing result below.
            }
            if chained { unsafe { crate::shared::memory::chain::finish(self.stream().library, self.stream().raw)?; } }
            self.ready = Some(self.pending_query.take().unwrap().0);
            self.output(state)?;
            Ok(true)
        })();
        if result.is_err() { self.abort_query()?; }
        result
    }
    pub fn abort_query(&mut self) -> Result<()> {
        if self.pending_query.is_some() { self.synchronize()?; }
        self.pending_query = None;
        self.ready = None;
        Ok(())
    }
    /// Consume the exact normalized hidden rows used by a bound attention query.
    /// # Safety
    /// Query producers have completed; no external writes race query or cache
    /// storage. The batch's request identities correspond to these hidden rows.
    pub unsafe fn execute_query<'s>(
        &'s mut self,
        state: &'s CompressorState<'_>,
        chunks: &[CompressorChunk],
        query: &crate::families::deepseek_v41::v41_attention_query::AttentionQueryOutput<'_>,
    ) -> Result<CompressorOutput<'s>> {
        self.ready = None;
        let prepared = self.prepare(state, chunks)?;
        ensure!(query.binding()?.layer() == self.weights.layer
            && query.layer == self.weights.layer
            && query.rows == prepared.rows
            && query.hidden.bytes == prepared.rows * 10240
            && query.hidden.device_id == self.storage.input.buffer.device_id
            && query.tokens()?.iter().copied().eq(chunks.iter().flat_map(|c|
                c.position..c.position + u64::from(c.tokens))),
            "compressor query layer, rows or positions differ");
        // Windowed units run eagerly: graphs bake row-0 plane pointers.
        let uncaptured = !super::graph_policy::captures_shape(prepared.rows as u32) || self.window.is_windowed();
        if crate::shared::memory::chain::active() && self.pending_query.is_none()
            && (uncaptured || self.selected_graph().is_some_and(|(_, n, o)| n == prepared.rows && o == state.owner)) {
            // Order the producer on the chain (forked from the query's
            // normalized input) instead of draining it on the host: a captured
            // shape replays, an uncaptured prefill width launches eagerly.
            let graph = if uncaptured { None } else {
                // The guard only checks liveness; count this actual chain replay once.
                self.retained_graphs.cached_launch(&(prepared.rows, state.owner)).map(|graph| graph.raw)
            };
            let queued = (|| -> Result<()> { unsafe {
                crate::shared::memory::chain::join_fork(self.stream().library, self.stream().raw)?;
                self.stream().library.copy_d2d_async(self.storage.input.buffer, query.hidden,
                    query.hidden.bytes, self.stream().raw)?;
                self.upload_queued(&prepared)?;
                if crate::shared::decode_graph::census::dispatch(self.stream().library, self.stream().raw, c"layer_row",
                    prepared.rows, graph, || self.enqueue(state, prepared.rows))? { self.retained_graphs.record_launch(); }
                crate::shared::memory::chain::finish(self.stream().library, self.stream().raw)
            } })();
            if let Err(error) = queued { self.synchronize()?; return Err(error); }
            self.ready = Some(prepared);
            return self.output(state);
        }
        crate::shared::memory::chain::settle(self.stream().library)?;
        self.synchronize()?;
        self.stream().library.copy_d2d(self.storage.input.buffer, query.hidden, query.hidden.bytes)?;
        if uncaptured {
            // An uncached prefill tail: run it once eagerly, never capture it.
            return unsafe { self.execute(state, chunks) };
        }
        self.select_graph(prepared.rows, state.owner, true)?;
        if self.graph.is_none() {
            unsafe { self.capture(state, chunks)?; }
            return self.output(state);
        }
        unsafe { self.replay(state, chunks) }
    }
    /// # Safety
    /// Finite input rows follow chunk order on this device, with producer writes
    /// complete. No external writes may race this wave or committed state.
    pub unsafe fn execute<'s>(
        &'s mut self,
        state: &'s CompressorState<'_>,
        chunks: &[CompressorChunk],
    ) -> Result<CompressorOutput<'s>> {
        let prepared = self.prepare(state, chunks)?;
        self.upload(&prepared)?;
        let launched = unsafe { self.enqueue(state, prepared.rows) };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(prepared);
        self.output(state)
    }
    /// # Safety
    /// Same input contract as execute. The drained eager proposal stays published and never commits.
    pub unsafe fn capture(
        &mut self,
        state: &CompressorState<'_>,
        chunks: &[CompressorChunk],
    ) -> Result<()> {
        self.ready = None;
        ensure!(self.graph.is_none() && !self.window.is_windowed(), "compressor graph already captured or windowed");
        unsafe {
            self.execute(state, chunks)?;
        }
        // Preserve the completed proposal identity; preparing again would
        // invalidate the eager result without running any replacement work.
        let prepared = self.ready.take().context("compressor capture eager output missing")?;
        let Some(mut ticket) = self.retained_graphs.cache_ticket(&(prepared.rows, state.owner),
            super::graph_policy::pinned_shape(self.storage.input.buffer.device_id, prepared.rows as u32), None) else {
                self.ready = Some(prepared);
                return Ok(());
            };
        // SAFETY: recording queues this wave's own work on its stream and runs nothing.
        let captured = unsafe { crate::shared::decode_graph::capture(self.stream().library, self.stream().raw, &mut ticket,
            || self.enqueue(state, prepared.rows)) }?;
        if let Some((graph, nodes, width, spans, _)) = captured {
            self.insert_graph(graph, prepared.rows, state.owner, ticket, nodes as u64, width, spans)?;
        }
        self.ready = Some(prepared);
        Ok(())
    }
    /// # Safety
    /// Same input contract as execute; state owner and live rows match capture.
    pub unsafe fn replay<'s>(
        &'s mut self,
        state: &'s CompressorState<'_>,
        chunks: &[CompressorChunk],
    ) -> Result<CompressorOutput<'s>> {
        let prepared = self.prepare(state, chunks)?;
        ensure!(!self.window.is_windowed(), "windowed compressor production is eager");
        let (graph, rows, owner) = self.selected_graph().context("compressor graph is not captured")?;
        ensure!(
            rows == prepared.rows && owner == state.owner,
            "compressor capture binding differs"
        );
        self.upload(&prepared)?;
        let launched = unsafe {
            crate::shared::decode_graph::census::dispatch(self.stream().library, self.stream().raw, c"layer_row",
                rows, Some(graph), || self.enqueue(state, rows))
                .map(|replayed| if replayed { self.retained_graphs.record_launch(); })
        };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(prepared);
        self.output(state)
    }
    pub fn output<'s>(&'s self, state: &'s CompressorState<'_>) -> Result<CompressorOutput<'s>> {
        let prepared = self
            .ready
            .as_ref()
            .context("compressor output incomplete")?;
        ensure!(
            prepared.owner == state.owner,
            "compressor output state differs"
        );
        for (i, chunk) in prepared.chunks.iter().enumerate() {
            let slot = state.validate(chunk.lease)?;
            ensure!(
                state.slots[slot].version == prepared.versions[i]
                    && state.slots[slot].end == chunk.position,
                "stale compressor output"
            );
        }
        let mut buffer = self.storage.output.buffer;
        buffer.bytes = prepared.rows * 1024;
        // The scratch (output, frequencies, index key) is only current until
        // the storage's next production; the planes are this unit's rows.
        let mut frequencies = self.storage.frequencies.buffer;
        frequencies.bytes = prepared.rows * 256;
        let mut index_key = self.storage.index_key.buffer;
        index_key.bytes = prepared.rows * 256;
        let mut index_packed = self.index_packed();
        index_packed.bytes = prepared.rows * 64;
        let mut index_scales = self.index_scales();
        index_scales.bytes = prepared.rows * 4;
        let mut kv_values = self.kv_values();
        kv_values.bytes = prepared.rows * V41Kv::COMPRESSED_VALUE_BYTES;
        let mut kv_scales = self.kv_scales();
        kv_scales.bytes = prepared.rows * V41Kv::COMPRESSED_SCALE_BYTES;
        Ok(CompressorOutput {
            kv_values,
            kv_scales,
            buffer,
            index_key,
            index_packed,
            index_scales,
            frequencies,
            completed: &prepared.completed,
        })
    }
    /// Validate the entire wave's owner/generations/versions before exposing a
    /// request's strided completed rows. Ratio-two incomplete rows are skipped.
    pub fn index_proposal<'s>(
        &'s self,
        state: &'s CompressorState<'_>,
        lease: CompressorLease,
    ) -> Result<IndexProposal<'s>> {
        let output = self.output(state)?;
        let prepared = self
            .ready
            .as_ref()
            .context("compressor output incomplete")?;
        let i = prepared
            .chunks
            .iter()
            .position(|c| c.lease == lease)
            .context("request is absent from compressor proposal")?;
        let chunk = prepared.chunks[i];
        let step = self.weights.ratio as u64;
        let end = chunk.position + u64::from(chunk.tokens);
        let start = chunk.position / step;
        let count = end / step - start;
        let offset = prepared.offsets[i] as u64
            + if step == 2 && chunk.position % 2 == 0 {
                1
            } else {
                0
            };
        Ok(IndexProposal {
            request: state.request_id(lease)?,
            binding: IndexBinding {
                snapshot: prepared.snapshot,
                lease,
            },
            source_layer: self.weights.layer,
            cache: state.index_cache(lease)?,
            kv_cache: state.kv_cache(lease)?,
            kv_values: output.kv_values,
            kv_scales: output.kv_scales,
            packed: output.index_packed,
            scales: output.index_scales,
            capacity: prepared.rows,
            first_token: chunk.position,
            end_token: end,
            start,
            count,
            offset,
            step,
            committed: false,
            _wave: std::marker::PhantomData,
        })
    }
    /// Validate an enclosing cache transaction's exact request order/proposal.
    pub fn validate_batch(
        &self,
        state: &CompressorState<'_>,
        chunks: &[CompressorChunk],
    ) -> Result<()> {
        let prepared = if self.pending_commit.is_some() { self.validate_pending_commit(state)? }
            else { self.output(state)?; self.ready.as_ref().context("compressor output incomplete")? };
        ensure!(
            prepared.chunks.len() == chunks.len()
                && prepared.chunks.iter().zip(chunks).all(|(a, b)|
                    a.lease == b.lease && a.position == b.position && a.tokens == b.tokens),
            "compressor transaction proposal differs"
        );
        Ok(())
    }
    /// Switch only after prior launches finish. Graphs bind the cache owner and
    /// lane workspace, while current request descriptors are uploaded on replay.
    fn select_graph(&mut self, rows: usize, owner: u64, _drain: bool) -> Result<()> {
        ensure!(self.pending_query.is_none() && self.pending_commit.is_none(),
            "cannot switch a pending cache producer graph");
        self.ready = None;
        self.graph = self.retained_graphs.cached_launch(&(rows, owner)).map(|_| (rows, owner));
        Ok(())
    }
    fn selected_graph(&self) -> Option<(*mut c_void, usize, u64)> {
        let (rows, owner) = self.graph?;
        Some((self.retained_graphs.get(&(rows, owner))?.raw, rows, owner))
    }
    fn insert_graph(&mut self, graph: *mut c_void, rows: usize, owner: u64,
        ticket: crate::shared::decode_graph::CaptureTicket, nodes: u64, width: usize, spans: bool) -> Result<()> {
        let library = self.stream().library;
        let device = library.cuda_get_device()?;
        // SAFETY: weights are borrowed and the containing wave retains workspace
        // and buffers; the cache owner is unchanged until a drained bank clear.
        let exec = unsafe { GraphOwner::new(library, device, graph, self.weights)? };
        crate::shared::decode_graph::census::capture_device_key("deepseek_v41", "compressor",
            &self.retained_graphs as *const _ as usize, device, None, &(rows, owner), graph);
        self.retained_graphs.cache_commit((rows, owner), exec, ticket, nodes, width, spans);
        self.graph = Some((rows, owner));
        tracing::debug!(target: "cuteafd::graph_capture", site = "compressor", rows,
            layer = self.weights.layer, device, binding = owner,
            bank = ?(&self.retained_graphs as *const _), "captured graph binding");
        Ok(())
    }
    pub fn visit_graph_banks(&mut self,
        f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn crate::shared::decode_graph::CacheAttached) -> Result<()>,
    ) -> Result<()> {
        f(self.storage.input.buffer.device_id, "compressor", false, &mut self.retained_graphs)
    }
    pub fn clear_graph(&mut self) -> Result<()> {
        self.clear_graph_inner(true)
    }
    fn clear_graph_inner(&mut self, drain: bool) -> Result<()> {
        ensure!(self.pending_query.is_none(), "cannot clear pending cache query");
        ensure!(self.pending_commit.is_none(), "cannot reset a pending source commit");
        self.ready = None;
        if drain { self.synchronize()?; } else { self.stream().require_complete()?; }
        self.graph = None;
        self.retained_graphs.cache_clear_drained();
        Ok(())
    }
}
impl Drop for CompressorWave<'_, '_> {
    fn drop(&mut self) {
        if let Err(error) = self.synchronize() { crate::shared::decode_graph::fatal_drain(Err(error), "source commit"); }
        self.pending_query = None;
        self.pending_commit = None;
        if let Err(error) = self.clear_graph() {
            crate::shared::decode_graph::fatal_drain(Err(error), "compressor");
        }
    }
}

impl<'a> CompressorState<'a> {
    /// The source page cache, for the host cache's page copies and allocations.
    pub fn source_cache(&self) -> &source_cache::SourceCache<'a> {
        &self.index
    }
}

#[cfg(test)]
impl<'a> CompressorWeights<'a> {
    pub fn fixture(library: &'a NativeLibrary, layer: usize) -> Result<Self> {
        let ratio = ratio(layer)?;
        let names = Self::names(layer)?;
        let tensors = NativeRtxTensors::compressor_fixture(library, layer, ratio)?;
        Ok(Self { library, tensors, wk: CompressorWkBackend::Bf16, layer, ratio, names })
    }
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.tensors.visit(prefix, f);
    }
}

#[cfg(test)]
mod cold_capture_tests {
    use super::*;
    use crate::shared::decode_graph::CacheAttached;
    use crate::families::deepseek_v41::v41_attention_query::{AttentionQueryOutput, AttentionQueryWeights};
    use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};

    fn read_output_bytes(library: &NativeLibrary, output: &CompressorOutput<'_>) -> Result<Vec<Vec<u8>>> {
        [
            output.buffer,
            output.index_key,
            output.index_packed,
            output.index_scales,
            output.kv_values,
            output.kv_scales,
        ]
        .into_iter()
        .map(|buffer| {
            let mut bytes = vec![0u8; buffer.bytes];
            library.copy_d2h_quiescent(&mut bytes, buffer)?;
            Ok(bytes)
        })
        .collect()
    }

    /// Regression test for #2914 and #894: when `CompressorWave::capture` gets no
    /// graph (too small, a rejected donor update, or no GPU memory for it),
    /// `execute_query` must keep `ready` published so `output`, `index_proposal`
    /// and `validate_batch` succeed and match an eager `execute` reference.
    #[test]
    fn execute_query_publishes_ready_output_without_a_graph() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let site = |name: &'static str| Site {
            name,
            cycle: Cycle::Decode,
            preference: Preference::Capture,
            bootstrap: 10,
            basis: Basis::Bytes,
            spans_devices: false,
        };
        let mut synth_device = -291_400i32;

        for layer in [2usize, 20usize] {
            let weights = CompressorWeights::fixture(&library, layer)?;
            let mut state = CompressorState::new(&library, layer, 4, 8, usize::MAX)?;
            let leases = [
                state.begin_request(0, 101)?,
                state.begin_request(1, 102)?,
                state.begin_request(2, 103)?,
                state.begin_request(3, 104)?,
            ];
            let chunks = [
                CompressorChunk { lease: leases[0], position: 0, tokens: 2 },
                CompressorChunk { lease: leases[1], position: 0, tokens: 2 },
                CompressorChunk { lease: leases[2], position: 0, tokens: 2 },
                CompressorChunk { lease: leases[3], position: 0, tokens: 2 },
            ];
            let tokens: Vec<u64> = chunks
                .iter()
                .flat_map(|c| c.position..c.position + u64::from(c.tokens))
                .collect();
            let input_bytes: Vec<u8> = (0..tokens.len() * 5120)
                .flat_map(|i| (((i * 29 + layer * 13) % 251) as u16).to_ne_bytes())
                .collect();
            let query_hidden = DeviceAllocation::new(&library, input_bytes.len(), crate::shared::memory::TEST)?;
            library.copy_h2d(query_hidden.buffer, &input_bytes)?;
            let query = AttentionQueryOutput::for_test(layer, query_hidden.buffer, &tokens)?;

            // Eager reference via direct `execute`.
            let mut reference = weights.wave(16, usize::MAX)?;
            library.copy_h2d(reference.input(), &input_bytes)?;
            let ran = fixture.ran_operations(&library)?;
            // SAFETY: CPU fixture owns initialized inputs for this call.
            let expected = unsafe {
                let output = reference.execute(&state, &chunks)?;
                read_output_bytes(&library, &output)?
            };
            let step = fixture.ran_operations(&library)? - ran;
            assert!(step > 0 && expected[0].iter().any(|&b| b != 0));

            // `execute_query` -> `capture` -> eager fallback: a graph too small to keep, and #894's
            // out of memory at begin, while recording, at the end and while instantiating.
            for status in [cuteafd_ffi::CUTEAFD_STATUS_GRAPH_TOO_SMALL, 13, 14,
                cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, 15] {
                let mut wave = weights.wave(16, usize::MAX)?;
                wave.retained_graphs.attach_device_for_test(synth_device, 100, site("Compressor.2914.eager"))?;
                synth_device -= 1;
                for attempt in 0..3 {
                    // Memory is back for the later attempts: the key must still not be captured.
                    fixture.configure_capture(&library, if attempt == 0 { status } else { 0 })?;
                    let ran = fixture.ran_operations(&library)?;
                    // SAFETY: CPU fixture owns initialized query/cache operands for this call.
                    let result = unsafe { wave.execute_query(&state, &chunks, &query) };
                    fixture.configure_capture(&library, 0)?;
                    let context = format!("layer {layer}, status {status}, attempt {attempt}");
                    let actual = read_output_bytes(&library, &result.context(context.clone())?)?;
                    assert_eq!(fixture.ran_operations(&library)? - ran, step, "{context}: the step runs once");
                    assert!(wave.ready.is_some(), "{context}: ready must stay published");
                    assert!(wave.selected_graph().is_none(), "{context}: no graph may be retained");
                    assert_eq!(actual, expected, "{context}: output differs from the eager reference");
                    wave.retained_graphs.cache_measured(0);
                }
                wave.validate_batch(&state, &chunks)?;
                for lease in leases {
                    assert_eq!(wave.index_proposal(&state, lease)?.source_layer, layer);
                }
            }
        }
        Ok(())
    }

    /// #894 on a real GPU: a V4.1 step whose capture finds no GPU memory gives the same output
    /// without a graph, and is captured once the memory is back. Synthetic weights.
    #[test]
    #[ignore = "fills one whole CUDA GPU; requires CUTEAFD_NATIVE_LIB and the card's lock, not under WSL"]
    fn execute_query_survives_a_gpu_without_memory_for_its_graph() -> Result<()> {
        use crate::shared::decode_graph::{device, exhaustion::ExhaustedGpu};
        use crate::shared::memory::device::Device;
        let path = std::env::var_os("CUTEAFD_NATIVE_LIB").context("CUTEAFD_NATIVE_LIB is not set")?;
        let library = cuteafd_ffi::test_support::load_sealed_library(std::path::Path::new(&path))?;
        library.cuda_set_device(0)?;
        // Otherwise the cache sees that the GPU is full and does not try the capture.
        device::set_physical_floor(Some("0".into()))?;
        let bf16 = |count: usize, value: &dyn Fn(usize) -> f32| -> Vec<u8> {
            (0..count).flat_map(|i| ((value(i).to_bits() >> 16) as u16).to_ne_bytes()).collect()
        };
        for layer in [2usize, 20] {
            let weights = CompressorWeights::fixture(&library, layer)?;
            let mut filled = Ok(());
            weights.visit("", &mut |name, buffer| {
                let values = bf16(buffer.bytes / 2, &|i| if name.contains("norm") { 1.0 } else { ((i * 37 % 61) as f32 - 30.0) / 1024.0 });
                if filled.is_ok() { filled = library.copy_h2d(buffer, &values); }
            });
            filled?;
            let mut state = CompressorState::new(&library, layer, 4, 8, usize::MAX)?;
            let chunks = (0..4).map(|slot| Ok(CompressorChunk {
                lease: state.begin_request(slot, 101 + slot as u64)?, position: 0, tokens: 2,
            })).collect::<Result<Vec<_>>>()?;
            let tokens: Vec<u64> = chunks.iter().flat_map(|c| c.position..c.position + u64::from(c.tokens)).collect();
            let input = bf16(tokens.len() * 5120, &|i| ((i * 29 % 127) as f32 - 63.0) / 64.0);
            let hidden = DeviceAllocation::new(&library, input.len(), crate::shared::memory::TEST)?;
            library.copy_h2d(hidden.buffer, &input)?;
            let query = AttentionQueryOutput::for_test(layer, hidden.buffer, &tokens)?;
            let mut reference = weights.wave(16, usize::MAX)?;
            library.copy_h2d(reference.input(), &input)?;
            // SAFETY: initialized inputs, and every owner outlives its wave's queued work.
            let expected = unsafe { read_output_bytes(&library, &reference.execute(&state, &chunks)?)? };
            assert!(expected[0].iter().any(|&byte| byte != 0));

            let attached = || -> Result<CompressorWave<'_, '_>> {
                let mut wave = weights.wave(16, usize::MAX)?;
                wave.retained_graphs.attach(&library, 0, 1 << 30, Site { name: "Compressor.894.full", cycle: Cycle::Decode,
                    preference: Preference::Capture, bootstrap: 2 << 20, basis: Basis::Bytes, spans_devices: false })?;
                Ok(wave)
            };
            // Returns whether the wave holds a graph, and how many proposals the step prepared.
            let run = |wave: &mut CompressorWave<'_, '_>, what: &str| -> Result<(bool, u64)> {
                let before = reserve_source_snapshot()?;
                // SAFETY: as above; the query's rows are complete.
                let output = unsafe { wave.execute_query(&state, &chunks, &query) }.with_context(|| what.to_owned())?;
                assert_eq!(read_output_bytes(&library, &output)?, expected, "layer {layer}, {what}: output");
                device::observe_device(&library, 0)?;
                Ok((wave.selected_graph().is_some(), reserve_source_snapshot()? - before))
            };
            let eager = |wave: &CompressorWave<'_, '_>| wave.retained_graphs.device_snapshot_for_test()
                .map_or(0, |cache| cache.cycles.values().map(|cycle| cycle.eager_runs).sum::<u64>());

            let (mut roomy, mut wave) = (attached()?, attached()?);
            let (graph, once) = run(&mut roomy, "with free memory")?;
            assert!(graph, "a GPU with free memory captures this step");
            run(&mut roomy, "replayed")?;

            let full = ExhaustedGpu::fill(Device { library: &library, id: 0 })?;
            let before = eager(&wave);
            let (graph, prepared) = run(&mut wave, "on a full GPU")?;
            assert!(!graph, "the capture found memory on a full GPU, so this run proves nothing");
            assert_eq!(eager(&wave), before, "the cache admitted this capture, so the GPU refused it");
            assert_eq!(prepared, once, "the step runs once, as it does beside a capture that succeeds");
            assert!(!run(&mut wave, "again on a full GPU")?.0);
            assert_eq!(eager(&wave), before + 1, "the refused key waits");

            drop(full);
            let mut steps = 1;
            while !run(&mut wave, "after the memory came back")?.0 {
                steps += 1;
                ensure!(steps <= 300, "the refused key was never captured again");
            }
            run(&mut wave, "replayed after the memory came back")?;
            println!("PASS layer {layer}: refused, ran once without a graph, captured again after {steps} steps");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires V4.1 checkpoint, AOT native library and CUDA GPU"]
    fn first_query_publishes_eager_result_with_admitted_or_denied_capture() -> Result<()> {
        // SAFETY: checkpoint, library, inputs and request state outlive every wave.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(
            &std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let query_weights = AttentionQueryWeights::load(&library, &catalog, 2, usize::MAX, 1 << 20)?;
        let weights = CompressorWeights::load(&library, &catalog, 2, usize::MAX, 1 << 20)?;
        let mut query = query_weights.wave(2, usize::MAX)?;
        let input: Vec<_> = (0..2 * 5120).flat_map(|i| {
            let value = ((i * 37 % 61) as f32 - 30.) / 32.;
            ((value.to_bits() >> 16) as u16).to_ne_bytes()
        }).collect();
        for admitted in [true, false] {
            let mut state = CompressorState::new(&library, 2, 1, 1, usize::MAX)?;
            let lease = state.begin_request(0, 1)?;
            let chunks = [CompressorChunk { lease, position: 0, tokens: 2 }];
            let mut wave = weights.wave(2, usize::MAX)?;
            wave.retained_graphs.attach(&library, 0, 256 << 20, Site {
                name: if admitted { "Compressor.cold.admitted" } else { "Compressor.cold.denied" },
                cycle: Cycle::Prefill, preference: Preference::Capture,
                bootstrap: if admitted { 2 << 20 } else { 1 << 30 },
                basis: Basis::Bytes, spans_devices: false,
            })?;
            // Startup recording must not publish or consume a request proposal.
            wave.capture_startup(&state, &[1])?;
            assert!(wave.ready.is_none());
            // SAFETY: preparation stages finite matching hidden rows and positions.
            let produced = unsafe { query.execute_tokens_prepared(&[0, 1], |stream, buffer| {
                library.copy_h2d(buffer, &input)?;
                unsafe { library.cuda_stream_synchronize(stream) }
            })? };
            // Obtain an eager reference from the identical normalized query input.
            library.copy_d2d(wave.input(), produced.hidden, produced.hidden.bytes)?;
            let expected = unsafe {
                let output = wave.execute(&state, &chunks)?;
                let mut bytes = vec![0; output.buffer.bytes];
                library.copy_d2h_quiescent(&mut bytes, output.buffer)?;
                bytes
            };
            let eager_snapshot = wave.ready.as_ref().context("eager proposal missing")?.snapshot;
            // First real query misses the startup row-1 key. Capture records,
            // but must return the completed eager row-2 proposal without replay.
            unsafe { wave.execute_query(&state, &chunks, &produced)?; }
            let prepared = wave.ready.as_ref().context("first query output unpublished")?;
            assert_eq!(prepared.snapshot, eager_snapshot + 2, "cold capture prepared more than its query and eager execution");
            assert_eq!(prepared.rows, 2);
            assert_eq!(wave.selected_graph().is_some(), admitted);
            let output = wave.output(&state)?;
            let mut actual = vec![0; output.buffer.bytes];
            library.copy_d2h_quiescent(&mut actual, output.buffer)?;
            assert_eq!(actual, expected, "cold result differs, admitted={admitted}");
            // A subsequent real query exercises replay or repeated eager denial.
            unsafe { wave.execute_query(&state, &chunks, &produced)?; }
            let output = wave.output(&state)?;
            library.copy_d2h_quiescent(&mut actual, output.buffer)?;
            assert_eq!(actual, expected, "next query differs, admitted={admitted}");
        }
        Ok(())
    }
}
