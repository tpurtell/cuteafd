//! Family caller for W7's native NoPE MLA chain. W9 supplies the owning
//! allocations, launch metadata and TP2 partial-sum exchange.
use cuteafd_core::MlaKvLayout;
use anyhow::{ensure, Context, Result};
use crate::shared::{memory::{device::{Allocation, Device, Stream}, Tag}, placement::layers::AttentionShare, prefix::view};
use cuteafd_core::prefix::ReuseRule;
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer, KimiMla, KimiMlaBatch, KimiMlaMode, KimiMlaWeights, MLA_PAGE_ROWS, MLA_RECORD_BYTES};
use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config};
use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode, placement::Placement};
use std::{ffi::c_void, rc::Rc};

/// MLA pages alone could resume at a page boundary, but KDA recurrent state
/// belongs to the captured frontier. The whole family must restore exactly.
pub const PREFIX_REUSE: ReuseRule = ReuseRule::EXACT;

pub struct Mla<'a> {
    native: MlaNative<'a>,
    layers: Vec<KimiAttention>,
}

enum MlaNative<'a> {
    Dense(KimiMla<'a>),
    Sparse { projection: cuteafd_ffi::KimiMlaProjection<'a>, attention: cuteafd_ffi::KimiSparseMla<'a> },
}

impl<'a> Mla<'a> {
    pub fn load(cfg: &KimiK3Config, programs: &'a Programs<'a>, heads: usize,
                       capacity: usize, mode: KimiMlaMode, cache_format: MlaKvLayout) -> Result<Self> {
        ensure!(cfg.hidden == 7168 && cfg.heads == 96 && cfg.q_lora_rank == 1536
            && cfg.kv_lora_rank == 512 && cfg.qk_nope_dim == 128 && cfg.qk_rope_dim == 64
            && cfg.v_head_dim == 128, "unsupported Kimi native MLA geometry");
        ensure!(cfg.mla_record_values() * 2 == MLA_RECORD_BYTES, "Kimi MLA cache accounting mismatch");
        let native = if cfg.dsa.is_some() {
            MlaNative::Sparse { projection: cuteafd_ffi::KimiMlaProjection::load_k31(programs, heads, capacity, cache_format)?,
                attention: cuteafd_ffi::KimiSparseMla::load(programs, heads, capacity, cache_format, None)? }
        } else { MlaNative::Dense(KimiMla::load(programs, heads, capacity, mode, cache_format)?) };
        Ok(Self { native, layers: cfg.attention.clone() })
    }

    pub fn scratch_bytes(&self) -> [usize; 3] {
        match &self.native {
            MlaNative::Dense(native) => native.scratch_bytes(),
            MlaNative::Sparse { projection, attention } => {
                let [producer, output] = projection.scratch_bytes();
                [producer, attention.scratch_bytes(), output]
            }
        }
    }
    pub fn max_context(&self) -> usize {
        match &self.native { MlaNative::Dense(native) => native.max_context(),
            MlaNative::Sparse { .. } => cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT }
    }
    pub fn splits(&self) -> usize {
        match &self.native { MlaNative::Dense(native) => native.splits(), MlaNative::Sparse { .. } => 16 }
    }

    pub fn has_live(&self) -> bool {
        match &self.native {
            MlaNative::Dense(native) => native.has_live(),
            MlaNative::Sparse { projection, attention } => projection.has_live() && attention.has_live(),
        }
    }

    pub fn missing_live(&self) -> Vec<String> {
        match &self.native {
            MlaNative::Dense(native) => native.missing_live(),
            MlaNative::Sparse { projection, attention } => {
                let mut missing = projection.missing_live();
                missing.extend(attention.missing_live());
                missing
            }
        }
    }

    pub(super) fn bms_projection(&self, weights: KimiMlaWeights, batch: KimiMlaBatch,
        stream: *mut c_void, query: bool) -> Result<()> {
        match &self.native {
            MlaNative::Dense(native) => native.bms_projection(weights, batch, stream, query)?,
            MlaNative::Sparse { projection, .. } => projection.bms_projection(weights, batch, stream, query)?,
        }
        Ok(())
    }

    pub fn produce(&self, layer: usize, weights: KimiMlaWeights,
        batch: KimiMlaBatch, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        match &self.native {
            MlaNative::Dense(native) => native.produce(weights, batch, stream)?,
            MlaNative::Sparse { projection, .. } => projection.produce(weights, batch, stream)?,
        }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the stream's device (disjoint from writable outputs/cache/scratch) valid through replay.
    pub unsafe fn produce_live(&self, layer: usize, weights: KimiMlaWeights,
        batch: KimiMlaBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe {
            match &self.native {
                MlaNative::Dense(native) => native.produce_live(weights, batch, live_rows_ptr, stream)?,
                MlaNative::Sparse { projection, .. } => projection.produce_live(weights, batch, live_rows_ptr, stream)?,
            }
        }
        Ok(())
    }

    pub fn output(&self, layer: usize, weights: KimiMlaWeights,
        batch: KimiMlaBatch, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        match &self.native {
            MlaNative::Dense(native) => native.output(weights, batch, stream)?,
            MlaNative::Sparse { projection, .. } => projection.output(weights, batch, stream)?,
        }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the stream's device (disjoint from writable output/scratch) valid through replay.
    pub unsafe fn output_live(&self, layer: usize, weights: KimiMlaWeights,
        batch: KimiMlaBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe {
            match &self.native {
                MlaNative::Dense(native) => native.output_live(weights, batch, live_rows_ptr, stream)?,
                MlaNative::Sparse { projection, .. } => projection.output_live(weights, batch, live_rows_ptr, stream)?,
            }
        }
        Ok(())
    }

    pub fn attention(&self,layer:usize,batch:KimiMlaBatch,stream:*mut c_void)->Result<()> {
        ensure!(self.layers.get(layer)==Some(&KimiAttention::Mla),"layer {layer} is not Kimi MLA");
        match &self.native {
            MlaNative::Dense(native) => native.attention(batch, stream)?,
            MlaNative::Sparse { .. } => anyhow::bail!("Kimi K3.1 requires causal index selection before MLA"),
        }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the stream's device (disjoint from writable outputs/scratch) valid through replay.
    pub unsafe fn attention_live(&self, layer: usize, batch: KimiMlaBatch,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe {
            match &self.native {
                MlaNative::Dense(native) => native.attention_live(batch, live_rows_ptr, stream)?,
                MlaNative::Sparse { .. } => anyhow::bail!("Kimi K3.1 requires causal index selection before MLA"),
            }
        }
        Ok(())
    }

    pub fn selected(&self, layer: usize, batch: cuteafd_ffi::KimiSparseBatch,
        stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        match &self.native {
            MlaNative::Sparse { attention, .. } => attention.launch(batch, stream)?,
            MlaNative::Dense(_) => anyhow::bail!("Kimi K3 dense MLA cannot consume DSA token slots"),
        }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the stream's device (disjoint from writable outputs/scratch) valid through replay.
    pub unsafe fn selected_live(&self, layer: usize, batch: cuteafd_ffi::KimiSparseBatch,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe {
            match &self.native {
                MlaNative::Sparse { attention, .. } => attention.launch_live(batch, live_rows_ptr, stream)?,
                MlaNative::Dense(_) => anyhow::bail!("Kimi K3 dense MLA cannot consume DSA token slots"),
            }
        }
        Ok(())
    }

    /// Output is head-local at 48 heads and complete at 96 heads. This call
    /// never applies the TP2 meet twice or substitutes an ungated projection.
    pub fn forward(&self, layer: usize, weights: KimiMlaWeights,
                          batch: KimiMlaBatch, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        match &self.native {
            MlaNative::Dense(native) => native.launch(weights, batch, stream)?,
            MlaNative::Sparse { .. } => anyhow::bail!("Kimi K3.1 requires the shared index/selected-MLA chain"),
        }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the stream's device (disjoint from writable outputs/cache/scratch) valid through replay.
    pub unsafe fn forward_live(&self, layer: usize, weights: KimiMlaWeights,
        batch: KimiMlaBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        ensure!(self.layers.get(layer) == Some(&KimiAttention::Mla), "layer {layer} is not Kimi MLA");
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe {
            match &self.native {
                MlaNative::Dense(native) => native.launch_live(weights, batch, live_rows_ptr, stream)?,
                MlaNative::Sparse { .. } => anyhow::bail!("Kimi K3.1 requires the shared index/selected-MLA chain"),
            }
        }
        Ok(())
    }
}

/// Per-layer cache residency comes from accepted attention placement, never
/// alternating-layer assumptions. Head split intentionally keeps both copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayout {
    format: MlaKvLayout,
    layers: Vec<Option<AttentionShare>>,
    pages: usize,
    rank: usize,
    parity: bool,
    layer_bytes: usize,
    index_layer_bytes: usize,
    bytes: usize,
}

impl CacheLayout {
    pub fn new(cfg: &KimiK3Config, placement: &Placement, rank: usize, format: MlaKvLayout) -> Result<Self> {
        Self::for_ranks(cfg, placement, rank, format, 2)
    }

    pub fn for_ranks(cfg: &KimiK3Config, placement: &Placement, rank: usize,
        format: MlaKvLayout, ranks: usize) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks
            && placement.layers.len() == cfg.layers && cfg.attention.len() == cfg.layers,
            "Kimi MLA cache placement inventory/rank");
        ensure!(cfg.mla_record_values() * 2 == MLA_RECORD_BYTES, "Kimi MLA cache record geometry");
        let parity = placement.layers.iter().any(|layer| layer.mode == LayerMode::ContextSplit);
        ensure!(cfg.attention.iter().zip(&placement.layers).all(|(kind, assignment)| {
            if ranks == 1 {
                assignment.mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }
            } else {
                match kind {
                    KimiAttention::Mla if parity => assignment.mode == LayerMode::ContextSplit,
                    KimiAttention::Mla => matches!(assignment.mode, LayerMode::HeadSplit
                        | LayerMode::Whole { gpu: 0 | 1, ffn: FfnMode::Split }),
                    KimiAttention::Kda => assignment.mode == LayerMode::HeadSplit,
                }
            }
        }), "Kimi MLA cache placement has no executable attention mode");
        let tokens = usize::try_from(placement.pool_tokens)?;
        ensure!(tokens > 0 && tokens % MLA_PAGE_ROWS == 0, "Kimi MLA cache pool is not whole pages");
        let pages = tokens / MLA_PAGE_ROWS;
        ensure!(pages <= i32::MAX as usize, "Kimi MLA page count exceeds native ABI");
        ensure!(!parity || pages % 2 == 0, "Kimi context pool needs equal whole-page shards");
        let local_tokens = if parity { tokens / 2 } else { tokens };
        let layer_bytes = (local_tokens / MLA_PAGE_ROWS)
            .checked_mul(format.page_bytes(64, MLA_PAGE_ROWS)).context("Kimi MLA cache extent overflow")?;
        let layers = cfg.attention.iter().zip(&placement.layers).map(|(kind, assignment)| -> Result<_> {
            if *kind != KimiAttention::Mla { return Ok(None); }
            let share = AttentionShare::bind(assignment.mode, ranks)?[rank];
            Ok(share.present().then_some(share))
        }).collect::<Result<Vec<_>>>()?;
        // Index records follow the same logical-page parity as the latent cache:
        // each rank scores its own half and the shared merge joins the runs.
        let index_layer_bytes = local_tokens.checked_mul(cfg.dsa.map_or(0, |index| index.head_dim + 4))
            .context("Kimi index cache extent overflow")?;
        let bytes = layer_bytes.checked_add(index_layer_bytes).and_then(|per_layer|
            per_layer.checked_mul(layers.iter().flatten().count())).context("Kimi MLA cache total overflow")?;
        Ok(Self { format, layers, pages, rank, parity, layer_bytes, index_layer_bytes, bytes })
    }

    pub fn bytes(&self) -> usize { self.bytes }

    /// Candidate staging/mark/launch owners derived from the same physical
    /// resident-layer inventory as the page bank. Not allocated while BMS is
    /// disabled; BMS owner IDs and byte extents are fixed here for admission.
    pub fn bms_owners(&self, slots: usize, marks: usize, decode_rows: usize, unit_rows: usize,
        metadata_banks: usize) -> Result<Option<cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners>> {
        let layers = self.layers.iter().enumerate().filter_map(|(layer, owner)| owner.is_some().then_some(layer)).collect();
        cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners::new(self.format, self.rank, layers, slots,
            marks, decode_rows, unit_rows, metadata_banks, self.parity)
    }


    fn backing_bytes(bytes: usize) -> u64 {
        use cuteafd_loader_placement::{placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES as G, placement::planner::SM120_SHARED_REQUEST_BYTES as SMALL};
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        if bytes <= SMALL { bytes } else { bytes.div_ceil(G).saturating_mul(G) }
    }

    pub fn mla_reserved_bytes(&self) -> u64 {
        Self::backing_bytes(self.layer_bytes * self.layers.iter().flatten().count())
    }

    pub fn index_reserved_bytes(&self) -> u64 {
        Self::backing_bytes(self.index_layer_bytes * self.layers.iter().flatten().count())
    }

    /// MLA and DSA records each own one independently rounded backing per rank.
    pub fn reserved_bytes(&self) -> u64 {
        self.mla_reserved_bytes().saturating_add(self.index_reserved_bytes())
    }

    pub(super) fn page_range(&self, layer: usize, page: usize, rows: usize) -> Result<(usize, usize)> {
        ensure!(self.layers.get(layer).is_some_and(Option::is_some), "Kimi MLA cache absent on nonowner or non-MLA layer");
        ensure!(page < self.pages && (1..=MLA_PAGE_ROWS).contains(&rows),
            "Kimi MLA prefix page/rows outside admitted pool");
        ensure!(!self.parity || page % 2 == self.rank, "Kimi context page belongs to the other rank");
        let local_page = if self.parity { page >> 1 } else { page };
        let stride = self.format.page_bytes(64, MLA_PAGE_ROWS);
        // A partial-page BMS COW requires header initialization and separate
        // BF16 staging in the positional mark; neither is a row-only copy.
        ensure!(!self.format.is_bms() || rows == MLA_PAGE_ROWS,
            "Kimi BMS partial-page copy requires separate record and header segments");
        let bytes = if rows == MLA_PAGE_ROWS { stride } else { rows * self.format.record_bytes() };
        Ok((local_page * stride, bytes))
    }

    pub(super) fn allocate<'a>(&self, device: Device<'a>, readers: Vec<Rc<Stream<'a>>>) -> Result<CacheBank<'a>> {
        ensure!(!self.format.is_bms(), "Kimi BMS cache allocation requires writer, sealer and staging rollout");
        self.allocate_planned(device, readers, None)
    }

    pub(super) fn allocate_planned<'a>(&self, device: Device<'a>, readers: Vec<Rc<Stream<'a>>>,
        plan: Option<&cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners>) -> Result<CacheBank<'a>> {
        let count = self.layers.iter().flatten().count();
        ensure!(plan.is_some() == (self.format.is_bms() && count > 0), "Kimi MLA staging plan presence differs");
        if let Some(plan) = plan {
            ensure!(plan.rank == self.rank && plan.layout == self.format && plan.staging.layers == count
                && plan.staging.channels == cuteafd_core::KV_BMS_MLA_CHANNELS && plan.staging.slots > 0
                && plan.layers.iter().copied().eq(self.layers.iter().enumerate()
                    .filter_map(|(layer, owner)| owner.is_some().then_some(layer))),
                "Kimi MLA staging plan differs from resident cache");
        }
        ensure!(!readers.is_empty() && readers.len() <= 2 && readers.iter().all(|stream|
            stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library)),
            "Kimi MLA cache readers differ from admitted device/lanes");
        ensure!(readers.iter().enumerate().all(|(i, stream)| readers[..i].iter()
            .all(|previous| !Rc::ptr_eq(previous, stream))), "Kimi MLA lanes share a stream owner");
        let stream = Stream::new(device)?;
        let allocate = |stride, name| -> Result<_> {
            let bytes = count * stride; // bounded by the checked total in for_ranks
            if bytes == 0 { return Ok(None); }
            let allocation = Allocation::new(device, bytes, Tag::kv(name))?;
            ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                "Kimi {name} allocation differs from admitted extent/device");
            Ok(Some(Rc::new(allocation)))
        };
        let records = allocate(self.layer_bytes, "kimi/mla-pages")?;
        let indices = allocate(self.index_layer_bytes, "kimi/index-pages")?;
        // A layer contains whole native pages. Their record and index extents
        // are already aligned, including when each rank owns alternate pages.
        let mut next = 0;
        let layers = self.layers.iter().map(|share| -> Result<_> {
            if share.is_none() { return Ok(None); }
            let records = records.as_ref().context("Kimi resident MLA layer has no record backing")?;
            let layer = CacheLayer {
                records: view(records.buffer, next * self.layer_bytes, self.layer_bytes)?,
                index: indices.as_ref().map(|index| view(index.buffer,
                    next * self.index_layer_bytes, self.index_layer_bytes)).transpose()?,
            };
            next += 1;
            Ok(Some(layer))
        }).collect::<Result<Vec<_>>>()?;
        let open = plan.map(|plan| -> Result<_> {
            let slots = Allocation::bms(device, crate::shared::memory::BmsOwner::OpenPages,
                usize::try_from(plan.staging.bytes()?)?, Tag::kv("kimi/kv-bms-open-pages"))?;
            let bytes = usize::try_from(plan.mark_bytes()?)?;
            let marks = (bytes > 0).then(|| Allocation::new(device, bytes, Tag::prefix("kimi/open-page-marks")))
                .transpose()?.map(Rc::new);
            Ok(OpenPages { slots, marks, layout: plan.staging, count: plan.marks })
        }).transpose()?;
        Ok(CacheBank { stream, readers, layers, open, owners: [records, indices], layout: self.clone() })
    }
}

pub(super) struct OpenPages<'a> {
    pub(super) slots: Allocation<'a>,
    pub(super) marks: Option<Rc<Allocation<'a>>>,
    pub(super) layout: cuteafd_core::BmsStaging,
    pub(super) count: usize,
}

impl OpenPages<'_> {
    pub(super) fn slot(&self, slot: usize) -> Result<CuteafdDeviceBuffer> {
        let offset = self.layout.offset(slot, 0).context("Kimi open-page slot outside admission")?;
        view(self.slots.buffer, offset, self.layout.slot_bytes()?)
    }

    pub(super) fn mark(&self, mark: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(mark < self.count, "Kimi open-page mark outside admission");
        let storage = self.marks.as_ref().context("Kimi open-page marks disabled")?;
        let stride = self.layout.slot_bytes()?;
        view(storage.buffer, mark * stride, stride)
    }
}

struct CacheLayer {
    records: CuteafdDeviceBuffer,
    index: Option<CuteafdDeviceBuffer>,
}

/// Allocation owners are retained by prefix copies and graph owners as needed;
/// all compute readers and the cache-copy stream drain before bank destruction.
pub struct CacheBank<'a> {
    pub stream: Stream<'a>,
    pub(super) open: Option<OpenPages<'a>>,
    readers: Vec<Rc<Stream<'a>>>,
    layers: Vec<Option<CacheLayer>>,
    owners: [Option<Rc<Allocation<'a>>>; 2],
    layout: CacheLayout,
}

impl Drop for CacheBank<'_> {
    fn drop(&mut self) {
        for stream in &self.readers { stream.drain_or_abort("Kimi MLA lane reader"); }
        self.stream.drain_or_abort("Kimi MLA prefix copies");
    }
}

impl<'a> CacheBank<'a> {
    pub(super) fn check_reader(&self, lane: usize, stream: &Rc<Stream<'a>>) -> Result<()> {
        ensure!(self.readers.get(lane).is_some_and(|reader| Rc::ptr_eq(reader, stream))
            && self.stream.device.id == stream.device.id
            && std::ptr::eq(self.stream.device.library, stream.device.library),
            "Kimi MLA bank differs from admitted lane stream");
        Ok(())
    }

    /// Attach an admitted parity lane to the very same BF16 staging and
    /// compact records that prefix capture, restore and page COW observe.
    ///
    /// # Safety
    /// Keep this bank, its lane and the lane-private launch rows and seal
    /// list alive until the writer retires and all its work has drained.
    pub unsafe fn bind_bms_writer(&self, lane: usize, binding: super::bms::ParityBinding<'a>,
        owner: &cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners,
        launch: CuteafdDeviceBuffer, list: CuteafdDeviceBuffer) -> Result<super::bms::ContextWriter<'a>> {
        let stream = self.readers.get(lane).context("Kimi BMS writer lane outside admission")?;
        let open = self.open.as_ref().context("Kimi BMS writer requires open pages")?;
        ensure!(self.parity() && binding.sparse() == (self.layout.index_layer_bytes != 0)
            && owner.rank == self.layout.rank && owner.layout == self.format()
            && owner.staging == open.layout && owner.marks == open.count,
            "Kimi BMS writer differs from cache admission");
        let banks = self.layers.iter().enumerate().filter_map(|(index, layer)|
            layer.as_ref().map(|layer| (index, layer.records))).collect::<Vec<_>>();
        // SAFETY: slot and page owners share this bank's checked lane.
        // The caller retains it and both private buffers through completion.
        unsafe { binding.attach(stream, owner, open.slots.buffer, launch, list, &banks) }
    }

    pub fn layer(&self, layer: usize) -> Result<CuteafdDeviceBuffer> {
        self.layers.get(layer).and_then(Option::as_ref).map(|layer| layer.records)
            .context("Kimi MLA cache absent on nonowner or non-MLA layer")
    }

    pub fn page(&self, layer: usize, page: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let (offset, bytes) = self.layout.page_range(layer, page, rows)?;
        view(self.layer(layer)?, offset, bytes)
    }

    pub fn index(&self, layer: usize) -> Result<CuteafdDeviceBuffer> {
        self.layers.get(layer).and_then(Option::as_ref).and_then(|layer| layer.index)
            .context("Kimi index cache absent on nonowner or non-DSA layer")
    }

    pub fn page_segments(&self, layer: usize, page: usize, rows: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!(page < self.layout.pages && (1..=MLA_PAGE_ROWS).contains(&rows), "Kimi index prefix page/rows outside admission");
        let mut segments = Vec::new();
        if self.owns_page(page as u32) {
            if let Some(layout) = self.format().bms_page(64, MLA_PAGE_ROWS).filter(|_| rows < MLA_PAGE_ROWS) {
                // The four mean headers follow all 64 records, even on a partial COW.
                let full = self.page(layer, page, MLA_PAGE_ROWS)?;
                let header = layout.header_offset(0);
                segments.push(view(full, 0, rows * layout.record)?);
                segments.push(view(full, header, full.bytes - header)?);
            } else {
                segments.push(self.page(layer, page, rows)?);
            }
        }
        if self.layout.index_layer_bytes != 0 && self.owns_page(page as u32) {
            let cache = self.index(layer)?;
            let local_page = if self.layout.parity { page >> 1 } else { page };
            // Keys and scales follow the same parity owner as the MLA record.
            segments.push(view(cache, local_page * 8448, rows * 128)?);
            segments.push(view(cache, local_page * 8448 + 8192, rows * 4)?);
        }
        Ok(segments)
    }

    pub fn index_page_bytes(&self) -> usize { if self.layout.index_layer_bytes == 0 { 0 } else { 8448 } }

    pub fn format(&self) -> MlaKvLayout { self.layout.format }

    pub fn pages(&self) -> usize { self.layout.pages }

    pub fn local_pages(&self) -> usize {
        if self.layout.parity { self.layout.pages / 2 } else { self.layout.pages }
    }

    pub fn parity(&self) -> bool { self.layout.parity }

    pub fn owns_page(&self, page: u32) -> bool {
        !self.layout.parity || page as usize % 2 == self.layout.rank
    }

    pub fn owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.owners.iter().flatten().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_destruction_drains_all_lane_readers_before_page_storage() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 1 };
        let readers = (0..2).map(|_| Stream::new(device).map(Rc::new)).collect::<Result<Vec<_>>>()?;
        let bytes = MLA_PAGE_ROWS * MLA_RECORD_BYTES;
        let index_bytes = 8448;
        let layout = CacheLayout { format: MlaKvLayout::Bf16,
            layers: vec![None, Some(AttentionShare::Whole), None, Some(AttentionShare::Whole)],
            pages: 1, rank: 0, parity: false, layer_bytes: bytes, index_layer_bytes: index_bytes,
            bytes: 2 * (bytes + index_bytes) };
        let bank = layout.allocate(device, readers.clone())?;
        assert!(bank.layer(0).is_err());
        assert!(bank.layer(2).is_err());
        assert!(bank.layer(4).is_err());
        assert_eq!(bank.pages(), 1);
        assert_eq!(bank.owners().iter().map(|o| o.buffer.bytes).collect::<Vec<_>>(), [2 * bytes, 2 * index_bytes]);
        assert_eq!(bank.layer(3)?.ptr as usize, bank.layer(1)?.ptr as usize + bytes);
        assert_eq!(bank.index(3)?.ptr as usize, bank.index(1)?.ptr as usize + index_bytes);
        let segments = bank.page_segments(3, 0, 17)?;
        assert_eq!(segments.iter().map(|s| s.bytes).collect::<Vec<_>>(), [17 * MLA_RECORD_BYTES, 17 * 128, 17 * 4]);
        assert_eq!(segments[0].ptr, bank.layer(3)?.ptr);
        assert_eq!(segments[1].ptr, bank.index(3)?.ptr);
        assert_eq!(segments[2].ptr as usize, bank.index(3)?.ptr as usize + 8192);
        let page = bank.page(1, 0, MLA_PAGE_ROWS)?;
        assert_eq!(page.ptr, bank.layer(1)?.ptr);
        assert_eq!(page.bytes, bytes);
        assert!(bank.page(1, 1, 1).is_err());
        for (lane, stream) in readers.iter().enumerate() {
            bank.check_reader(lane, stream)?;
            assert!(bank.check_reader(1 - lane, stream).is_err());
        }
        assert!(bank.check_reader(2, &readers[0]).is_err());
        let impostor = Rc::new(Stream::new(device)?);
        assert!(bank.check_reader(0, &impostor).is_err());
        drop(impostor);
        let bank = Rc::new(bank);
        let registered = Rc::downgrade(&bank);
        let retained = bank.clone();
        drop(bank);
        assert!(registered.upgrade().is_some());
        let before = fixture.events()?;
        assert!(!before.contains('d'));
        drop(readers);
        drop(retained);
        assert!(registered.upgrade().is_none());
        let events = fixture.events()?;
        let first_free = events.find('d').context("Kimi MLA fixture released no storage")?;
        assert_eq!(events[before.len()..first_free].matches('S').count(), 6,
            "both compute readers and copy stream drain before the first page free: {events}");
        assert_eq!(events.matches('d').count(), 2);
        Ok(())
    }

    #[test]
    fn context_pages_have_one_physical_owner_and_compact_offsets() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
            let mut placement = super::super::admission::admit(super::super::admission::tests::inputs(&cfg))?.placement;
            for (kind, layer) in cfg.attention.iter().zip(&mut placement.layers) {
                if *kind == KimiAttention::Mla { layer.mode = LayerMode::ContextSplit; }
            }
            for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
                let shards = [CacheLayout::new(&cfg, &placement, 0, format)?,
                    CacheLayout::new(&cfg, &placement, 1, format)?];
                assert!(shards.iter().all(|shard| shard.parity));
                assert_eq!(shards.iter().map(CacheLayout::bytes).sum::<usize>(),
                    placement.pool_tokens as usize * format.record_bytes() * cfg.mla_layers());
                let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
                for page in [0, 1, 2, 3, shards[0].pages - 2, shards[0].pages - 1] {
                    let owner = page % 2;
                    let (offset, bytes) = shards[owner].page_range(layer, page, 17)?;
                    assert_eq!(offset, (page >> 1) * MLA_PAGE_ROWS * format.record_bytes());
                    assert_eq!(bytes, 17 * format.record_bytes());
                    assert!(offset + bytes <= shards[owner].layer_bytes);
                    assert!(shards[1 - owner].page_range(layer, page, 17).is_err());
                }
                let mut mixed = placement.clone();
                mixed.layers[layer].mode = LayerMode::HeadSplit;
                assert!(CacheLayout::new(&cfg, &mixed, 0, format).is_err());
                let mut odd = placement.clone();
                odd.pool_tokens = 3 * MLA_PAGE_ROWS as u64;
                assert!(CacheLayout::new(&cfg, &odd, 0, format).is_err());
            }
            Ok(())
                })
    }

    #[test]
    fn bms_page_ranges_include_headers_and_refuse_partial_copies() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
            let mut placement = super::super::admission::admit(super::super::admission::tests::inputs(&cfg))?.placement;
            for (kind, layer) in cfg.attention.iter().zip(&mut placement.layers) {
                if *kind == KimiAttention::Mla { layer.mode = LayerMode::ContextSplit; }
            }
            // CPU layout only: no device allocation, using a physical byte offset beyond u32.
            placement.pool_tokens = 32_000_000;
            let layer = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
            for (format, stride) in [(MlaKvLayout::I4m, 27_712), (MlaKvLayout::I4mRopeI8, 23_616)] {
                for rank in 0..2 {
                    let layout = CacheLayout::new(&cfg, &placement, rank, format)?;
                    assert_eq!(layout.layer_bytes, layout.pages / 2 * stride);
                    let owners = layout.bms_owners(8, 3, 64, 4096, 2)?.unwrap();
                    assert_eq!(owners.staging.layers, cfg.mla_layers());
                    assert_eq!(owners.layer_ordinal(layer), Some(0));
                    assert_eq!(owners.mark_bytes()?, 3 * cfg.mla_layers() as u64 * 65536);
                    let allocations = owners.allocations()?;
                    let staging = allocations.iter().filter(|a| a.group == cuteafd_core::KV_BMS_STAGING_OWNER)
                        .map(|a| (a.id.clone(), a.bytes)).collect::<std::collections::BTreeMap<_, _>>();
                    assert_eq!(staging, std::collections::BTreeMap::from([
                        (format!("kimi_k3.cache.{rank}.bms_staging"), owners.staging.bytes()?),
                        (format!("kimi_k3.bms.{rank}.provisional"), owners.provisional_bytes()? as u64),
                    ]));
                    for page in [rank, rank + 2, layout.pages - 2 + rank] {
                        let (offset, bytes) = layout.page_range(layer, page, 64)?;
                        assert_eq!((offset, bytes), (page / 2 * stride, stride));
                        assert!(offset + bytes <= layout.layer_bytes);
                        assert!(layout.page_range(layer, page, 63).is_err());
                        assert!(layout.page_range(layer, page ^ 1, 64).is_err());
                    }
                    assert!(layout.page_range(layer, layout.pages - 2 + rank, 64)?.0 > u32::MAX as usize);
                }
            }
            Ok(())
        })
    }

    #[test]
    fn k31_context_index_cache_follows_page_parity() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiDsaConfig;
            let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
            let mut placement = super::super::admission::admit(super::super::admission::tests::inputs(&cfg))?.placement;
            cfg.dsa = Some(KimiDsaConfig { heads: 32, head_dim: 128, topk: 2048 });
            for (kind, layer) in cfg.attention.iter().zip(&mut placement.layers) {
                if *kind == KimiAttention::Mla { layer.mode = LayerMode::ContextSplit; }
            }
            for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
                for rank in 0..2 {
                    let layout = CacheLayout::new(&cfg, &placement, rank, format)?;
                    // Index records follow the same logical-page parity as the
                    // latent cache: each rank owns and is charged for half.
                    assert_eq!(layout.index_layer_bytes, placement.pool_tokens as usize / 2 / 64 * 8448);
                    assert_eq!(layout.layer_bytes, placement.pool_tokens as usize / 2 * format.record_bytes());
                    assert_eq!(layout.bytes(), (layout.layer_bytes + layout.index_layer_bytes) * cfg.mla_layers());
                    assert_eq!(layout.index_reserved_bytes(),
                        CacheLayout::backing_bytes(layout.index_layer_bytes * cfg.mla_layers()));
                    assert!(layout.reserved_bytes() >= layout.bytes() as u64);
                }
            }
            Ok(())
                })
    }

    #[test]
    fn native_cache_bytes_and_recurrent_prefix_policy() {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap();
        assert_eq!(cfg.mla_record_values() * 2, MLA_RECORD_BYTES);
        assert_eq!(cfg.mla_layers() * MLA_RECORD_BYTES, 27 * 1024);
        assert!(!PREFIX_REUSE.partial());
        assert_eq!(PREFIX_REUSE.skipped(65, 65), 65);
        assert_eq!(PREFIX_REUSE.skipped(64, 65), 0);
        assert_eq!(PREFIX_REUSE.skipped(65, 128), 0);
    }
}
