//! Named cold-forward working owners; admission provides the exact layout.
//! This is not a serving cache: each layer's histories are independently
//! retained by the serving cache when that stage lands.
use crate::shared::memory::{device::{Allocation, Stream}, receipts::Inventory};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_core::memory_layout::Tag;
use cuteafd_loader_inkling2::families::inkling2::execution::UnitLayout;
use std::{collections::BTreeMap, rc::Rc};

/// Arithmetic borrows storage; request state never becomes unit scratch.
pub trait UnitBuffers<'a> {
    fn stream(&self) -> &Stream<'a>;
    fn layout(&self) -> &UnitLayout;
    fn buffer(&self, name: &str) -> Result<Buffer>;
    fn decode_attention(&self)->bool {false}
    fn convolution_strides(&self) -> Option<(usize, usize, usize)> { None }
    fn convolution_replay(&self, _field: &str) -> Result<Option<(Buffer, usize)>> { Ok(None) }
    fn packed(&self) -> Option<(&UnitOwner<'a>, &super::cache::CacheBank<'a>, usize, &[PackedMember])> { None }
    fn prepare_page_table(&self, _pages: &[i32]) -> Result<()> { anyhow::bail!("Inkling owner has no packed page-table uploader") }
}

#[derive(Clone)]
pub struct PackedMember {
    pub sequence: usize,
    pub rows: std::ops::Range<usize>,
    pub metadata: cuteafd_loader_inkling2::families::inkling2::execution::UnitMetadata,
}

pub struct PackedLayerUnit<'u, 'a> {
    pub unit: &'u UnitOwner<'a>,
    pub cache: &'u super::cache::CacheBank<'a>,
    pub layer: usize,
    pub members: &'u [PackedMember],
    pub uploads: std::cell::RefCell<&'u mut crate::shared::token_table::RetainedUploads<'a>>,
}
impl<'a> UnitBuffers<'a> for PackedLayerUnit<'_, 'a> {
    fn decode_attention(&self)->bool {self.unit.decode_attention}
    fn convolution_replay(&self, field: &str) -> Result<Option<(Buffer, usize)>> {
        let Some((backing, width)) = self.unit.replay.get() else { return Ok(None) };
        let (range, _) = self.cache.layout.conv.field(0, 0, field)?;
        let offset = range.start / 4;
        let replay_rows = cuteafd_loader_inkling2::families::inkling2::execution::replay_capacity(self.unit.layout.rows);
        let offset = (self.layer*replay_rows*width+offset)*4;
        Ok(Some((super::cache::view(backing, offset, backing.bytes-offset)?, width)))
    }
    fn convolution_strides(&self) -> Option<(usize, usize, usize)> {
        Some((self.cache.layout.conv.slot_stride, self.cache.layout.conv.lag_stride, self.cache.layout.sequences))
    }
    fn stream(&self) -> &Stream<'a> { &self.unit.stream }
    fn layout(&self) -> &UnitLayout { &self.unit.layout }
    fn buffer(&self, name: &str) -> Result<Buffer> {
        match name {
            "ring" | "attn_conv_history" | "mlp_conv_history" | "k_conv_history" | "v_conv_history" =>
                self.cache.field_bank(self.layer, name),
            "global_cache" => self.cache.global(self.layer),
            "cache_slots" if self.cache.layout.global_layers.contains(&self.layer) => self.unit.buffer("global_slots"),
            _ => self.unit.buffer(name),
        }
    }
    fn packed(&self) -> Option<(&UnitOwner<'a>, &super::cache::CacheBank<'a>, usize, &[PackedMember])> {
        Some((self.unit, self.cache, self.layer, self.members))
    }
    fn prepare_page_table(&self, pages: &[i32]) -> Result<()> {
        let bytes = pages.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
        // SAFETY: the retained upload owner fences its immutable source; the
        // per-sequence cache launch consumes this table before the next upload.
        unsafe { self.uploads.borrow_mut().upload(self.unit.buffer("page_table")?, &bytes, self.unit.stream.raw) }
    }
}

pub struct LayerUnit<'u, 'a> {
    unit: &'u UnitOwner<'a>,
    cache: &'u super::cache::CacheBank<'a>,
    sequence: usize,
    layer: usize,
    rows: std::ops::Range<usize>,
}
impl<'a> UnitBuffers<'a> for LayerUnit<'_, 'a> {
    fn convolution_strides(&self) -> Option<(usize, usize, usize)> {
        Some((self.cache.layout.conv.slot_stride, self.cache.layout.conv.lag_stride, 1))
    }
    fn stream(&self) -> &Stream<'a> { &self.unit.stream }
    fn layout(&self) -> &UnitLayout { &self.unit.layout }
    fn buffer(&self, name: &str) -> Result<Buffer> {
        match name {
            "ring" | "attn_conv_history" | "mlp_conv_history" | "k_conv_history" | "v_conv_history" =>
                self.cache.field(self.sequence, self.layer, name),
            "global_cache" => self.cache.global(self.layer),
            "cache_slots" if self.cache.layout.global_layers.contains(&self.layer) => self.row_buffer("global_slots"),
            "attention_scratch" | "page_table" => self.unit.buffer(name),
            _ => self.row_buffer(name),
        }
    }
}

impl LayerUnit<'_, '_> {
    fn row_buffer(&self, name: &str) -> Result<Buffer> {
        let buffer = self.unit.buffer(name)?;
        let parts = match name { "residual_arena" => self.unit.layout.blocks, "global_mixes" => 3, _ => 1 };
        let stride = buffer.bytes.checked_div(self.unit.layout.rows * parts).context("Inkling row-plane stride")?;
        ensure!(stride > 0 && buffer.bytes == self.unit.layout.rows * parts * stride,
            "Inkling row plane has a fractional stride");
        // Multi-plane residual/global mixes retain their original plane pitch;
        // per-segment arithmetic receives that pitch explicitly.
        let offset = self.rows.start.checked_mul(stride).context("Inkling row-plane offset")?;
        let bytes = if parts == 1 { self.rows.len()*stride } else { buffer.bytes-offset };
        super::cache::view(buffer, offset, bytes)
    }
}

pub struct UnitOwner<'a> {
    pub stream: Rc<Stream<'a>>,
    pub layout: UnitLayout,
    buffers: BTreeMap<String, Allocation<'a>>,
    wire_request_plane: Option<crate::shared::spark_waves::RequestPlane>,
    bf16_request_plane: Option<crate::shared::spark_waves::RequestPlane>,
    replay: std::cell::Cell<Option<(Buffer, usize)>>,
    decode_attention:bool,
    bms_unit: Option<(cuteafd_loader_inkling2::families::inkling2::bms_admission::UnitCandidate,usize)>,
    bms_launch: std::cell::RefCell<Option<super::bms::PreparedLaunch>>,
    bms_ready: std::cell::Cell<bool>,
}
impl<'a> UnitOwner<'a> {
    pub(super) fn replaying(&self) -> bool { self.replay.get().is_some() }

    /// The caller retains replay storage through every queued convolution and commit.
    pub fn set_replay(&self, replay: Option<(Buffer, usize)>) -> Result<()> {
        let replay_rows = cuteafd_loader_inkling2::families::inkling2::execution::replay_capacity(self.layout.rows);
        ensure!(replay.is_none_or(|(buffer,width)| width == 9216 + 2048 / self.layout.head_parts && buffer.device_id==self.stream.device.id
            && buffer.bytes>=48*replay_rows*width*4), "convolution replay backing differs from admitted geometry");
        self.replay.set(replay);
        Ok(())
    }
    pub fn bind<'u>(&'u self, cache: &'u super::cache::CacheBank<'a>, sequence: usize,
        layer: usize) -> Result<LayerUnit<'u, 'a>> {
        ensure!(sequence < cache.layout.sequences && layer < cache.layout.layers.len(),
            "Inkling persistent layer binding outside cache");
        cache.require_reader(&self.stream)?;
        for name in ["ring", "global_cache", "attn_conv_history", "mlp_conv_history",
            "k_conv_history", "v_conv_history"] {
            ensure!(!self.layout.buffers.contains_key(name), "Inkling serving scratch duplicates persistent {name}");
        }
        ensure!(self.layout.buffers.contains_key("global_slots"), "Inkling serving unit lacks physical page slots");
        Ok(LayerUnit { unit: self, cache, sequence, layer, rows: 0..self.layout.rows })
    }
    pub fn segment<'u>(&'u self, cache: &'u super::cache::CacheBank<'a>, sequence: usize,
        layer: usize, rows: std::ops::Range<usize>) -> Result<LayerUnit<'u, 'a>> {
        ensure!(rows.start < rows.end && rows.end <= self.layout.rows, "Inkling segment outside unit");
        let mut unit = self.bind(cache, sequence, layer)?;
        unit.rows = rows;
        Ok(unit)
    }
    pub fn segment_metadata(&self, cache: &super::cache::CacheBank<'a>, sequence: usize, layer: usize,
        rows: std::ops::Range<usize>, metadata: &cuteafd_loader_inkling2::families::inkling2::execution::UnitMetadata,
        uploads: &mut crate::shared::token_table::RetainedUploads<'a>) -> Result<()> {
        ensure!(metadata.rows() == rows.len(), "Inkling segment metadata row count differs");
        let segment = self.segment(cache, sequence, layer, rows)?;
        self.stream.device.run(|| {
            for (name, values) in [("positions", &metadata.positions), ("cache_slots", &metadata.local_slots),
                ("global_slots", &metadata.global_slots), ("ring_slots", &metadata.ring_slots),
                ("conv_slots", &metadata.conv_slots)] {
                let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
                // SAFETY: the segment borrows this owner; shared pinned source
                // fences retain each immutable upload through its reader.
                unsafe { uploads.upload(segment.row_buffer(name)?, &bytes, self.stream.raw)?; }
            }
            for (name, values) in [("first", &metadata.first), ("page_table", &metadata.page_table)] {
                if name == "page_table" && !cache.layout.global_layers.contains(&layer) { continue; }
                let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
                let destination = if name == "page_table" { self.buffer(name)? } else { segment.row_buffer(name)? };
                // SAFETY: same retained source and issuing-stream ownership.
                unsafe { uploads.upload(destination, &bytes, self.stream.raw)?; }
            }
            Ok(())
        })
    }
    /// `bucket` pads a bucketed decode step's rows `live..bucket` ([`pad_bucket`]); `None` is exact.
    pub fn packed_metadata(&self, layer: usize, cache: &super::cache::CacheBank<'a>, members: &[PackedMember],
        bucket: Option<usize>, uploads: &mut crate::shared::token_table::RetainedUploads<'a>) -> Result<()> {
        ensure!(cache.layout.ring_sequence_bytes % cache.layout.ring_record_bytes() == 0,
            "Inkling sequence bank must have an integral record stride");
        ensure!(members.len() <= cache.layout.sequences
            && members.iter().all(|member| member.sequence < cache.layout.sequences)
            && members.iter().map(|member| member.sequence).collect::<std::collections::BTreeSet<_>>().len() == members.len(),
            "Inkling packed cache members alias or exceed admitted request slots");
        let rows = members.last().context("Inkling packed metadata is empty")?.rows.end;
        let mut positions = Vec::with_capacity(rows);
        let mut local = Vec::with_capacity(rows);
        let mut global = Vec::with_capacity(rows);
        let mut ring = Vec::with_capacity(rows);
        let mut conv = Vec::with_capacity(rows);
        let mut first = Vec::with_capacity(rows);
        for member in members {
            ensure!(member.rows.start == positions.len() && member.metadata.rows() == member.rows.len(),
                "Inkling packed metadata members do not cover unit rows");
            positions.extend_from_slice(&member.metadata.positions);
            local.extend(member.metadata.local_slots.iter().map(|&slot| slot + member.rows.start as i64));
            global.extend_from_slice(&member.metadata.global_slots);
            ring.extend(member.metadata.ring_slots.iter().map(|&slot|
                slot + (member.sequence * cache.layout.ring_stride_records()) as i64));
            conv.extend(std::iter::repeat_n(member.sequence as i64, member.rows.len()));
            first.extend(std::iter::repeat_n(member.rows.start as i32, member.rows.len()));
        }
        ensure!(rows <= self.layout.rows && layer < cache.layout.layers.len(), "Inkling packed metadata extent differs");
        let mut tables = Vec::new();
        if let Some(bucket) = bucket {
            ensure!(self.decode_attention && (rows..=self.layout.rows).contains(&bucket),
                "Inkling bucket padding applies only to a decode step within its owner");
            tables = pad_bucket(rows, bucket, &mut positions, [&mut local, &mut global, &mut ring], &mut conv, &mut first)?;
        }
        for (name, values) in [("positions", positions), ("cache_slots", local), ("global_slots", global),
            ("ring_slots", ring), ("conv_slots", conv)] {
            let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
            // SAFETY: each whole-row destination is admitted and the immutable
            // packed source stays fenced through every arithmetic consumer.
            unsafe { uploads.upload(self.buffer(name)?, &bytes, self.stream.raw)?; }
        }
        let bytes = first.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
        // SAFETY: same whole-unit metadata source lifetime.
        unsafe { uploads.upload(self.buffer("first")?, &bytes, self.stream.raw)?; }
        let step = if self.decode_attention {1}else{10};
        let mut tiles = members.iter().flat_map(|member| member.rows.clone().step_by(step))
            .map(|row| row as i32).collect::<Vec<_>>();
        let mut indices = members.iter().enumerate().flat_map(|(table, member)|
            std::iter::repeat_n(table as i32, member.rows.len())).collect::<Vec<_>>();
        // Padded decode tiles are one row each and select table 0 (their attention exits first).
        tiles.extend(tables.iter().map(|&row| row as i32));
        indices.extend(tables.iter().map(|_| 0));
        let width = self.layout.buffers["page_table"] / (cache.layout.sequences*4);
        let mut pages = vec![0i32; members.len()*width];
        for (table, member) in members.iter().enumerate() {
            ensure!(member.metadata.page_table.len() <= width, "Inkling member page table exceeds stride");
            pages[table*width..table*width+member.metadata.page_table.len()]
                .copy_from_slice(&member.metadata.page_table);
        }
        for (name, values) in [("tile_rows", tiles), ("table_indices", indices), ("page_table", pages)] {
            if name == "page_table" && !cache.layout.global_layers.contains(&layer) { continue; }
            let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
            // SAFETY: retained uploads fence immutable sources through the entire packed layer.
            unsafe { uploads.upload(self.buffer(name)?, &bytes, self.stream.raw)?; }
        }
        Ok(())
    }
    /// This decode owner's admitted 16-byte step header (`step_header`, #650).
    pub fn step_header(&self) -> Result<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        ensure!(self.decode_attention, "Inkling step header belongs to the decode owner");
        cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(self.buffer("step_header")?)
    }

    /// Upload one bucketed step's header (`live` of `bucket` rows) on this owner's stream,
    /// with the step's other retained metadata, before any section reads it.
    pub fn upload_step_header(&self, live: usize, bucket: usize, spec: bool,
        uploads: &mut crate::shared::token_table::RetainedUploads<'a>) -> Result<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        ensure!(bucket <= self.layout.rows, "Inkling step header bucket exceeds the decode owner");
        let header = self.step_header()?;
        let bytes = cuteafd_ffi::DecodeStepHeader::new(live, bucket, spec)?;
        // SAFETY: the retained upload owner fences its immutable source through every
        // section of this step; the header is this owner's admitted decode plane.
        unsafe { uploads.upload(header.buffer(), bytes.as_bytes(), self.stream.raw)?; }
        Ok(header)
    }

    /// Caller admits each named physical request and its allocation tail first.
    pub fn new(stream: Rc<Stream<'a>>, layout: UnitLayout) -> Result<Self> {
        ensure!(layout.kv_format.bms_layout().is_none(),"inkling2 BMS requires private candidate unit constructor");
        Self::allocate(stream,layout,false)
    }
    pub fn new_decode(stream: Rc<Stream<'a>>, layout: UnitLayout) -> Result<Self> {
        ensure!(layout.kv_format.bms_layout().is_none(),"inkling2 BMS requires private candidate unit constructor");
        Self::allocate(stream,layout,true)
    }
    fn allocate(stream:Rc<Stream<'a>>,layout:UnitLayout,decode:bool)->Result<Self> {
        let mut buffers = BTreeMap::new();
        // Pair `expert_wire` ahead of `expert_output` in one backing on prefill units
        // (`!decode`) whose wire plane meets the 1 MiB in-place threshold so odd-KiB wire
        // tails (e.g. unit=2752 -> 3072 mod 4096) are strictly contained inside one
        // physical allocation for host-page RDMA registration (`#857`). Both planes exceed
        // SM120's 1 MiB independent-block threshold whenever `wire >= IN_PLACE_MIN_BYTES`,
        // so `round_2MiB(wire + output) <= round_2MiB(wire) + round_2MiB(output)` (never
        // exceeding planned backing), while decode and sub-1-MiB diagnostic units stay unpaired.
        let pair_wire = !decode
            && layout.buffers.get("expert_wire").is_some_and(|&bytes| {
                bytes >= crate::shared::spark_waves::IN_PLACE_MIN_BYTES && bytes % 256 == 0
            })
            && layout.buffers.contains_key("expert_output");
        if pair_wire {
            let wire_bytes = layout.buffers["expert_wire"];
            let output_bytes = layout.buffers["expert_output"];
            let total = wire_bytes.checked_add(output_bytes)
                .context("Inkling unit wire/output pair overflow")?;
            let pair = Rc::new(Allocation::new(stream.device, total, Tag::workspace("inkling2/unit"))?);
            buffers.insert("expert_wire".into(), Allocation::view(&pair, 0, wire_bytes)?);
            buffers.insert("expert_output".into(), Allocation::view(&pair, wire_bytes, output_bytes)?);
        }
        for (name, &bytes) in &layout.buffers {
            if pair_wire && matches!(name.as_str(), "expert_wire" | "expert_output") { continue; }
            buffers.insert(name.clone(), Allocation::new(stream.device, bytes, Tag::workspace("inkling2/unit"))?);
        }
        let make_plane = |name: &str| {
            if decode { return None; }
            let owner = buffers.get(name)?;
            if owner.buffer.bytes < crate::shared::spark_waves::IN_PLACE_MIN_BYTES {
                return None;
            }
            // SAFETY: `Execution` declares `link` ahead of `requests`, enables terminal QP
            // ownership on `link`, and `Execution::terminate` quiesces QPs, drains streams and
            // copies, and releases `link` under `fatal_drain` before any unit buffer can be freed.
            match unsafe {
                crate::shared::spark_waves::RequestPlane::new_at(
                    owner.buffer, 0, owner.buffer.bytes, owner.backing_buffer(),
                )
            } {
                Ok(plane) => Some(plane),
                Err(error) => {
                    tracing::info!(plane = name, %error, "Inkling prefill request plane fell back to staged");
                    None
                }
            }
        };
        let wire_request_plane = make_plane("expert_wire");
        let bf16_request_plane = make_plane("projection_input");
        let owner = Self {
            stream, layout, buffers, wire_request_plane, bf16_request_plane,
            replay: std::cell::Cell::new(None), decode_attention: decode,
            bms_unit:None, bms_launch:std::cell::RefCell::new(None),
            bms_ready:std::cell::Cell::new(false),
        };
        owner.zero()?;
        Ok(owner)
    }
    pub fn new_bms_candidate(stream:Rc<Stream<'a>>,cfg:&cuteafd_loader_inkling2::families::inkling2::Inkling2Config,
        rank:&cuteafd_loader_inkling2::families::inkling2::bms_admission::RankCandidate,decode:bool)->Result<Self> {
        let layout=rank.small_unit_layout(cfg,decode)?;
        let mut owner=Self::allocate(stream,layout,decode)?;
        owner.decode_attention=decode;
        let plan=if decode {&rank.decode} else {&rank.prefill};
        let expected=rank.owner(&plan.backing)?;
        let actual=owner.buffer("bms_staging_slots")?;
        ensure!(actual.bytes as u64==expected.bytes,"inkling2 stage metadata backing differs from admitted payload");
        owner.bms_unit=Some((plan.clone(),rank.shape.sequences));
        Ok(owner)
    }

    /// Prepare the staging-slot plane for exactly one ordered unit. No
    /// graph or other wave may reuse it before this unit's layer walk.
    pub fn is_decode_attention(&self)->bool {self.decode_attention}

    pub fn prepare_bms_launch(&self,launch:super::bms::PreparedLaunch,uploads:&mut crate::shared::token_table::RetainedUploads<'a>)->Result<()> {
        let (plan,sequences)=self.bms_unit.as_ref().context("inkling2 unit was not admitted as BMS candidate")?;
        ensure!(launch.decode()==self.decode_attention && launch.slots().len()<=self.layout.rows,
            "inkling2 BMS prepared mode/rows differ");
        self.finish_bms_launch();
        let mut bytes=vec![0;plan.backing_bytes];
        plan.pack_slots(&mut bytes,launch.slots(),*sequences)?;
        // SAFETY: immutable per-unit metadata retained by the existing
        // completion-held upload arena; same issuing stream as all readers.
        unsafe { uploads.upload(self.buffer("bms_staging_slots")?,&bytes,self.stream.raw)?; }
        self.bms_launch.replace(Some(launch));
        self.bms_ready.set(true);
        Ok(())
    }

    pub fn finish_bms_launch(&self) {
        self.bms_ready.set(false);
        self.bms_launch.replace(None);
    }

    /// Called by the actual packed global attention layer. Revalidate the
    /// prepared stage table against this layer's metadata and cache geometry.
    pub fn with_bms_launch<T>(&self,cache:&super::cache::CacheBank<'a>,members:&[PackedMember],rows:usize,
        f:impl FnOnce(&super::bms::PreparedLaunch)->Result<T>)->Result<T> {
        ensure!(self.bms_ready.get(),"inkling2 BMS stage table not uploaded before attention");
        let launch=self.bms_launch.borrow();
        let launch=launch.as_ref().context("inkling2 BMS launch absent")?;
        let metadata=members.iter().map(|m|super::bms::LaunchMember {
            sequence:m.sequence,rows:m.rows.clone(),metadata:&m.metadata,call_end:None
        }).collect::<Vec<_>>();
        launch.validate(&metadata,rows,self.decode_attention,cache.layout.sequences,self.layout.rows,cache.layout.pool_pages)?;
        f(launch)
    }

    pub fn buffer(&self, name: &str) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        Ok(self.buffers.get(name).with_context(|| format!("Inkling unit lacks owner {name}"))?.buffer)
    }
    /// Prefill GPU request plane for direct RDMA ingress (`#857`). Decode owners always return
    /// `None` so decode/verify stay strictly staged.
    pub fn request_plane(&self, bf16: bool) -> Option<&crate::shared::spark_waves::RequestPlane> {
        if self.decode_attention { return None; }
        if bf16 { self.bf16_request_plane.as_ref() } else { self.wire_request_plane.as_ref() }
    }
    pub fn zero(&self) -> Result<()> {
        self.stream.device.run(|| {
            for buffer in self.buffers.values() {
                // SAFETY: these independently retained fresh owners are not yet
                // published to readers; all writes use the retained unit stream.
                unsafe { self.stream.device.library.cuda_zero_bytes_async(buffer.buffer, buffer.buffer.bytes,
                    self.stream.raw)?; }
            }
            Ok(())
        })
    }
    pub fn uploads(&self, cfg: &cuteafd_loader_inkling2::families::inkling2::Inkling2Config, members: usize)
        -> Result<crate::shared::token_table::RetainedUploads<'a>> {
        self.stream.device.run(|| crate::shared::token_table::RetainedUploads::new(
            self.stream.device, self.layout.upload_shape(cfg, members)?))
    }
    pub fn inventory(&self, inventory: &mut Inventory<'_>, prefix: &str) -> Result<()> {
        for (name, owner) in &self.buffers { owner.inventory(inventory, &format!("{prefix}.{name}"))?; }
        Ok(())
    }
}
/// Runtime construction is driven by an already solved shared recipe. No
/// family pool/onboarding policy or allocation-before-admission lives here.
pub struct RequestOwners<'a> {
    pub decode_uploads: crate::shared::token_table::RetainedUploads<'a>,
    pub prefill_uploads: Vec<crate::shared::token_table::RetainedUploads<'a>>,
    pub decode: UnitOwner<'a>,
    pub prefill: Vec<UnitOwner<'a>>,
    pub cache: Rc<super::cache::CacheBank<'a>>,
    rank: usize,
}
impl<'a> RequestOwners<'a> {
    pub fn allocation_receipts(&self, inventory: &mut Inventory<'_>,
        census: &mut crate::shared::memory::receipts::Census,
        devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>) -> Result<()> {
        self.cache.inventory(inventory)?;
        let decode = format!("inkling2.decode.{}", self.rank);
        self.decode.inventory(inventory, &decode)?;
        self.decode_uploads.allocation_receipts(inventory, &format!("{decode}.uploads"))?;
        for (slot, (owner, uploads)) in self.prefill.iter().zip(&self.prefill_uploads).enumerate() {
            let prefix = format!("inkling2.unit.{}.{slot}", self.rank);
            owner.inventory(inventory, &prefix)?;
            uploads.allocation_receipts(inventory, &format!("{prefix}.uploads"))?;
        }
        for (name, uploads) in std::iter::once((format!("{decode}.uploads"), &self.decode_uploads))
            .chain(self.prefill_uploads.iter().enumerate().map(|(slot, uploads)| (format!("inkling2.unit.{}.{slot}.uploads", self.rank), uploads))) {
            let backing = inventory.receipts.iter().find(|receipt| receipt.allocation.id.ends_with(&format!(".{name}"))
                && receipt.allocation.bytes == uploads.mapped_alias().bytes as u64
                && receipt.allocation.location == cuteafd_loader_placement::placement::planner::Location::PINNED)
                .with_context(|| format!("Inkling upload alias has no pinned owner {name}"))?.allocation.id.clone();
            census.mapped(format!("{name}.mapped"), backing, uploads.mapped_alias(), devices)?;
        }
        Ok(())
    }
    /// Private startup only: all solved BMS payloads and every unchanged
    /// unit buffer/retained upload are checked before the first allocation.
    pub fn validate_bms(programs:&cuteafd_ffi::programs::Programs<'a>,
        solved:&cuteafd_loader_inkling2::families::inkling2::bms_plan::SolvedSmall, rank:usize)->Result<()> {
        use cuteafd_loader_placement::placement::planner::Location;
        let cfg=&solved.inputs().cfg;
        let candidate=solved.candidate();
        candidate.validate_solved(solved.solved())?;
        let rank_plan=candidate.ranks.get(rank).context("BMS request rank outside solved plan")?;
        rank_plan.require_linked_programs(programs)?;
        let decode_layout=rank_plan.small_unit_layout(cfg,true)?;
        let prefill_layout=rank_plan.small_unit_layout(cfg,false)?;
        let check=|id:&str,bytes:usize,location|->Result<()> {
            let mut found=solved.solved().facts.allocations.iter().filter(|a|a.id==id);
            let owner=found.next().with_context(||format!("unadmitted BMS request owner {id}"))?;
            ensure!(found.next().is_none() && owner.bytes==u64::try_from(bytes)?
                && owner.location==location,"solved BMS request owner differs {id}");
            Ok(())
        };
        let device=rank_plan.location();
        let rank=usize::from(rank_plan.rank);
        for (prefix,unit) in [(format!("inkling2.decode.{rank}"),&decode_layout),
            (format!("inkling2.unit.{rank}.0"),&prefill_layout)] {
            for (name,&bytes) in &unit.buffers {
                check(&format!("{prefix}.{name}"),bytes,device)?;
            }
            check(&format!("{prefix}.uploads"),unit.upload_shape(cfg,
                rank_plan.shape.sequences.min(unit.rows))?.capacity_bytes()?,Location::PINNED)?;
        }
        Ok(())
    }

    pub fn rank_bms(programs:&cuteafd_ffi::programs::Programs<'a>,
        stream:Rc<Stream<'a>>,solved:&cuteafd_loader_inkling2::families::inkling2::bms_plan::SolvedSmall,rank:usize)->Result<Self> {
        Self::validate_bms(programs,solved,rank)?;
        let rank_plan=&solved.candidate().ranks[rank];
        let cfg=&solved.inputs().cfg;
        let cache=Rc::new(super::cache::CacheBank::new_bms_candidate(programs,stream.clone(),cfg,rank_plan)?);
        let decode=UnitOwner::new_bms_candidate(stream.clone(),cfg,rank_plan,true)?;
        let prefill=UnitOwner::new_bms_candidate(stream.clone(),cfg,rank_plan,false)?;
        let decode_uploads=decode.uploads(cfg,rank_plan.shape.sequences.min(decode.layout.rows))?;
        let prefill_uploads=vec![prefill.uploads(cfg,rank_plan.shape.sequences.min(prefill.layout.rows))?];
        Ok(Self {cache,decode,prefill:vec![prefill],decode_uploads,prefill_uploads,rank})
    }

    pub fn rank(stream: Rc<Stream<'a>>, inputs: &cuteafd_loader_inkling2::placement::families::inkling2::InklingInputs,
        admitted: &cuteafd_loader_inkling2::placement::families::inkling2::AdmittedInkling, rank: usize) -> Result<Self> {
        use cuteafd_loader_placement::{placement::LayerMode, placement::planner::Location};
        ensure!(rank < inputs.gpus && admitted.placement.layers.iter().all(|layer| match inputs.gpus {
            1 => matches!(layer.mode, LayerMode::Whole { gpu: 0, .. }),
            2 => layer.mode == LayerMode::HeadSplit,
            _ => false,
        }), "Inkling request owner requires admitted whole rank or head split");
        let cfg = &inputs.cfg;
        let sequences = usize::try_from(inputs.sequences)?;
        let context = usize::try_from(inputs.context.maximum)?;
        let pages = usize::try_from(admitted.solved.pool_tokens.div_ceil(64))?;
        let cache_layout = cuteafd_loader_inkling2::families::inkling2::execution::CacheLayout::with_formats(cfg, sequences, pages, inputs.kv_format, inputs.swa_format, inputs.gpus)?;
        let mark_slots = inputs.prefix_mark_slots;
        let decode_layout = UnitLayout::serving_decode_formats(cfg, inputs.decode_rows as usize, context, inputs.kv_format, inputs.swa_format, sequences, inputs.gpus)?;
        let prefill_layout = UnitLayout::serving_formats(cfg, usize::try_from(inputs.prefill.rows)?, context, inputs.kv_format, inputs.swa_format, sequences, inputs.gpus)?;
        let owner = |id: &str, bytes: usize, location| -> Result<()> {
            let allocation = admitted.solved.facts.allocations.iter().find(|allocation| allocation.id == id)
                .with_context(|| format!("Inkling unadmitted runtime owner {id}"))?;
            ensure!(allocation.location == location && allocation.bytes == bytes as u64,
                "Inkling runtime owner differs from admission: {id} {bytes}/{}", allocation.bytes);
            Ok(())
        };
        let device = Location::coordinator(u8::try_from(rank)?);
        owner(&format!("inkling2.cache.{rank}.active"), cache_layout.active_bytes()?, device)?;
        owner(&format!("inkling2.cache.{rank}.conv"), cache_layout.conv.bytes()?, device)?;
        if mark_slots > 0 { owner(&format!("inkling2.cache.{rank}.marks"), cache_layout.retained_bytes(mark_slots)?, device)?; }
        for &layer in &cache_layout.global_layers {
            let bytes = usize::try_from(cuteafd_loader_placement::placement::planner::sm120_request_backing(cache_layout.layer_page_bytes()? as u64)?)?;
            owner(&format!("inkling2.kv.{layer}.{rank}.records"), bytes, device)?;
        }
        for (prefix, layout) in std::iter::once((format!("inkling2.decode.{rank}"), &decode_layout))
            .chain((0..inputs.prefill.waves).map(|slot| (format!("inkling2.unit.{rank}.{slot}"), &prefill_layout))) {
            for (name, bytes) in &layout.buffers { owner(&format!("{prefix}.{name}"), *bytes, device)?; }
            let uploads = layout.upload_shape(cfg, sequences.min(layout.rows))?;
            owner(&format!("{prefix}.uploads"), uploads.capacity_bytes()?, Location::PINNED)?;
        }
        // Every extent was checked before the first allocation.
        let cache = Rc::new(super::cache::CacheBank::new(vec![stream.clone()], cache_layout, mark_slots)?);
        let decode = UnitOwner::new_decode(stream.clone(), decode_layout)?;
        let prefill = (0..inputs.prefill.waves).map(|_| UnitOwner::new(stream.clone(), prefill_layout.clone()))
            .collect::<Result<Vec<_>>>()?;
        let decode_uploads = decode.uploads(cfg, sequences.min(decode.layout.rows))?;
        let prefill_uploads = prefill.iter().map(|owner| owner.uploads(cfg, sequences.min(owner.layout.rows)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { decode_uploads, prefill_uploads, decode, prefill, cache, rank })
    }
}

/// Pad a bucketed decode step's packed metadata from `rows` live rows to `bucket`: position 0
/// (valid in every RoPE/clip window), every KV / ring slot -1 (writers skip negative slots),
/// conv slot 0 (a valid sequence; the FIR twins exit before reading it) and each padded row
/// its own segment start. Returns the padded row indices for the per-row tile and table planes.
fn pad_bucket(rows: usize, bucket: usize, positions: &mut Vec<i64>, slots: [&mut Vec<i64>; 3],
    conv: &mut Vec<i64>, first: &mut Vec<i32>) -> Result<Vec<usize>> {
    ensure!(rows > 0 && bucket >= rows, "Inkling bucket {bucket} is narrower than {rows} live rows");
    ensure!(positions.len() == rows && conv.len() == rows && first.len() == rows
        && slots.iter().all(|plane| plane.len() == rows), "Inkling packed metadata planes differ from live rows");
    let padded = (rows..bucket).collect::<Vec<_>>();
    for &row in &padded {
        let mask = crate::shared::decode_graph::masked_row(row);
        positions.push(0);
        conv.push(0);
        first.push(mask.seq_first);
    }
    for plane in slots { plane.extend(padded.iter().map(|&row| crate::shared::decode_graph::masked_row(row).kv_slot)); }
    Ok(padded)
}

impl<'a> UnitBuffers<'a> for UnitOwner<'a> {
    fn stream(&self) -> &Stream<'a> { &self.stream }
    fn layout(&self) -> &UnitLayout { &self.layout }
    fn buffer(&self, name: &str) -> Result<Buffer> { UnitOwner::buffer(self, name) }
}
impl Drop for UnitOwner<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("Inkling unit owners"); }
}

#[cfg(test)]
mod packed_tests {
    use super::*;

    /// #650: padded rows sit at position 0, write no KV / ring slot, start their own FIR
    /// segment on a valid conv slot, and tile and table themselves one row each.
    #[test]
    fn bucket_padding_masks_rows_live_to_bucket() -> Result<()> {
        let (mut positions, mut conv, mut first) = (vec![7, 8, 3], vec![2, 2, 5], vec![0, 0, 2]);
        let (mut local, mut global, mut ring) = (vec![10, 11, 12], vec![20, 21, 22], vec![1, 2, 3]);
        let padded = pad_bucket(3, 6, &mut positions, [&mut local, &mut global, &mut ring], &mut conv, &mut first)?;
        assert_eq!(padded, [3, 4, 5]);
        assert_eq!(positions, [7, 8, 3, 0, 0, 0]);
        assert_eq!((local, global, ring), (vec![10, 11, 12, -1, -1, -1], vec![20, 21, 22, -1, -1, -1], vec![1, 2, 3, -1, -1, -1]));
        assert_eq!(conv, [2, 2, 5, 0, 0, 0]);
        assert_eq!(first, [0, 0, 2, 3, 4, 5]);
        let (mut p, mut c, mut f, mut a, mut b, mut r) = (vec![1], vec![0], vec![0], vec![4], vec![4], vec![4]);
        assert!(pad_bucket(1, 1, &mut p, [&mut a, &mut b, &mut r], &mut c, &mut f)?.is_empty() && p == [1]);
        assert!(pad_bucket(2, 1, &mut p, [&mut a, &mut b, &mut r], &mut c, &mut f).is_err());
        Ok(())
    }
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_inkling2::{families::inkling2::execution::CacheLayout, families::inkling2::execution::UnitMetadata, families::inkling2::Inkling2Config};

    #[test]
    fn packed_metadata_keeps_sequence_frontiers_and_whole_row_offsets() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_flags(&library, 0)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let mut cfg = Inkling2Config::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/inkling2/fixtures/config.json"))?)?;
        cfg.layers = 2;
        cfg.local = vec![true, false];
        let cache = super::super::cache::CacheBank::new(vec![stream.clone()], CacheLayout::new(&cfg, 2, 4)?, 0)?;
        let mut unit = UnitOwner::new(stream.clone(), UnitLayout::serving_format(&cfg, 4, 128, cuteafd_loader_inkling2::families::inkling2::DEFAULT_KV, 2)?)?;
        let mut uploads = unit.uploads(&cfg, 2)?;
        let members = vec![
            PackedMember { sequence: 1, rows: 0..1, metadata: UnitMetadata::new(&cfg, 63..64, &[2], 4)? },
            PackedMember { sequence: 0, rows: 1..4, metadata: UnitMetadata::new(&cfg, 65..68, &[0, 3], 4)? },
        ];
        unit.packed_metadata(1, &cache, &members, None, &mut uploads)?;
        stream.drain()?;
        let values = |name: &str| -> Result<Vec<i64>> {
            let buffer = unit.buffer(name)?;
            let mut bytes = vec![0; buffer.bytes];
            library.copy_d2h_quiescent(&mut bytes, buffer)?;
            Ok(bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        assert_eq!(values("positions")?, [63, 65, 66, 67]);
        assert_eq!(values("cache_slots")?, [0, 1, 2, 3]);
        assert_eq!(values("global_slots")?, [191, 193, 194, 195]);
        assert_eq!(values("conv_slots")?, [1, 0, 0, 0]);
        let i32_values = |name: &str| -> Result<Vec<i32>> {
            let buffer = unit.buffer(name)?;
            let mut bytes = vec![0; buffer.bytes];
            library.copy_d2h_quiescent(&mut bytes, buffer)?;
            Ok(bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect())
        };
        assert_eq!(i32_values("first")?, [0, 1, 1, 1]);
        assert_eq!(i32_values("table_indices")?, [0, 1, 1, 1]);
        assert_eq!(&i32_values("tile_rows")?[..2], [0, 1]);
        assert_eq!(i32_values("page_table")?, [2, 0, 0, 3]);
        let stride = cache.layout.ring_sequence_bytes/4096;
        assert_eq!(values("ring_slots")?, [stride as i64+63, 65, 66, 67]);
        let packed = PackedLayerUnit { unit: &unit, cache: &cache, layer: 1, members: &members,
            uploads: std::cell::RefCell::new(&mut uploads) };
        assert_eq!(packed.buffer("partial")?.ptr, unit.buffer("partial")?.ptr);
        assert_eq!(packed.buffer("cache_slots")?.ptr, unit.buffer("global_slots")?.ptr);
        drop(packed);
        unit.decode_attention=true;
        unit.packed_metadata(1,&cache,&members,None,&mut uploads)?;stream.drain()?;
        let mut tiles=vec![0;16];library.copy_d2h_quiescent(&mut tiles,unit.buffer("tile_rows")?)?;
        assert_eq!(tiles.chunks_exact(4).map(|bytes|i32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>(),[0,1,2,3]);
        let packed=PackedLayerUnit{unit:&unit,cache:&cache,layer:1,members:&members,uploads:std::cell::RefCell::new(&mut uploads)};
        assert!(packed.decode_attention());
        Ok(())
    }

    #[test]
    fn gpu_prefill_ingress_pairs_prefill_wire_before_output_skips_decode_and_drops_link_first() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_flags(&library, 0)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let mut cfg = Inkling2Config::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/inkling2/fixtures/config.json"))?)?;
        cfg.layers = 2;
        cfg.local = vec![true, false];
        // Unit=2752 has the 1 KiB tail landmine (2752 * 4752 = 13,077,504 = 3072 mod 4096);
        // pairing expert_wire ahead of expert_output on prefill units resolves it with
        // <= planned backing, preserves exact separate inventory receipts, and keeps decode unpaired.
        let layout = UnitLayout::serving_format(&cfg, 2752, 2752,
            cuteafd_loader_inkling2::families::inkling2::DEFAULT_KV, 2)?;
        assert_eq!(layout.buffers["expert_wire"] % 4096, 3072);
        let mut unit = UnitOwner::new(stream.clone(), layout.clone())?;
        let wire = unit.buffer("expert_wire")?;
        let output = unit.buffer("expert_output")?;
        assert_eq!(wire.bytes, layout.buffers["expert_wire"]);
        assert_eq!(output.bytes, layout.buffers["expert_output"]);
        assert_eq!(output.ptr as usize, wire.ptr as usize + wire.bytes);
        let wire_plane = unit.request_plane(false).context("paired FP8 expert_wire plane expected")?;
        assert_eq!(wire_plane.slice().ptr, wire.ptr);
        assert_eq!(wire_plane.slice().bytes, wire.bytes);
        assert_eq!(wire_plane.offset(), 0);
        let bf16_plane = unit.request_plane(true).context("BF16 projection_input plane expected")?;
        assert_eq!(bf16_plane.slice().ptr, unit.buffer("projection_input")?.ptr);
        // Inventory still emits distinct non-overlapping receipts matching exact admitted extents.
        let devices = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&[0])?;
        let mut inventory = Inventory::new(devices, "retained",
            cuteafd_loader_placement::placement::planner::Lifetime::TARGET,
            cuteafd_core::memory_layout::Category::Workspace, "Inkling unit test");
        unit.inventory(&mut inventory, "inkling2.unit.0.0")?;
        let mut census = crate::shared::memory::receipts::Census::default();
        census.owners(inventory.receipts);
        census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
        let by_id = |suffix: &str| census.receipts.iter().find(|r| r.allocation.id.ends_with(suffix)).unwrap();
        assert_eq!(by_id(".expert_wire").allocation.bytes, layout.buffers["expert_wire"] as u64);
        assert_eq!(by_id(".expert_output").allocation.bytes, layout.buffers["expert_output"] as u64);
        assert!(by_id(".expert_wire").allocation.view.is_none());
        assert!(by_id(".expert_output").allocation.view.is_none());
        // Decode owners (including --decode-rows 96 in the 76..113 sub-MiB range) stay unpaired and staged.
        let decode_layout = UnitLayout::serving_format(&cfg, 96, 256,
            cuteafd_loader_inkling2::families::inkling2::DEFAULT_KV, 2)?;
        assert!(decode_layout.buffers["expert_wire"] < crate::shared::spark_waves::IN_PLACE_MIN_BYTES);
        let decode_unit = UnitOwner::new_decode(stream.clone(), decode_layout)?;
        assert!(decode_unit.decode_attention);
        assert_ne!(
            decode_unit.buffer("expert_output")?.ptr as usize,
            decode_unit.buffer("expert_wire")?.ptr as usize + decode_unit.buffer("expert_wire")?.bytes,
            "decode owners must not pair expert_wire and expert_output"
        );
        assert!(decode_unit.request_plane(false).is_none());
        assert!(decode_unit.request_plane(true).is_none());
        // Flipping decode_attention suppresses request planes even on a prefill owner.
        unit.decode_attention = true;
        assert!(unit.request_plane(false).is_none());
        assert!(unit.request_plane(true).is_none());
        // Verify Execution drops link before requests and prefill gates send_from on Prefill with ptr check.
        let engine = include_str!("engine.rs").split("#[cfg(test)]").next().unwrap();
        let exec = engine.split("pub struct Execution").nth(1).unwrap().split('}').next().unwrap();
        assert!(exec.find("pub link:").unwrap() < exec.find("pub requests:").unwrap());
        let prefill = include_str!("prefill.rs").split("#[cfg(test)]").next().unwrap();
        assert!(prefill.contains("kind == ExpertV2SourceKind::Prefill"));
        assert!(prefill.contains("plane.slice().ptr == input.ptr"));
        assert!(prefill.contains("self.waves.send_from("));
        assert!(prefill.contains("self.waves.send("));
        Ok(())
    }
}
