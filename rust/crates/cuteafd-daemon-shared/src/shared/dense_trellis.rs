//! Shared native K6 resident weights and serialized-lane projection owners.
pub mod mul1;
pub mod mul1_prefill;

use crate::shared::memory::device::{Allocation, Device};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category};
use cuteafd_loader_io::{LoadedTensor, formats::dense_trellis::LoadedDenseTrellis, formats::dense_trellis::TrellisSide, formats::exl3_storage::{core_width, exl3_module, tile_bytes, trellis_bytes, Exl3Codebook}};
use cuteafd_loader_placement::{placement::Demand, formats::trellis_core::{ProjectionScratchLayout, ROTATED_ALIGN}};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::Programs, Bf16F32Add, F32Bf16Narrow,
    dense_trellis::{DenseTrellisBuffers, DenseTrellisDispatch, DenseTrellisPolicy, DispatchStep,
        InputStep, TrellisDType, GroupedWorkspace, GROUPS}};
use std::{collections::BTreeMap, ffi::c_void};
use crate::shared::memory::Tag;
use cuteafd_core::memory_layout::ArenaTag;

/// Native bytes remain compressed on device; admission precedes allocation.
/// The caller selects ownership from the shared layer placement before packing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreWeightLayout {
    pub stem: String, pub side: cuteafd_loader_io::formats::dense_trellis::TrellisSide,
    pub rank: usize, pub ranks: usize, pub shape: [usize;2], pub bytes: usize, pub bits: usize,
    pub codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    /// The input's Hadamard block width.
    pub rotation: usize,
}
impl CoreWeightLayout {
    /// Program width key for the storage marker `bits`.
    pub fn width(&self) -> usize { core_width(self.bits) }
    pub fn from_shared(layout: cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout) -> Self {
        Self { stem: layout.stem, side: layout.side, rank: layout.rank, ranks: layout.ranks,
            shape: layout.shape, bytes: layout.bytes, bits: layout.bits, codebook: layout.codebook,
            rotation: layout.rotation }
    }
    pub fn new(projection: &cuteafd_loader_placement::formats::trellis_core::CoreProjection,
        side: TrellisSide, rank: usize, ranks: usize) -> Result<Self> {
        Ok(Self::from_shared(cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout::new(
            projection, side, rank, ranks)?))
    }
    pub fn check(&self, loaded: &LoadedDenseTrellis) -> Result<()> {
        let shard = &loaded.shard;
        ensure!(loaded.codebook == self.codebook && shard.side == self.side && shard.shape == self.shape
            && shard.payload.len() == self.shared_layout().payload_bytes()?
            && shard.suh.len() == self.shape[1] * 2 && shard.svh.len() == self.shape[0] * 2,
            "native K6 packed shard differs from admitted operands");
        Ok(())
    }

    pub fn read(&self, mut read: impl FnMut(&str) -> Result<LoadedTensor>) -> Result<LoadedDenseTrellis> {
        let mut tensors = BTreeMap::new();
        for suffix in self.members() {
            let tensor = read(&format!("{}.{}", self.stem, suffix))?;
            tensors.insert(suffix, tensor);
        }
        let metadata = tensors.iter().map(|(&suffix, tensor)| (suffix, cuteafd_loader_io::SafetensorsTensorMetadata {
            name: tensor.info.name.clone(), dtype: tensor.info.dtype.clone(), shape: tensor.info.shape.clone(),
            byte_offset: tensor.info.byte_offset, byte_length: tensor.info.byte_length,
        })).collect::<BTreeMap<_, _>>();
        let suffixes = tensors.keys().copied().collect::<Vec<_>>();
        let module = self.module(&suffixes, |suffix| metadata.get(suffix))?;
        let loaded = self.pack(&module, |name| {
            let suffix = name.strip_prefix(&format!("{}.", self.stem)).context("native K6 source stem")?;
            tensors.remove(suffix).context("native K6 source member already consumed")
        })?;
        self.check(&loaded)?;
        Ok(loaded)
    }

    /// This projection as its headers store it, under the admitted width key: where two codes share
    /// the tile width the headers give the other one, and the `.fitq` marker payload decides.
    fn module<'m>(&self, suffixes: &[&str], member: impl Fn(&str) -> Option<&'m cuteafd_loader_io::SafetensorsTensorMetadata>)
        -> Result<cuteafd_loader_io::formats::exl3_storage::Exl3Module> {
        let mut module = exl3_module(&self.stem, suffixes, member)?;
        ensure!(module.codebook == self.codebook && tile_bytes(module.bits) == tile_bytes(self.bits),
            "{}: trellis codebook/bits differ from admission", self.stem);
        module.bits = self.bits;
        Ok(module)
    }

    /// The checkpoint members of this projection, by suffix.
    fn members(&self) -> Vec<&'static str> {
        let mut members = vec!["trellis", "suh", "svh", self.codebook.marker()];
        if self.codebook.is_fitq() { members.push("fitq_srow"); }
        members
    }

    pub fn shared_layout(&self) -> cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout {
        cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout {
            stem: self.stem.clone(), side: self.side, rank: self.rank, ranks: self.ranks,
            shape: self.shape, bytes: self.bytes, bits: self.bits, codebook: self.codebook, rotation: self.rotation,
        }
    }

    /// Nonadopted families retain standalone requests until their arena migration.
    pub fn load_recorded<'a>(&self, device: Device<'a>, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        dense: &crate::shared::experts::rtx::dense::DenseLoad<'a>, stream: *mut c_void) -> Result<CoreWeights<'a>> {
        self.load_recorded_with(device, checkpoint, dense, stream,
            |name, bytes| crate::shared::memory::weight_arena::weight_allocation(device, None, name, bytes, ArenaTag::weights("shared/k6-core")))
    }

    fn output_start(&self, total: usize) -> Result<usize> {
        let local = self.shape[0];
        if local.checked_mul(self.ranks) == Some(total) {
            return Ok(self.rank * local);
        }
        ensure!(self.ranks == 2, "uneven output shard needs two ranks");
        let span = cuteafd_loader_io::shared::vocabulary::shard(total, 128, self.rank)?;
        ensure!(span.len() == local, "uneven output shard differs from admitted width");
        Ok(span.start)
    }

    /// The shared mount/push recipe; only final named storage is injected.
    pub fn load_recorded_with<'a>(&self, device: Device<'a>, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        dense: &crate::shared::experts::rtx::dense::DenseLoad<'a>, stream: *mut c_void,
        allocate: impl FnMut(&str, usize) -> Result<Allocation<'a>>) -> Result<CoreWeights<'a>> {
        self.load_recorded_bands(device, checkpoint, dense, stream, None, allocate)
    }

    /// Output bands must be complete Hadamard blocks and remain in logical output order.
    pub fn load_recorded_bands<'a>(&self, device: Device<'a>, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        dense: &crate::shared::experts::rtx::dense::DenseLoad<'a>, stream: *mut c_void,
        output_rows: Option<&[std::ops::Range<usize>]>,
        mut allocate: impl FnMut(&str, usize) -> Result<Allocation<'a>>) -> Result<CoreWeights<'a>> {
        use crate::shared::experts::rtx::dense::{Job, Operand, Rect, Step};
        let metadata = |name: &str| -> Result<&cuteafd_loader_io::SafetensorsTensorMetadata> {
            let at = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name))
                .map_err(|_| anyhow::anyhow!("checkpoint lacks {name}"))?;
            Ok(&checkpoint.tensors[at].meta)
        };
        let stem = &self.stem;
        let suffixes = self.members();
        let metadata = suffixes.iter().map(|&s| Ok((s, metadata(&format!("{stem}.{s}"))?.clone())))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let module = self.module(&suffixes, |s| metadata.get(s))?;
        ensure!(module.rotation() == [self.rotation, 128], "{stem}: rotation widths {:?} differ from admission", module.rotation());
        // The marker is four bytes: checked on the host while planning.
        let marker = crate::shared::checkpoint_read::read_tensor(checkpoint, &format!("{stem}.{}", self.codebook.marker()))?;
        ensure!(marker.bytes.as_slice() == self.codebook.marker_value(self.bits).to_le_bytes(),
            "{stem}: unsupported {} marker payload", self.codebook.marker());
        let (n, k) = (module.output_features, module.input_features);
        let [local_n, local_k] = self.shape;
        let (n0, k0) = match self.side {
            TrellisSide::Output => (self.output_start(n)?, 0),
            TrellisSide::Input => (0, self.rank * local_k),
        };
        ensure!(match self.side { TrellisSide::Output => local_k == k,
            TrellisSide::Input => local_n == n && local_k * self.ranks == k }
            && local_n % 128 == 0 && local_k % 128 == 0, "{stem}: K6 shard geometry");
        let tile_bytes = tile_bytes(self.bits);
        let tile_payload = trellis_bytes(local_k, local_n, self.bits);
        let payload = allocate(&format!("{stem}.trellis"), self.shared_layout().payload_bytes()?)?;
        let k16 = local_k / 16;
        let default = [n0..n0 + local_n];
        let bands = output_rows.unwrap_or(&default);
        ensure!(output_rows.is_none() || self.side == TrellisSide::Output, "explicit bands require output split");
        ensure!(bands.iter().all(|b| !b.is_empty() && b.end <= n && b.start%128 == 0 && b.end%128 == 0)
            && bands.windows(2).all(|w| w[0].end <= w[1].start)
            && bands.iter().map(|b| b.len()).sum::<usize>() == local_n, "{stem}: invalid output bands");
        let mut offset = 0;
        for band in bands {
            let size = trellis_bytes(local_k, band.len(), self.bits);
            let dst = Buffer { ptr: payload.buffer.ptr.wrapping_byte_add(offset), bytes: size, ..payload.buffer };
            for (kr, source) in self.payload_rects_band(checkpoint, n, k0, band.clone())? {
                let rows = source.rows.len();
                dense.step(Step { device: device.id, rects: vec![source], jobs: vec![Job::TrellisTiles {
                    rows, k0: kr, tiles: band.len()/16, tile_bytes, k16,
                    input: self.side == TrellisSide::Input, dst }] }, stream)?;
            }
            offset += size;
        }
        let mut vector = |suffix: &str, spans: &[std::ops::Range<usize>]| -> Result<Allocation<'a>> {
            let name = format!("{stem}.{suffix}");
            let mut lands = Vec::new();
            let mut bytes = 0;
            for span in spans {
                let rect = Rect::run(checkpoint, &name, span.start*2..span.end*2)?;
                let size = rect.bytes();
                lands.push((rect, bytes));
                bytes += size;
            }
            let allocation = allocate(&name, bytes)?;
            dense.operand(Operand { device: device.id, buffer: allocation.buffer, lands, bytes })?;
            Ok(allocation)
        };
        if self.codebook.is_fitq() {
            // The FITQ row scales follow the tiles in the payload owner, in the shard's output order.
            let name = format!("{stem}.fitq_srow");
            let row_scale = crate::shared::checkpoint_read::read_tensor(checkpoint, &name)?;
            cuteafd_loader_io::formats::dense_trellis::validate_fitq_row_scale(stem, &row_scale.bytes, self.codebook)?;
            let signs = crate::shared::checkpoint_read::read_tensor(checkpoint, &format!("{stem}.suh"))?;
            cuteafd_loader_io::formats::dense_trellis::validate_fitq_input_signs(stem, &signs.bytes)?;
            let stride = self.codebook.row_scale_bytes(1);
            let mut lands = Vec::new();
            let mut bytes = 0;
            for span in bands {
                let rect = Rect::run(checkpoint, &name, span.start*stride..span.end*stride)?;
                let size = rect.bytes();
                lands.push((rect, bytes));
                bytes += size;
            }
            ensure!(tile_payload + bytes == payload.buffer.bytes, "{stem}: FITQ row scale extent");
            let tail = Buffer { ptr: payload.buffer.ptr.wrapping_byte_add(tile_payload), bytes, ..payload.buffer };
            dense.operand(Operand { device: device.id, buffer: tail, lands, bytes })?;
        }
        let suh = vector("suh", &[k0..k0 + local_k])?;
        let svh = vector("svh", bands)?;
        ensure!(payload.buffer.bytes + suh.buffer.bytes + svh.buffer.bytes == self.bytes,
            "{stem}: K6 shard differs from admitted bytes");
        Ok(CoreWeights { payload, suh, svh, shape: self.shape, side: self.side, bits: self.bits, codebook: self.codebook,
            rotation: self.rotation })
    }

    /// Header-only source windows shared by recorded loading and admission tests.
    pub fn payload_rects(&self, checkpoint: &cuteafd_loader_placement::plan::Checkpoint, outputs: usize)
        -> Result<Vec<(usize, crate::shared::experts::rtx::dense::Rect)>> {
        let [local_n, local_k] = self.shape;
        let (n0, k0) = match self.side {
            TrellisSide::Output => (self.output_start(outputs)?, 0),
            TrellisSide::Input => (0, self.rank * local_k),
        };
        self.payload_rects_band(checkpoint, outputs, k0, n0..n0 + local_n)
    }

    fn payload_rects_band(&self, checkpoint: &cuteafd_loader_placement::plan::Checkpoint, outputs: usize,
        k0: usize, band: std::ops::Range<usize>) -> Result<Vec<(usize, crate::shared::experts::rtx::dense::Rect)>> {
        use crate::shared::experts::rtx::dense::{Rect, TRANSFORM_BYTES};
        let local_k = self.shape[1];
        let tile_bytes = tile_bytes(self.bits);
        let trellis = format!("{}.trellis", self.stem);
        // Checkpoint [K16][N16][tile]: each shard is a column window of K16 rows.
        let cols = (band.start / 16) * tile_bytes..band.end / 16 * tile_bytes;
        let per = (TRANSFORM_BYTES / cols.len()).max(1);
        (0..local_k / 16).step_by(per).map(|kr| {
            let rows = per.min(local_k / 16 - kr);
            let source = Rect::tensor(checkpoint, &trellis,
                Some(k0 / 16 + kr..k0 / 16 + kr + rows), Some(cols.clone()))?;
            ensure!(source.row_bytes == (outputs / 16) * tile_bytes, "{trellis}: trellis row extent");
            Ok((kr, source))
        }).collect()
    }

    pub fn demand(&self, device: u8) -> Demand {
        Demand::new(device,Category::Weights,format!("native K6 {}",self.stem),self.bytes as u64,Basis::Exact)
    }
    pub fn pack(&self,module:&cuteafd_loader_io::formats::exl3_storage::Exl3Module,
        read:impl FnMut(&str)->Result<LoadedTensor>) -> Result<cuteafd_loader_io::formats::dense_trellis::LoadedDenseTrellis> {
        ensure!(module.rotation() == [self.rotation, 128], "{}: rotation widths {:?} differ from admission", self.stem, module.rotation());
        let loaded=cuteafd_loader_io::formats::dense_trellis::load_native_shard(&self.stem,module,self.side,self.rank,self.ranks,read)?;
        ensure!(loaded.codebook==self.codebook && loaded.shard.shape==self.shape
            && loaded.shard.payload.len()+loaded.shard.suh.len()+loaded.shard.svh.len()==self.bytes,
            "native K6 packed shard differs from admitted geometry/bytes");
        self.check(&loaded)?;
        Ok(loaded)
    }
    pub fn upload<'a>(&self,device:Device<'a>,loaded:cuteafd_loader_io::formats::dense_trellis::LoadedDenseTrellis)
        -> Result<CoreWeights<'a>> {
        self.upload_with(device, loaded, |_, bytes| Allocation::new(device, bytes, Tag::weights("shared/k6-core")))
    }
    pub fn upload_with<'a>(&self,device:Device<'a>,loaded:LoadedDenseTrellis,
        mut allocate:impl FnMut(&str,usize)->Result<Allocation<'a>>) -> Result<CoreWeights<'a>> {
        self.check(&loaded)?;
        let shard=loaded.shard;
        ensure!(loaded.codebook==self.codebook && shard.side==self.side && shard.shape==self.shape
            && shard.payload.len()+shard.suh.len()+shard.svh.len()==self.bytes,
            "native K6 upload differs from admitted shard");
        let mut upload=|suffix:&str,bytes:&[u8]|->Result<Allocation<'a>> {
            let _scope=cuteafd_ffi::memory_ledger::scope("weights/native K6 core");
            let owner=crate::shared::memory::weight_arena::checked_weight_allocation(
                device,&format!("{}.{suffix}",self.stem),bytes.len(),&mut allocate)?;
            device.run(||device.library.copy_h2d(owner.buffer,bytes))?;
            Ok(owner)
        };
        Ok(CoreWeights{payload:upload("trellis",&shard.payload)?,suh:upload("suh",&shard.suh)?,svh:upload("svh",&shard.svh)?,
            shape:self.shape,side:self.side,bits:self.bits,codebook:self.codebook,rotation:self.rotation})
    }
}
pub struct CoreWeights<'a> {
    pub payload:Allocation<'a>, pub suh:Allocation<'a>, pub svh:Allocation<'a>,
    pub shape:[usize;2], pub side:cuteafd_loader_io::formats::dense_trellis::TrellisSide, pub bits:usize,
    pub codebook:cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    /// The input's Hadamard block width: a projection launches only with a program of the same width.
    pub rotation:usize,
}
impl CoreWeights<'_> {
    /// Program width key for the storage marker `bits`, as program policies state it.
    pub fn width(&self) -> usize { core_width(self.bits) }
}


/// All mutable projection storage is private to a serialized execution lane.
/// Weight storage is separate and may be shared by lanes on the same device.
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct ProjectionLayout { pub extents:BTreeMap<&'static str,usize>, pub rows:usize }
impl ProjectionLayout {
    pub fn merge(&mut self,other:&Self)->Result<()> {
        let mut layout=ProjectionScratchLayout {
            extents:self.extents.clone(), rows:self.rows };
        layout.merge(&ProjectionScratchLayout {
            extents:other.extents.clone(),rows:other.rows })?;
        self.extents=layout.extents;Ok(())
    }
    pub fn bytes(&self)->Result<usize> {
        ProjectionScratchLayout {
            extents:self.extents.clone(),rows:self.rows }.bytes()
    }
    pub fn new(program:&DenseTrellisDispatch<'_>,rows:usize)->Result<Self> {
        let p=program.policy();p.validate_rows(rows)?;
        Self::with_workspace(p.input,p.output,(&p.codebook,p.bits),rows,program.workspace())
    }
    /// `codebook` is the core's (native name, bits): it decides the split-K partial rows.
    fn with_workspace(input:usize,output:usize,codebook:(&str,usize),rows:usize,
        w:cuteafd_ffi::dense_trellis::DenseTrellisWorkspace)->Result<Self> {
        let layout=if w.partial == 0 && w.fused.is_none() {
            ProjectionScratchLayout::new_static(input,output,rows)?
        } else { ProjectionScratchLayout::for_exact_core(input,output,rows,w.fused.is_some(),codebook.0,codebook.1)? };
        ensure!([("rotated",w.rotated),("table",w.pointer_table),("scales",w.block_scales),
            ("partial",w.partial),(if w.partial == 0 {"static accumulator"} else {"accumulator"},w.accumulator)].iter()
            .all(|(name,bytes)|layout.extents.get(name).copied().unwrap_or(0)==*bytes)
            && layout.extents.get("fused").copied()==w.fused,
            "K6 package/planner scratch mismatch");
        Ok(Self{extents:layout.extents,rows:layout.rows})
    }
    pub fn demand(&self,device:u8,name:&str)->Result<Demand> {
        Ok(Demand::new(device,Category::Workspace,name,self.bytes()? as u64,Basis::Exact))
    }
    pub fn allocate_packed<'a>(&self, device: Device<'a>, tag: Tag) -> Result<ProjectionScratch<'a>> {
        let layout = ProjectionScratchLayout { extents: self.extents.clone(), rows: self.rows };
        let packed = layout.packed()?;
        let backing = Allocation::new(device, packed.bytes, tag)?;
        self.bind_packed(device, backing)
    }
    /// Allocate one standalone 64 KiB-aligned packed scratch backing (`#898 / #28352`) with
    /// `"rotated"` at offset 0 (`ptr % 65_536 == 0`), charging the exact physical allocation
    /// (`packed_aligned_64k_bytes()`) once to `tag` in `memory_ledger`.
    #[track_caller]
    pub fn allocate_packed_aligned_64k<'a>(&self, device: Device<'a>, tag: Tag) -> Result<ProjectionScratch<'a>> {
        let layout = ProjectionScratchLayout { extents: self.extents.clone(), rows: self.rows };
        let packed = layout.packed_rotated_first()?;
        let backing = Allocation::aligned_64k(device, packed.bytes, tag)?;
        self.bind_packed_aligned_64k(device, backing)
    }
    /// Bind packed scratch regions onto a caller-owned arena backing view and
    /// initialize its rotated-input pointer table. Shared by [`Self::allocate_packed`]
    /// and family workspace arenas so region carving is never duplicated.
    pub fn bind_packed<'a>(&self, device: Device<'a>, backing: Allocation<'a>) -> Result<ProjectionScratch<'a>> {
        let layout = ProjectionScratchLayout { extents: self.extents.clone(), rows: self.rows };
        let storage = layout.storage()?;
        let packed = layout.packed()?;
        let ordered: Vec<_> = storage.owners.keys().copied().collect();
        self.bind_packed_regions(device, backing, &storage, &ordered, packed, true)
    }
    /// Bind rotated-first packed scratch regions onto a 64 KiB-aligned backing view so
    /// `"rotated"` starts at offset 0 (`ptr % 65_536 == 0`).
    pub fn bind_packed_aligned_64k<'a>(&self, device: Device<'a>, backing: Allocation<'a>) -> Result<ProjectionScratch<'a>> {
        ensure!(
            backing.buffer.ptr as usize % cuteafd_core::aligned_device::DEVICE_ALIGN_64K == 0,
            "dense trellis 64 KiB aligned scratch backing is misaligned ({:#x})",
            backing.buffer.ptr as usize
        );
        let layout = ProjectionScratchLayout { extents: self.extents.clone(), rows: self.rows };
        let (storage, owners) = layout.rotated_first_owners()?;
        let packed = layout.packed_rotated_first()?;
        let ordered: Vec<_> = owners.into_iter().map(|(name, _)| name).collect();
        self.bind_packed_regions(device, backing, &storage, &ordered, packed, false)
    }
    fn bind_packed_regions<'a>(
        &self,
        device: Device<'a>,
        backing: Allocation<'a>,
        storage: &cuteafd_loader_placement::formats::trellis_core::ProjectionStorageLayout,
        ordered: &[&'static str],
        packed: cuteafd_loader_placement::serving_capacity::PackedWeightRegions,
        shift_rotated: bool,
    ) -> Result<ProjectionScratch<'a>> {
        ensure!(
            backing.buffer.device_id == device.id && backing.buffer.bytes == packed.bytes,
            "dense trellis packed scratch backing differs (device {} vs {}, bytes {} vs {})",
            backing.buffer.device_id,
            device.id,
            backing.buffer.bytes,
            packed.bytes
        );
        let owner_regions: BTreeMap<&'static str, _> = ordered.iter().copied().zip(packed.regions).collect();
        let buffers = self.extents.iter().map(|(&name, &bytes)| {
            let (owner, offset) = if let Some(&offset) = storage.route_offsets.get(name) {
                ("route arena", offset)
            } else {
                (name, 0)
            };
            let region = &owner_regions[owner];
            let offset = if shift_rotated && name == "rotated" {
                rotated_offset(backing.buffer.ptr as usize + region.start)
            } else {
                offset
            };
            Ok((name, crate::shared::prefix::view(backing.buffer, region.start + offset, bytes)?))
        }).collect::<Result<BTreeMap<_, _>>>()?;
        if let Some(&table_bytes)=self.extents.get("table") {
            let pointer=if table_bytes>=GROUPS*8 {GroupedWorkspace::pointer_table(buffers["rotated"])?}
                else {(buffers["rotated"].ptr as u64).to_le_bytes().to_vec()};
            device.run(||device.library.copy_h2d(buffers["table"],&pointer))?;
        }
        Ok(ProjectionScratch { _owners: BTreeMap::from([("projection arena", backing)]), buffers, rows: self.rows })
    }
    pub fn allocate<'a>(&self,device:Device<'a>,tag:Tag)->Result<ProjectionScratch<'a>> {
        let _scope = cuteafd_ffi::memory_ledger::scope("workspace/native-projection");
        let storage=ProjectionScratchLayout {
            extents:self.extents.clone(),rows:self.rows }.storage()?;
        let mut owners=BTreeMap::new();
        for (&name,&bytes) in &storage.owners {owners.insert(name,Allocation::new(device,bytes,tag)?);}
        let mut buffers=BTreeMap::new();
        for (&name,&bytes) in &self.extents {
            let buffer=if let Some(&offset)=storage.route_offsets.get(name) {
                crate::shared::prefix::view(owners["route arena"].buffer,offset,bytes)?
            } else if name=="rotated" {
                let owner=owners[name].buffer;
                crate::shared::prefix::view(owner,rotated_offset(owner.ptr as usize),bytes)?
            } else {owners[name].buffer};
            buffers.insert(name,buffer);
        }
        // Entry 0 is the standalone rotated input; a grouped launch reads one
        // fixed quarter per member, and quarter 0 starts at that same address.
        let pointer=if self.extents["table"]>=GROUPS*8 {GroupedWorkspace::pointer_table(buffers["rotated"])?}
            else {(buffers["rotated"].ptr as u64).to_le_bytes().to_vec()};
        device.run(||device.library.copy_h2d(buffers["table"],&pointer))?;
        Ok(ProjectionScratch{_owners:owners,buffers,rows:self.rows})
    }
}
/// From the start of the rotated rows' owner to their own ([`ROTATED_ALIGN`]).
fn rotated_offset(owner:usize)->usize { owner.next_multiple_of(ROTATED_ALIGN)-owner }
pub struct ProjectionScratch<'a> {
    pub _owners:BTreeMap<&'static str,Allocation<'a>>,
    pub buffers:BTreeMap<&'static str,Buffer>,pub rows:usize,
}
impl ProjectionScratch<'_> {
    pub fn allocation_receipts(&self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        for (&key, owner) in &self._owners {
            inventory.device(&format!("{name}.storage.{}", key.replace(' ', "_")), owner.raw_buffer())?;
        }
        for (&key, &buffer) in &self.buffers {
            let start = buffer.ptr as usize;
            let end = start.checked_add(buffer.bytes).context("projection view overflow")?;
            let mut owners = self._owners.iter().filter(|(_, owner)| {
                let raw = owner.raw_buffer();
                buffer.device_id == raw.device_id && start >= raw.ptr as usize
                    && (raw.ptr as usize).checked_add(raw.bytes)
                        .is_some_and(|limit| end <= limit)
            });
            let (&backing, owner) = owners.next().context("projection view without backing")?;
            ensure!(owners.next().is_none(), "ambiguous projection backing");
            inventory.view(&format!("{name}.view.{key}"), buffer,
                &format!("{name}.storage.{}", backing.replace(' ', "_")), owner.raw_buffer())?;
        }
        Ok(())
    }
    fn buffers(&self,input:Buffer,weights:&CoreWeights<'_>)->DenseTrellisBuffers {
        let get=|name|self.buffers[name];
        DenseTrellisBuffers {input,payload:weights.payload.buffer,suh:weights.suh.buffer,svh:weights.svh.buffer,
            rotated:get("rotated"),pointer_table:get("table"),scales:get("scales"),partial:self.buffers.get("partial").copied().unwrap_or_default(),
            fused:self.buffers.get("fused").or_else(||self.buffers.get("partial")).copied().unwrap_or_default(),
            accumulator:*self.buffers.get("accumulator").or_else(||self.buffers.get("static accumulator")).expect("admitted accumulator"),
            a8:self.buffers.get("a8").copied().unwrap_or_default()}
    }
}
/// Replace the producer's retained copy with one exact RNE narrowing launch.
/// Callers serialize the source accumulator and retain destination through drain.
pub fn retain_partial(narrow: &F32Bf16Narrow<'_>, source: Buffer, destination: Buffer,
    count: usize, stream: *mut c_void) -> Result<()> {
    validate_retained_partial(source, destination, count)?;
    // SAFETY: checked distinct typed extents and device; the serialized lane
    // orders the producer and retains both owners until this stream drains.
    unsafe { narrow.launch(source.ptr, destination.ptr, count, stream) }
}
/// Zero-waste `*live_rows` variant of [`retain_partial`]: validates full bucket
/// typed extents, alignment, `flags == 0`, matching devices, and disjointness
/// before launching [`F32Bf16Narrow::launch_live`].
///
/// # Safety
/// `source`, `destination`, and `stream` belong to the active device and remain
/// live through the ordered launch; `live_rows` points to a live 4-byte aligned
/// `u32` (never null).
pub unsafe fn retain_partial_live(
    narrow: &F32Bf16Narrow<'_>,
    source: Buffer,
    destination: Buffer,
    rows: usize,
    width: usize,
    live_rows: *const u32,
    stream: *mut c_void,
) -> Result<()> {
    let elements = rows.checked_mul(width).context("K6 live partial extent overflow")?;
    ensure!(!live_rows.is_null(), "K6 retained partial null live_rows pointer");
    ensure!(live_rows as usize % 4 == 0, "K6 retained partial unaligned live_rows pointer");
    validate_retained_partial(source, destination, elements)?;
    // SAFETY: validated distinct full-bucket typed extents, alignment, flags, and device;
    // caller guarantees live buffer/stream ownership and valid `live_rows` pointer.
    unsafe { narrow.launch_live(source.ptr.cast_const(), destination.ptr, rows, width, live_rows, stream) }
}
fn validate_retained_partial(source: Buffer, destination: Buffer, count: usize) -> Result<()> {
    let input = count.checked_mul(4).filter(|&n| n > 0).context("K6 partial F32 extent overflow")?;
    let output = count.checked_mul(2).context("K6 partial BF16 extent overflow")?;
    ensure!(count <= (i64::MAX - 255) as usize, "K6 partial native extent overflow");
    ensure!(source.device_id >= 0 && destination.device_id == source.device_id,
        "K6 retained partial device mismatch");
    for (buffer, bytes, alignment) in [(source, input, 4), (destination, output, 2)] {
        ensure!(buffer.flags == 0 && !buffer.ptr.is_null() && buffer.ptr as usize % alignment == 0
            && buffer.bytes >= bytes && (buffer.ptr as usize).checked_add(bytes).is_some(),
            "K6 retained partial extent/alignment");
    }
    let src = source.ptr as usize;
    let dst = destination.ptr as usize;
    ensure!(src + input <= dst || dst + output <= src, "K6 retained partial aliases accumulator");
    Ok(())
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn projection_census_uses_actual_backing_without_native_work() -> Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location};
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let allocation = Allocation::new(Device { library: &library, id: 1 }, 1024, crate::shared::memory::TEST)?;
        let owner = allocation.buffer;
        let view = Buffer { ptr: (owner.ptr as usize + 128) as *mut c_void, bytes: 256, ..owner };
        let mut scratch = ProjectionScratch { _owners: BTreeMap::from([("workspace", allocation)]),
            buffers: BTreeMap::from([("partial", view)]), rows: 8 };
        library.cuda_set_device(0)?;
        let before = fixture.events()?;
        let physical = [1, 0];
        let devices = CoordinatorDevices::new(&physical)?;
        let mut inventory = Inventory::new(devices, "fixture", Lifetime::TARGET, Category::Workspace, "projection");
        scratch.allocation_receipts(&mut inventory, "core")?;
        assert_eq!(inventory.receipts.len(), 2);
        let backing = &inventory.receipts[0];
        assert_eq!((backing.address, backing.allocation.bytes, backing.allocation.location),
            (owner.ptr as u64, owner.bytes as u64, Location::coordinator(0)));
        let part = &inventory.receipts[1];
        assert_eq!((part.address, part.allocation.bytes), (view.ptr as u64, view.bytes as u64));
        let alias = part.allocation.view.as_ref().unwrap();
        assert_eq!((&alias.backing, alias.offset), (&backing.allocation.id, 128));
        for bad in [Buffer { bytes: 1024, ..view }, Buffer { device_id: 0, ..view }] {
            scratch.buffers.insert("partial", bad);
            let mut inventory = Inventory::new(devices, "invalid", Lifetime::TARGET, Category::Workspace, "projection");
            assert!(scratch.allocation_receipts(&mut inventory, "core").is_err());
        }
        assert_eq!(library.cuda_get_device()?, 0);
        assert_eq!(fixture.events()?, before, "census must not allocate, switch, synchronize or reset");
        Ok(())
    }

    #[test]
    fn packed_projection_retains_one_backing_and_initializes_pointer_views() -> Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime};
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        for layout in [ProjectionScratchLayout::new(128, 256, 3)?,
            ProjectionScratchLayout::new_with_fused(128, 256, 3, true)?,
            ProjectionScratchLayout::grouped(128, 256, 3, 4)?] {
            let projection = ProjectionLayout { extents: layout.extents.clone(), rows: layout.rows };
            let before = fixture.events()?.matches('D').count();
            let scratch = projection.allocate_packed(device, Tag::workspace("step5/test-projection"))?;
            assert_eq!(fixture.events()?.matches('D').count() - before, 1);
            assert_eq!(scratch._owners.len(), 1);
            let storage = layout.storage()?;
            let packed = layout.packed()?;
            let backing = scratch._owners["projection arena"].buffer;
            assert_eq!(backing.bytes, layout.packed_bytes()?);
            let owner_regions: BTreeMap<&'static str, _> = storage.owners.keys().copied().zip(&packed.regions).collect();
            for (&name, &bytes) in &layout.extents {
                let (owner, offset) = storage.route_offsets.get(name).map_or((name, 0), |&o| ("route arena", o));
                let region = owner_regions[owner];
                let view = scratch.buffers[name];
                let start = region.start + offset;
                if name == "rotated" {
                    assert!((start..start + ROTATED_ALIGN).contains(&(view.ptr as usize - backing.ptr as usize)));
                    assert_eq!(view.ptr as usize % ROTATED_ALIGN, 0);
                } else { assert_eq!(view.ptr as usize - backing.ptr as usize, start); }
                assert!(view.ptr as usize - backing.ptr as usize + bytes <= region.end);
                assert_eq!(view.bytes, bytes);
                assert_eq!(view.ptr as usize % 256, 0);
                assert!(region.end <= backing.bytes);
            }
            assert!(packed.regions.windows(2).all(|r| r[0].end <= r[1].start));
            let expected = if layout.extents["table"] >= GROUPS * 8 {
                GroupedWorkspace::pointer_table(scratch.buffers["rotated"])?
            } else { (scratch.buffers["rotated"].ptr as u64).to_le_bytes().to_vec() };
            let mut actual = vec![0; expected.len()];
            device.run(|| library.copy_d2h_quiescent(&mut actual, scratch.buffers["table"]))?;
            assert_eq!(actual, expected);
            let mut inventory = Inventory::new(CoordinatorDevices::new(&[0])?, "packed",
                Lifetime::TARGET, Category::Workspace, "projection");
            scratch.allocation_receipts(&mut inventory, "core")?;
            assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_none()).count(), 1);
            assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_some()).count(), layout.extents.len());
            // Families that have not opted in still retain the original five owners.
            assert_eq!(projection.allocate(device, Tag::workspace("step5/test-projection"))?._owners.len(), 5);
        }
        Ok(())
    }

    #[test]
    fn packed_aligned_64k_projection_places_rotated_at_64k_boundary_and_charges_exact_backing() -> Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::aligned_device::{aligned_64k_raw_bytes, DEVICE_ALIGN_64K};
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime};
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        for layout in [
            ProjectionScratchLayout::new(4096, 1024, 64)?,
            ProjectionScratchLayout::new_with_fused(5120, 1152, 64, true)?,
        ] {
            let projection = ProjectionLayout { extents: layout.extents.clone(), rows: layout.rows };
            let scratch = projection.allocate_packed_aligned_64k(device, Tag::workspace("v41/test-align64k-proj"))?;
            let owner = &scratch._owners["projection arena"];
            assert_eq!(owner.buffer.ptr as usize % DEVICE_ALIGN_64K, 0);
            assert_eq!(owner.buffer.bytes, layout.packed_rotated_first_bytes()?);
            assert_eq!(owner.buffer.bytes + ROTATED_ALIGN, layout.packed_bytes()?);
            assert_eq!(owner.raw_buffer().bytes, layout.packed_aligned_64k_bytes()?);
            assert_eq!(owner.raw_buffer().bytes, aligned_64k_raw_bytes(owner.buffer.bytes)?);
            assert_eq!(scratch.buffers["rotated"].ptr as usize, owner.buffer.ptr as usize);
            assert_eq!(scratch.buffers["rotated"].ptr as usize % DEVICE_ALIGN_64K, 0);

            let mut actual = vec![0u8; 8];
            device.run(|| library.copy_d2h_quiescent(&mut actual, scratch.buffers["table"]))?;
            assert_eq!(u64::from_le_bytes(actual.try_into().unwrap()), scratch.buffers["rotated"].ptr as u64);

            let mut inventory = Inventory::new(CoordinatorDevices::new(&[0])?, "aligned",
                Lifetime::TARGET, Category::Workspace, "projection");
            scratch.allocation_receipts(&mut inventory, "core")?;
            let backings: Vec<_> = inventory.receipts.iter().filter(|r| r.allocation.view.is_none()).collect();
            assert_eq!(backings.len(), 1);
            assert_eq!(backings[0].address, owner.raw_buffer().ptr as u64);
            assert_eq!(backings[0].allocation.bytes, layout.packed_aligned_64k_bytes()? as u64);
        }
        Ok(())
    }

    fn draft_head_capacities(input:usize,output:usize,compiled_rows:usize)->Result<()> {
        use cuteafd_ffi::dense_trellis::DenseTrellisGeometry;
        let geometry=|rows| DenseTrellisGeometry { input,output,bits:6,side:1,rows,
            input_dtype:TrellisDType::Bf16,output_dtype:TrellisDType::F32 };
        let target=geometry(64).workspace()?;
        for rows in [8,16,64] {
            ensure!(rows<=compiled_rows,"sealed package cannot serve draft head rows");
            let own=geometry(rows).workspace()?;
            let layout=ProjectionLayout::with_workspace(input,output,("mcg",6),rows,own)?;
            assert_eq!(layout.extents,ProjectionScratchLayout::new(input,output,rows)?.extents);
            if rows!=64 {
                assert!(ProjectionLayout::with_workspace(input,output,("mcg",6),rows,target).is_err());
                assert!(layout.bytes()?<ProjectionScratchLayout::new(input,output,64)?.bytes()?);
            }
        }
        Ok(())
    }

    #[test]
    fn draft_head_program_capacity_matches_its_private_scratch()->Result<()> {
        // Kimi sealed PROGRAMS.json: N163840/K7168, package capacity 4096.
        draft_head_capacities(7168,163840,4096)
    }

    #[test]
    #[ignore = "requires CUTEAFD_PROGRAM_MANIFEST pointing to the sealed Kimi package; CPU only"]
    fn sealed_draft_head_program_capacity_matches_its_private_scratch()->Result<()> {
        let manifest:serde_json::Value=serde_json::from_slice(&std::fs::read(
            std::env::var_os("CUTEAFD_PROGRAM_MANIFEST").context("sealed manifest path")?)?)?;
        let policies=manifest["families"]["dense_trellis_k6"]["row_policies"].as_array().context("row policies")?;
        for policy in policies.iter().filter(|p|p["shape"]=="lm_head") {
            let name=format!("dense_trellis_k6_{}",policy["native_program"].as_str().context("head program")?);
            let program=manifest["programs"].as_array().context("programs")?.iter()
                .find(|p|p["name"]==name).context("sealed head program missing")?;
            let input=policy["input_features"].as_u64().context("head input")? as usize;
            let output=policy["output_features"].as_u64().context("head output")? as usize;
            let capacity=program["capacity_rows"].as_u64().context("head capacity")? as usize;
            assert_eq!(program["scratch_bytes_at_capacity"]["partial"].as_u64(),
                Some((capacity*input.div_ceil(1024)*output*4) as u64));
            draft_head_capacities(input,output,capacity)?;
        }
        ensure!(policies.iter().any(|p|p["shape"]=="lm_head"),"sealed package has no head");
        Ok(())
    }

    #[test]
    fn narrowing_requires_distinct_full_typed_storage() {
        let source = Buffer { ptr: 0x1000usize as *mut c_void, bytes: 64, device_id: 0, flags: 0 };
        let destination = Buffer { ptr: 0x2000usize as *mut c_void, bytes: 32, ..source };
        validate_retained_partial(source, destination, 16).unwrap();
        for count in [0, 17, usize::MAX] { assert!(validate_retained_partial(source, destination, count).is_err()); }
        for bad in [Buffer { bytes: 31, ..destination }, Buffer { device_id: 1, ..destination },
            Buffer { ptr: 0x103eusize as *mut c_void, ..destination }, Buffer { flags: 1, ..destination }] {
            assert!(validate_retained_partial(source, bad, 16).is_err());
        }
    }

    #[test]
    fn retain_partial_live_validates_buffers_before_launch_live() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let narrow = library.f32_bf16_narrow()?;
        let live_word = 2u32;
        let live_ptr = &live_word as *const u32;
        let stream = std::ptr::null_mut();
        // 4 rows * 8 width = 32 elements -> F32 source = 128 B, BF16 destination = 64 B.
        let source = Buffer { ptr: 0x1000usize as *mut c_void, bytes: 128, device_id: 0, flags: 0 };
        let destination = Buffer { ptr: 0x2000usize as *mut c_void, bytes: 64, device_id: 0, flags: 0 };

        // Valid buffers pass pre-launch validation and reach `launch_live` (which fails closed
        // on the CPU test fixture because it does not export `cuteafd_load_narrow_f32_bf16_live`).
        let err = unsafe { retain_partial_live(&narrow, source, destination, 4, 8, live_ptr, stream) }.unwrap_err();
        assert!(err.to_string().contains("cuteafd_load_narrow_f32_bf16_live"), "{err:#}");

        // Checked multiplication overflow / zero rows / zero width rejected before `launch_live`.
        for (rows, width) in [(0, 8), (4, 0), (usize::MAX, 8)] {
            let err = unsafe { retain_partial_live(&narrow, source, destination, rows, width, live_ptr, stream) }.unwrap_err();
            assert!(
                !err.to_string().contains("cuteafd_load_narrow_f32_bf16_live"),
                "expected validation error for ({rows}, {width}), got: {err:#}"
            );
        }

        // Null or unaligned `live_rows` pointer rejected before `launch_live`.
        let err = unsafe {
            retain_partial_live(&narrow, source, destination, 4, 8, std::ptr::null(), stream)
        }.unwrap_err();
        assert!(err.to_string().contains("null live_rows"), "{err:#}");
        let err = unsafe {
            retain_partial_live(&narrow, source, destination, 4, 8, 1usize as *const u32, stream)
        }.unwrap_err();
        assert!(err.to_string().contains("unaligned live_rows"), "{err:#}");

        // Undersized source/destination, overlapping buffers, mismatched devices, bad alignment,
        // and nonzero flags are all rejected by `validate_retained_partial` before `launch_live`.
        let bad_cases = [
            ("undersized source", Buffer { bytes: 124, ..source }, destination, "extent/alignment"),
            ("undersized destination", source, Buffer { bytes: 62, ..destination }, "extent/alignment"),
            ("overlapping destination", source, Buffer { ptr: 0x1040usize as *mut c_void, ..destination }, "aliases accumulator"),
            ("overlapping source", Buffer { ptr: 0x2020usize as *mut c_void, ..source }, destination, "aliases accumulator"),
            ("mismatched device", source, Buffer { device_id: 1, ..destination }, "device mismatch"),
            ("unaligned source", Buffer { ptr: 0x1002usize as *mut c_void, ..source }, destination, "extent/alignment"),
            ("unaligned destination", source, Buffer { ptr: 0x2001usize as *mut c_void, ..destination }, "extent/alignment"),
            ("nonzero flags", source, Buffer { flags: 1, ..destination }, "extent/alignment"),
        ];
        for (label, bad_src, bad_dst, expected) in bad_cases {
            let err = unsafe {
                retain_partial_live(&narrow, bad_src, bad_dst, 4, 8, live_ptr, stream)
            }.unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(expected) && !msg.contains("cuteafd_load_narrow_f32_bf16_live"),
                "{label}: expected {expected:?} before launch_live, got: {msg}"
            );
        }
        Ok(())
    }
}

pub struct Projection<'a> {pub program:DenseTrellisDispatch<'a>}
impl<'a> Projection<'a> {
    pub fn load(programs:&'a Programs<'a>,shape:&str,book:&str,rows:usize,output:TrellisDType)->Result<Self> {
        let policy=DenseTrellisPolicy::from_package(programs,shape,book)?;
        Ok(Self{program:DenseTrellisDispatch::load(programs,policy,rows,output)?})
    }
    pub fn load_geometry(programs:&'a Programs<'a>,input:usize,output:usize,side:usize,book:&str,
        rows:usize,dtype:TrellisDType)->Result<Self> {
        Self::load_geometry_bits(programs,input,output,side,6,book,rows,dtype)
    }
    /// The width-generic form: Step-5 MTP stages store K4 beside a K6 target core.
    pub fn load_geometry_bits(programs:&'a Programs<'a>,input:usize,output:usize,side:usize,bits:usize,
        book:&str,rows:usize,dtype:TrellisDType)->Result<Self> {
        let policy=DenseTrellisPolicy::from_package_geometry_bits(programs,input,output,side,bits,book)?;
        Ok(Self{program:DenseTrellisDispatch::load(programs,policy,rows,dtype)?})
    }
    /// [`Self::load_geometry_bits`] for weights whose input rotates in `rotation`-wide blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn load_rotated(programs:&'a Programs<'a>,input:usize,output:usize,side:usize,bits:usize,
        book:&str,rotation:usize,rows:usize,dtype:TrellisDType)->Result<Self> {
        let policy=DenseTrellisPolicy::from_package_rotated(programs,input,output,side,bits,book,rotation)?;
        Ok(Self{program:DenseTrellisDispatch::load(programs,policy,rows,dtype)?})
    }
    /// Base-only form: loads only exact-row base programs without touching `*_live` twins.
    /// Call [`Self::bind_live`] during bucket admission when live decode graphs activate.
    pub fn load_geometry_bits_base_only(programs:&'a Programs<'a>,input:usize,output:usize,side:usize,bits:usize,
        book:&str,rows:usize,dtype:TrellisDType)->Result<Self> {
        let policy=DenseTrellisPolicy::from_package_geometry_bits(programs,input,output,side,bits,book)?;
        Ok(Self{program:DenseTrellisDispatch::load_base_only(programs,policy,rows,dtype)?})
    }
    /// Deferred bucket-admission binding of the required `*_live` twins on the current device.
    pub fn bind_live(&mut self,programs:&'a Programs<'a>,route:cuteafd_ffi::dense_trellis::TrellisRoute,
        buckets:&[usize],require_output_live:bool)->Vec<String> {
        self.program.bind_live(programs,route,buckets,require_output_live)
    }
    pub fn load_geometry_bits_static(programs:&'a Programs<'a>,input:usize,output:usize,
        side:usize,bits:usize,book:&str,rows:usize,dtype:TrellisDType)->Result<Self> {
        let policy=DenseTrellisPolicy::from_static_package_geometry_bits(programs,input,output,side,bits,book)?;
        Ok(Self{program:DenseTrellisDispatch::load_static(programs,policy,rows,dtype)?})
    }
    pub fn core(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        stream:*mut c_void)->Result<Buffer> {
        ensure!(rows>0 && rows<=scratch.rows,"K6 scratch live-row ceiling");
        let policy=self.program.policy();
        let side=match weights.side {cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>1,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>2};
        let book=weights.codebook.native_name(weights.bits);
        ensure!(weights.shape==[policy.output,policy.input] && side==policy.side && book==policy.codebook
            && weights.width()==policy.bits && weights.rotation==policy.rotation,
            "trellis projection and resident weight geometry/width/codebook differ");
        let b=scratch.buffers(input,weights);self.program.core(rows,b,stream)?;Ok(b.accumulator)
    }
    /// The F32 core written straight into a caller-owned plane (a K-split
    /// partial that the caller exchanges and reduces before one egress).
    pub fn core_into(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        accumulator:Buffer,stream:*mut c_void)->Result<()> {
        ensure!(rows>0 && rows<=scratch.rows,"trellis scratch live-row ceiling");
        let policy=self.program.policy();
        let side=match weights.side {cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>1,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>2};
        ensure!(weights.shape==[policy.output,policy.input] && side==policy.side
            && codebook(weights)==policy.codebook && weights.width()==policy.bits && weights.rotation==policy.rotation
            && accumulator.bytes>=rows*policy.output*4,"trellis F32 core destination geometry/width/codebook");
        let b=DenseTrellisBuffers{accumulator,..scratch.buffers(input,weights)};
        self.program.core(rows,b,stream)?;Ok(())
    }
    /// Whether this FITQ projection has its fused A8 prefill program bound.
    pub fn has_a8(&self)->bool { self.program.has_a8() }
    fn check_a8(&self,rows:usize,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>)->Result<()> {
        ensure!(rows>0 && rows<=scratch.rows,"trellis scratch live-row ceiling");
        let policy=self.program.policy();
        let side=match weights.side {cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>1,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>2};
        ensure!(weights.shape==[policy.output,policy.input] && side==policy.side
            && codebook(weights)==policy.codebook && weights.width()==policy.bits && weights.rotation==policy.rotation,
            "trellis projection and resident weight geometry/width/codebook differ");
        ensure!(scratch.buffers.contains_key("a8"),"FITQ A8 prefill scratch not admitted in this slot");
        Ok(())
    }
    /// Prefill-only FITQ A8 form of [`Self::core`]: the same F32 accumulator (K-split
    /// callers reduce it before egress) from the rows rotated, quantized to INT8 and multiplied with IMMA.
    pub fn core_a8(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        stream:*mut c_void)->Result<Buffer> {
        self.check_a8(rows,weights,scratch)?;
        let b=scratch.buffers(input,weights);self.program.core_a8(rows,b,false,stream)?;Ok(b.accumulator)
    }
    /// Prefill-only FITQ A8 form of [`Self::local`] (side 1): A8 core then the exact egress. `reuse`: the preceding A8
    /// launch on this scratch quantized the same `input` rows ([`input_classes`]), so this one reads them.
    #[allow(clippy::too_many_arguments)]
    pub fn local_a8(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        reuse:bool,output:Buffer,stream:*mut c_void)->Result<()> {
        self.check_a8(rows,weights,scratch)?;
        ensure!(self.program.policy().side!=2,"K-split output requires F32 peer reduction before egress");
        self.program.local_a8(rows,scratch.buffers(input,weights),reuse,output,stream)?;Ok(())
    }
    /// Whether a chain launch can also store the routed experts' mix ([`InputStep::RotateAndMix`]).
    pub fn has_input_mix(&self)->bool { self.program.has_input_mix() }
    /// Whether [`Self::local_from`] at `rows` and `dispatch` has an input step of its own, which
    /// leaves the rotated rows in the scratch for [`InputStep::Reuse`]. `live`: for a launch with a
    /// step header.
    pub fn local_rotates_first(&self,rows:usize,live:bool,dispatch:DispatchStep)->bool {
        self.program.local_rotates_first(rows,live,dispatch)
    }
    /// Whether an input step at `rows` and `dispatch` can also store the routed experts' mix ([`InputStep::RotateAndMix`]).
    pub fn local_can_mix(&self,rows:usize,live:bool,dispatch:DispatchStep)->bool {
        self.program.local_can_mix(rows,live,dispatch)
    }
    pub fn local(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        output:Buffer,stream:*mut c_void)->Result<()> {
        self.local_from(rows,input,weights,scratch,InputStep::Rotate,DispatchStep::Decode,output,None,stream)
    }
    /// Prefill-phase form of [`Self::local`]: keeps `<=128`-row prefill tails on the prefill/unfused
    /// chain instead of colliding with fused decode.
    pub fn local_prefill(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        output:Buffer,stream:*mut c_void)->Result<()> {
        self.local_from(rows,input,weights,scratch,InputStep::Rotate,DispatchStep::Prefill,output,None,stream)
    }
    /// [`Self::local_live`] with its input step and decode-vs-prefill phase chosen explicitly by the
    /// caller. For [`InputStep::Reuse`], the preceding launch on this scratch rotated the same `input`
    /// with the same signs, width and program, and nothing has written the scratch since.
    #[allow(clippy::too_many_arguments)]
    pub fn local_from(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        step:InputStep,dispatch:DispatchStep,output:Buffer,
        step_header:Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,stream:*mut c_void)->Result<()> {
        ensure!(rows>0 && rows<=scratch.rows,"K6 scratch live-row ceiling");
        let policy=self.program.policy();
        let side=match weights.side {cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>1,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>2};
        ensure!(policy.side!=2,"K-split output requires F32 peer reduction before egress");
        ensure!(weights.shape==[policy.output,policy.input] && side==policy.side
            && codebook(weights)==policy.codebook && weights.width()==policy.bits && weights.rotation==policy.rotation,
            "trellis projection and resident weight geometry/width/codebook differ");
        let b=scratch.buffers(input,weights);
        self.program.local_from(rows,b,step,dispatch,output,step_header,stream)?;Ok(())
    }
    /// [`Self::core_into_live`] into the scratch accumulator, which it returns.
    pub fn core_live(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        step_header:Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,stream:*mut c_void)->Result<Buffer> {
        let accumulator=scratch.buffers(input,weights).accumulator;
        self.core_into_live(rows,input,weights,scratch,accumulator,step_header,stream)?;
        Ok(accumulator)
    }
    /// Zero-waste [`Self::core_into`]: the F32 core written straight into a caller-owned plane at
    /// bucket `rows`, bounded by `step_header` (fused K8 live, else 1-stripe `<=64` or 2-stripe
    /// `65..=128` non-fused live chain). `None` is [`Self::core_into`]; `Some(header)` fails closed
    /// if no live route covers `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn core_into_live(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        accumulator:Buffer,step_header:Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,stream:*mut c_void)->Result<()> {
        ensure!(rows>0 && rows<=scratch.rows,"trellis scratch live-row ceiling");
        let policy=self.program.policy();
        let side=match weights.side {cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>1,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>2};
        ensure!(weights.shape==[policy.output,policy.input] && side==policy.side
            && codebook(weights)==policy.codebook && weights.width()==policy.bits && weights.rotation==policy.rotation
            && accumulator.bytes>=rows*policy.output*4,"trellis F32 core destination geometry/width/codebook");
        let b=DenseTrellisBuffers{accumulator,..scratch.buffers(input,weights)};
        self.program.core_live(rows,b,step_header,stream)?;Ok(())
    }
    /// `*_live` programs a bucketed graph launching this projection's `route` at up to `rows`
    /// lacks (empty when the fused K8 or non-fused live chain covers it).
    #[allow(dead_code)] // Probed by the family bucket rollouts (#300 W1/W2).
    pub fn missing_live(&self,route:cuteafd_ffi::dense_trellis::TrellisRoute,rows:usize)->Vec<String> {
        self.program.missing_live(route,rows)
    }
    pub fn local_live(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        output:Buffer,step_header:Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,stream:*mut c_void)->Result<()> {
        self.local_from(rows,input,weights,scratch,InputStep::Rotate,DispatchStep::Decode,output,step_header,stream)
    }
    /// Rank-local core + `H128/svh` egress for an input-split projection whose
    /// caller sums each rank's BF16 partial through a later FFN exchange.
    /// Keeps the pre-egress accumulator in F32 without a pre-H128 BF16 narrow.
    pub fn local_partial(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        output:Buffer,stream:*mut c_void)->Result<()> {
        let core=self.core(rows,input,weights,scratch,stream)?;
        self.program.output(rows,core,weights.svh.buffer,output,stream)?;Ok(())
    }
    /// Zero-waste [`Self::local_partial`]: [`Self::core_live`] then the live H128/svh egress
    /// ([`DenseTrellisDispatch::output_live`]); `rows` is the bucket, `step_header` the bound.
    /// Delegates egress preflight (configured output dtype, live output twin presence & row
    /// capacity, operand non-aliasing, device match, and 16-byte `step_header` non-overlap)
    /// to [`DenseTrellisDispatch::preflight_output_live`] BEFORE launching any core stripe.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // Bound by the family bucket rollouts (#300 W1/W2).
    pub fn local_partial_live(&self,rows:usize,input:Buffer,weights:&CoreWeights<'_>,scratch:&ProjectionScratch<'_>,
        output:Buffer,step_header:Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,stream:*mut c_void)->Result<()> {
        let accumulator = scratch.buffers(input, weights).accumulator;
        self.program.preflight_output_live(rows, accumulator, weights.svh.buffer, output, step_header)?;
        let core=self.core_live(rows,input,weights,scratch,step_header,stream)?;
        self.program.output_live(rows,core,weights.svh.buffer,output,step_header,stream)?;Ok(())
    }
    /// Whether any live route of this projection is bound; admission uses [`Self::live_covers`].
    #[allow(dead_code)] // Probed by the family bucket rollouts (#300 W1/W2).
    pub fn has_live(&self)->bool { self.program.has_live() }
    /// Exact coverage probe ([`DenseTrellisDispatch::live_covers`]).
    #[allow(dead_code)] // Probed by the family bucket rollouts (#300 W1/W2).
    pub fn live_covers(&self,route:cuteafd_ffi::dense_trellis::TrellisRoute,rows:usize)->bool {
        self.program.live_covers(route,rows)
    }
    pub fn reduced_f32(&self,add:&cuteafd_ffi::F32Add<'_>,rows:usize,rank0:Buffer,rank1:Buffer,reduced:Buffer,
        weights:&CoreWeights<'_>,output:Buffer,stream:*mut c_void)->Result<()> {
        self.program.reduce_f32_output(add,rows,rank0,rank1,reduced,weights.svh.buffer,output,stream)?;Ok(())
    }
    pub fn reduced(&self,add:&Bf16F32Add<'_>,rows:usize,rank0:Buffer,rank1:Buffer,reduced:Buffer,
        weights:&CoreWeights<'_>,output:Buffer,stream:*mut c_void)->Result<()> {
        self.program.reduce_output(add,rows,rank0,rank1,reduced,weights.svh.buffer,output,stream)?;Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn reduced_live(&self,add:&Bf16F32Add<'_>,rows:usize,rank0:Buffer,rank1:Buffer,reduced:Buffer,
        weights:&CoreWeights<'_>,output:Buffer,step_header:Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,
        stream:*mut c_void)->Result<()> {
        self.program.reduce_output_live(add,rows,rank0,rank1,reduced,weights.svh.buffer,output,step_header,stream)?;Ok(())
    }
}


/// The input step of each resident matrix as a class: equal stored signs, rotation width and input program (the `&str`),
/// keyed by the sign vector's device address. Matrices of one class rotate the same rows to the same bytes. The signs are
/// compared as stored, never assumed equal. Call on the weights' device, after their upload.
pub fn input_classes<'w, 'a: 'w>(library: &cuteafd_ffi::NativeLibrary,
    matrices: impl IntoIterator<Item = (&'w CoreWeights<'a>, &'w str)>) -> Result<BTreeMap<usize, usize>> {
    library.cuda_device_synchronize()?;
    let (mut classes, mut of) = (BTreeMap::new(), BTreeMap::new());
    for (weights, program) in matrices {
        let mut signs = vec![0u8; weights.suh.buffer.bytes];
        library.copy_d2h_quiescent(&mut signs, weights.suh.buffer)?;
        let next = classes.len();
        of.insert(weights.suh.buffer.ptr as usize, *classes.entry((signs, weights.rotation, program)).or_insert(next));
    }
    Ok(of)
}

enum CoreHeadBackend<'a> {
    Legacy {
        projection: Projection<'a>,
        scratch: ProjectionScratch<'a>,
    },
    Mul1Fused {
        program: mul1::Mul1FusedDecode<'a>,
        scratch: mul1::Mul1DecodeScratch<'a>,
    },
}

/// Target and drafter use independent scratch even though they share the head weights.
pub struct CoreHead<'a> {
    backend: CoreHeadBackend<'a>,
    device: Device<'a>,
    stream: *mut c_void,
    rows: usize,
}
impl<'a> CoreHead<'a> {
    pub fn allocation_scratch(&self) -> Option<&ProjectionScratch<'a>> {
        match &self.backend {
            CoreHeadBackend::Legacy { scratch, .. } => Some(scratch),
            CoreHeadBackend::Mul1Fused { .. } => None,
        }
    }

    pub fn mul1_scratch(&self) -> Option<&mul1::Mul1DecodeScratch<'a>> {
        match &self.backend {
            CoreHeadBackend::Mul1Fused { scratch, .. } => Some(scratch),
            CoreHeadBackend::Legacy { .. } => None,
        }
    }

    pub fn new(programs: &'a Programs<'a>, weights: &CoreWeights<'a>, rows: usize,
        device: Device<'a>, stream: *mut c_void,
        admitted: &cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout, tag: Tag) -> Result<Self> {
        ensure!(weights.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output,
            "GLM K6 head must be whole on rank 0");
        if admitted.is_mul1_fused() {
            ensure!(
                weights.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1
                    && weights.rotation == 128,
                "fused MUL1 head admission requires MUL1 codebook with rotation 128"
            );
            let matrix = cuteafd_loader_placement::formats::mul1_routes::Mul1DenseMatrix {
                k: weights.shape[1],
                n: weights.shape[0],
                bits: weights.width(),
                side: 1,
                output: cuteafd_ffi::mul1_dense::Mul1Output::F32,
            };
            let expected = matrix.fused_decode_head_layout(rows)?;
            ensure!(
                admitted.rows == expected.rows && admitted.extents == expected.extents,
                "fused MUL1 head scratch differs from admission"
            );
            let program = device.run(|| mul1::Mul1FusedDecode::load(programs, matrix))?;
            let scratch = mul1::Mul1DecodeScratch::allocate(device, matrix, rows, tag)?;
            return Ok(Self {
                backend: CoreHeadBackend::Mul1Fused { program, scratch },
                device,
                stream,
                rows,
            });
        }
        let projection = device.run(|| {
            let policy = DenseTrellisPolicy::from_package_rotated(programs, weights.shape[1], weights.shape[0], 1,
                weights.width(), codebook(weights), weights.rotation)?;
            Ok(Projection { program: DenseTrellisDispatch::load_base_only(programs, policy, rows, TrellisDType::F32)? })
        })?;
        let layout = ProjectionLayout::new(&projection.program, rows)?;
        ensure!(admitted.rows == layout.rows && admitted.extents == layout.extents,
            "GLM K6 head scratch differs from admission");
        let scratch = layout.allocate(device, tag)?;
        Ok(Self { backend: CoreHeadBackend::Legacy { projection, scratch }, device, stream, rows })
    }

    pub fn launch(&self, weights: &CoreWeights<'_>, input: Buffer, output: Buffer,
        rows: usize, stream: *mut c_void) -> Result<()> {
        head_launch(self.rows, self.stream, rows, stream, || {
            self.device.run(|| match &self.backend {
                CoreHeadBackend::Legacy { projection, scratch } => {
                    projection.local(rows, input, weights, scratch, output, stream)
                }
                CoreHeadBackend::Mul1Fused { program, scratch } => {
                    program.launch(rows, input, weights, scratch, output, stream)
                }
            })
        })
    }

    pub fn target<'s>(&'s self, weights: &'s CoreWeights<'_>) -> crate::shared::speculation::dflash::TargetHead<'s> {
        crate::shared::speculation::dflash::TargetHead::Launch(Box::new(move |input, logits, rows, stream| {
            let buffer = |ptr, bytes| Buffer { ptr, bytes, device_id: self.device.id, flags: 0 };
            self.launch(weights, buffer(input.cast_mut(), rows * weights.shape[1] * 2),
                buffer(logits.cast(), rows * weights.shape[0] * 4), rows, stream)
        }))
    }
}

/// Target decode/prefill may enqueue before either finishes, but CUDA FIFO
/// serializes their shared scratch only on this one bound stream.
pub fn head_launch<T>(capacity: usize, bound: *mut c_void, rows: usize, stream: *mut c_void,
    enqueue: impl FnOnce() -> Result<T>) -> Result<T> {
    ensure!((1..=capacity).contains(&rows) && stream == bound,
        "GLM K6 head rows/stream differ from admitted scratch");
    enqueue()
}


pub fn codebook(weights: &CoreWeights<'_>) -> &'static str {
    weights.codebook.native_name(weights.bits)
}

#[cfg(test)]
mod upload_tests {
    use super::*;
    #[test]
    fn k4_and_k6_uploads_preserve_each_named_plane() -> Result<()> {
        use crate::shared::memory::{weight_arena::DeviceWeightArena, receipts::Inventory};
        use cuteafd_loader_io::{formats::dense_trellis::NativeTrellisShard, formats::exl3_storage::Exl3Codebook};
        use cuteafd_loader_placement::{serving_capacity::WeightArenaLayout, placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Phase};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library,1,1<<30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library,id:1 };
        // A FITQ payload plane also carries its 256 F16 row scales after the tiles.
        for (bits, codebook) in [4,6,8].into_iter().flat_map(|bits| [(bits, Exl3Codebook::Mcg), (if bits == 6 { 1046 } else { bits }, Exl3Codebook::Fitq)]) {
            let payload_bytes = trellis_bytes(256, 128, bits) + codebook.row_scale_bytes(256);
            let layout = CoreWeightLayout { rotation: 128, stem: format!("model.k{bits}"), side: TrellisSide::Output,
                rank:0,ranks:1,shape:[256,128],bytes:payload_bytes+2*(256+128),bits,codebook };
            let requests = layout.shared_layout().arena_tensors(&layout.stem)?;
            let loaded = || LoadedDenseTrellis { codebook: layout.codebook, shard: NativeTrellisShard {
                shape:layout.shape,side:layout.side,payload:(0..payload_bytes).map(|i| (i as u8).wrapping_mul(37)).collect(),
                suh:(0..256).map(|i| (i as u8).wrapping_add(7)).collect(),
                svh:(0..512).map(|i| (i as u8).wrapping_mul(17)).collect() } };
            let baseline = layout.upload(device,loaded())?;
            let arena = DeviceWeightArena::new(device,WeightArenaLayout::new(format!("test/k{bits}"),requests.clone())?, crate::shared::memory::TEST_ARENA)?;
            let mut requested = Vec::new();
            let actual = layout.upload_with(device,loaded(),|name,bytes| {
                requested.push((name.to_owned(),bytes)); arena.view(name,bytes)
            })?;
            assert_eq!(requested,requests);
            drop(arena);
            let mut inventory = Inventory::new(CoordinatorDevices::new(&[1])?,"core",
                Lifetime { first:Phase::Load,last:Phase::Growth },Category::Weights,"core");
            for (name,a,b) in [("trellis",&actual.payload,&baseline.payload),("suh",&actual.suh,&baseline.suh),
                ("svh",&actual.svh,&baseline.svh)] {
                a.inventory(&mut inventory,name)?;
                let mut got=vec![0;a.buffer.bytes]; let mut expected=vec![0;b.buffer.bytes];
                device.run(|| { library.copy_d2h_quiescent(&mut got,a.buffer)?; library.copy_d2h_quiescent(&mut expected,b.buffer) })?;
                assert_eq!(got,expected,"K{bits} {name}");
            }
            assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_none()).count(),1);
            assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_some()).count(),3);
        }
        Ok(())
    }

    /// Matrices share a class only with equal stored signs, rotation width and input program.
    #[test]
    fn input_classes_compare_the_stored_signs() -> Result<()> {
        use cuteafd_loader_io::formats::{dense_trellis::NativeTrellisShard, exl3_storage::Exl3Codebook};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 1 };
        // Signs of 256 inputs: all plus, and one that differs in its last sign alone.
        let plus = 0x3c00u16.to_le_bytes().repeat(256);
        let mut last = plus.clone(); last[511] |= 0x80;
        let upload = |rotation, signs: &[u8]| {
            let payload_bytes = 256 * 128 * 6 / 8 + Exl3Codebook::Fitq.row_scale_bytes(128);
            CoreWeightLayout { rotation, stem: "model.gate".into(), side: TrellisSide::Output, rank: 0, ranks: 1, shape: [128, 256],
                bytes: payload_bytes + 2 * (256 + 128), bits: 1046, codebook: Exl3Codebook::Fitq }
                .upload(device, LoadedDenseTrellis { codebook: Exl3Codebook::Fitq, shard: NativeTrellisShard { shape: [128, 256],
                    side: TrellisSide::Output, payload: vec![0; payload_bytes], suh: signs.to_vec(), svh: 0x3c00u16.to_le_bytes().repeat(128) } })
        };
        let weights = [upload(256, &plus)?, upload(256, &plus)?, upload(256, &last)?, upload(128, &plus)?, upload(256, &plus)?];
        let programs = ["wide", "wide", "wide", "wide", "other"];
        let classes = device.run(|| input_classes(&library, weights.iter().zip(programs)))?;
        let of = |i: usize| classes[&(weights[i].suh.buffer.ptr as usize)];
        assert_eq!(classes.len(), 5);
        assert_eq!(of(0), of(1));
        assert_eq!(std::collections::BTreeSet::from([of(0), of(2), of(3), of(4)]).len(), 4, "{classes:?}");
        Ok(())
    }

    /// Compare recorded loads to the host loader, whole and split, by mount and as pushed records, for signs in
    /// rows of 128 and of each matrix's wide input rotation.
    #[test]
    fn recorded_fitq_loads_are_the_same_bytes_for_narrow_and_wide_signs() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6};
        use cuteafd_loader_placement::{formats::trellis_core::{CoreProjection, CoreSplit}, plan::{testing, Checkpoint}};
        use crate::shared::experts::rtx::dense::DenseLoad;
        use std::os::unix::fs::FileExt;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for device in 0..2 { fixture.configure_memory(&library, device, 256 << 20)?; }
        // (stem, outputs, inputs, split, input rotation in format 2): Qwen4's and GLM Flash's kinds of matrix.
        let matrices = [("a.qkv", 1024, 2048, CoreSplit::Output, 2048), ("a.o", 2048, 512, CoreSplit::Input, 128),
            ("a.q_b", 512, 1536, CoreSplit::Output, 512), ("a.gate", 256, 4096, CoreSplit::Output, 4096),
            ("lm_head", 1920, 2048, CoreSplit::Whole, 2048)];
        for bits in [4, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6, 8] {
            let write = |shape: &dyn Fn(&str, &str, usize, usize) -> Vec<usize>| -> Result<(tempfile::TempDir, Checkpoint)> {
                let dir = tempfile::tempdir()?;
                let mut tensors = Vec::new();
                for (stem, n, k, _, rotation) in matrices {
                    for mut tensor in testing::exl3_codebook(stem, n, k, bits, "fitq") {
                        let suffix = tensor.0.rsplit_once('.').unwrap().1.to_owned();
                        if suffix == "suh" { tensor.2 = shape(stem, "suh", k, rotation); }
                        if suffix == "svh" { tensor.2 = shape(stem, "svh", n, 128); }
                        tensors.push(tensor);
                    }
                }
                testing::write_snapshot(dir.path(), &serde_json::json!({}), &tensors, None);
                let checkpoint = Checkpoint::open(dir.path())?;
                let file = std::fs::OpenOptions::new().write(true).open(dir.path().join("model-00001-of-00001.safetensors"))?;
                for tensor in &checkpoint.tensors {
                    let (name, seed) = (&tensor.meta.name, tensor.meta.name.bytes().map(u64::from).sum::<u64>());
                    let halves = |value: &dyn Fn(u64) -> u16| (0..tensor.meta.byte_length / 2).flat_map(|i| value(i + seed).to_le_bytes())
                        .collect::<Vec<_>>();
                    let bytes = if name.ends_with(".fitq") { Exl3Codebook::Fitq.marker_value(bits).to_le_bytes().to_vec() }
                        else if name.ends_with(".fitq_srow") { halves(&|i| 0x3c00 + (i % 911) as u16) }
                        // Signs that repeat in no block width, so a misplaced row shows.
                        else if name.ends_with("uh") || name.ends_with("vh") { halves(&|i| 0x3c00 | (u16::from(i * i % 8191 % 3 == 0) << 15)) }
                        else { (0..tensor.meta.byte_length).map(|i| ((i + seed).wrapping_mul(17) % 251) as u8).collect() };
                    file.write_all_at(&bytes, tensor.meta.byte_offset)?;
                }
                Ok((dir, checkpoint))
            };
            let layout = |stem: &str, side, rank, ranks, rotation| -> Result<CoreWeightLayout> {
                let (_, n, k, split, _) = *matrices.iter().find(|m| m.0 == stem).unwrap();
                CoreWeightLayout::new(&CoreProjection { rotation, stem: stem.into(), bits, codebook: Exl3Codebook::Fitq,
                    shape: [n, k], stored_outputs: n, split, source_bytes: 0 }, side, rank, ranks)
            };
            let (_narrow_dir, narrow) = write(&|_, _, features, _| vec![features / 128, 128])?;
            let (_rows_dir, rows) = write(&|_, _, features, width| vec![features / width, width])?;
            for (stem, _, _, split, rotation) in matrices {
                for (rank, ranks) in if split == CoreSplit::Whole { vec![(0, 1)] } else { vec![(0, 1), (0, 2), (1, 2)] } {
                    let side = if split == CoreSplit::Input && ranks == 2 { TrellisSide::Input } else { TrellisSide::Output };
                    let device = Device { library: &library, id: rank as i32 };
                    let mut landed = Vec::new();
                    for (checkpoint, rotation) in [(&narrow, 128), (&rows, rotation)] {
                        let label = format!("{stem} K{bits} rank {rank}/{ranks} rotation {rotation}");
                        let layout = layout(stem, side, rank, ranks, rotation)?;
                        let host = layout.read(|name| crate::shared::checkpoint_read::read_tensor(checkpoint, name))?.shard;
                        let weights = layout.load_recorded(device, checkpoint, &DenseLoad::mount(&library), std::ptr::null_mut())
                            .with_context(|| label.clone())?;
                        assert_eq!(weights.rotation, rotation, "{label}");
                        let got = [&weights.payload, &weights.suh, &weights.svh].map(|owner| {
                            let mut bytes = vec![0; owner.buffer.bytes];
                            device.run(|| library.copy_d2h_quiescent(&mut bytes, owner.buffer)).unwrap(); bytes
                        });
                        assert_eq!(got[1], host.suh, "{label}: input signs");
                        assert_eq!(got[2], host.svh, "{label}: output signs");
                        assert!(got[0] == host.payload, "{label}: payload");
                        // The pushed form carries the same source windows.
                        let push = DenseLoad::push(&library);
                        let pushed = layout.load_recorded(device, checkpoint, &push, std::ptr::null_mut())?;
                        let (operands, _) = push.sink.as_ref().unwrap().take();
                        for (owner, expected) in [(&pushed.suh, &host.suh), (&pushed.svh, &host.svh)] {
                            let operand = operands.iter().find(|o| o.buffer.ptr == owner.buffer.ptr).context("pushed signs")?;
                            let mut bytes = vec![0; operand.bytes];
                            for (rect, at) in &operand.lands { rect.read(&mut bytes[*at..*at + rect.bytes()])?; }
                            assert_eq!(&bytes, expected, "{label}: pushed signs");
                        }
                        landed.push(got);
                    }
                    assert!(landed[0] == landed[1], "{stem} K{bits} rank {rank}/{ranks}: widths differ");
                }
            }
            // Sign records whose shape is not the matrix's: refused by the matrix's name, whichever vector it is.
            for (bad, shape) in [("svh", vec![1024 / 256, 256]), ("svh", vec![128, 1024 / 128]), ("svh", vec![7, 128]),
                ("suh", vec![2048 / 512, 512]), ("suh", vec![3, 2048]), ("suh", vec![1, 2, 1024])] {
                let (_dir, checkpoint) = write(&|stem, suffix, features, width|
                    if stem == "a.qkv" && suffix == bad { shape.clone() } else { vec![features / width, width] })?;
                let error = layout("a.qkv", TrellisSide::Output, 0, 1, 2048)?
                    .load_recorded(Device { library: &library, id: 0 }, &checkpoint, &DenseLoad::mount(&library), std::ptr::null_mut())
                    .err().with_context(|| format!("{bad} {shape:?} loaded"))?;
                assert!(format!("{error:#}").contains("a.qkv"), "{bad} {shape:?}: {error:#}");
            }
        }
        Ok(())
    }

    #[test]
    fn fused_k8_routes_decode_rows_to_single_launch_and_prefill_to_three() -> Result<()> {
        use cuteafd_ffi::{dense_trellis::fused_scratch_bytes, native_library_lifetime_fixture::Fixture};
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
        use serde_json::json;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let (k, n, cap) = (128usize, 256usize, 129usize);
        let mk_entries = |side: usize, out_dtype: &str, with_fused: bool| -> (serde_json::Value, Vec<serde_json::Value>, Vec<u8>) {
            let fused_odt = if side == 2 { "raw_f32" } else { out_dtype };
            let fused_ptrs: Vec<&str> = if side == 2 {
                vec!["x", "payload", "suh", "scratch", "output"]
            } else {
                vec!["x", "payload", "suh", "svh", "scratch", "output"]
            };
            let mut entries = vec![
                json!({"name":"dense_trellis_k6_in","capacity_rows":4096,
                    "pointers":[{"name":"input"},{"name":"suh"},{"name":"rotated"},{"name":"input_block_scales"}],
                    "scalars":[{"type":"int32"},{"type":"int32"}],"scratch_bytes_at_capacity":{},
                    "geometry":{"features":k,"input_dtype":"bf16","output_dtype":"bf16","max_rows":4096}}),
                json!({"name":"dense_trellis_k6_core","capacity_rows":4096,
                    "pointers":[{"name":"rotated_inputs"},{"name":"payload"},{"name":"input_block_scales"},{"name":"partial"},{"name":"output"}],
                    "scalars":[{"type":"int32"},{"type":"int32"},{"type":"int32"}],
                    "scratch_bytes_at_capacity":{"partial":4096 * k.div_ceil(1024) * n * 4},
                    "geometry":{"abi_version":1,"input_features":k,"output_features":n,"bits":8,"codebook":"mul1",
                        "sharded_side":side,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
                        "splits":k.div_ceil(1024),"input_dtype":"bf16","ctas_per_sm":4}}),
                json!({"name":"dense_trellis_k6_out","capacity_rows":4096,
                    "pointers":[{"name":"input"},{"name":"svh"},{"name":"output"}],
                    "scalars":[{"type":"int32"},{"type":"int32"}],"scratch_bytes_at_capacity":{},
                    "geometry":{"features":n,"output_dtype":out_dtype,"max_rows":4096}}),
            ];
            let mut tags = vec![b'I', b'C', b'O'];
            let mut policy = json!({"shape":"fixture","input_features":k,"output_features":n,"sharded_side":side,
                "bits":8,"codebook":"mul1","native_input":"in","native_program":"core","output_program":"out"});
            if with_fused {
                policy["fused_program"] = json!("fused");
                entries.push(json!({"name":"dense_trellis_k6_fused","capacity_rows":cap,
                    "pointers":fused_ptrs.iter().map(|p| json!({"name":p})).collect::<Vec<_>>(),
                    "scalars":[{"type":"int32"},{"type":"int32"}],
                    "scratch_bytes_at_capacity":{"scratch":fused_scratch_bytes(cap, k, n).unwrap()},
                    "geometry":{"abi_version":1,"fused_transform":true,"input_features":k,"output_features":n,
                        "bits":8,"codebook":"mul1","sharded_side":side,"max_rows":cap,"split_k_blocks":8,
                        "splits":k.div_ceil(1024),"input_dtype":"bf16","output_dtype":fused_odt,"ctas_per_sm":4,
                        "exact_row_cap":cap,"decode_route_thresholds":[]}}));
                tags.push(b'F');
            }
            let manifest = json!({"families":{"dense_trellis_k6":{"abi_version":1,"row_policies":[policy]}},"programs":entries});
            (manifest, entries, tags)
        };
        let device = Device { library: &library, id: 0 };
        let live = 160usize;
        let input = Allocation::new(device, live * k * 2, crate::shared::memory::TEST)?;
        device.run(|| library.copy_h2d(input.buffer, &7u32.to_ne_bytes()))?;
        let out_bf16 = Allocation::new(device, live * n * 2, crate::shared::memory::TEST)?;
        let out_f32 = Allocation::new(device, live * n * 4, crate::shared::memory::TEST)?;
        for (side, out_dtype, with_fused) in [(1, "bf16", true), (1, "f32", true), (2, "bf16", true), (1, "f32", false)] {
            let (manifest, entries, tags) = mk_entries(side, out_dtype, with_fused);
            fixture.register_programs(&library, &entries)?;
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let programs = library.programs()?.with_manifest(&path)?;
            let dtype = if out_dtype == "f32" { TrellisDType::F32 } else { TrellisDType::Bf16 };
            let projection = Projection::load_geometry_bits(&programs, k, n, side, 8, "mul1", live, dtype)?;
            assert_eq!(projection.program.has_fused(), with_fused);
            let mut scratch = ProjectionLayout::new(&projection.program, live)?.allocate_packed(device, crate::shared::memory::TEST)?;
            device.run(|| library.copy_h2d(scratch.buffers["accumulator"], &7u32.to_ne_bytes()))?;
            let table_word = (scratch.buffers["rotated"].ptr as usize as u32).max(1);
            for (idx, &tag) in tags.iter().enumerate() {
                let ready = if tag == b'C' { table_word } else { 7 };
                fixture.register_reply(&library, idx as u32, ready, tag)?;
            }
            for buf in scratch.buffers.values_mut() { buf.flags = 0; }
            let mut weights = CoreWeights {
                rotation: 128,
                payload: Allocation::new(device, k * n, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k],
                side: if side == 2 { TrellisSide::Input } else { TrellisSide::Output },
                bits: 8,
                codebook: Exl3Codebook::Mul1,
            };
            let saved_flags = (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags);
            weights.payload.buffer.flags = 0;
            weights.suh.buffer.flags = 0;
            weights.svh.buffer.flags = 0;
            let clear = |b: Buffer| Buffer { flags: 0, ..b };
            for (rows, expect) in [
                (1usize, if !with_fused { "ICO" } else { "F" }),
                (64, if !with_fused { "ICO" } else { "F" }),
                (129, if !with_fused { "ICO" } else { "F" }),
                (130, if side == 2 { "IC" } else { "ICO" }),
            ] {
                let before = fixture.events()?.len();
                if side == 2 {
                    projection.core_into(rows, clear(input.buffer), &weights, &scratch, clear(out_f32.buffer), std::ptr::null_mut())?;
                } else {
                    let dst = if dtype == TrellisDType::F32 { out_f32.buffer } else { out_bf16.buffer };
                    projection.local(rows, clear(input.buffer), &weights, &scratch, clear(dst), std::ptr::null_mut())?;
                }
                let got: String = fixture.events()?[before..].chars().filter(|c| matches!(c, 'I'|'C'|'O'|'F')).collect();
                assert_eq!(got, expect, "side={side} out={out_dtype} fused={with_fused} rows={rows}");
                // Rows rotated by an equal input step: the chain without `I`; refused wherever the chain does not run.
                let chain = side == 1 && expect == "ICO";
                assert_eq!(projection.local_rotates_first(rows, false, DispatchStep::Decode), chain,
                    "side={side} fused={with_fused} rows={rows}");
                if side == 1 {
                    let before = fixture.events()?.len();
                    let dst = if dtype == TrellisDType::F32 { out_f32.buffer } else { out_bf16.buffer };
                    let shared = projection.local_from(rows, clear(input.buffer), &weights, &scratch,
                        InputStep::Reuse, DispatchStep::Decode, clear(dst), None, std::ptr::null_mut());
                    let got: String = fixture.events()?[before..].chars().filter(|c| matches!(c, 'I'|'C'|'O'|'F')).collect();
                    assert_eq!((shared.is_ok(), got.as_str()), (chain, if chain { "CO" } else { "" }),
                        "decode reuse fused={with_fused} rows={rows}");

                    // Prefill tails (including <=128 rows) must NEVER dispatch fused decode (#912 / #3279 [I-9]):
                    // local_rotates_first is always true and local_from(..., Prefill) always runs the 3-program chain.
                    assert!(projection.local_rotates_first(rows, false, DispatchStep::Prefill),
                        "prefill always rotates first: fused={with_fused} rows={rows}");
                    let before = fixture.events()?.len();
                    projection.local_from(rows, clear(input.buffer), &weights, &scratch,
                        InputStep::Rotate, DispatchStep::Prefill, clear(dst), None, std::ptr::null_mut())?;
                    let got_prefill: String = fixture.events()?[before..].chars().filter(|c| matches!(c, 'I'|'C'|'O'|'F')).collect();
                    assert_eq!(got_prefill, "ICO", "prefill must skip fused decode: fused={with_fused} rows={rows}");

                    let before = fixture.events()?.len();
                    projection.local_from(rows, clear(input.buffer), &weights, &scratch,
                        InputStep::Reuse, DispatchStep::Prefill, clear(dst), None, std::ptr::null_mut())?;
                    let got_prefill_reuse: String = fixture.events()?[before..].chars().filter(|c| matches!(c, 'I'|'C'|'O'|'F')).collect();
                    assert_eq!(got_prefill_reuse, "CO", "prefill reuse must run CO: fused={with_fused} rows={rows}");
                }
            }
            if side == 1 {
                // Passing a decode step_header with DispatchStep::Prefill must fail closed without launching anything.
                let header_alloc = Allocation::new(device, 16, crate::shared::memory::TEST)?;
                let header = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(clear(header_alloc.buffer))?;
                let dst = if dtype == TrellisDType::F32 { out_f32.buffer } else { out_bf16.buffer };
                let before = fixture.events()?.len();
                let err = projection.local_from(8, clear(input.buffer), &weights, &scratch,
                    InputStep::Rotate, DispatchStep::Prefill, clear(dst), Some(header), std::ptr::null_mut()).unwrap_err();
                assert!(format!("{err:#}").contains("Decode dispatch step"), "{err:#}");
                let launched: String = fixture.events()?[before..].chars().filter(|c| matches!(c, 'I'|'C'|'O'|'F')).collect();
                assert!(launched.is_empty(), "Prefill + step_header must not enqueue any kernel: {launched}");
            }
            (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags) = saved_flags;
        }
        Ok(())
    }

    #[test]
    fn local_partial_live_preflight_fails_closed_before_core_launch() -> Result<()> {
        use cuteafd_ffi::{
            dense_trellis::TrellisRoute,
            native_library_lifetime_fixture::Fixture,
            DecodeStepHeaderDeviceRef,
        };
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
        use serde_json::json;

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;

        let (k, n, cap) = (128usize, 256usize, 64usize);
        let ptrs = |names: &[&str], live: bool| {
            names
                .iter()
                .copied()
                .chain(live.then_some("live_rows_ptr"))
                .map(|p| json!({"name": p}))
                .collect::<Vec<_>>()
        };
        let geom = |mut g: serde_json::Value, live: bool| {
            if live {
                g["live_rows"] = json!(true);
            }
            g
        };

        let device = Device { library: &library, id: 0 };
        let input = Allocation::new(device, cap * k * 2, crate::shared::memory::TEST)?;
        device.run(|| library.copy_h2d(input.buffer, &7u32.to_ne_bytes()))?;
        let out_bf16 = Allocation::new(device, cap * n * 2, crate::shared::memory::TEST)?;
        let out_f32 = Allocation::new(device, cap * n * 4, crate::shared::memory::TEST)?;
        let hdr_alloc = Allocation::new(device, 16, crate::shared::memory::TEST)?;
        let clear = |b: Buffer| Buffer { flags: 0, ..b };
        let step_header = DecodeStepHeaderDeviceRef::from_buffer(clear(hdr_alloc.buffer))?;

        for (out_dtype_name, dtype) in [("bf16", TrellisDType::Bf16), ("f32", TrellisDType::F32)] {
            let mk_in = |live: bool| {
                json!({
                    "name": if live { "dense_trellis_k6_in_live" } else { "dense_trellis_k6_in" },
                    "capacity_rows": 4096,
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"], live),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": geom(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}), live),
                })
            };
            let mk_core = |live: bool, rows: usize| {
                json!({
                    "name": if live { "dense_trellis_k6_core_live" } else { "dense_trellis_k6_core" },
                    "capacity_rows": rows,
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"], live),
                    "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"partial": rows * n * 4},
                    "geometry": geom(json!({
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                        "codebook": "mcg", "sharded_side": 2, "rotation_count": 1, "max_rows": rows,
                        "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                        "decode_route_thresholds": [8, 16, 32, 48],
                    }), live),
                })
            };
            let mk_out = |name: &str, live: bool, rows: usize| {
                json!({
                    "name": name,
                    "capacity_rows": rows,
                    "pointers": ptrs(&["input", "svh", "output"], live),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": geom(json!({"features": n, "output_dtype": out_dtype_name, "max_rows": rows}), live),
                })
            };
            let entries = vec![
                mk_in(false),
                mk_core(false, 4096),
                mk_out("dense_trellis_k6_out", false, 4096),
                mk_in(true),
                mk_core(true, 64),
                mk_out("dense_trellis_k6_out_live", true, 4096),
                mk_out("dense_trellis_k6_out_live_narrow", true, 16),
            ];
            let policy = json!({
                "shape": "fixture_partial", "input_features": k, "output_features": n,
                "sharded_side": 2, "bits": 6, "codebook": "mcg",
                "native_input": "in", "native_program": "core", "output_program": "out",
            });
            let manifest = json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [policy]}},
                "programs": entries,
            });
            fixture.register_programs(&library, &entries)?;
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let programs = library.programs()?.with_manifest(&path)?;

            let mut proj_missing_out =
                Projection::load_geometry_bits_base_only(&programs, k, n, 2, 6, "mcg", cap, dtype)?;
            assert!(proj_missing_out.bind_live(&programs, TrellisRoute::Core, &[1, 16, 32, 64], false).is_empty());

            let mut proj_narrow_out =
                Projection::load_geometry_bits_base_only(&programs, k, n, 2, 6, "mcg", cap, dtype)?;
            assert!(proj_narrow_out.bind_live(&programs, TrellisRoute::Core, &[1, 16, 32, 64], false).is_empty());
            proj_narrow_out
                .program
                .bind_output_live_for_test(&programs, "dense_trellis_k6_out_live_narrow")?;

            let mut proj_full =
                Projection::load_geometry_bits_base_only(&programs, k, n, 2, 6, "mcg", cap, dtype)?;
            assert!(proj_full.bind_live(&programs, TrellisRoute::Core, &[1, 16, 32, 64], true).is_empty());

            let mut scratch = ProjectionLayout::new(&proj_full.program, cap)?
                .allocate_packed(device, crate::shared::memory::TEST)?;
            device.run(|| library.copy_h2d(scratch.buffers["accumulator"], &7u32.to_ne_bytes()))?;
            let table_word = (scratch.buffers["rotated"].ptr as usize as u32).max(1);
            for (idx, tag) in [b'I', b'C', b'O', b'i', b'c', b'o', b'n'].into_iter().enumerate() {
                let ready = if tag == b'C' || tag == b'c' { table_word } else { 7 };
                fixture.register_reply(&library, idx as u32, ready, tag)?;
            }
            for buf in scratch.buffers.values_mut() {
                buf.flags = 0;
            }
            let mut weights = CoreWeights {
                rotation: 128,
                payload: Allocation::new(device, k * n * 6 / 8, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k],
                side: TrellisSide::Input,
                bits: 6,
                codebook: Exl3Codebook::Mcg,
            };
            let saved_flags = (
                weights.payload.buffer.flags,
                weights.suh.buffer.flags,
                weights.svh.buffer.flags,
            );
            weights.payload.buffer.flags = 0;
            weights.suh.buffer.flags = 0;
            weights.svh.buffer.flags = 0;

            let valid_out = clear(if dtype == TrellisDType::F32 { out_f32.buffer } else { out_bf16.buffer });
            let acc_buf = scratch.buffers(clear(input.buffer), &weights).accumulator;

            let assert_zero_launch_err =
                |proj: &Projection<'_>, rows: usize, out: Buffer, hdr: Option<DecodeStepHeaderDeviceRef>, label: &str| {
                    let before = fixture.events().unwrap().len();
                    let err = proj.local_partial_live(
                        rows,
                        clear(input.buffer),
                        &weights,
                        &scratch,
                        out,
                        hdr,
                        std::ptr::null_mut(),
                    );
                    assert!(err.is_err(), "{out_dtype_name} {label}: must fail closed");
                    assert_eq!(
                        fixture.events().unwrap().len(),
                        before,
                        "{out_dtype_name} {label}: invalid egress must fail BEFORE any core launch"
                    );
                };

            // 1. Missing live output twin -> 0 launches.
            assert_zero_launch_err(&proj_missing_out, 32, valid_out, Some(step_header), "missing_output_live");

            // 2. Undersized live output twin (capacity 16 < requested 32) -> 0 launches; rows=16 succeeds.
            assert_zero_launch_err(&proj_narrow_out, 32, valid_out, Some(step_header), "undersized_output_live");
            let before = fixture.events()?.len();
            proj_narrow_out.local_partial_live(
                16,
                clear(input.buffer),
                &weights,
                &scratch,
                valid_out,
                Some(step_header),
                std::ptr::null_mut(),
            )?;
            let got: String = fixture.events()?[before..]
                .chars()
                .filter(|c| matches!(c, 'I' | 'C' | 'O' | 'i' | 'c' | 'o' | 'n'))
                .collect();
            assert_eq!(got, "icn", "{out_dtype_name} narrow_output_live_at_16");

            // 3. Wrong dtype buffer size: passing a BF16-sized output buffer (`rows * n * 2`)
            //    to an F32 projection (or any short output buffer) must fail closed before core launch.
            let short_out = Buffer {
                bytes: if dtype == TrellisDType::F32 { 32 * n * 2 } else { 32 * n * 2 - 16 },
                ..valid_out
            };
            assert_zero_launch_err(&proj_full, 32, short_out, Some(step_header), "wrong_dtype_or_short_output");
            assert_zero_launch_err(&proj_full, 32, short_out, None, "wrong_dtype_exact_none");

            // 4. Egress operand aliasing (`output` overlapping `accumulator` or `svh`) -> 0 launches.
            assert_zero_launch_err(
                &proj_full,
                32,
                Buffer { ptr: acc_buf.ptr, ..valid_out },
                Some(step_header),
                "output_aliases_accumulator",
            );
            assert_zero_launch_err(
                &proj_full,
                32,
                Buffer { ptr: weights.svh.buffer.ptr, ..valid_out },
                Some(step_header),
                "output_aliases_svh",
            );

            // 5. Egress overlap with 16-byte `step_header` (`output`, `svh`, `accumulator` start/tail) -> 0 launches.
            for (label, target) in [
                ("output", valid_out),
                ("svh", weights.svh.buffer),
                ("accumulator", acc_buf),
            ] {
                let start = target.ptr as usize;
                let tail = start + target.bytes - 16;
                for bad_addr in [start, tail] {
                    let bad_hdr = DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                        ptr: bad_addr as *mut c_void,
                        bytes: 16,
                        device_id: 0,
                        flags: 0,
                    })?;
                    assert_zero_launch_err(
                        &proj_full,
                        32,
                        valid_out,
                        Some(bad_hdr),
                        &format!("header_overlaps_{label}_{bad_addr:#x}"),
                    );
                }
            }

            // 6. Egress device mismatch -> 0 launches.
            assert_zero_launch_err(
                &proj_full,
                32,
                Buffer { device_id: 1, ..valid_out },
                Some(step_header),
                "output_device_mismatch",
            );

            // 7. Valid live and exact calls launch `ico` and `ICO` respectively.
            let before = fixture.events()?.len();
            proj_full.local_partial_live(
                32,
                clear(input.buffer),
                &weights,
                &scratch,
                valid_out,
                Some(step_header),
                std::ptr::null_mut(),
            )?;
            let got: String = fixture.events()?[before..]
                .chars()
                .filter(|c| matches!(c, 'I' | 'C' | 'O' | 'i' | 'c' | 'o'))
                .collect();
            assert_eq!(got, "ico", "{out_dtype_name} valid_live");

            let before = fixture.events()?.len();
            proj_full.local_partial_live(
                32,
                clear(input.buffer),
                &weights,
                &scratch,
                valid_out,
                None,
                std::ptr::null_mut(),
            )?;
            let got: String = fixture.events()?[before..]
                .chars()
                .filter(|c| matches!(c, 'I' | 'C' | 'O' | 'i' | 'c' | 'o'))
                .collect();
            assert_eq!(got, "ICO", "{out_dtype_name} valid_exact");

            (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags) = saved_flags;
        }
        Ok(())
    }
}

#[cfg(test)]
mod core_into_live_tests {
    /// `core_live` is `core_into_live` with the scratch accumulator as destination: one live
    /// launch path, so both write identical bytes for the same inputs and live row count.
    #[test]
    fn core_live_is_core_into_live_into_scratch() {
        let source = include_str!("dense_trellis.rs");
        let body = |name: &str| {
            let start = source.find(&format!("pub fn {name}(")).unwrap();
            let rest = &source[start..];
            &rest[..rest.find("\n    }\n").unwrap()]
        };
        let core_live = body("core_live");
        assert!(core_live.contains("let accumulator=scratch.buffers(input,weights).accumulator;"));
        assert!(core_live.contains("self.core_into_live(rows,input,weights,scratch,accumulator,step_header,stream)?;"));
        assert!(!core_live.contains("self.program."), "core_live must not launch on its own");
        let into = body("core_into_live");
        assert!(into.contains("DenseTrellisBuffers{accumulator,..scratch.buffers(input,weights)}"));
        assert!(into.contains("self.program.core_live(rows,b,step_header,stream)"));
        assert!(into.contains("accumulator.bytes>=rows*policy.output*4"));
        // The input-split partial egress is the same live core plus the live output twin.
        let partial = body("local_partial_live");
        assert!(partial.contains("let core=self.core_live(rows,input,weights,scratch,step_header,stream)?;"));
        assert!(partial.contains("self.program.output_live(rows,core,weights.svh.buffer,output,step_header,stream)"));
    }
}

#[cfg(test)]
mod gpu_tests;
