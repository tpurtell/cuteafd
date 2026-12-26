//! Cache/admission payloads for Inkling BMS. This never
//! allocates a CUDA buffer. The exact recipe
//! substitutes exact named owner curves before the shared solver. Existing K1 layout constructors supply the unchanged state and
//! unit geometry; each BMS owner is either a replacement of one named
//! backing or a new backing, never a second charge for an existing arena.
use super::{bms::BmsOwners, execution::{CacheLayout, UnitLayout}, Inkling2Config};
use cuteafd_loader_io::shared::token_table::UploadShape;
use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::Lifetime, placement::planner::Location, placement::planner::Receipt, placement::planner::Activation, placement::planner::ByteCurve, placement::planner::Component, placement::planner::ComponentKind, placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES, placement::planner::sm120_request_backing};
use crate::{families::inkling2_mini::execution::MiniCacheLayout, families::inkling2_mini::execution::MiniUnitLayout, families::inkling2_mini::Inkling2MiniConfig};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::Category,GqaBmsKvLayout, GqaRowServingLayout, KvRecords, PrefixIdentity};
use std::{collections::{BTreeMap, BTreeSet}, ops::Range};

pub const GLOBAL_VISITS: [usize; 8] = [5,11,17,23,29,35,41,47];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestShape {
    pub sequences: usize,
    pub pool_pages: usize,
    pub mark_slots: usize,
    pub context: usize,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    /// Only one prefill wave is prepared: the rank has one launch-row
    /// owner/stream, reused by all global visits in serial dependency order.
    pub prefill_waves: usize,
}

impl RequestShape {
    fn validate(self) -> Result<()> {
        ensure!(self.sequences > 0 && self.sequences <= i32::MAX as usize
            && self.pool_pages > 0 && self.pool_pages <= i32::MAX as usize
            && (1..=64).contains(&self.decode_rows) && (64..=4096).contains(&self.prefill_rows)
            && self.prefill_rows % 64 == 0 && self.prefill_waves == 1,
            "Inkling BMS candidate requires admitted slots/pages, <=64 decode rows, and one page-aligned prefill wave");
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct OwnerChange {
    /// None represents a new independent allocation. Some is a replacement
    /// (possibly unchanged); never add old and new payloads together.
    pub before: Option<u64>,
    pub after: Allocation,
}

#[derive(Clone, Debug)]
pub struct UnitCandidate {
    /// Owner of the per-row i32 staging slots. Small allocates the new
    /// metadata plane; Mini uses the aligned suffix of its existing bank.
    pub backing: String,
    pub slots: Range<usize>,
    pub backing_bytes: usize,
    pub uploads: UploadShape,
    pub before_uploads: UploadShape,
}

impl UnitCandidate {
    /// Fill the one admitted backing's slots in-place. Mini's existing
    /// packed metadata prefix is untouched; unused rows are -1 and tail
    /// alignment bytes are deterministic. No duplicate upload backing.
    pub fn pack_slots(&self, backing:&mut [u8], values:&[i32], sequences:usize)->Result<()> {
        ensure!(backing.len()==self.backing_bytes && self.slots.end<=backing.len()
            && self.slots.start<=self.slots.end && self.slots.len()%4==0
            && values.len()<=self.slots.len()/4 && sequences>0
            && values.iter().all(|&slot|slot == -1 || slot>=0 && (slot as usize)<sequences),
            "Inkling BMS staging metadata extent or slot differs");
        for (row,bytes) in backing[self.slots.clone()].chunks_exact_mut(4).enumerate() {
            bytes.copy_from_slice(&values.get(row).copied().unwrap_or(-1).to_le_bytes());
        }
        backing[self.slots.end..].fill(0);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct RankCandidate {
    pub mini: bool,
    pub parts: usize,
    pub rank: u8,
    pub layout: GqaBmsKvLayout,
    pub swa_format: GqaRowServingLayout,
    pub shape: RequestShape,
    pub bms: BmsOwners,
    /// The existing exact ring+conv state extent precedes the BMS suffix.
    pub base_mark_bytes: usize,
    pub mark_offset: usize,
    pub mark_bytes: usize,
    pub identity: PrefixIdentity,
    pub decode: UnitCandidate,
    pub prefill: UnitCandidate,
    pub owners: Vec<OwnerChange>,
}

#[derive(Clone, Debug)]
pub struct CandidateAdmission {
    pub ranks: Vec<RankCandidate>,
    /// Target-only physical host snapshot sizes, not host-cache allocations.
    /// Drafters and shared host slabs remain accounted by their existing plans.
    pub host_page_bytes: u64,
    pub host_mark_bytes: u64,
    /// Logical target mark budget counts replicated FIR state once; BMS
    /// staging is head-sharded and counts once per distinct rank segment.
    pub mark_budget_bytes: u64,
}

pub fn format_pair(layout: GqaBmsKvLayout) -> Result<(GqaRowServingLayout,GqaRowServingLayout)> {
    use GqaRowServingLayout as L;
    Ok(match layout {
        GqaBmsKvLayout::I4m => (L::I4,L::I4m),
        GqaBmsKvLayout::I8I4m => (L::I8I4,L::I8I4m),
        _ => anyhow::bail!("Inkling BMS candidate excludes rotated records"),
    })
}

fn change(owners: &mut Vec<OwnerChange>,id: String,location:Location,before:Option<usize>,
    after:usize,category:Category,group:&str)->Result<()> {
    if after == 0 {
        ensure!(before.unwrap_or_default() == 0,"Inkling BMS candidate would remove retained owner {id}");
        return Ok(());
    }
    ensure!(!owners.iter().any(|owner| owner.after.id == id),"duplicate Inkling BMS owner {id}");
    owners.push(OwnerChange {before:before.map(u64::try_from).transpose()?,
        after:Allocation::buffer(id,location,u64::try_from(after)?,Lifetime::TARGET,category,group)});
    Ok(())
}

fn unit_small(cfg:&Inkling2Config,layout:&UnitLayout,members:usize,prefix:&str,location:Location,
    owners:&mut Vec<OwnerChange>)->Result<UnitCandidate> {
    let before_uploads = layout.upload_shape(cfg,members)?;
    // Immutable staging slots are uploaded once for this unit, not per
    // layer, and live in the existing completion-held upload ring.
    let bytes = layout.rows.checked_mul(4).context("Inkling BMS staging-slot table overflow")?;
    let mut uploads = before_uploads;
    uploads.append(&[bytes],1)?;
    let backing = format!("{prefix}.bms_staging_slots");
    change(owners,backing.clone(),location,None,bytes,Category::Workspace,"Inkling BMS staging slots")?;
    change(owners,format!("{prefix}.uploads"),Location::PINNED,Some(before_uploads.capacity_bytes()?),
        uploads.capacity_bytes()?,Category::Staging,"Inkling completion-held upload arena")?;
    Ok(UnitCandidate {backing,slots:0..bytes,backing_bytes:bytes,uploads,before_uploads})
}

fn unit_mini(cfg:&Inkling2MiniConfig,layout:&MiniUnitLayout,members:usize,prefix:&str,location:Location,
    owners:&mut Vec<OwnerChange>)->Result<UnitCandidate> {
    let before_uploads = layout.upload_shape(cfg,members)?;
    let base = layout.metadata.bytes;
    ensure!(base % 16 == 0 && layout.buffers["metadata"] == base,
        "Mini BMS metadata base is not its one aligned backing");
    let rows = layout.rows.checked_mul(4).context("Mini BMS staging table overflow")?;
    let end = base.checked_add(rows).context("Mini BMS metadata extent overflow")?;
    let bytes = end.checked_add(15).context("Mini BMS metadata alignment overflow")? / 16 * 16;
    let mut uploads = UploadShape::default();
    // Preserve Mini's single batched metadata upload and four completion-
    // held units; extend that plane rather than introducing a second upload.
    uploads.append(&[rows,bytes],4)?;
    // The decode owner's always-admitted step header (#650) keeps its own source.
    if layout.buffers.contains_key(super::execution::STEP_HEADER) {
        uploads.append(&[super::execution::STEP_HEADER_BYTES],4)?;
    }
    let backing = format!("{prefix}.metadata");
    change(owners,backing.clone(),location,Some(base),bytes,Category::Workspace,"Mini packed metadata with BMS suffix")?;
    change(owners,format!("{prefix}.uploads"),Location::PINNED,Some(before_uploads.capacity_bytes()?),
        uploads.capacity_bytes()?,Category::Staging,"Mini completion-held upload arena")?;
    Ok(UnitCandidate {backing,slots:base..end,backing_bytes:bytes,uploads,before_uploads})
}

impl RankCandidate {
    pub fn family(&self) -> &'static str { if self.mini {"inkling2_mini"} else {"inkling2"} }
    pub fn location(&self) -> Location { Location::coordinator(self.rank) }

    fn plan_prefill_scratch(&mut self, before: usize) -> Result<()> {
        let id = format!("{}.unit.{}.0.attention_scratch", self.family(), self.rank);
        let location = self.location();
        change(&mut self.owners, id, location, Some(before), self.bms.geometry.prefill_scratch(),
            Category::Workspace, "Inkling BMS split prefill scratch")
    }

    fn is_page_owner(&self,id:&str)->bool {
        GLOBAL_VISITS.into_iter().any(|visit|id==format!("{}.kv.{visit}.{}.records",self.family(),self.rank))
    }

    pub fn serving_format(&self)->Result<GqaRowServingLayout> { Ok(format_pair(self.layout)?.1) }

    /// Preflight the *linked* table, not just the names in a JSON receipt.
    /// `Programs::spec` propagates the selected record ABI check made when
    /// attaching the manifest. An unattached native table has no geometry
    /// and must not permit even the private candidate's allocations.
    pub fn require_linked_programs(&self, programs: &cuteafd_ffi::programs::Programs<'_>) -> Result<()> {
        self.check_program_specs(|name| programs.spec(name))
    }

    fn check_program_specs<'a>(&self, mut spec: impl FnMut(&str) -> Result<&'a cuteafd_ffi::programs::ProgramSpec>) -> Result<()> {
        self.shape.validate()?;
        let geometry = cuteafd_ffi::inkling2::records::BmsGeometry::new(self.mini, self.parts, self.layout)?;
        ensure!(geometry == self.bms.geometry, "Inkling candidate rank geometry differs");
        for name in super::bms_target_names(self.mini, self.parts, self.shape.decode_rows, self.layout)? {
            let program = spec(&name)?;
            ensure!(program.name == name, "Inkling candidate native role renamed selected program {name}");
            geometry.validate(self.layout, &program.geometry)
                .with_context(||format!("Inkling candidate linked role {name}"))?;
            if name.contains("_global_attention_") {
                let route = if name.contains("_decode_") { "decode" } else { "prefill" };
                let capacity = if route == "decode" { 64 } else { 4096 };
                if route == "prefill" {
                    cuteafd_ffi::inkling2::records::BmsGeometry::validate_split_prefill(&program.geometry)?;
                }
                ensure!(program.capacity_rows as usize == capacity &&
                    program.scratch.len() == 1 &&
                    program.scratch.get("scratch").copied() == Some(geometry.attention_scratch(route, capacity)?),
                    "Inkling candidate linked reader {name} capacity/scratch differs");
            } else {
                ensure!(program.capacity_rows == 4096 && program.scratch.is_empty(),
                    "Inkling candidate linked writer/sealer {name} capacity/scratch differs");
            }
        }
        Ok(())
    }

    /// Explicit private candidate cache geometry. The ordinary constructors
    /// still reject BMS; callers must use the rank plan and not allocate
    /// either the K1 pool or the base mark arena separately.
    pub fn small_cache_layout(&self,cfg:&Inkling2Config)->Result<CacheLayout> {
        ensure!(!self.mini,"Mini BMS cannot materialize a Small cache");
        let (base,format)=format_pair(self.layout)?;
        let mut cache=CacheLayout::with_formats(cfg,self.shape.sequences,self.shape.pool_pages,
            base,self.swa_format,self.parts)?;
        ensure!(cache.sequence_bytes==self.base_mark_bytes && cache.page_bytes==64*self.bms.geometry.page.record
            && cache.global_layers==GLOBAL_VISITS,"Inkling Small candidate cache base differs");
        cache.page_bytes=self.bms.geometry.page.stride();
        cache.sequence_bytes=self.mark_bytes;
        cache.kv_format=format;
        cache.records=self.identity.kv;
        ensure!(cache.prefix_identity(self.parts,None)==self.identity,"Inkling Small BMS prefix identity differs");
        Ok(cache)
    }

    pub fn mini_cache_layout(&self,cfg:&Inkling2MiniConfig)->Result<MiniCacheLayout> {
        ensure!(self.mini && self.parts==1,"Small BMS cannot materialize a Mini cache");
        let (base,format)=format_pair(self.layout)?;
        let mut cache=MiniCacheLayout::with_formats(cfg,self.shape.sequences,self.shape.pool_pages,base,self.swa_format)?;
        ensure!(cache.sequence_bytes==self.base_mark_bytes && cache.page_bytes==64*self.bms.geometry.page.record
            && cache.global_slots==GLOBAL_VISITS,"Mini candidate cache base differs");
        cache.page_bytes=self.bms.geometry.page.stride();
        cache.sequence_bytes=self.mark_bytes;
        cache.kv_format=format;
        cache.records=self.identity.kv;
        ensure!(cache.prefix_identity(None)==self.identity,"Mini BMS prefix identity differs");
        Ok(cache)
    }

    /// Materialize only the one private candidate unit backing per table.
    /// Return the exact old arithmetic owners with a BMS global format and
    /// the new/stretched stage metadata backing. No caller-selected geometry.
    pub fn small_unit_layout(&self,cfg:&Inkling2Config,decode:bool)->Result<UnitLayout> {
        ensure!(!self.mini,"Mini BMS cannot materialize a Small unit");
        let (base,format)=format_pair(self.layout)?;
        let (rows,candidate) = if decode {(self.shape.decode_rows,&self.decode)} else {(self.shape.prefill_rows,&self.prefill)};
        let mut layout=if decode {UnitLayout::serving_decode_formats(cfg,rows,self.shape.context,base,self.swa_format,self.shape.sequences,self.parts)?}
            else {UnitLayout::serving_formats(cfg,rows,self.shape.context,base,self.swa_format,self.shape.sequences,self.parts)?};
        ensure!(candidate.slots== (0..rows*4) && candidate.backing_bytes==rows*4,
            "Inkling Small stage table plan differs");
        layout.kv_format=format;
        if !decode {
            layout.buffers.insert("attention_scratch".into(), self.bms.geometry.prefill_scratch());
        }
        ensure!(layout.buffers.insert("bms_staging_slots".into(),candidate.backing_bytes).is_none(),"duplicate BMS stage table");
        ensure!(layout.upload_shape(cfg,self.shape.sequences.min(rows))?==candidate.uploads,"Inkling Small BMS upload plan differs");
        Ok(layout)
    }

    pub fn mini_unit_layout(&self,cfg:&Inkling2MiniConfig,decode:bool)->Result<MiniUnitLayout> {
        ensure!(self.mini && self.parts==1,"Small BMS cannot materialize a Mini unit");
        let (base,format)=format_pair(self.layout)?;
        let (rows,candidate)=if decode {(self.shape.decode_rows,&self.decode)} else {(self.shape.prefill_rows,&self.prefill)};
        let mut layout=if decode {MiniUnitLayout::serving_decode_formats(cfg,rows,self.shape.context,base,self.swa_format,self.shape.sequences)?}
            else {MiniUnitLayout::serving_formats(cfg,rows,self.shape.context,base,self.swa_format,self.shape.sequences)?};
        ensure!(candidate.slots.start==layout.metadata.bytes && candidate.slots.len()==rows*4
            && candidate.backing_bytes==candidate.slots.end.next_multiple_of(16),"Mini packed stage table plan differs");
        layout.kv_format=format;
        if !decode {
            layout.buffers.insert("attention_scratch".into(), self.bms.geometry.prefill_scratch());
        }
        layout.metadata.bms_staging_slots=Some(candidate.slots.clone());
        layout.metadata.bytes=candidate.backing_bytes;
        layout.buffers.insert("metadata".into(),candidate.backing_bytes);
        ensure!(layout.upload_shape(cfg,self.shape.sequences.min(rows))?==candidate.uploads,"Mini BMS upload plan differs");
        Ok(layout)
    }

    /// The three independent rank-global BMS backings that RankBms owns.
    pub fn bms_owner_ids(&self) -> [String;3] {
        let prefix = format!("{}.cache.{}",self.family(),self.rank);
        ["bms_staging","bms_launch_rows","bms_seal_list"].map(|name|format!("{prefix}.{name}"))
    }

    /// RankSealer reserves exactly one completion-held pinned mirror of
    /// the seal-list destination. The native library owns this allocation.
    pub fn seal_upload_id(&self) -> String { format!("{}.upload",self.bms_owner_ids()[2]) }

    /// Candidate raw owner requests (the placement solver will apply its own
    /// driver granularity; never compare a raw cudaMalloc to a rounded curve).
    pub fn owner(&self,id:&str)->Result<&Allocation> {
        self.owners.iter().find(|change|change.after.id==id).map(|c|&c.after)
            .with_context(||format!("Inkling BMS owner not planned: {id}"))
    }

    /// Reconcile the exact candidate subset of measured physical backing
    /// receipts; the caller selects these IDs from its retained inventory.
    /// No aliases, missing or duplicate charges, wrong device or size, or
    /// overlapping independent views are accepted. Category/lifetime remain
    /// the canonical planning metadata, as in existing request reconciliation.
    pub fn reconcile(&self, receipts:&[Receipt]) -> Result<()> {
        reconcile_owners(self.owners.iter().map(|change|&change.after),receipts)
    }
}

fn reconcile_owners<'a>(owners:impl IntoIterator<Item=&'a Allocation>,receipts:&[Receipt])->Result<()> {
    let mut expected = BTreeMap::new();
    for owner in owners {
        ensure!(expected.insert(owner.id.as_str(),owner).is_none(),"duplicate planned BMS owner {}",owner.id);
    }
    let mut seen = BTreeSet::new();
    let mut ranges: BTreeMap<Location,Vec<Range<u64>>> = BTreeMap::new();
    for receipt in receipts {
        let a = &receipt.allocation;
        let id = a.id.strip_prefix("retained.").unwrap_or(&a.id);
        ensure!(seen.insert(id) && a.view.is_none() && receipt.address != 0,
            "Inkling BMS duplicate/alias/empty receipt {id}");
        let planned = expected.get(id).with_context(||format!("Inkling BMS unplanned physical owner {id}"))?;
        ensure!(a.location == planned.location && a.bytes == planned.bytes,
            "Inkling BMS owner {id} requested {} bytes at {:?}, measured {} at {:?}",
            planned.bytes,planned.location,a.bytes,a.location);
        let end = receipt.address.checked_add(a.bytes).context("Inkling BMS owner address overflow")?;
        ranges.entry(a.location).or_default().push(receipt.address..end);
    }
    ensure!(seen.len() == expected.len(),"Inkling BMS candidate owner absent: {:?}",
        expected.keys().filter(|id|!seen.contains(**id)).collect::<Vec<_>>());
    for ranges in ranges.values_mut() {
        ranges.sort_by_key(|r|r.start);
        ensure!(ranges.windows(2).all(|pair|pair[0].end<=pair[1].start),
            "Inkling BMS independent backings overlap");
    }
    Ok(())
}

fn rank_base(mini:bool,parts:usize,rank:u8,layout:GqaBmsKvLayout,swa_format:GqaRowServingLayout,shape:RequestShape,
    global:&[usize],base_mark_bytes:usize,base_page_bytes:usize,active:usize,conv:usize,
    mut identity:PrefixIdentity)->Result<RankCandidate> {
    shape.validate()?;
    ensure!(usize::from(rank)<parts && global==GLOBAL_VISITS,
        "Inkling BMS rank must own all eight released global cache visits");
    let bms = BmsOwners::new(mini,parts,layout,global.len(),shape.sequences,shape.prefill_rows,shape.decode_rows)?;
    let (mark_offset,mark_bytes) = bms.mark().extend(base_mark_bytes).context("Inkling BMS mark extent overflow")?;
    ensure!(mark_offset == base_mark_bytes,"Inkling BMS base mark is not 16-byte aligned");
    ensure!(base_page_bytes == bms.geometry.page.record*64,
        "Inkling BMS base K1 page does not match unchanged open records");
    let family = if mini {"inkling2_mini"} else {"inkling2"};
    identity.schema = if mini {"inkling2_mini_swa_rings_conv_f32_bms_v1"} else {"inkling2_swa_rings_conv_f32_bms_v1"};
    identity.kv = KvRecords::GqaBmsRows {layout,kv_heads:8,head_dim:128};
    let prefix = format!("{family}.cache.{rank}");
    let location = Location::coordinator(rank);
    let mut owners = Vec::new();
    let multiply = |bytes:usize,count:usize| bytes.checked_mul(count).context("Inkling BMS backing extent overflow");
    for layer in global {
        change(&mut owners,format!("{family}.kv.{layer}.{rank}.records"),location,
            Some(multiply(base_page_bytes,shape.pool_pages)?),multiply(bms.geometry.page.stride(),shape.pool_pages)?,
            Category::Kv,"native physical global page pool")?;
    }
    for (name,bytes) in [("active",active),("conv",conv)] {
        change(&mut owners,format!("{prefix}.{name}"),location,Some(bytes),bytes,Category::Kv,"unchanged request state")?;
    }
    change(&mut owners,format!("{prefix}.marks"),location,Some(multiply(base_mark_bytes,shape.mark_slots)?),
        multiply(mark_bytes,shape.mark_slots)?,Category::Prefix,"exact ring/conv and BMS staging marks")?;
    for (name,bytes) in [("bms_staging",bms.staging.bytes()?),
        ("bms_launch_rows",bms.launch_rows.bytes()?),("bms_seal_list",bms.seal_list.bytes()?)] {
        change(&mut owners,format!("{prefix}.{name}"),location,None,usize::try_from(bytes)?,Category::Kv,"rank BMS owner")?;
    }
    change(&mut owners,format!("{prefix}.bms_seal_list.upload"),Location::PINNED,None,
        bms.seal_list_bytes()?,Category::Staging,"ordered seal-list pinned upload mirror")?;
    // Filled by the family-specific unit planner below; no production unit is allocated.
    let blank = UnitCandidate {backing:String::new(),slots:0..0,backing_bytes:0,
        uploads:UploadShape::default(),before_uploads:UploadShape::default()};
    Ok(RankCandidate {mini,parts,rank,layout,swa_format,shape,bms,base_mark_bytes,mark_offset,mark_bytes,
        identity,decode:blank.clone(),prefill:blank,owners})
}

impl CandidateAdmission {
    /// Small whole-rank TP1 or pure head-split TP2: caller has no option to
    /// construct ContextSplit, layer split, media or a partially owned rank.
    pub fn small(cfg:&Inkling2Config,parts:usize,layout:GqaBmsKvLayout,swa:GqaRowServingLayout,
        shape:RequestShape)->Result<Self> {
        shape.validate()?;
        ensure!(matches!(parts,1|2) && (cfg.layers,cfg.heads,cfg.kv_heads,cfg.head_dim)==(48,48,8,128),
            "Inkling Small BMS candidate requires released geometry and head TP1/TP2");
        let (base,_) = format_pair(layout)?;
        let cache = CacheLayout::with_formats(cfg,shape.sequences,shape.pool_pages,base,swa,parts)?;
        let decode = UnitLayout::serving_decode_formats(cfg,shape.decode_rows,shape.context,base,swa,shape.sequences,parts)?;
        let prefill = UnitLayout::serving_formats(cfg,shape.prefill_rows,shape.context,base,swa,shape.sequences,parts)?;
        let mut ranks = Vec::new();
        for rank in 0..parts {
            let mut candidate = rank_base(false,parts,rank as u8,layout,swa,shape,&cache.global_layers,
                cache.sequence_bytes,cache.page_bytes,cache.active_bytes()?,cache.conv.bytes()?,
                cache.prefix_identity(parts,None))?;
            candidate.decode = unit_small(cfg,&decode,shape.sequences.min(shape.decode_rows),
                &format!("inkling2.decode.{rank}"),candidate.location(),&mut candidate.owners)?;
            candidate.plan_prefill_scratch(prefill.buffers["attention_scratch"])?;
            candidate.prefill = unit_small(cfg,&prefill,shape.sequences.min(shape.prefill_rows),
                &format!("inkling2.unit.{rank}.0"),candidate.location(),&mut candidate.owners)?;
            ranks.push(candidate);
        }
        let (base_physical,base_budget) = super::admission::bms_base_mark_bytes(cfg,parts,swa)?;
        ensure!(base_physical == u64::try_from(cache.sequence_bytes.checked_mul(parts).context("Small mark extent")?)?,
            "Small BMS physical base mark differs from existing admission");
        Self::assemble(ranks,base_budget)
    }

    /// Mini's released 48 logical slots, not its repeated physical weights.
    pub fn mini(cfg:&Inkling2MiniConfig,layout:GqaBmsKvLayout,swa:GqaRowServingLayout,
        shape:RequestShape)->Result<Self> {
        shape.validate()?;
        cfg.release_geometry()?;
        let (base,_) = format_pair(layout)?;
        let cache = MiniCacheLayout::with_formats(cfg,shape.sequences,shape.pool_pages,base,swa)?;
        let decode = MiniUnitLayout::serving_decode_formats(cfg,shape.decode_rows,shape.context,base,swa,shape.sequences)?;
        let prefill = MiniUnitLayout::serving_formats(cfg,shape.prefill_rows,shape.context,base,swa,shape.sequences)?;
        let mut candidate = rank_base(true,1,0,layout,swa,shape,&cache.global_slots,cache.sequence_bytes,cache.page_bytes,
            cache.active_bytes()?,cache.conv.bytes()?,cache.prefix_identity(None))?;
        candidate.decode = unit_mini(cfg,&decode,shape.sequences.min(shape.decode_rows),
            "inkling2_mini.decode.0",candidate.location(),&mut candidate.owners)?;
        candidate.plan_prefill_scratch(prefill.buffers["attention_scratch"])?;
        candidate.prefill = unit_mini(cfg,&prefill,shape.sequences.min(shape.prefill_rows),
            "inkling2_mini.unit.0.0",candidate.location(),&mut candidate.owners)?;
        Self::assemble(vec![candidate],u64::try_from(cache.sequence_bytes)?)
    }

    /// Seal the currently selected family program inventory against the
    /// actual compiler receipt before a private plan is passed to runtime.
    /// This is not a public serving admission: separate linked table checks,
    /// solved owner/driver charges and physical G8–G11 still apply.
    pub fn validate_manifest(&self, manifest: &serde_json::Value, pinned_revision: &str) -> Result<()> {
        ensure!(pinned_revision.len() == 40 && pinned_revision.bytes().all(|b| b.is_ascii_hexdigit())
            && manifest["schema"] == 1 && manifest["sparkinfer_revision"] == pinned_revision
            && manifest["capability"] == serde_json::json!([12, 0]), "Inkling candidate manifest is not the pinned coordinator role");
        for rank in &self.ranks {
            super::validate_bms_target_records(Some(manifest), rank.mini, rank.parts, rank.shape.decode_rows, rank.layout)?;
            let names = super::bms_target_names(rank.mini, rank.parts, rank.shape.decode_rows, rank.layout)?;
            for name in names {
                let entry = manifest["programs"].as_array().unwrap().iter().find(|e| e["name"] == name)
                    .context("validated candidate entry absent")?;
                ensure!(entry["object_sha256"].as_str().is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    && entry["entry"].as_str().is_some_and(|s| !s.is_empty()),
                    "Inkling candidate native object receipt absent for {name}");
            }
        }
        Ok(())
    }

    /// Substitute the one-page candidate's exact named owner curves into
    /// an ordinary, not-yet-solved rank recipe. Always run before driver
    /// table and fixed-request tail derivation. No post-solve repricing.
    pub fn apply_to_components(&self, components: &mut Vec<Component>, maximum: u64) -> Result<()> {
        ensure!(maximum > 0 && self.ranks.iter().all(|r| r.shape.pool_pages == 1),
            "BMS curve requires a one-page prototype");
        let mut changes = BTreeSet::new();
        for rank in &self.ranks {
            for change in &rank.owners {
                let a = &change.after;
                ensure!(changes.insert(a.id.clone()), "duplicate BMS rank owner {}", a.id);
                let paged = rank.is_page_owner(&a.id);
                let curve = |bytes| if paged {
                    ByteCurve::linear_rounded(bytes, bytes, maximum, SM120_ALLOCATION_GRANULARITY_BYTES)
                } else { ByteCurve::fixed(bytes, maximum) };
                let matches = components.iter().enumerate().filter_map(|(i,component)| {
                    match &component.kind {
                        ComponentKind::Allocation { template, .. } if template.id == a.id => Some(i),
                        _ => None,
                    }
                }).collect::<Vec<_>>();
                let mut replacement = Component::allocation(a.clone(),curve(a.bytes),false,maximum);
                if paged { replacement.byte_extent(curve(a.bytes))?; }
                match (change.before,matches.as_slice()) {
                    (Some(before),[i]) => {
                        let old = &components[*i];
                        let ComponentKind::Allocation {template, offset, deferred,..} = &old.kind else {unreachable!()};
                        ensure!(!*deferred && offset.is_none() && template.view.is_none()
                            && template.dtype=="bytes" && template.location==a.location
                            && template.lifetime==a.lifetime && template.category==a.category
                            && template.bytes==before && old.bytes==curve(before)
                            && old.activation==Activation::always(),
                            "BMS existing component differs from exact base owner {}",a.id);
                        components[*i] = replacement;
                    }
                    (None,[]) => components.push(replacement),
                    _ => anyhow::bail!("BMS owner presence differs from exact recipe {}",a.id),
                }
            }
        }
        Ok(())
    }

    /// Validate the selected complete ledger against the same candidate
    /// shapes now materialized at the solved pool size. Paged owners carry
    /// rounded driver requests; exact fixed payloads have separate tails.
    pub fn validate_solved(&self, solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Result<()> {
        for rank in &self.ranks {
            ensure!(solved.pool_tokens.div_ceil(64)==rank.shape.pool_pages as u64,
                "BMS candidate pool differs from solved owner curve");
            for change in &rank.owners {
                let a=&change.after;
                let bytes=if rank.is_page_owner(&a.id) {sm120_request_backing(a.bytes)?} else {a.bytes};
                let mut allocations=solved.facts.allocations.iter().filter(|entry|entry.id==a.id);
                let got=allocations.next().context("BMS candidate owner absent from solved ledger")?;
                ensure!(allocations.next().is_none() && got.location==a.location
                    && got.bytes==bytes && got.lifetime==a.lifetime && got.category==a.category,
                    "BMS candidate solved owner differs {}",a.id);
            }
        }
        Ok(())
    }

    /// Reconcile the complete candidate subset at once, including physical
    /// host pinned ranges across both TP2 ranks. A host mirror cannot be
    /// claimed by another rank under a different allocation ID.
    pub fn reconcile(&self,receipts:&[Receipt])->Result<()> {
        reconcile_owners(self.ranks.iter().flat_map(|rank|rank.owners.iter().map(|c|&c.after)),receipts)
    }

    fn assemble(ranks:Vec<RankCandidate>,base_budget:u64)->Result<Self> {
        let (mut host_page_bytes,mut host_mark_bytes,mut mark_budget_bytes) = (0u64,0u64,base_budget);
        for rank in &ranks {
            host_page_bytes = host_page_bytes.checked_add(u64::try_from(rank.bms.page_bytes()?)?).context("BMS host page extent")?;
            host_mark_bytes = host_mark_bytes.checked_add(u64::try_from(rank.mark_bytes)?).context("BMS host mark extent")?;
            mark_budget_bytes = mark_budget_bytes.checked_add(u64::try_from(rank.bms.staging.slot_bytes()?)?).context("BMS mark budget extent")?;
        }
        Ok(Self {ranks,host_page_bytes,host_mark_bytes,mark_budget_bytes})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GqaBmsKvLayout::{I4m,I8I4m};
    use GqaRowServingLayout as L;

    fn small()->Result<Inkling2Config> {
        Inkling2Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/inkling2/fixtures/config.json"))?)
    }
    fn mini()->Result<Inkling2MiniConfig> {
        Inkling2MiniConfig::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/inkling2_mini/fixtures/config.json"))?)
    }
    fn shape()->RequestShape {
        RequestShape {sequences:3,pool_pages:97,mark_slots:5,context:4096,decode_rows:47,prefill_rows:256,prefill_waves:1}
    }

    #[test]
    fn inkling_bms_postpin_role_seals_the_private_candidate() -> Result<()> {
        use cuteafd_ffi::programs::ProgramSpec;
        use serde_json::Value;
        let manifest: Value = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json"))?;
        // Actual pinned coordinator exporter and native table receipt (SparkInfer eb9e8c7d; zero Inkling2 BMS/integer source changes since 52f7efb5).
        let revision = "8c392f244a25b3c5b4e8736ccd9085b53799d2d4";
        let entries = manifest["programs"].as_array().unwrap();
        let specs: BTreeMap<String,ProgramSpec> = entries.iter().map(|entry| {
            let name = entry["name"].as_str().unwrap().to_owned();
            let spec = ProgramSpec { name: name.clone(),
                pointers: entry["pointers"].as_array().unwrap().iter().map(|p|p["name"].as_str().unwrap().to_owned()).collect(),
                scalar_kinds: entry["scalars"].as_array().unwrap().iter().map(|s|match s["type"].as_str().unwrap() {
                    "int32" => b'i', "int64" => b'l', "float32" => b'f', _ => panic!("native scalar kind")
                }).collect(),
                scratch: serde_json::from_value(entry["scratch_bytes_at_capacity"].clone()).unwrap(),
                capacity_rows: entry["capacity_rows"].as_u64().unwrap() as u32,
                geometry: entry["geometry"].clone(),
            };
            (name,spec)
        }).collect();
        assert_eq!(specs.len(),42);
        for layout in [I4m,I8I4m] {
            for plan in [CandidateAdmission::small(&small()?,1,layout,L::I8,shape())?,
                CandidateAdmission::small(&small()?,2,layout,L::I8,shape())?,
                CandidateAdmission::mini(&mini()?,layout,L::I8,shape())?] {
                plan.validate_manifest(&manifest,revision)?;
                assert!(plan.validate_manifest(&manifest,"dd15198a4f5ced3c196f1859f8877efb45e5c1c9").is_err());
                for rank in &plan.ranks {
                    let names = super::super::bms_target_names(rank.mini,rank.parts,rank.shape.decode_rows,rank.layout)?;
                    rank.check_program_specs(|name| specs.get(name).context("not linked"))?;
                    // A linked role cannot substitute an unattached, incomplete,
                    // or under-described scratch extent even when the name exists.
                    let prefill = names.iter().find(|n|n.contains("_global_attention_prefill_")).unwrap();
                    let mut stale = specs[prefill].clone();
                    stale.geometry["split_parallel_stripes"] = 1.into();
                    assert!(rank.check_program_specs(|name| if name == prefill {Ok(&stale)} else {specs.get(name).context("not linked")}).is_err());
                    stale = specs[prefill].clone();
                    stale.scratch.insert("scratch".into(), 1024);
                    assert!(rank.check_program_specs(|name| if name == prefill {Ok(&stale)} else {specs.get(name).context("not linked")}).is_err());
                    let selected = names.iter().find(|n|n.contains("_global_attention_decode_")).unwrap();
                    let mut bad = specs[selected].clone();
                    bad.geometry = Value::Null;
                    assert!(rank.check_program_specs(|name| if name == selected {Ok(&bad)} else {specs.get(name).context("not linked")}).is_err());
                    bad = specs[selected].clone();
                    bad.scratch.insert("scratch".into(),0);
                    assert!(rank.check_program_specs(|name| if name == selected {Ok(&bad)} else {specs.get(name).context("not linked")}).is_err());
                    let mut raw = manifest.clone();
                    let entry = raw["programs"].as_array_mut().unwrap().iter_mut().find(|e| e["name"] == *selected).unwrap();
                    entry["scratch_bytes_at_capacity"]["scratch"] = 0.into();
                    assert!(plan.validate_manifest(&raw,revision).is_err());
                    // Public admission stays a typed refusal even with all
                    // actual linked native records available.
                    assert!(super::super::validate_target_records(Some(&manifest),rank.mini,rank.parts,
                        rank.shape.decode_rows,rank.serving_format()?,rank.swa_format)
                        .unwrap_err().downcast_ref::<cuteafd_core::BmsEngineNotWired>().is_some());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_bms_admission_small_exact_named_payloads() -> Result<()> {
        let cfg = small()?;
        for parts in [1,2] {
            for layout in [I4m,I8I4m] {
                for swa in [L::Bf16,L::I8] {
                    let s = shape();
                    let plan = CandidateAdmission::small(&cfg,parts,layout,swa,s)?;
                    assert_eq!(plan.ranks.len(),parts);
                    let stride = match (parts,layout) {
                        (1,I4m)=>74880,(1,I8I4m)=>106560,(2,I4m)=>38016,(2,I8I4m)=>53312,_=>unreachable!(),
                    };
                    assert_eq!(plan.host_page_bytes,(stride*8*parts) as u64);
                    let mut all_ids = BTreeSet::new();
                    for rank in &plan.ranks {
                        assert!(rank.owners.iter().all(|c|all_ids.insert(c.after.id.clone())));
                        assert_eq!(rank.bms.geometry.page.stride(),stride);
                        let scratch = rank.owner(&format!("inkling2.unit.{}.0.attention_scratch",rank.rank))?;
                        assert_eq!(scratch.bytes, if parts == 1 {101_458_944} else {50_734_080});
                        assert_eq!(rank.small_unit_layout(&cfg,false)?.buffers["attention_scratch"] as u64, scratch.bytes);
                        assert_eq!(rank.mark_offset,rank.base_mark_bytes);
                        assert_eq!(rank.mark_bytes,rank.base_mark_bytes+rank.bms.staging.slot_bytes()?);
                        let mark = rank.owner(&format!("inkling2.cache.{}.marks",rank.rank))?;
                        assert_eq!(mark.bytes,(rank.mark_bytes*s.mark_slots) as u64);
                        for layer in GLOBAL_VISITS {
                            let id = format!("inkling2.kv.{layer}.{}.records",rank.rank);
                            let prior = rank.owners.iter().find(|c|c.after.id==id).unwrap();
                            assert_eq!(prior.before,Some((rank.bms.geometry.page.record*64*s.pool_pages) as u64));
                            assert_eq!(prior.after.bytes,(stride*s.pool_pages) as u64);
                        }
                        let ids = rank.bms_owner_ids();
                        assert_eq!(rank.owner(&ids[0])?.bytes,rank.bms.staging.bytes()?);
                        assert_eq!(rank.owner(&ids[1])?.bytes,rank.bms.launch_rows.bytes()?);
                        assert_eq!(rank.owner(&ids[2])?.bytes,rank.bms.seal_list.bytes()?);
                        assert_eq!(rank.owner(&rank.seal_upload_id())?.bytes,rank.bms.seal_list.bytes()?);
                        assert_eq!(rank.owner(&rank.seal_upload_id())?.location,Location::PINNED);
                        for (unit,rows) in [(&rank.decode,s.decode_rows),(&rank.prefill,s.prefill_rows)] {
                            assert_eq!(unit.slots,0..rows*4);
                            assert_eq!(unit.backing_bytes,rows*4);
                            assert_eq!(unit.uploads.ranges,unit.before_uploads.ranges+1);
                            assert_eq!(unit.uploads.bytes,unit.before_uploads.bytes+(rows*4).next_multiple_of(16));
                        }
                        assert!(rank.identity.schema.ends_with("_bms_v1"));
                        assert_eq!(rank.identity.kv,KvRecords::GqaBmsRows {layout,kv_heads:8,head_dim:128});
                        // Candidate owners replace old extents; no direct
                        // persistent layout (or serving unit) can admit BMS.
                        let (_,bms_fmt) = format_pair(layout)?;
                        assert!(CacheLayout::with_formats(&cfg,s.sequences,s.pool_pages,bms_fmt,swa,parts).is_err());
                    }
                    let (base_phys,base_budget) = super::super::admission::bms_base_mark_bytes(&cfg,parts,swa)?;
                    let staged = plan.ranks.iter().map(|r|r.bms.staging.slot_bytes().unwrap() as u64).sum::<u64>();
                    assert_eq!(plan.host_mark_bytes,base_phys+staged);
                    assert_eq!(plan.mark_budget_bytes,base_budget+staged);
                    assert_eq!(plan.host_mark_bytes-plan.mark_budget_bytes,base_phys-base_budget);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_bms_admission_mini_keeps_one_packed_metadata_and_upload_owner() -> Result<()> {
        let cfg = mini()?;
        for layout in [I4m,I8I4m] {
            for swa in [L::Bf16,L::I8] {
                let s = shape();
                let plan = CandidateAdmission::mini(&cfg,layout,swa,s)?;
                let rank = &plan.ranks[0];
                assert_eq!(plan.host_mark_bytes,rank.mark_bytes as u64);
                assert_eq!(plan.mark_budget_bytes,plan.host_mark_bytes);
                let (base,bms_fmt) = format_pair(layout)?;
                for (unit,rows,prefix) in [
                    (&rank.decode,s.decode_rows,"inkling2_mini.decode.0"),
                    (&rank.prefill,s.prefill_rows,"inkling2_mini.unit.0.0"),
                ] {
                    let before = MiniUnitLayout::serving_formats(&cfg,rows,s.context,base,swa,s.sequences)?;
                    assert_eq!(unit.slots,before.metadata.bytes..before.metadata.bytes+rows*4);
                    assert_eq!(unit.backing_bytes,unit.slots.end.next_multiple_of(16));
                    assert_eq!(unit.backing,format!("{prefix}.metadata"));
                    let changed = rank.owners.iter().find(|c|c.after.id==unit.backing).unwrap();
                    assert_eq!(changed.before,Some(before.metadata.bytes as u64));
                    assert_eq!(changed.after.bytes,unit.backing_bytes as u64);
                    assert!(!rank.owners.iter().any(|c|c.after.id==format!("{prefix}.bms_staging_slots")));
                    assert_eq!(unit.uploads.ranges,unit.before_uploads.ranges);
                    assert_eq!(unit.uploads.bytes-unit.before_uploads.bytes,4*(unit.backing_bytes-before.metadata.bytes));
                    assert_eq!(rank.owner(&format!("{prefix}.uploads"))?.bytes,unit.uploads.capacity_bytes()? as u64);
                }
                let scratch = rank.owner("inkling2_mini.unit.0.0.attention_scratch")?;
                assert_eq!(scratch.bytes, 50_734_080);
                assert_eq!(rank.mini_unit_layout(&cfg,false)?.buffers["attention_scratch"] as u64, scratch.bytes);
                assert_eq!(rank.bms.staging.layers,8);
                assert_eq!(rank.identity.schema,"inkling2_mini_swa_rings_conv_f32_bms_v1");
                assert!(MiniCacheLayout::with_formats(&cfg,s.sequences,s.pool_pages,bms_fmt,swa).is_err());
            }
        }
        Ok(())
    }

    /// Receipts here are generated from actual plan metadata, not a tensor
    /// or GPU reference fixture. Exercise strict identity/extent reconciliation.
    fn receipts(plan:&CandidateAdmission)->Vec<Receipt> {
        let mut address = 0x1000u64;
        plan.ranks.iter().flat_map(|r|&r.owners).map(|owner|{
            let receipt = Receipt {allocation:owner.after.clone(),address};
            address += owner.after.bytes+16;
            receipt
        }).collect()
    }

    #[test]
    fn inkling_bms_admission_receipts_reject_duplicate_short_cross_rank_and_alias() -> Result<()> {
        let cfg = small()?;
        let plan = CandidateAdmission::small(&cfg,2,I4m,L::I8,shape())?;
        let good = receipts(&plan);
        plan.reconcile(&good)?;
        assert!(plan.reconcile(&good[1..]).is_err());
        let mut duplicate = good.clone();
        duplicate.push(good[0].clone());
        assert!(plan.reconcile(&duplicate).is_err());
        let mut short = good.clone();
        short[0].allocation.bytes -= 1;
        assert!(plan.reconcile(&short).is_err());
        let mut wrong_rank = good.clone();
        wrong_rank[0].allocation.location = Location::coordinator(1);
        assert!(plan.reconcile(&wrong_rank).is_err());
        let mut alias = good.clone();
        alias[0].allocation.view = Some(cuteafd_loader_placement::placement::planner::View {backing:good[1].allocation.id.clone(),offset:0});
        assert!(plan.reconcile(&alias).is_err());
        let mut overlap = good.clone();
        let mirrors:Vec<_> = overlap.iter().enumerate().filter(|(_,r)|r.allocation.id.ends_with("bms_seal_list.upload")).map(|(i,_)|i).collect();
        assert_eq!(mirrors.len(),2);
        overlap[mirrors[1]].address = overlap[mirrors[0]].address;
        assert!(plan.reconcile(&overlap).is_err());
        let mut unknown = good.clone();
        unknown[0].allocation.id.push_str(".extra");
        assert!(plan.reconcile(&unknown).is_err());
        let refused = |shape|CandidateAdmission::small(&cfg,2,I4m,L::I8,shape);
        assert!(refused(RequestShape {prefill_waves:2,..shape()}).is_err());
        assert!(refused(RequestShape {decode_rows:128,..shape()}).is_err());
        assert!(CandidateAdmission::small(&cfg,2,GqaBmsKvLayout::I4mr,L::I8,shape()).is_err());
        let no_marks = refused(RequestShape {mark_slots:0,..shape()})?;
        assert!(no_marks.ranks.iter().all(|r|r.owners.iter().all(|c|!c.after.id.ends_with(".marks"))));
        Ok(())
    }

    #[test]
    fn inkling_bms_materialized_cache_and_one_unit_stage_backing() -> Result<()> {
        let small=small()?;
        let mini=mini()?;
        let s=shape();
        for (parts,layout) in [(1,I4m),(2,I8I4m)] {
            let plan=CandidateAdmission::small(&small,parts,layout,L::I8,s)?;
            for rank in &plan.ranks {
                let cache=rank.small_cache_layout(&small)?;
                assert_eq!(cache.page_bytes,rank.bms.geometry.page.stride());
                assert_eq!(cache.sequence_bytes,rank.mark_bytes);
                assert_eq!(cache.prefix_identity(parts,None),rank.identity);
                for decode in [true,false] {
                    let unit=rank.small_unit_layout(&small,decode)?;
                    let spec=if decode {&rank.decode}else{&rank.prefill};
                    assert_eq!(unit.buffers["bms_staging_slots"],spec.backing_bytes);
                    assert_eq!(unit.upload_shape(&small,s.sequences.min(unit.rows))?,spec.uploads);
                    let mut metadata=vec![0x5a;spec.backing_bytes];
                    spec.pack_slots(&mut metadata,&[2,-1,0],s.sequences)?;
                    assert_eq!(&metadata[..12],[2i32,-1,0].iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>());
                    assert!(metadata[12..].iter().all(|&v|v==0xff));
                    assert!(spec.pack_slots(&mut metadata,&[3],s.sequences).is_err());
                }
            }
        }
        let plan=CandidateAdmission::mini(&mini,I4m,L::Bf16,s)?;
        let rank=&plan.ranks[0];
        let cache=rank.mini_cache_layout(&mini)?;
        assert_eq!(cache.prefix_identity(None),rank.identity);
        assert_eq!(cache.layer_page_bytes()?,rank.bms.geometry.page.stride()*s.pool_pages);
        for decode in [true,false] {
            let unit=rank.mini_unit_layout(&mini,decode)?;
            let spec=if decode {&rank.decode}else{&rank.prefill};
            assert_eq!(unit.metadata.span("bms_staging_slots"),Some(spec.slots.clone()));
            assert_eq!(unit.buffers["metadata"],spec.backing_bytes);
            assert!(!unit.buffers.contains_key("bms_staging_slots"));
            let mut metadata=vec![0x5a;spec.backing_bytes];
            spec.pack_slots(&mut metadata,&[1,-1],s.sequences)?;
            assert!(metadata[..spec.slots.start].iter().all(|&v|v==0x5a));
            assert_eq!(&metadata[spec.slots.start..spec.slots.start+4],1i32.to_le_bytes());
            assert!(metadata[spec.slots.start+4..spec.slots.end].iter().all(|&v|v==0xff));
            assert!(metadata[spec.slots.end..].iter().all(|&v|v==0));
            assert_eq!(unit.upload_shape(&mini,s.sequences.min(unit.rows))?,spec.uploads);
        }
        Ok(())
    }
}
