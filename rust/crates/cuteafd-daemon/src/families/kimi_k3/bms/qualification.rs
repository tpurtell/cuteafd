//! Private, one-layer, one-fresh-prefill qualification runner. This is a
//! native execution harness, not a serving admission: no scheduler, graph,
//! prefix-cache, draft, or resumed-page path can enter it.
use super::*;
use crate::shared::memory::{BmsOwner, Tag, device::{Allocation, Device, Event, Stream}};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::{BoundProgram, Programs, Scalar}};
use cuteafd_core::PhysicalKvLayout;
use cuteafd_loader::families::kimi_k3::records::KimiBmsCandidateRole;
use std::collections::BTreeMap;

const WRITER: &[&str] = &["qkv", "q_norm", "kv_norm", "slots", "q_resid", "cache",
    "staging", "staging_slots", "launch_rows"];
const READER: &[&str] = &["query", "kv_cache", "page_table", "cache_seqlens",
    "cu_seqlens_q", "attn", "lse", "scratch"];

/// Actual checkpoint capture at the native packed rank-norm/query input
/// boundaries. Sparse indices are selected logical tokens in the fresh
/// gathered table, not artificial scores or a replacement indexer.
struct Capture {
    rows: usize,
    qkv: Vec<u8>,
    q_norm: Vec<u8>,
    kv_norm: Vec<u8>,
    query: Vec<u8>,
    q_resid: Vec<u8>,
    selected: Option<(Vec<i32>, Vec<i32>)>,
}
fn i32_bytes(v: impl IntoIterator<Item=i32>) -> Vec<u8> {
    v.into_iter().flat_map(i32::to_le_bytes).collect()
}
fn i64_bytes(v: impl IntoIterator<Item=i64>) -> Vec<u8> {
    v.into_iter().flat_map(i64::to_le_bytes).collect()
}
impl Capture {
    fn validate(&self) -> Result<()> {
        let r = self.rows;
        ensure!((1..=4096).contains(&r), "Kimi BMS private fresh unit row capacity");
        ensure!(self.qkv.len() == r*2112*2 && self.q_norm.len() == 1536*2
            && self.kv_norm.len() == 512*2 && self.query.len() == r*96*576*2
            && self.q_resid.len() == r*1536*2,
            "Kimi BMS captured operand geometry");
        if let Some((indices, lengths)) = &self.selected {
            ensure!(indices.len() == r*2048 && lengths.len() == r, "Kimi BMS captured selection extent");
            for (row, (&len, indices)) in lengths.iter().zip(indices.chunks_exact(2048)).enumerate() {
                ensure!((1..=2048).contains(&len) && len as usize <= row+1, "Kimi BMS selection length");
                let (active, tail) = indices.split_at(len as usize);
                ensure!(active.iter().all(|&i| i >= 0 && i as usize <= row)
                    && active.iter().collect::<BTreeSet<_>>().len() == active.len()
                    && tail.iter().all(|&i| i == -1), "Kimi BMS selection causal extent/padding");
            }
        }
        Ok(())
    }
}

struct UnitPlan {
    owners: [KimiBmsOwners; 2],
    context: ContextUnit,
    rows: usize,
    pages: Vec<u32>,
    gathered_pages: usize,
}
impl UnitPlan {
    fn new(format: MlaKvLayout, rows: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows), "Kimi BMS qualification requires one fresh unit");
        let logical = rows.div_ceil(PAGE);
        let physical = logical.next_multiple_of(2);
        let mut pool = RefPagePool::parity(physical, PAGE, 0);
        // RefPagePool consumes logical page positions, not token positions.
        let pages = pool.alloc_for(0..logical)?;
        let owner = |rank| KimiBmsOwners::new(format, rank, vec![0], 1, 0, 64,
            rows.max(64), 1, true)?.context("Kimi BMS private owner");
        let owners = [owner(0)?, owner(1)?];
        let context = ContextUnit::plan(format, [&owners[0], &owners[1]], 0, &pages, &pool, 0..rows, rows)?;
        Ok(Self { owners, context, rows, pages, gathered_pages: logical })
    }
    fn extents(&self, rank: usize, sparse: bool, scratch: usize) -> Result<Vec<(&'static str, Tag, usize)>> {
        let o = &self.owners[rank];
        let r = self.rows;
        let stride = o.layout.page_bytes(64, PAGE);
        let n = o.commit_entries*4;
        let mut out = vec![
            ("pool", Tag::kv("kimi-bms-qual/pool"), self.context.pool_pages_per_rank*stride),
            ("gathered", Tag::workspace("kimi-bms-qual/gathered"), self.gathered_pages*stride),
            ("before_logical",Tag::workspace("kimi-bms-qual/commit.before.logical"),n),
            ("before_physical",Tag::workspace("kimi-bms-qual/commit.before.physical"),n),
            ("after_logical",Tag::workspace("kimi-bms-qual/commit.after.logical"),n),
            ("after_physical",Tag::workspace("kimi-bms-qual/commit.after.physical"),n),
            ("slots",Tag::workspace("kimi-bms-qual/slots"),r*8),
            ("qkv",Tag::workspace("kimi-bms-qual/captured_qkv"),r*2112*2),
            ("q_norm",Tag::workspace("kimi-bms-qual/captured_q_norm"),1536*2),
            ("kv_norm",Tag::workspace("kimi-bms-qual/captured_kv_norm"),512*2),
            ("q_resid",Tag::workspace("kimi-bms-qual/q_resid"),r*1536*2),
            ("query",Tag::workspace("kimi-bms-qual/captured_query"),r*96*576*2),
            ("table",Tag::workspace("kimi-bms-qual/table"),if sparse {r*2048*4} else {self.gathered_pages*4}),
            ("lengths",Tag::workspace("kimi-bms-qual/lengths"),if sparse {r*4} else {4}),
            ("offsets",Tag::workspace("kimi-bms-qual/offsets"),if sparse {(r+1)*4} else {8}),
            ("attn",Tag::workspace("kimi-bms-qual/attn"),r*96*512*2),
            ("lse",Tag::workspace("kimi-bms-qual/lse"),r*96*4),
        ];
        let [staging, launch_rows, seal_list, stage_slots] = BMS_EXTENTS;
        out.extend([(staging.0, staging.2, o.staging.bytes()? as usize),
            (launch_rows.0, launch_rows.2, o.launch_rows.bytes()? as usize),
            (seal_list.0, seal_list.2, o.seals.bytes()? as usize),
            (stage_slots.0, stage_slots.2, o.launch_rows.rows*4)]);
        // A dense extend has zero native scratch bytes but still takes the
        // ABI pointer. Alias to a live input for that unused pointer.
        if scratch > 0 {out.push(("scratch",Tag::workspace("kimi-bms-qual/attention_scratch"),scratch));}
        Ok(out)
    }
}

/// The qualification's BMS storage extents, owned by their shared BMS names like serving's.
const BMS_EXTENTS: [(&str, BmsOwner, Tag); 4] = [
    ("staging", BmsOwner::OpenPages, Tag::kv("kimi-bms-qual/staging")),
    ("launch_rows", BmsOwner::LaunchRows, Tag::workspace("kimi-bms-qual/launch_rows")),
    ("seal_list", BmsOwner::SealList, Tag::kv("kimi-bms-qual/seal_list")),
    ("stage_slots", BmsOwner::StagingSlots, Tag::workspace("kimi-bms-qual/staging_slots")),
];

/// Owned layer-local physical allocations and a fixed stream for the entire
/// one-shot unit. On failure both ranks retain storage until stream drain.
struct Rank<'a> {
    stream: Stream<'a>,
    buffers: BTreeMap<&'static str, Allocation<'a>>,
    parity: ParityPrograms<'a>,
    writer: BoundProgram<'a>,
    reader: BoundProgram<'a>,
}
impl Drop for Rank<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("Kimi private BMS qualification"); }
}
impl<'a> Rank<'a> {
    fn b(&self, key: &str) -> Buffer { self.buffers[key].buffer }
    fn upload(&self, key: &str, bytes: &[u8]) -> Result<()> {
        let b = self.b(key);
        ensure!(bytes.len() <= b.bytes, "Kimi BMS private upload extent {key}");
        if bytes.is_empty() { return Ok(()); }
        self.stream.device.run(|| self.stream.device.library.copy_h2d(b, bytes))
    }
    fn commit_metadata(&self, phase: bool, list: &[PageCopy]) -> Result<()> {
        let [logical, physical] = RankUnit::commit_metadata(list);
        self.upload(if phase {"before_logical"} else {"after_logical"}, &logical)?;
        self.upload(if phase {"before_physical"} else {"after_physical"}, &physical)
    }
    fn launch_commit(&self, phase: bool, list: &[PageCopy]) -> Result<()> {
        // SAFETY: actual immutable uploaded lists, owned pool/plane, stream
        // and bounds checked by the plan and ParityPrograms.
        unsafe {self.parity.commit(&self.stream, self.b("gathered"), self.b("pool"),
            self.b(if phase {"before_logical"} else {"after_logical"}),
            self.b(if phase {"before_physical"} else {"after_physical"}), list)}
    }
    fn seal(&self, before: bool, unit: &RankUnit, o: &KimiBmsOwners) -> Result<()> {
        let list = if before { &unit.before } else { &unit.after };
        let count = if before {list.launched} else {list.staged.len()};
        if count == 0 {return Ok(());}
        let b = self.b("seal_list");
        let a = |i: usize| b.ptr.wrapping_byte_add(i * o.seals.entries * 4);
        let bank = self.b("pool");
        let pages = i64::try_from(bank.bytes/o.layout.page_bytes(64,PAGE))?;
        let library = self.stream.device.library;
        self.stream.device.run(|| {
            // SAFETY: the reserved upload is ordered on the same stream
            // as its consumers, and the plan checked each page and slot.
            unsafe {
                library.copy_h2d_reserved(b, &list.bytes, self.stream.raw)?;
                if before {
                    self.parity.seals.seals.from_rows.launch(
                        &[self.b("launch_rows").ptr,bank.ptr,a(2),a(3)],
                        &[Scalar::I64(pages),Scalar::I32(i32::try_from(count)?)],self.stream.raw)?;
                } else {
                    self.parity.seals.seals.staging.launch(
                        &[self.b("staging").ptr,bank.ptr,a(0),a(1)],
                        &[Scalar::I64(crate::shared::bms_kernels::staging_slot_stride(o.staging)?),
                            Scalar::I64(pages),Scalar::I32(i32::try_from(count)?)],self.stream.raw)?;
                }
            }
            Ok(())
        })
    }
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let b = self.b(name);
        let mut out = vec![0; b.bytes];
        self.stream.copy_d2h(&mut out, b)?;
        Ok(out)
    }
}

/// Actual full-arity native packed writer + reader path. Fresh pages start
/// zero, so no history gather or midpage mark restoration is claimed. Both
/// readers await all before-seals/publications; final page is committed
/// only after its read, then sealed from the owner's persistent staging.
fn run(programs: &Programs<'_>, role: &KimiBmsCandidateRole, format: MlaKvLayout,
    capture: &Capture, devices: [i32;2]) -> Result<()> {
    capture.validate()?;
    role.check_linked(programs)?;
    ensure!(devices[0] != devices[1] && role.arch==120, "private Kimi BMS harness requires separate SM120 devices");
    let sparse = capture.selected.is_some();
    let plan = UnitPlan::new(format, capture.rows)?;
    let family = if sparse {"kimik31"} else {"kimik3"};
    let tag = format.program_suffix();
    let writer = format!("{family}_mla_packed_rank_norm{tag}_m4096");
    let reader = if sparse {format!("kimik31_sparse_mla_h96{tag}_m4096")}
        else {format!("kimik3_dense_mla_extend_h96{tag}_m4096")};
    let scratch = usize::try_from(programs.spec(&reader)?.scratch["scratch"])?;
    let library = programs.library();
    let bind = |r:usize| -> Result<_> {
        let device = Device{library,id:devices[r]};
        let info = library.cuda_device_info(device.id)?;
        ensure!(info.compute_capability_major==12 && info.compute_capability_minor==0 && info.integrated==0,
            "Kimi BMS qualification needs actual SM120 RTX");
        device.run(|| library.cuda_enable_peer(devices[1-r]))?;
        let parity = ParityPrograms::bind(device,programs,role,format,sparse)?;
        let (writer,reader) = device.run(|| Ok((programs.bound(&writer,WRITER)?, programs.bound(&reader,READER)?)))?;
        Ok((device,parity,writer,reader))
    };
    // Load both physical roles before either admission sample.
    let bound = [bind(0)?,bind(1)?];
    let streams = [Stream::new_named(bound[0].0,"kimi-bms-qual")?,Stream::new_named(bound[1].0,"kimi-bms-qual")?];
    let mut sealed = [Event::new(bound[0].0)?,Event::new(bound[1].0)?];
    let mut published = [Event::new(bound[0].0)?,Event::new(bound[1].0)?];
    let extents = [plan.extents(0,sparse,scratch)?,plan.extents(1,sparse,scratch)?];
    // This is a single-layer diagnostic allocation gate (not the serving
    // planner). Reconcile the exact named requests with post-module budget.
    for r in 0..2 {
        let required = extents[r].iter().map(|e|e.2).sum::<usize>();
        let (free,_) = bound[r].0.run(|| library.cuda_memory_info())?;
        ensure!(required<=free,"Kimi BMS private rank {r} requires {required} bytes, {free} available");
    }
    let allocate = |r:usize,(device,parity,writer,reader),stream| -> Result<Rank<'_>> {
        let buffers = extents[r].iter().map(|&(name,tag,bytes)| Ok((name,
            match BMS_EXTENTS.iter().find(|extent| extent.0 == name) {
                Some(&(_, owner, _)) => Allocation::bms(device,owner,bytes,tag)?,
                None => Allocation::new(device,bytes,tag)?,
            }))).collect::<Result<_>>()?;
        Ok(Rank{stream,buffers,parity,writer,reader})
    };
    let [b0,b1]=bound;
    let [s0,s1]=streams;
    let ranks=[allocate(0,b0,s0)?,allocate(1,b1,s1)?];
    // Peer copies may be queued before a failing cross-stream wait. Drain
    // BOTH streams before any rank's pool, events or receiver can retire.
    struct Both<'s,'a>([&'s Stream<'a>;2]);
    impl Drop for Both<'_,'_> {
        fn drop(&mut self) { for stream in self.0 {stream.drain_or_abort("Kimi private peer BMS qualification");} }
    }
    let _both=Both([&ranks[0].stream,&ranks[1].stream]);
    let row=plan.rows as i32;
    for (r,rank) in ranks.iter().enumerate() {
        let unit=&plan.context.ranks[r];
        // Initialization, NOT synthetic numerical evidence: no stale page,
        // scale header, tail row or persistent staging is legal.
        for name in ["pool","gathered","staging"] {
            rank.upload(name,&vec![0;rank.b(name).bytes])?;
        }
        rank.upload("qkv",&capture.qkv)?;
        rank.upload("q_norm",&capture.q_norm)?;
        rank.upload("kv_norm",&capture.kv_norm)?;
        rank.upload("query",&capture.query)?;
        rank.upload("slots",&i64_bytes(0..i64::from(row)))?;
        rank.upload("stage_slots",&i32_bytes(unit.staging_slots.iter().copied()))?;
        if let Some((indices,lengths))=&capture.selected {
            rank.upload("table",&i32_bytes(indices.iter().copied()))?;
            rank.upload("lengths",&i32_bytes(lengths.iter().copied()))?;
            rank.upload("offsets",&i32_bytes(0..=row))?;
        } else {
            rank.upload("table",&i32_bytes(0..plan.gathered_pages as i32))?;
            rank.upload("lengths",&i32_bytes([row]))?;
            rank.upload("offsets",&i32_bytes([0,row]))?;
        }
        rank.commit_metadata(true,&unit.commit_before)?;
        rank.commit_metadata(false,&unit.commit_after)?;
        rank.stream.device.run(||unsafe {library.reserve_h2d_ordered(rank.b("seal_list"),rank.stream.raw)})?;
    }
    for (r,rank) in ranks.iter().enumerate() {
        let o=&plan.owners[r];
        let args=["qkv","q_norm","kv_norm","slots","q_resid","gathered","staging","stage_slots","launch_rows"];
        let ptrs=args.map(|k|rank.b(k).ptr);
        let [stage, launch]=crate::shared::bms_kernels::writer_scalars(o.staging,true)?;
        // SAFETY: actual capture and every operand's extent, exact private
        // program role, full initialized pages and stage slots checked above.
        rank.stream.device.run(||unsafe {rank.writer.launch(&ptrs,&[Scalar::I32(row),stage,launch],rank.stream.raw)})?;
        rank.launch_commit(true,&plan.context.ranks[r].commit_before)?;
        rank.seal(true,&plan.context.ranks[r],o)?;
    }
    // SAFETY: both ranks' actual commits/seals above precede publication;
    // both reader streams wait and all owned buffers outlive completion.
    unsafe {plan.context.publish_before([&ranks[0].stream,&ranks[1].stream],
        ranks.each_ref().map(|r|r.b("pool")),ranks.each_ref().map(|r|r.b("gathered")),&mut sealed,&mut published)?;}
    for (r,rank) in ranks.iter().enumerate() {
        let unused = if scratch>0 {rank.b("scratch")} else {rank.b("query")};
        let args=["query","gathered","table","lengths","offsets","attn","lse"];
        let ptrs=args.into_iter().map(|k|rank.b(k).ptr).chain([unused.ptr]).collect::<Vec<_>>();
        let (batch,width,splits)=if sparse {(row,2048,16)}else{(1,plan.gathered_pages as i64,1)};
        // SAFETY: fixed prefill reader for this family, causal table validated,
        // exact pointer and scalar ABI, ordered publications.
        rank.stream.device.run(||unsafe {rank.reader.launch(&ptrs,&[Scalar::I32(row),Scalar::I32(batch),
            Scalar::I64(width),Scalar::I32(splits)],rank.stream.raw)})?;
        // No zero-tail copy is needed: the fresh plane was zeroed, and the
        // writer touches just the admitted rows. The final page stays open
        // until its own last query consumes it.
        rank.launch_commit(false,&plan.context.ranks[r].commit_after)?;
        rank.seal(false,&plan.context.ranks[r],&plan.owners[r])?;
    }
    for rank in &ranks {rank.stream.drain()?;}
    for name in ["attn","lse","q_resid","gathered"] {
        let a=ranks[0].read(name)?;
        ensure!(a==ranks[1].read(name)?,"Kimi BMS private paired {name} differs");
        if name=="q_resid" {
            ensure!(a==capture.q_resid,"Kimi BMS fused writer changed real FP8-KV normalized Q residual");
        }
    }
    // Check whole before-sealed pages including headers against compact
    // owner storage; final staged seal happens after read and is distinct.
    let gathered=ranks[0].read("gathered")?;
    let banks=[ranks[0].read("pool")?,ranks[1].read("pool")?];
    for (r,from,to,n) in plan.context.publication_spans(banks.each_ref().map(Vec::len),[gathered.len();2])? {
        ensure!(banks[r][from..from+n]==gathered[to..to+n],"Kimi BMS private sealed page differs from publication");
    }
    // The final page was read open on BOTH ranks. A partial final page
    // must be committed whole, including untouched zero tail and headers.
    // A full final page was sealed later on its owner; sealing modifies
    // latent content but may never change its RoPE payload or scale pair.
    let page=format.bms_page(64,PAGE).context("Kimi BMS private page layout")?;
    let stride=page.stride();
    let end_page=(plan.rows-1)/PAGE;
    let id=plan.pages[end_page] as usize;
    let open=&gathered[end_page*stride..(end_page+1)*stride];
    let bank=&banks[id%2][(id>>1)*stride..((id>>1)+1)*stride];
    ensure!(open[PAGE*page.record..].iter().all(|&b|b==0),"Kimi BMS private final page was read with a nonzero header");
    if plan.rows%PAGE!=0 {
        ensure!(bank==open && open[(plan.rows%PAGE)*page.record..].iter().all(|&b|b==0),
            "Kimi BMS private partial final page or zero tail differs");
    } else {
        let record=format.int().context("Kimi BMS private int record")?.record_for(512);
        for row in 0..PAGE {
            for field in [record.rope_payload,record.rope_pair] {
                let first=row*page.record+field.offset;
                ensure!(open[first..first+field.bytes]==bank[first..first+field.bytes],
                    "Kimi BMS private final staged seal modified RoPE");
            }
        }
    }
    Ok(())
}

#[test]
fn private_unit_allocates_exact_named_staging_and_full_pages() -> Result<()> {
    for &format in MlaKvLayout::BMS {
        for rows in [1,64,65,128,129,4096] {
            let p=UnitPlan::new(format,rows)?;
            let stride=format.page_bytes(64,64);
            assert_eq!(p.pages.len(),rows.div_ceil(64));
            let expected=p.pages.len().next_multiple_of(2)/2;
            for rank in 0..2 {
                let ext=p.extents(rank,false,0)?;
                let sizes=ext.iter().map(|&(n,_,bytes)|(n,bytes)).collect::<BTreeMap<_,_>>();
                assert_eq!(sizes.len(),ext.len());
                assert_eq!(sizes["pool"],expected*stride);
                assert_eq!(sizes["gathered"],p.pages.len()*stride);
                assert_eq!(sizes["staging"],65536);
                assert_eq!(sizes["launch_rows"],rows.max(64)*1024);
                assert_eq!(sizes["seal_list"],p.owners[rank].seals.bytes()? as usize);
                assert_eq!(sizes["stage_slots"],p.owners[rank].metadata.view("staging_slots.0").unwrap().bytes());
                assert_eq!(sizes["before_logical"],p.owners[rank].metadata.view("commit.before.logical.0").unwrap().bytes());
                assert!(sizes.values().all(|&n|n>0));
                assert_eq!(p.context.ranks[rank].commit_before.len()+p.context.ranks[rank].commit_after.len(),
                    (0..p.pages.len()).filter(|i|i%2==rank).count());
            }
        }
    }
    assert!(UnitPlan::new(MlaKvLayout::Fp8,64).is_err());
    assert!(UnitPlan::new(MlaKvLayout::I4m,4097).is_err());
    Ok(())
}

/// A real, checksum-described projected-layer capture from the corresponding
/// checkpoint. No reference arrays are generated in the diagnostic.
#[test]
#[ignore = "requires operator-authorized dual RTX, sealed canonical native role, and real captured layer tensors"]
fn native_private_fresh_bms_prefill() -> Result<()> {
    use sha2::{Digest,Sha256};
    use std::{fs,path::PathBuf};
    let d=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE")?);
    let meta:serde_json::Value=serde_json::from_slice(&fs::read(d.join("capture.json"))?)?;
    ensure!(meta["schema"]==2 && meta["checkpoint"].as_str().is_some_and(|s|!s.is_empty())
        && meta["checkpoint_revision"].as_str().is_some_and(|s|!s.is_empty())
        && meta["layer"]==3 && meta["start"]==0,"Kimi BMS real capture identity");
    super::capture::validate_capture_receipt(&d,&meta)?;
    // This is an H96 private diagnostic reconstructed from actual H48 Context
    // query stripes, not the route-matched production H48 reader or a G9 restore.
    eprintln!("Kimi BMS private H96 diagnostic (actual H48x2 rowwise query); not route-matched H48/G9");
    let read=|name:&str| -> Result<Vec<u8>> {
        let bytes=fs::read(d.join(name))?;
        let hash=format!("{:x}",Sha256::digest(&bytes));
        ensure!(meta["sha256"][name]==hash,"Kimi BMS capture checksum {name}");
        Ok(bytes)
    };
    let i32s=|name:&str| -> Result<Vec<i32>> {
        let b=read(name)?;
        ensure!(b.len()%4==0,"Kimi BMS capture i32 extent");
        Ok(b.chunks_exact(4).map(|b|i32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let selected=match meta["family"].as_str() {
        Some("kimik3")=>None,
        Some("kimik31")=>Some((i32s("indices.i32le")?,i32s("lengths.i32le")?)),
        _=>anyhow::bail!("Kimi BMS capture family"),
    };
    let capture=Capture{
        rows:usize::try_from(meta["rows"].as_u64().context("capture rows")?)?,
        qkv:read("packed_qkv.bf16")?, q_norm:read("q_norm.bf16")?,
        kv_norm:read("kv_norm.bf16")?,query:read("query.bf16")?,
        q_resid:read("q_resid.bf16")?,selected,
    };
    let manifest_path=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CANONICAL_MANIFEST")?);
    let manifest_bytes=fs::read(&manifest_path)?;
    ensure!(meta["provenance"]["native_manifest_sha256"]==format!("{:x}",Sha256::digest(&manifest_bytes)),
        "Kimi BMS capture/replay native manifest differs");
    let manifest:serde_json::Value=serde_json::from_slice(&manifest_bytes)?;
    let lock:serde_json::Value=serde_json::from_str(include_str!("../../../../../../../third_party/sparkinfer.lock.json"))?;
    let role=KimiBmsCandidateRole::check_canonical(&manifest,lock["revision"].as_str().context("native pin")?,
        lock["source_tree_sha256"].as_str().context("native source hash")?)?;
    let lib_path=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CANONICAL_LIBRARY")?);
    let library=cuteafd_ffi::test_support::load_sealed_library(&lib_path)?;
    let programs=library.programs()?.with_manifest(&manifest_path)?;
    for &format in MlaKvLayout::BMS {run(&programs,&role,format,&capture,[0,1])?;}
    Ok(())
}
