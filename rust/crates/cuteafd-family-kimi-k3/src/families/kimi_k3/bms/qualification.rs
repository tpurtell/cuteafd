//! Private one-layer native replay of a fresh call and a two-call continuation.
//! Resume directly or after a pinned host round trip of the compact open
//! page and live staging. No full prefix mark, graph or serving admission.
use crate::shared::{prefill_pipeline::{FfnRoute, PrefillHooks, Unit, run_prefill_units}, prefix::view};
use super::*;
use crate::shared::memory::{BmsOwner, Tag, device::{Allocation, Device, Event, Stream}};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::{BoundProgram, Programs, Scalar}};
use cuteafd_core::PhysicalKvLayout;
use cuteafd_loader_kimi_k3::families::kimi_k3::records::KimiBmsCandidateRole;
use std::{collections::BTreeMap, rc::Rc};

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

struct Call {
    units: Vec<Unit>,
    contexts: Vec<ContextUnit>,
}

impl Call {
    fn run(&self, mut submit: impl FnMut(usize, &ContextUnit) -> Result<()>) -> Result<()> {
        // Only the captured attention layer exists in this diagnostic.
        struct Layer<F>(F);
        impl<F: FnMut(&Unit) -> Result<()>> PrefillHooks for Layer<F> {
            type Ticket = ();
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Local }
            fn begin_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn attention(&mut self, _: usize, unit: &Unit) -> Result<()> { (self.0)(unit) }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { unreachable!() }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { unreachable!() }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
        }
        let mut layer = Layer(|unit: &Unit| submit(unit.index, &self.contexts[unit.index]));
        run_prefill_units(&mut layer, &self.units, 1)
    }
}

struct UnitPlan {
    owners: [KimiBmsOwners; 2],
    calls: Vec<Call>,
    rows: usize,
    pages: Vec<u32>,
    gathered_pages: usize,
}
impl UnitPlan {
    fn new(format: MlaKvLayout, rows: usize, resume: Option<usize>) -> Result<Self> {
        ensure!((1..=4096).contains(&rows), "Kimi BMS qualification capture extent");
        let logical = rows.div_ceil(PAGE);
        let physical = logical.next_multiple_of(2);
        let mut pool = RefPagePool::parity(physical, PAGE, 0);
        // RefPagePool consumes logical page positions, not token positions.
        let pages = pool.alloc_for(0..logical)?;
        let mut ranges = vec![0..rows];
        let mut banks = 1;
        if let Some(start) = resume {
            ensure!(0 < start && start < rows, "Kimi BMS expected two nonempty calls");
            ranges = vec![0..start, start..rows];
            banks += usize::from(start % PAGE != 0 && start.next_multiple_of(PAGE) < rows);
        }
        let owner = |rank| KimiBmsOwners::new(format, rank, vec![0], 1, 0, 64,
            rows.max(64), banks, true)?.context("Kimi BMS private owner");
        let owners = [owner(0)?, owner(1)?];
        let calls = ranges.into_iter().map(|range| {
            let sequence = SequenceRows { slot: 0, start: range.start, rows: range.len(), pages: &pages };
            let call = ContextUnit::plan_call(format, [&owners[0], &owners[1]], &sequence, &pool, 1, 1)?;
            let (units, contexts) = call.into_iter().unzip();
            Ok(Call { units, contexts })
        }).collect::<Result<_>>()?;
        Ok(Self { owners, calls, rows, pages, gathered_pages: logical })
    }
    // An aligned seed seals its final page *after* attention. Both gathered
    // planes still hold open records. Publish that compact page before reuse.
    fn aligned_seed_span(&self) -> Result<(usize, usize, usize, usize)> {
        let seed = &self.calls[0].contexts[0];
        let logical = (seed.rows.end - 1) / PAGE;
        let rank = logical % 2;
        let unit = seed.rank(rank)?;
        let physical = (self.pages[logical] >> 1) as usize;
        ensure!(seed.rows.end % PAGE == 0 && physical < seed.pool_pages_per_rank
            && logical < self.gathered_pages && unit.after.staged == [physical as i32]
            && unit.commit_after.len() == 1 && unit.commit_after[0].logical == logical as i32
            && unit.commit_after[0].physical == physical as i32, "Kimi BMS missing sealed seed page");
        let stride = seed.format.page_bytes(64, PAGE);
        Ok((rank, physical * stride, logical * stride, stride))
    }
    fn extents(&self, rank: usize, sparse: bool, scratch: usize) -> Result<Vec<(&'static str, Tag, usize)>> {
        let o = &self.owners[rank];
        let r = self.rows;
        let stride = o.layout.page_bytes(64, PAGE);
        let n = o.commit_entries*4*o.metadata_banks;
        let mut out = vec![
            ("pool", Tag::kv("kimi-bms-qual/pool"), self.calls[0].contexts[0].pool_pages_per_rank*stride),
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
            (stage_slots.0, stage_slots.2, o.launch_rows.rows*4*o.metadata_banks)]);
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
/// capture replay. On failure both ranks retain storage until stream drain.
struct Rank<'a> {
    stream: Stream<'a>,
    buffers: BTreeMap<&'static str, Rc<Allocation<'a>>>,
    writer: ContextWriter<'a>,
    reader: BoundProgram<'a>,
}
impl Drop for Rank<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("Kimi private BMS qualification"); }
}
impl<'a> Rank<'a> {
    fn b(&self, key: &str) -> Buffer { self.buffers[key].buffer }
    fn upload(&self, key: &str, bytes: &[u8]) -> Result<()> {
        self.upload_view(self.b(key), bytes)
    }
    fn upload_view(&self, b: Buffer, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() <= b.bytes, "Kimi BMS private upload extent");
        if bytes.is_empty() { return Ok(()); }
        // SAFETY: the paired guard retains every allocation until both streams
        // drain. Reuse of diagnostic upload scratch follows its prior reader
        // on this rank's stream, including across the resumed page boundary.
        self.stream.device.run(|| unsafe {
            self.stream.device.library.copy_h2d_ordered(b, bytes, self.stream.raw)
        })
    }
    fn stage_metadata(&self, inputs: &mut WriterInputs, unit: &RankUnit, bank: usize, banks: usize) -> Result<()> {
        // A unit keeps its metadata bank even after its wave slot is recycled.
        // Across calls, ordered uploads wait for the previous bank's readers.
        ensure!(bank < banks, "Kimi BMS metadata bank exceeds admission");
        let upload = |target: &mut Buffer, bytes: &[u8]| {
            let stride = target.bytes / banks;
            *target = view(*target, bank * stride, stride)?;
            self.upload_view(*target, bytes)
        };
        upload(&mut inputs.staging_slots, &i32_bytes(unit.staging_slots.iter().copied()))?;
        for (pair, list) in [(&mut inputs.before, &unit.commit_before), (&mut inputs.after, &unit.commit_after)] {
            for (target, bytes) in pair.iter_mut().zip(RankUnit::commit_metadata(list)) {
                upload(target, &bytes)?;
            }
        }
        Ok(())
    }
    fn writer_inputs(&self) -> WriterInputs { writer_inputs(|name| self.b(name)) }
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let b = self.b(name);
        let mut out = vec![0; b.bytes];
        self.stream.copy_d2h(&mut out, b)?;
        Ok(out)
    }
}

fn writer_inputs(b: impl Fn(&str) -> Buffer) -> WriterInputs {
    WriterInputs { projection: WriterProjection::Packed(b("qkv")), q_norm: b("q_norm"), kv_norm: b("kv_norm"),
        slots: b("slots"), q_resid: b("q_resid"), gathered: b("gathered"),
        staging_slots: b("stage_slots"), before: [b("before_logical"), b("before_physical")],
        after: [b("after_logical"), b("after_physical")] }
}

/// Compare persistent bytes only. Rows in the seed see an open page even
/// when the uninterrupted call would have sealed it before attention.
struct State {
    banks: [Vec<u8>; 2],
    live_staging: Vec<u8>,
}

/// The sealed history stays resident. Spill only the physical owner of
/// the open page, including its header and the live BF16 staging prefix.
fn spill_open(ranks: &[Rank<'_>; 2], plan: &UnitPlan, start: usize) -> Result<()> {
    use crate::shared::prefix::{CudaCopyEngine, cuda_copy::range};
    use cuteafd_hostcache::{copy::{CopyEngine, Stream as CopyStream}, pool::{Class, Layout, SlabPool}};

    ensure!(start % PAGE != 0, "Kimi BMS aligned seed has no open page to spill");
    // The seed can have peer reads outstanding on either compute stream.
    for rank in ranks { rank.stream.drain()?; }
    let id = plan.pages[start / PAGE] as usize;
    let rank = &ranks[id % 2];
    let owner = &plan.owners[id % 2];
    let stride = owner.layout.page_bytes(64, PAGE);
    let live = start % PAGE * owner.staging.channels * 2;
    let buffers = [view(rank.b("pool"), (id >> 1) * stride, stride)?,
        view(rank.b("staging"), 0, live)?];
    // Keep the owners in the copy engine even on an exceptional DMA drain.
    let mut engine = CudaCopyEngine::registered_owned(rank.stream.device.library,
        vec![rank.buffers["pool"].clone(), rank.buffers["staging"].clone()])?;
    let chunk = stride.max(live);
    let mut pool = SlabPool::new(2 * chunk as u64, chunk, Layout::family(stride, live, 0), &mut engine)?;
    let page = pool.take(Class::Page)?;
    let tail = pool.take(Class::Tail)?;
    let copies = [(range(buffers[0]), pool.location(page)), (range(buffers[1]), pool.location(tail))];
    let read = |buffer: Buffer| -> Result<Vec<u8>> {
        let mut bytes = vec![0; buffer.bytes];
        rank.stream.copy_d2h(&mut bytes, buffer)?;
        Ok(bytes)
    };
    let before = [read(buffers[0])?, read(buffers[1])?];
    engine.d2h_many(CopyStream::Store, &copies)?;
    engine.synchronize(CopyStream::Store)?;
    for (buffer, bytes) in buffers.into_iter().zip(&before) {
        rank.upload_view(buffer, &bytes.iter().map(|b| !b).collect::<Vec<_>>())?;
    }
    rank.stream.drain()?;
    engine.h2d_many(CopyStream::Restore, &copies.map(|(device, host)| (host, device)))?;
    engine.synchronize(CopyStream::Restore)?;
    for (buffer, bytes) in buffers.into_iter().zip(before) {
        ensure!(read(buffer)? == bytes, "Kimi BMS host restore differs at row {start}, page {id}");
    }
    pool.release_all(&mut engine)
}

#[derive(Clone, Copy, Debug)]
enum Resume { Device, Host }

fn run<'a>(programs: &Programs<'a>, role: &KimiBmsCandidateRole, format: MlaKvLayout,
    capture: &Capture, devices: [i32;2], rows: usize, resume: Option<(usize, Resume)>) -> Result<State> {
    ensure!(rows <= capture.rows, "Kimi BMS replay exceeds capture");
    role.check_linked(programs)?;
    ensure!(devices[0] != devices[1] && role.arch==120, "private Kimi BMS harness requires separate SM120 devices");
    let sparse = capture.selected.is_some();
    let plan = UnitPlan::new(format, rows, resume.map(|(start, _)| start))?;
    let tag = format.program_suffix();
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
        let reader = device.run(|| programs.bound(&reader,READER))?;
        Ok((device,parity,reader))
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
    let allocate = |r:usize,(device,parity,reader): (Device<'a>,ParityBinding<'a>,BoundProgram<'a>),stream: Stream<'a>| -> Result<Rank<'a>> {
        let buffers: BTreeMap<_, Rc<Allocation>> = extents[r].iter().map(|&(name,tag,bytes)| Ok((name,
            Rc::new(match BMS_EXTENTS.iter().find(|extent| extent.0 == name) {
                Some(&(_, owner, _)) => Allocation::bms(device,owner,bytes,tag)?,
                None => Allocation::new(device,bytes,tag)?,
            })))).collect::<Result<_>>()?;
        // SAFETY: the rank owns these exact single-layer buffers and stream
        // through both the local drain and the paired peer-copy drain.
        let writer = unsafe { parity.attach(&stream, &plan.owners[r], buffers["staging"].buffer,
            buffers["launch_rows"].buffer, buffers["seal_list"].buffer, &[(0, buffers["pool"].buffer)])? };
        Ok(Rank{stream,buffers,writer,reader})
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
    for rank in &ranks {
        for name in ["pool","gathered","staging"] {
            rank.upload(name,&vec![0;rank.b(name).bytes])?;
        }
        rank.upload("q_norm",&capture.q_norm)?;
        rank.upload("kv_norm",&capture.kv_norm)?;
    }
    let mut aligned = None;
    for (index, call) in plan.calls.iter().enumerate() {
        if let (1, Some((start, Resume::Device))) = (index, resume) {
            if start % PAGE == 0 {
                let seed = &plan.calls[0].contexts[0];
                let streams = ranks.each_ref().map(|r| &r.stream);
                let banks = ranks.each_ref().map(|r| r.b("pool"));
                let gathered = ranks.each_ref().map(|r| r.b("gathered"));
                seed.check_publication(streams, banks, gathered, &sealed, &published)?;
                let span = plan.aligned_seed_span()?;
                // SAFETY: checked full-page span and backing, both seals queued.
                // The paired guard retains the owners until both streams drain.
                unsafe { seed.copy_pages(&[span], streams, banks, gathered, &mut sealed, &mut published)?; }
                aligned = Some(span);
            }
        }
        if let (1, Some((start, Resume::Host))) = (index, resume) {
            spill_open(&ranks, &plan, start)?;
        }
        call.run(|bank, context| {
            let rows = &context.rows;
            let row = i32::try_from(rows.len())?;
            let mut inputs = ranks.each_ref().map(Rank::writer_inputs);
            for (r,rank) in ranks.iter().enumerate() {
                let unit = &context.ranks[r];
                if rows.start % PAGE != 0 {
                    // Discard both gathered copies of the open page. A stale
                    // seed buffer must not mask a missing owner transfer.
                    let stride = format.page_bytes(64, PAGE);
                    let page = view(rank.b("gathered"), rows.start / PAGE * stride, stride)?;
                    // SAFETY: ordered after seed use and before both ranks'
                    // page copies. The paired guard retains the backing.
                    rank.stream.device.run(|| unsafe {
                        library.cuda_zero_bytes_async(page, stride, rank.stream.raw)
                    })?;
                }
                let slice = |width| rows.start * width..rows.end * width;
                rank.upload("qkv", &capture.qkv[slice(2112*2)])?;
                rank.upload("query", &capture.query[slice(96*576*2)])?;
                rank.upload("slots", &i64_bytes(rows.start as i64..rows.end as i64))?;
                rank.stage_metadata(&mut inputs[r], unit, bank, plan.owners[r].metadata_banks)?;
                if let Some((indices,lengths)) = &capture.selected {
                    rank.upload("table", &i32_bytes(indices[slice(2048)].iter().copied()))?;
                    rank.upload("lengths", &i32_bytes(lengths[rows.clone()].iter().copied()))?;
                    rank.upload("offsets", &i32_bytes(0..=row))?;
                } else {
                    rank.upload("table", &i32_bytes(0..plan.gathered_pages as i32))?;
                    rank.upload("lengths", &i32_bytes([i32::try_from(rows.end)?]))?;
                    rank.upload("offsets", &i32_bytes([0,row]))?;
                }
                inputs[r].q_resid = view(rank.b("q_resid"), rows.start*1536*2, rows.len()*1536*2)?;
            }
            let attend = |r: usize| -> Result<()> {
                let rank = &ranks[r];
                let unused = if scratch>0 {rank.b("scratch")} else {rank.b("query")};
                let output = |name, width| view(rank.b(name), rows.start*width, rows.len()*width);
                let ptrs = [rank.b("query"),rank.b("gathered"),rank.b("table"),rank.b("lengths"),
                    rank.b("offsets"),output("attn",96*512*2)?,output("lse",96*4)?,unused].map(|b| b.ptr);
                let (batch,width,splits)=if sparse {(row,2048,16)}else{(1,plan.gathered_pages as i64,1)};
                // SAFETY: causal tables retain absolute key positions while
                // query offsets and output views describe only this launch.
                rank.stream.device.run(||unsafe {rank.reader.launch(&ptrs,&[Scalar::I32(row),Scalar::I32(batch),
                    Scalar::I64(width),Scalar::I32(splits)],rank.stream.raw)})?;
                Ok(())
            };
            // SAFETY: sealed history remains in the same gathered planes.
            // The paired guard drains both streams before releasing storage.
            unsafe { context.execute_layer(0, ranks.each_ref().map(|r| &r.writer),
                ranks.each_ref().map(|r| &r.stream), inputs, &mut sealed, &mut published, false, attend) }
        })?;
    }
    for rank in &ranks {rank.stream.drain()?;}
    for name in ["attn","lse","q_resid","gathered"] {
        let a=ranks[0].read(name)?;
        ensure!(a==ranks[1].read(name)?,"Kimi BMS private paired {name} differs");
        if name=="q_resid" {
            ensure!(a==capture.q_resid[..plan.rows*1536*2],"Kimi BMS fused writer changed real FP8-KV normalized Q residual");
        }
    }
    // Check whole before-sealed pages including headers against compact
    // owner storage; final staged seal happens after read and is distinct.
    let gathered=ranks[0].read("gathered")?;
    let banks=[ranks[0].read("pool")?,ranks[1].read("pool")?];
    if let Some((r, from, to, n)) = aligned {
        ensure!(banks[r][from..from+n] == gathered[to..to+n], "Kimi BMS stale aligned seed page");
    }
    for context in plan.calls.iter().flat_map(|call| &call.contexts) {
        for (r,from,to,n) in context.publication_spans(banks.each_ref().map(Vec::len),[gathered.len();2])? {
            ensure!(banks[r][from..from+n]==gathered[to..to+n],"Kimi BMS private sealed page differs from publication");
        }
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
    let mut live_staging = ranks[id%2].read("staging")?;
    let live_bytes = plan.rows % PAGE * plan.owners[id%2].staging.channels * 2;
    ensure!(live_bytes <= live_staging.len(), "Kimi BMS incomplete live staging");
    live_staging.truncate(live_bytes);
    Ok(State { banks, live_staging })
}

#[test]
fn private_continuation_dispatches_absolute_capture_rows_on_each_owner() -> Result<()> {
    for &format in MlaKvLayout::BMS {
        for rank in 0..2 {
            let end = (rank+1)*PAGE;
            let aligned = UnitPlan::new(format, end + PAGE + 1, Some(end))?;
            assert_eq!(aligned.owners[rank].metadata_banks, 1);
            assert_eq!(aligned.calls[1].contexts.len(), 1);
            let next = &aligned.calls[1].contexts[0];
            assert_eq!(next.rows, end..end + PAGE + 1);
            assert!(next.resumed_span(0)?.is_none());
            let stride = format.page_bytes(64, PAGE);
            assert_eq!(aligned.aligned_seed_span()?, (rank, 0, rank * stride, stride));
            for (start, rows) in [(end-PAGE+13, end-1), (end-1, end), (end-1, end+1)] {
                let plan = UnitPlan::new(format, rows, Some(start))?;
                let banks = 1 + usize::from(rows > end);
                let extents = plan.extents(rank, true, 0)?;
                let size = |key| extents.iter().find(|e| e.0 == key).unwrap().2;
                assert_eq!(size("stage_slots"), rows.max(PAGE) * 4 * banks);
                assert_eq!(size("before_logical"), plan.owners[rank].commit_entries * 4 * banks);
                let mut dispatched = Vec::new();
                for call in &plan.calls {
                    call.run(|_, context| {
                        dispatched.push(context.rows.clone());
                        if context.rows.start == start {
                            let owner = context.rank(rank)?;
                            assert_eq!(owner.staging_slots, vec![0; end.min(rows) - start]);
                            assert_eq!(owner.before.staged.len(), usize::from(rows > end));
                            assert_eq!(owner.after.staged.len(), usize::from(rows == end));
                        }
                        Ok(())
                    })?;
                }
                let mut expected = vec![0..start, start..end.min(rows)];
                if rows > end { expected.push(end..rows); }
                assert_eq!(dispatched, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn private_unit_writer_checks_live_operands_before_dispatch() -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    // Match native projected-core descriptors. The lifetime fixture defaults to flags=1.
    fixture.configure_device_flags(&library, 0)?;
    for &format in MlaKvLayout::BMS {
        let plan = UnitPlan::new(format, 129, None)?;
        let device = Device { library: &library, id: 0 };
        let buffers = plan.extents(0, false, 0)?.into_iter()
            .filter(|(name, _, _)| !BMS_EXTENTS.iter().any(|&e| e.0 == *name))
            .map(|(name, tag, bytes)| Ok((name, Allocation::new(device, bytes, tag)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let bank = buffers["pool"].buffer;
        let validate = |inputs| plan.calls[0].contexts[0].check_inputs(0, 0, bank, inputs);
        // The staging-slot array is separately owned in an actual lane.
        let slots = Allocation::bms(device, BmsOwner::StagingSlots, 129*4, BMS_EXTENTS[3].2)?;
        let inputs = writer_inputs(|name| if name == "stage_slots" { slots.buffer } else { buffers[name].buffer });
        validate(inputs)?;
        let scratch = Allocation::new(device, 4096*2112*2, Tag::workspace("kimi-qual/split-projection-scratch"))?;
        for kv_stride in [576, 640] {
            let split = |stride, kv_a, scratch| WriterInputs {
                projection: WriterProjection::Split { q_a: buffers["qkv"].buffer, kv_a,
                    kv_stride: stride, scratch }, ..inputs
            };
            let kv = view(buffers["query"].buffer, 0, 129*kv_stride*2)?;
            validate(split(kv_stride, kv, scratch.buffer))?;
            assert!(validate(split(608, kv, scratch.buffer)).is_err());
            assert!(validate(split(kv_stride, Buffer { flags: 1, ..kv }, scratch.buffer)).is_err());
            assert!(validate(split(kv_stride, Buffer { bytes: kv.bytes-1, ..kv }, scratch.buffer)).is_err());
            assert!(validate(split(kv_stride, kv, Buffer { bytes: scratch.buffer.bytes-1, ..scratch.buffer })).is_err());
            assert!(validate(split(kv_stride, kv, Buffer { ptr: kv.ptr, ..scratch.buffer })).is_err());
        }
        let mut short = inputs;
        let mut qkv = buffers["qkv"].buffer;
        qkv.bytes -= 1;
        short.projection = WriterProjection::Packed(qkv);
        assert!(validate(short).is_err());
        short = inputs;
        short.gathered.bytes = 129 * format.record_bytes();
        assert!(validate(short).is_err());
        short = inputs;
        short.after[1].bytes = 0;
        assert!(validate(short).is_err());
        assert!(plan.calls[0].contexts[0].check_inputs(0, 1, bank, inputs).is_err());
    }
    Ok(())
}

#[test]
fn private_unit_allocates_exact_named_staging_and_full_pages() -> Result<()> {
    for &format in MlaKvLayout::BMS {
        for rows in [1,64,65,128,129,4096] {
            let p=UnitPlan::new(format, rows, None)?;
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
                assert_eq!(p.calls[0].contexts[0].ranks[rank].commit_before.len()+p.calls[0].contexts[0].ranks[rank].commit_after.len(),
                    (0..p.pages.len()).filter(|i|i%2==rank).count());
            }
        }
    }
    assert!(UnitPlan::new(MlaKvLayout::Fp8, 64, None).is_err());
    assert!(UnitPlan::new(MlaKvLayout::I4m, 4097, None).is_err());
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
    capture.validate()?;
    for &format in MlaKvLayout::BMS {
        let replay = |rows, start| run(&programs, &role, format, &capture, [0, 1], rows, start);
        let compare = |fresh: &State, rows: usize, start: usize| -> Result<()> {
            // Only mid-page splits have live state to spill.
            let host = (start % PAGE != 0).then_some(Resume::Host);
            for source in std::iter::once(Resume::Device).chain(host) {
                let resumed = replay(rows, Some((start, source)))?;
                for rank in 0..2 {
                    ensure!(fresh.banks[rank] == resumed.banks[rank],
                        "Kimi BMS {format:?} compact bank {rank} differs after {source:?} resume for {start}..{rows}");
                }
                ensure!(fresh.live_staging == resumed.live_staging,
                    "Kimi BMS {format:?} live staging differs after {source:?} resume for {start}..{rows}");
            }
            Ok(())
        };
        let fresh = replay(capture.rows, None)?;
        for end in [PAGE, 2 * PAGE] {
            if end < capture.rows {
                compare(&fresh, capture.rows, end)?;
            }
            if end <= capture.rows {
                compare(&fresh, capture.rows, end - 1)?;
            }
            // Keep the resumed page open on each parity owner. Compare all
            // 13 inherited and 50 appended BF16 rows before a seal can
            // discard them. Both dense and sparse captures are causal.
            let rows = end - 1;
            if rows <= capture.rows {
                let start = end - PAGE + 13;
                if rows == capture.rows {
                    compare(&fresh, rows, start)?;
                } else {
                    compare(&replay(rows, None)?, rows, start)?;
                }
            }
        }
    }
    Ok(())
}
