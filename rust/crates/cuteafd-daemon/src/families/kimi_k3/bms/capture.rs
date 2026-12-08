//! Test-only capture of real FP8-KV Kimi Context fresh-layer operands. No
//! serving activation, approximation of projections, or synthetic tensors.
use anyhow::{ensure, Context, Result};
use crate::shared::memory::device::Stream;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use serde_json::{json, Value};
use sha2::{Digest,Sha256};
use std::{cell::RefCell, collections::{BTreeMap,BTreeSet}, fs, io::Write, path::{Path,PathBuf}};

const ROWS: &[usize] = &[1,63,64,65,128,129,4096];
const CHUNK: usize = 16*1024*1024;

struct Session {
    root: PathBuf,
    packet: Value,
    rows: usize,
    receipts: [Option<Value>;2],
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

pub(in super::super) fn armed(layer:usize, rank:usize, rows:usize) -> Result<bool> {
    SESSION.with(|s| {
        let s=s.borrow();
        let Some(s)=s.as_ref() else {return Ok(false)};
        if s.packet["layer"].as_u64()!=Some(layer as u64) {return Ok(false);}
        ensure!(rank<2 && rows==s.rows && s.receipts[rank].is_none(),
            "Kimi capture must see exactly one fresh unit on each rank");
        Ok(true)
    })
}

/// Captured immediately before the actual gathered reader, after packed rank
/// norm and query projection. For K3.1, after all index merge chunks. All are
/// views of the existing lane/weight owners, not replacement allocations.
pub(in super::super) struct Operands {
    pub packed:Buffer,
    pub q_norm:Buffer,
    pub kv_norm:Buffer,
    pub query:Buffer,
    pub q_resid:Buffer,
    pub slots:Buffer,
    pub selection:Option<(Buffer,Buffer)>,
    pub route:&'static str,
    pub kv_stride:usize,
}

fn extent(buffer:Buffer, bytes:usize, stream:&Stream<'_>) -> Result<Buffer> {
    ensure!(buffer.device_id==stream.device.id && buffer.flags==0 && !buffer.ptr.is_null()
        && bytes<=buffer.bytes,"Kimi capture source extent/device");
    crate::shared::prefix::view(buffer,0,bytes)
}
fn read(stream:&Stream<'_>, buffer:Buffer, size:usize) -> Result<Vec<u8>> {
    let view=extent(buffer,size,stream)?;
    let mut bytes=vec![0;size];
    stream.copy_d2h(&mut bytes,view)?;
    Ok(bytes)
}
fn write_bytes(path:&Path, bytes:&[u8]) -> Result<String> {
    let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(bytes)?;
    Ok(format!("{:x}",Sha256::digest(bytes)))
}
fn write_plane(path:&Path, stream:&Stream<'_>, buffer:Buffer, size:usize) -> Result<String> {
    let view=extent(buffer,size,stream)?;
    let mut f=fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut h=Sha256::new();
    let mut block=vec![0;size.min(CHUNK)];
    for offset in (0..size).step_by(CHUNK) {
        let n=(size-offset).min(CHUNK);
        stream.copy_d2h(&mut block[..n],crate::shared::prefix::view(view,offset,n)?)?;
        f.write_all(&block[..n])?;
        h.update(&block[..n]);
    }
    Ok(format!("{:x}",h.finalize()))
}

fn validate_slots(bytes:&[u8], rows:usize) -> Result<()> {
    ensure!(bytes.len()==rows*8 && bytes.chunks_exact(8).enumerate().all(|(row,slot)|
        i64::from_le_bytes(slot.try_into().unwrap())==row as i64),
        "Kimi capture refuses resumed/nonlogical slots");
    Ok(())
}
fn validate_selected(indices:&[u8],lengths:&[u8],rows:usize)->Result<()> {
    ensure!(indices.len()==rows*2048*4 && lengths.len()==rows*4,"Kimi capture selected metadata extent");
    for (row,(ids,len)) in indices.chunks_exact(2048*4).zip(lengths.chunks_exact(4)).enumerate() {
        let len=i32::from_le_bytes(len.try_into().unwrap());
        ensure!((1..=2048).contains(&len) && len as usize<=row+1,"Kimi capture selected length");
        let mut seen=BTreeSet::new();
        for (i,id) in ids.chunks_exact(4).enumerate() {
            let id=i32::from_le_bytes(id.try_into().unwrap());
            ensure!(if i<len as usize {id>=0 && id as usize<=row && seen.insert(id)} else {id==-1},
                "Kimi capture invalid causal selection/padding at {row}:{i}");
        }
    }
    Ok(())
}

pub(in super::super) fn record(stream:&Stream<'_>, rank:usize, rows:usize, o:Operands)->Result<()> {
    SESSION.with(|s| {
        let mut s=s.borrow_mut();
        let s=s.as_mut().context("private Kimi capture not armed")?;
        ensure!(rank<2 && rows==s.rows && s.receipts[rank].is_none()
            && s.packet["projection"]==o.route && s.packet["kv_stride"]==o.kv_stride
            && (s.packet["family"]=="kimik31")==o.selection.is_some(),
            "Kimi capture runtime route differs from actual packet");
        let mut planes=vec![
            ("packed_qkv.bf16",o.packed,rows*2112*2),
            ("q_norm.bf16",o.q_norm,1536*2),("kv_norm.bf16",o.kv_norm,512*2),
            ("query.bf16",o.query,rows*96*576*2),("q_resid.bf16",o.q_resid,rows*1536*2),
            ("slots.i64le",o.slots,rows*8),
        ];
        if let Some((indices,lengths))=o.selection {
            planes.extend([("indices.i32le",indices,rows*2048*4),("lengths.i32le",lengths,rows*4)]);
        }
        let spans=planes.iter().map(|(name,b,n)| {
            let v=extent(*b,*n,stream)?;
            let start=v.ptr as usize;
            Ok((start,start.checked_add(*n).context("capture pointer overflow")?,*name))
        }).collect::<Result<Vec<_>>>()?;
        let mut spans=spans;
        spans.sort_unstable();
        ensure!(spans.windows(2).all(|p|p[0].1<=p[1].0),"Kimi capture live operands alias");
        let dir=s.root.join(format!("rank{rank}"));
        fs::create_dir(&dir)?;
        let slots=read(stream,o.slots,rows*8)?;
        validate_slots(&slots,rows)?;
        let mut hashes=BTreeMap::new();
        hashes.insert("slots.i64le",write_bytes(&dir.join("slots.i64le"),&slots)?);
        if let Some((indices,lengths))=o.selection {
            let ids=read(stream,indices,rows*2048*4)?;
            let lens=read(stream,lengths,rows*4)?;
            // Preserve the exact native order; fail closed if the producer's
            // tail or logical token mapping differs from the replay ABI.
            validate_selected(&ids,&lens,rows)?;
            hashes.insert("indices.i32le",write_bytes(&dir.join("indices.i32le"),&ids)?);
            hashes.insert("lengths.i32le",write_bytes(&dir.join("lengths.i32le"),&lens)?);
        }
        for &(name,b,n) in &planes[..5] {
            let hash=write_plane(&dir.join(name),stream,b,n)?;
            if matches!(name,"q_norm.bf16"|"kv_norm.bf16") {
                ensure!(s.packet["norm_hashes"][name]==hash,"Kimi capture native norm differs from checkpoint payload");
            }
            hashes.insert(name,hash);
        }
        // Keep actual exact view spans (device address is process-local); no
        // synthesized physical owner metadata. Same arena may back disjoint views.
        let receipt=json!({"rank":rank,"device":stream.device.id,"route":o.route,
            "kv_stride":o.kv_stride,"rows":rows,"sha256":hashes,
            "operand_views":planes.iter().map(|(n,b,len)|json!({"name":n,"ptr":b.ptr as usize,
                "extent":len,"view_bytes":b.bytes})).collect::<Vec<_>>()});
        write_bytes(&dir.join("rank.json"),&serde_json::to_vec_pretty(&receipt)?)?;
        s.receipts[rank]=Some(receipt);
        Ok(())
    })
}

struct Armed;
impl Drop for Armed {fn drop(&mut self){SESSION.with(|s|{s.borrow_mut().take();});}}
fn arm(root:PathBuf,packet:Value,rows:usize)->Result<Armed>{
    ensure!(ROWS.contains(&rows),"Kimi capture unsupported planned boundary");
    fs::create_dir(&root)?;
    SESSION.with(|s|{ensure!(s.borrow().is_none(),"Kimi capture already armed");
        *s.borrow_mut()=Some(Session{root,packet,rows,receipts:[None,None]});Ok(Armed)})
}

fn finish(provenance:Value)->Result<()> {
    SESSION.with(|s| {
        let s=s.borrow();
        let s=s.as_ref().context("Kimi capture not armed")?;
        let a=s.receipts[0].as_ref().context("missing rank0 capture")?;
        let b=s.receipts[1].as_ref().context("missing rank1 capture")?;
        ensure!(a["device"]!=b["device"] && a["sha256"]==b["sha256"],
            "Kimi capture replicated rank operands differ; retain both rank receipts, no canonical fixture");
        for name in a["sha256"].as_object().context("capture hashes")?.keys() {
            fs::hard_link(s.root.join("rank0").join(name),s.root.join(name))?;
        }
        let packet=&s.packet;
        // capture.json is the last file. Without it, the directory is an
        // incomplete or non-identical capture and is never replay eligible.
        let receipt=json!({"schema":1,"checkpoint":packet["checkpoint"],
            "checkpoint_revision":packet["checkpoint_revision"],"family":packet["family"],
            "core_view":packet["core_view"],"layer":packet["layer"],"start":0,"rows":s.rows,
            "sha256":a["sha256"],"rank_receipts":[a,b],"provenance":provenance});
        write_bytes(&s.root.join("capture.json"),&serde_json::to_vec_pretty(&receipt)?)?;
        Ok(())
    })
}

fn read_json(path:&Path)->Result<(Value,String)> {
    let data=fs::read(path)?;
    Ok((serde_json::from_slice(&data)?,format!("{:x}",Sha256::digest(&data))))
}

pub(in super::super) fn packet(path:&Path,rows:usize)->Result<(Value,Vec<u32>,String)> {
    let (p,hash)=read_json(path)?;
    ensure!(p["schema"]=="cuteafd.kimi.bms-capture-packet/1" && p["capture_only"]==true
        && p["mla_kv_cache"]=="fp8" && p["layer"]==3 && ROWS.contains(&rows),
        "Kimi capture packet identity");
    let fid=PathBuf::from(p["fidelity"]["path"].as_str().context("fidelity path")?);
    let (manifest,mhash)=read_json(&fid.join("manifest.json"))?;
    let (windows,whash)=read_json(&fid.join("windows.json"))?;
    let expected=if p["family"]=="kimik31" {cuteafd_bench::fidelity_dataset::KIMI_K31_MANIFEST_SHA256}
        else {ensure!(p["family"]=="kimik3","Kimi capture family");cuteafd_bench::fidelity_dataset::KIMI_K3_MANIFEST_SHA256};
    ensure!(mhash==expected && p["fidelity"]["manifest_sha256"]==mhash
        && manifest["windows_sha256"]==whash && p["fidelity"]["windows_sha256"]==whash,
        "Kimi capture fidelity seal differs");
    let window=p["fidelity"]["window"].as_str().context("capture window")?;
    ensure!(windows["quick_windows"].as_array().context("quick windows")?.iter().any(|w|w==window),
        "Kimi capture window is not sealed quick set");
    let source=windows["windows"].as_array().context("windows")?.iter().find(|w|w["id"]==window)
        .context("Kimi capture window absent")?;
    let tokens:Vec<u32>=serde_json::from_value(source["tokens"].clone())?;
    let supplied:Vec<u32>=serde_json::from_value(p["fidelity"]["tokens"].clone())?;
    ensure!(tokens.len()>=4096 && supplied==tokens[..4096],"Kimi capture token prefix differs");
    let tokens=tokens[..rows].to_vec();
    let bytes=tokens.iter().flat_map(|id|id.to_le_bytes()).collect::<Vec<_>>();
    ensure!(p["fidelity"]["prefix_sha256_u32le"][rows.to_string()]==format!("{:x}",Sha256::digest(&bytes)),
        "Kimi capture prefix hash differs");
    Ok((p,tokens,hash))
}

/// CPU gate uses the real packet, real immutable windows and the loader's
/// exact selected checkpoint metadata; never opens the native library.
#[test]
#[ignore="requires actual local checkpoint/fidelity preflight packet"]
fn real_capture_packet_preflight()->Result<()>{
    let path=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PACKET")?);
    for &rows in ROWS {let (p,_,_)=packet(&path,rows)?;check_view(&p)?;}
    Ok(())
}
pub(in super::super) fn check_view(p:&Value)->Result<cuteafd_loader::plan::checkpoint::CheckpointView>{
    use cuteafd_loader::plan::checkpoint::CheckpointView;
    let snapshot=PathBuf::from(p["snapshot"].as_str().context("checkpoint path")?);
    ensure!(snapshot.file_name().and_then(|n|n.to_str())==p["checkpoint_revision"].as_str(),"Kimi capture revision path");
    let view=CheckpointView::select(&snapshot,p["core_view"].as_str().context("core view")?.parse()?)?;
    ensure!(p["config"]==view.config_name() && p["index"]==view.index_name()
        && p["config_sha256"]==view.metadata_sha256(view.config_name())?
        && p["index_sha256"]==view.metadata_sha256(view.index_name())?,
        "Kimi actual view selected metadata differs from packet");
    Ok(view)
}

#[test]
#[ignore="real full model FP8 KV Context TP2; sealed WIP, real Spark ranks and operator lease required"]
fn capture_real_fresh_kimi_layer()->Result<()> {
    use cuteafd_engine::prefix::PrefixFamily;
    use cuteafd_loader::{families::kimi_k3::config::{KimiAttention,KimiK3Config},placement::{AttentionPlacement,OnboardSetting}};
    use std::sync::Arc;
    let packet_path=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PACKET")?);
    let output=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_OUTPUT")?);
    let rows=std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_ROWS")?.parse::<usize>()?;
    let (p,tokens,packet_hash)=packet(&packet_path,rows)?;
    let view=check_view(&p)?;
    let checkpoint=cuteafd_loader::plan::Checkpoint::coordinator_view(&view,false,false)?;
    let cfg=KimiK3Config::from_hf(&checkpoint.config)?;
    cfg.release_geometry()?;
    ensure!(cfg.attention[3]==KimiAttention::Mla && cfg.dsa.is_some()==(p["family"]=="kimik31"),
        "Kimi selected real layer/family");
    let native=PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
    let manifest=PathBuf::from(std::env::var("CUTEAFD_PROGRAM_MANIFEST")?);
    let peers=serde_json::from_str::<Vec<std::net::SocketAddr>>(&std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PEERS")?)?;
    ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&peers.len()),"capture requires real expert ranks");
    let onboard=std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_ONBOARD").unwrap_or_else(|_|"auto".into())
        .parse::<OnboardSetting>().map_err(anyhow::Error::msg)?;
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
        .map_err(|_|anyhow::anyhow!("capture needs isolated process"))?;
    super::super::startup::preflight(&checkpoint,&manifest,&native)?;
    let library=Arc::new(cuteafd_ffi::test_support::load_sealed_library(&native)?);
    let programs=library.programs()?.with_manifest(&manifest)?;
    let runtime=tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let loaded=super::super::startup::load(&library,&programs,&checkpoint,&cfg,&cfg,
            super::super::startup::Options{
                media:None,role:super::super::startup::Role::Golden{skip_routed_experts:false},
                expert_usage:false,expert_usage_reader:Default::default(),cache_format:cuteafd_core::MlaKvLayout::Fp8,
                devices:[0,1],attention:Some(AttentionPlacement::Context),native_lib:&native,manifest:&manifest,
                peers,rtx_expert_layers:onboard,rows:4096,waves:1,prefill_rows:Some(4096),slots:1,marks:0,
                max_context:4096,context:cuteafd_loader::placement::planner::Context::pinned(4096),
                pool_tokens:Some(8192),graphs:true,decode_graphs:true,
                decode_graph_buckets:crate::shared::decode_graph::DecodeGraphBuckets::Auto,ffn_mode:Default::default(),
                hosted_layers:None,draft:None,verify_rows:0,decode_rows:64,prefix:None,prove_serve_admission:false,
            })?;
        let engine=&loaded.engine;
        ensure!(engine.geometry()?.prefill_rows>=rows,"Kimi actual unit capacity below capture rows");
        let family=engine.prefix_family()?;
        let mut pool=super::super::prefix::diagnostic_pool(family.layout());
        ensure!(pool.is_parity(),"Kimi capture requires actual context parity pool");
        let units=pool.alloc(rows.div_ceil(64))?;
        let mut placement=super::super::prefix::Placement{media_spans:vec![],units:units.clone(),slot:0,len:0,state_len:0};
        family.bind(&mut placement).map_err(|e|anyhow::anyhow!("{e}"))?;
        engine.configure_packing(crate::shared::prefill_packing::PackingMode::Unrestricted)?;
        let _armed=arm(output,p,rows)?;
        let mut outcome=engine.prefill_packed(&mut[(&mut placement,&tokens)],&pool,&mut|_,_|Ok(Ok(())))?;
        ensure!(outcome.len()==1,"Kimi capture unexpected member outcomes");
        outcome.pop().unwrap()?;
        family.drain().map_err(|e|anyhow::anyhow!("{e}"))?;
        family.discard(&mut placement).map_err(|e|anyhow::anyhow!("{e}"))?;
        pool.release(&units);
        finish(json!({"packet_sha256":packet_hash,"core_fingerprint":view.fingerprint(),
            "native_manifest_sha256":read_json(&manifest)?.1,"native_library":native,
            "expert_ownership":&loaded.ownership,"path":"real-fp8-context-fresh-layer","full_routed":true}))
    })
}
