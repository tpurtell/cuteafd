//! Test-only capture of real FP8-KV Kimi Context fresh-layer operands. No
//! serving activation, approximation of projections, or synthetic tensors.
use anyhow::{ensure, Context, Result};
use crate::shared::memory::device::Stream;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use serde_json::{json, Value};
use sha2::{Digest,Sha256};
use std::{cell::RefCell, collections::{BTreeMap,BTreeSet}, fs, io::{Read,Write}, path::{Path,PathBuf}};

const ROWS: &[usize] = &[1,63,64,65,128,129,4096];
const CHUNK: usize = 16*1024*1024;
const QUERY_HEADS: usize = 48;
const QUERY_DIM: usize = 576;
const QUERY_STRIPE: usize = QUERY_HEADS * QUERY_DIM * 2;
pub(super) const QUERY_ASSEMBLY: &str = "context-split-h48x2-rowwise-h96";

fn query_range(rank:usize, head_start:usize, heads:usize, rows:usize)->Result<usize> {
    ensure!(rank<2 && ROWS.contains(&rows) && head_start==rank*QUERY_HEADS && heads==QUERY_HEADS,
        "Kimi capture requires exact non-overlapping H48 rank ranges");
    Ok(rows*QUERY_STRIPE)
}

fn plane_sizes(rows:usize,sparse:bool,rank_local:bool)->BTreeMap<&'static str,usize> {
    let mut sizes=BTreeMap::from([
        ("packed_qkv.bf16",rows*2112*2),("q_norm.bf16",1536*2),("kv_norm.bf16",512*2),
        ("query.bf16",rows*QUERY_STRIPE*if rank_local {1}else{2}),
        ("q_resid.bf16",rows*1536*2),("slots.i64le",rows*8)]);
    if sparse { sizes.extend([("indices.i32le",rows*2048*4),("lengths.i32le",rows*4)]); }
    sizes
}

fn exact_hashes(hashes:&Value,sizes:&BTreeMap<&str,usize>)->Result<()> {
    let map=hashes.as_object().context("Kimi capture hash map")?;
    ensure!(map.len()==sizes.len() && sizes.keys().all(|name|map.get(*name).and_then(Value::as_str)
        .is_some_and(|s|s.len()==64 && s.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))),
        "Kimi capture exact plane inventory/digest");
    Ok(())
}

fn validate_rank_pair(receipts:&[Value],rows:usize,sparse:bool)->Result<()> {
    ensure!(receipts.len()==2 && receipts[0]["device"].as_i64().is_some_and(|d|d>=0)
        && receipts[1]["device"].as_i64().is_some_and(|d|d>=0) && receipts[0]["device"]!=receipts[1]["device"],
        "Kimi capture needs distinct physical ranks");
    let sizes=plane_sizes(rows,sparse,true);
    for (rank,r) in receipts.iter().enumerate() {
        ensure!(r["rank"].as_u64()==Some(rank as u64) && r["rows"].as_u64()==Some(rows as u64)
            && r["query_head_start"].as_u64()==Some((rank*QUERY_HEADS) as u64)
            && r["query_heads"].as_u64()==Some(QUERY_HEADS as u64)
            && r["query_shape"]==json!([rows,QUERY_HEADS,QUERY_DIM]),
            "Kimi capture rank identity/head geometry");
        query_range(rank,rank*QUERY_HEADS,QUERY_HEADS,rows)?;
        exact_hashes(&r["sha256"],&sizes)?;
        let views=r["operand_views"].as_array().context("Kimi capture operand views")?;
        let mut names=BTreeSet::new();
        let mut spans=Vec::new();
        for view in views {
            let name=view["name"].as_str().context("Kimi capture operand name")?;
            let bytes=*sizes.get(name).context("Kimi capture unexpected operand")?;
            let ptr=view["ptr"].as_u64().context("Kimi capture operand pointer")?;
            ensure!(names.insert(name) && ptr!=0 && view["extent"].as_u64()==Some(bytes as u64)
                && view["view_bytes"].as_u64().is_some_and(|v|v>=bytes as u64),"Kimi capture operand extent");
            spans.push((ptr,ptr.checked_add(bytes as u64).context("Kimi capture operand overflow")?));
        }
        spans.sort_unstable();
        ensure!(names.len()==sizes.len() && spans.windows(2).all(|w|w[0].1<=w[1].0),
            "Kimi capture incomplete/aliased operand views");
    }
    ensure!(receipts[0]["route"]==receipts[1]["route"] && receipts[0]["kv_stride"]==receipts[1]["kv_stride"],
        "Kimi capture rank route differs");
    for name in sizes.keys().filter(|&&n|n!="query.bf16") {
        ensure!(receipts[0]["sha256"][*name]==receipts[1]["sha256"][*name],
            "Kimi capture replicated operand differs: {name}");
    }
    Ok(())
}

fn verify_file(path:&Path,size:usize,hash:&Value)->Result<()> {
    let mut file=fs::File::open(path)?;
    ensure!(file.metadata()?.len()==size as u64,"Kimi capture file extent {}",path.display());
    let mut h=Sha256::new(); let mut block=vec![0;size.min(CHUNK)];
    let mut remaining=size;
    while remaining>0 {
        let n=remaining.min(block.len());file.read_exact(&mut block[..n])?;
        h.update(&block[..n]);remaining-=n;
    }
    ensure!(hash.as_str()==Some(format!("{:x}",h.finalize()).as_str()),
        "Kimi capture file hash {}",path.display());
    Ok(())
}

/// Assemble/verify byte-only row stripes. No projection, numerical conversion,
/// padding or independently invented query. Raw rank file hashes remain separate.
fn query_assembly(root:&Path,rows:usize,write:bool)->Result<String> {
    let local=rows*QUERY_STRIPE;
    let mut ranks=[fs::File::open(root.join("rank0/query.bf16"))?,
        fs::File::open(root.join("rank1/query.bf16"))?];
    for rank in &ranks {ensure!(rank.metadata()?.len()==local as u64,"Kimi rank query extent");}
    let mut full=if write {fs::OpenOptions::new().write(true).create_new(true).open(root.join("query.bf16"))?}
        else {let f=fs::File::open(root.join("query.bf16"))?;
            ensure!(f.metadata()?.len()==2*local as u64,"Kimi assembled query extent");f};
    if write {
        query_stripes(&mut ranks,rows,|stripe| {full.write_all(stripe)?;Ok(())})
    } else {
        let mut comparison=vec![0;QUERY_STRIPE];
        query_stripes(&mut ranks,rows,|stripe| {
            full.read_exact(&mut comparison)?;
            ensure!(stripe==comparison,"Kimi assembled H96 query differs from raw rank stripes");
            Ok(())
        })
    }
}

fn query_stripes<R:Read>(ranks:&mut [R;2],rows:usize,mut consume:impl FnMut(&[u8])->Result<()>)->Result<String> {
    let mut stripe=vec![0;QUERY_STRIPE];let mut h=Sha256::new();
    for _ in 0..rows {for rank in &mut *ranks {
        rank.read_exact(&mut stripe)?;consume(&stripe)?;h.update(&stripe);
    }}
    Ok(format!("{:x}",h.finalize()))
}

/// Replay validates both raw rank receipts and the assembled logical query,
/// never just a root SHA map. No GPU library is opened by this helper.
pub(super) fn validate_capture_receipt(root:&Path,meta:&Value)->Result<()> {
    let rows=meta["rows"].as_u64().and_then(|v|usize::try_from(v).ok()).context("Kimi capture rows")?;
    let sparse=match meta["family"].as_str(){Some("kimik3")=>false,Some("kimik31")=>true,
        _=>anyhow::bail!("Kimi capture family")};
    ensure!(meta["schema"]==2 && meta["start"]==0 && meta["layer"]==3 && ROWS.contains(&rows)
        && meta["query_assembly"]==QUERY_ASSEMBLY && meta["provenance"]["path"]=="real-fp8-context-fresh-layer"
        && meta["provenance"]["full_routed"]==true,"Kimi capture schema/topology/provenance");
    ensure!(matches!((meta["projection"].as_str(),meta["kv_stride"].as_u64()),
        (Some("split-k6"),Some(640)) | (Some("stock-bf16"),Some(576))),
        "Kimi capture projection/stride");
    let receipts=meta["rank_receipts"].as_array().context("Kimi capture rank receipts")?;
    validate_rank_pair(receipts,rows,sparse)?;
    ensure!(receipts.iter().all(|r|r["route"]==meta["projection"] && r["kv_stride"]==meta["kv_stride"]),
        "Kimi capture rank projection/stride mismatch");
    let local=plane_sizes(rows,sparse,true);let full=plane_sizes(rows,sparse,false);
    exact_hashes(&meta["sha256"],&full)?;
    for (rank,r) in receipts.iter().enumerate() {
        let path=root.join(format!("rank{rank}"));
        ensure!(read_json(&path.join("rank.json"))?.0==*r,"Kimi capture rank receipt differs");
        for (&name,&size) in &local {
            verify_file(&path.join(name),size,&r["sha256"][name])?;
            if name!="query.bf16" {ensure!(r["sha256"][name]==meta["sha256"][name],
                "Kimi capture replicated root hash differs: {name}");}
        }
    }
    for (&name,&size) in &full {verify_file(&root.join(name),size,&meta["sha256"][name])?;}
    ensure!(meta["sha256"]["query.bf16"]==query_assembly(root,rows,false)?,
        "Kimi capture assembled H96 hash differs");
    validate_slots(&fs::read(root.join("slots.i64le"))?,rows)?;
    if sparse {validate_selected(&fs::read(root.join("indices.i32le"))?,&fs::read(root.join("lengths.i32le"))?,rows)?;}
    Ok(())
}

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
    pub query_head_start:usize,
    pub query_heads:usize,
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
        let query_bytes=query_range(rank,o.query_head_start,o.query_heads,rows)?;
        let mut planes=vec![
            ("packed_qkv.bf16",o.packed,rows*2112*2),
            ("q_norm.bf16",o.q_norm,1536*2),("kv_norm.bf16",o.kv_norm,512*2),
            ("query.bf16",o.query,query_bytes),("q_resid.bf16",o.q_resid,rows*1536*2),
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
            "query_head_start":o.query_head_start,"query_heads":o.query_heads,
            "query_shape":[rows,o.query_heads,QUERY_DIM],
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
        let packet=&s.packet;
        validate_rank_pair(&[a.clone(),b.clone()],s.rows,packet["family"]=="kimik31")?;
        // Non-query planes must be independently captured and byte-identical.
        // Preserve raw rank H48 query files; only root H96 uses rowwise assembly.
        let mut hashes=a["sha256"].clone();
        for name in a["sha256"].as_object().context("capture hashes")?.keys().filter(|n|*n!="query.bf16") {
            fs::hard_link(s.root.join("rank0").join(name),s.root.join(name))?;
        }
        hashes["query.bf16"]=json!(query_assembly(&s.root,s.rows,true)?);
        // capture.json is the last file, after independently rechecking raw
        // rank views/hashes and byte-for-byte root assembly.
        let receipt=json!({"schema":2,"checkpoint":packet["checkpoint"],
            "checkpoint_revision":packet["checkpoint_revision"],"family":packet["family"],
            "core_view":packet["core_view"],"layer":packet["layer"],"start":0,"rows":s.rows,
            "projection":packet["projection"],"kv_stride":packet["kv_stride"],
            "query_assembly":QUERY_ASSEMBLY,"sha256":hashes,"rank_receipts":[a,b],"provenance":provenance});
        validate_capture_receipt(&s.root,&receipt)?;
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
/// Metadata-only negatives and rowwise transfer check against real checkpoint
/// index bytes. The opaque metadata bytes below are NOT Q operands, and never
/// written to a capture directory or accepted by replay.
#[test]
#[ignore="requires actual local checkpoint/fidelity preflight packet; CPU-only"]
fn real_capture_head_split_geometry_preflight()->Result<()> {
    use std::io::Cursor;
    let path=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PACKET")?);
    let (p,_,_)=packet(&path,129)?;let view=check_view(&p)?;
    let config:Value=serde_json::from_slice(&fs::read(PathBuf::from(p["snapshot"].as_str().context("snapshot")?).join(view.config_name()))?)?;
    let text=config.get("text_config").unwrap_or(&config);
    ensure!(text["num_attention_heads"]==96 && text["qk_nope_head_dim"]==128
        && text["qk_rope_head_dim"]==64 && text["kv_lora_rank"]==512,"Kimi actual H48 split geometry");
    for &rows in ROWS {
        assert_eq!(query_range(0,0,48,rows)?,rows*55296);
        assert_eq!(query_range(1,48,48,rows)?,rows*55296);
        assert!(query_range(0,48,48,rows).is_err());
        assert!(query_range(1,0,48,rows).is_err());
        assert!(query_range(1,48,96,rows).is_err());
        assert!(query_range(2,96,48,rows).is_err());
    }
    // Abstract receipt metadata only (not capture files). Use real packet
    // hashes as opaque digest tokens, and disjoint abstract offsets to test
    // the validation contract. No invented activation arrays or rank claims.
    let sizes=plane_sizes(129,p["family"]=="kimik31",true);
    let make=|rank:usize| {
        let mut offset=1u64;let mut views=Vec::new();let mut hashes=serde_json::Map::new();
        for (&name,&bytes) in &sizes {
            let digest=if name=="query.bf16" {p["fidelity"]["prefix_sha256_u32le"][if rank==0 {"63"}else{"64"}].clone()}
                else {p["config_sha256"].clone()};
            hashes.insert(name.into(),digest);
            views.push(json!({"name":name,"ptr":offset,"extent":bytes,"view_bytes":bytes}));offset+=bytes as u64;
        }
        json!({"rank":rank,"device":rank,"rows":129,"query_head_start":48*rank,"query_heads":48,
            "query_shape":[129,48,576],"route":p["projection"],"kv_stride":p["kv_stride"],
            "sha256":hashes,"operand_views":views})
    };
    let pair=[make(0),make(1)];validate_rank_pair(&pair,129,p["family"]=="kimik31")?;
    for (key,value) in [("rank",json!(0)),("device",json!(0)),("query_head_start",json!(0)),
        ("query_heads",json!(96)),("query_shape",json!([129,96,576])),("rows",json!(128))] {
        let mut bad=pair.clone();bad[1][key]=value;
        assert!(validate_rank_pair(&bad,129,p["family"]=="kimik31").is_err(),"{key}");
    }
    let mut bad=pair.clone();bad[1]["sha256"]["q_norm.bf16"]=p["index_sha256"].clone();
    assert!(validate_rank_pair(&bad,129,p["family"]=="kimik31").is_err());
    let mut bad=pair.clone();bad[0]["sha256"].as_object_mut().unwrap().remove("query.bf16");
    assert!(validate_rank_pair(&bad,129,p["family"]=="kimik31").is_err());
    let mut bad=pair.clone();bad[1]["operand_views"][0]["extent"]=json!(0);
    assert!(validate_rank_pair(&bad,129,p["family"]=="kimik31").is_err());
    // Exercise the byte-only stripe ordering on real index metadata, not a
    // numerical fixture. Two rows distinguish rowwise from whole-file concat.
    let index=fs::read(PathBuf::from(p["snapshot"].as_str().unwrap()).join(view.index_name()))?;
    ensure!(index.len()>=4*QUERY_STRIPE,"real checkpoint index metadata extent");
    let a=&index[..2*QUERY_STRIPE];let b=&index[2*QUERY_STRIPE..4*QUERY_STRIPE];
    let mut output=Vec::new();
    let digest=query_stripes(&mut [Cursor::new(a),Cursor::new(b)],2,|stripe|{output.extend_from_slice(stripe);Ok(())})?;
    assert_eq!(digest,format!("{:x}",Sha256::digest(&output)));
    assert_eq!(&output[..QUERY_STRIPE],&a[..QUERY_STRIPE]);
    assert_eq!(&output[QUERY_STRIPE..2*QUERY_STRIPE],&b[..QUERY_STRIPE]);
    assert_eq!(&output[2*QUERY_STRIPE..3*QUERY_STRIPE],&a[QUERY_STRIPE..]);
    assert_eq!(&output[3*QUERY_STRIPE..],&b[QUERY_STRIPE..]);
    assert!(query_stripes(&mut [Cursor::new(&a[..a.len()-1]),Cursor::new(b)],2,|_|Ok(())).is_err());
    let mut wrong=Cursor::new(&index[..4*QUERY_STRIPE]);let mut stripe=vec![0;QUERY_STRIPE];
    assert!(query_stripes(&mut [Cursor::new(a),Cursor::new(b)],2,|actual| {
        wrong.read_exact(&mut stripe)?;ensure!(actual==stripe,"wrong stripe order");Ok(())
    }).is_err());
    println!("actual {} H48x2 logical H96 geometry, malformed receipts and opaque metadata stripe ordering PASS",p["family"]);
    Ok(())
}

pub(in super::super) fn check_view(p:&Value)->Result<cuteafd_loader_placement::plan::checkpoint::CheckpointView>{
    use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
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
    use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config};
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::OnboardSetting};
    use std::sync::Arc;
    let packet_path=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PACKET")?);
    let output=PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_OUTPUT")?);
    let rows=std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_ROWS")?.parse::<usize>()?;
    let (p,tokens,packet_hash)=packet(&packet_path,rows)?;
    let view=check_view(&p)?;
    let checkpoint=cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &view,false,false)?;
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
                token_select:crate::shared::token_io::SelectPlacement::Device,
                media:None,role:super::super::startup::Role::Golden{skip_routed_experts:false},
                expert_usage:false,expert_usage_reader:Default::default(),cache_format:cuteafd_core::MlaKvLayout::Fp8,
                devices:[0,1],attention:Some(AttentionPlacement::Context),native_lib:&native,manifest:&manifest,
                peers,rtx_expert_layers:onboard,rows:4096,waves:1,prefill_rows:Some(4096),slots:1,marks:super::super::startup::Marks::Fixed(0),
                max_context:4096,context:cuteafd_loader_placement::placement::planner::Context::pinned(4096),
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
