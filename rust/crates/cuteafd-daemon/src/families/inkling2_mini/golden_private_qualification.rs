//! Isolated physical test entrypoint. All arithmetic and copies are real Mini
//! engine/PrefixCache operations; this module does not exist in serving builds.
use super::{GoldenArgs, Unit, UnitSegment};
use crate::families::inkling2_mini::{cache::{MiniPrefix, Placement}, engine::Execution, prefill::HeadProjection, verify_target::Target};
use crate::shared::{prefix::host_copy::HostCopyEngine, speculation::target::{AcceptedPrefix, BlockVerifyTarget, VerifyRequest, VerifyRow}};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{After, MarkSlot, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs::{File, OpenOptions}, io::Write, path::PathBuf};

const FRONTIERS: [usize;8]=[63,64,1016,1023,1024,1025,2047,2051];
const WIDTHS: [usize;4]=[1,2,4,8];
fn unit(e:&Execution<'_>, start:usize, rows:usize, prefill:bool)->Unit {
    Unit {index:0,sequence:0,rows:0..rows,layers:0..e.cfg.total_visits(),slot:0,barrier:false,
        segments:vec![UnitSegment{sequence:0,rows:0..rows,tokens:start..start+rows,prompt_end:prefill,snapshot:false,head:true}]}
}
fn placement(slot:usize, units:Vec<u32>)->Placement {
    Placement{units,slot,len:0,state_len:0,media:None}
}
fn append(e:&mut Execution<'_>, p:&mut Placement, tokens:&[u32], lib:&NativeLibrary, graph:bool)->Result<Vec<u32>> {
    let n=tokens.len();
    let u=unit(e,p.len,n,false);
    let logits=if graph {e.decode(std::slice::from_mut(p),&[tokens],&u)?}
        else {e.decode_eager(std::slice::from_mut(p),&[tokens],&u)?};
    ensure!(logits.rows==n,"live logits rows differ");
    bits(logits.to_host(lib)?)
}
fn bits(v:Vec<f32>)->Result<Vec<u32>> {
    ensure!(v.iter().all(|x|x.is_finite()),"nonfinite live logits");
    Ok(v.into_iter().map(f32::to_bits).collect())
}
fn prefill(e:&mut Execution<'_>, p:&mut Placement, tokens:&[u32], lib:&NativeLibrary)->Result<After> {
    let u=unit(e,p.len,tokens.len(),true);
    let mut last=None;
    e.prefill(std::slice::from_mut(p),&[tokens],&[u],HeadProjection::AllHeadRows,
        &mut|_,_,l| {last=Some(l.row_host(lib,l.rows-1)?);Ok(())})?;
    let logits=last.context("private qualification missing prefill frontier logits")?;
    ensure!(logits.iter().all(|x|x.is_finite()),"nonfinite prefill frontier logits");
    Ok(After::from_logits(&logits,true))
}
fn digest_bits(v:&[u32])->String {
    let mut h=Sha256::new();for x in v {h.update(x.to_le_bytes());}format!("{:x}",h.finalize())
}
fn exact(a:&[u32],b:&[u32],label:&str)->Result<()> {
    ensure!(a.len()==b.len(),"{} row shape differs",label);
    ensure!(a==b,"{} first unequal bit at {:?}",label,a.iter().zip(b).position(|(x,y)|x!=y));Ok(())
}
fn emit(file:&mut File,v:Value)->Result<()> {
    serde_json::to_writer(&mut *file,&v)?;file.write_all(b"\n")?;file.sync_all()?;Ok(())
}
fn shape(len:usize, slot:usize)->Placement {
    let pages=len.div_ceil(64) as u32;
    placement(slot, (0..pages).collect())
}
fn fresh(e:&mut Execution<'_>, family:&MiniPrefix<'_>, tokens:&[u32], n:usize, lib:&NativeLibrary)->Result<Placement> {
    let mut p=shape(n+9,0);
    family.bind_slot(&mut p,Some(n+9))?;prefill(e,&mut p,&tokens[..n],lib)?;
    ensure!(p.len==n && p.state_len==n,"native prefill frontier differs");Ok(p)
}
fn widths(e:&mut Execution<'_>,family:&MiniPrefix<'_>,tokens:&[u32],n:usize,lib:&NativeLibrary,receipt:&mut File)->Result<()> {
    let vocab=e.cfg.text.unpadded_vocab_size;
    let mut p=fresh(e,family,tokens,n,lib)?;
    let mut base=Vec::new();
    for i in 0..9 {base.extend(append(e,&mut p,&tokens[n+i..n+i+1],lib,false)?);}
    ensure!(base.len()==9*vocab,"serial baseline row extent differs");
    let sites=e.draft.as_ref().context("private width qualification requires active drafter")?.sites.clone();
    for w in WIDTHS {
        let mut p=fresh(e,family,tokens,n,lib)?;
        let mut wide=Vec::new();
        for i in (0..8).step_by(w) {wide.extend(append(e,&mut p,&tokens[n+i..n+i+w],lib,false)?);}
        exact(&wide,&base[..8*vocab],&format!("frontier {n} eager width {w}"))?;
        for rep in 0..3 {
            let mut p=fresh(e,family,tokens,n,lib)?;
            let g=append(e,&mut p,&tokens[n..n+w],lib,true)?;
            exact(&g,&base[..w*vocab],&format!("frontier {n} graph width {w} rep {rep}"))?;
        }
        // Exact TARGET verify/commit path, not a wide autoregressive substitute.
        // Every retained prefix (including zero) compares the following causal row.
        for accepted in 0..=w {
            let p=fresh(e,family,tokens,n,lib)?;
            let mut ps=[p];
            let mut target=Target::new(e,&mut ps);
            let mark=target.checkpoint(&[0])?;
            let rows:Vec<_>=tokens[n..n+w].iter().enumerate().map(|(i,&t)|
                VerifyRow{slot:0,position:n+i,token:Some(t)}).collect();
            let out=target.verify(&mark,VerifyRequest{rows:&rows,tap_sites:&sites})?;
            let actual=bits(out.logits.to_host(lib)?)?;
            exact(&actual,&base[..w*vocab],&format!("frontier {n} actual verify width {w}"))?;
            target.commit(&mark,&[AcceptedPrefix{slot:0,rows:accepted}])?;
            drop(target);
            ensure!(ps[0].len==n+accepted && ps[0].state_len==n+accepted,"accepted frontier mismatch");
            let next=append(e,&mut ps[0],&tokens[n+accepted..n+accepted+1],lib,false)?;
            exact(&next,&base[accepted*vocab..(accepted+1)*vocab],&format!("frontier {n} width {w} accepted {accepted}"))?;
            emit(receipt,json!({"phase":"verify_commit","frontier":n,"width":w,"accepted":accepted,"verified_rows":w,
                "verified_bits_sha256":digest_bits(&actual),"following_bits_sha256":digest_bits(&next),"exact":true}))?;
        }
        emit(receipt,json!({"phase":"width_graph","frontier":n,"width":w,"live_rows":8,"graph_replays":3,
            "eager_bits_sha256":digest_bits(&wide),"serial_bits_sha256":digest_bits(&base[..8*vocab]),"exact":true}))?;
    }
    Ok(())
}
/// Exact Mini graph first-touch is eager, the next invocation may capture.
/// The first actual executable is the baseline, not the eager initialization.
#[derive(Default)]
struct MixedGraphWarmup {
    initial:Option<usize>,
    baseline:Option<(usize,usize)>,
}
impl MixedGraphWarmup {
    fn observe(&mut self,slots:usize,rep:usize,before:usize,after:usize,exec:Option<usize>)->Result<()> {
        ensure!(after>=before,"mixed graph counter regressed");
        match rep {
            0=>{
                ensure!(self.initial.is_none() && self.baseline.is_none(),"duplicate mixed first touch");
                self.initial=Some(before);
                // Row40 is a new key at the first slot-count shape. Its first
                // touch is eager; subsequent slot-count warmup may reuse it.
                ensure!(after-before<=usize::from(slots!=15),"unexpected mixed first-touch capture");
            }
            1=>{
                let initial=self.initial.context("mixed first-touch receipt missing")?;
                let actual=exec.context("mixed capture/cache-launch warmup ran eagerly")?;
                ensure!(after>=initial && after-initial<=1,"mixed warmup made more than one capture");
                if slots==15 {ensure!(after-initial==1,"new mixed row40 key never captured");}
                self.baseline=Some((after,actual));
            }
            2|3=>{
                let (count,actual)=self.baseline.context("mixed actual graph warmup missing")?;
                ensure!(before==count && after==count,"mixed steady replay recaptured graph");
                ensure!(exec==Some(actual),"mixed steady replay changed executable or ran eagerly");
            }
            _=>anyhow::bail!("unexpected mixed replay stage"),
        }
        Ok(())
    }
}

fn mixed_slots(e:&mut Execution<'_>,family:&MiniPrefix<'_>,tokens:&[u32],lib:&NativeLibrary,receipt:&mut File)->Result<()> {
    ensure!(e.requests.cache.layout.sequences>=16,"16 admitted slots required");
    let sites=e.draft.as_ref().context("mixed verify drafter")?.sites.clone();
    for slots in [15usize,16] {
        // Execute two explicit warmup invocations and two actual steady
        // graph launches per slot-count shape. Never use an eager baseline.
        let mut warm=MixedGraphWarmup::default();
        let mut expected=Vec::new();
        let counts:Vec<_>=(0..slots).map(|i|40/slots+usize::from(i<40%slots)).collect();
        for (i,&count) in counts.iter().enumerate() {
            let n=FRONTIERS[i%FRONTIERS.len()];let mut p=fresh(e,family,tokens,n,lib)?;
            for j in 0..count {expected.extend(append(e,&mut p,&tokens[n+j..n+j+1],lib,false)?);}
        }
        // Different causal frontiers, distinct actual slots and page extents, same total live rows.
        for rep in 0..4 {
            let mut ps=Vec::new();let mut rows=Vec::new();let mut page=0u32;
            for (slot,&count) in counts.iter().enumerate() {
                let n=FRONTIERS[slot%FRONTIERS.len()];
                let end=page+(n+count).div_ceil(64) as u32;
                ensure!(end as usize<=e.requests.cache.layout.pool_pages,"mixed slot pool extent insufficient");
                let mut p=placement(slot,(page..end).collect());page=end;
                family.bind_slot(&mut p,Some(n+count))?;
                prefill(e,&mut p,&tokens[..n],lib)?;
                ps.push(p);
                rows.extend(tokens[n..n+count].iter().enumerate().map(|(j,&t)|VerifyRow{slot,position:n+j,token:Some(t)}));
            }
            ensure!(rows.len()==40,"mixed slots live row mismatch");
            let before=e.graphs.as_ref().context("mixed slot graphs absent")?.capture_count();
            let ids:Vec<_>=(0..slots).collect();let mut target=Target::new(e,&mut ps);
            let mark=target.checkpoint(&ids)?;
            let out=target.verify(&mark,VerifyRequest{rows:&rows,tap_sites:&sites})?;
            let values=out.logits.to_host(lib)?;
            let finite=values.iter().all(|x|x.is_finite());
            let result:Vec<_>=values.into_iter().map(f32::to_bits).collect();
            let exact_bits=finite && result==expected;
            let graphs=target.execution.graphs.as_ref().context("mixed slot graphs absent")?;
            let after=graphs.capture_count();
            // First-touch returns before clearing last_launched_exec; never
            // read it as evidence at rep0. Rep1+ always runs past stale clear.
            let exec=if rep==0{None}else{graphs.last_launched_exec()};
            let graph_result=warm.observe(slots,rep,before,after,exec);
            let stage=match rep{0=>"first_touch_or_cached",1=>"capture_or_cached",_=>"steady_replay"};
            // Persist actual attempted row/counter/exec evidence before either
            // numerical or graph-motion gate can fail. Complete receipt is
            // emitted only after every commit/remaining stage succeeds.
            emit(receipt,json!({"phase":"mixed_slots","stage":stage,"slots":slots,"rep":rep,"rows":40,"row_counts":counts,
                "prefix_lens":(0..slots).map(|i|FRONTIERS[i%FRONTIERS.len()]).collect::<Vec<_>>(),
                "graph_captures_before":before,"graph_captures":after,
                "actual_exec_sha256":exec.map(|identity|digest(&identity.to_le_bytes())),
                "graph_check_error":graph_result.as_ref().err().map(|e|format!("{e:#}")),
                "serial_bits_sha256":digest_bits(&expected),"verify_bits_sha256":digest_bits(&result),
                "finite":finite,"expected_bits":expected.len(),"actual_bits":result.len(),
                "first_unequal_bit":result.iter().zip(&expected).position(|(a,b)|a!=b),"exact":exact_bits}))?;
            ensure!(finite,"mixed slots nonfinite native logits");
            exact(&result,&expected,"mixed slots verify vs serial")?;
            graph_result?;
            let accepted:Vec<_>=counts.iter().enumerate().map(|(slot,&rows)|AcceptedPrefix{slot,rows}).collect();
            target.commit(&mark,&accepted)?;drop(target);
        }
    }
    Ok(())
}
fn bytes(lib:&NativeLibrary,b:Buffer)->Result<Vec<u8>> {
    let mut out=vec![0;b.bytes];
    // Caller has drained every arithmetic and copy reader. Read only valid, retained owner slices.
    lib.copy_d2h_quiescent(&mut out,b)?;Ok(out)
}
fn digest(v:&[u8])->String {format!("{:x}",Sha256::digest(v))}
fn owner_receipt(e:&Execution<'_>,family:&MiniPrefix<'_>,p:&Placement,lib:&NativeLibrary,
    cache:&PrefixCache<HostCopyEngine<'_>>)->Result<Value> {
    // The immutable borrow excludes cache capture/admit/evict throughout
    // this entire scratch mark use. No private reservation API is needed:
    // assert the real arena is entirely idle immediately before writing slot 0.
    // All family readers have drained, and completed host stores own no mark.
    family.drain().map_err(|err|anyhow::anyhow!("{err}"))?;
    let bank=&e.requests.cache;
    let idle=cache.stats();
    ensure!(cache.settled() && idle.marks_in_use==0 && idle.mark_slots==bank.mark_slots() &&
        idle.mark_slots>0 && idle.entries_prompt==0 && idle.entries_turn==0 &&
        idle.host.as_ref().is_some_and(|h|h.stores_issued==h.stores_completed && h.stores_failed==0),
        "receipt scratch mark is not exclusively idle");
    let mark=MarkSlot(0);
    family.capture(mark,p,p.len).map_err(|err|anyhow::anyhow!("{err}"))?;
    family.drain().map_err(|err|anyhow::anyhow!("{err}"))?;
    let m=bytes(lib,bank.mark(mark.0 as usize)?)?;
    ensure!(m.len()==bank.layout.sequence_bytes,"mark owner bytes differ");
    let (ring,conv)=m.split_at(bank.layout.ring_sequence_bytes);
    let mut pages=Vec::new();
    let stride=bank.layout.page_bytes/64;
    for &slot in &bank.layout.global_slots {for (logical,&page) in p.units.iter().take(p.len.div_ceil(64)).enumerate() {
        let valid=(p.len-logical*64).min(64);
        let b=bytes(lib,bank.page(slot,page as usize)?)?;
        pages.push(json!({"slot":slot,"logical_page":logical,"valid_rows":valid,"bytes":valid*stride,"sha256":digest(&b[..valid*stride])}));
    }}
    let draft=e.draft.as_ref().context("private restore requires actual drafter")?.mark_buffers(mark.0 as usize)
        .into_iter().map(|b|Ok(json!({"bytes":b.bytes,"sha256":digest(&bytes(lib,b)?)}))).collect::<Result<Vec<Value>>>()?;
    ensure!(!draft.is_empty(),"no actual drafter mark in restore proof");
    Ok(json!({"ring":{"bytes":ring.len(),"sha256":digest(ring)},"conv":{"bytes":conv.len(),"sha256":digest(conv)},
        "draft":draft,"global_pages":pages,"frontier":p.len}))
}
fn restore(e:&mut Execution<'_>,family:&MiniPrefix<'_>,tokens:&[u32],n:usize,lib:&NativeLibrary,
    args:&GoldenArgs,host_bytes:u64,context:usize,receipt:&mut File)->Result<()> {
    let bank=e.requests.cache.clone();
    let layout=family.layout();
    ensure!(host_bytes>0 && bank.mark_slots()>=2,"actual host/mark admission insufficient");
    let hc=args.prefix.host_config_for(layout,context,host_bytes)?;
    // The already-retained pins are sampled by the shared admission gate.
    // Direct width checks have no deferred selector/scoring allocations.
    crate::shared::memory::budget::admit_host_memory(
        hc.bytes / hc.chunk_bytes * hc.chunk_bytes, &[], 0, args.prefix.host_cache_headroom_bytes)?;
    let host=HostCopyEngine::registered_retained(lib,vec![],family.snapshot_owners())?;
    let mut cache=PrefixCache::new(layout,PrefixConfig{entries:args.prefix.prefix_cache_entries,
        mark_slots:bank.mark_slots(),keep_logits:true,min_tokens:64},Some((hc,host)))?;
    let mut original=cache.admit(family,&tokens[..n],n+9,false,|pages|placement(0,pages))?.placement;
    let after=prefill(e,&mut original,&tokens[..n],lib)?;
    // Before cache capture owns staging marks, inspect full real mark (target+drafter).
    let expected=owner_receipt(e,family,&original,lib,&cache)?;
    ensure!(cache.capture(family,SnapshotKind::Prompt,&tokens[..n],&original,after)?,"actual capture not retained");
    cache.release(family,&original.units)?;
    // Actual cache eviction path must consume clean pending host copy and remove all device entries.
    ensure!(cache.make_room(family,layout.pages,None)?,"actual device eviction failed");
    cache.tick();
    let evicted=cache.stats();
    ensure!(evicted.pages_free==layout.pages && evicted.evictions>0,"actual device pages were not evicted");
    let eh=evicted.host.as_ref().context("host metrics absent")?;
    ensure!(eh.stores_completed>0 && eh.stores_failed==0 && eh.resident_snapshots>0,"actual host store not completed");
    emit(receipt,json!({"phase":"host_evicted","frontier":n,"stats":evicted,"before":expected}))?;
    let hit=cache.admit(family,&tokens[..n+1],n+9,false,|pages|placement(1,pages))?;
    let source=hit.source.context("actual host restore yielded miss")?;
    ensure!(source.host && source.frontier==n && hit.resume==n && source.approximate_from.is_none(),"host restore source/frontier differs");
    let mut restored=hit.placement;
    ensure!(restored.len==n && restored.state_len==n,"host restored live frontier differs");
    // Retire cache entries first; the active request still pins its pages.
    cache.clear(family)?;cache.tick();
    let actual=owner_receipt(e,family,&restored,lib,&cache)?;
    ensure!(actual==expected,"host restored exact owner bytes differ");
    let resumed=append(e,&mut restored,&tokens[n..n+8],lib,false)?;
    cache.release(family,&restored.units)?;
    cache.clear(family)?;cache.tick();
    let stats=cache.stats();
    let h=stats.host.as_ref().context("host metrics absent after restore")?;
    ensure!(h.host_hits>0 && h.restores>0 && h.restore_bytes>0 && h.restore_failures==0 && h.restore_timeouts==0 &&
        h.stores_failed==0 && stats.pages_free==layout.pages,"host transfer/counter/page conservation failed");
    drop(cache);
    let mut cold=fresh(e,family,tokens,n,lib)?;
    let expected_rows=append(e,&mut cold,&tokens[n..n+8],lib,false)?;
    exact(&resumed,&expected_rows,&format!("host restore following eight rows frontier {n}"))?;
    // Genuine initialized page records: test precise 1/3-row tail copies only after
    // the restored-output proof; then retire these test-private pages.
    for rows in [1,3] {
        family.drain().map_err(|err|anyhow::anyhow!("{err}"))?;
        let mut expected=Vec::new();
        for &slot in &bank.layout.global_slots {
            let src=bytes(lib,bank.page(slot,cold.units[0] as usize)?)?;
            let dst=bytes(lib,bank.page(slot,cold.units[1] as usize)?)?;
            let stride=bank.layout.page_bytes/64;
            let mut want=dst;want[..rows*stride].copy_from_slice(&src[..rows*stride]);
            expected.push((slot,want));
        }
        bank.copy_page_rows(cold.units[0] as usize,cold.units[1] as usize,rows)?;
        family.drain().map_err(|err|anyhow::anyhow!("{err}"))?;
        let mut checks=Vec::new();
        for (slot,want) in expected {
            let b=bytes(lib,bank.page(slot,cold.units[1] as usize)?)?;
            ensure!(b==want,"tail-copy changed live bytes outside precise rows");
            checks.push(json!({"slot":slot,"sha256":digest(&b),"bytes":b.len()}));
        }
        emit(receipt,json!({"phase":"tail_copy","frontier":n,"rows":rows,"owners":checks,"exact":true}))?;
    }
    emit(receipt,json!({"phase":"host_restore","frontier":n,"source":source,"stats":stats,"after":actual,
        "following_bits_sha256":digest_bits(&resumed),"cold_bits_sha256":digest_bits(&expected_rows),"exact":true}))?;
    Ok(())
}
pub(super) fn check(args:&GoldenArgs,tokens:&[u32],lib:&NativeLibrary,e:&mut Execution<'_>,host_bytes:u64,context:usize)->Result<()> {
    ensure!(args.qualify_fp8_swa && tokens.len()==2060 && e.requests.cache.layout.swa_format==cuteafd_core::GqaRowServingLayout::Fp8
        && e.requests.cache.layout.kv_format==cuteafd_core::GqaRowServingLayout::I8,"unexpected private Mini scope");
    std::fs::create_dir(&args.save_logits)?;
    let mut receipt=OpenOptions::new().create_new(true).write(true).open(args.save_logits.join("width-restore.jsonl"))?;
    emit(&mut receipt,json!({"phase":"start","swa":"fp8","gqa":"i8","frontiers":FRONTIERS,"widths":WIDTHS,
        "host_quota":host_bytes,"served_context":context,"tokens_sha256":digest_bits(tokens)}))?;
    let family=MiniPrefix::for_execution(e);
    for n in FRONTIERS { widths(e,&family,tokens,n,lib,&mut receipt)?; }
    mixed_slots(e,&family,tokens,lib,&mut receipt)?;
    for n in [1023,1025,2051] { restore(e,&family,tokens,n,lib,args,host_bytes,context,&mut receipt)?; }
    emit(&mut receipt,json!({"phase":"complete","status":"pass","frontiers":FRONTIERS,"restore_frontiers":[1023,1025,2051]}))
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {argv:Vec<String>}
#[test]
#[ignore="real Mini width/verify/host restore requires a separately granted exact GPU/role"]
fn mini_fp8_swa_width_restore()->Result<()> {
    use clap::{CommandFactory,FromArgMatches};
    use crate::cli::{Cli,Commands};
    let config:Config=serde_json::from_reader(File::open(PathBuf::from(std::env::var_os("CUTEAFD_INKLING_WIDTH_RESTORE_CONFIG").context("missing private config")?))?)?;
    let matches=Cli::command().try_get_matches_from(config.argv)?;
    let mut cli=Cli::from_arg_matches(&matches)?;
    let native=match &cli.command {Commands::Inkling2MiniGolden(a)=>a.native_lib.clone(),_=>anyhow::bail!("only Mini golden accepted")};
    crate::families::inkling2::fp8_swa_lossless::prepare_cli(&mut cli,&matches,&native)?;
    let Commands::Inkling2MiniGolden(mut args)=cli.command else{unreachable!()};
    ensure!(args.qualify_fp8_swa && args.draft.is_some() && !args.dspark && args.decode_rows==64 &&
        args.prefill_rows==4096 && args.prefill_waves==1 && args.max_sequences==16 &&
        args.kv_format==cuteafd_core::GqaRowServingLayout::I8&&args.swa_format==cuteafd_core::GqaRowServingLayout::I8,
        "private Mini width/restore argument binding differs");
    args.private_swa_checks=true;
    let runtime=tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    runtime.block_on(super::run_golden(args))
}


#[test]
fn mini_mixed_graph_warmup_requires_real_steady_replay()->Result<()> {
    // Only state-machine metadata, not synthetic numerical reference data.
    let mut w=MixedGraphWarmup::default();
    w.observe(15,0,8,8,None)?;
    w.observe(15,1,8,9,Some(42))?;
    w.observe(15,2,9,9,Some(42))?;
    w.observe(15,3,9,9,Some(42))?;
    assert!(w.observe(15,3,9,10,Some(42)).is_err());
    assert!(w.observe(15,3,9,9,None).is_err());
    assert!(w.observe(15,3,9,9,Some(43)).is_err());
    let mut cache_reuse=MixedGraphWarmup::default();
    cache_reuse.observe(16,0,9,9,None)?;
    cache_reuse.observe(16,1,9,9,Some(42))?;
    cache_reuse.observe(16,2,9,9,Some(42))?;
    cache_reuse.observe(16,3,9,9,Some(42))?;
    let mut bad=MixedGraphWarmup::default();
    bad.observe(15,0,8,8,None)?;
    assert!(bad.observe(15,1,8,8,Some(42)).is_err());
    assert!(bad.observe(15,1,8,9,None).is_err());
    Ok(())
}
