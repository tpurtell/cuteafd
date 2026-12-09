//! Private authenticated Mini Standard-v2 qualification. Compiled only in the
//! test binary. The real bench/auth/worker route is used; no public FP8 option.
use super::{prepare_cli, sha256_file};
use crate::{cli::{Cli,Commands}, families::{inkling2::SchedulerMode,inkling2_mini::serve}};
use anyhow::{ensure,Context,Result};
use cuteafd_bench::{fidelity::{self,Run},fidelity_cli::{self,RunArgs},fidelity_dataset as ds};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{fs::{File,OpenOptions},io::{Read,Write},os::unix::fs::OpenOptionsExt,path::{Path,PathBuf},sync::{Arc,Mutex}};
use tokio::sync::{mpsc,oneshot};

const MODEL:&str="thinkingmachines/Inkling-2-Mini";
const REV:&str="eabfaec64c7e96206ac1dffbbe51ad6deb73f635";
const CONFIG:&str="inkling2-mini-v1_20261124_own-text-native";
const MANIFEST:&str="a7276a3e4f10653614bfe8b591acc3b32878d8f88ff1bdf5d9cf22f189ade449";
const SET:&str="bfe255b32f562f53f1d7e3e249614bd003a4b3b9f13de43e185748a0e29ab60f";
const SPLIT:&str="2af36f78359d9ce7f37d0d2d4740c57ca11f0a77734bc13e774d37e416eee65b";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {argv:Vec<String>,candidate:bool,out:PathBuf,dataset_cache:PathBuf,dump_root:PathBuf}
fn offline_reference(root:&Path)->Result<()> {
    // Check not just manifest: verify actual configs index and every immutable
    // local file before the scorer's cache reader could need a network fetch.
    let base=root.join("wrldsuksgo2mars--cuteafd-fidelity").join(REV);
    let index:Value=serde_json::from_reader(File::open(base.join("configs.json"))?)?;
    ensure!(index["configs"].as_array().context("dataset index")?.iter().filter(|x|
        x["name"]==CONFIG && x["sha256"]==MANIFEST && x["path"]==format!("{CONFIG}/manifest.json")).count()==1,
        "pinned dataset index absent");
    let (reference,hash,identity)=ds::load_cached(root,ds::REPOSITORY,REV,CONFIG)?.context("immutable cached reference missing")?;
    ensure!(hash==MANIFEST && identity["qualification"]=="reference" && reference.windows.len()==64,
        "wrong or incomplete official reference");
    ensure!(ds::standard_ids(&reference,"decode")?.len()==32 && ds::standard_ids(&reference,"prefill")?.len()==32,
        "complete standard halves required");
    Ok(())
}
fn write_new(path:&Path,v:&Value)->Result<()> {
    let mut f=OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut f,v)?;f.write_all(b"\n")?;f.sync_all()?;Ok(())
}
fn effective_kv(candidate:bool)->Result<String> {
    let kv=cuteafd_bench::context::kv().and_then(|kv|kv.format).context("actual PrefixCache record identity absent")?;
    let want=if candidate{"fp8"}else{"i8"};
    ensure!(kv.contains("/kv=gqa_rows-i8-v1[8x128]")&&kv.contains(&format!("/swa=gqa_rows-{want}-v1[8x128]")),
        "actual Mini prefix format differs: {kv}");
    // Only advertise the verified actual runtime format, not the ordinary i8
    // CLI placeholder used by the private worker gate.
    cuteafd_bench::context::set_resolved("swa-kv-cache",want);
    Ok(kv)
}
async fn get(client:&reqwest::Client,base:&str,path:&str,key:&str)->Result<Value> {
    let response=client.get(format!("{base}{path}")).bearer_auth(key).send().await?.error_for_status()?;
    Ok(serde_json::from_slice(&response.bytes().await?)?)
}
fn validate_run(run:&Run,path:&str)->Result<()> {
    let dataset=run.dataset.as_ref().context("no published dataset")?;
    ensure!(run.checkpoint==MODEL && run.set_sha256==SET && run.tier=="standard-v2" &&
        run.path_shape==format!("{path}-shaped") && dataset["revision"]==REV && dataset["config"]==CONFIG &&
        dataset["standard_subset"]["sha256"]==SPLIT && dataset["standard_subset"]["mode"]=="32 decode / 32 prefill",
        "scoring identity or full Standard-v2 split differs");
    let positions=run.score.records.iter().filter(|r|r.role=="gen").count();
    let windows:std::collections::BTreeSet<_>=run.score.records.iter().map(|r|r.window.as_str()).collect();
    let ids:std::collections::BTreeSet<_>=dataset["standard_subset"][path].as_array().context("standard half IDs missing")?.iter().filter_map(Value::as_str).collect();
    ensure!(windows==ids && windows.len()==32 && run.score.records.len()==32*512 && positions==if path=="decode"{10618}else{11061},
        "standard coverage differs");
    ensure!(run.score.missing==0 && run.score.non_finite==0,"incomplete/nonfinite scoring");
    Ok(())
}
fn score_panel(cfg:&Config,base:&str,key:&str,handle:&tokio::runtime::Handle)->Result<Value> {
    let client=reqwest::Client::builder().no_proxy().timeout(std::time::Duration::from_secs(900)).build()?;
    let endpoint=format!("{base}/v1/bench/probe");
    let dummy=serde_json::to_vec(&json!({"body":{"messages":[{"role":"user","content":"authentication control"}],"max_tokens":1},"spec":{}}))?;
    let auth=handle.block_on(async{
        let missing=client.post(&endpoint).header("content-type","application/json").body(dummy.clone()).send().await?.status().as_u16();
        let wrong=client.post(&endpoint).bearer_auth("incorrect-private-control").header("content-type","application/json").body(dummy).send().await?.status().as_u16();
        ensure!([401,403].contains(&missing)&&[401,403].contains(&wrong),"bench route accepted invalid credentials");
        Ok::<_,anyhow::Error>([missing,wrong])
    })?;
    let (models,status)=handle.block_on(async{Ok::<_,anyhow::Error>((get(&client,base,"/v1/models",key).await?,get(&client,base,"/v1/bench/status",key).await?))})?;
    ensure!(status["prefill_scoring"]=="streamed","actual Mini did not admit native streamed prefill scoring");
    ensure!(status["checkpoint"]==MODEL && models["data"][0]["id"]==MODEL,"served model differs");
    let mut model_record=models["data"][0].clone();
    for name in ["prefill_scoring","snapshot","settings"] {model_record[name]=status[name].clone();}
    let mut reports=serde_json::Map::new();
    for path in ["decode","prefill"] {
        let args=RunArgs{url:base.into(),tier:"standard".into(),arm:if cfg.candidate{"fp8"}else{"i8"}.into(),
            out:cfg.out.join(format!("{path}-run.json")),reference:None,media_root:None,dataset:Some(ds::REPOSITORY.into()),
            dataset_revision:Some(REV.into()),dataset_config:Some(CONFIG.into()),dataset_cache:Some(cfg.dataset_cache.clone()),
            rows:None,dump_dir:Some(cfg.dump_root.clone()),score_path:path.into(),verify_rows:Vec::new(),
            api_key:None,api_key_file:None};
        let cleanup_error=std::cell::RefCell::new(None::<String>);
        let run=fidelity_cli::run_with(&args,MODEL,&model_record,|request|{
            if let Some(e)=cleanup_error.borrow().as_ref(){anyhow::bail!("previous dump cleanup failed: {e}");}
            let body=serde_json::to_vec(&request)?;
            handle.block_on(async {
                let resp=client.post(&endpoint).bearer_auth(key).header("content-type","application/json").body(body).send().await?.error_for_status()?;
                Ok(serde_json::from_slice(&resp.bytes().await?)?)
            })
        },|done,_total,_partial|{
            // The canonical scorer consumed this window's raw rows. Only remove
            // our own known, newly allocated window path. No shared cleanup.
            let p=cfg.dump_root.join(format!("window-{path}-{:03}",done-1));
            let mut first_error=cleanup_error.borrow_mut();
            if first_error.is_none() {
                if let Err(e)=std::fs::remove_dir_all(&p){*first_error=Some(format!("{}: {e}",p.display()));}
            }
        })?;
        if let Some(e)=cleanup_error.into_inner() {anyhow::bail!("dump cleanup failed: {e}");}
        validate_run(&run,path)?;
        let verdict=fidelity::verdict(&run);
        write_new(&args.out,&serde_json::to_value(&run)?)?;
        write_new(&cfg.out.join(format!("{path}-verdict.json")),&serde_json::to_value(&verdict)?)?;
        reports.insert(path.into(),json!({"generated":verdict.generated,"pass":verdict.pass,"reasons":verdict.reasons,"total_scored":run.score.records.len()}));
        // Fail-first; a failed absolute gate remains a red receipt.
        ensure!(verdict.pass,"{path} generated-row absolute gate failed");
    }
    Ok(json!({"auth_rejected_statuses":auth,"authenticated_standard_paths":reports,"candidate":cfg.candidate,"public_fp8":false}))
}
async fn serve_private(mut args:serve::ServeArgs,cfg:&Config,key_file:&Path,key:&str)->Result<Value> {
    use cuteafd_api::openai::{ModelProfile,NativeRequest,ConsoleHub};
    ensure!(args.listen=="127.0.0.1:0" && args.api.enable_bench && args.api.api_key_file.is_none() &&
        args.api.console_secret_file.is_none() && args.api.usage.as_deref()==Some("off") && args.api.gateway=="off" &&
        args.api.gateway_search=="none","private listener/auth isolation not explicitly bound");
    args.api.api_key_file=Some(key_file.into());
    let (decode_rows,prefill,encoding,eos)=serve::resolve_worker_args(&mut args)?;
    ensure!(decode_rows==64 && args.model_id.as_deref()==Some(MODEL),"unexpected Mini panel production geometry");
    let api=args.api.load()?;
    let (queue,receive)=mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize);
    let stats=Arc::new(Mutex::new(Value::Null));let worker_stats=stats.clone();
    let (ready_tx,ready_rx)=oneshot::channel();
    let mode=if cfg.candidate{SchedulerMode::Fp8SwaQualification}else{SchedulerMode::Public};
    let worker=tokio::task::spawn_blocking({let args=args.clone();move||serve::worker(args,decode_rows,prefill,eos,receive,worker_stats,ready_tx,mode)});
    let work=async {
        let (context,preparer)=ready_rx.await.context("private Mini worker stopped before ready")??;
        ensure!(preparer.is_none() && context>=16_384,"private Mini panel context/media mismatch");
        let kv=effective_kv(cfg.candidate)?;
        let profile=ModelProfile::new(MODEL.to_owned(),encoding);
        let limits=args.prefix.reserve.limits(context)?;
        let hub=ConsoleHub::disabled();
        let router=cuteafd_api::openai::router_for_model(queue,limits,stats.clone(),
            std::time::Duration::from_secs(25),hub.clone(),api.serve(profile,&args.snapshot)?);
        let listener=tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr=listener.local_addr()?;
        ensure!(addr.ip().is_loopback()&&addr.port()!=0,"private listener binding escaped loopback");
        cuteafd_bench::context::mark_ready(addr);
        let (tx,rx)=oneshot::channel::<()>();
        let app=api.app(router,hub);
        let server=tokio::spawn(async move{
            axum::serve(listener,app.into_make_service_with_connect_info::<std::net::SocketAddr>())
                .with_graceful_shutdown(async {let _=rx.await;}).await
        });
        let base=format!("http://{addr}");
        let handle=tokio::runtime::Handle::current();
        let result=tokio::task::block_in_place(||score_panel(cfg,&base,key,&handle));
        let _=tx.send(());
        server.await.context("private loopback server task panicked")??;
        result.map(|mut r|{r["physical_record"]=json!(kv);r["served_context"]=json!(context);r})
    }.await;
    // The router owns the only sender; await real native scheduler retirement.
    worker.await.context("private Mini worker panicked")??;
    work
}
#[test]
#[ignore="actual authenticated Mini Standard-v2 requires separate granted GPU; run one arm per process"]
fn mini_fp8_swa_authenticated_standard()->Result<()> {
    use clap::{CommandFactory,FromArgMatches};
    let cfg:Config=serde_json::from_reader(File::open(PathBuf::from(std::env::var_os("CUTEAFD_INKLING_STANDARD_CONFIG").context("missing private panel config")?))?)?;
    ensure!(cfg.out.is_absolute()&&cfg.dump_root.is_absolute()&&cfg.dataset_cache.is_absolute(),"absolute isolated paths required");
    ensure!(std::env::var_os("CUTEAFD_PROBE_DUMP_ROOT").as_deref()==Some(cfg.dump_root.as_os_str()),"dump path fence mismatch");
    offline_reference(&cfg.dataset_cache)?;
    std::fs::create_dir(&cfg.out)?;
    std::fs::create_dir(&cfg.dump_root)?;
    let secret=tempfile::tempdir_in(&cfg.out)?;
    let key_file=secret.path().join("api-key");
    let mut random=[0u8;32];File::open("/dev/urandom")?.read_exact(&mut random)?;
    let key:String=random.into_iter().map(|b|format!("{b:02x}")).collect();
    OpenOptions::new().create_new(true).write(true).mode(0o600).open(&key_file)?.write_all(key.as_bytes())?;
    let matches=Cli::command().try_get_matches_from(cfg.argv.clone())?;
    let mut cli=Cli::from_arg_matches(&matches)?;
    let (native,manifest)=match &cli.command {Commands::ServeInkling2Mini(a)=>(a.native_lib.clone(),a.manifest.clone()),_=>anyhow::bail!("Mini panel only")};
    prepare_cli(&mut cli,&matches,&native)?;
    let Commands::ServeInkling2Mini(args)=cli.command else{unreachable!()};
    ensure!(args.kv_format==cuteafd_core::GqaRowServingLayout::I8&&args.swa_format==cuteafd_core::GqaRowServingLayout::I8&&
        args.draft.is_some()&&!args.dspark&&args.decode_graphs,"same ordinary i8 target/drafter required");
    let provenance=json!({"argv":cfg.argv,"native_sha256":sha256_file(&native)?,"manifest_sha256":sha256_file(&manifest)?,
        "candidate":cfg.candidate,"dataset":CONFIG,"dataset_revision":REV});
    write_new(&cfg.out.join("binding.json"),&provenance)?;
    let runtime=tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let actual=runtime.block_on(serve_private(args,&cfg,&key_file,&key));
    let summary=match &actual {Ok(v)=>json!({"status":"pass","scope":"path_absolute_diagnostic","precision_qualification_pass":false,"receipt":v}),Err(e)=>json!({"status":"fail","error":format!("{e:#}")})};
    write_new(&cfg.out.join("summary.json"),&summary)?;
    actual?;Ok(())
}
#[test]
#[ignore="CPU offline published reference preflight; explicit cache mount"]
fn mini_fp8_swa_standard_reference_offline()->Result<()> {
    let root=PathBuf::from(std::env::var_os("CUTEAFD_INKLING_REFERENCE_CACHE").context("sealed reference cache path")?);
    offline_reference(&root)
}
#[test]
#[ignore="CPU paired compare after both distinct authorized hardware arms"]
fn mini_fp8_swa_standard_paired_verdict()->Result<()> {
    let load=|var:&str|->Result<PathBuf>{Ok(PathBuf::from(std::env::var_os(var).context("paired arm receipt missing")?))};
    let base=load("CUTEAFD_INKLING_STANDARD_I8")?;let cand=load("CUTEAFD_INKLING_STANDARD_FP8")?;let out=load("CUTEAFD_INKLING_STANDARD_PAIR_OUT")?;
    let cache=load("CUTEAFD_INKLING_REFERENCE_CACHE")?;
    offline_reference(&cache)?;
    ensure!(!out.exists(),"new pair receipt required");
    let mut a=serde_json::Map::new();let mut b=serde_json::Map::new();
    for path in ["decode","prefill"] {
        let ar:Run=serde_json::from_reader(File::open(cand.join(format!("{path}-run.json")))?)?;
        let br:Run=serde_json::from_reader(File::open(base.join(format!("{path}-run.json")))?)?;
        validate_run(&ar,path)?;validate_run(&br,path)?;
        a.insert(path.into(),serde_json::to_value(ar)?);
        b.insert(path.into(),serde_json::to_value(br)?);
    }
    let ap=out.with_extension("candidate.json");let bp=out.with_extension("baseline.json");
    write_new(&ap,&Value::Object(a))?;write_new(&bp,&Value::Object(b))?;
    // Exact landed Wave33 checked CLI: authenticated sealed reference metadata,
    // both paths, canonical bootstrap/seed, explicit layout change. Do NOT
    // substitute per-path test-only statistics for the actual joint verdict.
    let precision_pass=fidelity_cli::execute(fidelity_cli::Args{action:fidelity_cli::Action::Compare{
        a:ap,b:bp,score_path:"both".into(),top1_margin:None,kl_margin:None,
        bootstrap:fidelity::PAIRED_BOOTSTRAP,seed:fidelity::PAIRED_SEED,
        out:Some(out.clone()),dataset_cache:Some(cache),cross_checkpoint:false,code_ab:false,layout_ab:true,
    }})?;
    let official:fidelity::FullComparison=serde_json::from_reader(File::open(&out)?)?;
    ensure!(precision_pass==official.pass,"official checked verdict disagreement");
    for c in [&official.decode,&official.prefill] {
        let d=&c.layout_ab.as_ref().context("actual layout comparison missing")?.differences;
        ensure!(d.iter().any(|x|x.key=="swa-kv-cache")&&d.iter().all(|x|["swa-kv-cache","kv-format"].contains(&x.key.as_str())),
            "settings changed beyond exact SWA layout");
    }
    // #562 intentionally forbids layout A/B and reference-estimator runs from
    // precision qualification. Preserve Unqualified (pass=false) exactly,
    // even if the diagnostic paths pass; this test never waives that gate.
    ensure!(!precision_pass && official.decision==Some(fidelity::Decision::Unqualified),
        "unexpected official precision qualification decision");
    write_new(&out.with_extension("classification.json"),&json!({
        "precision_qualification_pass":official.pass,"decision":official.decision,
        "diagnostic_pass":official.diagnostic_pass,
        "policy":"Wave33 checked dual layout-ab; no public qualification"
    }))?;
    ensure!(official.diagnostic_pass==Some(true),"paired generated fidelity diagnostic did not pass");
    Ok(())
}
