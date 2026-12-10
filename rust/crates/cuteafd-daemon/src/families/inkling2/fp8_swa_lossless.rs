//! Private #524 native scheduler qualification. Compiled only into the test
//! binary; no HTTP listener, public option, or alternate request/verify path.
//! The two ignored tests must run in separate hardware-granted processes.
use super::SchedulerMode;
use crate::cli::{Cli, Commands};
use anyhow::{ensure, Context, Result};
use clap::{CommandFactory, FromArgMatches};
use cuteafd_api::openai::{chat::inkling2::InklingPromptOptions, probe::{Probe, ProbeRecord, ProbeSpec},
    InferenceChunk, ModelEncoding, NativeRequest};
use cuteafd_bench::panels::lossless::{self, Case, CaseSet, Verdict, TOKENS};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs::{File, OpenOptions}, io::{Read, Write}, path::{Path, PathBuf}, sync::{Arc, Mutex}};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunConfig {
    /// Full, ordinary family serve argv, including argv[0]. Neither public
    /// FP8 SWA nor a private server command is accepted by this parser.
    argv: Vec<String>,
    /// New, absolute output file. Never overwrite an earlier receipt.
    receipt: PathBuf,
}

fn case_body(case: &Case) -> Value {
    // Same plaintext user body/greedy settings as lossless::spec_lossless_set.
    json!({"messages":[{"role":"user","content":case.text()}],
        "max_tokens": TOKENS, "temperature":0, "thinking":{"type":"disabled"}})
}
fn arm_spec(off: bool) -> ProbeSpec {
    ProbeSpec { cold:true, no_speculation:off, pair_exempt:true,
        record_rows:TOKENS as usize, top_k:2, ..Default::default() }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(||format!("reading {}",path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer=[0u8;64*1024];
    loop { let n=file.read(&mut buffer)?; if n==0 {break;} hasher.update(&buffer[..n]); }
    Ok(format!("{:x}",hasher.finalize()))
}

#[derive(Debug, Default, Clone, Serialize)]
struct Completion {
    tokens: Option<u64>,
    cycles: Option<u64>,
    proposed: Option<u64>,
    accepted: Option<u64>,
    draft_steps: Option<u64>,
}
struct Fields { message: bool, completion: Completion }
impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value:&dyn std::fmt::Debug) {
        if field.name()=="message" {
            self.message=format!("{value:?}").trim_matches('"')=="request complete";
        }
    }
    fn record_str(&mut self, field:&tracing::field::Field,value:&str) {
        if field.name()=="message" {self.message=value=="request complete";}
    }
    fn record_u64(&mut self, field:&tracing::field::Field, value:u64) {
        match field.name() {
            "tokens"=>self.completion.tokens=Some(value),
            "cycles"=>self.completion.cycles=Some(value),
            "proposed"=>self.completion.proposed=Some(value),
            "accepted"=>self.completion.accepted=Some(value),
            "draft_steps"=>self.completion.draft_steps=Some(value),
            _=>(),
        }
    }
}
/// Consume the scheduler's existing request-completion event, not a new
/// estimate of drafts. One request is in flight at a time, and all events
/// are drained through request retirement before the next arm is enqueued.
struct CompletionObserver(Arc<Mutex<Vec<Completion>>>);
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CompletionObserver {
    fn on_event(&self,event:&tracing::Event<'_>,_:tracing_subscriber::layer::Context<'_,S>) {
        if !event.metadata().target().ends_with("shared::qwen::scheduler") {return;}
        let mut fields=Fields{message:false,completion:Completion::default()};
        event.record(&mut fields);
        if fields.message {self.0.lock().expect("completion observer").push(fields.completion);}
    }
}

#[derive(Debug, Serialize)]
struct Arm {
    probe: ProbeRecord,
    /// Native text chunks, before the public API's output processor.
    text: String,
    finish: String,
    completion: Completion,
}

fn validate_arm(family:&str,off:bool,arm:&Arm) -> Result<()> {
    let r=&arm.probe;
    ensure!(r.engine.as_deref()==Some(family) && r.cold && r.no_speculation==off
        && r.cached_tokens==0 && r.error.is_none(), "cold/draft switches or native engine not honoured");
    ensure!(!r.prompt_ids.is_empty() && !r.generated.is_empty() && r.generated.len()<=TOKENS as usize,
        "empty/oversized native generation");
    ensure!(r.rows.len()==r.generated.len() && r.rows.iter().enumerate().all(|(i,row)|
        row.position==r.prompt_ids.len()+i && row.finite && row.hash.len()==16
            && row.top.len()==2 && row.argmax==r.generated[i]),
        "native generated-row inventory/argmax/hash incomplete");
    let c=&arm.completion;
    ensure!(c.tokens==Some(r.generated.len() as u64) && c.cycles.is_some_and(|n|n>0),
        "scheduler retirement token/cycle receipt differs");
    let (proposed,accepted,draft_steps)=(c.proposed.context("missing actual proposed count")?,
        c.accepted.context("missing actual accepted count")?,c.draft_steps.context("missing draft steps")?);
    ensure!(accepted<=proposed,"scheduler accepted more drafts than proposed");
    if off {
        ensure!(proposed==0 && accepted==0 && draft_steps==0,
            "drafts-off arm exercised speculation");
    } else {
        // A vacuous all-anchor on-arm cannot qualify the speculative path.
        ensure!(proposed>0 && draft_steps>0,
            "drafts-on arm proposed no native drafts");
    }
    Ok(())
}

fn submit(queue:&mpsc::Sender<NativeRequest>, encoding:&cuteafd_api::openai::chat::inkling2::InklingEncoding,
    eos:&[u32],case:&Case,off:bool, completions:&Mutex<Vec<Completion>>) -> Result<Arm> {
    let prompt=encoding.render(&case_body(case),&InklingPromptOptions{tool_names:Vec::new()})
        .map_err(anyhow::Error::msg)?;
    let probe=Probe::new(arm_spec(off));
    let (events,mut output)=mpsc::unbounded_channel();
    let previous=completions.lock().expect("completion observer").len();
    queue.blocking_send(NativeRequest { prompt,literal_spans:Vec::new(),constraint:None,
        images:Vec::new(),image_groups:Vec::new(),media:Vec::new(),audio:Vec::new(),
        max_tokens:TOKENS as usize,sampling:cuteafd_core::TargetSamplingParams::greedy(),
        stop_token_ids:eos.to_vec(),events,probe:Some(probe.clone()),usage:None,
        prefix_cache_source:Default::default(),finish_detail:Default::default() })
        .map_err(|_|anyhow::anyhow!("private scheduler queue closed"))?;
    let mut ready=0usize;
    let mut finish=None;
    let mut text=String::new();
    // Wait through sender teardown, not merely the earlier Finish event:
    // the actual scheduler's request-completion telemetry is published at retirement.
    while let Some(event)=output.blocking_recv() {
        let chunk=event.map_err(|e|anyhow::anyhow!("native request failed: {e:?}"))?;
        ensure!(finish.is_none(),"native stream emitted after Finish");
        match chunk {
            InferenceChunk::Ready{..}=>ready+=1,
            InferenceChunk::Text{content,..}=>text.push_str(&content),
            InferenceChunk::Finish{finish_reason}=>finish=Some(format!("{finish_reason:?}")),
            _=>(),
        }
    }
    ensure!(ready==1,"native stream did not emit exactly one Ready");
    let finish=finish.context("native stream closed before Finish")?;
    let completion={
        let observed=completions.lock().expect("completion observer");
        ensure!(observed.len()==previous+1,"native scheduler did not retire exactly one request");
        observed[previous].clone()
    };
    Ok(Arm{probe:probe.record(),text,finish,completion})
}

#[derive(Default)]
struct Captured {
    evidence:serde_json::Map<String,Value>,
    verdicts:Vec<Verdict>,
}

fn decide_case(family:&str,case:&Case,on:&Arm,off:&Arm)->Verdict {
    let mut verdict=lossless::judge(&case.id,&on.probe,&off.probe);
    let checks=(||->Result<()> {
        validate_arm(family,false,on)?;
        validate_arm(family,true,off)?;
        ensure!(on.probe.prompt_ids==off.probe.prompt_ids,"rendered prompt ids differ");
        ensure!(on.text.as_bytes()==off.text.as_bytes() && on.finish==off.finish,
            "native text/finish differs");
        Ok(())
    })();
    if let Err(error)=checks {
        verdict.pass=false;
        verdict.reason=format!("{}; native qualification: {error:#}",verdict.reason);
    }
    verdict
}

type Ready = super::serve::Ready;
type Stats = Arc<Mutex<Value>>;

/// Runtime's PrefixCache identity is published by the actual backend, not
/// the CLI's ordinary i8 placeholder. Both families use model-wide K8/D128
/// records even when Small distributes the heads across ranks.
fn effective_kv(identity: Option<&str>) -> Result<(&'static str,&'static str)> {
    use cuteafd_core::{GqaRowServingLayout::{I8,Fp8}, KvRecords};
    let identity = identity.context("actual PrefixCache record identity absent")?;
    let mut kv = identity.split('/').filter_map(|part| part.strip_prefix("kv="));
    let mut swa = identity.split('/').filter_map(|part| part.strip_prefix("swa="));
    let global = KvRecords::gqa_serving_rows(I8,8,128).to_string();
    let local = KvRecords::gqa_serving_rows(Fp8,8,128).to_string();
    ensure!(kv.next() == Some(global.as_str()) && kv.next().is_none()
        && swa.next() == Some(local.as_str()) && swa.next().is_none(),
        "actual Inkling qualification prefix format differs: {identity}");
    Ok(("i8","fp8"))
}

#[allow(clippy::too_many_arguments)]
fn run_cases(family:&str,speculator:&str,encoding:ModelEncoding,eos:Vec<u32>,max_sequences:usize,
    provenance:Value,mut receipt:File,
    start:impl FnOnce(mpsc::Receiver<NativeRequest>,Stats,Ready)->Result<()>+Send+'static)->Result<()> {
    use tracing_subscriber::{layer::SubscriberExt, Layer};
    let ModelEncoding::Inkling(encoding)=encoding else {anyhow::bail!("private scheduler needs checkpoint Inkling encoding")};
    let set=CaseSet::default_set();
    ensure!(set.cases.len()==10,"canonical CaseSet10 has changed");
    let completions=Arc::new(Mutex::new(Vec::new()));
    let stats=Arc::new(Mutex::new(Value::Null));
    let (queue,receive)=mpsc::channel(cuteafd_core::concurrency::queue_depth(max_sequences as u64) as usize);
    let (ready_tx,ready_rx)=oneshot::channel();
    let capture=completions.clone();
    let worker_stats=stats.clone();
    // Same outer multi-thread runtime and blocking native worker as serve.
    // The test-client thread itself stays outside the runtime so it can use
    // blocking mpsc without parking an async worker.
    let runtime=tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let worker=runtime.spawn_blocking(move|| {
        let subscriber=tracing_subscriber::registry().with(CompletionObserver(capture))
            .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr)
                .with_filter(tracing_subscriber::filter::LevelFilter::INFO));
        tracing::subscriber::with_default(subscriber,||start(receive,worker_stats,ready_tx))
    });
    let mut captured=Captured::default();
    let mut context=None;
    let mut observed_prefix_identity=None;
    let mut observed_formats=None;
    let requests=(||->Result<()> {
        let (served,preparer)=ready_rx.blocking_recv().context("private scheduler exited before readiness")??;
        ensure!(preparer.is_none(),"text-only qualification unexpectedly loaded vision");
        context=Some(served);
        observed_prefix_identity=cuteafd_bench::context::kv().and_then(|kv|kv.format);
        observed_formats=Some(effective_kv(observed_prefix_identity.as_deref())?);
        for case in &set.cases {
            let on=submit(&queue,&encoding,&eos,case,false,&completions)
                .with_context(||format!("{} drafts on",case.id))?;
            // Preserve an on-arm receipt even if the off-arm aborts.
            captured.evidence.insert(case.id.clone(),json!({"case":case,"on":on}));
            let off=submit(&queue,&encoding,&eos,case,true,&completions)
                .with_context(||format!("{} drafts off",case.id))?;
            let verdict=decide_case(family,case,&on,&off);
            captured.evidence.insert(case.id.clone(),json!({"case":case,"on":on,"off":off}));
            eprintln!("private {family} #524 {}: {}",case.id,verdict.reason);
            captured.verdicts.push(verdict);
        }
        Ok(())
    })();
    drop(queue);
    let worker=runtime.block_on(worker).context("private scheduler panicked").and_then(|r|r);
    let observed=completions.lock().expect("completion observer");
    let stats=stats.lock().expect("native scheduler stats");
    let result=requests.and(worker);
    let all_arms=observed.len()==2*set.cases.len() && stats["requests"].as_u64()==Some((2*set.cases.len()) as u64);
    let report=lossless::aggregate(&set,speculator,&captured.verdicts,captured.evidence);
    let pass=result.is_ok() && all_arms && report["gate"]=="pass";
    let out=json!({"schema":"cuteafd.inkling.fp8-swa.private-case-set/1","status":if pass {"pass"}else{"fail"},
        "family":family,"mode":"native_scheduler_in_process_no_http","case_set":set,
        "public_swa_fp8":false,"gqa_kv_cache":observed_formats.map(|f|f.0),
        "candidate_swa_kv_cache":observed_formats.map(|f|f.1),"observed_prefix_identity":observed_prefix_identity,
        "served_context":context,"provenance":provenance,"completion_events":*observed,
        "served_stats":*stats,"all_arms_retired":all_arms,
        "error":result.as_ref().err().map(|e|format!("{e:#}")),"lossless":report});
    serde_json::to_writer_pretty(&mut receipt,&out)?;
    receipt.write_all(b"\n")?;receipt.sync_all()?;
    result?;
    ensure!(pass,"private native CaseSet10 qualification failed: {}",out["lossless"]["summary"]);
    Ok(())
}

/// Apply the actual family CLI's relevant process policy, without starting
/// its HTTP wrapper. Unsupported media is excluded from this text-only test.
pub(crate) fn prepare_cli(cli:&mut Cli,matches:&clap::ArgMatches,native:&Path)->Result<()> {
    use cuteafd_loader::plan::MediaMode;
    ensure!(cli.vision==Some(MediaMode::Off) && cli.audio.is_none_or(|a|a==MediaMode::Off),
        "private CaseSet10 requires --vision off and no audio tower");
    ensure!(cli.graph_no_prewarm,"private CaseSet10 requires --graph-no-prewarm");
    crate::validate_command_host_cache_placement(&cli.command)?;
    if let Some(samples)=&cli.spark_memory_samples {
        cuteafd_loader::serving_capacity::spark_memory::install_samples(samples)?;
    }
    crate::shared::decode_graph::configure(cli.graph_no_prewarm,cli.graph_donor_always,cli.graph_donor_cold_lag)?;
    crate::select_command_attention(&mut cli.command,None)?;
    crate::resolve_command_attention_precision(&mut cli.command)?;
    cuteafd_core::spark_reply::set_requested(cuteafd_core::spark_reply::SparkReplyFormats{
        prefill:cli.spark_prefill_reply_format,decode:cli.spark_decode_reply_format}).map_err(anyhow::Error::msg)?;
    cuteafd_transport::wait_policy::set_wait_policy(cuteafd_transport::wait_policy::WaitPolicy{
        wait:cli.host_wait,idle_park:std::time::Duration::from_secs_f64(cli.idle_park_seconds)})?;
    cuteafd_transport::set_verbs_host_native_library_path(native.to_path_buf())?;
    crate::resolve_serve_media(&mut cli.command,MediaMode::Off,MediaMode::Off)?;
    cuteafd_api::openai::set_media_input_policy(false,false);
    cuteafd_api::openai::media::set_preparation_policy(cli.max_image_tokens.map(|c|c as usize),
        cli.image_url_fetch.unwrap_or(cuteafd_api::openai::media::ImageUrlFetch::Public))?;
    if let Some(gib)=cli.coordinator_weight_budget_gib {
        let bytes=cuteafd_loader::plan::budget_bytes("--coordinator-weight-budget-gib",gib)?;
        crate::shared::memory::budget::set_resident_weight_limit(cuteafd_loader::placement::ResidentWeights(bytes))?;
    }
    let policy=cli.memory.policy();
    policy.validate()?;
    if let Some(cap)=policy.gpu_cap {cuteafd_ffi::set_coordinator_gpu_budget(cap)?;}
    policy.install().map_err(anyhow::Error::msg)?;
    let carveout=cli.memory.spark_carveout!=Some(crate::cli::SparkCarveout::Off);
    cuteafd_ffi::attic::set_enabled(carveout);
    cuteafd_loader::serving_capacity::spark_memory::set_carveout_enabled(carveout);
    let floor=cli.graph_disable_low_mem.clone().or(std::env::var("CUTEAFD_GRAPH_DISABLE_LOW_MEM")
        .map(Some).or_else(|e|match e{std::env::VarError::NotPresent=>Ok(None),other=>Err(other)})?);
    crate::shared::decode_graph::device::set_physical_floor(floor.clone())?;
    crate::shared::memory_report::register_inputs(matches,&policy,cli.coordinator_weight_budget_gib);
    crate::commands::bench::capture(matches,cli.memory,floor.as_deref())?;
    Ok(())
}

fn run_from_config(expected:&str)->Result<()> {
    use cuteafd_core::GqaRowServingLayout::I8;
    let path=std::env::var_os("CUTEAFD_INKLING_FP8_SWA_CASESET_CONFIG").context("missing private CaseSet10 config file")?;
    let cfg:RunConfig=serde_json::from_reader(File::open(path)?)?;
    ensure!(cfg.receipt.is_absolute(),"private receipt path must be absolute");
    let matches=Cli::command().try_get_matches_from(cfg.argv.clone())?;
    let mut cli=Cli::from_arg_matches(&matches)?;
    let (native,manifest,snapshot)=match &cli.command {
        Commands::ServeInkling2(args) if expected=="inkling2"=>{
            ensure!(args.api.api_key_file.is_none() && args.api.console_secret_file.is_none()
                && args.api.gateway_search=="none","private harness requires no API credentials/search");
            ensure!(args.kv_format==I8 && args.swa_format==I8 && args.dspark && args.decode_graphs,
                "Small private qualifier requires default i8 target and enabled dSpark/graphs");
            (args.native_lib.clone(),args.manifest.clone(),args.snapshot.clone())
        },
        Commands::ServeInkling2Mini(args) if expected=="inkling2_mini"=>{
            ensure!(args.api.api_key_file.is_none() && args.api.console_secret_file.is_none()
                && args.api.gateway_search=="none","private harness requires no API credentials/search");
            ensure!(args.kv_format==I8 && args.swa_format==I8 && (args.dspark||args.draft.is_some()) && args.decode_graphs,
                "Mini private qualifier requires default i8 target and admitted dSpark/DFlash2/graphs");
            (args.native_lib.clone(),args.manifest.clone(),args.snapshot.clone())
        },
        _=>anyhow::bail!("private CaseSet10 config must use the matching direct Inkling family serve argv"),
    };
    // Actual role bytes are identified before opening any GPU owner.
    let provenance=json!({"argv":cfg.argv,"native_lib":native,"native_sha256":sha256_file(&native)?,
        "manifest":manifest,"manifest_sha256":sha256_file(&manifest)?,
        "snapshot":snapshot,"config_sha256":sha256_file(&snapshot.join("config.json"))?});
    let mut receipt=OpenOptions::new().write(true).create_new(true).open(&cfg.receipt)?;
    if let Err(error)=prepare_cli(&mut cli,&matches,&native) {
        serde_json::to_writer_pretty(&mut receipt,&json!({"schema":"cuteafd.inkling.fp8-swa.private-case-set/1",
            "status":"fail","family":expected,"error":format!("{error:#}"),"provenance":provenance}))?;
        receipt.write_all(b"\n")?;receipt.sync_all()?;
        return Err(error);
    }
    match cli.command {
        Commands::ServeInkling2(mut args)=>{
            let (decode_rows,prefill,encoding,eos)=super::serve::resolve_worker_args(&mut args)?;
            let max=args.max_sequences;
            let worker_eos=eos.clone();
            run_cases(expected,"dspark",encoding,eos,max,provenance,receipt,
                move |receive,stats,ready|super::serve::worker(args,decode_rows,prefill,worker_eos,
                    receive,stats,ready,SchedulerMode::Fp8SwaQualification))
        },
        Commands::ServeInkling2Mini(mut args)=>{
            let (decode_rows,prefill,encoding,eos)=crate::families::inkling2_mini::serve::resolve_worker_args(&mut args)?;
            let max=args.max_sequences;
            let speculator=if args.draft.is_some(){"dflash2"}else{"dspark"};
            let worker_eos=eos.clone();
            run_cases(expected,speculator,encoding,eos,max,provenance,receipt,
                move |receive,stats,ready|crate::families::inkling2_mini::serve::worker(args,decode_rows,prefill,worker_eos,
                    receive,stats,ready,SchedulerMode::Fp8SwaQualification))
        },
        _=>unreachable!("validated family"),
    }
}

#[test]
#[ignore = "requires actual linked SM120 role, checkpoint, granted RTX and Small Spark workers; run alone"]
fn small_fp8_swa_case_set10()->Result<()> {run_from_config("inkling2")}

#[test]
#[ignore = "requires actual linked SM120 role, checkpoint/drafter and granted RTX; run alone"]
fn mini_fp8_swa_case_set10()->Result<()> {run_from_config("inkling2_mini")}

#[test]
fn private_cases_use_canonical_panel_inputs_and_probe_switches() {
    let set=CaseSet::default_set();
    assert_eq!(set.cases.len(),10);
    for case in &set.cases {
        let body=case_body(case);
        assert_eq!(body["messages"][0]["content"],case.text());
        assert_eq!(body["max_tokens"],128);
        assert_eq!(body["temperature"],0);
        for off in [false,true] {
            let s=arm_spec(off);
            assert!(s.cold && s.pair_exempt && s.no_speculation==off);
            assert_eq!((s.record_rows,s.top_k),(128,2));
            assert!(s.prompt_ids.is_none() && s.score_from.is_none());
        }
    }
    assert!(!SchedulerMode::Public.qualifies_fp8_swa());
    assert!(SchedulerMode::Fp8SwaQualification.qualifies_fp8_swa());
}

#[test]
fn observer_requires_scheduler_retirement_not_generic_events() {
    use tracing_subscriber::layer::SubscriberExt;
    let receipts=Arc::new(Mutex::new(Vec::new()));
    let subscriber=tracing_subscriber::registry().with(CompletionObserver(receipts.clone()));
    tracing::subscriber::with_default(subscriber,|| {
        tracing::info!(tokens=1u64,proposed=1u64,"request complete"); // wrong target
        tracing::info!(target:"cuteafd::shared::qwen::scheduler",tokens=1u64,"some other event");
        tracing::info!(target:"cuteafd::shared::qwen::scheduler",tokens=8u64,cycles=3u64,
            proposed=7u64,accepted=5u64,draft_steps=3u64,"request complete");
    });
    let observed=receipts.lock().unwrap();
    assert_eq!(observed.len(),1);
    assert_eq!(observed[0].proposed,Some(7));
    assert_eq!(observed[0].draft_steps,Some(3));
}

#[test]
fn private_case_mode_is_not_a_public_server_argument() {
    for family in ["serve-inkling2","serve-inkling2-mini"] {
        let base=["cuteafd",family,"--snapshot","/unused","--native-lib","/unused.so"];
        let mut fp8=base.to_vec();
        fp8.extend(["--swa-kv-cache","fp8"]);
        assert!(Cli::command().try_get_matches_from(fp8).is_err());
        let mut private=base.to_vec();
        private.push("--qualify-fp8-swa");
        assert!(Cli::command().try_get_matches_from(private).is_err());
    }
}

#[path = "fp8_swa_private_panel.rs"]
mod private_panel;

#[test]
fn effective_kv_reports_only_observed_qualification_records() -> Result<()> {
    use cuteafd_core::{GqaRowServingLayout::{I8,Fp8}, KvRecords, PrefixIdentity, KvSplit};
    let prefix = PrefixIdentity::new("inkling-test",KvRecords::gqa_serving_rows(I8,8,128));
    for split in [KvSplit::Whole,KvSplit::Heads{ranks:2}] {
        let actual = prefix.with_swa(KvRecords::gqa_serving_rows(Fp8,8,128)).with_split(split).to_string();
        assert_eq!(effective_kv(Some(&actual))?,("i8","fp8"));
    }
    assert!(effective_kv(None).is_err());
    assert!(effective_kv(Some(&prefix.to_string())).is_err());
    assert!(effective_kv(Some(&prefix.with_swa(KvRecords::gqa_serving_rows(I8,8,128)).to_string())).is_err());
    assert!(effective_kv(Some(&PrefixIdentity::new("inkling-test",KvRecords::gqa_serving_rows(Fp8,8,128))
        .with_swa(KvRecords::gqa_serving_rows(Fp8,8,128)).to_string())).is_err());
    Ok(())
}
