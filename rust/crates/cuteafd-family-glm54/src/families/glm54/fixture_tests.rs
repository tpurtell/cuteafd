//! The real engine, host side and prefix cache of a small GLM-5.4 on the CPU fixture, on one GPU and on two: every allocation,
//! binding, launch and exchange is the real one, only the kernels compute nothing.
use super::{
    backend::{Backend, Memory},
    draft::{Drafter, Target},
    engine::{self, Engine, ExpertCall, StepHost},
    golden,
    host::{Call, Host, Job, Rows},
    options::EngineArgs,
    owners::{self, Owner},
    prefix::{Placement, Prefix},
    programs::{name, scalars, Rank, Route},
    schedule::{Op, Phase, Schedule, Shape, Table},
    startup::{open_catalog, Machine, Planned},
    tables::Span,
};
use crate::shared::{
    bms_seal::commit_seals,
    golden_identity::{Cases, Report, Tier},
    experts::{cache::CardLayers, rtx::{dense, ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard}},
    fp8_linear::Fp8Scales,
    memory::{device::{Allocation, Device, WeightArenaBacking}, TEST},
    prefix::{budget::HostBudget, view, PrefixArgs},
    probe,
    qwen::scheduler::{seal_appends, Backend as _},
    speculation::dflash::{ContextRow, DraftSeq},
    token_io::TokenSelector,
    vision::glm54::Glm54Images,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{memory_layout::MemoryKind, spark_reply::SparkReplyFormats, KV_BMS_WRITER_POINTERS, MlaBmsNames, MlaBmsProgram, MlaKvLayout, MlaSealOwner, SparkReplyFormat};
use cuteafd_ffi::{expert_usage::UsageStorage, programs::{Programs, Scalar}, native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_api::openai::probe::{Probe, ProbeSpec};
use cuteafd_engine::prefix::{MarkSlot, PrefixFamily, RefPagePool};
use cuteafd_loader_glm54::families::glm54::{admission::Cards, placement::Glm54Inputs, testing, GlmLoopConfig, LayerPlan};
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_loader_placement::{placement::{graph_reserve, planner::{Allocation as Allocated, CoordinatorDevices, Location}}, plan::checkpoint::{CheckpointView, CoreView}};
use cuteafd_loader_plan::plan::MediaMode;
use serde_json::{json, Value};
use std::{cell::RefCell, collections::{BTreeMap, BTreeSet}, ffi::c_void, rc::Rc};

const GIB: u64 = 1 << 30;
const SPLITS: usize = 12;
/// The drafter of the small model, with its matrices in FP8. Its folder is in the one of the [`Deployment`].
pub(super) const DRAFT: [&str; 2] = ["--draft", "drafter"];

#[derive(clap::Parser)]
struct Line { #[command(flatten)] engine: EngineArgs }

/// The options of a command line, checked as at the start of the server. A repeated option replaces the first one.
pub(super) fn options(line: impl IntoIterator<Item = String>) -> Result<EngineArgs> {
    let command = <Line as clap::CommandFactory>::command().args_override_self(true);
    let matches = command.try_get_matches_from(std::iter::once("glm54".into()).chain(line))?;
    let mut args = <Line as clap::FromArgMatches>::from_arg_matches(&matches)?.engine;
    args.check()?;
    Ok(args)
}

/// A package of the small model with an encoded core, its programs, and what the server plans for it with all experts on the
/// cards.
pub(super) struct Deployment {
    _dir: tempfile::TempDir,
    pub(super) args: EngineArgs,
    pub(super) planned: Planned,
    pub(super) manifest: Value,
}

impl Deployment {
    pub(super) fn new(gpus: usize, vision: MediaMode) -> Result<Self> { Self::with(gpus, vision, |_| false, &[]) }

    /// The matrices that `exact` names are in BF16. `options` come after those that every deployment here has; a drafter
    /// among them is [`DRAFT`].
    pub(super) fn with(gpus: usize, vision: MediaMode, exact: fn(&str) -> bool, options: &[&str]) -> Result<Self> {
        Self::replying(gpus, vision, exact, options, SparkReplyFormats::default())
    }

    /// Stock `#37900` `fitq v2.0.1` small deployment (`--head fq6 --vision fq6 --protect auto` BF16
    /// `shared_experts.{gate,up,down}_proj`, `q_a`, `kv_a`, `kv_b`, plus BF16 dense `mlp.down_proj` and `o_proj`).
    /// When `drop_input_split_bf16_live` is true, strips `draft_bf16_k1024_n6144_live` and
    /// `draft_bf16_k8192_n6144_live` to simulate a standalone `glm54`-only AOT build.
    pub(super) fn stock_fitq2(
        gpus: usize,
        vision: MediaMode,
        options: &[&str],
        drop_input_split_bf16_live: bool,
    ) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let [model, installed] = ["model", "programs"].map(|name| dir.path().join(name));
        for folder in [&model, &installed] { std::fs::create_dir(folder)?; }
        let mut line = ["--native-lib", "none", "--rtx-expert-layers", "all", "--max-context-tokens", "8192", "--pool-tokens", "16384",
            "--max-sequences", "4", "--decode-rows", "64", "--prefill-rows", "256", "--prefill-waves", "1"].map(String::from).to_vec();
        line.extend(["--snapshot".into(), model.display().to_string(), "--manifest".into(), installed.join("PROGRAMS.json").display().to_string()]);
        line.extend(["--vision".into(), if vision == MediaMode::Off { "off" } else { "auto" }.into()]);
        if gpus == 2 { line.extend(["--split-device".into(), "1".into()]); }
        let mut args = self::options(line.into_iter().chain(options.iter().map(|option| option.to_string())))?;
        if let Some(draft) = &mut args.draft {
            *draft = dir.path().join(&*draft);
            std::fs::create_dir(&*draft)?;
            testing::write_small_drafter(draft);
        }
        let cfg = testing::small().with_kv_cache(args.mla_kv_cache);
        let protect_auto = |name: &str| {
            !name.contains(".layers.78.")
                && (name.ends_with(".self_attn.q_a_proj.weight")
                    || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight")
                    || name.ends_with(".self_attn.kv_b_proj.weight")
                    || name.contains(".mlp.shared_experts.")
                    || name.ends_with(".layers.0.mlp.down_proj.weight")
                    || name.ends_with(".layers.1.self_attn.o_proj.weight")
                    || name.ends_with(".layers.0.self_attn.indexer.wk.weight")
                    || name.ends_with(".layers.0.self_attn.indexer.wq_b.weight"))
        };
        testing::write_stock_fitq2_with(&cfg, &model, protect_auto, |_| "fq6", testing::expert_code, false, true, |_| {});
        let view = CheckpointView::select(&model, CoreView::Original)?;
        let catalog = testing::open(cfg.clone(), &view)?;
        let path = testing::install(&installed, &cfg, catalog.routed_programs(&view)?, |_| 1 << 20);
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        if drop_input_split_bf16_live {
            manifest["programs"].as_array_mut().context("programs")?.retain(|entry| {
                !matches!(entry["name"].as_str(), Some("draft_bf16_k1024_n6144_live" | "draft_bf16_k8192_n6144_live"))
            });
        }
        for entry in manifest["programs"].as_array_mut().context("programs")? {
            for key in ["pointers", "scalars"] { if entry.get(key).is_none() { entry[key] = json!([]); } }
        }
        for gpus in [1, 2] { for phase in [Phase::Decode, Phase::Prefill] { operands(&cfg, &mut manifest, gpus, phase)?; } }
        std::fs::write(&path, manifest.to_string())?;
        let sms = &[1, 1][..gpus];
        let (launch, prefill) = open_catalog(&args, &view, testing::open(testing::small(), &view)?, sms)?;
        let planned = Planned::solve(&args, launch, prefill, sms, Machine { cards: Cards::Planned(vec![95 * GIB; gpus]),
            sparks: vec![115 * GIB; args.peers.len()], host: (256 * GIB, 240 * GIB) }, SparkReplyFormats::default())?;
        Ok(Self { _dir: dir, args, planned, manifest })
    }

    fn replying(gpus: usize, vision: MediaMode, exact: fn(&str) -> bool, options: &[&str], replies: SparkReplyFormats) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let [model, installed] = ["model", "programs"].map(|name| dir.path().join(name));
        for folder in [&model, &installed] { std::fs::create_dir(folder)?; }
        let mut line = ["--native-lib", "none", "--rtx-expert-layers", "all", "--max-context-tokens", "8192", "--pool-tokens", "16384",
            "--max-sequences", "4", "--decode-rows", "64", "--prefill-rows", "256", "--prefill-waves", "1"].map(String::from).to_vec();
        line.extend(["--snapshot".into(), model.display().to_string(), "--manifest".into(), installed.join("PROGRAMS.json").display().to_string()]);
        line.extend(["--vision".into(), if vision == MediaMode::Off { "off" } else { "rtx" }.into()]);
        if gpus == 2 { line.extend(["--split-device".into(), "1".into()]); }
        let mut args = self::options(line.into_iter().chain(options.iter().map(|option| option.to_string())))?;
        if let Some(draft) = &mut args.draft {
            *draft = dir.path().join(&*draft);
            std::fs::create_dir(&*draft)?;
            testing::write_small_drafter(draft);
        }
        let cfg = testing::small().with_kv_cache(args.mla_kv_cache);
        testing::write_as(&cfg, &model, exact, |_| {});
        let view = CheckpointView::select(&model, CoreView::Original)?;
        // The small model has no config of its own, so its catalog comes from here.
        let catalog = testing::open(cfg.clone(), &view)?;
        let path = testing::install(&installed, &cfg, catalog.routed_programs(&view)?, |_| 1 << 20);
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        for entry in manifest["programs"].as_array_mut().context("programs")? {
            for key in ["pointers", "scalars"] { if entry.get(key).is_none() { entry[key] = json!([]); } }
        }
        if let Some(owner) = MlaSealOwner::new(cfg.kv_cache, true) {
            for (name, program) in owner.names("glm54", MlaBmsNames::Kv { mixed: false }).into_iter().zip(MlaBmsProgram::ALL) {
                let entry = manifest["programs"].as_array_mut().context("programs")?.iter_mut().find(|entry| entry["name"] == *name).context(name)?;
                entry["pointers"] = program.pointers().iter().map(|name| json!({"name": name})).collect();
                entry["scalars"] = program.scalar_kinds().iter().map(|kind| json!({"type": if *kind == b'l' { "int64" } else { "int32" }})).collect();
                entry["capacity_rows"] = 4096.into();
                entry["geometry"] = owner.geometry(program);
            }
        }
        for gpus in [1, 2] { for phase in [Phase::Decode, Phase::Prefill] { operands(&cfg, &mut manifest, gpus, phase)?; } }
        std::fs::write(&path, manifest.to_string())?;
        let sms = &[1, 1][..gpus];
        let (launch, prefill) = open_catalog(&args, &view, testing::open(testing::small(), &view)?, sms)?;
        let planned = Planned::solve(&args, launch, prefill, sms, Machine { cards: Cards::Planned(vec![95 * GIB; gpus]),
            sparks: vec![115 * GIB; args.peers.len()], host: (256 * GIB, 240 * GIB) }, replies)?;
        Ok(Self { _dir: dir, args, planned, manifest })
    }
}

/// Gives the programs of a launch list the operands that the list has for them. That they are the right ones is checked
/// against the built library.
fn operands(cfg: &GlmLoopConfig, manifest: &mut Value, gpus: usize, phase: Phase) -> Result<()> {
    let plan = LayerPlan::new(cfg);
    let schedule = if gpus == 1 { Schedule::new(cfg, &plan, &[]) } else { Schedule::pair(cfg, &plan, &[], phase) };
    let table = Table { offset: 0, width: 1, stride: 1 };
    let shape = Shape { first: 0, rows: 1, history: table, window: table };
    let routes = if phase == Phase::Prefill { vec![Route::Prefill] } else { vec![Route::decode(64)?, Route::decode(128)?] };
    let mut wanted = Vec::new();
    for (route, gpu) in routes.into_iter().flat_map(|route| (0..gpus).map(move |gpu| (route, gpu))) {
        let rank = Rank { gpus, gpu, splits: if gpus == 2 { SPLITS } else { 0 }, admitted_pages: 64 };
        for op in &schedule.ops {
            let Op::Program { kernel, pointers, scalars: values } = op else { continue };
            wanted.push((name(cfg, *kernel, route, rank), pointers.iter().map(|&(operand, _)| operand).collect::<Vec<_>>(),
                scalars(values, &shape, route, rank, 1)?.into_iter().map(|value| if matches!(value, Scalar::I64(_)) { "int64" } else { "int32" }).collect::<Vec<_>>()));
        }
    }
    let suffix = cfg.kv_cache.fp8_base_program_suffix(true);
    wanted.extend([format!("glm54_paged_staging_gather_kv{suffix}"), "glm54_paged_staging_gather_index".into()].map(|name| (name, vec!["pool", "table", "staging"], vec!["int32"; 3])));
    for entry in manifest["programs"].as_array_mut().context("programs")? {
        let Some((_, pointers, scalars)) = wanted.iter().find(|(name, ..)| entry["name"] == **name) else { continue };
        entry["pointers"] = pointers.iter().map(|name| json!({"name": name})).collect();
        entry["scalars"] = scalars.iter().map(|kind| json!({"type": kind})).collect();
        entry["capacity_rows"] = 4096.into();
        // A decode step's rows are counted on the card.
        if entry["name"].as_str().is_some_and(|name| name.ends_with("_live")) {
            entry["pointers"].as_array_mut().context("pointers")?.push(json!({"name": "live_rows_ptr"}));
            entry["geometry"]["live_rows"] = true.into();
        }
    }
    Ok(())
}

/// Half of the experts of `layers`, or all of them, without anything in them. Like the real ones it has one allocation for all
/// weights and several for its scratch.
struct Stub<'a> { rank: u8, layers: Vec<usize>, weights: (String, Buffer), output: Allocation<'a>, scratch: Vec<Allocation<'a>> }

impl<'a> Stub<'a> {
    fn new(device: Device<'a>, rank: u8, inputs: &Glm54Inputs) -> Result<Self> {
        let [scratch, output] = inputs.card_experts.workspace;
        let mut layers = inputs.routed.clone();
        layers.sort_unstable();
        let arena = inputs.card_experts.arenas[usize::from(rank)].last().context("no layers")?;
        let id = arena.id().replace(&format!(".gpu.{rank}."), &format!(".gpu.{}.", device.id));
        let weights = (id, Buffer { ptr: (1usize << 56) as *mut c_void, bytes: arena.bytes(), device_id: device.id, flags: 0 });
        let scratch = [scratch as usize - 4096 - 64, 4096, 64].into_iter().map(|bytes| Allocation::new(device, bytes, TEST)).collect::<Result<_>>()?;
        Ok(Self { rank, layers, weights, output: Allocation::new(device, output as usize, TEST)?, scratch })
    }
}

impl RtxExpertLayer for Stub<'_> {
    fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        let (id, buffer) = &self.weights;
        for (n, layer) in self.layers.iter().enumerate() {
            inventory.weight_view(&format!("{name}.weight.{layer}.0"), view(*buffer, n * 64, 64)?, WeightArenaBacking { id, buffer: *buffer, kind: MemoryKind::Experts })?;
        }
        // Every program has buffers of its own, and all of them share one.
        for (n, own) in self.scratch[1..].iter().enumerate() {
            inventory.device(&format!("{name}.execution.{n}.storage.0"), own.buffer)?;
            inventory.backed_device(&format!("{name}.execution.{n}.shared.scratch"), self.scratch[0].buffer, self.scratch[0].buffer)?;
        }
        inventory.device(&format!("{name}.output"), self.output.buffer)
    }
    fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
    fn partial(&self) -> PartialDtype { PartialDtype::F32 }
    fn uses_fp8_input(&self) -> bool { true }
    fn layers(&self) -> &[usize] { &self.layers }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize { self.output.buffer.bytes + self.scratch.iter().map(|part| part.buffer.bytes).sum::<usize>() }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(&mut self, _: usize, _: usize, input: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
        ensure!(matches!(input, ExpertInput::Fp8K32(_)), "the experts read the FP8 rows");
        Ok(())
    }
}

/// Builds the engine and the host side of `deployment` on the fixture and hands them to `run`.
pub(super) fn on_fixture(deployment: &Deployment, calls: bool, run: impl for<'a> FnOnce(&Fixture, &'a NativeLibrary, Engine<'a>, Host<'a>) -> Result<()>) -> Result<()> {
    // The drafter of a plan doesn't run here, so nothing reads its taps.
    with_programs(deployment, calls, &[], |fixture, library, _, engine, host| run(fixture, library, engine, host))
}

/// As [`on_fixture`], with the programs for what else is loaded, and with the `taps` of a drafter.
pub(super) fn with_programs(deployment: &Deployment, calls: bool, taps: &[usize],
    run: impl for<'a> FnOnce(&Fixture, &'a NativeLibrary, &'a Programs<'a>, Engine<'a>, Host<'a>) -> Result<()>) -> Result<()> {
    with_programs_extent(deployment, calls, taps, false, run)
}

/// As [`with_programs`], with optional `extent_only` (virtual device extents, zero physical RAM) and draft BF16
/// projection entries in the manifest so tests can mount the real [`Drafter`] in both FP8 and BF16 modes.
fn with_programs_extent(
    deployment: &Deployment,
    calls: bool,
    taps: &[usize],
    extent_only: bool,
    run: impl for<'a> FnOnce(&Fixture, &'a NativeLibrary, &'a Programs<'a>, Engine<'a>, Host<'a>) -> Result<()>,
) -> Result<()> {
    let (launch, inputs) = (&deployment.planned.launch, &deployment.planned.inputs);
    let gpus = launch.shape.gpus;
    let fixture = Fixture::build_with_live_rows()?;
    let library = fixture.load()?;
    fixture.enable_f32_add_event(&library)?;
    if extent_only { fixture.extent_only(&library)?; }
    let ids = deployment.args.devices();
    for &id in &ids { fixture.configure_memory(&library, id, 96 << 30)?; }
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    let mut manifest = deployment.manifest.clone();
    if let Some(draft) = &inputs.draft {
        let cfg = &draft.drafter.config;
        let shapes = [
            (cfg.hidden, 2 * cfg.intermediate), (cfg.intermediate, cfg.hidden),
            (cfg.hidden * cfg.taps.len(), cfg.hidden), (cfg.hidden, cfg.conv_width()),
            (cfg.hidden, cfg.rank), (cfg.hidden, cfg.qkv_width()),
            (cfg.hidden, 2 * cfg.kv_width()), (cfg.heads * cfg.head_dim, cfg.hidden),
        ].into_iter().collect::<BTreeSet<_>>();
        let entries = manifest["programs"].as_array_mut().context("programs")?;
        for (k, n) in shapes {
            let name = format!("draft_bf16_k{k}_n{n}");
            if entries.iter().any(|entry| entry["name"] == name) { continue; }
            entries.push(json!({
                "name": name,
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
                "scalars": [{"type": "int32"}],
                "capacity_rows": crate::shared::speculation::dflash::TAP_ROWS,
                "geometry": {
                    "width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]],
                }
            }));
        }
    }
    fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let programs = devices[0].run(|| library.programs()?.with_manifest_value(manifest))?;
    let engine = Engine::open(&programs, &devices, launch, deployment.planned.pages()?, taps)?;
    let onboard = inputs.routed.iter().copied().collect::<BTreeSet<_>>();
    let halves = if gpus == 2 { Some([Box::new(Stub::new(devices[0], 0, inputs)?) as Box<dyn RtxExpertLayer>, Box::new(Stub::new(devices[1], 1, inputs)?)]) } else { None };
    let mut host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], onboard, halves, calls)?;
    host.usage = deployment.planned.usage(&deployment.args, &library)?;
    run(&fixture, &library, &programs, engine, host)
}

/// Loads the real [`Drafter`] on the CPU fixture (under `recording`, skipping multi-GiB safetensors
/// payload reads while creating the real weight arena, non-weight allocations, and remote bridge). Call [`prime_fixture_drafter`]
/// afterwards to allocate the admitted workspace and prime its ordered metadata upload staging buffers.
fn load_fixture_drafter<'a>(
    library: &'a NativeLibrary,
    programs: &'a Programs<'a>,
    engine: &Engine<'a>,
    admitted: &cuteafd_loader_glm54::families::glm54::draft::LoopDrafter,
) -> Result<(Drafter<'a>, dense::Records)> {
    let target = Target {
        embedding: engine.lead().weights.embedding()?,
        bf16_head: matches!(engine.lead().weights.head()?, super::weights::Loaded::Bf16(_)),
        gpu0: engine.lead().rank_device(),
        gpu1: engine.gpus.get(1).map(|gpu| gpu.rank_device()),
    };
    dense::recording(|| Drafter::load(library, programs, admitted, &target, Fp8Scales::Amax, false))
}

fn prime_fixture_drafter(
    library: &NativeLibrary,
    lead_device: i32,
    drafter: &Drafter<'_>,
    sequences: usize,
) -> Result<()> {
    let draft_device = Device { library, id: drafter.common.device().map_or(lead_device, |device| device.id) };
    draft_device.run(|| {
        *drafter.common.workspace.borrow_mut() = Some(drafter.common.workspace(sequences)?);
        drafter.common.prime_metadata()
    })
}

/// One step over `rows` rows of slot 0 from `start` on, with its route check on two GPUs.
fn step<'a>(engine: &Engine<'a>, host: &mut Host<'a>, window: &RefCell<super::window::WindowPool>, start: usize, rows: usize, decode: bool) -> Result<()> {
    step_mode(engine, host, window, start, rows, decode, false)
}

fn step_mode<'a>(engine: &Engine<'a>, host: &mut Host<'a>, window: &RefCell<super::window::WindowPool>, start: usize, rows: usize, decode: bool, warm_up: bool) -> Result<()> {
    let pages = (0..128).collect::<Vec<u32>>();
    let rope = RopePositions::default();
    window.borrow_mut().reserve(0, start, rows)?;
    let spans = [Span { slot: 0, pages: &pages, start, rows, rope: &rope }];
    let frame = if decode { engine.begin_decode(&window.borrow(), &spans)? } else { engine.begin_prefill(0, &window.borrow(), &spans, &spans.iter().map(|span| span.start + span.rows).collect::<Vec<_>>())? };
    let mut job = Job { decode, warm_up, tokens: vec![9; rows], heads: vec![Rows { first: rows - 1, rows: 1, to: 0 }], ..Job::default() };
    if let Some(pair) = host.pair() { pair.begin_checks(&[rows], false)?; }
    let all = 0..engine.list(&frame).ops.len();
    engine.run(&frame, all, &mut Call { engine, host, job: &mut job })?;
    engine.drain()?;
    if let Some(pair) = host.pair() { pair.finish_checks()?; }
    window.borrow_mut().commit(0, start + rows)
}

/// The counters of prefill, then those of decode, by physical layer and expert.
fn counters(library: &NativeLibrary, buffer: Buffer) -> Result<Vec<u64>> {
    let mut bytes = vec![0; buffer.bytes];
    // The fixture copies and counts at once, so nothing is queued.
    library.cuda_set_device(buffer.device_id)?;
    library.copy_d2h_quiescent(&mut bytes, buffer)?;
    Ok(bytes.chunks_exact(8).map(|word| u64::from_ne_bytes(word.try_into().unwrap())).collect())
}

fn counter_buffer(host: &Host<'_>) -> Result<Buffer> {
    let usage = host.usage.as_ref().context("nothing counts")?;
    match usage.allocation_receipts()[0].storage { UsageStorage::Device(buffer) => Ok(buffer), UsageStorage::Pinned(_) => bail!("the counters are on the host") }
}

/// An expert for place `n` of a row's routes. Every call of a layer has others, also the two of a looped one.
fn routed_to(logical: usize, row: usize, n: usize, experts: usize) -> usize { (logical * 17 + row * 5 + n) % (experts - 1) }

/// The real host side behind a router with known choices. The Sparks' experts end at the link, which is not there.
struct Routed<'c, 'a> { call: Call<'c, 'a>, taps: usize }

impl StepHost for Routed<'_, '_> {
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()> { self.call.embed(hidden, rows, wave, stream) }
    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let cfg = &self.call.engine.cfg;
        // Rows behind those that count go to the last expert, to which no other row goes.
        let ids = (0..call.route_ids.bytes / 4).map(|at| {
            let row = at / cfg.topk;
            (if row < call.rows { routed_to(call.logical, row, at % cfg.topk, cfg.experts) } else { cfg.experts - 1 }) as u32
        }).flat_map(u32::to_ne_bytes).collect::<Vec<_>>();
        self.call.engine.lead().stream.device.library.copy_h2d(call.route_ids, &ids)?;
        let on_card = self.call.host.on_card(call.physical);
        match self.call.send(call, stream) {
            Err(error) if !on_card => { ensure!(format!("{error:#}").contains("has no Sparks"), "{error:#}"); Ok(()) }
            done => done,
        }
    }
    fn on_card(&self, physical: usize) -> bool { self.call.on_card(physical) }
    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> { if self.call.engine.gpus.len() == 2 { self.call.land(call, stream) } else { Ok(()) } }
    fn tap(&mut self, _: usize, _: Buffer, _: usize, _: *mut c_void) -> Result<()> { self.taps += 1; Ok(()) }
    fn head(&mut self, input: Buffer, rows: usize, stream: *mut c_void) -> Result<()> { self.call.head(input, rows, stream) }
}

/// Every row that a layer routes is counted once at its physical layer in both passes, on one card and on two, wherever the
/// experts are, with the taps of a drafter and without. A decode step's padding isn't counted.
#[test]
fn routes_are_counted_by_physical_layer_in_both_passes() -> Result<()> {
    for (gpus, on_sparks, options) in [(1, true, &[][..]), (1, false, &DRAFT), (2, false, &[]), (2, false, &DRAFT)] {
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, options)?;
        let taps = deployment.planned.taps();
        ensure!(taps.is_empty() == options.is_empty());
        with_programs(&deployment, true, taps, |_, library, _, engine, mut host| {
            // The first four layers stay on the card.
            if on_sparks { host.onboard = CardLayers::new(host.onboard.pinned().iter().copied().take(4).collect(), None); }
            let (cfg, plan) = (engine.cfg.clone(), LayerPlan::new(&engine.cfg));
            let looped = (0..cfg.layers).filter(|&layer| plan.layers.iter().filter(|call| call.physical == layer).count() == 2).count();
            ensure!(looped == 4 && plan.layers.len() == 13, "{looped} looped layers of {}", plan.layers.len());
            let buffer = counter_buffer(&host)?;
            let mut wanted = vec![0u64; 2 * cfg.layers * cfg.experts];
            ensure!(counters(library, buffer)? == wanted, "counted before the first step");
            let window = RefCell::new(engine.window_pool(4)?);
            let (pages, rope) = ((0..128).collect::<Vec<u32>>(), RopePositions::default());
            let mut at = 0;
            // The buckets of 5 and 60 rows are longer than that.
            for (rows, decode) in [(256, false), (65, false), (1, true), (5, true), (60, true)] {
                window.borrow_mut().reserve(0, at, rows)?;
                let spans = [Span { slot: 0, pages: &pages, start: at, rows, rope: &rope }];
                let frame = if decode { engine.begin_decode(&window.borrow(), &spans)? } else { engine.begin_prefill(0, &window.borrow(), &spans, &[at + rows])? };
                let mut job = Job { decode, tokens: vec![9; rows], heads: vec![Rows { first: rows - 1, rows: 1, to: 0 }], ..Job::default() };
                if let Some(pair) = host.pair() { pair.begin_checks(&[rows], false)?; }
                let mut routed = Routed { call: Call { engine: &engine, host: &mut host, job: &mut job }, taps: 0 };
                engine.run(&frame, 0..engine.list(&frame).ops.len(), &mut routed)?;
                ensure!(routed.taps == taps.len(), "{} taps", routed.taps);
                engine.drain()?;
                if let Some(pair) = host.pair() { pair.finish_checks()?; }
                window.borrow_mut().commit(0, at + rows)?;
                at += rows;
                for call in plan.layers.iter().filter(|call| cfg.is_moe(call.physical)) {
                    for (row, n) in (0..rows).flat_map(|row| (0..cfg.topk).map(move |n| (row, n))) {
                        wanted[(usize::from(decode) * cfg.layers + call.physical) * cfg.experts + routed_to(call.logical, row, n, cfg.experts)] += 1;
                    }
                }
                let found = counters(library, buffer)?;
                if let Some(cell) = (0..wanted.len()).find(|&cell| found[cell] != wanted[cell]) {
                    bail!("{gpus} GPUs, on Sparks {on_sparks}, {options:?}, {rows} rows, decode {decode}: layer {} expert {} has {} instead of {}",
                        cell / cfg.experts % cfg.layers, cell % cfg.experts, found[cell], wanted[cell]);
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Without the counters nobody plans, allocates or reads anything for them, and all else is planned as with them.
#[test]
fn counting_routes_can_be_turned_off() -> Result<()> {
    let ids = |deployment: &Deployment| deployment.planned.admitted.solved.facts.allocations.iter().map(|owner| (owner.id.clone(), owner.bytes)).collect::<BTreeSet<_>>();
    for gpus in [1, 2] {
        let [on, off] = [&[][..], &["--expert-usage=false"]].map(|options| Deployment::with(gpus, MediaMode::Off, |_| false, options));
        let (on, off) = (on?, off?);
        let (with, without) = (ids(&on), ids(&off));
        ensure!(without.is_subset(&with), "{:?}", without.difference(&with).collect::<Vec<_>>());
        let extra = with.difference(&without).map(|(id, _)| id.as_str()).collect::<Vec<_>>();
        ensure!(extra == ["expert-usage.gpu0.counters", "expert-usage.gpu0.pinned", "expert-usage.gpu0.snapshot", "expert-usage.history"], "{extra:?}");
        for (deployment, counts) in [(&on, true), (&off, false)] {
            on_fixture(deployment, true, |_, _, engine, mut host| {
                ensure!(host.usage.is_some() == counts && deployment.args.expert_usage_reader.snapshot()["enabled"] == counts);
                let window = RefCell::new(engine.window_pool(4)?);
                step(&engine, &mut host, &window, 0, 5, true)
            })?;
        }
    }
    Ok(())
}

/// The plan's comparison with reality succeeds on what the engine, host and drafter (with its remote bridge) report, and
/// fails if any one allocation is missing, unprimed, has another size, is on the wrong card, or has a name the plan doesn't know.
#[test]
fn every_allocation_has_its_name_and_size_in_the_plan() -> Result<()> {
    use cuteafd_loader_placement::placement::planner::{Device as PlanDevice, Domain, Location};
    let sparks = ["--peers", "127.0.0.1:19441,127.0.0.1:19442", "--rtx-expert-layers", "0"];
    let swapped = ["--device", "1", "--split-device", "0"];
    let no_usage = ["--expert-usage=false"];
    let [draft, sparks_draft, swapped_draft, bms_draft, no_usage_draft] =
        [&[][..], &sparks, &swapped, &["--mla-kv-cache", "i4m"], &no_usage].map(|options| [options, &DRAFT].concat());
    // The tower on a Spark too.
    let sparks_all = [&sparks_draft[..], &["--vision", "spark"]].concat();
    for (gpus, vision, options) in [(1, MediaMode::Off, &[][..]), (1, MediaMode::Off, &no_usage), (1, MediaMode::Off, &sparks),
        (1, MediaMode::Rtx(None), &draft), (1, MediaMode::Off, &sparks_draft), (1, MediaMode::Rtx(None), &sparks_all),
        (2, MediaMode::Rtx(None), &draft), (2, MediaMode::Off, &swapped_draft), (2, MediaMode::Off, &no_usage_draft),
        (1, MediaMode::Off, &bms_draft)] {
        let deployment = Deployment::with(gpus, vision, |_| false, options)?;
        // Its sources in BF16 are in the plan, one after the other.
        let loading = &deployment.planned.admitted.solved.facts.sequential;
        ensure!(loading.iter().map(|group| group.members.len()).sum::<usize>() == if options.contains(&DRAFT[0]) { 32 } else { 0 }, "{loading:?}");
        let solved = &deployment.planned.admitted.solved;
        let extent_only = deployment.planned.inputs.draft.is_some();
        with_programs_extent(&deployment, true, &[], extent_only, |fixture, library, programs, engine, mut host| {
            let window = Rc::new(RefCell::new(engine.window_pool(4)?));
            let prefix = Prefix::new(&engine.cfg, engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(), window.clone(),
                deployment.planned.inputs.mark_slots)?;
            // The first step brings the memory of the route check without counting warm-up routes.
            step_mode(&engine, &mut host, &window, 0, 5, true, true)?;
            let ids = deployment.args.devices();
            let mut all = [engine.owners()?, host.owners(&ids)?, prefix.planned_owners()].concat();
            let usage_ids = ["expert-usage.gpu0.counters", "expert-usage.gpu0.snapshot", "expert-usage.gpu0.pinned"];
            if deployment.planned.inputs.expert_usage.is_some() {
                for expected in usage_ids {
                    ensure!(all.iter().any(|owner| owner.id == expected), "missing real expert-usage owner {expected}");
                }
                ensure!(!all.iter().any(|owner| owner.id == "expert-usage.history"),
                    "expert-usage.history is a host-heap ring, not a raw buffer receipt");
            } else {
                ensure!(!all.iter().any(|owner| owner.id.starts_with("expert-usage.")),
                    "unexpected expert-usage owner when --expert-usage=false");
            }
            // The host side has no experts here if there is one GPU. Keep `_experts` alive while reconciling addresses.
            let on_cards = deployment.planned.on_cards().len();
            let _experts = if gpus == 1 && on_cards > 0 {
                let experts = Stub::new(Device { library, id: ids[0] }, 0, &deployment.planned.inputs)?;
                all.extend(owners::experts(&ids, on_cards, |inventory| experts.allocation_receipts(inventory, "rank.0"))?);
                Some(experts)
            } else { None };
            if let Some(planned_draft) = &deployment.planned.inputs.draft {
                // Omitting the drafter completely must fail readiness: draft/bridge owners are never fabricated.
                let error = format!("{:#}", owners::check(all.clone(), Vec::new(), solved, &ids)
                    .err().context("nobody notices a missing drafter")?);
                let expected_arena = format!("glm54/draft/{}", ids[usize::from(gpus == 2)]);
                ensure!(error.contains(&expected_arena) && error.contains("glm54.draft.workspace.h"), "{error}");

                let (drafter, _) = load_fixture_drafter(library, programs, &engine, &planned_draft.drafter)?;
                host.drafter = Some(drafter);
                // Before workspace allocation + prime_metadata, missing draft workspaces/uploads must fail readiness.
                let unprimed = host.draft_receipts(&ids)?;
                let error = format!("{:#}", owners::check(all.clone(), unprimed, solved, &ids)
                    .err().context("nobody notices an unprimed drafter")?);
                ensure!(error.contains("glm54.draft.workspace.h") && error.contains("glm54.draft.context_positions.upload"), "{error}");

                prime_fixture_drafter(library, ids[0], host.drafter.as_ref().unwrap(), planned_draft.drafter.capacity.max_batch_sequences)?;
            }
            let draft_receipts = host.draft_receipts(&ids)?;
            let check = |owners, draft| owners::check(owners, draft, solved, &ids);
            check(all.clone(), draft_receipts.clone()).with_context(|| format!("{gpus} GPUs ({options:?})"))?;
            if deployment.planned.inputs.expert_usage.is_some() {
                let without_usage = all.iter().filter(|owner| !owner.id.starts_with("expert-usage.")).cloned().collect();
                let error = format!("{:#}", check(without_usage, draft_receipts.clone())
                    .err().context("nobody notices missing expert-usage receipts")?);
                for expected in usage_ids {
                    ensure!(error.contains(expected), "missing {expected} from error: {error}");
                }
            } else {
                let mut bogus_usage = all.clone();
                bogus_usage.push(Owner { id: "expert-usage.gpu0.counters".into(), card: Some(ids[0]), address: 0xdead_0000, bytes: 256 });
                let error = format!("{:#}", check(bogus_usage, draft_receipts.clone())
                    .err().context("nobody notices unexpected expert-usage receipt when disabled")?);
                ensure!(error.contains("expert-usage.gpu0.counters"), "{error}");
            }
            if let [group, ..] = &loading[..] {
                // A load buffer that is still in use when the server is ready isn't passed over.
                let mut held = solved.clone();
                held.facts.sequential[0].members[0].lifetime.last = cuteafd_loader_placement::placement::planner::Phase::Ready;
                let error = format!("{:#}", owners::check(all.clone(), draft_receipts.clone(), &held, &ids)
                    .err().context("nobody notices a load buffer that stays")?);
                ensure!(error.contains(&group.id), "{error}");
            }
            if let [a, b] = ids[..] {
                // Everything is there in its size, but on the wrong card.
                let error = format!("{:#}", owners::check([engine.owners()?, prefix.planned_owners()].concat(), Vec::new(), solved, &[b, a])
                    .err().context("nobody notices swapped cards")?);
                ensure!(error.contains("glm54.scratch.0") && error.contains("glm54.scratch.1"), "{error}");
                let error = format!("{:#}", host.owners(&[b, a]).err().context("nobody notices the experts on swapped cards")?);
                ensure!(error.contains("is on GPU"), "{error}");
                if host.drafter.is_some() {
                    let error = format!("{:#}", host.draft_receipts(&[b, a]).err().context("nobody notices draft bridge on swapped cards")?);
                    ensure!(error.contains("wrong logical GPU"), "{error}");
                }
            }
            for n in 0..all.len() {
                let (mut lost, mut short, mut renamed) = (all.clone(), all.clone(), all.clone());
                let Owner { id, .. } = lost.remove(n);
                short[n].bytes -= 1;
                renamed[n].id += ".x";
                let mut wrong = vec![("missing", lost), ("short", short), ("renamed", renamed)];
                // The other card has another allocation of the same size at the same place.
                if let (Some(card), [a, b]) = (all[n].card, &ids[..]) {
                    let mut moved = all.clone();
                    moved[n].card = Some(a + b - card);
                    wrong.push(("on the other card", moved));
                }
                for (what, owners) in wrong {
                    ensure!(check(owners, draft_receipts.clone()).is_err(), "nobody notices that {id} is {what}");
                }
            }
            // Negative mutations on every actual draft & bridge root receipt (skipping weight views, which are checked by `owners::draft`).
            let draft_roots = draft_receipts.iter().enumerate()
                .filter(|(_, r)| r.allocation.view.is_none())
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            if deployment.planned.inputs.draft.is_some() {
                let expected_arena = format!("glm54/draft/{}", ids[usize::from(gpus == 2)]);
                ensure!(draft_roots.iter().any(|&i| draft_receipts[i].allocation.id == expected_arena),
                    "missing aligned draft weight arena {expected_arena}");
                ensure!(draft_roots.iter().any(|&i| draft_receipts[i].allocation.id == "glm54.draft.workspace.h"));
                if gpus == 2 {
                    ensure!(draft_roots.iter().any(|&i| draft_receipts[i].allocation.id == "glm54.draft.bridge.taps"));
                    ensure!(draft_roots.iter().any(|&i| draft_receipts[i].allocation.id == "glm54.draft.bridge.exchange.0.recv.0"));
                    ensure!(draft_roots.iter().any(|&i| draft_receipts[i].allocation.id == "glm54.draft.bridge.exchange.1.abort"));
                }
            }
            for n in draft_roots {
                let id = draft_receipts[n].allocation.id.clone();
                let is_arena = draft_receipts[n].allocation.group == "weight arena";
                let mut lost = draft_receipts.clone();
                lost.remove(n);
                if is_arena {
                    // Remove its weight views too so `owners::draft` passes and `reconcile` rejects the missing arena root.
                    lost.retain(|r| r.allocation.view.as_ref().is_none_or(|v| v.backing != id));
                }
                let mut short = draft_receipts.clone();
                short[n].allocation.bytes -= 1;
                let mut renamed = draft_receipts.clone();
                if is_arena {
                    // Legacy wrong prefix `glm/draft/` must fail readiness.
                    let legacy = id.replacen("glm54/draft/", "glm/draft/", 1);
                    renamed[n].allocation.id = legacy.clone();
                    for r in &mut renamed {
                        if let Some(v) = &mut r.allocation.view {
                            if v.backing == id { v.backing = legacy.clone(); }
                        }
                    }
                } else {
                    renamed[n].allocation.id.push_str(".x");
                }
                let mut wrong = vec![("missing", lost), ("short", short), ("renamed", renamed)];
                if let Location { device: PlanDevice::Coordinator(rank), domain: Domain::Device } = draft_receipts[n].allocation.location {
                    let other = Location::coordinator(1 - rank);
                    let mut moved = draft_receipts.clone();
                    moved[n].allocation.location = other;
                    if is_arena {
                        for r in &mut moved {
                            if r.allocation.view.as_ref().is_some_and(|v| v.backing == id) {
                                r.allocation.location = other;
                            }
                        }
                    }
                    wrong.push(("on the wrong card", moved));
                }
                for (what, mutated) in wrong {
                    ensure!(check(all.clone(), mutated).is_err(), "nobody notices that draft/bridge {id} is {what}");
                }
            }
            drop(host);
            drop(prefix);
            drop(engine);
            fixture.finish_ordered_uploads(library)?;
            Ok(())
        })?;
    }
    Ok(())
}

/// End-to-end `Backend::check_memory()` with a real loaded remote drafter + bridge on 2 cards (FP8, BF16, swapped
/// physical ordinals, and `--expert-usage=false`), proving missing drafters or missing expert-usage counters fail readiness
/// while a primed drafter + bridge passes. (1-card local drafter reconciliation is covered by
/// [`every_allocation_has_its_name_and_size_in_the_plan`] and [`the_first_draft_allocates_nothing`].)
#[test]
fn backend_check_memory_reconciles_remote_drafter() -> Result<()> {
    for options in [
        &DRAFT[..],
        &["--draft", "drafter", "--draft-fp8", "false"][..],
        &["--device", "1", "--split-device", "0", "--draft", "drafter"][..],
        &["--draft", "drafter", "--expert-usage=false"][..],
    ] {
        let deploy = || Deployment::with(2, MediaMode::Off, |_| false, options);
        let deployment = deploy()?;
        let (args, planned) = (&deployment.args, &deployment.planned);
        let planned_draft = planned.inputs.draft.as_ref().context("planned drafter")?;
        let ids = args.devices();
        let expected_arena = format!("glm54/draft/{}", ids[1]);
        with_programs_extent(&deployment, true, &[], true, |fixture, library, programs, engine, mut host| {
            let sizes = planned.sizes()?;
            let window = engine.window_pool(sizes.slots)?;
            let (drafter, _) = load_fixture_drafter(library, programs, &engine, &planned_draft.drafter)?;
            prime_fixture_drafter(library, ids[0], &drafter, planned_draft.drafter.capacity.max_batch_sequences)?;
            host.drafter = Some(drafter);
            let memory = Memory { plan: planned.admitted.solved.clone(), devices: ids.clone() };
            let backend = Backend::new(engine, host, window, super::media_tests::images(), sizes, memory, args.prefill_packing);
            let _cache = backend.prefix_cache(&planned.prefix(&args.prefix), 1)?;
            backend.check_memory().with_context(|| format!("2-GPU Backend::check_memory ({options:?})"))?;
            drop(_cache);
            drop(backend);
            fixture.finish_ordered_uploads(library)?;
            Ok(())
        })?;
        if planned.inputs.expert_usage.is_some() {
            // Dropping real expert-usage counters must fail readiness even though `expert-usage.history` is external.
            let deployment = deploy()?;
            let (args, planned) = (&deployment.args, &deployment.planned);
            let planned_draft = planned.inputs.draft.as_ref().context("planned drafter")?;
            let ids = args.devices();
            with_programs_extent(&deployment, true, &[], true, |fixture, library, programs, engine, mut host| {
                let sizes = planned.sizes()?;
                let window = engine.window_pool(sizes.slots)?;
                let (drafter, _) = load_fixture_drafter(library, programs, &engine, &planned_draft.drafter)?;
                prime_fixture_drafter(library, ids[0], &drafter, planned_draft.drafter.capacity.max_batch_sequences)?;
                host.drafter = Some(drafter);
                host.usage = None;
                let memory = Memory { plan: planned.admitted.solved.clone(), devices: ids.clone() };
                let backend = Backend::new(engine, host, window, super::media_tests::images(), sizes, memory, args.prefill_packing);
                let _cache = backend.prefix_cache(&planned.prefix(&args.prefix), 1)?;
                let error = format!("{:#}", backend.check_memory().err().context("missing expert usage passed Backend::check_memory")?);
                ensure!(error.contains("expert-usage.gpu0.counters") && error.contains("expert-usage.gpu0.pinned"), "{error}");
                drop(_cache);
                drop(backend);
                fixture.finish_ordered_uploads(library)?;
                Ok(())
            })?;
        }
        // Without a loaded drafter, `Backend::check_memory()` must fail naming the missing draft arena and bridge.
        let deployment = deploy()?;
        let (args, planned) = (&deployment.args, &deployment.planned);
        let ids = args.devices();
        with_programs_extent(&deployment, true, &[], true, |fixture, library, _, engine, host| {
            let sizes = planned.sizes()?;
            let window = engine.window_pool(sizes.slots)?;
            let memory = Memory { plan: planned.admitted.solved.clone(), devices: ids.clone() };
            let backend = Backend::new(engine, host, window, super::media_tests::images(), sizes, memory, args.prefill_packing);
            let _cache = backend.prefix_cache(&planned.prefix(&args.prefix), 1)?;
            let error = format!("{:#}", backend.check_memory().err().context("missing drafter passed Backend::check_memory")?);
            ensure!(error.contains(&expected_arena) && error.contains("glm54.draft.bridge.taps"), "{error}");
            drop(_cache);
            drop(backend);
            fixture.finish_ordered_uploads(library)?;
            Ok(())
        })?;
    }
    Ok(())
}

/// A server's comparison knows the prefix cache, the token selector and the route check of every unit in flight. Its decode
/// steps run as graphs only if it was asked for them, and the golden check can still run them without.
#[test]
fn a_server_compares_its_memory_with_the_plan() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    for graphs in [false, true] {
        let options = ["--prefill-rows", "128", "--prefill-waves", "3", "--decode-graphs", if graphs { "true" } else { "false" }];
        let deployment = Deployment::with(2, MediaMode::Off, |_| false, &options)?;
        let (args, planned) = (&deployment.args, &deployment.planned);
        let reserves = &planned.inputs.graph_reserve;
        ensure!(reserves.len() == 2 && reserves.iter().all(|reserve| (reserve.bytes > 0) == graphs), "graphs {graphs}: {reserves:?}");
        on_fixture(&deployment, true, |fixture, library, engine, host| {
            fixture.trace_program_launches(library)?;
            fixture.configure_capture_nodes(library, 3)?;
            let sizes = planned.sizes()?;
            let window = engine.window_pool(sizes.slots)?;
            let counted = counter_buffer(&host)?;
            let memory = Memory { plan: planned.admitted.solved.clone(), devices: args.devices() };
            let mut backend = Backend::new(engine, host, window, super::media_tests::images(), sizes, memory, args.prefill_packing);
            if args.decode_graphs {
                // A first step runs without graphs before any is made: no program's first launch falls into their measured growth.
                // Only recorded launches are events.
                fixture.record_program_launches(library)?;
                let before = fixture.events()?.len();
                backend.record_graphs(reserves, None)?;
                let events = fixture.events()?;
                ensure!(events[before..].split('[').next().is_some_and(|first| first.contains('k')) && fixture.graph_launches(library)?.is_empty(),
                    "no step ran before the graphs were made, or one ran them");
            }
            let error = format!("{:#}", backend.check_memory().err().context("nobody misses the prefix cache")?);
            ensure!(error.contains("glm54.cache.0.marks") && !error.contains("routes"), "{error}");
            let _cache = backend.prefix_cache(&planned.prefix(&args.prefix), 1)?;
            let before = backend.replayed();
            backend.eagerly(|| backend.check_memory())?;
            ensure!(backend.replayed() == before, "a graph ran in an eager step");
            backend.check_memory()?;
            ensure!((backend.replayed() > before) == graphs, "graphs {graphs}: {} ran", backend.replayed() - before);
            // The first steps of a server are no request's.
            ensure!(counters(library, counted)?.iter().all(|&count| count == 0), "a first step is counted");
            let cfg = &planned.launch.catalog.cfg;
            let mut pool = RefPagePool::new(planned.pages()? * 2, 64);
            let mut placement = Placement { pages: pool.alloc(1).context("a page")?, ..Default::default() };
            backend.score_device(&mut [(&mut placement, &[1, 2, 3])], &pool)?;
            let calls = LayerPlan::new(cfg).layers.iter().filter(|layer| cfg.is_moe(layer.physical)).count();
            let found = counters(library, counted)?;
            let (prefill, decode) = found.split_at(found.len() / 2);
            let sums = [prefill, decode].map(|counts| counts.iter().sum::<u64>() as usize);
            ensure!(sums == [0, 3 * cfg.topk * calls], "graphs {graphs}: {sums:?} routes of 3 rows");
            let mut selector = TokenSelector::new(library, args.token_io.token_select, planned.launch.catalog.cfg.vocab_size, sizes.decode_rows)?;
            backend.selector_ready(&mut selector)?;
            let mut small = TokenSelector::new(library, args.token_io.token_select, planned.launch.catalog.cfg.vocab_size, sizes.decode_rows / 2)?;
            ensure!(backend.selector_ready(&mut small).is_err(), "a selector of another size passes");
            Ok(())
        })?;
    }
    Ok(())
}

/// Decode steps and prefill units run through on the real exchanges, and every operand lies on its GPU inside of an
/// allocation. The route check of two GPUs counts both calls of the looped layers.
#[test]
fn steps_and_units_run_on_the_real_buffers() -> Result<()> {
    for gpus in [1, 2] {
        let deployment = Deployment::new(gpus, MediaMode::Off)?;
        on_fixture(&deployment, true, |fixture, library, engine, mut host| {
            fixture.record_program_launches(library)?;
            let window = RefCell::new(engine.window_pool(4)?);
            let mut at = 0;
            // Over the window's edge, with a second unit over the same pages, and decode steps of any size.
            for (rows, decode) in [(256, false), (65, false), (1, true), (64, true), (17, true), (200, false), (3, true)] {
                step(&engine, &mut host, &window, at, rows, decode).with_context(|| format!("{gpus} GPUs: {rows} rows from {at}"))?;
                at += rows;
            }
            let launches = fixture.program_launches(library)?;
            ensure!(!launches.is_empty());
            let entries = deployment.manifest["programs"].as_array().context("programs")?;
            for launch in &launches {
                let entry = &entries[launch.index as usize];
                for (pointer, &address) in entry["pointers"].as_array().context("pointers")?.iter().zip(&launch.ptrs) {
                    let what = format!("{} {} on GPU {}", entry["name"], pointer["name"], launch.device);
                    let (device, _) = fixture.device_extent(library, address)?.with_context(|| format!("{what} points nowhere"))?;
                    // Only a gather reads the pool of the other GPU.
                    ensure!(device == launch.device || pointer["name"] == "pool", "{what} is on GPU {device}");
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// BMS records: the seal programs run in every bank as pages fill up, in prefill and after a commit, from and into memory of
/// the plan; a snapshot takes the open page along, with the rows of both passes.
#[test]
fn bms_records_run_on_the_real_buffers() -> Result<()> {
    let with = |gpus, options: &[&str]| Deployment::with(gpus, MediaMode::Off, |_| false, &[&["--mla-kv-cache", "i4m"], options].concat());
    let deployment = with(1, &[])?;
    on_fixture(&deployment, true, |fixture, library, engine, mut host| {
        let window = Rc::new(RefCell::new(engine.window_pool(4)?));
        let prefix = Prefix::new(&engine.cfg, vec![(engine.gpus[0].cache.clone(), engine.gpus[0].stream.clone())], window.clone(), deployment.planned.inputs.mark_slots)?;
        let entries = deployment.manifest["programs"].as_array().context("programs")?;
        let banks = engine.gpus[0].cache.layout.banks + engine.gpus[0].cache.layout.looped.len();
        let pages = (0..128).collect::<Vec<u32>>();
        let open = engine.gpus[0].cache.open.clone().context("no open pages")?;
        // Of the first request. The first pass has its banks in front, the second pass those behind them, and a snapshot takes `segment`.
        let staged = (0..banks).map(|bank| Ok(open.bank(bank)?.ptr as u64)).collect::<Result<BTreeSet<_>>>()?;
        ensure!(open.segment().layers == banks && staged.len() == banks, "a snapshot has the open rows of {} banks, not of {banks}", open.segment().layers);
        let mut at = 0;
        // Rows, and the seals per bank: pages that are complete go in one launch, the call's last one in another.
        for (rows, decode, wanted) in [(192, false, 2), (5, false, 0), (59, false, 1), (1, true, 0), (62, true, 0), (1, true, 1), (64, true, 1)] {
            fixture.record_program_launches(library)?;
            step(&engine, &mut host, &window, at, rows, decode).with_context(|| format!("{rows} rows from {at}"))?;
            if decode { engine.lead().bms.as_ref().context("no BMS records")?.seal_committed(&commit_seals(0, &pages, 64, at, at + rows)?, &window.borrow())?; }
            at += rows;
            let launches = fixture.program_launches(library)?;
            let seals = launches.iter().filter(|launch| entries[launch.index as usize]["name"].as_str().is_some_and(|name| name.contains("_bms_seal"))).count();
            ensure!(seals == wanted * banks, "{seals} seals in {banks} banks after {rows} rows up to {at}");
            // The writers of both passes put the open rows where a snapshot takes them from, each into a bank of its own.
            let written = launches.iter().filter_map(|launch| {
                let entry = &entries[launch.index as usize];
                entry["name"].as_str()?.contains("_rank_pack").then_some(())?;
                Some(launch.ptrs[entry["pointers"].as_array()?.iter().position(|pointer| pointer["name"] == KV_BMS_WRITER_POINTERS[0])?])
            }).map(|address| address as u64).collect::<Vec<_>>();
            ensure!(written.len() == banks && written.iter().copied().collect::<BTreeSet<_>>() == staged, "open rows are written to {written:x?}, not to {staged:x?}");
            for launch in &launches {
                let entry = &entries[launch.index as usize];
                for (pointer, &address) in entry["pointers"].as_array().context("pointers")?.iter().zip(&launch.ptrs) {
                    fixture.device_extent(library, address)?.with_context(|| format!("{} {} points nowhere", entry["name"], pointer["name"]))?;
                }
            }
        }
        const OPEN: usize = 40;
        step(&engine, &mut host, &window, at, OPEN, true)?;
        let refused = step(&engine, &mut host, &window, at + OPEN, 64, true);
        window.borrow_mut().commit(0, at + OPEN)?;
        ensure!(refused.is_err_and(|error| format!("{error:#}").contains("past the end of a page")), "a step into the next page");

        // Rows of an open page in every bank, by bytes that stand for their place.
        let (len, row) = (at + OPEN, open.segment().bytes() / banks / 64);
        let pattern = (0..open.segment().bytes()).map(|byte| (byte / row % 251) as u8 + 1).collect::<Vec<_>>();
        let device = engine.gpus[0].stream.device;
        device.run(|| library.copy_h2d(open.slot(0)?, &pattern))?;
        let mut placement = Placement { pages: pages.clone(), len, ..Placement::default() };
        let failed = |error: cuteafd_engine::prefix::BoxError| anyhow::anyhow!("{error}");
        prefix.capture(MarkSlot(0), &placement, len).map_err(failed)?;
        placement.slot = 1;
        // The banks in which another request finds other rows than the first one had. Behind the open rows it finds zeros.
        let mut other_rows = || -> Result<Vec<usize>> {
            engine::poison(device, open.slot(1)?, 0x5a)?;
            prefix.restore(Some(MarkSlot(0)), &mut placement, len).map_err(failed)?;
            prefix.drain().map_err(failed)?;
            let mut found = vec![0; pattern.len()];
            engine.gpus[0].stream.copy_d2h(&mut found, open.slot(1)?)?;
            Ok((0..banks).filter(|bank| {
                let (at, rows) = (bank * 64 * row, OPEN * row);
                found[at..at + rows] != pattern[at..at + rows] || found[at + rows..at + 64 * row].iter().any(|&byte| byte != 0)
            }).collect())
        };
        ensure!(other_rows()?.is_empty(), "other open rows in banks {:?}", other_rows()?);
        // The last open row of the second pass's first layer is another one in the snapshot.
        let histories = engine.gpus[0].cache.layout.banks;
        let mark = prefix.mark_segments(MarkSlot(0)).pop().context("no snapshot")?;
        let changed = mark.addr + mark.bytes as u64 - (open.segment().bytes() - (histories * 64 + OPEN - 1) * row) as u64;
        engine::poison(device, Buffer { ptr: changed as *mut c_void, bytes: row, device_id: 0, flags: 0 }, 0x5a)?;
        ensure!(other_rows()? == [histories], "a changed row of the second pass shows in banks {:?}", other_rows()?);

        // Everything the engine allocates for them is in the plan, and nothing else is.
        let planned = deployment.planned.admitted.solved.facts.allocations.iter().map(|owner| (owner.id.clone(), owner.bytes as u64)).filter(|(id, _)| id.starts_with("glm54.bms.")).collect::<BTreeMap<_, _>>();
        let own = engine.owners()?.into_iter().map(|owner| (owner.id, owner.bytes)).filter(|(id, _)| id.starts_with("glm54.bms.")).collect::<BTreeMap<_, _>>();
        ensure!(planned == own, "planned {planned:#?}, allocated {own:#?}");
        Ok(())
    })?;
    // With Sparks others have three units in flight. The plan and the server ask the same function.
    for (kv, waves, wanted) in [("i4m", None, Some(1)), ("fp8", None, Some(3)), ("i4m", Some("1"), Some(1)), ("i4m", Some("3"), None)] {
        let line = ["--native-lib", "none", "--snapshot", "none", "--manifest", "none", "--mla-kv-cache", kv].into_iter().chain(waves.into_iter().flat_map(|waves| ["--prefill-waves", waves]));
        let found = options(line.map(String::from))?.prefill(4);
        ensure!(found.as_ref().ok().map(|plan| plan.waves) == wanted, "{kv}, {waves:?}: {found:?}");
    }
    for (gpus, options, what) in [(2, &[][..], "#1239"), (1, &["--prefill-waves", "2"], "PREFILL_WAVES=1"), (1, &["--decode-graphs", "true"], "DECODE_GRAPHS=off")] {
        let error = with(gpus, options).and_then(|deployment| on_fixture(&deployment, true, |_, _, _, _| Ok(()))).err().with_context(|| format!("{options:?} on {gpus} GPUs is accepted"))?;
        ensure!(format!("{error:#}").contains(what), "{error:#}");
    }
    on_fixture(&with(1, &[])?, true, |_, _, mut engine, _| {
        let error = engine.record_graphs(&[graph_reserve::current_envelope_bytes(0, GIB)?], None).err().context("graphs are accepted")?;
        ensure!(format!("{error:#}").contains("DECODE_GRAPHS=off"), "{error:#}");
        Ok(())
    })
}

/// Requests with BMS records through the server's backend: scoring in prefill calls and in decode steps from anywhere in a page, and
/// the checks of `glm54-golden`. Every call ends with its page where it has to, and every page that a commit fills is sealed once.
#[test]
fn the_backend_scores_and_checks_bms_records() -> Result<()> {
    let deployment = Deployment::with(1, MediaMode::Off, |_| false, &["--mla-kv-cache", "i4m"])?;
    on_fixture(&deployment, true, |_, library, engine, host| {
        let (planned, args) = (&deployment.planned, &deployment.args);
        let (sizes, kv) = (planned.sizes()?, engine.cfg.kv_cache);
        let images = Glm54Images::from_config(&testing::config(), GlmLoopConfig::from_hf(&testing::config())?.vocab_size as u32)?;
        let window = engine.window_pool(sizes.slots)?;
        let memory = Memory { plan: planned.admitted.solved.clone(), devices: args.devices() };
        let backend = Backend::new(engine, host, window, images, sizes, memory, args.prefill_packing);
        let prefix = PrefixArgs { host_cache_bytes: HostBudget::Bytes(0), prefix_cache_min_tokens: 1, ..planned.prefix(&args.prefix) };
        let tokens = (0..400).map(|n| 100 + n * 7 % 1000).collect::<Vec<u32>>();
        let mut pool = RefPagePool::new(128, 64);
        let pages = pool.alloc(128).context("no pages")?;
        for path in ["prefill", "decode"] {
            // Codex's case first: two scored rows of which one ends a page.
            for (from, len, width) in [(63, 66, 256), (1, 400, 256), (100, 300, 7), (64, 129, 64), (127, 129, 1), (90, 100, 256)] {
                let probe = Some(Probe::new(ProbeSpec { score_from: Some(from), score_path: Some(path.into()), ..ProbeSpec::default() }));
                let mut placement = backend.placement(pages.clone(), 0);
                let scored = probe::score(library, &probe, &tokens[..len], from, width, 64, None, backend.streamed_prefill_scoring(), backend.bms_pages(), &mut placement,
                    |placement, chunk, rows, position| backend.prefill_scoring(placement, chunk, rows, position, &probe, &pool),
                    |placement, chunk| {
                        let start = placement.len;
                        let logits = backend.score_device(&mut [(&mut *placement, chunk)], &pool)?.context("no logits")?;
                        seal_appends(&backend, 64, [(&*placement, start..placement.len)])?;
                        Ok(logits)
                    }).with_context(|| format!("{path}: rows {from}..{len} in calls of {width}"))?;
                let rows = probe.as_ref().context("a probe")?.record().rows.iter().map(|row| row.position).collect::<Vec<_>>();
                ensure!(scored == len - from && placement.len == len - 1 && rows == (from..len).collect::<Vec<_>>(), "{path}: {scored} of {from}..{len} scored: {rows:?}");
                // A prefill call seals its own pages.
                let (sealed, wanted) = (backend.sealed(), if path == "decode" { (len - 1) / 64 - from / 64 } else { 0 });
                ensure!(sealed == wanted, "{path}: rows {from}..{len}: commits sealed {sealed} pages instead of {wanted}");
            }
        }

        let cases = |prompts: usize, prefill: usize, resume_at: Vec<usize>| Cases { title: String::new(), graphs: false, page_rows: 64, scored: 40, cuts_must_match: false, one_route_rows: None,
            prompts: (0..prompts).map(|n| tokens[n * 7..n * 7 + 300].to_vec()).collect(), prefill, decode: 64, waves: 1, decode_rows: 64, every_bucket: false, resume_at, tiers: vec![Tier::Device] };
        let mut report = Report::new("glm54-golden");
        // Five decodes from row 60 to 124, each over the end of page 0.
        golden::check(&backend, prefix.clone(), &[cases(1, 60, Vec::new())], kv, None, &mut report)?;
        let sealed = backend.sealed();
        ensure!(sealed == 5, "{sealed} pages sealed instead of 5");
        // A continuation asks for the logits of 100 rows.
        golden::check(&backend, prefix, &[cases(3, 130, vec![100, 128, 129])], kv, None, &mut report)?;
        ensure!(report.failed().is_empty() && report.checks.len() > 15, "{:?} of {}", report.failed(), report.checks.len());
        Ok(())
    })
}

/// Tests fill the memory between steps. What the engine writes only once stays as it is: a launch reads through an address in
/// the scratch, and a wrong one stops the card.
#[test]
fn filling_the_memory_keeps_what_is_written_once() -> Result<()> {
    let deployment = Deployment::new(1, MediaMode::Off)?;
    on_fixture(&deployment, true, |_, _, engine, _| {
        let gpu = engine.lead();
        let read = |buffer: Buffer| {
            let mut bytes = vec![0; buffer.bytes];
            gpu.stream.copy_d2h(&mut bytes, buffer)?;
            Ok::<_, anyhow::Error>(bytes)
        };
        let parts = gpu.projections.scratch_parts();
        let table = parts["table"];
        let address = read(table)?;
        ensure!(address == (parts["rotated"].ptr as u64).to_le_bytes(), "the table has {address:?}");
        engine.poison(0x5a)?;
        ensure!(read(table)? == address, "the address of the rotated rows is gone");
        for (name, buffer) in parts.into_iter().filter(|(name, _)| *name != "table") {
            let first = view(buffer, 0, buffer.bytes.min(4096))?;
            ensure!(read(first)?.iter().all(|&byte| byte == 0x5a), "{name} was not filled");
        }
        // The mistake of job #34727: the whole allocation.
        super::engine::poison(gpu.stream.device, table, 0x5a)?;
        ensure!(read(table)? != address);
        Ok(())
    })
}

/// One card and two cards both run an `o_proj` in BF16 beside encoded matrices: two cards split its inputs along
/// columns (`CoreSplit::Input`) and reduce the partial outputs across cards.
#[test]
fn an_output_projection_in_bf16_runs_on_one_and_two_cards() -> Result<()> {
    let exact: fn(&str) -> bool = |name| name.ends_with("self_attn.o_proj.weight");
    for gpus in [1, 2] {
        let deployment = Deployment::with(gpus, MediaMode::Off, exact, &[])?;
        on_fixture(&deployment, true, |fixture, _, engine, mut host| {
            let window = Rc::new(RefCell::new(engine.window_pool(4)?));
            step(&engine, &mut host, &window, 0, 65, false)?;
            step(&engine, &mut host, &window, 65, 3, true)?;
            ensure!(!fixture.events()?.contains('+'), "BF16 O used the FP32 partial add");
            if gpus == 2 {
                let planned = &deployment.planned;
                let ids = deployment.args.devices();
                let prefix = Prefix::new(&engine.cfg, engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(),
                    window.clone(), planned.inputs.mark_slots)?;
                let all = [engine.owners()?, host.owners(&ids)?, prefix.planned_owners()].concat();
                let bytes = (planned.launch.shape.most_rows() * engine.cfg.hidden * 2) as u64;
                for gpu in 0..2 {
                    for slot in 0..2 {
                        let id = format!("glm54.peer.{gpu}.recv.{slot}");
                        let owner = all.iter().find(|owner| owner.id == id).with_context(|| format!("missing {id}"))?;
                        ensure!(owner.bytes == bytes, "{id}: expected {bytes} BF16 bytes, got {}", owner.bytes);
                    }
                }
                owners::check(all, Vec::new(), &planned.admitted.solved, &ids)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The check of the routes only knows that the looped layers run twice because the set-up tells it.
#[test]
fn the_route_check_needs_the_calls_of_the_looped_layers() -> Result<()> {
    let deployment = Deployment::new(2, MediaMode::Off)?;
    on_fixture(&deployment, false, |_, _, engine, mut host| {
        let window = RefCell::new(engine.window_pool(4)?);
        let error = step(&engine, &mut host, &window, 0, 5, true).err().context("a check of one call per layer accepts two")?;
        ensure!(format!("{error:#}").contains("call"), "{error:#}");
        println!("{error:#}");
        Ok(())
    })
}

/// What the options ask for is what the plan sizes, what the engine is built with and what its steps launch. Each of these
/// options differs from what a launch without it runs.
#[test]
fn the_engine_runs_what_was_planned() -> Result<()> {
    for (gpus, exact) in [1, 2].into_iter().flat_map(|gpus| ["prefill", "decode", "none"].map(|exact| (gpus, exact))) {
        let what = format!("{gpus} GPUs, core at 16 bits in {exact}");
        let (prefill, decode) = (if exact == "prefill" { "core:exact" } else { "int8" }, if exact == "decode" { "core:exact,rtx:int8" } else { "int8" });
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, &["--mla-kv-cache", "i8", "--exl3-prefill", prefill, "--exl3-decode", decode,
            "--prefill-rows", "128", "--prefill-waves", "2", "--max-sequences", "3", "--pool-tokens", "12288", "--max-context-tokens", "3072",
            "--host-cache-bytes", "1073741824"])?;
        let planned = &deployment.planned;
        let sizes = planned.sizes()?;
        ensure!(planned.admitted.placement.pool_tokens == 12288, "{what}: {} tokens planned", planned.admitted.placement.pool_tokens);
        ensure!((sizes.slots, sizes.decode_rows, sizes.context) == (3, 64, 3072), "{what}: {sizes:?}");
        ensure!((sizes.prefill.rows, sizes.prefill.waves, sizes.prefill.logit_rows) == (128, 2, 64), "{what}: {sizes:?}");
        ensure!(sizes.marks == planned.inputs.mark_slots && sizes.marks > 0, "{what}: {sizes:?}");
        ensure!(planned.prefix(&deployment.args.prefix).host_cache_bytes == HostBudget::Bytes(planned.inputs.host_prefix.quota_bytes));
        let runs = planned.launch.activations().map(|(phase, runs)| (phase, runs.core.is_int8(), runs.routed.is_int8()));
        ensure!(runs == [("prefill", exact != "prefill", true), ("decode", exact != "decode", true)], "{what}: {runs:?}");
        on_fixture(&deployment, true, |fixture, library, engine, mut host| {
            ensure!(engine.cfg.kv_cache == MlaKvLayout::I8, "{what}: {} KV", engine.cfg.kv_cache);
            for gpu in &engine.gpus {
                let pages = gpu.cache.layout.history_pages;
                ensure!(pages as u64 == 12288 / planned.inputs.page_rows(), "{what}: {pages} pages");
            }
            fixture.record_program_launches(library)?;
            let window = RefCell::new(engine.window_pool(sizes.slots)?);
            let entries = deployment.manifest["programs"].as_array().context("programs")?;
            let mut seen = 0;
            for (decode, core) in [(false, runs[0].1), (true, runs[1].1)] {
                step(&engine, &mut host, &window, if decode { 128 } else { 0 }, if decode { 3 } else { 128 }, decode).with_context(|| what.clone())?;
                let launches = fixture.program_launches(library)?;
                let names = launches[seen..].iter().filter_map(|launch| entries[launch.index as usize]["name"].as_str()).collect::<BTreeSet<_>>();
                seen = launches.len();
                // Only the matrices of the layers have INT8 programs; the head has none.
                let head = format!("_n{}", engine.cfg.vocab_size);
                let matrices = names.iter().filter(|name| name.starts_with("dense_trellis_k6_trellis_glm_") && !name.contains(&head)).collect::<Vec<_>>();
                ensure!(!matrices.is_empty(), "{what}: no matrices in {names:?}");
                let suffix = if decode { "_a8_decode_live" } else { "_a8" };
                for name in matrices { ensure!(name.ends_with(suffix) == core && name.contains("_a8") == core, "{what}, decode {decode}: {name}"); }
                let attention = names.iter().filter(|name| name.contains("sparse_mla")).collect::<Vec<_>>();
                ensure!(!attention.is_empty() && attention.iter().all(|name| name.contains("_kvi8")), "{what}: {attention:?}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The start with Sparks up to the first connection. Set-ups that GLM-5.4 can't run stop it, each with what to change.
#[test]
fn a_start_with_sparks_is_planned_or_refused_by_name() -> Result<()> {
    let start = |peers: usize, options: &[&str], prefill, decode| {
        let peers = (0..peers).map(|n| format!("127.0.0.1:{}", 19441 + n)).collect::<Vec<_>>().join(",");
        let options = [&["--peers", &peers, "--rtx-expert-layers", "0"], options].concat();
        Deployment::replying(1, MediaMode::Off, |_| false, &options, SparkReplyFormats { prefill, decode })
    };
    for peers in [2, 3, 4, 5, 6, 7, 8] {
        for decode in [None, Some(SparkReplyFormat::Fp8), Some(SparkReplyFormat::Nvfp4)] {
            let planned = start(peers, &[], None, decode).with_context(|| format!("{peers} Sparks, {decode:?}"))?.planned;
            ensure!(planned.on_cards().is_empty() && planned.on_sparks() == (1..9).collect::<Vec<_>>(), "{:?}", planned.on_sparks());
            ensure!(planned.inputs.sparks == peers && planned.inputs.links.len() == 1);
        }
    }
    let refused = |peers, options: &[&str], prefill, wanted: &[&str]| -> Result<()> {
        let error = format!("{:#}", start(peers, options, prefill, None).err().with_context(|| format!("{peers} Sparks with {options:?} are planned"))?);
        ensure!(wanted.iter().all(|wanted| error.contains(wanted)), "{error}");
        Ok(())
    };
    refused(4, &[], Some(SparkReplyFormat::Fp8), &["SPARK_PREFILL_REPLY_FORMAT", "EXL3_PREFILL=int8"])?;
    refused(9, &[], None, &["not on 9"])?;
    refused(4, &["--exl3-prefill", "exact"], None, &["16-bit experts"])?;
    refused(4, &["--exl3-decode", "exact"], None, &["16-bit experts"])?;
    refused(4, &["--prefix-partial", "on"], None, &["--prefix-partial"])?;
    refused(4, &["--host-cache-bytes", "1"], None, &["1 B", "HOST_CACHE_BYTES to at least 512 MiB", "or to 0 to turn it off"])?;
    refused(4, &["--host-cache-bytes", "511MiB"], None, &["511 MiB", "HOST_CACHE_BYTES to at least 512 MiB", "or to 0 to turn it off"])?;
    let host_off = start(4, &["--host-cache-bytes", "0"], None, None)?;
    ensure!(host_off.planned.inputs.host_prefix.quota_bytes == 0
        && host_off.planned.prefix(&host_off.args.prefix).host_cache_bytes == HostBudget::Bytes(0)
        && host_off.planned.sizes()?.marks > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
    let host_min = start(4, &["--host-cache-bytes", "512MiB"], None, None)?;
    ensure!(host_min.planned.inputs.host_prefix.quota_bytes == 512 << 20
        && host_min.planned.prefix(&host_min.args.prefix).host_cache_bytes == HostBudget::Bytes(512 << 20)
        && host_min.planned.sizes()?.marks == cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
    refused(4, &["--attention-placement", "context"], None, &["two coordinator GPUs"])?;
    refused(4, &["--embedding-placement", "host"], None, &["--embedding-placement gpu"])?;
    refused(4, &["--decode-rows", "128"], None, &["64"])
}

/// Every option that the start settles is in the server's report with the value of the plan, activations included.
#[test]
fn the_report_has_the_values_of_the_plan() -> Result<()> {
    use crate::shared::bench_seam::assert_resolved_args_seam;
    let deployment = Deployment::with(1, MediaMode::Off, |_| false, &["--exl3-prefill", "core:exact"])?;
    let report = || -> Result<()> {
        deployment.args.clone().check()?;
        deployment.planned.publish(&deployment.args);
        Ok(())
    };
    assert_resolved_args_seam::<super::serve::ServeArgs, _>("glm54", &[], report)?;
    let ((), facts) = cuteafd_bench::context::capture_resolved(|| report().unwrap());
    let mut context = cuteafd_bench::context::ServerContext::default();
    facts.apply(&mut context);
    for (name, value) in [("exl3-prefill", "core:exact,rtx:int8"), ("exl3-decode", "int8"), ("mla-kv-cache", "fp8"), ("pool-tokens", "16384"),
        ("max-context-tokens", "8192"), ("decode-rows", "64"), ("prefill-rows", "256"), ("rtx-expert-layers", "8"), ("decode-graphs", "false")] {
        let found = context.settings.iter().find(|setting| setting.name == name).and_then(|setting| setting.value.as_deref());
        ensure!(found == Some(value), "{name}: {found:?}, not {value}");
    }
    Ok(())
}

#[test]
fn draft_load_peak_follows_the_draft_snapshot() -> Result<()> {
    use crate::shared::experts::rtx::push;
    use cuteafd_loader_glm54::families::glm54::placement::Draft;
    use cuteafd_loader_placement::placement::planner::{Lifetime, Phase, ResolvedPlan};
    use rustix::fs::{setxattr, XattrFlags};
    let load = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
    for (gpus, fp8) in [(1, true), (2, true), (2, false)] {
        let options = if fp8 { &DRAFT[..] } else { &["--draft", "drafter", "--draft-fp8", "false"][..] };
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, options)?;
        let planned = &deployment.planned;
        let mounted = &planned.admitted.solved;
        let draft = &planned.inputs.draft.as_ref().unwrap().drafter;
        let file = std::fs::metadata(draft.snapshot.join("model.safetensors"))?.len();
        let files = |plan: &ResolvedPlan| plan.facts.allowances.iter()
            .filter(|a| a.source == "the drafter's weight file").map(|a| (a.location, a.bytes, a.lifetime)).collect::<Vec<_>>();
        assert_eq!(files(mounted), [(Location::HOST, file, load)]);
        let sources = |plan: &ResolvedPlan| plan.facts.sequential.iter()
            .filter(|g| g.id == "glm54.draft.load").map(|g| g.peak()).collect::<Vec<_>>();
        assert_eq!(sources(mounted), if fp8 { vec![2 * 5 * 6144 * 6144] } else { vec![] });
        let staging = |plan: &ResolvedPlan| plan.facts.allocations.iter().filter_map(|a| {
            let name = a.id.strip_prefix("glm54.draft.load.")?;
            assert_eq!(a.lifetime, load);
            Some((name.to_owned(), (a.location, a.bytes)))
        }).collect::<BTreeMap<_, _>>();
        assert_eq!(staging(mounted), BTreeMap::from([("sync_h2d".into(), (Location::PINNED, cuteafd_ffi::SYNC_H2D_CHUNK_BYTES as u64))]));

        // Only the drafter enters the push namespace. The target stays mounted.
        setxattr(&draft.snapshot, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
        let mut inputs = planned.inputs.clone();
        inputs.draft = Some(Draft::new(draft.clone())?);
        let (onboard, _) = deployment.args.onboard(inputs.routed.len());
        let pushed = inputs.admit(inputs.request(onboard, SparkReplyFormats::default()))?.solved;
        assert!(files(&pushed).is_empty() && sources(&pushed).is_empty());
        for budget in &mounted.budgets {
            for phase in [Phase::Load, Phase::PostTargetKv, Phase::Warmup, Phase::Ready, Phase::Growth] {
                assert_eq!(mounted.remaining(&budget.id, phase), pushed.remaining(&budget.id, phase));
            }
        }
        with_programs_extent(&deployment, true, &[], true, |_, library, programs, engine, _| {
            let (_drafter, records) = load_fixture_drafter(library, programs, &engine, draft)?;
            let home = (gpus - 1) as u8;
            let rank = dense::RankLayout::new(records.operands, records.steps, home.into())?;
            let mut expected = BTreeMap::new();
            for gpu in 0..gpus {
                expected.insert(format!("ring.{gpu}"), (Location::PINNED, push::ring_bytes()? as u64));
            }
            assert_eq!(!rank.steps.is_empty(), fp8);
            if fp8 {
                expected.insert("steps".into(), (Location::PINNED, rank.host_staging.bytes()? as u64));
                expected.insert("sync_h2d".into(), (Location::PINNED, rank.host_staging.largest_step as u64));
                expected.insert("scratch".into(), (Location::coordinator(home), dense::STEP_BYTES as u64));
            }
            assert_eq!(staging(&pushed), expected);
            Ok(())
        })?;
    }
    Ok(())
}

/// How the weights of the drafter get on the card.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Weights { Mounted, Pushed }

impl Weights {
    /// Runs `load` as `push::load_alone` does. What a push writes on the card doesn't matter here, so nothing sends it.
    fn land<'a>(self, load: impl FnOnce() -> Result<Drafter<'a>>) -> Result<Drafter<'a>> {
        if self == Self::Mounted { return load(); }
        let (drafter, records) = dense::recording(load)?;
        ensure!(!records.operands.is_empty(), "the drafter asks for no weights");
        Ok(drafter)
    }
}

/// Everything that the first draft needs is allocated and has run once when the start is over, however the weights came. The
/// memory check at the end of the start then sees it, and nothing is allocated while one GPU waits for the other.
#[test]
fn the_first_draft_allocates_nothing() -> Result<()> {
    for (gpus, weights) in [1, 2].into_iter().flat_map(|gpus| [Weights::Mounted, Weights::Pushed].map(|weights| (gpus, weights))) {
        let what = format!("{gpus} GPUs, {weights:?}");
        // Small batches, because the fixture computes most of the drafter.
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, &[&DRAFT[..], &["--draft-sequences", "2"]].concat())?;
        let admitted = &deployment.planned.inputs.draft.as_ref().context("no drafter in the plan")?.drafter;
        with_programs(&deployment, true, &[], |fixture, library, programs, engine, host| {
            fixture.accept_fp8_linear(library)?;
            let (engine, host) = (&engine, &host);
            // Device and pinned buffers that a batch of `sequences` drafts allocates.
            let draft = |drafter: &Drafter<'_>, sequences: usize| -> Result<usize> {
                let before = fixture.events()?.len();
                drafter.common.update(&(0..sequences).map(|slot| ContextRow { tap_row: slot, slot, position: 0 }).collect::<Vec<_>>())?;
                let wanted = (0..sequences).map(|slot| DraftSeq { slot, anchor: 9, position: 1, valid_from: 0 }).collect::<Vec<_>>();
                let drafts = drafter.common.draft_device(&wanted, engine.lead().weights.embedding()?, host.target_head(engine))?;
                ensure!(drafts.len() == sequences);
                Ok(fixture.events()?[before..].matches(['D', 'A']).count())
            };
            let start = || Drafter::start(library, programs, admitted, engine, host, deployment.args.decode_graphs, |load| weights.land(load));
            let drafter = start()?;
            ensure!(drafter.common.is_remote() == (gpus == 2));
            for sequences in [1, drafter.common.max_batch_sequences()] {
                let allocated = draft(&drafter, sequences)?;
                ensure!(allocated == 0, "{what}: the first draft of {sequences} allocates {allocated} buffers");
            }
            // The plan has counted all of it (arena, workspaces, fp8_workspace, and remote bridge), each on its card.
            let ids = deployment.args.devices();
            let named = |allocation: &Allocated| (allocation.id.clone(), (allocation.location, allocation.bytes));
            let of_drafter = |allocation: &&Allocated| allocation.view.is_none() && allocation.location != Location::HOST
                && allocation.lifetime.contains(cuteafd_loader_placement::placement::planner::Phase::Ready, deployment.planned.admitted.solved.facts.phase_order)
                && (allocation.id.starts_with("glm54/draft/") || allocation.id.starts_with("glm54.draft."));
            let receipts = drafter.allocation_receipts(CoordinatorDevices::new(&ids)?)?;
            let found = receipts.iter().map(|receipt| &receipt.allocation).filter(of_drafter).map(named).collect::<BTreeMap<_, _>>();
            let planned = deployment.planned.admitted.solved.facts.allocations.iter().filter(of_drafter).map(named).collect::<BTreeMap<_, _>>();
            ensure!(found == planned && found.contains_key("glm54.draft.fp8_workspace") && found.contains_key("glm54.draft.workspace.logits"),
                "{what}: {found:#?} instead of {planned:#?}");
            drop(drafter);

            // The same drafter without the steps after the load, and without the last one.
            let load = || {
                let lead = engine.lead();
                let target = Target { embedding: lead.weights.embedding()?, bf16_head: false, gpu0: lead.rank_device(),
                    gpu1: engine.gpus.get(1).map(|gpu| gpu.rank_device()) };
                weights.land(|| Drafter::load(library, programs, admitted, &target, Fp8Scales::Amax, false))
            };
            let loaded = draft(&load()?, 1)?;
            let prepared = load()?;
            prepared.common.prepare_workspace()?;
            let prepared = draft(&prepared, 1)?;
            println!("{what}: the first draft allocates {loaded} buffers after the load alone, {prepared} if the drafter is prepared");
            ensure!((loaded > prepared) == (weights == Weights::Pushed), "{what}: {loaded} buffers, {prepared} if prepared");
            ensure!((prepared > 0) == (gpus == 2), "{what}: {prepared} buffers for an unbound drafter");
            Ok(())
        }).context(what)?;
    }
    Ok(())
}

/// The programs that a context update and a draft launch: their order, their scalars and which of their operands are the
/// same buffer, on one GPU and behind the bridge. Work on the shared drafter for another model must not change them, and
/// would show here. After a wanted change the test leaves what it found in the temporary folder, to replace the pin.
#[test]
fn the_drafters_launches_are_pinned() -> Result<()> {
    let mut found = String::new();
    for gpus in [1, 2] {
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, &[&DRAFT[..], &["--draft-sequences", "2"]].concat())?;
        let admitted = &deployment.planned.inputs.draft.as_ref().context("no drafter in the plan")?.drafter;
        with_programs(&deployment, true, &[], |fixture, library, programs, engine, host| {
            fixture.accept_fp8_linear(library)?;
            let (engine, host) = (&engine, &host);
            let drafter = Drafter::start(library, programs, admitted, engine, host, deployment.args.decode_graphs, |load| load())?;
            ensure!(drafter.common.is_remote() == (gpus == 2));
            // One row and one draft; then an update over two launches with a row of a second request, and both draft.
            let cases: [(&str, Vec<ContextRow>, Vec<DraftSeq>); 2] = [
                ("one row, one draft", vec![ContextRow { tap_row: 0, slot: 0, position: 0 }],
                    vec![DraftSeq { slot: 0, anchor: 9, position: 1, valid_from: 0 }]),
                ("69 rows and one of another request, two drafts",
                    (0..69).map(|row| ContextRow { tap_row: row, slot: 0, position: 1 + row })
                        .chain([ContextRow { tap_row: 69, slot: 1, position: 0 }]).collect(),
                    vec![DraftSeq { slot: 0, anchor: 9, position: 70, valid_from: 0 }, DraftSeq { slot: 1, anchor: 9, position: 1, valid_from: 0 }]),
            ];
            for (case, rows, sequences) in cases {
                fixture.record_program_launches(library)?;
                drafter.common.update(&rows)?;
                let drafts = drafter.common.draft_device(&sequences, engine.lead().weights.embedding()?, host.target_head(engine))?;
                ensure!(drafts.len() == sequences.len());
                let launches = fixture.program_launches(library)?;
                ensure!(!launches.is_empty(), "{gpus} GPUs, {case}: nothing was launched");
                // Addresses differ from run to run; which operands share one does not.
                let mut seen = Vec::new();
                for launch in launches {
                    let operands = launch.ptrs.iter().map(|&address| match seen.iter().position(|&known| known == address) {
                        Some(at) => at,
                        None => { seen.push(address); seen.len() - 1 }
                    }).collect::<Vec<_>>();
                    found += &format!("{gpus} GPUs, {case}: program {} on GPU {}, scalars {:?}, operands {operands:?}\n",
                        launch.index, launch.device, launch.scalars);
                }
            }
            Ok(())
        }).with_context(|| format!("{gpus} GPUs"))?;
    }
    if found != include_str!("draft_launches.txt") {
        let path = std::env::temp_dir().join("glm54-draft-launches.txt");
        std::fs::write(&path, &found)?;
        bail!("the drafter launches something else than the pin says; what it launches is in {}", path.display());
    }
    Ok(())
}

pub(super) use crate::shared::decode_graph::sections::testing::GRAPHS;
use crate::shared::decode_graph::sections::testing::{Launched, Trace};

/// What every one of `steps`, one after the other in a sequence, launches.
fn arm<'a>(engine: &Engine<'a>, host: &mut Host<'a>, trace: &mut Trace<'_, 'a>, steps: &[(usize, bool)]) -> Result<Vec<Launched>> {
    let window = RefCell::new(engine.window_pool(4)?);
    let mut at = 0;
    steps.iter().map(|&(rows, decode)| {
        let done = trace.of(|| step(engine, host, &window, at, rows, decode)).with_context(|| format!("{rows} rows from {at}"));
        at += rows;
        done
    }).collect()
}

/// With graphs a step launches what it launches without: the same programs with the same operands in the same order, whichever
/// step the graph was recorded in. A graph that forgets the width of the page table is noticed.
#[test]
fn graphs_launch_what_eager_steps_do() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    let _lazy = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
    for gpus in [1, 2] {
        let deployment = Deployment::new(gpus, MediaMode::Off)?;
        on_fixture(&deployment, true, |fixture, library, mut engine, mut host| {
            fixture.trace_program_launches(library)?;
            fixture.configure_capture_nodes(library, 3)?;
            let mut trace = Trace::new(fixture, library);
            // Buckets of 1, 8 and 64 rows with a table of 64 pages, then with one of 128.
            let steps = [(1, true), (5, true), (7, true), (1, true), (64, true), (60, true)].into_iter().chain([(256, false); 16])
                .chain([(6, true), (1, true), (8, true)]).collect::<Vec<_>>();
            // The fixture records the native FP32 add as '+'. Joins run outside the local graphs,
            // once per rank and logical O projection, including on a replay.
            let expected = if gpus == 2 { steps.len() * gpus * LayerPlan::new(&engine.cfg).layers.len() } else { 0 };
            let adds = || fixture.events().map(|events| events.matches('+').count());
            let before = adds()?;
            let eager = arm(&engine, &mut host, &mut trace, &steps)?;
            assert_eq!(adds()? - before, expected, "TP{gpus} eager O joins");
            ensure!(eager.iter().all(|(launches, recorded)| *recorded == 0 && launches[..gpus].iter().all(|launches| !launches.is_empty())));
            let reserves = (0..gpus).map(|gpu| graph_reserve::current_envelope_bytes(gpu, GIB)).collect::<Result<Vec<_>, _>>()?;
            engine.record_graphs(&reserves, None)?;
            let before = adds()?;
            let graphs = arm(&engine, &mut host, &mut trace, &steps)?;
            assert_eq!(adds()? - before, expected, "TP{gpus} O joins with graphs");
            let recorded = graphs.iter().map(|(_, recorded)| *recorded).collect::<Vec<_>>();
            println!("{gpus} GPUs, graphs recorded by step: {recorded:?}");
            for (n, (graph, eager)) in graphs.iter().zip(&eager).enumerate() { ensure!(graph.0 == eager.0, "{gpus} GPUs: step {n} launches something else"); }
            // Bucket 8 again, bucket 1 again, bucket 64 again; with the wider table only the sections that read it.
            ensure!(recorded[0] > 0 && recorded[1] == recorded[0] && recorded[2..4] == [0, 0] && recorded[4] == recorded[0] && recorded[5] == 0, "{recorded:?}");
            ensure!(recorded[22] > 0 && recorded[22] < recorded[1] && recorded[23] == recorded[22] && recorded[24] == 0, "{recorded:?}");
            ensure!(engine.graphs.as_ref().context("no graphs")?.held().iter().sum::<usize>() == recorded.iter().sum::<usize>());

            let graphs = engine.graphs.as_mut().context("no graphs")?;
            graphs.clear();
            for section in &mut graphs.sections { section.reads_table = false; }
            let wrong = arm(&engine, &mut host, &mut trace, &steps)?;
            let faults = wrong.iter().zip(&eager).enumerate().filter(|(_, (wrong, eager))| wrong.0 != eager.0).map(|(n, _)| n).collect::<Vec<_>>();
            ensure!(faults == [22, 23, 24], "steps {faults:?} notice a graph for another page table");
            Ok(())
        })?;
    }
    Ok(())
}

/// The graphs that are made in advance run nothing, and are all that short sequences need.
#[test]
fn graphs_can_be_made_in_advance() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    let deployment = Deployment::new(2, MediaMode::Off)?;
    on_fixture(&deployment, true, |fixture, library, mut engine, mut host| {
        fixture.trace_program_launches(library)?;
        fixture.configure_capture_nodes(library, 3)?;
        let reserves = (0..2).map(|gpu| graph_reserve::current_envelope_bytes(gpu, GIB)).collect::<Result<Vec<_>, _>>()?;
        engine.record_graphs(&reserves, None)?;
        ensure!(fixture.graph_launches(library)?.is_empty(), "a graph ran");
        let held = engine.graphs.as_ref().context("no graphs")?.held();
        let window = RefCell::new(engine.window_pool(4)?);
        let mut at = 0;
        for rows in [1, 3, 8, 16, 17, 48, 64] {
            step(&engine, &mut host, &window, at, rows, true)?;
            at += rows;
        }
        ensure!(held.iter().all(|&held| held > 0) && engine.graphs.as_ref().context("no graphs")?.held() == held, "{held:?}");
        ensure!(!fixture.graph_launches(library)?.is_empty(), "no graph ran");
        Ok(())
    })
}

#[path = "spark_tests.rs"]
mod spark_tests;

#[path = "expert_paging_tests.rs"]
mod expert_paging_tests;

/// End-to-end engine load, decode + prefill + CUDA graph capture/replay, and exact `owners::check`
/// (`memory_report::reconcile`) for stock `#37900` `fitq v2.0.1` (`--head fq6 --vision fq6 --protect auto`
/// BF16 `shared_experts.{gate,up,down}_proj`, dense `mlp.down_proj`, and `o_proj`) on BOTH TP1 & TP2,
/// under BOTH union and standalone `glm54` `PROGRAMS.json` builds!
#[test]
fn stock_fitq2_tp1_and_tp2_reconcile_owners_and_run_bf16_down_and_o_proj() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    for gpus in [1usize, 2] {
        for drop_live in [false, true] {
            let deployment = Deployment::stock_fitq2(gpus, MediaMode::Rtx(None), &[], drop_live)?;
            let solved = &deployment.planned.admitted.solved;
            on_fixture(&deployment, true, |fixture, library, mut engine, mut host| {
                fixture.trace_program_launches(library)?;
                fixture.configure_capture_nodes(library, 3)?;
                let window = Rc::new(RefCell::new(engine.window_pool(4)?));
                let prefix = Prefix::new(
                    &engine.cfg,
                    engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(),
                    window.clone(),
                    deployment.planned.inputs.mark_slots,
                )?;
                // Warm-up 1-row decode (leaves *live_rows_ptr = 1 <= smallest graph bucket for CPU-fixture prewarm),
                // then exact owner reconciliation, prefill, and prewarmed graph-captured decode across buckets 1 and 8.
                step_mode(&engine, &mut host, &window, 0, 1, true, true)?;
                let ids = deployment.args.devices();
                let mut all = [engine.owners()?, host.owners(&ids)?, prefix.planned_owners()].concat();
                let on_cards = deployment.planned.on_cards().len();
                let _experts = if gpus == 1 && on_cards > 0 {
                    let experts = Stub::new(Device { library, id: ids[0] }, 0, &deployment.planned.inputs)?;
                    all.extend(owners::experts(&ids, on_cards, |inv| experts.allocation_receipts(inv, "rank.0"))?);
                    Some(experts)
                } else {
                    None
                };
                owners::check(all, Vec::new(), solved, &ids)
                    .with_context(|| format!("TP{gpus} drop_live={drop_live} owner reconciliation"))?;

                // Verify prefill and graph-captured decode execute cleanly on BF16 input-split matrices
                // (`Projections::launch` for shared_experts.down_proj and `Projections::half`+`join` for dense down & o_proj).
                step(&engine, &mut host, &window, 1, 16, false)?;
                let reserves = (0..gpus).map(|gpu| graph_reserve::current_envelope_bytes(gpu, GIB)).collect::<Result<Vec<_>, _>>()?;
                engine.record_graphs(&reserves, None)?;
                step(&engine, &mut host, &window, 17, 1, true)?;
                step(&engine, &mut host, &window, 18, 7, true)?;
                ensure!(!fixture.graph_launches(library)?.is_empty(), "TP{gpus} drop_live={drop_live}: no graph ran");
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// `#1623` R2 Findings 1 & 2: exercises real `Planned::solve` on GLM-5.4 (1-GPU and TP2 Parity)
/// with (a) small remaining Spark capacity (proving finalized Spark capacity governs BOTH admitted
/// `host.prefix.*` bytes/chunks and `planned.inputs.kv_tier_host`, strictly smaller than presolve)
/// and (b) non-default CLI `--prefix-cache-min-tokens 8192` under both `host-ddr5` and `spark`.
#[test]
fn glm54_planned_solve_finalizes_small_spark_capacity_and_cli_min_tokens_8192() -> Result<()> {
    use cuteafd_core::prefix::KvTierPlanMode;

    let sorted_plan_chunks = |plan: &cuteafd_core::prefix::KvTierHostVaultPlan| -> Vec<u64> {
        let mut chunks = plan.pinned_chunk_sizes();
        chunks.sort_unstable();
        chunks
    };

    let solved_prefix_chunks = |planned: &Planned| -> Vec<u64> {
        let mut chunks: Vec<u64> = planned
            .admitted
            .solved
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.view.is_none()
                    && a.location == Location::PINNED
                    && a.id.starts_with("host.prefix.")
            })
            .map(|a| a.bytes)
            .collect();
        chunks.sort_unstable();
        chunks
    };

    let solve = |scratch: bool, gpus: usize,
                      extra_opts: &[&str],
                      spark_bytes_per_rank: u64|
     -> Result<Planned> {
        let dir = tempfile::tempdir()?;
        let [model, installed] = ["model", "programs"].map(|name| dir.path().join(name));
        for folder in [&model, &installed] {
            std::fs::create_dir(folder)?;
        }
        let mut line = [
            "--native-lib", "none",
            "--max-context-tokens", "16384",
            "--pool-tokens", "16384",
            "--max-sequences", "4",
            "--decode-rows", "64",
            "--prefill-rows", "256",
            "--prefill-waves", "1",
            "--vision", "off",
        ]
        .map(String::from)
        .to_vec();
        line.extend([
            "--snapshot".into(),
            model.display().to_string(),
            "--manifest".into(),
            installed.join("PROGRAMS.json").display().to_string(),
        ]);
        if gpus == 2 {
            line.extend(["--split-device".into(), "1".into()]);
        }
        let args = self::options(line.into_iter().chain(extra_opts.iter().map(|s| s.to_string())))?;
        let cfg = testing::small().with_kv_cache(args.mla_kv_cache);
        testing::write_as(&cfg, &model, |_| false, |_| {});
        let view = CheckpointView::select(&model, CoreView::Original)?;
        let catalog = testing::open(cfg.clone(), &view)?;
        let path = testing::install(&installed, &cfg, catalog.routed_programs(&view)?, |_| 1 << 20);
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        for entry in manifest["programs"].as_array_mut().context("programs")? {
            for key in ["pointers", "scalars"] {
                if entry.get(key).is_none() {
                    entry[key] = json!([]);
                }
            }
        }
        for g in [1, 2] {
            for phase in [Phase::Decode, Phase::Prefill] {
                operands(&cfg, &mut manifest, g, phase)?;
            }
        }
        std::fs::write(&path, manifest.to_string())?;
        let sms = &[1, 1][..gpus];
        let (launch, prefill) = open_catalog(&args, &view, testing::open(testing::small(), &view)?, sms)?;
        let machine = Machine {
            cards: Cards::Planned(vec![95 * GIB; gpus]),
            sparks: vec![spark_bytes_per_rank; args.peers.len()],
            host: (256 * GIB, 240 * GIB),
        };
        if !scratch {
            return Planned::solve(&args, launch, prefill, sms, machine, SparkReplyFormats::default());
        }
        let mut planned = Planned::solve_with_record_scratch(&args, launch, prefill, sms, machine, SparkReplyFormats::default())?;
        let raw = planned.inputs.record_scratch().context("no Spark scratch plan")?.raw;
        let fixture = Fixture::build_with_live_rows()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        let devices = args.devices().into_iter().map(|id| Device { library: &library, id }).collect::<Vec<_>>();
        for device in &devices { fixture.configure_memory(&library, device.id, 96 << 30)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
        fixture.accept_program_launches(&library)?;
        let programs = devices[0].run(|| library.programs()?.with_manifest_value(manifest))?;
        let refused = |candidate: &Planned, reason: &str| -> Result<()> {
            let error = candidate.engine(&programs, &devices).err().context("stale scratch accepted")?;
            ensure!(error.to_string().contains(reason), "unexpected startup error: {error:#}");
            Ok(())
        };
        let spark = planned.spark_kv_plan.take();
        refused(&planned, "launch changed")?;
        planned.spark_kv_plan = spark;
        let sparks = std::mem::take(&mut planned.inputs.sparks);
        refused(&planned, "Spark history vault required")?;
        planned.inputs.sparks = sparks;
        let charge = planned.admitted.solved.facts.allocations.iter().position(|a| a.id == "glm54.sparse-kv.0.miss-scratch").unwrap();
        planned.admitted.solved.facts.allocations[charge].bytes -= 1;
        refused(&planned, "was not admitted")?;
        planned.admitted.solved.facts.allocations[charge].bytes += 1;
        let engine = planned.engine(&programs, &devices)?;
        let ids = args.devices();
        let prefix = Prefix::new(&engine.cfg, engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(),
            Rc::new(RefCell::new(engine.window_pool(4)?)), planned.inputs.mark_slots)?;
        assert!(planned.on_cards().is_empty());
        let mut host = Host::on_fixture(&programs, &engine, &planned.launch.dense.cards[0], BTreeSet::new(), None, false)?;
        host.usage = planned.usage(&args, &library)?;
        let owners = [engine.owners()?, host.owners(&ids)?, prefix.planned_owners()].concat();
        owners::check(owners.clone(), vec![], &planned.admitted.solved, &ids)?;
        let missing = owners.iter().filter(|o| !o.id.ends_with(".miss-scratch")).cloned().collect();
        assert!(owners::check(missing, vec![], &planned.admitted.solved, &ids).is_err());
        for rank in 0..gpus {
            let id = cuteafd_loader_glm54::families::glm54::placement::RecordScratchPlan::id(rank);
            assert_eq!(owners.iter().filter(|o| o.id == id).map(|o| o.bytes).collect::<Vec<_>>(), [raw as u64]);
        }
        Ok(planned)
    };
    let solve_case = |gpus, opts: &[&str], bytes| solve(false, gpus, opts, bytes);

    let peers = "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441";
    for gpus in [1usize, 2usize] {
        solve(true, gpus, &["--peers", peers, "--rtx-expert-layers", "0", "--kv-tier", "spark",
            "--host-cache-bytes", "auto", "--prefix-cache-entries", "64", "--prefix-cache-min-tokens", "64"], 115 * GIB)?;
        // 1. Probe Spark baseline usage, then shrink Spark capacity to leave only ~256 MiB/rank
        //    so finalized Spark vault capacity is strictly smaller than presolve!
        let probe = solve_case(
            gpus,
            &[
                "--peers", peers,
                "--rtx-expert-layers", "0",
                "--kv-tier", "spark",
                "--host-cache-bytes", "auto",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", "64",
            ],
            115 * GIB,
        )?;
        let probe_kv = probe.spark_kv_plan.as_ref().context("probe SparkKvTierPlan")?;
        let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
            + probe_kv.spark_plan.per_rank_remaining_bytes[0];
        let tight_spark = 115 * GIB - probe_leftover + (64u64 << 20);

        let tight = solve_case(
            gpus,
            &[
                "--peers", peers,
                "--rtx-expert-layers", "0",
                "--kv-tier", "spark",
                "--host-cache-bytes", "auto",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", "64",
            ],
            tight_spark,
        )?;
        let spark_plan = tight.spark_kv_plan.as_ref().context("tight SparkKvTierPlan")?;
        let final_host = tight.inputs.kv_tier_host.context("finalized kv_tier_host")?;
        let presolve_host = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
            KvTierPlanMode::Spark,
            tight.inputs.raw_host_quota_bytes,
            false,
            &vec![tight_spark; 4],
            None,
            tight.inputs.host_geometry,
            tight.inputs.prefix_entries,
            tight.inputs.prefix_min_tokens,
        )?;
        let expected_final = tight
            .inputs
            .exact_kv_tier_host_plan(KvTierPlanMode::Spark, false, spark_plan.runtime_capacity_units()?)?
            .context("expected exact host plan")?;
        assert_eq!(final_host, expected_final);
        assert!(
            final_host.total_pinned_bytes < presolve_host.total_pinned_bytes,
            "gpus={gpus}: small remaining Spark capacity must shrink admitted host mark vault ({} vs presolve {})",
            final_host.total_pinned_bytes,
            presolve_host.total_pinned_bytes
        );
        let chunks = solved_prefix_chunks(&tight);
        assert_eq!(chunks, sorted_plan_chunks(&final_host));
        assert_eq!(chunks.iter().sum::<u64>(), final_host.total_pinned_bytes);

        // Verify TP2 host geometry parity (64-row logical pages, 1x page bytes, 2x mark bytes).
        assert_eq!(tight.inputs.host_geometry.unit_rows, 64);
        if gpus == 2 {
            assert_eq!(tight.inputs.page_rows(), 128);
        }

        // 2. Non-default CLI `--prefix-cache-min-tokens 8192` under both HostDdr5 and Spark.
        let p_ddr5_64 = solve_case(
            gpus,
            &[
                "--rtx-expert-layers", "all",
                "--kv-tier", "host-ddr5",
                "--host-cache-bytes", "8GiB",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", "64",
            ],
            0,
        )?;
        let p_ddr5_8192 = solve_case(
            gpus,
            &[
                "--rtx-expert-layers", "all",
                "--kv-tier", "host-ddr5",
                "--host-cache-bytes", "8GiB",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", "8192",
            ],
            0,
        )?;
        let plan_64 = p_ddr5_64.inputs.kv_tier_host.context("ddr5 64 plan")?;
        let plan_8192 = p_ddr5_8192.inputs.kv_tier_host.context("ddr5 8192 plan")?;
        assert!(plan_8192.effective_tokens_per_mark > plan_64.effective_tokens_per_mark);
        assert!(plan_8192.mark_slots() < plan_64.mark_slots());
        assert_eq!(
            Some(plan_8192),
            p_ddr5_8192.inputs.exact_kv_tier_host_plan(KvTierPlanMode::HostDdr5, true, 0)?
        );
        assert_eq!(solved_prefix_chunks(&p_ddr5_8192), sorted_plan_chunks(&plan_8192));

        let p_spark_64 = solve_case(
            gpus,
            &[
                "--peers", peers,
                "--rtx-expert-layers", "0",
                "--kv-tier", "spark",
                "--host-cache-bytes", "8GiB",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", "64",
            ],
            tight_spark,
        )?;
        let p_spark_8192 = solve_case(
            gpus,
            &[
                "--peers", peers,
                "--rtx-expert-layers", "0",
                "--kv-tier", "spark",
                "--host-cache-bytes", "8GiB",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", "8192",
            ],
            tight_spark,
        )?;
        let sp_64 = p_spark_64.inputs.kv_tier_host.context("spark 64 plan")?;
        let sp_8192 = p_spark_8192.inputs.kv_tier_host.context("spark 8192 plan")?;
        let sp_plan = p_spark_8192.spark_kv_plan.as_ref().context("spark 8192 kv plan")?;
        assert_eq!(p_spark_8192.inputs.prefix_min_tokens, Some(8192));
        assert!(sp_8192.effective_tokens_per_mark > sp_64.effective_tokens_per_mark);
        assert!(sp_8192.mark_slots() < sp_64.mark_slots());
        assert_eq!(
            Some(sp_8192),
            p_spark_8192.inputs.exact_kv_tier_host_plan(
                KvTierPlanMode::Spark,
                true,
                sp_plan.runtime_capacity_units()?,
            )?
        );
        assert_eq!(solved_prefix_chunks(&p_spark_8192), sorted_plan_chunks(&sp_8192));
    }
    Ok(())
}

/// #1623 R3 regression (Findings 4 & 5): `glm54::admission::finalize_kv_tier_host_with_readmit`
/// and `Planned::finalize_transfer_kv_tier_host` MUST accept a plan stabilizing on the 3rd (final)
/// refinement update and bail after 3 updates without executing a wasted 4th re-admit.
#[test]
fn glm54_kv_tier_refinement_converges_on_third_update_and_bails_without_fourth_readmit() -> Result<()> {
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_loader_glm54::families::glm54::{admission, window::PAGE_ROWS};

    let dir = tempfile::tempdir()?;
    let [model, installed] = ["model", "programs"].map(|name| dir.path().join(name));
    for folder in [&model, &installed] {
        std::fs::create_dir(folder)?;
    }
    let peers = "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441";
    let args = self::options(
        [
            "--native-lib", "none",
            "--max-context-tokens", "16384",
            "--pool-tokens", "16384",
            "--max-sequences", "4",
            "--decode-rows", "64",
            "--prefill-rows", "256",
            "--prefill-waves", "1",
            "--vision", "off",
            "--snapshot", model.to_str().unwrap(),
            "--manifest", installed.join("PROGRAMS.json").to_str().unwrap(),
            "--peers", peers,
            "--rtx-expert-layers", "0",
            "--kv-tier", "spark",
            "--host-cache-bytes", "auto",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "64",
        ]
        .into_iter()
        .map(String::from),
    )?;
    let cfg = testing::small().with_kv_cache(args.mla_kv_cache);
    testing::write_as(&cfg, &model, |_| false, |_| {});
    let view = CheckpointView::select(&model, CoreView::Original)?;
    let catalog = testing::open(cfg.clone(), &view)?;
    let path = testing::install(&installed, &cfg, catalog.routed_programs(&view)?, |_| 1 << 20);
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    for entry in manifest["programs"].as_array_mut().context("programs")? {
        for key in ["pointers", "scalars"] {
            if entry.get(key).is_none() {
                entry[key] = json!([]);
            }
        }
    }
    for phase in [Phase::Decode, Phase::Prefill] {
        operands(&cfg, &mut manifest, 1, phase)?;
    }
    std::fs::write(&path, manifest.to_string())?;

    let solve_for_spark = |spark_bytes: u64| -> Result<Planned> {
        let (launch, prefill) = open_catalog(&args, &view, testing::open(testing::small(), &view)?, &[1])?;
        Planned::solve(
            &args,
            launch,
            prefill,
            &[1],
            Machine {
                cards: Cards::Planned(vec![95 * GIB]),
                sparks: vec![spark_bytes; args.peers.len()],
                host: (256 * GIB, 240 * GIB),
            },
            SparkReplyFormats::default(),
        )
    };

    let probe = solve_for_spark(115 * GIB)?;
    let probe_kv = probe.spark_kv_plan.as_ref().context("probe spark kv plan")?;
    let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
        + probe_kv.spark_plan.per_rank_remaining_bytes[0];
    let spark_base = 115 * GIB - probe_leftover;

    let caps = [
        spark_base + (512u64 << 20),
        spark_base + (256u64 << 20),
        spark_base + (128u64 << 20),
        spark_base + (64u64 << 20),
    ];
    let mut states = Vec::new();
    let mut exacts = Vec::new();
    for cap in caps {
        let p = solve_for_spark(cap)?;
        let comps = p.inputs.spark_kv_components()?;
        let kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &p.admitted.solved,
            p.inputs.sparks,
            PAGE_ROWS as u16,
            &comps,
            None,
        )?;
        let exact = p.inputs.exact_kv_tier_host_plan(
            KvTierPlanMode::Spark,
            false,
            kv.runtime_capacity_units()?,
        )?;
        states.push(p);
        exacts.push(exact);
    }
    for i in 0..exacts.len() {
        for j in (i + 1)..exacts.len() {
            assert_ne!(exacts[i], exacts[j], "GLM-5.4 states {i} and {j} must differ");
        }
    }

    // Converges on 3rd update:
    let mut init_in = states[1].inputs.clone();
    init_in.kv_tier_host = exacts[0];
    let mut calls = 0usize;
    let (final_in, _, kv_plan) = admission::finalize_kv_tier_host_with_readmit(
        init_in,
        states[1].admitted.clone(),
        KvTierPlanMode::Spark,
        false,
        None,
        |refined| {
            calls += 1;
            let next_adm = match calls {
                1 => states[2].admitted.clone(),
                2 => states[3].admitted.clone(),
                3 => states[3].admitted.clone(),
                n => panic!("unexpected extra readmit call #{n}"),
            };
            Ok((refined, next_adm))
        },
    )?;
    assert_eq!(calls, 3);
    assert_eq!(final_in.kv_tier_host, exacts[3]);
    assert!(kv_plan.is_some());

    // Fails after 3 updates without a 4th readmit:
    let mut fail_in = states[1].inputs.clone();
    fail_in.kv_tier_host = exacts[0];
    let mut fail_calls = 0usize;
    let err = admission::finalize_kv_tier_host_with_readmit(
        fail_in,
        states[1].admitted.clone(),
        KvTierPlanMode::Spark,
        false,
        None,
        |refined| {
            fail_calls += 1;
            let next_adm = match fail_calls {
                1 => states[2].admitted.clone(),
                2 => states[3].admitted.clone(),
                3 => states[0].admitted.clone(),
                n => panic!("must not execute wasted 4th readmit (call #{n})"),
            };
            Ok((refined, next_adm))
        },
    )
    .expect_err("non-converging GLM-5.4 refinement must fail");
    assert_eq!(fail_calls, 3);
    assert!(format!("{err:#}").contains("failed to converge within 3 refinement passes"));

    // Finding 5 (`Planned::finalize_transfer_kv_tier_host`):
    // 1) Converges on the 3rd (final) transfer re-admission -> succeeds and updates `spark_kv_plan`.
    let mut transfer_ok = solve_for_spark(caps[1])?;
    transfer_ok.inputs.kv_tier_host = exacts[0];
    transfer_ok.spark_kv_plan = None;
    let mut transfer_ok_calls = 0usize;
    let final_token = transfer_ok.finalize_transfer_kv_tier_host(
        KvTierPlanMode::Spark,
        false,
        0usize,
        |this| {
            transfer_ok_calls += 1;
            this.admitted = match transfer_ok_calls {
                1 => states[2].admitted.clone(),
                2 => states[3].admitted.clone(),
                3 => states[3].admitted.clone(),
                n => panic!("unexpected extra transfer readmit call #{n}"),
            };
            Ok(transfer_ok_calls)
        },
    )?;
    assert_eq!(transfer_ok_calls, 3);
    assert_eq!(final_token, 3);
    assert_eq!(transfer_ok.inputs.kv_tier_host, exacts[3]);
    assert!(transfer_ok.spark_kv_plan.is_some());

    // 2) Never stabilizes within 3 updates -> fails closed without a wasted 4th transfer re-admit.
    let mut transfer_fail = solve_for_spark(caps[1])?;
    transfer_fail.inputs.kv_tier_host = exacts[0];
    transfer_fail.spark_kv_plan = None;
    let mut transfer_fail_calls = 0usize;
    let transfer_err = transfer_fail
        .finalize_transfer_kv_tier_host(
            KvTierPlanMode::Spark,
            false,
            0usize,
            |this| {
                transfer_fail_calls += 1;
                this.admitted = match transfer_fail_calls {
                    1 => states[2].admitted.clone(),
                    2 => states[3].admitted.clone(),
                    3 => states[0].admitted.clone(),
                    n => panic!("must not execute wasted 4th transfer readmit (call #{n})"),
                };
                Ok(transfer_fail_calls)
            },
        )
        .expect_err("non-converging GLM-5.4 push transfer refinement must fail closed");
    assert_eq!(transfer_fail_calls, 3);
    assert!(format!("{transfer_err:#}").contains("failed to converge within 3 passes"));
    Ok(())
}
