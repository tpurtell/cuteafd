//! A build's list of programs against everything this server asks of it, without a card: what [`open`] checks from the
//! files, and what the engine checks when it binds, on the CPU stand-in for the library. The stand-in takes its table of
//! programs from the list itself, so the list is attached and bound by the code that runs on a card. Every finding is
//! listed, not the first one.
use super::{tests::Line, *};
use crate::families::ling33::{
    engine::state_dtype,
    layers::{Op, Schedule},
    programs::{self, check_plan, Bound, Commit, Rank, Route},
    projections::{matrix_shape, stacks, used},
    scheduler::fixture::step_programs,
    weights::matrix,
};
use crate::shared::{dense_trellis::{projections::bind_encoded, Projection}, launch_grid::Fp8QuantizeGrid};
use clap::Parser;
use cuteafd_core::{Exl3RowPolicy, MlaKvLayout};
use cuteafd_ffi::{dense_trellis::{A8Stack, TrellisDType, FITQ_A8_DECODE_MAX_ROWS}, draft_projection::DraftProjections,
    native_library_lifetime_fixture::Fixture, projected_kda::StateDtype};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::{core_width, Exl3Codebook}};
use cuteafd_loader_ling33::families::ling33::{
    cache::{KdaState, MlaOwners, StateLayout},
    catalog,
    dense::{DenseCard, DensePrecision},
    programs::{StepPrograms, Twins},
    routed::{ActivationClass, RoutedBank, RoutedRequest},
    step::StepShape,
    testing, Ling33Config,
};
use cuteafd_loader_io::formats::fitq2::slots::FITQ2_CODE_LADDER;
use cuteafd_loader_placement::{formats::fitq2::{DenseProjectionStaging, Fitq2SlotsRecord}, placement::AttentionPlacement, plan::{checkpoint::CoreView, fitq_prefill::Policy},
    serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets};
use serde_json::{json, Value};
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}, sync::{atomic::{AtomicUsize, Ordering}, OnceLock}};

/// The first start: every expert layer on the cards, everything else at its default.
struct Case {
    args: EngineArgs,
    view: CheckpointView,
    /// SMs of each card.
    sms: Vec<u32>,
    /// Whether the build's expert programs are the exporter's. The planner's stand-ins lack the buffers a card binds.
    exported: bool,
}

/// Inputs, outputs, 2 if two GPUs share the inputs, width and codebook: what names the programs of an encoded matrix.
type Key = (usize, usize, usize, usize, &'static str);

fn key(staged: &DenseProjectionStaging) -> Key {
    let (bits, [n, k]) = (staged.marker as usize, staged.local_shape);
    (k, n, if staged.side == TrellisSide::Input { 2 } else { 1 }, core_width(bits), Exl3Codebook::FitqF32.native_name(bits))
}

fn is_head(staged: &DenseProjectionStaging) -> bool { Some(staged.stem.as_str()) == catalog::HEAD.strip_suffix(".weight") }

pub(in crate::families::ling33) fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))
}

impl Case {
    /// `flags`: options of the launch beside those of the first start.
    fn new(package: &Path, programs: &Path, gpus: usize, sm: u32, exported: bool, flags: &[String]) -> Result<Self> {
        let (snapshot, manifest) = (package.display().to_string(), programs.display().to_string());
        let mut line = vec!["serve-ling33", "--snapshot", &snapshot, "--native-lib", "/n.so", "--manifest", &manifest, "--rtx-expert-layers", "all",
            "--max-sequences", "16"];
        if gpus == 2 { line.extend(["--split-device", "1"]); }
        line.extend(flags.iter().map(String::as_str));
        let mut args = Line::try_parse_from(line)?.args;
        args.check()?;
        Ok(Self { view: CheckpointView::select(package, CoreView::Original)?, args, sms: vec![sm; gpus], exported })
    }

    fn gpus(&self) -> usize { self.sms.len() }

    /// Everything a start of this launch would refuse, in the order of the start.
    fn findings(&self) -> Result<Vec<String>> {
        let manifest = read(&self.args.manifest)?;
        let mut out = Vec::new();
        let launch = match open(&self.args, &self.view, &self.sms) {
            Ok((launch, _)) => Some(launch),
            Err(error) => {
                out.push(format!("refused from the files: {error:#}"));
                out.extend(self.gaps(&manifest)?);
                None
            }
        };
        if let Some(launch) = &launch {
            // `auto` gives way to 16 bits without an error, and a pair without its program to two launches.
            for (phase, runs) in launch.activations().into_iter().flatten() {
                println!("{} GPU(s), {phase}: {runs}", self.gpus());
            }
            out.extend(launch.decode_decision.iter().flat_map(|decision| &decision.why_exact).map(|why| format!("auto gave way to 16 bits: {why}")));
            out.extend(launch.dense.cards.iter().flat_map(|card| card.unstacked_pairs.iter().cloned()));
        }
        out.extend(self.bound(&manifest, launch.as_ref())?);
        if let Some(launch) = launch.as_ref().filter(|_| self.exported) {
            let devices = (0..self.gpus() as i32).collect::<Vec<_>>();
            out.extend(experts::check_cards(&self.view, &launch.catalog.cfg, launch.bank.fitq().context("a FITQ package")?, &launch.order(), &devices, &vec![usize::MAX / 2; self.gpus()]).err()
                .map(|error| format!("experts on the cards: {error:#}")));
        }
        let mut seen = BTreeSet::new();
        out.retain(|finding| seen.insert(finding.clone()));
        Ok(out)
    }

    /// What [`open`] stops at, part by part and matrix by matrix: it names only the first.
    fn gaps(&self, manifest: &Value) -> Result<Vec<String>> {
        let (args, gpus, catalog) = (&self.args, self.gpus(), catalog::Catalog::open(&self.view)?);
        let cfg = &catalog.cfg;
        let (decode_rows, prefill) = (args.resolved_decode_rows()?, args.prefill(0)?);
        let mut out = Vec::new();
        out.extend(StepPrograms::resolve(cfg, args.mla_kv_cache, args.kda_state, manifest, &self.sms, decode_rows).err().map(|error| format!("{error:#}")));
        // What `auto` asks for first.
        let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
        let mut shape = StepShape { gpus, gpu: 0, owners: MlaOwners::ByTurns, decode_rows, prefill_rows: prefill.unit_rows.try_into()?, waves: prefill.waves.try_into()?,
            context: launch::context(cfg.max_position, args.max_context)?, sequences: args.max_sequences };
        for gpu in 0..gpus {
            shape.gpu = gpu;
            let staging = catalog.dense_staging(&self.view, gpu, gpus, AttentionPlacement::Layers)?;
            let resolve = |matrices: &[DenseProjectionStaging]| DenseCard::resolve_staging(matrices, manifest, &shape, precision, Twins::Listed);
            let mut seen = BTreeSet::new();
            for staged in staging.iter().filter(|staged| seen.insert((key(staged), is_head(staged)))) {
                out.extend(resolve(std::slice::from_ref(staged)).err().map(|error| format!("GPU {gpu} of {gpus}: {error:#}")));
            }
            let mut seen = BTreeSet::new();
            for op in Schedule::over(cfg, gpus, MlaOwners::ByTurns, &[], args.mla_kv_cache).ops {
                let Op::ProjectStack { layer, matrices, .. } = op else { continue };
                let [left, right] = matrices.as_slice() else { continue };
                let staged = |&which| {
                    let record = matrix(cfg, layer, which);
                    staging.iter().find(|s| s.record_name == record)
                };
                let (Some(a), Some(b)) = (staged(left), staged(right)) else { continue };
                if !seen.insert((key(a), key(b), a.sign_in_record == b.sign_in_record)) { continue; }
                let Ok(pair) = resolve(&[a.clone(), b.clone()]) else { continue };
                out.extend(pair.unstacked_pairs);
            }
        }
        let rows = shape.most_rows();
        let (routed, policy) = (catalog.routed_programs(&self.view)?, routed::PROGRAMS);
        for held in ActivationClass::ALL {
            let layout = args.manifest.parent().context("the list has no folder")?.join("exl3").join(routed::package_name(held, routed))
                .join(format!("rtx-tp{gpus}"));
            for capacity in policy.capacities(Exl3RowPolicy::for_geometry(routed::GEOMETRY), rows)? {
                let export = layout.join(policy.export(capacity)).join("v41_exl3.json");
                if !export.is_file() { out.push(format!("no expert program {}", export.display())); }
            }
        }
        out.extend(RoutedBank::open(&self.view, &catalog, &RoutedRequest { programs: &args.manifest, cards: gpus, sparks: 0, rows, decode_rows,
            prefill: args.exl3_prefill, decode: args.exl3_decode }).err().map(|error| format!("{error:#}")));
        Ok(out)
    }

    /// What the library and the engine refuse when the list is attached and every program of the launch is bound.
    fn bound(&self, manifest: &Value, launch: Option<&Launch>) -> Result<Vec<String>> {
        let (args, gpus, sm) = (&self.args, self.gpus(), self.sms[0]);
        let fixture = Fixture::build_with_live_rows()?;
        let library = fixture.load()?;
        for gpu in 0..gpus { fixture.configure_memory(&library, gpu as i32, 8 << 30)?; }
        fixture.configure_device_identity(&library, sm.try_into()?, 12, 0, "")?;
        let entries = manifest["programs"].as_array().context("the list has no programs")?;
        fixture.register_programs(&library, entries)?;
        fixture.record_program_loads(&library)?;
        let devices = (0..gpus).map(|gpu| Device { library: &library, id: gpu as i32 }).collect::<Vec<_>>();
        let programs = match devices[0].run(|| library.programs()?.with_manifest_for_sms(&args.manifest, sm as usize)) {
            Ok(programs) => programs,
            Err(error) => return Ok(vec![format!("the list does not attach: {error:#}")]),
        };
        let catalog = catalog::Catalog::open(&self.view)?;
        let cfg = &catalog.cfg;
        let (decode_rows, schedule) = (args.resolved_decode_rows()?, Schedule::over(cfg, gpus, MlaOwners::ByTurns, &[], args.mla_kv_cache));
        let decode = Route::decode(decode_rows)?;
        let quantize = Fp8QuantizeGrid::new(sm as usize, None)?;
        let mut out = Vec::new();
        if let Some(launch) = launch {
            // The start loads these before it measures the cards.
            out.extend(launch.program_set().names.iter().filter(|name| !programs.contains(name)).map(|name| format!("{name} is planned and not in the list")));
        }
        for (gpu, &device) in devices.iter().enumerate() {
            let rank = Rank { gpus, gpu, kv: args.mla_kv_cache, state: state_dtype(args.kda_state) };
            let mut found = device.run(|| programs::refused(&programs, cfg, &schedule, decode_rows, rank))?;
            println!("GPU {gpu} of {gpus}: binding {} programs of a step, {} of them refused", programs::names(cfg, &schedule, decode_rows, rank)?.len(), found.len());
            let binds = found.is_empty();
            for route in [decode, Route::Prefill] {
                let own = schedule.ops.iter().enumerate().filter(|&(at, _)| schedule.runs_on(at, gpu));
                let names = own.filter_map(|(_, op)| match op { Op::Program { kernel, .. } => Some(programs::name(cfg, *kernel, route, rank)), _ => None });
                for name in names.chain((route == decode).then(|| programs::commit_name(route, rank))).collect::<BTreeSet<_>>() {
                    let Ok(spec) = programs.spec(&name) else { continue };
                    if (spec.capacity_rows as usize) < route.capacity() { found.push(format!("{name} takes {} rows, and a launch has up to {}", spec.capacity_rows, route.capacity())); }
                }
            }
            if let Some(launch) = launch {
                if binds {
                    let bind = |route| device.run(|| Bound::new(&programs, cfg, &schedule, route, rank, quantize));
                    let (states, commit) = (launch.state_layout(gpu, args.max_sequences, 0)?, device.run(|| Commit::bind(&programs, decode, rank))?);
                    found.extend(check_plan(&bind(decode)?, &bind(Route::Prefill)?, &commit, launch.steps.scratch,
                        states.kda.replay_layer_bytes(states.decode_capacity)?, states.decode_capacity).err().map(|error| format!("{error:#}")));
                }
                found.extend(device.run(|| self.matrices(&programs, launch, &schedule, gpu))?);
            }
            out.extend(found.into_iter().map(|finding| format!("GPU {gpu} of {gpus}: {finding}")));
        }
        // What binding loaded, against what the start loads before it measures the cards.
        let bound = fixture.loaded_programs(&library, entries)?;
        if let Some(launch) = launch {
            let planned = launch.program_set().names.into_iter().collect::<BTreeSet<_>>();
            println!("{gpus} GPU(s): {} programs bound, {} planned; bound and not planned: {:?}; planned and not bound: {:?}", bound.len(), planned.len(),
                bound.difference(&planned).collect::<Vec<_>>(), planned.difference(&bound).collect::<Vec<_>>());
        }
        if let Some(file) = std::env::var_os("LING33_BOUND") {
            std::fs::write(PathBuf::from(file).with_extension(format!("{gpus}.txt")), bound.into_iter().collect::<Vec<_>>().join("\n"))?;
        }
        Ok(out)
    }

    /// Binds the programs of every matrix that GPU `gpu` projects, as `Projections::load` and the LM head do once the weights
    /// are on the card.
    fn matrices<'a>(&self, programs: &'a Programs<'a>, launch: &Launch, schedule: &Schedule, gpu: usize) -> Result<Vec<String>> {
        let (cfg, shape, card) = (&launch.catalog.cfg, &launch.shape, &launch.dense.cards[gpu]);
        let (rows, buckets) = (shape.decode_rows.max(shape.prefill_rows), effective_zero_waste_row_buckets(shape.decode_rows));
        let mut out = Vec::new();
        let (mut encoded, mut exact) = (BTreeMap::new(), BTreeSet::new());
        for (layer, which) in used(schedule, gpu) {
            let ([k, n], record) = (matrix_shape(cfg, layer, which, shape.gpus), matrix(cfg, layer, which));
            match card.staging.iter().find(|staged| staged.record_name == record) {
                Some(staged) if staged.local_shape != [n, k] => out.push(format!("{record} is planned as {:?}, and the list projects {:?}", staged.local_shape, [n, k])),
                Some(staged) => { encoded.entry(key(staged)).or_insert(record); }
                None => { exact.insert((k, n)); }
            }
        }
        println!("GPU {gpu} of {}: binding {} kinds of encoded matrix, {} of BF16 matrix and {} of stacked pair, each for the row buckets {buckets:?}",
            shape.gpus, encoded.len(), exact.len(), stacks(cfg, schedule, gpu, card).into_values().collect::<BTreeSet<_>>().len());
        for ((k, n, side, width, book), record) in encoded {
            out.extend(bind_encoded(programs, "Ling-3.3", [k, n], side, width, book, rows, [launch.precision.prefill, launch.precision.decode], &buckets).err()
                .map(|error| format!("{record} ({book}, {k} inputs, {n} outputs, side {side}): {error:#}")));
        }
        match DraftProjections::load_base_only(programs, &Vec::from_iter(exact), rows) {
            Ok(mut bf16) => out.extend(bf16.bind_live(programs).into_iter().map(|missing| format!("a BF16 matrix in a row bucket: {missing}"))),
            Err(error) => out.push(format!("the BF16 matrices: {error:#}")),
        }
        let decode = card.scratch.as_ref().map_or(shape.decode_rows, |scratch| scratch.rows).min(FITQ_A8_DECODE_MAX_ROWS);
        for stack in stacks(cfg, schedule, gpu, card).into_values().collect::<BTreeSet<_>>() {
            match A8Stack::load(programs, stack.clone(), decode) {
                Ok(mut bound) => out.extend(bound.bind_live(programs, &buckets.iter().map(|&rows| rows.min(decode)).collect::<Vec<_>>()).into_iter()
                    .map(|missing| format!("stacked pair in a row bucket: {missing}"))),
                Err(error) => out.push(format!("stacked pair ({stack:?}): {error:#}")),
            }
        }
        if let Some(head) = card.staging.iter().find(|staged| is_head(staged)).filter(|_| gpu == 0) {
            let (k, n, side, width, book) = key(head);
            out.extend(Projection::load_geometry_bits_base_only(programs, k, n, side, width, book, shape.logit_rows(), TrellisDType::F32).err()
                .map(|error| format!("the LM head ({book}, {k} inputs, {n} outputs): {error:#}")));
        }
        Ok(out)
    }
}

/// A package without data, and a list made from the planner's required names with what the engine reads of each program.
pub(in crate::families::ling33) struct Build {
    pub(in crate::families::ling33) dir: tempfile::TempDir,
    pub(in crate::families::ling33) programs: PathBuf,
}

impl Build {
    pub(in crate::families::ling33) fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let programs = testing::write_planner_inputs(dir.path(), testing::full_dense_ladder_code, testing::expert_code_2bpw);
        let cfg = Ling33Config::from_hf(&testing::official_config())?;
        let mut manifest = read(&programs)?;
        let entries = manifest["programs"].as_array_mut().context("programs")?;
        for entry in entries.iter_mut() {
            for part in ["pointers", "scalars"] { if entry.get(part).is_none() { entry[part] = json!([]); } }
        }
        for (kv, (gpus, gpu)) in [MlaKvLayout::Fp8, MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8].into_iter().flat_map(|kv| [(1, 0), (2, 0), (2, 1)].map(|at| (kv, at))) {
            let states = StateLayout::new(&cfg, gpus, MlaOwners::ByTurns, gpu, kv, KdaState::F32, 16, 0, 64)?;
            let rank = Rank { gpus, gpu, kv, state: StateDtype::Float32 };
            for entry in step_programs(&cfg, rank, states.kda.replay_layer_bytes(states.decode_capacity)?)? {
                match entries.iter_mut().find(|known| known["name"] == entry["name"]) {
                    Some(known) => *known = entry,
                    None => entries.push(entry),
                }
            }
        }
        std::fs::write(&programs, serde_json::to_vec(&manifest)?)?;
        Ok(Self { dir, programs })
    }

    fn case(&self, programs: &Path, gpus: usize) -> Result<Case> { Case::new(self.dir.path(), programs, gpus, 188, false, &[]) }

    /// The list with `change` made to it, as `PROGRAMS.<tag>.json` beside the complete one and its expert programs.
    fn changed(&self, tag: &str, change: impl FnOnce(&mut Vec<Value>)) -> Result<PathBuf> {
        let mut manifest = read(&self.programs)?;
        change(manifest["programs"].as_array_mut().context("programs")?);
        let path = self.programs.with_file_name(format!("PROGRAMS.{tag}.json"));
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        Ok(path)
    }

    fn without(&self, name: &str) -> Result<PathBuf> { self.changed(name, |entries| entries.retain(|entry| entry["name"] != name)) }
}

#[test]
fn a_complete_list_has_no_finding_and_a_gap_has_one() -> Result<()> {
    let build = Build::new()?;
    for gpus in [1, 2] {
        assert_eq!(build.case(&build.programs, gpus)?.findings()?, Vec::<String>::new(), "{gpus} GPUs");
    }
    for name in ["ling332_kda_commit_c_m64", "ling33_index_expand_live"] {
        let found = build.case(&build.without(name)?, 2)?.findings()?;
        assert!(found.iter().any(|finding| finding.contains(name)), "{name}: {found:#?}");
    }
    Ok(())
}

/// `cargo test -p cuteafd-family-ling33 every_single_gap -- --ignored --nocapture`
#[test]
#[ignore = "dev-tier: one start per program of the launch, each with that program taken out of the list"]
fn every_single_gap_and_difference_is_found() -> Result<()> {
    let build = Build::new()?;
    let mut silent = Vec::new();
    for gpus in [1, 2] {
        let whole = build.case(&build.programs, gpus)?;
        let (launch, _) = open(&whole.args, &whole.view, &whole.sms)?;
        let cfg = &launch.catalog.cfg;
        let mut names = launch.program_set().names.into_iter().collect::<BTreeSet<_>>();
        for gpu in 0..gpus {
            let rank = Rank { gpus, gpu, kv: MlaKvLayout::Fp8, state: StateDtype::Float32 };
            names.extend(programs::names(cfg, &Schedule::new(cfg, gpus, &[]), launch.shape.decode_rows, rank)?);
        }
        println!("{gpus} GPUs: {} programs, each taken out once", names.len());
        // A start a program: several at a time, each with a library and a list of its own.
        let (names, next) = (names.into_iter().collect::<Vec<_>>(), AtomicUsize::new(0));
        let quiet = std::thread::scope(|scope| {
            let workers = (0..8).map(|_| scope.spawn(|| {
                let mut quiet = Vec::new();
                while let Some(name) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let path = build.without(name)?;
                    if build.case(&path, gpus)?.findings()?.is_empty() { quiet.push(format!("{gpus} GPUs without {name}")); }
                    std::fs::remove_file(path)?;
                }
                Ok(quiet)
            })).collect::<Vec<_>>();
            workers.into_iter().map(|worker| worker.join().expect("a start that panicked")).collect::<Result<Vec<_>>>()
        })?;
        silent.extend(quiet.into_iter().flatten());
    }
    // A program that is there but differs: operands in another order, other sizes, another scalar, fewer rows.
    let edits: [(&str, fn(&mut Value)); 5] = [
        ("ling332_kda_core_m4096", |entry| entry["pointers"].as_array_mut().unwrap().swap(0, 1)),
        ("ling332_kda_commit_c_m64", |entry| entry["geometry"]["tail_bytes"] = 1024.into()),
        ("ling332_kda_commit_c_m64", |entry| entry["geometry"]["replay_bytes"] = 8.into()),
        ("ling33_index_expand", |entry| entry["scalars"][0]["type"] = "float32".into()),
        ("ling33_index_topk_prefill_m4096", |entry| entry["capacity_rows"] = 2048.into()),
    ];
    for (n, (name, edit)) in edits.into_iter().enumerate() {
        let changed = build.changed(&format!("edit{n}"), |entries| edit(entries.iter_mut().find(|entry| entry["name"] == name).expect("a program of the launch")))?;
        let found = build.case(&changed, 2)?.findings()?;
        println!("{name}, edit {n}: {found:#?}");
        if found.is_empty() { silent.push(format!("2 GPUs with {name} changed ({n})")); }
    }
    // An expert program that is not there.
    let export = build.programs.with_file_name("exl3");
    let taken = walk(&export)?.into_iter().find(|path| path.to_string_lossy().contains("rtx-tp2")).context("an expert program for two cards")?;
    std::fs::rename(&taken, taken.with_extension("away"))?;
    let found = build.case(&build.programs, 2)?.findings()?;
    println!("{}: {found:#?}", taken.display());
    if found.is_empty() { silent.push(format!("2 GPUs without {}", taken.display())); }
    assert_eq!(silent, Vec::<String>::new(), "gaps that no check found");
    Ok(())
}

/// Every `v41_exl3.json` under `folder`.
fn walk(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        if path.is_dir() { out.extend(walk(&path)?); } else if path.file_name().is_some_and(|name| name == "v41_exl3.json") { out.push(path); }
    }
    out.sort();
    Ok(out)
}

/// The codes that FITQ 2.0 stores a matrix in.
const CODES: [&str; 16] = ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"];

/// A width map of the converter (`qf-widthmap/1`): the code of every matrix it chose one for, and the experts' codes.
struct WidthMap {
    dense: BTreeMap<String, &'static str>,
    /// The codes that the stand-in package gives its experts.
    experts: Vec<&'static str>,
    all_experts: BTreeSet<&'static str>,
}

static WIDTHS: OnceLock<WidthMap> = OnceLock::new();

impl WidthMap {
    fn read(path: &Path) -> Result<Self> {
        let file = read(path)?;
        let (mut dense, mut experts) = (BTreeMap::new(), BTreeSet::new());
        for (group, code) in file["groups"].as_object().context("the width map has no groups")? {
            let code = CODES.into_iter().find(|known| code == known).with_context(|| format!("{group} has the unknown code {code}"))?;
            if group.contains(".experts.") { experts.insert(code); } else { dense.insert(group.clone(), code); }
        }
        ensure!(!experts.is_empty() && !dense.is_empty(), "{} names no codes", path.display());
        // A layer's experts hold at most four codes, and the widest ones decide the class of the programs.
        Ok(Self { dense, experts: CODES.into_iter().filter(|code| experts.contains(code)).rev().take(4).collect(), all_experts: experts })
    }
}

/// Every expert program of `gpus` cards beside `programs` whose menu lacks one of `codes`: the stand-in package has only
/// the widest of them.
fn menus(programs: &Path, gpus: usize, codes: &BTreeSet<&'static str>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let exports = walk(&programs.with_file_name("exl3"))?.into_iter().filter(|path| path.to_string_lossy().contains(&format!("/rtx-tp{gpus}/")));
    for path in exports {
        let Some(slots) = Fitq2SlotsRecord::export_of(&read(&path)?)? else { out.push(format!("{} has no slot record", path.display())); continue };
        let menu = slots.kernel.menu(slots.class);
        let missing = codes.iter().filter(|code| !FITQ2_CODE_LADDER.iter().any(|(name, marker)| name == *code && menu.contains(marker))).collect::<Vec<_>>();
        if !missing.is_empty() { out.push(format!("{} has no body for the experts' {missing:?}", path.display())); }
    }
    Ok(out)
}

/// The map's code, or 8 bits as stored: the converter keeps the matrices it gives no code (`q_a_proj`, the shared experts).
fn mapped_code(name: &str) -> &'static str {
    WIDTHS.get().and_then(|map| map.dense.get(name.trim_end_matches(".weight"))).copied().unwrap_or("plain8")
}

/// The widest codes of the map's experts in turn: the programs depend on the class of the codes, not on which expert has which.
fn mapped_expert_code(expert: usize) -> &'static str {
    let codes = &WIDTHS.get().expect("the width map").experts;
    codes[expert % codes.len()]
}

/// `LING33_PROGRAMS=<PROGRAMS.json of the build> LING33_WIDTH_MAP=<width_map.json of the package> \
///  cargo test -p cuteafd-family-ling33 a_build_has_every_program -- --ignored --nocapture`
///
/// `LING33_PACKAGE=<snapshot>` in place of the width map takes a real package's headers. `LING33_CARDS=2` checks that
/// layout alone (default `1,2`), `LING33_SMS` another card than one of 188 SMs, `LING33_FINDINGS=<file>` also writes the list.
#[test]
#[ignore = "dev-tier: checks the build named by LING33_PROGRAMS against the first start"]
fn a_build_has_every_program_of_the_first_start() -> Result<()> {
    let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    let programs = PathBuf::from(var("LING33_PROGRAMS").context("LING33_PROGRAMS names the build's PROGRAMS.json")?);
    let dir = tempfile::tempdir()?;
    let (package, source) = match (var("LING33_PACKAGE"), var("LING33_WIDTH_MAP")) {
        (Some(package), _) => (PathBuf::from(&package), package),
        (None, Some(map)) => {
            let widths = WIDTHS.get_or_init(|| WidthMap::read(Path::new(&map)).expect("the width map"));
            testing::write_stock_package(dir.path(), mapped_code, mapped_expert_code, |_| {});
            (dir.path().to_owned(), format!("official names and sizes with the codes of {map} ({} matrices with a code, the others in 8 bits; experts in {})",
                widths.dense.len(), widths.experts.join(", ")))
        }
        (None, None) => anyhow::bail!("LING33_WIDTH_MAP names the package's width map, or LING33_PACKAGE its snapshot"),
    };
    // A list that is checked before its build is packed has no expert programs beside it yet.
    let (programs, exported) = if programs.with_file_name("exl3").is_dir() { (programs, true) } else {
        let stand_in = dir.path().join("programs");
        std::fs::create_dir_all(&stand_in)?;
        std::fs::copy(&programs, stand_in.join("PROGRAMS.json"))?;
        let view = CheckpointView::select(&package, CoreView::Original)?;
        testing::write_routed_packages(&stand_in, catalog::Catalog::open(&view)?.routed_programs(&view)?, &[1, 2], &[], true);
        (stand_in.join("PROGRAMS.json"), false)
    };
    let sm = var("LING33_SMS").map_or(Ok(188), |sms| sms.parse())?;
    let flags = var("LING33_ARGS").unwrap_or_default().split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    let cards = var("LING33_CARDS").unwrap_or_else(|| "1,2".into());
    let mut report = format!("Ling-3.3-flash, first start (every expert layer on the cards, {sm} SMs) {}\nprograms: {}\npackage: {source}\n{}",
        flags.join(" "), var("LING33_PROGRAMS").unwrap_or_default(),
        if exported { "" } else { "expert programs: none beside this list, NOT CHECKED; the loader's stand-ins take their place\n" });
    let mut all = 0;
    for gpus in cards.split(',').map(|gpus| gpus.trim().parse::<usize>()) {
        let gpus = gpus?;
        let mut found = Case::new(&package, &programs, gpus, sm, exported, &flags)?.findings()?;
        if let Some(widths) = WIDTHS.get().filter(|_| exported) { found.extend(menus(&programs, gpus, &widths.all_experts)?); }
        report += &format!("\n{gpus} GPU(s): {} finding(s)\n", found.len());
        for finding in &found { report += &format!("- {finding}\n"); }
        all += found.len();
    }
    println!("{report}");
    if let Some(file) = var("LING33_FINDINGS") { std::fs::write(&file, &report).with_context(|| format!("writing {file}"))?; }
    assert_eq!(all, 0, "the build lacks programs of the first start, or has them differently; the list is above");
    Ok(())
}
