//! The exact plan == runtime comparisons that can stop an EXL3 start, for both published quants:
//! what the planner charges against the sizes the runtime's own owners state.
use super::admission;
use crate::families::deepseek_v41::{
    v41_attention_output::AttentionOutputWeights, v41_attention_query::AttentionQueryWeights,
    v41_backbone_router::{BackboneRouterStorage, ExpertRow}, v41_dspark_cache::{DsparkWindow, WindowChunk, WindowLease}, v41_backbone_shared::{tp2, BackboneSharedStorage, BackboneSharedWeights},
    graph_policy::server_rows_for_test, v41_core_matrix::{owner_rows, tests::entries as core_entries, CoreScratch, Step}, v41_compressor::{CompressorStorage, CompressorWave},
    v41_experts::{dspark::{main_context_rows, DsparkMainContext, DsparkWeights}, exl3_draft_package, exl3_package, exl3_tests::{write_a8_siblings, write_package},
        local::LocalExpertWave, tp2_ffn},
    v41_index_query::IndexQueryWeights, v41_index_selection::IndexSelectionWave, v41_sparse_attention::SparseAttentionStorage,
    v41_target_head::{distributed_target::DistributedTargetHead, TargetHeadWave}, v41_window::WindowWeights,
};
use crate::shared::memory::device::Device;
use anyhow::{Context, Result};
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, NativeLibrary};
use cuteafd_loader_deepseek::{placement::families::deepseek_v41::{owners::{sparse64, NativePrograms}, resident::Fp8Head},
    serving_capacity::{v41_routes::{Matrix, Rows}, v41_workspace}};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::exl3::core_layout, formats::trellis_core::CoreSplit, placement::Demand, plan::testing::{write_v41_exl3_hub, V41Exl3Quant, V41_EXL3_MAX, V41_EXL3_MIN},
    read_official_v41_catalog, OfficialV41Catalog};
use serde_json::{json, Value};
use cuteafd_transport::ExpertV2SourceKind;
use std::collections::BTreeSet;

/// Prefill reserve, unit, slots, decode rows and lanes. The decode rows are the server's ([`server_rows_for_test`]): up to 64
/// its EXL3 matrices decode with the fused programs, above with the exact ones.
const SHAPES: [(u32, u32, usize, u32, u8); 6] = [(4096, 4096, 1, 64, 1), (8192, 2752, 2, 64, 2), (8192, 4096, 4, 64, 2),
    (4096, 4096, 1, 8, 1), (8192, 2752, 2, 65, 1), (8192, 2752, 2, 128, 2)];

/// `--decode-rows` of servers on both sides of the fused programs' 64 rows, and one whose widest step is two exact pieces.
const SERVERS: [u32; 5] = [8, 64, 65, 128, 256];

/// The catalog a start opens: without `--dspark` the drafter's modules are dropped.
fn catalog(home: &std::path::Path, quant: V41Exl3Quant, dspark: bool) -> Result<OfficialV41Catalog> {
    let mut catalog = read_official_v41_catalog(&write_v41_exl3_hub(home, quant))?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog,
        &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, cuteafd_loader_plan::plan::spec::DraftOwnership::selected(
            "deepseek_v41", if dspark { "dspark" } else { "off" }))?;
    Ok(catalog)
}

/// Header-only fixtures hold zeros; the loaders also read the codebook marker of each dense module and drafter expert.
fn write_markers(catalog: &OfficialV41Catalog) -> Result<()> {
    use std::{fs::OpenOptions, os::unix::fs::FileExt};
    let write = |name: &str, value: u32| -> Result<()> {
        let tensor = catalog.tensor(name)?;
        Ok(OpenOptions::new().write(true).open(catalog.snapshot().join(&tensor.shard))?
            .write_all_at(&value.to_le_bytes(), tensor.metadata.byte_offset)?)
    };
    for module in catalog.exl3_core().values() {
        write(&format!("{}.{}", module.stem, module.codebook.marker()), module.codebook.marker_value(module.bits))?;
    }
    let book = cuteafd_loader_io::Exl3Codebook::from_marker("mul1").context("codebook")?;
    for name in catalog.tensors().iter().map(|tensor| &tensor.metadata.name)
        .filter(|name| name.starts_with("mtp.") && name.contains(".ffn.experts.") && name.ends_with(".mul1")) {
        write(name, book.marker_value(4))?;
    }
    Ok(())
}

/// One dense-trellis program set per geometry the catalog's modules run, whole and halved.
fn programs(catalog: &OfficialV41Catalog) -> Result<(Value, Vec<Value>)> {
    let mut geometries = BTreeSet::new();
    for module in catalog.exl3_core().values() {
        let draft = module.stem.starts_with("mtp.");
        for ranks in [1, 2] {
            if ranks == 2 && (draft || module.split == CoreSplit::Whole && module.stem != "head") { continue; }
            let layout = core_layout(module, 0, ranks)?;
            let side = if layout.side == TrellisSide::Input { 2usize } else { 1 };
            geometries.insert((layout.shape[1], layout.shape[0], side, layout.width(), layout.codebook.native_name(layout.bits).to_owned()));
        }
    }
    let (mut policies, mut entries) = (Vec::new(), Vec::new());
    for (index, (k, n, side, bits, codebook)) in geometries.into_iter().enumerate() {
        for dtype in ["bf16", "f32"] {
            let program = |step: &str| format!("{step}_{index}_{dtype}");
            let int = |count: usize| vec![json!({"type": "int32"}); count];
            let pointers = |names: &[&str]| names.iter().map(|name| json!({"name": name})).collect::<Vec<_>>();
            entries.push(json!({"name": format!("dense_trellis_k6_{}", program("in")), "capacity_rows": 4096,
                "pointers": pointers(&["input", "suh", "rotated", "input_block_scales"]), "scalars": int(2),
                "scratch_bytes_at_capacity": {},
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}}));
            entries.push(json!({"name": format!("dense_trellis_k6_{}", program("core")), "capacity_rows": 4096,
                "pointers": pointers(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]), "scalars": int(3),
                "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": bits, "codebook": codebook,
                    "sharded_side": side, "rotation_count": 1, "max_rows": 4096, "split_k_blocks": 8,
                    "splits": k.div_ceil(1024), "input_dtype": "bf16", "ctas_per_sm": 4}}));
            entries.push(json!({"name": format!("dense_trellis_k6_{}", program("out")), "capacity_rows": 4096,
                "pointers": pointers(&["input", "svh", "output"]), "scalars": int(2), "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": dtype, "max_rows": 4096}}));
            // One policy per geometry; its egress is BF16 except for the F32 vocabulary.
            if dtype == if n >= 64640 { "f32" } else { "bf16" } {
                policies.push(json!({"shape": format!("g{index}"), "input_features": k, "output_features": n, "sharded_side": side,
                    "bits": bits, "codebook": codebook, "native_input": program("in"), "native_program": program("core"),
                    "output_program": program("out")}));
            }
        }
    }
    // Beside them V4.1's own, which the same package states in a list.
    let mut matrices = BTreeSet::new();
    for module in catalog.exl3_core().values() {
        matrices.insert(Matrix::of(&core_layout(module, 0, 1)?)?);
        if module.split != CoreSplit::Whole || module.stem == "head" { matrices.insert(Matrix::of(&core_layout(module, 0, 2)?)?); }
    }
    let own = core_entries(&matrices.into_iter().collect::<Vec<_>>(), Rows { prefill: 4096, ..Rows::lane(256, Step::Decode) }, 188);
    let names = own.iter().map(|entry| entry["name"].as_str().unwrap().strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap().to_owned()).collect::<Vec<_>>();
    entries.extend(own);
    Ok((json!({"families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies, "v41_programs": names}}, "programs": entries}), entries))
}

struct Report(Vec<String>);
impl Report {
    fn equal(&mut self, what: String, runtime: usize, plan: u64) {
        if runtime as u64 != plan {
            self.0.push(format!("{what}: runtime {runtime}, plan {plan}, difference {:+}", runtime as i64 - plan as i64));
        }
    }
    fn check(self) { assert!(self.0.is_empty(), "{}", self.0.join("\n")); }
}

fn group(demands: &[Demand], rank: usize, name: &str) -> u64 {
    demands.iter().filter(|demand| usize::from(demand.gpu) == rank && demand.group == name).map(|demand| demand.bytes).sum()
}

#[test]
fn exl3_expert_workspaces_pass_the_start_check() -> Result<()> {
    use crate::shared::experts::exl3::execution::Exl3Prefill;
    use cuteafd_loader_placement::plan::fitq_prefill::{Policy, Request};
    let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
    let root = library.artifact_root();
    for (file, value) in [("PROGRAMS.json", json!({"programs": []})), ("V41_FP8_AOT.json", json!({}))] {
        std::fs::write(root.join(file), serde_json::to_vec(&value)?)?;
    }
    let mut report = Report(Vec::new());
    for quant in [V41_EXL3_MIN, V41_EXL3_MAX] {
        for dspark in [false, true] {
            let home = tempfile::tempdir()?;
            let catalog = catalog(home.path(), quant, dspark)?;
            let [one, two] = [1, 2].map(|cards| exl3_package(root, &catalog, cards).unwrap());
            write_package(&one, [25, 3], 384, 6, 2304)?;
            write_package(&two, [25, 3], 384, 6, 1152)?;
            for package in [&one, &two] { write_a8_siblings(package)?; }
            assert_eq!(dspark, exl3_draft_package(root, &catalog, 1).is_ok());
            // Plan and start price the same programs, at 16 bits and with int8 prefill (#898).
            for ((reserve, unit, slots, decode, lanes), policy) in SHAPES.into_iter().flat_map(|shape|
                [Policy::Exact, Policy::Int8].map(|policy| (shape, policy))) {
                let request = if policy == Policy::Int8 { Request::Auto } else { Request::Exact };
                let prefill = Exl3Prefill::from(policy);
                let _server = server_rows_for_test(decode);
                let mut verify = |ranks, exact: usize| if let Err(error) = admission::verify_expert_charges(&catalog,
                    &root.join("libcuteafd_native.so"), 188, ranks, unit, slots, u64::from(reserve), decode, lanes, request,
                    exact as u64) {
                    report.0.push(format!("{} drafter {dspark} {ranks} RTX reserve {reserve} unit {unit} {policy}: {error:#}", quant.name));
                };
                let slot = LocalExpertWave::exl3_device_bytes(&one, cuteafd_core::coordinator_programs::v41_aot_rows(unit).context("unit")?, prefill)?;
                let lane = LocalExpertWave::exl3_device_bytes(&one, super::decode_expert_capacity(decode)?, prefill)?;
                verify(1, slot * slots + lane * usize::from(lanes));
                let arena = |rows, unit, step| tp2_ffn::Storage::exl3_storage_bytes(&library, &catalog, &two, rows, unit, step, prefill);
                verify(2, arena(reserve, unit, Step::Prefill)? + usize::from(lanes) * arena(decode, decode, Step::Decode)?);
            }
        }
    }
    report.check();
    // Admission lists the same allocations through it, so a recipe file it cannot read stops the start.
    std::fs::remove_file(root.join("V41_FP8_AOT.json"))?;
    let home = tempfile::tempdir()?;
    let catalog = catalog(home.path(), V41_EXL3_MAX, false)?;
    let (reserve, unit, slots, decode, lanes) = SHAPES[0];
    let _server = server_rows_for_test(decode);
    let error = admission::verify_expert_charges(&catalog, &root.join("libcuteafd_native.so"), 188, 2, unit, slots,
        u64::from(reserve), decode, lanes, Request::Auto, 0).unwrap_err();
    assert!(format!("{error:#}").starts_with("V4.1 expert workspaces of the plan: "), "{error:#}");
    Ok(())
}

/// The EXL3 owners of one target layer, loaded, so their sizes come from the code that allocates them.
struct Owners<'a> {
    query: AttentionQueryWeights<'a>,
    output: AttentionOutputWeights<'a>,
    shared: BackboneSharedWeights<'a>,
    half: tp2::Weights<'a>,
    window: WindowWeights<'a>,
    index: IndexQueryWeights<'a>,
}
impl<'a> Owners<'a> {
    fn load(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, programs: &'a cuteafd_ffi::programs::Programs<'a>) -> Result<Self> {
        const LAYER: usize = 2;
        let (budget, staging, programs) = (1usize << 30, 16usize << 20, Some(programs));
        Ok(Self {
            query: AttentionQueryWeights::load_in_with_programs(library, catalog, LAYER, budget, staging, false, None, programs)?,
            output: AttentionOutputWeights::load_in_with_programs(library, catalog, LAYER, budget, staging, false, None, programs)?,
            shared: BackboneSharedWeights::load_in_with_programs(library, catalog, LAYER, budget, staging, None, programs)?,
            half: tp2::Weights::load_in_with_programs(Device { library, id: 0 }, catalog, LAYER, budget, None, programs)?,
            window: WindowWeights::load_in_with_programs(library, catalog, LAYER, budget, staging, None, programs)?,
            index: IndexQueryWeights::load_in_with_programs(library, catalog, LAYER, budget, staging, None, programs)?,
        })
    }
    /// Test builds keep one extra BF16 query-B plane per row.
    fn query(&self, rows: u32, step: Step) -> Result<usize> {
        Ok(if step == Step::Decode { self.query.wave_bytes(rows)? } else { self.query.storage_bytes(rows)? } - rows as usize * 65536)
    }
    fn lane(&self, rows: u32, unit: u32, ranks: usize, step: Step) -> Result<usize> {
        Ok(2 * v41_workspace::hc(rows as usize)?.bytes() + self.query(unit, step)? + self.output.storage_bytes(rows, unit, step)?
            + SparseAttentionStorage::<'_, 64>::storage_bytes(unit as usize)? + BackboneRouterStorage::storage_bytes(rows, unit)?
            + if ranks == 1 { self.shared.storage_bytes(rows, unit, step)? } else { 0 })
    }
}

/// `build`'s device bytes on `gpus`, freed again.
fn allocated<T>(gpus: &[i32], build: impl FnOnce() -> Result<T>) -> Result<Vec<usize>> {
    use cuteafd_ffi::memory_ledger::{owner, snapshot, Space};
    // The ledger is the process's: tests that run at the same time must not count each other's bytes.
    thread_local!(static LABEL: &'static str = Box::leak(format!("exl3-start-test {:?}", std::thread::current().id()).into_boxed_str()));
    let label = LABEL.with(|label| *label);
    let live = || gpus.iter().map(|&gpu| snapshot().by_owner(Space::Device, gpu).get(label).copied().unwrap_or(0)).collect::<Vec<_>>();
    let before = live();
    let value = { let _owner = owner(label); build()? };
    let bytes = live().into_iter().zip(before).map(|(after, before)| after - before).collect();
    drop(value);
    Ok(bytes)
}

/// The device requests `build` holds, rounded as the driver backs them.
fn requested<T>(label: &'static str, build: impl FnOnce() -> Result<T>) -> Result<(usize, u64)> {
    use cuteafd_ffi::memory_ledger::{owner, snapshot, Space};
    let value = { let _owner = owner(label); build()? };
    let rows = snapshot().rows.into_iter().filter(|row| row.key.owner == Some(label) && row.key.space == Space::Device)
        .map(|row| (row.allocations, row.bytes as u64)).collect::<Vec<_>>();
    drop(value);
    Ok(rows.into_iter().fold((0, 0), |sum, row| (sum.0 + row.0, sum.1 + row.1)))
}

/// The programs of a step: V4.1's prefill ones, or one of the two kinds a server decodes with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind { Prefill, Fused, Exact }

fn decodes_of(server: u32) -> Kind { if server <= 64 { Kind::Fused } else { Kind::Exact } }

/// The kinds launched since [`Fixture::record_program_launches`]. `wo_a`'s decode program serves every kind of step, at most
/// 128 rows at a time.
fn kinds(fixture: &Fixture, library: &NativeLibrary, entries: &[Value]) -> Result<BTreeSet<Kind>> {
    let mut kinds = BTreeSet::new();
    for launch in fixture.program_launches(library)? {
        let name = entries[launch.index as usize]["name"].as_str().unwrap().strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
        let (kind, widest) = if name.starts_with("v41_wo_a_decode_") { (None, 128) }
            else if name.starts_with("v41_mul1_decode_") { (Some(Kind::Fused), 64) }
            else if name.starts_with("v41_") { (Some(Kind::Prefill), u64::MAX) } else { (Some(Kind::Exact), u64::MAX) };
        anyhow::ensure!(launch.scalars[0] <= widest, "{name} launched on {} rows", launch.scalars[0]);
        kinds.extend(kind);
    }
    Ok(kinds)
}

impl<'a> Owners<'a> {
    /// Steps of the owners the mock library can run. Their EXL3 matrices share a scratch, so a matrix that moves to a stream of
    /// its own is refused here ([`CoreScratch::begin`]). And each kind of step keeps to its programs: decode to those whose
    /// rows do not depend on each other, the ones this server chose, and prefill to V4.1's own.
    fn check_steps(&self, fixture: &Fixture, library: &NativeLibrary, entries: &[serde_json::Value], server: u32) -> Result<()> {
        let _server = server_rows_for_test(server);
        for step in [Step::Decode, Step::Prefill] {
            let capacity = if step == Step::Decode { server } else { 2048 };
            let mut output = self.output.on_storage(self.output.storage(capacity, capacity, step)?)?;
            let mut query = if step == Step::Decode { self.query.wave(capacity, 1 << 34)? } else { self.query.on_storage(self.query.storage(capacity, &[0])?)? };
            let mut shared = self.shared.on_storage(BackboneSharedStorage::new_for(&self.shared, capacity, capacity, step)?)?;
            for rows in [1, 64, 128, 129, capacity].into_iter().filter(|&rows| rows <= capacity) {
                fixture.record_program_launches(library)?;
                // SAFETY: the mock library launches nothing.
                unsafe {
                    output.execute(rows).with_context(|| format!("output at {rows} rows"))?;
                    query.execute(rows).with_context(|| format!("query at {rows} rows"))?;
                    shared.execute(rows).with_context(|| format!("shared FFN at {rows} rows"))?;
                }
                let kinds = kinds(fixture, library, entries)?;
                anyhow::ensure!(kinds == programs_of(step, server), "{step:?} of {rows} rows on a server of {server}: {kinds:?} ran");
            }
        }
        Ok(())
    }
    /// The sizes the start checks compare are the bytes the owners then allocate.
    fn check_allocations(self, library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        programs: &'a cuteafd_ffi::programs::Programs<'a>, report: &mut Report) -> Result<()> {
        // A pair of halves starts at the first layer.
        let half = |id| tp2::Weights::load_in_with_programs(Device { library, id }, catalog, 0, 1 << 30, None, Some(programs));
        let halves = [std::rc::Rc::new(vec![half(0)?]), std::rc::Rc::new(vec![half(1)?])];
        library.cuda_set_device(0)?;
        let Self { query, output, shared, window, index, .. } = self;
        for (rows, unit, _, decode, _) in SHAPES {
            for (rows, unit, step) in [(rows, unit, Step::Prefill), (decode, decode, Step::Decode)] {
                let mut check = |name: &str, stated: usize, real: Vec<usize>| for real in real {
                    report.equal(format!("{name} at {rows} rows in units of {unit}: allocated against stated"), real, stated as u64);
                };
                check("query", if step == Step::Decode { query.wave_bytes(unit)? } else { query.storage_bytes(unit)? },
                    if step == Step::Decode { allocated(&[0], || query.wave(unit, 1 << 34))? } else { allocated(&[0], || query.storage(unit, &[0]))? });
                check("output", output.storage_bytes(rows, unit, step)?, allocated(&[0], || output.storage(rows, unit, step))?);
                check("shared FFN", shared.storage_bytes(rows, unit, step)?,
                    allocated(&[0], || BackboneSharedStorage::new_for(&shared, rows, unit, step))?);
                check("index query", index.storage_bytes(unit, step)?, allocated(&[0], || index.storage(rows, unit, &[0], step))?);
                check("window", window.storage_bytes(rows as usize, unit, 1, step)?,
                    allocated(&[0], || window.build_storage(rows as usize, unit as usize, &[0], step))?);
                check("shared halves", tp2::Storage::storage_bytes_for(&halves[0][0], rows, unit, step)?,
                    allocated(&[0, 1], || tp2::Storage::new(halves.clone(), rows, unit, step))?);
            }
        }
        Ok(())
    }
}

#[test]
fn exl3_target_owners_pass_the_start_check() -> Result<()> {
    let mut report = Report(Vec::new());
    for quant in [V41_EXL3_MIN, V41_EXL3_MAX] {
        for dspark in [false, true] {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
            fixture.configure_device_flags(&library, 0)?;
            fixture.configure_memory(&library, 0, 8 << 30)?;
            fixture.immediate_copies(&library)?;
            let home = tempfile::tempdir()?;
            let catalog = catalog(home.path(), quant, dspark)?;
            write_markers(&catalog)?;
            let (manifest, entries) = programs(&catalog)?;
            fixture.register_programs(&library, &entries)?;
            let path = home.path().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let dense = library.programs()?.with_manifest(&path)?;
            let owners = Owners::load(&library, &catalog, &dense)?;
            // Engram's projection is the one FP8 matrix left: the plan may ask for no other program.
            let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
                "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"),
                "scratch_bytes": 256}))});
            let plan = |decode: u32| NativePrograms::new(&fp8, 188)?.with_core(catalog.exl3_core(), dspark, decode.into());
            let head = |rank, ranks, rows: usize| CoreScratch::device_bytes(&library,
                &[Matrix::of(&core_layout(&catalog.exl3_core()["head"], rank, ranks)?)?], owner_rows(rows, Step::Decode));
            let placement = crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder();
            for ranks in [1usize, 2] {
                for (reserve, unit, slots, decode, lanes) in SHAPES {
                    let case = format!("{} drafter {dspark} {ranks} RTX reserve {reserve} unit {unit} decode {decode}", quant.name);
                    let (_server, plan) = (server_rows_for_test(decode), plan(decode)?);
                    let heads = |rows: usize| -> Result<Vec<usize>> { Ok(if ranks == 1 {
                        vec![TargetHeadWave::device_bytes(rows)? + head(0, 1, rows)?]
                    } else {
                        let [left, right] = DistributedTargetHead::device_bytes(rows, 64640)?;
                        vec![left + head(0, 2, rows)?, right + head(1, 2, rows)?]
                    }) };
                    let sources = |rank: usize| [2usize, 8, 14, 20].into_iter().filter(|&layer| ranks == 1
                        || placement.attention(layer).unwrap() == rank)
                        .collect::<Vec<_>>();
                    let windows = |rank: usize| (0..40).filter(|&layer| ranks == 1
                        || placement.attention(layer).unwrap() == rank).count();

                    let lanes_plan = plan.decode_lanes(decode.into(), lanes, ranks, Fp8Head::Exl3, false);
                    let slots_plan = plan.prefill_slots(reserve.into(), unit.into(), decode.into(), ranks, slots, 16, Fp8Head::Exl3, false);
                    let (lanes_plan, slots_plan) = (lanes_plan?, slots_plan?);
                    for rank in 0..ranks {
                        let mut lane = |name: &str, runtime| report.equal(format!("{case} GPU{rank} lane {name}"), runtime,
                            group(&lanes_plan, rank, &format!("lane 0 {name}")));
                        lane("backbone", owners.lane(decode, decode, ranks, Step::Decode)?);
                        lane("cache producers", owners.window.storage_bytes(decode as usize, decode, windows(rank), Step::Decode)?
                            + sources(rank).into_iter().map(|layer| CompressorWave::device_bytes(layer, decode as usize).unwrap()).sum::<usize>());
                        let follower = |rows: usize, unit| if rank + 1 == ranks { IndexSelectionWave::follower_storage_bytes(rows, unit) } else { Ok(0) };
                        lane("index", owners.index.wave_bytes(decode)? + IndexSelectionWave::storage_bytes(decode as usize, decode as usize)?
                            + follower(decode as usize, decode as usize)?);
                        lane("target head", heads(decode as usize)?[rank]);

                        let mut slot = |name: &str, runtime| report.equal(format!("{case} GPU{rank} prefill {name}"), runtime,
                            group(&slots_plan, rank, &format!("prefill slots {name}")));
                        slot("lane", owners.lane(reserve, unit, ranks, Step::Prefill)?);
                        slot("cache producers", owners.window.storage_bytes(reserve as usize, unit, windows(rank), Step::Prefill)?
                            + CompressorStorage::device_bytes(&sources(rank), reserve as usize, unit as usize)?);
                        slot("index", owners.index.storage_bytes(unit, Step::Prefill)? + IndexSelectionWave::storage_bytes(reserve as usize, unit as usize)?
                            + follower(reserve as usize, unit as usize)?);
                        // Only slot 0 runs its head.
                        slot("target heads", slots * heads(cuteafd_core::V41_VERIFY_ROWS)?[rank]
                            - (slots - 1) * head(rank, ranks, cuteafd_core::V41_VERIFY_ROWS)?);
                    }
                    // The shared halves are priced from headers before they are loaded, and match `owners.rs` directly.
                    for (rows, unit, step) in [(reserve, unit, Step::Prefill), (decode, decode, Step::Decode)] {
                        let planned: u64 = plan.shared_half_workspace(rows.into(), unit.into(), step)?.into_iter().sum();
                        report.equal(format!("{case} {step:?} shared halves (loaded vs owners)"),
                            tp2::Storage::storage_bytes_for(&owners.half, rows, unit, step)?, planned);
                        report.equal(format!("{case} {step:?} shared halves (tp2_ffn vs owners)"),
                            tp2_ffn::Storage::shared_storage_bytes(&library, &catalog, rows, unit, step)?, planned);
                    }
                }
            }
            if dspark {
                fixture.extent_only(&library)?;
                library.cuda_set_device(0)?;
                // The plan rounds each allocation by itself, so its list must hold as many as the owners make.
                for (reserve, unit, slots, decode, _) in SHAPES {
                    let _server = server_rows_for_test(decode);
                    let plan = plan(decode)?.prefill_slots(reserve.into(), unit.into(), decode.into(), 1, slots, 16, Fp8Head::Exl3, false)?;
                    let requests = &plan.iter().find(|demand| demand.group == "prefill slots lane").context("lane")?.requests;
                    let (count, bytes) = requested("exl3-start-test-lane", || Ok((
                        [(); 2].map(|()| crate::families::deepseek_v41::v41_hc::HcStorage::new(&library, reserve as usize)),
                        owners.query.storage(unit, &[0])?, owners.output.storage(reserve, unit, Step::Prefill)?,
                        BackboneSharedStorage::new_for(&owners.shared, reserve, unit, Step::Prefill)?, BackboneRouterStorage::new(&library, reserve, unit)?)))?;
                    // The fixture has no sparse attention. Test builds keep one extra BF16 query-B plane per row.
                    let sparse = sparse64(unit.into(), decode.into());
                    let case = format!("{} lane at {reserve} rows in units of {unit}", quant.name);
                    report.equal(format!("{case}: allocations"), count - 1, (requests.len() - sparse.len()) as u64);
                    report.equal(format!("{case}: bytes"), bytes as usize - unit as usize * 65536, requests.iter().sum::<u64>() - sparse.iter().sum::<u64>());
                }
                fixture.accept_program_launches(&library)?;
                for server in SERVERS { owners.check_steps(&fixture, &library, &entries, server)?; }
                owners.check_allocations(&library, &catalog, &dense, &mut report)?;
            }
        }
    }
    report.check();
    Ok(())
}

/// The programs a step of `rows` rows runs for `matrices`, in names: prefill V4.1's own route of that row count, and decode the
/// one route of the server, up to 64 decode rows the fused programs and above the three exact ones of the published package.
fn route(matrices: &[Matrix], step: Step, server: u32, rows: u32, manifest: &Value) -> BTreeSet<String> {
    let policies = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array().unwrap();
    matrices.iter().flat_map(|&matrix| match (step, matrix) {
        (Step::Prefill, _) => matrix.launches(rows as usize, 188).into_iter().map(|launch| launch.program).collect::<Vec<_>>(),
        (Step::Decode, Matrix::WoA { bits }) => vec![format!("v41_wo_a_decode_k{bits}_s8")],
        (Step::Decode, _) if server <= 64 => vec![matrix.fused_decode_program().unwrap()],
        (Step::Decode, Matrix::Dense { k, n, bits, side, .. }) => {
            let policy = policies.iter().find(|policy| policy["input_features"] == k && policy["output_features"] == n
                && policy["bits"] == bits && policy["sharded_side"] == side).unwrap();
            ["native_input", "native_program", "output_program"].map(|name| policy[name].as_str().unwrap().to_owned()).into()
        }
    }).collect()
}

/// Exact program stems (without `dense_trellis_k6_`) launched since [`Fixture::record_program_launches`],
/// enforcing each decode program's piece-width ceiling (`<= 64` for fused decode, `<= 128` for `wo_a`).
fn launched(fixture: &Fixture, library: &NativeLibrary, entries: &[Value]) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for launch in fixture.program_launches(library)? {
        let name = entries[launch.index as usize]["name"].as_str().unwrap()
            .strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
        let widest = if name.starts_with("v41_wo_a_decode_") { 128 }
            else if name.starts_with("v41_mul1_decode_") { 64 }
            else { u64::MAX };
        anyhow::ensure!(launch.scalars[0] <= widest, "{name} launched on {} rows", launch.scalars[0]);
        names.insert(name.to_owned());
    }
    Ok(names)
}

/// One server under test: what its plan charges, and where its launches are recorded.
struct Server<'t> { fixture: &'t Fixture, library: &'t NativeLibrary, entries: &'t [Value], manifest: &'t Value, rows: u32, case: String }
impl Server<'_> {
    /// `build` allocates `charge` (and `spare`, test builds' extra plane) on `gpu`, and each step of its `run` launches exactly
    /// the programs of `step`.
    #[allow(clippy::too_many_arguments)]
    fn owner<T>(&self, report: &mut Report, name: &str, device: Device<'_>, step: Step, widest: u32, (charge, spare): (u64, usize), matrices: &[Matrix],
        build: impl FnOnce() -> Result<T>, run: impl Fn(&mut T, u32) -> Result<()>) -> Result<()> {
        let case = format!("{}: GPU{} {step:?} {name}", self.case, device.id);
        let mut built = None;
        let bytes = allocated(&[device.id], || { built = Some(device.run(build)?); Ok(()) }).with_context(|| case.clone())?;
        report.equal(format!("{case}: allocated"), bytes[0], charge + spare as u64);
        let mut built = built.unwrap();
        for rows in [1, 64, 65, 128, 200, widest].into_iter().filter(|&rows| rows <= widest) {
            self.fixture.record_program_launches(self.library)?;
            device.run(|| run(&mut built, rows)).with_context(|| format!("{case} on {rows} rows"))?;
            let ran = launched(self.fixture, self.library, self.entries)?;
            let wanted = route(matrices, step, self.rows, rows, self.manifest);
            if ran != wanted { report.0.push(format!("{case} on {rows} rows: ran {ran:?}, not {wanted:?}")); }
        }
        Ok(())
    }
}

/// The decode lanes and prefill storage of a server, from the constructors its start calls. Each owner allocates what the plan
/// charges for it and launches the programs of its step, by name: two routes can need the same memory. The other start
/// checks name the step themselves; here the start's own code does.
fn check_lanes(quant: V41Exl3Quant, ranks: usize, reserve: u32, unit: u32, slot_count: usize) -> Result<()> {
    use crate::families::deepseek_v41::{v41_backbone_cache::CachePlacement, v41_tensors::{VocabularyHead, VocabularyShard},
        v41_backbone_execution::{BackboneExecution, CacheProducerWeights, DistributedExecution, PlacedProducerStorage, PlacedProducerWaves, ProducerStorage},
        v41_backbone_lane::{BackboneLane, BackboneLaneWeights, LaneStorage}, v41_index_lane::{IndexLane, IndexLaneWeights}, v41_target_head::TargetHeadWeights};
    let fixture = Fixture::build_for_tests()?;
    let library = &fixture.load()?;
    fixture.configure_device_identity(library, 188, 12, 0, "fixture")?;
    fixture.configure_device_flags(library, 0)?;
    for gpu in 0..ranks { fixture.configure_memory(library, gpu as i32, 64 << 30)?; }
    fixture.immediate_copies(library)?;
    let home = tempfile::tempdir()?;
    let catalog = &catalog(home.path(), quant, true)?;
    write_markers(catalog)?;
    let (manifest, entries) = programs(catalog)?;
    fixture.register_programs(library, &entries)?;
    let path = home.path().join("PROGRAMS.json");
    std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
    let dense = &library.programs()?.with_manifest(&path)?;
    let placement = (ranks == 2).then(CachePlacement::encoder_decoder);
    let (staging, devices) = (16 << 20, [0, 1].map(|id| Device { library, id }));
    let backbone = BackboneLaneWeights::load_in_with_programs(library, catalog, staging, placement, false, false, None, Some(dense))?;
    let producers = CacheProducerWeights::load_in_with_programs(library, catalog, staging, placement, None, Some(dense))?;
    let index = IndexLaneWeights::load_in_with_programs(library, catalog, staging, placement, None, Some(dense))?;
    let norm = devices[ranks - 1].own(|| TargetHeadWeights::load_in(library, catalog, 10240, staging, None))?;
    let vocabulary = if ranks == 1 { Some(VocabularyHead::load_in_with_programs(library, catalog, 2 << 30, staging, None, Some(dense))?) } else { None };
    let shards = if ranks == 2 { (0..2usize).map(|rank| { let tokens = rank * 64640..(rank + 1) * 64640; devices[rank].own(||
        VocabularyShard::load_in_with_programs(library, catalog, tokens.clone(), VocabularyShard::load_bytes(catalog, tokens.clone())?, staging, None, Some(dense)))
        }).collect::<Result<Vec<_>>>()? } else { Vec::new() };
    let halves = if ranks == 2 { (0..2usize).map(|rank| Ok(std::rc::Rc::new(vec![tp2::Weights::load_in_with_programs(devices[rank], catalog, 0, 1 << 30, None, Some(dense))?])))
        .collect::<Result<Vec<_>>>()? } else { Vec::new() };
    fixture.extent_only(library)?;
    fixture.accept_program_launches(library)?;
    library.cuda_set_device(0)?;

    let plain = |k, n, bits| Matrix::Dense { k, n, bits, side: 1, f32: n >= 64640 };
    let shared = [plain(5120, 2304, 5), plain(2304, 5120, 5)];
    let mut lane = vec![plain(5120, 1280, 5), plain(1280, 32768, 5), Matrix::WoA { bits: 5 }, plain(8192, 5120, 5)];
    if ranks == 1 { lane.extend(shared); }
    let (window, query) = ([plain(5120, 512, 5)], [plain(1280, 4096, 6)]);
    let head = [plain(5120, 129280 / ranks, 6)];
    let half = [plain(5120, 1152, 5), Matrix::Dense { k: 1152, n: 5120, bits: 5, side: 2, f32: false }];
    let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"), "scratch_bytes": 256}))});
    let mut report = Report(Vec::new());
    for server in SERVERS {
        let _server = server_rows_for_test(server);
        let plan = NativePrograms::new(&fp8, 188)?.with_core(catalog.exl3_core(), true, server.into())?;
        let batch = ranks == 1 && BackboneExecution::window_batch_enabled();
        let lanes = plan.decode_lanes(server.into(), 1, ranks, Fp8Head::Exl3, batch)?;
        let slots = plan.prefill_slots(reserve.into(), unit.into(), server.into(), ranks, slot_count, 16, Fp8Head::Exl3, batch)?;
        let on = Server { fixture: &fixture, library, entries: &entries, manifest: &manifest, rows: server,
            case: format!("{} on {ranks} RTX ({slot_count}x{unit}/{reserve}), a server of {server} decode rows", quant.name) };
        let report = &mut report;
        let verify = cuteafd_core::V41_VERIFY_ROWS;
        for (gpu, &device) in devices.iter().enumerate().take(ranks) {
            let decode = |name: &str| group(&lanes, gpu, &format!("lane 0 {name}"));
            let prefill = |name: &str| group(&slots, gpu, &format!("prefill slots {name}"));
            let (wide, readers) = (server as usize, &[0, 1][..ranks]);
            // Test builds keep one extra BF16 query-B plane per row.
            on.owner(report, "backbone", device, Step::Decode, server, (decode("backbone"), wide * 65536), &lane, || Ok(if ranks == 1 {
                device.own(|| BackboneLane::new(&backbone, server, BackboneLane::workspace_bytes_for(&backbone, server, 0)?.into_iter().sum()))?
            } else { BackboneLane::new_on_device(&backbone, server, BackboneLane::placed_workspace_bytes_for(&backbone, server, gpu)?, gpu)? }),
                |lane, rows| lane.get_mut().run_matrices(rows))?;
            on.owner(report, "backbone", device, Step::Prefill, unit, (prefill("lane"), unit as usize * 65536), &lane, || {
                let storage = LaneStorage::new(&backbone, reserve, unit, readers)?;
                if ranks == 1 { device.own(|| BackboneLane::on_storage(&backbone, storage)) } else { BackboneLane::on_storage_on_device(&backbone, storage) }
            }, |lane, rows| lane.get_mut().run_matrices(rows))?;
            on.owner(report, "index", device, Step::Decode, server, (decode("index"), 0), &query, || {
                let bytes = IndexLane::workspace_bytes_for(&index, server, placement.map(|_| gpu as i32))?.iter().sum();
                if ranks == 1 { device.own(|| IndexLane::new(&index, server, bytes)) } else { IndexLane::new_on_device(&index, server, bytes, gpu) }
            }, |lane, rows| lane.get_mut().run_matrices(rows))?;
            on.owner(report, "index", device, Step::Prefill, unit, (prefill("index"), 0), &query, || if ranks == 1 {
                device.own(|| IndexLane::on_storage(&index, IndexLane::storage(&index, reserve, unit, readers)?))
            } else { IndexLane::on_storage_on_device(&index, IndexLane::storage_on_device(&index, reserve, unit, gpu, readers)?.get().clone()) },
                |lane, rows| lane.get_mut().run_matrices(rows))?;
            if ranks == 1 {
                on.owner(report, "cache producers", device, Step::Decode, server, (decode("cache producers") + decode("window batch table"), 0), &window,
                    || BackboneExecution::new(&producers, server, BackboneExecution::workspace_bytes_for(&producers, server)?), |pass, rows| pass.run_matrices(rows as usize))?;
                on.owner(report, "cache producers", device, Step::Prefill, unit, (prefill("cache producers"), 0), &window, || {
                    let storage = ProducerStorage::new_for(&producers, reserve as usize, unit as usize)?;
                    (0..slot_count).map(|_| BackboneExecution::on_storage(&producers, storage.clone())).collect::<Result<Vec<_>>>()
                }, |passes, rows| passes[0].run_matrices(rows as usize))?;
                let (norm, vocabulary) = (norm.get(), vocabulary.as_ref().unwrap());
                on.owner(report, "target head", device, Step::Decode, server, (decode("target head"), 0), &head,
                    || norm.wave(vocabulary, wide, TargetHeadWave::device_bytes(wide)?), |head, rows| head.run_matrices(rows as usize))?;
                // All prefill slots' heads allocate together: only slot 0 holds EXL3 head scratch and projects
                // the verify rows of a prompt's end (a decode step); slots 1..slot_count refuse projection.
                on.owner(report, "prefill slot's target head", device, Step::Decode, verify as u32, (prefill("target heads"), 0), &head,
                    || (0..slot_count).map(|slot| norm.slot_wave(vocabulary, verify, TargetHeadWave::device_bytes(verify)?, slot)).collect::<Result<Vec<_>>>(),
                    |heads, rows| {
                        for slot in 1..heads.len() {
                            let error = heads[slot].run_matrices(rows as usize).unwrap_err();
                            anyhow::ensure!(format!("{error:#}").contains("only prefill slot 0 runs its EXL3 head"),
                                "prefill slot {slot} head error: {error:#}");
                        }
                        heads[0].run_matrices(rows as usize)
                    })?;
            } else {
                // Both GPUs' at once; each GPU's own bytes.
                let windows = |pass: &mut DistributedExecution<'_, '_>, rows: u32| { for window in &pass.producers.windows {
                    if window.device.id == device.id { return window.get().run_matrices(rows as usize); } } unreachable!() };
                on.owner(report, "cache producers", device, Step::Decode, server, (decode("cache producers"), 0), &window, || DistributedExecution::new(&producers, server,
                    PlacedProducerWaves::device_bytes_for(&producers, placement.unwrap(), server)?), windows)?;
                on.owner(report, "cache producers", device, Step::Prefill, unit, (prefill("cache producers"), 0), &window, || DistributedExecution::on_storage(&producers,
                    &PlacedProducerStorage::new_for(&producers, placement.unwrap(), reserve as usize, unit as usize)?), windows)?;
                let shards = [shards[0].get(), shards[1].get()];
                on.owner(report, "target head", device, Step::Decode, server, (decode("target head"), 0), &head, || DistributedTargetHead::new(devices, norm.get(), shards, wide,
                    DistributedTargetHead::device_bytes(wide, 64640)?), |head, rows| head.run_matrices(rows as usize))?;
                on.owner(report, "prefill slot's target head", device, Step::Decode, verify as u32, (prefill("target heads"), 0), &head,
                    || (0..slot_count).map(|slot| DistributedTargetHead::for_slot(devices, norm.get(), shards, verify,
                        DistributedTargetHead::device_bytes(verify, 64640)?, slot)).collect::<Result<Vec<_>>>(),
                    |heads, rows| {
                        for slot in 1..heads.len() {
                            let error = heads[slot].run_matrices(rows as usize).unwrap_err();
                            anyhow::ensure!(format!("{error:#}").contains("only prefill slot 0 runs its EXL3 head"),
                                "prefill slot {slot} distributed head error: {error:#}");
                        }
                        heads[0].run_matrices(rows as usize)
                    })?;
                let pair = || [halves[0].clone(), halves[1].clone()];
                let (decode_charge, prefill_charge) = {
                    let mut shared_planned = |rows: u32, unit: u32, step| -> Result<(u64, usize)> {
                        let planned: u64 = plan.shared_half_workspace(rows.into(), unit.into(), step)?.into_iter().sum();
                        report.equal(format!("{}: GPU{gpu} {step:?} shared halves (tp2_ffn vs owners)", on.case),
                            tp2_ffn::Storage::shared_storage_bytes(library, catalog, rows, unit, step)?, planned);
                        Ok((planned, 0))
                    };
                    (shared_planned(server, server, Step::Decode)?, shared_planned(reserve, unit, Step::Prefill)?)
                };
                on.owner(report, "shared halves", device, Step::Decode, server, decode_charge, &half,
                    || tp2::Storage::new(pair(), server, server, Step::Decode), |halves, rows| halves.run_matrices(rows))?;
                on.owner(report, "shared halves", device, Step::Prefill, unit, prefill_charge, &half,
                    || tp2::Storage::new(pair(), reserve, unit, Step::Prefill), |halves, rows| halves.run_matrices(rows))?;
            }
        }
    }
    report.check();
    Ok(())
}

#[test]
fn the_lanes_of_max_on_two_rtx_run_their_step_in_the_memory_of_the_plan() -> Result<()> { check_lanes(V41_EXL3_MAX, 2, 2048, 2048, 1) }
#[test]
fn the_lane_of_min_on_one_rtx_runs_its_step_in_the_memory_of_the_plan() -> Result<()> { check_lanes(V41_EXL3_MIN, 1, 2752, 2752, 1) }
#[test]
fn two_prefill_slots_with_double_reserve_match_the_plan() -> Result<()> {
    check_lanes(V41_EXL3_MAX, 2, 4096, 2048, 2)?;
    check_lanes(V41_EXL3_MIN, 1, 5504, 2752, 2)
}

/// The drafter's main contexts of servers of every kind, over the mock library: `check` gets each lane's, its windows and
/// their leases, the server's decode rows, the lane, the manifest, and the exact main-context matrices.
fn for_each_main_context(check: impl Fn(&Fixture, &NativeLibrary, &[Value], &Value, &[Matrix], &mut DsparkMainContext<'_, '_>,
    &mut [DsparkWindow<'_>; 3], [WindowLease; 3], u32, usize) -> Result<()>) -> Result<()> {
    let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"), "scratch_bytes": 256}))});
    for quant in [V41_EXL3_MIN, V41_EXL3_MAX] {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.configure_memory(&library, 0, 16 << 30)?;
        fixture.immediate_copies(&library)?;
        let home = tempfile::tempdir()?;
        let catalog = catalog(home.path(), quant, true)?;
        write_markers(&catalog)?;
        let (manifest, entries) = programs(&catalog)?;
        fixture.register_programs(&library, &entries)?;
        let path = home.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let dense = library.programs()?.with_manifest(&path)?;
        write_package(&library.artifact_root().join("exl3/exl3-v41_dspark-k34-mul1/rtx-tp1"), [3, 4], 128, 3, 2304)?;
        let weights = DsparkWeights::load_serving_with_programs(&library, &catalog, 2048, 16, 2, 8 << 30, 1 << 20, 7, Some(&dense))?;
        let main_matrices = [
            Matrix::of(&core_layout(&catalog.exl3_core()["mtp.0.main_proj"], 0, 1)?)?,
            Matrix::of(&core_layout(&catalog.exl3_core()["mtp.0.attn.wkv"], 0, 1)?)?,
        ];
        fixture.accept_program_launches(&library)?;
        for server in SERVERS {
            let _server = server_rows_for_test(server);
            let plan = NativePrograms::new(&fp8, 188)?.with_core(catalog.exl3_core(), true, server.into())?;
            let lane_rows = main_context_rows(2048, server, 2);
            let both_bytes = allocated(&[0], || Ok((
                weights.main_context(lane_rows[0], 8 << 30)?,
                weights.main_context(lane_rows[1], 8 << 30)?,
            )))?;
            let planned_two = group(&plan.dspark_over(&[], 2048, server.into(), 16, 2, 7, 1, Fp8Head::Exl3)?, 0, "dSpark main context");
            assert_eq!(both_bytes[0] as u64, planned_two, "{} server {server}: two-lane main context ledger bytes", quant.name);
            let planned_one = group(&plan.dspark_over(&[], 2048, server.into(), 16, 1, 7, 1, Fp8Head::Exl3)?, 0, "dSpark main context");
            let single_bytes = allocated(&[0], || weights.main_context(lane_rows[0], 8 << 30))?;
            assert_eq!(single_bytes[0] as u64, planned_one, "{} server {server}: single-lane main context ledger bytes", quant.name);
            for (lane, rows) in lane_rows.into_iter().enumerate() {
                let mut context = weights.main_context(rows, 8 << 30)?;
                let mut windows = [(); 3].map(|()| DsparkWindow::new(&library, 1, 2048, 1 << 30).unwrap());
                let leases = [0, 1, 2].map(|stage| windows[stage].begin_request(0, 1).unwrap());
                check(&fixture, &library, &entries, &manifest, &main_matrices, &mut context, &mut windows, leases, server, lane)?;
            }
        }
    }
    Ok(())
}

/// Every dSpark dense owner (`DsparkMainContext`, `Chain`, and `Terminal`) on both 1 RTX and 2 RTX,
/// for both published quants and every server decode width: exact ledger bytes against `owners.rs`
/// (`dspark_over`) and exact program names against `route()`.
#[test]
fn the_drafter_owners_run_their_step_in_the_memory_of_the_plan() -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_experts::dspark::{DistributedDsparkTerminal, DsparkTerminal},
        v41_tensors::{VocabularyHead, VocabularyShard},
    };
    let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"), "scratch_bytes": 256}))});
    let mut report = Report(Vec::new());
    for quant in [V41_EXL3_MIN, V41_EXL3_MAX] {
        for ranks in [1usize, 2] {
            let fixture = Fixture::build_for_tests()?;
            let library = &fixture.load()?;
            fixture.configure_device_identity(library, 188, 12, 0, "fixture")?;
            fixture.configure_device_flags(library, 0)?;
            for gpu in 0..ranks { fixture.configure_memory(library, gpu as i32, 64 << 30)?; }
            fixture.immediate_copies(library)?;
            let home = tempfile::tempdir()?;
            let catalog = &catalog(home.path(), quant, true)?;
            write_markers(catalog)?;
            let (manifest, entries) = programs(catalog)?;
            fixture.register_programs(library, &entries)?;
            let path = home.path().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let dense = &library.programs()?.with_manifest(&path)?;
            write_package(&library.artifact_root().join("exl3/exl3-v41_dspark-k34-mul1/rtx-tp1"), [3, 4], 128, 3, 2304)?;
            let (staging, devices) = (16 << 20, [0, 1].map(|id| Device { library, id }));
            let decoder = ranks - 1;
            let weights = devices[decoder].own(||
                DsparkWeights::load_serving_with_programs(library, catalog, 2048, 16, 1, 8 << 30, 1 << 20, 7, Some(dense)))?;
            let vocabulary = if ranks == 1 {
                Some(VocabularyHead::load_in_with_programs(library, catalog, 2 << 30, staging, None, Some(dense))?)
            } else { None };
            let shards = if ranks == 2 {
                (0..2usize).map(|rank| {
                    let tokens = rank * 64640..(rank + 1) * 64640;
                    devices[rank].own(|| VocabularyShard::load_in_with_programs(library, catalog, tokens.clone(),
                        VocabularyShard::load_bytes(catalog, tokens.clone())?, staging, None, Some(dense)))
                }).collect::<Result<Vec<_>>>()?
            } else { Vec::new() };
            fixture.extent_only(library)?;
            fixture.accept_program_launches(library)?;
            library.cuda_set_device(0)?;

            let core = catalog.exl3_core();
            let matrix = |stem: &str, split: usize| Matrix::of(&core_layout(&core[stem], 0, split)?);
            let chain_matrices = [
                matrix("mtp.0.attn.wq_a", 1)?, matrix("mtp.0.attn.wq_b", 1)?, matrix("mtp.0.attn.wkv", 1)?,
                matrix("mtp.0.attn.wo_a.slice.0", 1)?, matrix("mtp.0.attn.wo_b", 1)?,
                matrix("mtp.0.ffn.shared_experts.w1", 1)?, matrix("mtp.0.ffn.shared_experts.w2", 1)?,
            ];
            let head_matrix = [matrix("head", ranks)?];
            let gpus: &[i32] = &[0, 1][..ranks];
            let members = 16usize;
            let width = 7usize;
            let live = (members * width) as u64;

            for server in SERVERS {
                let _server = server_rows_for_test(server);
                let plan = NativePrograms::new(&fp8, 188)?.with_core(core, true, server.into())?;
                let dspark_1 = plan.dspark_over(&[], 2048, server.into(), members as u64, 1, width as u64, ranks, Fp8Head::Exl3)?;
                let dspark_2 = plan.dspark_over(&[], 2048, server.into(), (members * 2) as u64, 2, width as u64, ranks, Fp8Head::Exl3)?;
                let case = format!("{} on {ranks} RTX, server {server}", quant.name);

                // 1. DsparkMainContext: 1-lane and 2-lane exact ledger bytes on the decoder GPU.
                let lane_rows = main_context_rows(2048, server, 2);
                let one_main = allocated(&[decoder as i32], || devices[decoder].own(|| weights.main_context(lane_rows[0], 8 << 30)))?;
                report.equal(format!("{case}: DsparkMainContext (1 lane)"), one_main[0],
                    group(&dspark_1, decoder, "dSpark main context"));
                let two_main = allocated(&[decoder as i32], || devices[decoder].own(|| Ok((
                    weights.main_context(lane_rows[0], 8 << 30)?,
                    weights.main_context(lane_rows[1], 8 << 30)?,
                ))))?;
                report.equal(format!("{case}: DsparkMainContext (2 lanes)"), two_main[0],
                    group(&dspark_2, decoder, "dSpark main context"));

                // 2. Standalone Terminal ledger bytes and exact `route()` across the 64-row boundary.
                let head_scratch: u64 = plan.head_scratch(Fp8Head::Exl3, live, 129280 / ranks as u64)?.into_iter().sum();
                if ranks == 1 {
                    let vocabulary = vocabulary.as_ref().unwrap();
                    let mut terminal = None;
                    let bytes = allocated(gpus, || {
                        terminal = Some(weights.terminal(vocabulary, members, DsparkTerminal::device_bytes_with_width(members, width)?)?);
                        Ok(())
                    })?;
                    report.equal(format!("{case}: DsparkTerminal"), bytes[0],
                        DsparkTerminal::device_bytes_with_width(members, width)? as u64 + head_scratch);
                    let terminal = terminal.unwrap();
                    for req in [1usize, 9, 10, members] {
                        fixture.record_program_launches(library)?;
                        terminal.run_matrices(req)?;
                        let ran = launched(&fixture, library, &entries)?;
                        let wanted = route(&head_matrix, Step::Decode, server, (req * width) as u32, &manifest);
                        if ran != wanted { report.0.push(format!("{case}: DsparkTerminal on {} rows: ran {ran:?}, not {wanted:?}", req * width)); }
                    }
                    // 3. Chain + Terminal combined ledger bytes == `owners.rs` `"dSpark request lanes"`,
                    //    plus exact Chain `route()` across the 64-row boundary.
                    let mut chain = None;
                    let lane_bytes = allocated(gpus, || {
                        let c = weights.chain_dense(members as u32)?;
                        let t = weights.terminal(vocabulary, members, DsparkTerminal::device_bytes_with_width(members, width)?)?;
                        chain = Some((c, t));
                        Ok(())
                    })?;
                    report.equal(format!("{case}: Chain + Terminal GPU0"), lane_bytes[0],
                        group(&dspark_1, 0, "dSpark request lanes"));
                    let (mut chain, _) = chain.unwrap();
                    for req in [1u32, 9, 10, members as u32] {
                        fixture.record_program_launches(library)?;
                        let rows = chain.run_matrices(req)?;
                        assert_eq!(rows, req * width as u32);
                        let ran = launched(&fixture, library, &entries)?;
                        let wanted = route(&chain_matrices, Step::Decode, server, rows, &manifest);
                        if ran != wanted { report.0.push(format!("{case}: Chain on {rows} rows: ran {ran:?}, not {wanted:?}")); }
                    }
                } else {
                    let shards = [shards[0].get(), shards[1].get()];
                    let term_budget = DistributedDsparkTerminal::device_bytes_with_width(members, 64640, width)?;
                    let mut terminal = None;
                    let bytes = allocated(gpus, || {
                        terminal = Some(DistributedDsparkTerminal::new(devices, weights.get(), shards, members, term_budget)?);
                        Ok(())
                    })?;
                    for rank in 0..2 {
                        report.equal(format!("{case}: DistributedDsparkTerminal GPU{rank}"), bytes[rank],
                            term_budget[rank] as u64 + head_scratch);
                    }
                    let mut terminal = terminal.unwrap();
                    for req in [1usize, 9, 10, members] {
                        fixture.record_program_launches(library)?;
                        terminal.run_matrices(req)?;
                        let ran = launched(&fixture, library, &entries)?;
                        let wanted = route(&head_matrix, Step::Decode, server, (req * width) as u32, &manifest);
                        if ran != wanted { report.0.push(format!("{case}: DistributedDsparkTerminal on {} rows: ran {ran:?}, not {wanted:?}", req * width)); }
                    }
                    let mut chain = None;
                    let lane_bytes = allocated(gpus, || {
                        let c = devices[decoder].own(|| weights.chain_dense(members as u32))?;
                        let t = DistributedDsparkTerminal::new(devices, weights.get(), shards, members, term_budget)?;
                        chain = Some((c, t));
                        Ok(())
                    })?;
                    for rank in 0..2 {
                        report.equal(format!("{case}: Chain + DistributedDsparkTerminal GPU{rank}"), lane_bytes[rank],
                            group(&dspark_1, rank, "dSpark request lanes"));
                    }
                    let (mut chain, _) = chain.unwrap();
                    for req in [1u32, 9, 10, members as u32] {
                        fixture.record_program_launches(library)?;
                        let rows = devices[decoder].run(|| chain.get_mut().run_matrices(req))?;
                        assert_eq!(rows, req * width as u32);
                        let ran = launched(&fixture, library, &entries)?;
                        let wanted = route(&chain_matrices, Step::Decode, server, rows, &manifest);
                        if ran != wanted { report.0.push(format!("{case}: Chain on {rows} rows: ran {ran:?}, not {wanted:?}")); }
                    }
                }
            }
        }
    }
    report.check();
    Ok(())
}

/// The steps lane `lane` of a server of `server` decode rows commits to the drafter: decode steps up to the server's rows and,
/// on lane 0, prefill units of any size.
fn main_context_steps(server: u32, lane: usize) -> Vec<(Step, u32)> {
    [1, 8, 64, 65, 128, 256, 2048].into_iter().flat_map(|rows| [(Step::Prefill, rows), (Step::Decode, rows)])
        .filter(|&(step, rows)| match step { Step::Prefill => lane == 0, Step::Decode => rows <= server }).collect()
}

fn programs_of(step: Step, server: u32) -> BTreeSet<Kind> {
    BTreeSet::from([match step { Step::Prefill => Kind::Prefill, Step::Decode => decodes_of(server) }])
}

/// Queued commits: what both lanes of a decode round run, and on two RTX every prefill unit and prompt replay too, on lane 0.
/// A unit may have more rows than a decode step ever has.
#[test]
fn a_queued_draft_commit_runs_the_programs_of_its_step() -> Result<()> {
    for_each_main_context(|fixture, library, entries, manifest, main_matrices, context, windows, leases, server, lane| {
        let input = crate::shared::memory::DeviceAllocation::new(library, 2048 * 30720, crate::shared::memory::TEST)?;
        let mut end = 0;
        for (step, rows) in main_context_steps(server, lane) {
            let chunk = |stage: usize| WindowChunk { lease: leases[stage], position: end, source_row: 0, tokens: rows };
            let writes = [0, 1, 2].map(|stage| windows[stage].prepare_async_write(&[chunk(stage)], rows).unwrap());
            let positions = (end..end + u64::from(rows)).collect::<Vec<_>>();
            fixture.record_program_launches(library)?;
            let taps = crate::shared::prefix::view(input.buffer, 0, rows as usize * 30720)?;
            // SAFETY: the mock library launches nothing.
            unsafe { context.enqueue_commit(step, taps, &positions, windows.each_ref(), writes) }
                .with_context(|| format!("a server of {server}, lane {lane}: {step:?} of {rows} rows"))?;
            assert_eq!(launched(fixture, library, entries)?, route(main_matrices, step, server, rows, manifest),
                "a server of {server}, lane {lane}: {step:?} of {rows} rows");
            context.publish_commit(windows)?;
            end += u64::from(rows);
        }
        Ok(())
    })
}

/// Drained commits: what one RTX runs after a serial decode round and after a prefill unit.
#[test]
fn a_serial_draft_commit_runs_the_programs_of_its_step() -> Result<()> {
    for_each_main_context(|fixture, library, entries, manifest, main_matrices, context, windows, leases, server, lane| {
        let input = crate::shared::memory::DeviceAllocation::new(library, 2048 * 30720, crate::shared::memory::TEST)?;
        let mut end = 0;
        for (batch, (step, rows)) in main_context_steps(server, lane).into_iter().enumerate() {
            let kind = match step { Step::Prefill => ExpertV2SourceKind::Prefill, Step::Decode => ExpertV2SourceKind::MtpVerify };
            let taken = (end..end + u64::from(rows)).map(|position| ExpertRow { request_id: 1, position, kind }).collect::<Vec<_>>();
            fixture.record_program_launches(library)?;
            let taps = crate::shared::prefix::view(input.buffer, 0, rows as usize * 30720)?;
            // SAFETY: the mock library launches nothing.
            let mut proposal = unsafe { context.execute_rows(taps, batch as u64, &taken, step) }
                .with_context(|| format!("a server of {server}, lane {lane}: {step:?} of {rows} rows"))?;
            assert_eq!(launched(fixture, library, entries)?, route(main_matrices, step, server, rows, manifest),
                "a server of {server}, lane {lane}: {step:?} of {rows} rows");
            let [a, b, c] = &mut *windows;
            unsafe { proposal.commit(batch as u64, &mut [a, b, c], leases.each_ref().map(std::slice::from_ref), &[rows])?; }
            end += u64::from(rows);
        }
        Ok(())
    })
}

/// Encoder units end before the head, and what is left of a prompt runs on slot 0. So the heads of the other slots hold no
/// scratch, and one that runs after all is an error instead of a second user of slot 0's.
#[test]
fn only_the_first_prefill_slot_runs_its_head() -> Result<()> {
    use crate::families::deepseek_v41::v41_tensors::{self, VocabularyHead};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.configure_memory(&library, 0, 8 << 30)?;
    fixture.immediate_copies(&library)?;
    let home = tempfile::tempdir()?;
    let catalog = catalog(home.path(), V41_EXL3_MIN, false)?;
    write_markers(&catalog)?;
    let (manifest, entries) = programs(&catalog)?;
    fixture.register_programs(&library, &entries)?;
    let path = home.path().join("PROGRAMS.json");
    std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
    let dense = library.programs()?.with_manifest(&path)?;
    let head = VocabularyHead::load_in_with_programs(&library, &catalog, 2 << 30, 16 << 20, None, Some(&dense))?;
    fixture.accept_program_launches(&library)?;
    let rows = cuteafd_core::V41_VERIFY_ROWS;
    let planes = [10240, 129280 * 4].map(|row| crate::shared::memory::DeviceAllocation::new(&library, rows * row, crate::shared::memory::TEST).unwrap());
    let stream = crate::shared::memory::LoadStream { library: &library, raw: library.cuda_stream_create()? };
    for server in SERVERS {
        let _server = server_rows_for_test(server);
        for slot in 0..3 {
            let mut scratch = None;
            let bytes = allocated(&[0], || { scratch = v41_tensors::fp8_scratch(&library, head.copy(), rows, v41_tensors::Fp8Head::All, slot == 0)?; Ok(()) })?;
            let copy = head.copy().zip(scratch.as_ref());
            fixture.record_program_launches(&library)?;
            // SAFETY: the mock library launches nothing.
            let ran = unsafe { v41_tensors::project_target_vocabulary(&library, None, head.weight(), copy, planes[0].buffer, planes[1].buffer, rows, stream.raw) };
            if slot == 0 {
                ran?;
                assert!(bytes[0] > 0);
                // A prompt's first token comes from the programs of all the others, though this head has 64 rows on every server.
                assert_eq!(kinds(&fixture, &library, &entries)?, BTreeSet::from([decodes_of(server)]), "a server of {server}");
            } else {
                assert!(format!("{:#}", ran.unwrap_err()).contains("only prefill slot 0 runs its EXL3 head"));
                assert_eq!((bytes[0], kinds(&fixture, &library, &entries)?), (0, BTreeSet::new()));
            }
        }
    }
    Ok(())
}

/// A start without Sparks still owns every wave's output, and the plan charges exactly those.
#[test]
fn unlinked_transports_pass_the_start_check() -> Result<()> {
    use crate::families::deepseek_v41::v41_experts::coordinator::NativeTp4Wave;
    let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    for (_, unit, slots, decode, lanes) in SHAPES {
        let waves = || -> Result<Vec<_>> { (0..lanes).map(|_| decode).chain((0..slots).map(|_| unit))
            .map(|rows| NativeTp4Wave::unlinked(&library, rows)).collect() };
        let plan = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::transports(decode.into(), lanes.into(),
            unit.into(), 0, slots, cuteafd_core::SparkReplyFormat::Bf16)?;
        assert_eq!(allocated(&[0], waves)?, [plan.iter().sum::<u64>() as usize]);
        // Prefill borrows slot 0's link for every long prompt; here it lends none.
        let mut slot = NativeTp4Wave::unlinked(&library, unit)?;
        let link = slot.take_link();
        assert!(link.is_none());
        slot.restore_link(link)?;
    }
    Ok(())
}

/// What the launcher starts for each published quant: both RTX and no Sparks for MAX; one RTX and two Sparks
/// that run every expert layer for MIN.
fn start_args(quant: V41Exl3Quant, snapshot: &std::path::Path, library: &std::path::Path, dspark: bool) -> Result<crate::cli::NativeServeArgs> {
    use clap::Parser;
    let mut arguments = vec!["cuteafd", "serve-native", "--snapshot", snapshot.to_str().context("path")?,
        "--native-lib", library.to_str().context("path")?, "--embedding-placement", "host", "--prefill-batch-tokens", "2048", "--prefill-waves", "1", "--prefill-reserve-rows", "2048"];
    arguments.extend(if quant.name == "max" { &["--rtx-gpus", "2", "--pool-tokens", "1500000"][..] }
        else { &["--rtx-gpus", "1", "--rtx-expert-layers", "0", "--peers", "10.55.0.1:19441,10.55.0.2:19441"][..] });
    if dspark { arguments.push("--dspark"); }
    if dspark && quant.name == "max" { arguments.push("--tp2-dspark-experts"); }
    let crate::cli::Commands::ServeNative(args) = crate::cli::Cli::try_parse_from(arguments)?.command else {
        anyhow::bail!("serve-native")
    };
    Ok(args)
}

/// Startup admission as both workers call it, for one snapshot and the start its quant is published for.
fn admit_start(quant: V41Exl3Quant, snapshot: &std::path::Path, dspark: bool) -> Result<admission::Admitted> {
    admit_start_on(quant, snapshot, dspark, None, if quant.name == "max" { 101_970_345_984 } else { 34_190_917_632 })
}

/// The same with a fixed pool, on cards of `card` bytes.
fn admit_start_on(quant: V41Exl3Quant, snapshot: &std::path::Path, dspark: bool, pool: Option<usize>, card: usize) -> Result<admission::Admitted> {
    admit_start_with(quant, snapshot, dspark, card, |args| match pool {
        Some(tokens) => crate::cli::NativeServeArgs { pool_tokens: Some(tokens as u64), max_context_tokens: 32768, ..args },
        None => args,
    })
}

fn admit_start_with(quant: V41Exl3Quant, snapshot: &std::path::Path, dspark: bool, card: usize,
    launch: impl FnOnce(crate::cli::NativeServeArgs) -> crate::cli::NativeServeArgs) -> Result<admission::Admitted> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let root = library.artifact_root().to_owned();
    let args = launch(start_args(quant, snapshot, &root.join("libcuteafd_native.so"), dspark)?);
    let ranks = args.rtx_gpus as usize;
    // The cards' own sizes; the launcher resolves the weight budget to the same.
    for gpu in 0..ranks { fixture.configure_memory(&library, gpu as i32, card)?; }
    let mut catalog = super::open_catalog(&args)?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog,
        &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, cuteafd_loader_plan::plan::spec::DraftOwnership::selected(
            "deepseek_v41", if dspark { "dspark" } else { "off" }))?;
    let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"), "scratch_bytes": 256}))});
    for (file, value) in [("PROGRAMS.json", programs(&catalog)?.0), ("V41_FP8_AOT.json", fp8)] {
        std::fs::write(root.join(file), serde_json::to_vec(&value)?)?;
    }
    for cards in [1, 2] {
        let package = exl3_package(&root, &catalog, cards)?;
        write_package(&package, [25, 3], 384, 6, if cards == 1 { 2304 } else { 1152 })?;
        write_a8_siblings(&package)?;
        if dspark { write_package(&exl3_draft_package(&root, &catalog, cards)?, [3, 4], 128, 3, if cards == 1 { 2304 } else { 1152 })?; }
    }
    cuteafd_core::memory_policy::MemoryPolicy { spark_cap: Some(115 << 30), ..Default::default() }
        .scoped(|| crate::shared::memory::budget::with_resident_weight_limit(cuteafd_loader_placement::placement::ResidentWeights(card as u64),
            || admission::admit_startup(&library, &catalog, &args, &vec![650 << 20; ranks])))
}

/// Nothing between opening an EXL3 checkpoint and its first weight may know only the official tensors.
#[test]
fn exl3_starts_pass_admission() -> Result<()> {
    let mut refused = Vec::new();
    for quant in [V41_EXL3_MIN, V41_EXL3_MAX] {
        let home = tempfile::tempdir()?;
        let snapshot = write_v41_exl3_hub(home.path(), quant);
        for dspark in [false, true] {
            match admit_start(quant, &snapshot, dspark) {
                Ok(admitted) => assert_eq!(admitted.placement.onboard_layers, if quant.name == "max" { 40 } else { 0 }),
                Err(error) => refused.push(format!("{} drafter {dspark}: {error:#}", quant.name)),
            }
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    Ok(())
}

/// A server started without `cuteafd plan` refuses int8 on Sparks without int8 kernels as well, at admission: nothing is
/// loaded yet, no Spark is contacted. The message names the model and the numbers that work.
#[test]
fn int8_prefill_on_sparks_without_its_kernels_is_refused_before_loading() -> Result<()> {
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    let home = tempfile::tempdir()?;
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MIN);
    let start = |sparks: u8, request| admit_start_with(V41_EXL3_MIN, &snapshot, true, 101_970_345_984, |args| crate::cli::NativeServeArgs {
        peers: (1..=sparks).map(|rank| format!("10.55.0.{rank}:19441").parse().unwrap()).collect(), fitq_prefill: request, ..args });
    for sparks in 2..=8 {
        for request in [Request::Auto, Request::Exact] { start(sparks, request).with_context(|| format!("{request} on {sparks} Sparks"))?; }
        let int8 = start(sparks, Request::Int8);
        if [2, 3, 6].contains(&sparks) { int8.with_context(|| format!("int8 on {sparks} Sparks"))?; continue; }
        let error = format!("{:#}", int8.err().with_context(|| format!("int8 on {sparks} Sparks started"))?);
        assert!(error.contains("for 2, 3 or 6 Sparks, not for") && error.contains(&format!("not for {sparks}")), "{error}");
    }
    Ok(())
}

/// Job 22263: MAX with the drafter and a fixed pool of 262,144 tokens passed the plan, loaded, and then missed
/// 16 MiB on RTX 0, because the plan knew neither the driver's rounding nor its stream slabs.
#[test]
fn a_fixed_pool_short_of_the_driver_s_backing_is_refused_before_loading() -> Result<()> {
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::streams::{LATE_STREAM_SLABS, STREAM_SLABS};
    use cuteafd_loader_placement::placement::planner::{Location, Refusal};
    const POOL: usize = 262_144;
    let home = tempfile::tempdir()?;
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
    let admitted = admit_start_on(V41_EXL3_MAX, &snapshot, true, Some(POOL), 101_970_345_984)?;
    let facts = &admitted.solved.facts;
    let tightest = |budget: &str| admitted.solved.phases.iter().filter(|row| row.budget == budget)
        .map(|row| row.available - row.owned - row.opaque).min().unwrap();
    let spare = tightest("rtx0").min(tightest("rtx1"));
    let backing = (0..2).map(|gpu| {
        let here = Location::coordinator(gpu);
        facts.allocation_granularity.iter().filter(|tail| tail.location == here).map(|tail| tail.bytes().unwrap()).sum::<u64>()
            + facts.allowances.iter().filter(|owner| owner.location == here
                && [STREAM_SLABS, LATE_STREAM_SLABS].iter().any(|group| owner.source.starts_with(group)))
                .map(|owner| owner.bytes).sum::<u64>()
    }).min().unwrap();
    assert!(backing > 16 << 20, "{backing}");
    let card = 101_970_345_984 - spare as usize;
    assert_eq!(admit_start_on(V41_EXL3_MAX, &snapshot, true, Some(POOL), card)?.placement.pool_tokens, POOL as u64);
    let refused = admit_start_on(V41_EXL3_MAX, &snapshot, true, Some(POOL), card - (16 << 20)).err().context("16 MiB short")?;
    assert!(refused.chain().any(|cause| matches!(cause.downcast_ref::<Refusal>(), Some(Refusal::Capacity { .. }))), "{refused:#}");
    Ok(())
}

/// The same over the published headers, with the vision tower each of those starts opens and MIN's push plan.
#[test]
#[ignore = "reads the headers of the published MIN and MAX checkpoints: CUTEAFD_V41_EXL3_MIN, CUTEAFD_V41_EXL3_MAX"]
fn published_exl3_starts_pass_admission() -> Result<()> {
    for (quant, name) in [(V41_EXL3_MIN, "CUTEAFD_V41_EXL3_MIN"), (V41_EXL3_MAX, "CUTEAFD_V41_EXL3_MAX")] {
        let snapshot = std::path::PathBuf::from(std::env::var(name).with_context(|| name.to_owned())?);
        let tower = crate::families::deepseek_v41::v41_vision::VisionRuntime::names();
        let catalog = cuteafd_loader_placement::read_official_v41_role_catalog(&snapshot, "vision", |name| tower.iter().any(|own| own == name))?;
        assert_eq!(catalog.tensors().len(), tower.len());
        if quant.name == "min" { check_spark_push(&snapshot, None, snapshot.ancestors().nth(4).context("hub root")?)?; }
        for dspark in [false, true] {
            let admitted = admit_start(quant, &snapshot, dspark).with_context(|| format!("{} drafter {dspark}", quant.name))?;
            eprintln!("{} drafter {dspark}: {} local layers, {} pool tokens", quant.name, admitted.placement.onboard_layers, admitted.placement.pool_tokens);
        }
    }
    Ok(())
}

/// The push to two Sparks is planned from a catalog opened anew, beside the Engram source the coordinator
/// serves from, and lands every rank's experts where the Spark itself expects them.
fn check_spark_push(snapshot: &std::path::Path, engram: Option<std::path::PathBuf>, root: &std::path::Path) -> Result<()> {
    use crate::shared::memory::push_exl3::RankPlan;
    let args = crate::cli::NativeServeArgs { engram_snapshot: engram,
        ..start_args(V41_EXL3_MIN, snapshot, std::path::Path::new("/unused.so"), false)? };
    let catalog = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::open_v41_catalog(
        &args.snapshot, args.engram_snapshot.as_deref())?;
    let admission = admission::plan_sparks(&args, &catalog, 0, 2752, false, false)?.context("a Spark admission")?;
    let pushed = admission.push_catalog_for_test()?;
    let source = |catalog: &OfficialV41Catalog| super::engram_source(catalog).map(|source| source.label());
    assert!(source(&catalog).is_some());
    assert_eq!(source(&pushed), source(&catalog));
    let (layers, assignments) = admission.admitted();
    assert_eq!((layers.len(), assignments.len()), (40, 2));
    for (rank, assignment) in assignments.iter().enumerate() {
        let own = cuteafd_loader_placement::read_official_v41_spark_catalog(snapshot, rank, 2)?;
        let plan = |catalog| RankPlan::new(catalog, &layers, 2, rank, usize::try_from(assignment.resident_bytes)?);
        let (planned, expected) = (plan(&pushed)?, plan(&own)?);
        assert!(planned.placement == expected.placement, "rank {rank} placement");
        assert_eq!(planned.layout.logical_bytes(), expected.layout.logical_bytes());
        let files = |plan: &RankPlan, catalog| Ok::<_, anyhow::Error>(plan.checked(catalog, root, 2, rank)?.plan.files.clone());
        assert_eq!(files(&planned, &pushed)?, files(&expected, &own)?);
    }
    Ok(())
}

#[test]
fn exl3_spark_push_plans_what_each_spark_expects() -> Result<()> {
    let home = tempfile::tempdir()?;
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MIN);
    let other = home.path().join("other-tables");
    cuteafd_loader_placement::plan::testing::write_v41_engram_source(&other);
    check_spark_push(&snapshot, None, home.path())?;
    check_spark_push(&snapshot, Some(other), home.path())
}

/// The Spark workers run the mode the coordinator resolved (#898): int8 is sealed into their selection, and a
/// launch at 16 bits keeps the selection bytes it had before.
#[test]
#[cfg(test)]
fn exl3_spark_selection_names_int8_prefill_only_when_it_runs() -> Result<()> {
    use cuteafd_loader_placement::plan::fitq_prefill::{Policy, Request};
    let (home, root) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MIN);
    let mut args = start_args(V41_EXL3_MIN, &snapshot, &root.path().join("libcuteafd_native.so"), false)?;
    let catalog = super::open_catalog(&args)?;
    let package = exl3_package(root.path(), &catalog, 1)?;
    write_package(&package, [25, 3], 384, 6, 2304)?;
    let select = |args: &crate::cli::NativeServeArgs| -> Result<_> {
        let admission = admission::plan_sparks(args, &catalog, 0, 2752, false, false)?.context("a Spark admission")?;
        Ok((admission.selection_for_test().fitq_prefill(), serde_json::to_string(admission.selection_for_test())?))
    };
    let (sealed, wire) = select(&args)?;
    assert!(sealed.is_none() && !wire.contains("fitq_prefill"));
    args.fitq_prefill = Request::Int8;
    let error = format!("{:#}", select(&args).unwrap_err());
    assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs"), "{error}");
    write_a8_siblings(&package)?;
    assert_eq!(select(&args)?.0, Some(Policy::Int8));
    for request in [Request::Auto, Request::Exact] {
        args.fitq_prefill = request;
        assert_eq!(select(&args)?, (None, wire.clone()), "{request}");
    }
    // Four Sparks hold compact slices without an int8 kernel.
    args.fitq_prefill = Request::Int8;
    let two = std::mem::replace(&mut args.peers, (1..=4).map(|rank| format!("10.55.0.{rank}:19441").parse().unwrap()).collect());
    let error = format!("{:#}", select(&args).unwrap_err());
    assert!(error.contains("not for 4"), "{error}");
    args.peers = two;
    // A decode lane wider than the 16-bit programs would run the int8 ones.
    args.decode_rows = "256".parse().map_err(|error| anyhow::anyhow!("{error}"))?;
    let error = format!("{:#}", select(&args).unwrap_err());
    assert!(error.contains("needs DECODE_ROWS of at most 128"), "{error}");
    Ok(())
}

fn serve_args(snapshot: &std::path::Path, extra: &[&str]) -> Result<crate::cli::NativeServeArgs> {
    use clap::Parser;
    let base = ["cuteafd", "serve-native", "--snapshot", snapshot.to_str().context("path")?, "--native-lib", "/unused.so",
        "--peers", "10.55.0.1:19441,10.55.0.2:19441", "--prefill-batch-tokens", "2752"];
    let crate::cli::Commands::ServeNative(args) = crate::cli::Cli::try_parse_from(base.iter().chain(extra))?.command else {
        anyhow::bail!("serve-native")
    };
    Ok(args)
}

/// A second Engram source separates everything cached or reported, and nothing the Spark workers compare.
#[test]
fn exl3_starts_name_their_engram_source() -> Result<()> {
    use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, testing::{write_v41_engram_source, write_v41_snapshot}};
    let home = tempfile::tempdir()?;
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MIN);
    let other = home.path().join("hub/models--someone--engram/snapshots/rev");
    write_v41_engram_source(&other);
    let official = tempfile::tempdir()?;
    write_v41_snapshot(official.path());
    let identity = |catalog: &OfficialV41Catalog| super::prefix::Arenas::empty().with_engram_source(super::engram_source(catalog)).identity();

    let (pinned, named) = (serve_args(&snapshot, &[])?, serve_args(&snapshot, &["--engram-snapshot", other.to_str().context("path")?])?);
    let [first, second] = [super::open_catalog(&pinned)?, super::open_catalog(&named)?];
    assert_ne!(identity(&first), identity(&second));
    let source = |args, catalog: &OfficialV41Catalog| admission::provenance_layout(args, catalog, 1)["engram_source"].clone();
    assert_eq!(source(&pinned, &first), format!("{}@{}", cuteafd_core::launch_settings::V41_ENGRAM,
        cuteafd_core::launch_settings::V41_ENGRAM_REVISION));
    assert_eq!(source(&named, &second), "someone/engram@rev");

    let plain = serve_args(official.path(), &[])?;
    let catalog = super::open_catalog(&plain)?;
    assert_eq!(identity(&catalog), cuteafd_core::PrefixIdentity::NATIVE);
    assert!(admission::provenance_layout(&plain, &catalog, 1).get("engram_source").is_none());
    let refused = super::open_catalog(&serve_args(official.path(), &["--engram-snapshot", other.to_str().context("path")?])?);
    assert!(refused.unwrap_err().to_string().contains("takes no separate Engram tables"));
    // The checkpoint opens before any weight is loaded, so this refusal costs nothing.
    let spark = ["--engram-placement", "spark"];
    let refused = super::open_catalog(&serve_args(&snapshot, &spark)?).unwrap_err();
    assert_eq!(refused.to_string(), cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::SPARK_ENGRAM_UNSUPPORTED);
    super::open_catalog(&serve_args(official.path(), &spark)?)?;

    // A worker identifies the checkpoint it opens itself, so the view its admission names must be that one.
    let worker = |view: &CheckpointView| cuteafd_transport::worker_selection::WorkerIdentity::from_view(view,
        first.routed_experts().geometry()?, crate::shared::spark_topology::world(2)?, None);
    let opened = worker(&CheckpointView::select(&snapshot, CoreView::Original)?)?;
    for (args, catalog) in [(&pinned, &first), (&named, &second)] {
        assert_eq!(worker(&admission::worker_view(args)?)?, opened);
        assert_ne!(worker(catalog.selected_view().context("view")?)?, opened, "the coordinator's own view names its source");
    }
    Ok(())
}

/// Every V4.1 workspace arena (`hc`, `window`, `engram`, `projection`) exposes 64 KiB-aligned hot
/// activation views, charges its exact padded backing once to its named owner with zero untagged
/// bytes, and releases every byte on drop.
#[test]
fn v41_workspace_arenas_expose_64k_hot_views_and_exact_ledger_accounting() -> Result<()> {
    use crate::shared::memory::weight_arena::workspace_arena;
    use cuteafd_core::{aligned_device::DEVICE_ALIGN_64K, memory_layout::ArenaTag};
    use cuteafd_ffi::memory_ledger::{self, Space};

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 34)?;
    let device = library.cuda_get_device()?;
    let window_layers: Vec<usize> = (0..20).collect();
    let cases = [
        ("v41-hc-64", v41_workspace::hc(64)?, &["normalized"][..]),
        ("v41-window-64", v41_workspace::window(64, 64, &window_layers, Some(128 * 1024))?, &["input", "scratch"][..]),
        ("v41-engram-64", v41_workspace::engram(64, 128 * 1024)?,
            &["embeddings", "output", "residual", "projected", "scratch"][..]),
        ("v41-proj-64", v41_workspace::projection(64, 5120, 5120, Some(128 * 1024), true)?,
            &["input", "scratch"][..]),
    ];
    for (name, layout, hot_views) in cases {
        let owner = format!("test/v41-align64k/{name}");
        let expected_bytes = layout.bytes();
        {
            let _guard = memory_ledger::owner(&owner);
            let arena = workspace_arena(&library, layout, ArenaTag::workspace("test/v41-align64k"))?;
            for &view_name in hot_views {
                let bytes = arena.layout().view(view_name).context(view_name)?.bytes();
                let view = arena.view(view_name, bytes)?;
                assert_eq!(view.buffer.ptr as usize % DEVICE_ALIGN_64K, 0,
                    "{name}.{view_name} must be 64 KiB aligned");
            }
            let snap = memory_ledger::snapshot();
            let (_, untagged) = snap.by_kind(Space::Device, device);
            assert_eq!(untagged, 0, "{name} left untagged bytes");
            let charged = snap.by_owner(Space::Device, device).get(owner.as_str()).copied().unwrap_or(0);
            assert_eq!(charged, expected_bytes, "{name} ledger bytes must equal exact planned arena bytes");
        }
        let after = memory_ledger::snapshot().by_owner(Space::Device, device).get(owner.as_str()).copied().unwrap_or(0);
        assert_eq!(after, 0, "{name} drop must release full backing");
    }
    Ok(())
}
