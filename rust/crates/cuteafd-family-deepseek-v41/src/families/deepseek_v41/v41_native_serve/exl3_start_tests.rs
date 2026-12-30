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

/// Prefill reserve, unit, slots, decode rows and lanes. The decode rows are the server's ([`server_rows_for_test`]):
/// every server up to 256 rows decodes with the fused programs in bounded `<=128`-row pieces.
const SHAPES: [(u32, u32, usize, u32, u8); 6] = [(4096, 4096, 1, 64, 1), (8192, 2752, 2, 64, 2), (8192, 4096, 4, 64, 2),
    (4096, 4096, 1, 8, 1), (8192, 2752, 2, 65, 1), (8192, 2752, 2, 128, 2)];

/// `--decode-rows` of servers across cap=128 and wide bounded-piece decode (`129`, `255`, `256`).
const SERVERS: [u32; 7] = [8, 64, 65, 128, 129, 255, 256];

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
pub(super) fn programs(catalog: &OfficialV41Catalog) -> Result<(Value, Vec<Value>)> {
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
    if catalog.fitq2().is_some() {
        for entry in &mut entries {
            let name = entry["name"].as_str().unwrap();
            if name.starts_with("dense_trellis_k6_in_") { entry["geometry"]["k_order"] = json!("fitq2"); }
            else if name.starts_with("dense_trellis_k6_core_") { entry["geometry"]["fitq_abi"] = json!(1); }
        }
        entries.extend(cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::fitq2_vision_program_fixture());
        return Ok((json!({"families": {"dense_trellis_k6": {"abi_version": 1, "fitq_abi": 1, "row_policies": policies}},
            "programs": entries}), entries));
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
                    Default::default(), exact as u64) {
                    report.0.push(format!("{} drafter {dspark} {ranks} RTX reserve {reserve} unit {unit} {policy}: {error:#}", quant.name));
                };
                let slot = LocalExpertWave::exl3_device_bytes(&one, cuteafd_core::coordinator_programs::v41_aot_rows(unit).context("unit")?, prefill)?;
                let lane = LocalExpertWave::exl3_device_bytes(&one, super::decode_expert_capacity(decode, Policy::Exact)?, prefill)?;
                verify(1, slot * slots + lane * usize::from(lanes));
                let arena = |rows, unit, step| tp2_ffn::Storage::exl3_storage_bytes(&library, &catalog, &two, rows, unit, step, policy);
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
        u64::from(reserve), decode, lanes, Request::Auto, Default::default(), 0).unwrap_err();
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

fn decodes_of(_server: u32) -> Kind { Kind::Fused }

/// The kinds launched since [`Fixture::record_program_launches`]. `wo_a`'s decode program and fused dense decode
/// each run in bounded `<=128`-row pieces.
fn kinds(fixture: &Fixture, library: &NativeLibrary, entries: &[Value]) -> Result<BTreeSet<Kind>> {
    let mut kinds = BTreeSet::new();
    for launch in fixture.program_launches(library)? {
        let name = entries[launch.index as usize]["name"].as_str().unwrap().strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
        let (kind, widest) = if name.starts_with("v41_wo_a_decode_") { (None, 128) }
            else if name.starts_with("v41_mul1_decode_") { (Some(Kind::Fused), 128) }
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
            for rows in [1, 64, 65, 128, 129, 255, capacity].into_iter().filter(|&rows| rows <= capacity) {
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
                        // Only slot 0 allocates a target head (#911).
                        slot("target heads", heads(cuteafd_core::V41_VERIFY_ROWS)?[rank]);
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

/// The programs a step of `rows` rows runs for `matrices`, in names: prefill V4.1's own route of that row count,
/// and decode the fused dense programs (in bounded `<=128`-row pieces up to 256 rows).
fn route(matrices: &[Matrix], step: Step, _server: u32, rows: u32, _manifest: &Value) -> BTreeSet<String> {
    matrices.iter().flat_map(|&matrix| match (step, matrix) {
        (Step::Prefill, _) => matrix.launches(rows as usize, 188).into_iter().map(|launch| launch.program).collect::<Vec<_>>(),
        (Step::Decode, Matrix::WoA { bits }) => vec![format!("v41_wo_a_decode_k{bits}_s8")],
        (Step::Decode, _) => vec![matrix.fused_decode_program().unwrap()],
    }).collect()
}

/// Exact program stems (without `dense_trellis_k6_`) launched since [`Fixture::record_program_launches`],
/// enforcing each decode program's piece-width ceiling (`<= 128` for fused decode and `wo_a`).
fn launched(fixture: &Fixture, library: &NativeLibrary, entries: &[Value]) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for launch in fixture.program_launches(library)? {
        let name = entries[launch.index as usize]["name"].as_str().unwrap()
            .strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
        let widest = if name.starts_with("v41_wo_a_decode_") { 128 }
            else if name.starts_with("v41_mul1_decode_") { 128 }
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
        for rows in [1, 64, 65, 128, 129, 200, 255, widest].into_iter().filter(|&rows| rows <= widest) {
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
                // Only prefill slot 0 allocates a target head (verify rows, decode step); slots 1.. hold none.
                on.owner(report, "prefill slot's target head", device, Step::Decode, verify as u32, (prefill("target heads"), 0), &head,
                    || norm.slot_wave(vocabulary, verify, TargetHeadWave::device_bytes(verify)?, 0)?.context("slot 0 head"),
                    |head, rows| head.run_matrices(rows as usize))?;
                for idle_slot in [1usize, 2] {
                    let bytes = allocated(&[device.id], || {
                        anyhow::ensure!(norm.slot_wave(vocabulary, verify, TargetHeadWave::device_bytes(verify)?, idle_slot)?.is_none(),
                            "prefill slot {idle_slot} must not allocate a target head");
                        Ok(())
                    })?;
                    report.equal(format!("{}: GPU{} idle prefill slot {idle_slot} head", on.case, device.id), bytes[0], 0);
                }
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
                    || DistributedTargetHead::for_slot(devices, norm.get(), shards, verify, DistributedTargetHead::device_bytes(verify, 64640)?, 0)?
                        .context("slot 0 distributed head"),
                    |head, rows| head.run_matrices(rows as usize))?;
                for idle_slot in [1usize, 2] {
                    let bytes = allocated(&[0, 1], || {
                        anyhow::ensure!(DistributedTargetHead::for_slot(devices, norm.get(), shards, verify,
                            DistributedTargetHead::device_bytes(verify, 64640)?, idle_slot)?.is_none(),
                            "distributed prefill slot {idle_slot} must not allocate a target head");
                        Ok(())
                    })?;
                    report.equal(format!("{}: GPU{} idle prefill slot {idle_slot} head", on.case, device.id), bytes[gpu], 0);
                }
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
    check_lanes(V41_EXL3_MAX, 2, 4096, 2048, 2)
}
#[test]
fn two_prefill_slots_with_double_reserve_match_the_plan_min() -> Result<()> {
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

/// Every dSpark dense owner (`DsparkMainContext`, `Chain`, and `Terminal`) on 1 RTX or 2 RTX,
/// for one published quant and every server decode width: exact ledger bytes against `owners.rs`
/// (`dspark_over`) and exact program names against `route()`.
fn check_drafter_owners(quant: V41Exl3Quant, ranks: usize) -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_experts::dspark::{DistributedDsparkTerminal, DsparkTerminal},
        v41_tensors::{VocabularyHead, VocabularyShard},
    };
    let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"), "scratch_bytes": 256}))});
    let mut report = Report(Vec::new());
    {
        {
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

#[test]
fn the_drafter_owners_run_their_step_in_the_memory_of_the_plan() -> Result<()> {
    check_drafter_owners(V41_EXL3_MIN, 1)
}
#[test]
fn the_drafter_owners_run_their_step_in_the_memory_of_the_plan_min_2rtx() -> Result<()> {
    check_drafter_owners(V41_EXL3_MIN, 2)
}
#[test]
fn the_drafter_owners_run_their_step_in_the_memory_of_the_plan_max_1rtx() -> Result<()> {
    check_drafter_owners(V41_EXL3_MAX, 1)
}
#[test]
fn the_drafter_owners_run_their_step_in_the_memory_of_the_plan_max_2rtx() -> Result<()> {
    check_drafter_owners(V41_EXL3_MAX, 2)
}

/// The steps lane `lane` of a server of `server` decode rows commits to the drafter: decode steps up to the server's rows and,
/// on lane 0, prefill units of any size.
fn main_context_steps(server: u32, lane: usize) -> Vec<(Step, u32)> {
    [1, 8, 64, 65, 128, 129, 255, 256, 2048].into_iter().flat_map(|rows| [(Step::Prefill, rows), (Step::Decode, rows)])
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

/// Encoder units end before the head, and every non-unit prefill step (replay, continuation, scoring, cold steps,
/// startup capture) runs on slot 0. So across EVERY head format (Off, Draft, All, Packed, Exl3) and both 1-GPU and
/// 2-GPU topologies, only prefill slot 0 allocates target-head buffers (and streams), planner == runtime holds to the
/// byte with zero untagged ledger bytes, and slots 1..2 save the full idle head footprint (~88.0 MB 1-GPU; ~42.8 MB
/// GPU 0 + ~122.5 MB GPU 1 on 2 GPUs, plus head_scratch for Packed/All).
#[test]
fn only_the_first_prefill_slot_runs_its_head() -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_target_head::TargetHeadWeights,
        v41_tensors::{self, VocabularyHead, VocabularyShard},
    };
    use cuteafd_ffi::memory_ledger::{self, Space};

    const SLOTS: usize = 3;
    const ROWS: usize = cuteafd_core::V41_VERIFY_ROWS;
    assert_eq!(ROWS, 64);
    const BASE_1GPU: usize = 44_088_832;
    const BASE_2GPU: [usize; 2] = [21_463_552, 61_293_056];

    let full_fp8_manifest = {
        let matrices = [(5120, 1280), (1280, 32768), (32768, 8192), (8192, 5120),
            (5120, 2304), (2304, 5120), (5120, 512), (1280, 4096),
            (6144, 25600), (15360, 5120), (5120, 1152), (1152, 5120)];
        let mut variants = Vec::new();
        for (k, n) in matrices {
            let narrow = k == 5120 && matches!(n, 1280 | 512);
            for capacity in [1, 16, 64, 80, 256, 1024, 4096] {
                let single_decode = narrow && matches!(capacity, 1 | 16 | 80);
                variants.push(json!({
                    "capacity": capacity, "input_dim": k, "output_dim": n,
                    "plan_sms": 0, "label": format!("matrix_{k}_{n}_{capacity}"),
                    "scratch_bytes": 256,
                    "expected_m": if single_decode || (!narrow && capacity <= 80) { 16 } else { capacity },
                    "split_k_slices": if single_decode { 4 } else { 1 },
                    "all_rows": single_decode || (!narrow && capacity <= 80),
                    "decode_only": false,
                }));
                if narrow && matches!(capacity, 64 | 256) {
                    variants.push(json!({
                        "capacity": capacity, "input_dim": k, "output_dim": n,
                        "plan_sms": 0, "label": format!("matrix_{k}_{n}_{capacity}_decode"),
                        "scratch_bytes": 256, "expected_m": 16, "split_k_slices": 4,
                        "all_rows": true, "decode_only": true,
                    }));
                }
            }
        }
        json!({"variants": variants})
    };
    let fp8_manifest = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"),
        "scratch_bytes": 256}))});

    // 1. Non-EXL3 formats (Off, Draft, All, Packed) on 1 GPU and 2 GPUs.
    {
        let fixture = Fixture::build_for_tests()?;
        let library = &fixture.load()?;
        fixture.configure_device_identity(library, 188, 12, 0, "fixture")?;
        fixture.configure_device_flags(library, 0)?;
        for gpu in 0..2 { fixture.configure_memory(library, gpu, 64 << 30)?; }
        fixture.immediate_copies(library)?;
        fixture.extent_only(library)?;
        let home = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(home.path());
        let catalog = read_official_v41_catalog(home.path())?;
        let devices = [0, 1].map(|id| Device { library, id });
        let plan = NativePrograms::new(&full_fp8_manifest, 188)?;

        for mode in [Fp8Head::Off, Fp8Head::Draft, Fp8Head::All, Fp8Head::Packed] {
            let _mode = v41_tensors::head_mode_for_test(mode);
            let expected_scratch = if mode.target() {
                plan.head_scratch(mode, ROWS as u64, 129280)?.into_iter().sum::<u64>() as usize
            } else { 0 };

            // 1 GPU
            library.cuda_set_device(0)?;
            let norm0 = TargetHeadWeights::load_in(library, &catalog, 10240, 16 << 20, None)?;
            let vocab = {
                // Recorder avoids reading a 1.3 GiB zero-filled safetensors payload while keeping real allocations.
                let _rec = crate::shared::experts::rtx::dense::Recorder::start(mode != Fp8Head::Draft)?;
                VocabularyHead::load_in_with_programs(library, &catalog, VocabularyHead::plan(&catalog)?, 16 << 20, None, None)?
            };
            let slots_plan = plan.prefill_slots(8256, 2752, ROWS as u64, 1, SLOTS, 16, mode, true)?;
            let planned = group(&slots_plan, 0, "prefill slots target heads");
            let single = BASE_1GPU + expected_scratch;
            assert_eq!(planned as usize, single, "{mode:?} 1-GPU plan");

            let mut slot_heads = Vec::new();
            let streams_before = fixture.events()?.bytes().filter(|&b| b == b'V').count();
            let runtime_bytes = allocated(&[0], || {
                for slot in 0..SLOTS {
                    let head = norm0.slot_wave(&vocab, ROWS, TargetHeadWave::device_bytes(ROWS)?, slot)?;
                    assert_eq!(head.is_some(), slot == 0, "{mode:?} 1-GPU slot {slot}");
                    slot_heads.push(head);
                }
                Ok(())
            })?;
            let streams_created = fixture.events()?.bytes().filter(|&b| b == b'V').count() - streams_before;
            assert_eq!(streams_created, 2, "{mode:?} 1-GPU: only slot 0 opens 2 head streams");
            assert_eq!(runtime_bytes[0], planned as usize, "{mode:?} 1-GPU planner == runtime");
            assert_eq!(3 * single - runtime_bytes[0], 2 * single, "{mode:?} 1-GPU 3-slot savings");
            if !mode.target() {
                assert_eq!(3 * single - runtime_bytes[0], 88_177_664);
            }
            for idle_slot in 1..SLOTS {
                let before_streams = fixture.events()?.bytes().filter(|&b| b == b'V').count();
                let idle_bytes = allocated(&[0], || {
                    assert!(norm0.slot_wave(&vocab, ROWS, TargetHeadWave::device_bytes(ROWS)?, idle_slot)?.is_none());
                    Ok(())
                })?;
                assert_eq!(idle_bytes[0], 0, "{mode:?} 1-GPU idle slot {idle_slot} allocates 0 B");
                assert_eq!(fixture.events()?.bytes().filter(|&b| b == b'V').count(), before_streams, "{mode:?} 1-GPU idle slot opens 0 streams");
            }
            assert_eq!(memory_ledger::snapshot().by_kind(Space::Device, 0).1, 0, "{mode:?} 1-GPU zero untagged bytes");
            drop(slot_heads);
            drop(vocab);
            drop(norm0);

            // 2 GPUs
            let norm1 = devices[1].own(|| TargetHeadWeights::load_in(library, &catalog, 10240, 16 << 20, None))?;
            let shards: Vec<_> = {
                let _rec = crate::shared::experts::rtx::dense::Recorder::start(mode != Fp8Head::Draft)?;
                (0..2usize).map(|rank| {
                    let tokens = rank * 64640..(rank + 1) * 64640;
                    devices[rank].own(|| VocabularyShard::load_in_with_programs(
                        library, &catalog, tokens.clone(), VocabularyShard::load_bytes(&catalog, tokens)?, 16 << 20, None, None))
                }).collect::<Result<Vec<_>>>()?
            };
            let shard_refs = [shards[0].get(), shards[1].get()];
            let slots_plan = plan.prefill_slots(8256, 2752, ROWS as u64, 2, SLOTS, 16, mode, false)?;
            let planned = [0usize, 1].map(|rank| group(&slots_plan, rank, "prefill slots target heads"));
            let expected_scratch_tp2 = if mode.target() {
                plan.head_scratch(mode, ROWS as u64, 64640)?.into_iter().sum::<u64>() as usize
            } else { 0 };
            let single = [BASE_2GPU[0] + expected_scratch_tp2, BASE_2GPU[1] + expected_scratch_tp2];
            assert_eq!([planned[0] as usize, planned[1] as usize], single, "{mode:?} 2-GPU plan");

            let mut slot_heads = Vec::new();
            let streams_before = fixture.events()?.bytes().filter(|&b| b == b'V').count();
            let runtime_bytes = allocated(&[0, 1], || {
                for slot in 0..SLOTS {
                    let head = DistributedTargetHead::for_slot(
                        devices, norm1.get(), shard_refs, ROWS, DistributedTargetHead::device_bytes(ROWS, 64640)?, slot)?;
                    assert_eq!(head.is_some(), slot == 0, "{mode:?} 2-GPU slot {slot}");
                    slot_heads.push(head);
                }
                Ok(())
            })?;
            let streams_created = fixture.events()?.bytes().filter(|&b| b == b'V').count() - streams_before;
            assert_eq!(streams_created, 9, "{mode:?} 2-GPU: only slot 0 opens 2+7 head streams");
            for rank in 0..2 {
                assert_eq!(runtime_bytes[rank], planned[rank] as usize, "{mode:?} 2-GPU rank {rank} planner == runtime");
                assert_eq!(3 * single[rank] - runtime_bytes[rank], 2 * single[rank], "{mode:?} 2-GPU rank {rank} savings");
                assert_eq!(memory_ledger::snapshot().by_kind(Space::Device, rank as i32).1, 0, "{mode:?} 2-GPU rank {rank} zero untagged");
            }
            if !mode.target() {
                assert_eq!(3 * single[0] - runtime_bytes[0], 42_927_104);
                assert_eq!(3 * single[1] - runtime_bytes[1], 122_586_112);
            }
            for idle_slot in 1..SLOTS {
                let before_streams = fixture.events()?.bytes().filter(|&b| b == b'V').count();
                let idle_bytes = allocated(&[0, 1], || {
                    assert!(DistributedTargetHead::for_slot(
                        devices, norm1.get(), shard_refs, ROWS, DistributedTargetHead::device_bytes(ROWS, 64640)?, idle_slot)?.is_none());
                    Ok(())
                })?;
                assert_eq!(idle_bytes, [0, 0], "{mode:?} 2-GPU idle slot {idle_slot} allocates 0 B");
                assert_eq!(fixture.events()?.bytes().filter(|&b| b == b'V').count(), before_streams, "{mode:?} 2-GPU idle slot opens 0 streams");
            }
            drop(slot_heads);
        }
    }

    // 2. EXL3 format across all SERVERS on 1 GPU and 2 GPUs (including decode program routing on slot 0).
    let fixture = Fixture::build_for_tests()?;
    let library = &fixture.load()?;
    fixture.configure_device_identity(library, 188, 12, 0, "fixture")?;
    fixture.configure_device_flags(library, 0)?;
    for gpu in 0..2 { fixture.configure_memory(library, gpu, 64 << 30)?; }
    fixture.immediate_copies(library)?;
    let home = tempfile::tempdir()?;
    let catalog = catalog(home.path(), V41_EXL3_MIN, false)?;
    write_markers(&catalog)?;
    let (manifest, entries) = programs(&catalog)?;
    fixture.register_programs(library, &entries)?;
    let path = home.path().join("PROGRAMS.json");
    std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
    let dense = library.programs()?.with_manifest(&path)?;
    let devices = [0, 1].map(|id| Device { library, id });
    let norm0 = TargetHeadWeights::load_in(library, &catalog, 10240, 16 << 20, None)?;
    let norm1 = devices[1].own(|| TargetHeadWeights::load_in(library, &catalog, 10240, 16 << 20, None))?;
    let vocab = VocabularyHead::load_in_with_programs(library, &catalog, 2 << 30, 16 << 20, None, Some(&dense))?;
    let shards: Vec<_> = (0..2usize).map(|rank| {
        let tokens = rank * 64640..(rank + 1) * 64640;
        devices[rank].own(|| VocabularyShard::load_in_with_programs(
            library, &catalog, tokens.clone(), VocabularyShard::load_bytes(&catalog, tokens)?, 16 << 20, None, Some(&dense)))
    }).collect::<Result<Vec<_>>>()?;
    let shard_refs = [shards[0].get(), shards[1].get()];
    fixture.extent_only(library)?;
    fixture.accept_program_launches(library)?;
    library.cuda_set_device(0)?;

    for server in SERVERS {
        let _server = server_rows_for_test(server);
        let plan = NativePrograms::new(&fp8_manifest, 188)?.with_core(catalog.exl3_core(), false, server.into())?;

        // 1 GPU EXL3
        let slots_plan = plan.prefill_slots(8256, 2752, server.into(), 1, SLOTS, 16, Fp8Head::Exl3, true)?;
        let planned = group(&slots_plan, 0, "prefill slots target heads");
        let mut slot0_head = None;
        let runtime_bytes = allocated(&[0], || {
            for slot in 0..SLOTS {
                let head = norm0.slot_wave(&vocab, ROWS, TargetHeadWave::device_bytes(ROWS)?, slot)?;
                assert_eq!(head.is_some(), slot == 0);
                if slot == 0 { slot0_head = head; }
            }
            Ok(())
        })?;
        assert_eq!(runtime_bytes[0], planned as usize, "EXL3 1-GPU server={server} planner == runtime");
        fixture.record_program_launches(library)?;
        slot0_head.as_ref().unwrap().run_matrices(ROWS)?;
        assert_eq!(kinds(&fixture, library, &entries)?, BTreeSet::from([decodes_of(server)]), "a server of {server}");
        drop(slot0_head);

        // 2 GPU EXL3
        let slots_plan = plan.prefill_slots(8256, 2752, server.into(), 2, SLOTS, 16, Fp8Head::Exl3, false)?;
        let planned = [0usize, 1].map(|rank| group(&slots_plan, rank, "prefill slots target heads"));
        let mut slot0_head = None;
        let runtime_bytes = allocated(&[0, 1], || {
            for slot in 0..SLOTS {
                let head = DistributedTargetHead::for_slot(
                    devices, norm1.get(), shard_refs, ROWS, DistributedTargetHead::device_bytes(ROWS, 64640)?, slot)?;
                assert_eq!(head.is_some(), slot == 0);
                if slot == 0 { slot0_head = head; }
            }
            Ok(())
        })?;
        assert_eq!(runtime_bytes[0], planned[0] as usize, "EXL3 2-GPU rank 0 server={server}");
        assert_eq!(runtime_bytes[1], planned[1] as usize, "EXL3 2-GPU rank 1 server={server}");
        fixture.record_program_launches(library)?;
        slot0_head.as_mut().unwrap().run_matrices(ROWS)?;
        assert_eq!(kinds(&fixture, library, &entries)?, BTreeSet::from([decodes_of(server)]), "2-GPU server of {server}");
        drop(slot0_head);
    }
    Ok(())
}

/// Sparse official-layout checkpoint with the full tokenizer compression map.
pub(super) fn engram_snapshot() -> Result<tempfile::TempDir> {
    let home = tempfile::tempdir()?;
    cuteafd_loader_placement::plan::testing::write_v41_snapshot(home.path());
    let vocab_entries: String = (0..129_280usize)
        .map(|i| if i < 99_092 { format!("\"t{i}\":{i}") } else { format!("\"T{}\":{i}", i - 99_092) })
        .collect::<Vec<_>>()
        .join(",");
    std::fs::write(
        home.path().join("tokenizer.json"),
        format!(r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{vocab_entries}}},"unk_token":"t0"}}}}"#),
    )?;
    Ok(home)
}

/// Attempting to run, capture, sample, or read logits from a target head on any non-slot-0 prefill pass
/// fails closed with the typed `MissingTargetHead` error on both 1-GPU `TargetPass` and 2-GPU `DistributedTargetPass`.
#[test]
fn non_slot_zero_prefill_pass_rejects_target_head_execution_and_capture() -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_backbone_cache::{BackboneCache, CachePlacement},
        v41_backbone_execution::{BackboneExecution, CacheProducerWeights, DistributedExecution, PlacedProducerWaves},
        v41_backbone_lane::{BackboneLane, BackboneLaneWeights},
        v41_block::BlockOutput,
        v41_engram::{layer::{EngramGate, EngramLayerWeights}, placement::{PlacedEngram, PlacedEngramWeights}, EngramDeviceRows},
        v41_experts::coordinator::NativeTp4Wave,
        v41_index_lane::{IndexLane, IndexLaneWeights},
        v41_requests::{RequestTokens, Requests},
        v41_target_embedding::TargetEmbeddingWave,
        v41_target_head::{SampledTargetRows, TargetHeadWeights},
        v41_target_pass::{DistributedTargetPass, MissingTargetHead, TargetPass, TargetTapWave},
        v41_tensors::{self, NativeRtxTensors, VocabularyHead, VocabularyShard},
    };
    use std::cell::RefCell;
    use std::time::Duration;

    let assert_missing = |label: &str, result: Result<()>| {
        let error = result.err().unwrap_or_else(|| panic!("{label} must fail with MissingTargetHead"));
        assert_eq!(error.downcast_ref::<MissingTargetHead>(), Some(&MissingTargetHead), "{label}: got {error:#}");
    };

    let _mode = v41_tensors::head_mode_for_test(Fp8Head::Off);
    let fixture = Fixture::build_for_tests()?;
    let library = &fixture.load()?;
    fixture.configure_device_identity(library, 188, 12, 0, "fixture")?;
    fixture.configure_device_flags(library, 0)?;
    for gpu in 0..2 { fixture.configure_memory(library, gpu, 64 << 30)?; }
    fixture.immediate_copies(library)?;
    fixture.extent_only(library)?;
    let home = engram_snapshot()?;
    let catalog = &read_official_v41_catalog(home.path())?;
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let devices = [0, 1].map(|id| Device { library, id });
    let staging = 16 << 20;
    let rows = cuteafd_core::V41_VERIFY_ROWS;
    let rows_u32 = rows as u32;
    let dummy_residual = crate::shared::memory::DeviceAllocation::new(library, 2 * 40960, crate::shared::memory::TEST)?;
    let dummy_pre = crate::shared::memory::DeviceAllocation::new(library, 2 * 16, crate::shared::memory::TEST)?;
    let dummy_logits = crate::shared::memory::DeviceAllocation::new(library, 129280 * 4, crate::shared::memory::TEST)?;
    let dummy_block = unsafe { BlockOutput::from_test_buffers(19, &[0, 1], dummy_residual.buffer, dummy_pre.buffer)? };
    let dummy_sampled = SampledTargetRows {
        logits: dummy_logits.buffer,
        ids: vec![0],
        scores: vec![0.0],
        status: vec![0],
        status_detail: vec![0],
    };

    // 1-GPU TargetPass: slot 0 has head, slot 1 has None.
    {
        library.cuda_set_device(0)?;
        let _rec = crate::shared::experts::rtx::dense::Recorder::start(true)?;
        let backbone = BackboneLaneWeights::load_in_with_programs(library, catalog, staging, None, false, false, None, None)?;
        let producers = CacheProducerWeights::load_in_with_programs(library, catalog, staging, None, None, None)?;
        let index = IndexLaneWeights::load_in_with_programs(library, catalog, staging, None, None, None)?;
        let embed_names = ["embed.weight".to_string()];
        let table = NativeRtxTensors::load_in(library, catalog, &embed_names, NativeRtxTensors::plan(catalog, &embed_names)?, staging, None)?;
        let engram_weights = [
            EngramLayerWeights::load_in(library, catalog, 0, EngramLayerWeights::device_bytes(library, catalog, 0)?, staging, None)?,
            EngramLayerWeights::load_in(library, catalog, 1, EngramLayerWeights::device_bytes(library, catalog, 1)?, staging, None)?,
        ];
        let norm = TargetHeadWeights::load_in(library, catalog, 10240, staging, None)?;
        let vocab = VocabularyHead::load_in_with_programs(library, catalog, VocabularyHead::plan(catalog)?, staging, None, None)?;
        drop(_rec);

        let make_slot = |slot: usize| -> Result<TargetPass<'_, '_>> {
            TargetPass::new(
                TargetEmbeddingWave::new(library, &table, rows, TargetEmbeddingWave::device_bytes(rows)?)?,
                BackboneLane::new(&backbone, rows_u32, BackboneLane::workspace_bytes_for(&backbone, rows_u32, 0)?.into_iter().sum())?,
                IndexLane::new(&index, rows_u32, IndexLane::workspace_bytes_for(&index, rows_u32, None)?.into_iter().sum())?,
                BackboneExecution::new(&producers, rows_u32, BackboneExecution::workspace_bytes_for(&producers, rows_u32)?)?,
                EngramDeviceRows::new(library, rows, EngramDeviceRows::device_bytes(rows)?)?,
                [EngramGate::new(&engram_weights[0], rows, 1 << 30)?, EngramGate::new(&engram_weights[1], rows, 1 << 30)?],
                norm.slot_wave(&vocab, rows, TargetHeadWave::device_bytes(rows)?, slot)?,
                TargetTapWave::new(library, rows, TargetTapWave::device_bytes(rows)?)?,
                Duration::from_secs(120),
            )
        };
        let mut slot0 = make_slot(0)?;
        let mut slot1 = make_slot(1)?;
        assert!(slot0.has_head());
        assert!(!slot1.has_head());

        // Graph-bank visiting works cleanly on both slots; only slot 0 visits "target_head".
        let mut slot0_sites = Vec::new();
        slot0.visit_graph_banks(&mut |_, site, _, _| { slot0_sites.push(site); Ok(()) })?;
        assert!(slot0_sites.contains(&"target_head"));
        let mut slot1_sites = Vec::new();
        slot1.visit_graph_banks(&mut |_, site, _, _| { slot1_sites.push(site); Ok(()) })?;
        assert!(!slot1_sites.contains(&"target_head"));

        let token_map = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
        let pipeline = unsafe { cuteafd_loader_placement::EngramPipeline::new(
            library, catalog, token_map, cuteafd_loader_placement::EngramStagingShape::new(rows, 2, 1)?, cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
        let mut requests = Requests::new(library, pipeline, 2, [4, 4, 4, 8], BackboneCache::device_bytes(2, [4, 4, 4, 8])?)?;
        let lease = requests.admit(0, 1)?;
        let mut batch = requests.prepare(&[RequestTokens { lease, tokens: &[0, 1], image_mask: None, kind: ExpertV2SourceKind::Prefill }])?;
        let mut transport = NativeTp4Wave::unlinked(library, rows_u32)?;

        assert_missing("1-GPU capture_startup_prefill", slot1.capture_startup_prefill(requests.cache(), &[false; 40]));
        assert_missing("1-GPU capture_startup", slot1.capture_startup(requests.cache(), &[false; 40]));
        assert_missing("1-GPU output", slot1.output(&batch).map(drop));
        assert_missing("1-GPU download_logits", runtime.block_on(slot1.download_logits(&batch, &[0])).map(drop));
        assert_missing("1-GPU download_sampled_rows", runtime.block_on(slot1.download_sampled_rows(&dummy_sampled, &[0])).map(drop));
        assert_missing("1-GPU execute", runtime.block_on(unsafe { slot1.execute(&requests, &mut batch, &mut transport, 0, &[1]) }).map(drop));
        assert_missing("1-GPU execute_decode", runtime.block_on(unsafe { slot1.execute_decode(&requests, &mut batch, &mut transport, 0, &[1]) }).map(drop));
        assert_missing("1-GPU execute_greedy", runtime.block_on(unsafe { slot1.execute_greedy(&requests, &mut batch, &mut transport, 0, &[1]) }).map(drop));
        assert_missing("1-GPU execute_sampled", runtime.block_on(unsafe { slot1.execute_sampled(&requests, &mut batch, &mut transport, 0, &[1], &[], None, 0, false) }));
        assert_missing("1-GPU execute_replay", runtime.block_on(unsafe { slot1.execute_replay(&requests, &mut batch, &mut transport, 0, &[1], &dummy_block) }).map(drop));
        let shared = RefCell::new(&mut requests);
        assert_missing("1-GPU execute_shared", runtime.block_on(unsafe { slot1.execute_shared(&shared, &mut batch, &mut transport, 0, &[1]) }).map(drop));
        assert_missing("1-GPU execute_shared_greedy", runtime.block_on(unsafe { slot1.execute_shared_greedy(&shared, &mut batch, &mut transport, 0, &[1]) }).map(drop));
        assert_missing("1-GPU execute_shared_sampled", runtime.block_on(unsafe { slot1.execute_shared_sampled(&shared, &mut batch, &mut transport, 0, &[1], &[], None, 0, false) }));
        batch.cancel();
    }

    // 2-GPU DistributedTargetPass: slot 0 has head, slot 1 has None.
    {
        let map = CachePlacement::encoder_decoder();
        let _rec = crate::shared::experts::rtx::dense::Recorder::start(true)?;
        let backbone = BackboneLaneWeights::load_in_with_programs(library, catalog, staging, Some(map), false, false, None, None)?;
        let producers = CacheProducerWeights::load_in_with_programs(library, catalog, staging, Some(map), None, None)?;
        let index = IndexLaneWeights::load_in_with_programs(library, catalog, staging, Some(map), None, None)?;
        let embed_names = ["embed.weight".to_string()];
        let table = devices[0].own(|| NativeRtxTensors::load_in(library, catalog, &embed_names, NativeRtxTensors::plan(catalog, &embed_names)?, staging, None))?;
        let engram_weights = PlacedEngramWeights::load_in(library, catalog, map, staging, None)?;
        let norm = devices[1].own(|| TargetHeadWeights::load_in(library, catalog, 10240, staging, None))?;
        let shards: Vec<_> = (0..2usize).map(|rank| {
            let tokens = rank * 64640..(rank + 1) * 64640;
            devices[rank].own(|| VocabularyShard::load_in_with_programs(
                library, catalog, tokens.clone(), VocabularyShard::load_bytes(catalog, tokens)?, staging, None, None))
        }).collect::<Result<Vec<_>>>()?;
        drop(_rec);

        let make_slot = |slot: usize| -> Result<DistributedTargetPass<'_, '_>> {
            DistributedTargetPass::new(
                map,
                devices[0].own(|| TargetEmbeddingWave::new(library, &table, rows, TargetEmbeddingWave::device_bytes(rows)?))?,
                [
                    BackboneLane::new_on_device(&backbone, rows_u32, BackboneLane::placed_workspace_bytes_for(&backbone, rows_u32, 0)?, 0)?,
                    BackboneLane::new_on_device(&backbone, rows_u32, BackboneLane::placed_workspace_bytes_for(&backbone, rows_u32, 1)?, 1)?,
                ],
                [
                    Some(IndexLane::new_on_device(&index, rows_u32, IndexLane::workspace_bytes_for(&index, rows_u32, Some(0))?.iter().sum(), 0)?),
                    Some(IndexLane::new_on_device(&index, rows_u32, IndexLane::workspace_bytes_for(&index, rows_u32, Some(1))?.iter().sum(), 1)?),
                ],
                DistributedExecution::new(&producers, rows_u32, PlacedProducerWaves::device_bytes_for(&producers, map, rows_u32)?)?,
                PlacedEngram::new(&engram_weights, rows, PlacedEngram::device_bytes(&engram_weights, rows)?)?,
                DistributedTargetHead::for_slot(devices, norm.get(), [shards[0].get(), shards[1].get()], rows, DistributedTargetHead::device_bytes(rows, 64640)?, slot)?,
                devices[1].own(|| TargetTapWave::new(library, rows, TargetTapWave::device_bytes(rows)?))?,
                Duration::from_secs(120),
            )
        };
        let slot0 = make_slot(0)?;
        let mut slot1 = make_slot(1)?;
        assert!(slot0.has_head());
        assert!(!slot1.has_head());
        slot1.visit_graph_banks(&mut |_, _, _, _| Ok(()))?;

        let token_map = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
        let pipeline = unsafe { cuteafd_loader_placement::EngramPipeline::new(
            library, catalog, token_map, cuteafd_loader_placement::EngramStagingShape::new(rows, 2, 1)?, cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
        let mut requests = Requests::new_distributed(
            library, pipeline, 2, [4, 4, 4, 8], map, BackboneCache::distributed_device_bytes(map, 2, [4, 4, 4, 8])?)?;
        let lease = requests.admit(0, 2)?;
        let mut batch = requests.prepare(&[RequestTokens { lease, tokens: &[0, 1], image_mask: None, kind: ExpertV2SourceKind::Prefill }])?;
        let mut transport = devices[1].own(|| NativeTp4Wave::unlinked(library, rows_u32))?;

        assert_missing("2-GPU capture_startup_prefill", slot1.capture_startup_prefill(requests.cache(), &[false; 40]));
        assert_missing("2-GPU capture_startup", slot1.capture_startup(requests.cache(), &[false; 40]));
        assert_missing("2-GPU output", slot1.output(&batch).map(drop));
        assert_missing("2-GPU download_logits", runtime.block_on(slot1.download_logits(&batch, &[0])).map(drop));
        assert_missing("2-GPU greedy_output", slot1.greedy_output(&batch).map(drop));
        assert_missing("2-GPU sample_head", runtime.block_on(unsafe { slot1.sample_head(&[], None, 0, false) }));
        assert_missing("2-GPU download_sampled", runtime.block_on(slot1.download_sampled(&dummy_sampled, &[0])).map(drop));
        let shared = RefCell::new(&mut requests);
        assert_missing("2-GPU execute full", runtime.block_on(unsafe {
            slot1.execute(&shared, &mut batch, &mut transport, 0, &[1], None, None, false, Step::Prefill)
        }));
        assert_missing("2-GPU execute greedy", runtime.block_on(unsafe {
            slot1.execute(&shared, &mut batch, &mut transport, 0, &[1], None, None, true, Step::Decode)
        }));
        batch.cancel();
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
            || admission::admit_startup(&library, &catalog, &args, &vec![650 << 20; ranks],
                    admission::prepare_preweight(&library, &catalog, &args)?)))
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
    // The mock library, catalog, and on-disk packages are identical across all 21 (sparks, request) checks;
    // hoist them once so every admission call exercises `admit_startup` without re-reading the snapshot 21 times.
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let root = library.artifact_root().to_owned();
    let card = 101_970_345_984usize;
    fixture.configure_memory(&library, 0, card)?;
    let lib_path = root.join("libcuteafd_native.so");
    let mut catalog = super::open_catalog(&start_args(V41_EXL3_MIN, &snapshot, &lib_path, true)?)?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(
        &mut catalog,
        &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41,
        cuteafd_loader_plan::plan::spec::DraftOwnership::selected("deepseek_v41", "dspark"),
    )?;
    let fp8 = json!({"variants": cuteafd_core::V41_TARGET_CAPACITIES.map(|capacity| json!({"capacity": capacity,
        "input_dim": 6144, "output_dim": 25600, "plan_sms": 0, "label": format!("engram_m{capacity}"), "scratch_bytes": 256}))});
    for (file, value) in [("PROGRAMS.json", programs(&catalog)?.0), ("V41_FP8_AOT.json", fp8)] {
        std::fs::write(root.join(file), serde_json::to_vec(&value)?)?;
    }
    for cards in [1, 2] {
        let package = exl3_package(&root, &catalog, cards)?;
        write_package(&package, [25, 3], 384, 6, if cards == 1 { 2304 } else { 1152 })?;
        write_a8_siblings(&package)?;
        write_package(&exl3_draft_package(&root, &catalog, cards)?, [3, 4], 128, 3, if cards == 1 { 2304 } else { 1152 })?;
    }
    let start = |sparks: u8, request| -> Result<admission::Admitted> {
        let base = start_args(V41_EXL3_MIN, &snapshot, &lib_path, true)?;
        let args = crate::cli::NativeServeArgs {
            peers: (1..=sparks).map(|rank| format!("10.55.0.{rank}:19441").parse().unwrap()).collect(),
            fitq_prefill: request,
            ..base
        };
        cuteafd_core::memory_policy::MemoryPolicy { spark_cap: Some(115 << 30), ..Default::default() }
            .scoped(|| crate::shared::memory::budget::with_resident_weight_limit(
                cuteafd_loader_placement::placement::ResidentWeights(card as u64),
                || admission::admit_startup(&library, &catalog, &args, &[650 << 20],
                    admission::prepare_preweight(&library, &catalog, &args)?),
            ))
    };
    // Explicit dense INT8 stays gated until qualified, even without Sparks.
    let refused = start(0, "core:int8".parse().unwrap()).err().context("unqualified dense INT8 started")?;
    assert!(format!("{refused:#}").contains("needs an int8 dense core"), "{refused:#}");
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
    args.fitq_decode = "rtx:int8".parse().unwrap();
    let int8 = admission::plan_sparks(&args, &catalog, 0, 2752, false, false)?.context("INT8 selection")?;
    let selection = int8.selection_for_test();
    assert_eq!(selection.fitq_programs().unwrap().decode, Policy::Int8);
    assert_eq!(selection.model().unwrap().executions.decode[0].compiled_capacity, 64);
    args.fitq_decode = Default::default();
    // Four Sparks hold compact slices without an int8 kernel.
    args.fitq_prefill = Request::Int8;
    let two = std::mem::replace(&mut args.peers, (1..=4).map(|rank| format!("10.55.0.{rank}:19441").parse().unwrap()).collect());
    let error = format!("{:#}", select(&args).unwrap_err());
    assert!(error.contains("not for 4"), "{error}");
    args.fitq_prefill = Request::Exact;
    args.fitq_decode = "rtx:int8".parse().unwrap();
    assert!(format!("{:#}", select(&args).unwrap_err()).contains("compact TP4"));
    args.fitq_decode = Default::default();
    args.fitq_prefill = Request::Int8;
    args.peers = two;
    // A decode lane wider than the 16-bit programs would run the int8 ones.
    args.decode_rows = "256".parse().map_err(|error| anyhow::anyhow!("{error}"))?;
    let error = format!("{:#}", select(&args).unwrap_err());
    assert!(error.contains("needs DECODE_ROWS of at most 128"), "{error}");
    Ok(())
}

pub(super) fn serve_args(snapshot: &std::path::Path, extra: &[&str]) -> Result<crate::cli::NativeServeArgs> {
    use clap::Parser;
    let base = ["cuteafd", "serve-native", "--snapshot", snapshot.to_str().context("path")?, "--native-lib", "/unused.so",
        "--peers", "10.55.0.1:19441,10.55.0.2:19441", "--prefill-batch-tokens", "2752"];
    let crate::cli::Commands::ServeNative(args) = crate::cli::Cli::try_parse_from(base.iter().chain(extra))?.command else {
        anyhow::bail!("serve-native")
    };
    Ok(args)
}

#[test]
fn open_catalog_requires_v41_fitq2_manifest_with_and_without_dspark() -> Result<()> {
    use cuteafd_loader_placement::plan::testing::v41_exl3_config;

    // Only the official geometry and FITQ declaration are needed. No manifest or weights.
    let snapshot = tempfile::tempdir()?;
    let mut config = v41_exl3_config(V41_EXL3_MIN);
    config["quantization_config"] = json!({
        "quant_method": "fitq", "format_version": 2, "version": "2.0.1",
        "tile_order": "input_major", "manifest": "fitq_manifest.json",
    });
    std::fs::write(snapshot.path().join("config.json"), serde_json::to_vec(&config)?)?;
    for extra in [&["--exl3-decode", "int8"][..], &["--dspark"]] {
        let error = super::open_catalog(&serve_args(snapshot.path(), extra)?).unwrap_err();
        assert_eq!(error.downcast_ref::<std::io::Error>().map(|e| e.kind()), Some(std::io::ErrorKind::NotFound), "{error:#}");
    }
    Ok(())
}

/// A FITQ 2.0 target drafts with the pinned official checkpoint of its hub cache or with the named one, and never with
/// its own BF16 copy.
#[test]
fn fitq2_targets_take_their_drafter_from_the_official_checkpoint() -> Result<()> {
    use cuteafd_core::launch_settings::{V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION};
    use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::drafter, plan::testing::write_v41_snapshot};
    let home = tempfile::tempdir()?;
    let hub = |model: &str, revision: &str| home.path().join(format!("hub/models--{}/snapshots/{revision}", model.replace('/', "--")));
    let package = hub("someone/fitq", "rev");
    write_v41_snapshot(&package);
    let target = || anyhow::Ok(cuteafd_loader_placement::read_official_v41_catalog(&package)?.with_test_fitq2());

    let choose = |explicit| drafter::choose(&package, true, true, drafter::Named { snapshot: explicit, ..Default::default() });
    let missing = format!("{:#}", choose(None).unwrap_err());
    assert!(missing.contains(&format!("nest hf download {V41_FITQ_DSPARK} --revision {V41_FITQ_DSPARK_REVISION}")), "{missing}");
    let (pinned, named) = (hub(V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION), hub("someone/drafter", "other"));
    write_v41_snapshot(&pinned);
    write_v41_snapshot(&named);
    for (explicit, expected) in [(None, &pinned), (Some(named.as_path()), &named)] {
        let mut catalog = target()?;
        super::attach_drafter(&mut catalog, &choose(explicit)?.context("no drafter")?)?;
        assert_eq!(catalog.draft().snapshot(), expected);
        assert!(!catalog.has_tensor_matching(drafter::is_draft_tensor), "the package's own copy is still in the target");
    }
    // An official target has its own drafter, and one that does not draft takes none.
    let path = named.to_str().context("path")?;
    for (extra, reason) in [(&["--dspark", "--drafter-snapshot", path][..], "drafts with its own dSpark"),
        (&["--drafter-snapshot", path], "does not draft")] {
        let error = super::open_catalog(&serve_args(&pinned, extra)?).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
    assert!(super::open_catalog(&serve_args(&pinned, &["--dspark"])?)?.external_drafter().is_none());
    Ok(())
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
        first.routed_experts().geometry()?, crate::shared::spark_topology::world(2)?);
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

/// Use the normal package generator for prefill and TP2 RTX. With a local export,
/// exercise the actual RTX and SM121 decode manifests in the same startup checks.
fn write_mul1_package(root: &std::path::Path, width: u32, spark: bool, exported: Option<&std::path::PathBuf>) -> Result<()> {
    write_package(root, [25, 3], 384, 6, width)?;
    for cap in [1, 16, 64, 256] {
        let name = if cap == 256 { "m256".to_owned() } else { format!("m{cap}-a8-decode") };
        let dir = root.join(&name);
        std::fs::create_dir_all(&dir)?;
        let dest = dir.join("v41_exl3.json");
        if cap != 256 {
            if let Some(source) = exported {
                std::fs::copy(source.join(name).join("v41_exl3.json"), dest)?;
                continue;
            }
        }
        let template = if cap == 64 { 80 } else { cap };
        let mut m: Value = serde_json::from_slice(&std::fs::read(root.join(format!("m{template}/v41_exl3.json")))?)?;
        if cap != 256 {
            m.as_object_mut().unwrap().remove("route_block");
            m["capacity"] = cap.into();
            m["bits"] = json!([2, 25, 3, 4, 5, 6]);
            m["native_info_version"] = 4.into();
            m["activations"] = "a8".into();
            m["a8_decode"] = true.into();
            m["exl3_slots"] = json!({"abi_version": 1, "slot_count": 4, "slot_class": "mul1",
                "menu": [2, 25, 3, 4, 5, 6], "tile_order": "input_major", "path": "a8_decode"});
        }
        if spark {
            m["compute"] = json!([12, 1]);
            m["sms"] = 48.into();
            m["output_dtype"] = "bf16".into();
        }
        std::fs::write(dest, serde_json::to_vec(&m)?)?;
    }
    Ok(())
}

#[test]
fn v41_mul1_decode_startup_owners_match_placement() -> Result<()> {
    use crate::shared::experts::exl3::{execution::{Exl3Exports, Exl3Epilogue, Exl3InputFormat}, worker::Exl3Worker};
    use cuteafd_loader_plan::plan::{PlanInput, decode_rows::DecodeRowsSetting, layout};
    use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
    let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
    let root = library.artifact_root();
    for (file, value) in [("PROGRAMS.json", json!({"programs": []})), ("V41_FP8_AOT.json", json!({}))] {
        std::fs::write(root.join(file), serde_json::to_vec(&value)?)?;
    }
    let home = tempfile::tempdir()?;
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MIN);
    let mut args = start_args(V41_EXL3_MIN, &snapshot, &root.join("libcuteafd_native.so"), false)?;
    let catalog = super::open_catalog(&args)?;
    assert_eq!(args.rtx_expert_layers, admission::LocalLayers::Count(0));
    for (request, rows, message) in [("core:int8", 64, "requires MUL1 routed experts"), ("rtx:int8", 128, "stop at 64")] {
        args.fitq_decode = request.parse().unwrap();
        args.decode_rows = DecodeRowsSetting::explicit(rows);
        let err = admission::prepare_preweight(&library, &catalog, &args).err().context("accepted invalid decode")?;
        assert!(format!("{err:#}").contains(message), "{err:#}");
    }
    let layouts = std::env::var_os("MUL1_DECODE_LAYOUTS").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default();
    let one = exl3_package(root, &catalog, 1)?;
    let two = exl3_package(root, &catalog, 2)?;
    write_mul1_package(&one, 2304, false, layouts.first())?;
    write_mul1_package(&two, 1152, false, None)?;
    args.fitq_decode = "rtx:int8".parse().unwrap();
    args.decode_lanes = Some(2);
    args.rtx_expert_layers = admission::LocalLayers::Count(1);
    args.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
    let unit = 2048;
    for rows in [17, 64] {
        args.decode_rows = DecodeRowsSetting::explicit(rows);
        let _server = server_rows_for_test(rows);
        let programs = crate::families::deepseek_v41::v41_experts::routed_programs(&args, &catalog)?;
        assert_eq!(super::decode_expert_capacity(rows, programs.decode)?, rows);
        let lanes = args.resolved_decode_lanes();
        let live = cuteafd_core::coordinator_programs::v41_aot_rows(unit).context("unit")?;
        let local = admission::local_workspace(&library, &catalog, &args, live)?;
        let arena = |count, step| tp2_ffn::Storage::exl3_storage_bytes(&library, &catalog, &two, count, count, step, programs);
        let tp2 = arena(unit, Step::Prefill)? + usize::from(lanes) * arena(rows, Step::Decode)?;
        for (ranks, bytes) in [(1, local), (2, tp2 as u64)] {
            admission::verify_expert_charges(&catalog, &args.native_lib, 188, ranks, unit, 1, u64::from(unit), rows,
                lanes, args.fitq_prefill, cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::FitqDecode::routed_only(args.fitq_decode.opt_in()), bytes)?;
        }
    }
    let input = PlanInput::open_with_families(&snapshot, cuteafd_loader_deepseek::FAMILIES)?;
    let options = layout::LayoutOptions { workspace_manifest: Some(root.join("PROGRAMS.json")), decode_rows: 64,
        decode_lanes: 2, prefill_unit_rows: Some(256), prefill_waves: 1, fitq_decode: args.fitq_decode,
        fitq_prefill: args.fitq_prefill, ..Default::default() };
    let executions = layout::spark_executions(&input, "deepseek_v41", &options, 2)?;
    assert_eq!(executions.decode[0].compiled_capacity, 64);
    let served = admission::plan_sparks(&args, &catalog, 1, 256, false, false)?.context("Spark admission")?;
    let selection = served.selection_for_test();
    assert_eq!(selection.model().context("worker model")?.executions, executions);
    assert!(selection.fitq_programs().context("routed programs")?.decode.routed());
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        rtx_layers: vec![], spark_layers: vec![0], spark_ranks: 2, prefill_lanes: 1 };
    let exports = Exl3Exports { int8_decode: true, ..Default::default() };
    for rank in 0..2 {
        let spark = one.parent().unwrap().join(format!("tp2-rank{rank}"));
        let price = || -> Result<u64> {
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: 121 << 30,
                worker_budget_bytes: 108 << 30, items: vec![], kv_tokens: 0 };
            layout::spark_slots::charge_installed_executions(&mut device, &input, &working, "deepseek_v41", &executions, &options)?;
            Ok(device.items.iter().find(|item| item.group == "execution owners").context("execution owners")?.bytes)
        };
        assert!(price().is_err(), "cannot fall back to A16 census");
        write_mul1_package(&spark, 1152, true, layouts.get(rank + 1))?;
        let runtime = executions.owners().map(|ext| Exl3Worker::plan_for_extent(&spark, ext.capacity, exports,
            Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32, Some(ext))).collect::<Result<Vec<_>>>()?;
        assert_eq!(price()?, runtime.iter().sum::<usize>() as u64);
        std::fs::remove_file(spark.join("m64-a8-decode/v41_exl3.json"))?;
        assert!(price().is_err(), "must validate installed decode exports");
    }
    Ok(())
}

#[test]
fn native_exl3_startup_warns_only_for_selected_slot_programs() -> Result<()> {
    use cuteafd_loader_placement::plan::testing::{V41_EXL3_NATIVE, V41_EXL3_NATIVE_DRAFT};
    use std::sync::{Arc, Mutex};
    use tracing_subscriber::prelude::*;

    #[derive(Clone, Default)]
    struct Warnings(Arc<Mutex<Vec<String>>>);
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
        fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
            if event.metadata().target() != cuteafd_core::unqualified_work::UNQUALIFIED_WORK_TARGET { return; }
            event.record(&mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                if field.name() != "message" { return; }
                let message = format!("{value:?}");
                if message.contains("area=native_exl3_a16") {
                    self.0.lock().unwrap().push(message);
                }
            });
        }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    for gpu in 0..2 { fixture.configure_memory(&library, gpu, 101_970_345_984)?; }
    let lib = library.artifact_root().join("libcuteafd_native.so");
    for (quant, dspark, role) in [(V41_EXL3_NATIVE, false, Some("target")),
        (V41_EXL3_NATIVE_DRAFT, true, Some("draft")), (V41_EXL3_NATIVE_DRAFT, false, None),
        (V41_EXL3_MIN, true, None)] {
        let home = tempfile::tempdir()?;
        let catalog = catalog(home.path(), quant, dspark)?;
        let args = start_args(V41_EXL3_MAX, catalog.snapshot(), &lib, dspark)?;
        let warnings = Warnings::default();
        let subscriber = tracing_subscriber::registry().with(warnings.clone());
        cuteafd_core::test_tracing::with_default(subscriber, || admission::prepare_preweight(&library, &catalog, &args))?;
        let observed = warnings.0.lock().unwrap();
        assert_eq!(observed.len(), usize::from(role.is_some()), "{} dspark={dspark}: {observed:?}", quant.name);
        if let Some(role) = role {
            assert!(observed[0].starts_with(&format!(
                "[UNQUALIFIED_WORK] area=native_exl3_a16 family=deepseek_v41 cell={role}/exl3-k22p53456-mul1:"
            )), "{observed:?}");
        }
    }
    Ok(())
}

#[test]
fn native_exl3_a16_startup_owners_match_placement() -> Result<()> {
    use crate::shared::experts::exl3::{execution::{Exl3Exports, Exl3Epilogue, Exl3InputFormat, Exl3Prefill}, worker::Exl3Worker};
    use cuteafd_loader_plan::plan::{PlanInput, decode_rows::DecodeRowsSetting, layout};
    use cuteafd_loader_placement::plan::{fitq_prefill::{Policy, Request}, testing::{install_v41_native_slots, V41_EXL3_NATIVE}};
    use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
    let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
    let root = library.artifact_root();
    let home = tempfile::tempdir()?;
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_NATIVE);
    let mut args = start_args(V41_EXL3_NATIVE, &snapshot, &root.join("libcuteafd_native.so"), false)?;
    let catalog = super::open_catalog(&args)?;
    for (file, value) in [("PROGRAMS.json", json!({"programs": []})), ("V41_FP8_AOT.json", json!({}))] {
        std::fs::write(root.join(file), serde_json::to_vec(&value)?)?;
    }
    let one = exl3_package(root, &catalog, 1)?;
    let two = exl3_package(root, &catalog, 2)?;
    assert!(one.ends_with("exl3/exl3-v41-k22p53456-mul1/rtx-tp1"));
    for (dir, width) in [(&one, 2304), (&two, 1152)] {
        write_package(dir, [25, 3], 384, 6, width)?;
        install_v41_native_slots(dir, false);
    }
    for (reserve, unit, slots, decode, lanes) in SHAPES {
        let _server = server_rows_for_test(decode);
        let prefill = Exl3Prefill::from(Policy::Exact);
        let live = cuteafd_core::coordinator_programs::v41_aot_rows(unit).context("unit")?;
        let slot = LocalExpertWave::exl3_device_bytes(&one, live, prefill)?;
        let lane = LocalExpertWave::exl3_device_bytes(&one, super::decode_expert_capacity(decode, Policy::Exact)?, prefill)?;
        let arena = |rows, unit, step| tp2_ffn::Storage::exl3_storage_bytes(&library, &catalog, &two, rows, unit, step, Policy::Exact);
        let tp2 = arena(reserve, unit, Step::Prefill)? + usize::from(lanes) * arena(decode, decode, Step::Decode)?;
        for request in [Request::Auto, Request::Exact] {
            for (ranks, exact) in [(1, slot * slots + lane * usize::from(lanes)), (2, tp2)] {
                admission::verify_expert_charges(&catalog, &args.native_lib, 188, ranks, unit, slots, u64::from(reserve),
                    decode, lanes, request, Default::default(), exact as u64)?;
            }
        }
    }

    // No worker packages exist yet. Attached peers are idle for a local backbone.
    assert_eq!(args.peers.len(), 2);
    assert!(admission::plan_sparks(&args, &catalog, 40, 2048, false, false)?.is_none());

    // Compare all remote owners, including both decode lanes, on both ranks.
    args.decode_rows = DecodeRowsSetting::explicit(64);
    args.decode_lanes = Some(2);
    let input = PlanInput::open_with_families(&snapshot, cuteafd_loader_deepseek::FAMILIES)?;
    let options = layout::LayoutOptions { workspace_manifest: Some(root.join("PROGRAMS.json")), decode_rows: 64,
        decode_lanes: 2, prefill_unit_rows: Some(2048), prefill_waves: 1, ..Default::default() };
    let executions = layout::spark_executions(&input, "deepseek_v41", &options, 2)?;
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        rtx_layers: vec![], spark_layers: (0..40).collect(), spark_ranks: 2, prefill_lanes: 1 };
    for rank in 0..2 {
        let spark = one.parent().unwrap().join(format!("tp2-rank{rank}"));
        let price = || -> Result<u64> {
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: 121 << 30,
                worker_budget_bytes: 108 << 30, items: vec![], kv_tokens: 0 };
            layout::spark_slots::charge_installed_executions(&mut device, &input, &working, "deepseek_v41", &executions, &options)?;
            Ok(device.items.iter().find(|item| item.group == "execution owners").context("execution owners")?.bytes)
        };
        let missing = price().unwrap_err();
        assert!(format!("{missing:#}").contains("require installed"), "{missing:#}");
        write_package(&spark, [25, 3], 384, 6, 1152)?;
        assert!(price().is_err(), "paired rank cannot implement a native menu");
        install_v41_native_slots(&spark, true);
        let path = spark.join("m2048/v41_exl3.json");
        let valid = std::fs::read(&path)?;
        for (field, bad) in [("capacity", json!(1024)), ("intermediate", json!(2304)), ("compute", json!([12, 0]))] {
            let mut invalid: Value = serde_json::from_slice(&valid)?;
            invalid[field] = bad;
            std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
            assert!(price().is_err(), "accepted invalid {field}");
        }
        std::fs::write(&path, valid)?;
        let runtime = executions.owners().map(|ext| Exl3Worker::plan_for_extent(&spark, ext.capacity, Exl3Exports::default(),
            Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32, Some(ext))).collect::<Result<Vec<_>>>()?;
        assert_eq!(price()?, runtime.iter().sum::<usize>() as u64);
    }
    let served = admission::plan_sparks(&args, &catalog, 0, 2048, false, false)?.context("Spark admission")?;
    assert_eq!(served.selection_for_test().model().context("worker model")?.executions, executions);
    Ok(())
}
