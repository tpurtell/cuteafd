//! The exact plan == runtime comparisons that can stop an EXL3 start, for both published quants:
//! what the planner charges against the sizes the runtime's own owners state.
use super::admission;
use crate::families::deepseek_v41::{
    v41_attention_output::AttentionOutputWeights, v41_attention_query::AttentionQueryWeights,
    v41_backbone_router::BackboneRouterStorage, v41_backbone_shared::{tp2, BackboneSharedStorage, BackboneSharedWeights},
    v41_core_matrix::{tests::entries as core_entries, CoreScratch}, v41_compressor::{CompressorStorage, CompressorWave}, v41_experts::{exl3_draft_package, exl3_package, exl3_tests::write_package,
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
use std::collections::{BTreeMap, BTreeSet};

/// Prefill reserve, unit, slots, decode rows and lanes. Serving sets the process-wide decode width that
/// sparse attention batches by; a test process keeps its default of 64 rows.
const SHAPES: [(u32, u32, usize, u32, u8); 3] = [(4096, 4096, 1, 64, 1), (8192, 2752, 2, 64, 2), (8192, 4096, 4, 64, 2)];

/// The catalog a start opens: without `--dspark` the drafter's modules are dropped.
fn catalog(home: &std::path::Path, quant: V41Exl3Quant, dspark: bool) -> Result<OfficialV41Catalog> {
    let mut catalog = read_official_v41_catalog(&write_v41_exl3_hub(home, quant))?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog,
        &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, cuteafd_loader_plan::plan::spec::DraftOwnership::selected(
            "deepseek_v41", if dspark { "dspark" } else { "off" }))?;
    Ok(catalog)
}

/// Header-only fixtures hold zeros; the dense loader also reads each module's codebook marker.
fn write_markers(catalog: &OfficialV41Catalog) -> Result<()> {
    use std::{fs::OpenOptions, os::unix::fs::FileExt};
    for module in catalog.exl3_core().values().filter(|module| ["layers.2.", "layers.0.ffn.shared_experts."].iter()
        .any(|prefix| module.stem.starts_with(prefix))) {
        let tensor = catalog.tensor(&format!("{}.{}", module.stem, module.codebook.marker()))?;
        OpenOptions::new().write(true).open(catalog.snapshot().join(&tensor.shard))?
            .write_all_at(&module.codebook.marker_value(module.bits).to_le_bytes(), tensor.metadata.byte_offset)?;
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
            if dtype == "bf16" {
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
    let own = core_entries(&matrices.into_iter().collect::<Vec<_>>(), Rows { decode: 256, prefill: 4096 }, 188);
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
            assert_eq!(dspark, exl3_draft_package(root, &catalog, 1).is_ok());
            for (reserve, unit, slots, decode, lanes) in SHAPES {
                let mut verify = |ranks, exact: usize| if let Err(error) = admission::verify_expert_charges(&catalog,
                    &root.join("libcuteafd_native.so"), 188, ranks, unit, slots, u64::from(reserve), decode, lanes, exact as u64) {
                    report.0.push(format!("{} drafter {dspark} {ranks} RTX reserve {reserve} unit {unit}: {error:#}", quant.name));
                };
                let slot = LocalExpertWave::exl3_device_bytes(&one, cuteafd_core::coordinator_programs::v41_aot_rows(unit).context("unit")?)?;
                let lane = LocalExpertWave::exl3_device_bytes(&one, super::decode_expert_capacity(decode)?)?;
                verify(1, slot * slots + lane * usize::from(lanes));
                let arena = |rows, unit, decode| tp2_ffn::Storage::exl3_storage_bytes(&library, &catalog, &two, rows, unit, decode);
                verify(2, arena(reserve, unit, false)? + usize::from(lanes) * arena(decode, decode, true)?);
            }
        }
    }
    report.check();
    // Admission lists the same allocations through it, so a recipe file it cannot read stops the start.
    std::fs::remove_file(root.join("V41_FP8_AOT.json"))?;
    let home = tempfile::tempdir()?;
    let catalog = catalog(home.path(), V41_EXL3_MAX, false)?;
    let (reserve, unit, slots, decode, lanes) = SHAPES[0];
    let error = admission::verify_expert_charges(&catalog, &root.join("libcuteafd_native.so"), 188, 2, unit, slots,
        u64::from(reserve), decode, lanes, 0).unwrap_err();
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
    fn query(&self, rows: u32, decode: bool) -> Result<usize> {
        Ok(if decode { self.query.wave_bytes(rows)? } else { self.query.storage_bytes(rows)? } - rows as usize * 65536)
    }
    fn lane(&self, rows: u32, unit: u32, ranks: usize, decode: bool) -> Result<usize> {
        Ok(2 * v41_workspace::hc(rows as usize)?.bytes() + self.query(unit, decode)? + self.output.storage_bytes(rows, unit, decode)?
            + SparseAttentionStorage::<'_, 64>::storage_bytes(unit as usize)? + BackboneRouterStorage::storage_bytes(rows, unit)?
            + if ranks == 1 { self.shared.storage_bytes(rows, unit, decode)? } else { 0 })
    }
}

/// `build`'s device bytes on `gpus`, freed again.
fn allocated<T>(gpus: &[i32], build: impl FnOnce() -> Result<T>) -> Result<Vec<usize>> {
    use cuteafd_ffi::memory_ledger::{owner, snapshot, Space};
    const LABEL: &str = "exl3-start-test";
    let live = || gpus.iter().map(|&gpu| snapshot().by_owner(Space::Device, gpu).get(LABEL).copied().unwrap_or(0)).collect::<Vec<_>>();
    let before = live();
    let value = { let _owner = owner(LABEL); build()? };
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

impl<'a> Owners<'a> {
    /// Steps of the owners the mock library can run. Their EXL3 matrices share a scratch, so a matrix that moves to a stream of
    /// its own is refused here ([`CoreScratch::begin`]). And each kind of step keeps to its programs: decode to those whose
    /// rows do not depend on each other, in pieces of at most 128 rows, and prefill to V4.1's own.
    fn check_steps(&self, fixture: &Fixture, library: &NativeLibrary, entries: &[serde_json::Value]) -> Result<()> {
        for decode in [true, false] {
            let capacity = if decode { 256 } else { 2048 };
            let mut output = self.output.on_storage(self.output.storage(capacity, capacity, decode)?)?;
            let mut query = if decode { self.query.wave(capacity, 1 << 34)? } else { self.query.on_storage(self.query.storage(capacity, &[0])?)? };
            let mut shared = self.shared.on_storage(BackboneSharedStorage::new_for(&self.shared, capacity, capacity, decode)?)?;
            for rows in [1, 64, 128, 129, capacity] {
                fixture.record_program_launches(library)?;
                // SAFETY: the mock library launches nothing.
                unsafe {
                    output.execute(rows).with_context(|| format!("output at {rows} rows"))?;
                    query.execute(rows).with_context(|| format!("query at {rows} rows"))?;
                    shared.execute(rows).with_context(|| format!("shared FFN at {rows} rows"))?;
                }
                let mut kinds = BTreeSet::new();
                for launch in fixture.program_launches(library)? {
                    let name = entries[launch.index as usize]["name"].as_str().unwrap().strip_prefix(cuteafd_ffi::v41_core::PREFIX).unwrap();
                    let decodes = name.starts_with("v41_wo_a_decode_");
                    anyhow::ensure!(!decodes || launch.scalars[0] <= 128, "{name} launched on {} rows", launch.scalars[0]);
                    if !decodes { kinds.insert(name.starts_with("v41_")); }
                }
                anyhow::ensure!(kinds == BTreeSet::from([!decode]), "{rows} rows, decode {decode}: V4.1's prefill programs ran: {kinds:?}");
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
            for (rows, unit, decode) in [(rows, unit, false), (decode, decode, true)] {
                let mut check = |name: &str, stated: usize, real: Vec<usize>| for real in real {
                    report.equal(format!("{name} at {rows} rows in units of {unit}: allocated against stated"), real, stated as u64);
                };
                check("query", if decode { query.wave_bytes(unit)? } else { query.storage_bytes(unit)? },
                    if decode { allocated(&[0], || query.wave(unit, 1 << 34))? } else { allocated(&[0], || query.storage(unit, &[0]))? });
                check("output", output.storage_bytes(rows, unit, decode)?, allocated(&[0], || output.storage(rows, unit, decode))?);
                check("shared FFN", shared.storage_bytes(rows, unit, decode)?,
                    allocated(&[0], || BackboneSharedStorage::new_for(&shared, rows, unit, decode))?);
                check("index query", index.storage_bytes(unit, decode)?, allocated(&[0], || index.storage(rows, unit, &[0], decode))?);
                check("window", window.storage_bytes(rows as usize, unit, 1, decode)?,
                    allocated(&[0], || window.build_storage(rows as usize, unit as usize, &[0], decode))?);
                check("shared halves", tp2::Storage::storage_bytes_for(&halves[0][0], rows, unit, decode)?,
                    allocated(&[0, 1], || tp2::Storage::new(halves.clone(), rows, unit, decode))?);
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
            let plan = NativePrograms::new(&fp8, 188)?.with_core(catalog.exl3_core(), dspark)?;
            let head = |rank, ranks, rows: usize, decode| CoreScratch::device_bytes(&library,
                &[Matrix::of(&core_layout(&catalog.exl3_core()["head"], rank, ranks)?)?], Rows::of(rows, decode));
            let placement = crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder();
            for ranks in [1usize, 2] {
                for (reserve, unit, slots, decode, lanes) in SHAPES {
                    let case = format!("{} drafter {dspark} {ranks} RTX reserve {reserve} unit {unit} decode {decode}", quant.name);
                    let heads = |rows: usize, decode| -> Result<Vec<usize>> { Ok(if ranks == 1 {
                        vec![TargetHeadWave::device_bytes(rows)? + head(0, 1, rows, decode)?]
                    } else {
                        let [left, right] = DistributedTargetHead::device_bytes(rows, 64640)?;
                        vec![left + head(0, 2, rows, decode)?, right + head(1, 2, rows, decode)?]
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
                        lane("backbone", owners.lane(decode, decode, ranks, true)?);
                        lane("cache producers", owners.window.storage_bytes(decode as usize, decode, windows(rank), true)?
                            + sources(rank).into_iter().map(|layer| CompressorWave::device_bytes(layer, decode as usize).unwrap()).sum::<usize>());
                        let follower = |rows: usize, unit| if rank + 1 == ranks { IndexSelectionWave::follower_storage_bytes(rows, unit) } else { Ok(0) };
                        lane("index", owners.index.wave_bytes(decode)? + IndexSelectionWave::storage_bytes(decode as usize, decode as usize)?
                            + follower(decode as usize, decode as usize)?);
                        lane("target head", heads(decode as usize, true)?[rank]);

                        let mut slot = |name: &str, runtime| report.equal(format!("{case} GPU{rank} prefill {name}"), runtime,
                            group(&slots_plan, rank, &format!("prefill slots {name}")));
                        slot("lane", owners.lane(reserve, unit, ranks, false)?);
                        slot("cache producers", owners.window.storage_bytes(reserve as usize, unit, windows(rank), false)?
                            + CompressorStorage::device_bytes(&sources(rank), reserve as usize, unit as usize)?);
                        slot("index", owners.index.storage_bytes(unit, false)? + IndexSelectionWave::storage_bytes(reserve as usize, unit as usize)?
                            + follower(reserve as usize, unit as usize)?);
                        slot("target heads", slots * heads(cuteafd_core::V41_VERIFY_ROWS, false)?[rank]);
                    }
                    // The shared halves are priced from headers before they are loaded.
                    report.equal(format!("{case} shared halves"), tp2::Storage::storage_bytes_for(&owners.half, reserve, unit, false)?,
                        tp2_ffn::Storage::shared_storage_bytes(&library, &catalog, reserve, unit, false)? as u64);
                }
            }
            if dspark {
                fixture.extent_only(&library)?;
                library.cuda_set_device(0)?;
                // The plan rounds each allocation by itself, so its list must hold as many as the owners make.
                for (reserve, unit, slots, decode, _) in SHAPES {
                    let plan = plan.prefill_slots(reserve.into(), unit.into(), decode.into(), 1, slots, 16, Fp8Head::Exl3, false)?;
                    let requests = &plan.iter().find(|demand| demand.group == "prefill slots lane").context("lane")?.requests;
                    let (count, bytes) = requested("exl3-start-test-lane", || Ok((
                        [(); 2].map(|()| crate::families::deepseek_v41::v41_hc::HcStorage::new(&library, reserve as usize)),
                        owners.query.storage(unit, &[0])?, owners.output.storage(reserve, unit, false)?,
                        BackboneSharedStorage::new_for(&owners.shared, reserve, unit, false)?, BackboneRouterStorage::new(&library, reserve, unit)?)))?;
                    // The fixture has no sparse attention. Test builds keep one extra BF16 query-B plane per row.
                    let sparse = sparse64(unit.into(), decode.into());
                    let case = format!("{} lane at {reserve} rows in units of {unit}", quant.name);
                    report.equal(format!("{case}: allocations"), count - 1, (requests.len() - sparse.len()) as u64);
                    report.equal(format!("{case}: bytes"), bytes as usize - unit as usize * 65536, requests.iter().sum::<u64>() - sparse.iter().sum::<u64>());
                }
                fixture.accept_program_launches(&library)?;
                owners.check_steps(&fixture, &library, &entries)?;
                owners.check_allocations(&library, &catalog, &dense, &mut report)?;
            }
        }
    }
    report.check();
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
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let root = library.artifact_root().to_owned();
    let args = start_args(quant, snapshot, &root.join("libcuteafd_native.so"), dspark)?;
    let args = match pool {
        Some(tokens) => crate::cli::NativeServeArgs { pool_tokens: Some(tokens as u64), max_context_tokens: 32768, ..args },
        None => args,
    };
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
        write_package(&exl3_package(&root, &catalog, cards)?, [25, 3], 384, 6, if cards == 1 { 2304 } else { 1152 })?;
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
