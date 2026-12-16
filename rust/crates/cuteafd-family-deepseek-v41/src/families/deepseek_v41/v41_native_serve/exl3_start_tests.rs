//! The exact plan == runtime comparisons that can stop an EXL3 start, for both published quants:
//! what the planner charges against the sizes the runtime's own owners state.
use super::admission;
use crate::families::deepseek_v41::{
    v41_attention_output::AttentionOutputWeights, v41_attention_query::AttentionQueryWeights,
    v41_backbone_router::BackboneRouterStorage, v41_backbone_shared::{tp2, BackboneSharedWeights},
    v41_compressor::{CompressorStorage, CompressorWave}, v41_experts::{exl3_draft_package, exl3_package, exl3_tests::write_package,
        local::LocalExpertWave, tp2_ffn},
    v41_index_query::IndexQueryWeights, v41_index_selection::IndexSelectionWave, v41_sparse_attention::SparseAttentionStorage,
    v41_target_head::{distributed_target::DistributedTargetHead, TargetHeadWave}, v41_window::WindowWeights,
};
use crate::shared::memory::device::Device;
use anyhow::{Context, Result};
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, NativeLibrary};
use cuteafd_loader_deepseek::{placement::families::deepseek_v41::{owners::NativePrograms, resident::Fp8Head},
    serving_capacity::v41_workspace};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::exl3::core_layout, formats::trellis_core::{CoreSplit,
    ProjectionScratchLayout}, placement::Demand, plan::testing::{write_v41_exl3_hub, V41Exl3Quant, V41_EXL3_MAX, V41_EXL3_MIN},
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
    for module in catalog.exl3_core().values().filter(|module| module.stem.starts_with("layers.2.")) {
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
    Ok((json!({"families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies}}, "programs": entries}), entries))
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
                let arena = |rows, unit| tp2_ffn::Storage::exl3_storage_bytes(&library, &catalog, &two, rows, unit);
                verify(2, arena(reserve, unit)? + usize::from(lanes) * arena(decode, decode)?);
            }
        }
    }
    report.check();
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
        Ok(2 * v41_workspace::hc(rows as usize)?.bytes() + self.query(unit, decode)? + self.output.storage_bytes(rows, unit)?
            + SparseAttentionStorage::<'_, 64>::storage_bytes(unit as usize)? + BackboneRouterStorage::storage_bytes(rows, unit)?
            + if ranks == 1 { self.shared.storage_bytes(rows, unit)? } else { 0 })
    }
}

#[test]
fn exl3_target_owners_pass_the_start_check() -> Result<()> {
    let mut report = Report(Vec::new());
    for quant in [V41_EXL3_MIN, V41_EXL3_MAX] {
        for dspark in [false, true] {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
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
            let head = |rank, ranks, rows: usize| ProjectionScratchLayout::for_weight(
                &core_layout(&catalog.exl3_core()["head"], rank, ranks)?, rows)?.packed_bytes();
            let placement = crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder();
            for ranks in [1usize, 2] {
                for (reserve, unit, slots, decode, lanes) in SHAPES {
                    let case = format!("{} drafter {dspark} {ranks} RTX reserve {reserve} unit {unit} decode {decode}", quant.name);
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
                        lane("backbone", owners.lane(decode, decode, ranks, true)?);
                        lane("cache producers", owners.window.storage_bytes(decode as usize, decode, windows(rank), true)?
                            + sources(rank).into_iter().map(|layer| CompressorWave::device_bytes(layer, decode as usize).unwrap()).sum::<usize>());
                        let follower = |rows: usize, unit| if rank + 1 == ranks { IndexSelectionWave::follower_storage_bytes(rows, unit) } else { Ok(0) };
                        lane("index", owners.index.wave_bytes(decode)? + IndexSelectionWave::storage_bytes(decode as usize, decode as usize)?
                            + follower(decode as usize, decode as usize)?);
                        lane("target head", heads(decode as usize)?[rank]);

                        let mut slot = |name: &str, runtime| report.equal(format!("{case} GPU{rank} prefill {name}"), runtime,
                            group(&slots_plan, rank, &format!("prefill slots {name}")));
                        slot("lane", owners.lane(reserve, unit, ranks, false)?);
                        slot("cache producers", owners.window.storage_bytes(reserve as usize, unit, windows(rank), false)?
                            + CompressorStorage::device_bytes(&sources(rank), reserve as usize, unit as usize)?);
                        slot("index", owners.index.wave_bytes(unit)? + IndexSelectionWave::storage_bytes(reserve as usize, unit as usize)?
                            + follower(reserve as usize, unit as usize)?);
                        slot("target heads", slots * heads(cuteafd_core::V41_VERIFY_ROWS)?[rank]);
                    }
                    // The shared halves are priced from headers before they are loaded.
                    report.equal(format!("{case} shared halves"), tp2::Storage::storage_bytes_for(&owners.half, reserve, unit)?,
                        tp2_ffn::Storage::shared_storage_bytes(&library, &catalog, reserve, unit)? as u64);
                }
            }
        }
    }
    report.check();
    Ok(())
}
