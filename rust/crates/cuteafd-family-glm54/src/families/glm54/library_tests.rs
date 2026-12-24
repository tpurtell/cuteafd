//! The launch list against a built kernel library. Needs no GPU: nothing is loaded onto a card or launched.
use super::{
    memory::row_bytes,
    programs::{name, scalars, Rank, Route},
    schedule::{Buf, Matrix, Op, Phase, Schedule, Shape, Table, Weight},
    weights::{matrix_shape, region},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout as Kv, KV_BMS_MLA_CHANNELS};
use cuteafd_ffi::{LIVE_ROWS_POINTER, draft_projection::validate_package_geometry, programs::Scalar, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::{programs::{StepPrograms, LIVE}, window::PAGE_ROWS, testing, CacheLayout, Catalog, DenseCore, DensePrecision, GlmLoopConfig,
    LayerPlan, StepShape};
use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, fitq_prefill::Policy};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// The row operand's bytes per row, or all bytes of one without rows; None if a table's shape decides.
fn extent(pointer: &Value) -> Result<(bool, Option<usize>)> {
    let text = |field: &str| pointer[field].as_str().with_context(|| format!("{pointer} has no {field}"));
    let width = match text("dtype")? {
        "int64" => 8,
        "int32" | "uint32" | "float32" => 4,
        "bfloat16" => 2,
        "uint8" | "float8_e4m3fn" => 1,
        other => anyhow::bail!("unknown type {other}"),
    };
    let shape = text("shape")?;
    let Some(dims) = shape.strip_prefix('[').and_then(|rest| rest.split(']').next()) else { return Ok((false, None)) };
    // Two GPUs write their heads into one row: only the distance of its rows, in values, says how long it is.
    if let Some(apart) = shape.split_once("(rows ").and_then(|(_, rest)| rest.strip_suffix(" apart)")) { return Ok((true, Some(apart.parse::<usize>()? * width))); }
    let dims = dims.split(',').collect::<Vec<_>>();
    let counted = dims[0].parse::<usize>().is_err();
    let sizes = dims[usize::from(counted)..].iter().map(|dim| dim.trim().parse::<usize>().ok()).collect::<Option<Vec<_>>>();
    Ok((counted, sizes.map(|sizes| sizes.iter().product::<usize>() * width)))
}

/// What the engine has for an operand, and whether it may be larger because several launches share the place.
fn provided(cfg: &GlmLoopConfig, shapes: &BTreeMap<String, usize>, layout: &CacheLayout, buf: Buf, gpus: usize) -> Option<(usize, bool)> {
    let shared = matches!(buf, Buf::Stage | Buf::Gate | Buf::Up | Buf::Activated);
    Some((match buf {
        // One request's open page of a bank, one row, one number.
        Buf::OpenRows(_) => PAGE_ROWS * KV_BMS_MLA_CHANNELS * 2,
        Buf::LaunchRows => KV_BMS_MLA_CHANNELS * 2,
        Buf::OpenSlots => 4,
        Buf::Records(_) | Buf::StagedRecords => layout.page_bytes,
        Buf::IndexKeys(_) | Buf::StagedKeys => layout.index_page_bytes,
        Buf::CosSin => cfg.qk_rope_head_dim * 4,
        Buf::Axes => cfg.qk_rope_head_dim / 2 * 4,
        Buf::Weight(Weight::KeyUp(_)) => cfg.heads / gpus * cfg.qk_nope_head_dim * cfg.kv_lora_rank * 2,
        Buf::Weight(Weight::ValueUp(_)) => cfg.heads / gpus * cfg.v_head_dim * cfg.kv_lora_rank * 2,
        Buf::Weight(weight) => shapes[&region(cfg, weight)] * 2,
        Buf::PageTable | Buf::WindowTable | Buf::Scratch | Buf::TopkScratch | Buf::WireScales => return None,
        _ => row_bytes(cfg, buf, gpus).expect("a row plane"),
    }, shared))
}

/// Every way in which `manifest` differs from the launches of one route on one GPU.
fn differences(cfg: &GlmLoopConfig, manifest: &Value, route: Route, rank: Rank, rows: usize) -> Result<Vec<String>> {
    let programs = manifest["programs"].as_array().context("no programs")?.iter()
        .map(|entry| (entry["name"].as_str().unwrap_or_default(), entry)).collect::<BTreeMap<_, _>>();
    let shapes = testing::shapes(cfg).into_iter().map(|(name, shape)| (name, shape.iter().product())).collect::<BTreeMap<_, usize>>();
    let layout = CacheLayout::new(cfg, rank.gpus, 64, 1, rows)?;
    let plan = LayerPlan::new(cfg);
    let phase = if route == Route::Prefill { Phase::Prefill } else { Phase::Decode };
    let schedule = if rank.gpus == 1 { Schedule::new(cfg, &plan, &[]) } else { Schedule::pair(cfg, &plan, &[], phase) };
    let table = Table { offset: 0, width: 1, stride: 1 };
    let shape = Shape { first: 0, rows, history: table, window: table };
    let (mut out, mut matrices) = (BTreeSet::new(), BTreeSet::<(usize, Matrix)>::new());
    for op in &schedule.ops {
        let (kernel, pointers, values) = match op {
            Op::Program { kernel, pointers, scalars } => (*kernel, pointers, scalars),
            &(Op::Project { layer, matrix, .. } | Op::ProjectHalf { layer, matrix, .. }) => { matrices.insert((layer, matrix)); continue }
            &Op::ProjectPair { layer, matrices: pair, .. } => { matrices.extend(pair.map(|matrix| (layer, matrix))); continue }
            _ => continue,
        };
        let name = name(cfg, kernel, route, rank);
        let Some(entry) = programs.get(name.as_str()) else { out.insert(format!("{name} is missing")); continue };
        if entry["capacity_rows"].as_u64().is_none_or(|capacity| capacity < rows as u64) {
            out.insert(format!("{name} takes {} rows, not {rows}", entry["capacity_rows"]));
        }
        // Behind its own operands, a program that counts its rows on the card takes that number.
        let wanted = pointers.iter().map(|&(operand, _)| operand).chain(name.ends_with(LIVE).then_some(LIVE_ROWS_POINTER)).collect::<Vec<_>>();
        let operands = entry["pointers"].as_array().context("pointers")?;
        let found = operands.iter().map(|pointer| pointer["name"].as_str().unwrap_or_default()).collect::<Vec<_>>();
        if wanted != found { out.insert(format!("{name} takes {found:?}, the engine gives {wanted:?}")); continue }
        let given = scalars(values, &shape, route, rank, 1)?;
        let kinds = entry["scalars"].as_array().context("scalars")?;
        if given.len() != kinds.len() || !given.iter().zip(kinds).all(|(scalar, kind)| kind["type"] == match scalar { Scalar::I32(_) => "int32", Scalar::I64(_) => "int64", _ => "none" }) {
            out.insert(format!("{name} takes {kinds:?}, the engine gives {given:?}"));
        }
        for (pointer, &(operand, buf)) in operands.iter().zip(pointers) {
            let (counted, bytes) = extent(pointer)?;
            // A second bank that the kernel takes no row of: its list is empty.
            if operand.starts_with("extra_") {
                if operand == "extra_indices" && bytes != Some(0) { out.insert(format!("{name}: {operand} has {}", pointer["shape"])); }
                continue;
            }
            let Some((has, shared)) = provided(cfg, &shapes, &layout, buf, rank.gpus) else { continue };
            let bytes = bytes.with_context(|| format!("{name}: no size for {operand}"))?;
            ensure!(counted != matches!(buf, Buf::Axes | Buf::Weight(_)), "{name}: {operand} has {}", pointer["shape"]);
            if has != bytes && !(shared && has > bytes) { out.insert(format!("{name}: {operand} has {bytes} bytes, the engine {has}")); }
        }
    }
    for [k, n] in matrices.into_iter().map(|(layer, matrix)| matrix_shape(cfg, layer, matrix, rank.gpus)).collect::<BTreeSet<_>>() {
        if let Err(error) = validate_package_geometry(manifest, k, n, rows) { out.insert(format!("matrix {k} to {n}: {error}")); }
    }
    Ok(out.into_iter().collect())
}

#[test]
#[ignore = "needs CUTEAFD_NATIVE_LIB, CUTEAFD_KERNELS_LIB with GLM-5.4's programs, and CUTEAFD_GLM54_PROGRAMS, its PROGRAMS.json"]
fn every_launch_fits_the_built_library() -> Result<()> {
    let of = |kv_cache| Ok::<_, anyhow::Error>(GlmLoopConfig { kv_cache, ..GlmLoopConfig::from_hf(&testing::config())? });
    let (plain, bms) = ([Kv::Fp8, Kv::Bf16, Kv::I8, Kv::I8RopeI8, Kv::I4, Kv::I4RopeI8], [Kv::I4m, Kv::I4mRopeI8]);
    let cfg = of(Kv::Fp8)?;
    let path = std::path::PathBuf::from(std::env::var("CUTEAFD_GLM54_PROGRAMS")?);
    let manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    // SAFETY: a library of our own build. Reading its program table touches no card.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    let mut found = Vec::new();
    for sms in [170, 188] {
        let attached = library.programs()?.with_manifest_for_sms(&path, sms)?;
        for (kv, decode_rows) in plain.iter().flat_map(|&kv| [(kv, 64), (kv, 128)]).chain(bms.map(|kv| (kv, 64))) {
            for gpus in [1, 2] {
                let resolved = StepPrograms::resolve(&of(kv)?, &manifest, &vec![sms as u32; gpus], decode_rows);
                if kv.is_bms() && gpus == 2 {
                    let refusal = format!("{:#}", resolved.err().with_context(|| format!("{kv} on two cards is not refused (#1239)"))?);
                    ensure!(refusal.contains(&format!("does not run {kv} KV on two RTX cards")), "{refusal}");
                    continue;
                }
                let resolved = resolved?;
                println!("{kv}, {gpus} x {sms} SMs, {decode_rows} decode rows: {} programs, {} bytes of scratch, splits {:?}",
                    resolved.names.len(), resolved.scratch, resolved.splits);
                for name in &resolved.names { attached.spec_for_sms(name, sms)?; }
            }
        }
    }
    // A package with BF16 matrices of 2048 rows is refused above that; here the limit is only reported.
    for kv in plain {
        for (route, rows) in [(Route::decode(64)?, 64), (Route::decode(128)?, 128), (Route::Prefill, 2048)] {
            let splits = StepPrograms::resolve(&of(kv)?, &manifest, &[188; 2], rows.min(128))?.splits.context("no split plan")?;
            for rank in [Rank::ONE, Rank { gpus: 2, gpu: 0, splits, admitted_pages: 512 }, Rank { gpus: 2, gpu: 1, splits, admitted_pages: 512 }] {
                found.extend(differences(&of(kv)?, &manifest, route, rank, rows)?.into_iter().map(|found| format!("{} GPUs: {found}", rank.gpus)));
            }
        }
    }
    for kv in bms {
        for (route, rows) in [(Route::decode(64)?, 64), (Route::Prefill, 2048)] { found.extend(differences(&of(kv)?, &manifest, route, Rank::ONE, rows)?); }
    }
    println!("prefill units of 4096 rows: {:#?}", differences(&cfg, &manifest, Route::Prefill, Rank::ONE, 4096)?);
    assert!(found.is_empty(), "{found:#?}");

    // The encoded matrices, which are found by shape, codebook and width.
    let package = tempfile::tempdir()?;
    testing::write(package.path(), |_| {});
    let view = CheckpointView::select(package.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    for gpus in [1, 2] {
        let shape = StepShape { gpus, gpu: 0, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 16, sequences: 16 };
        let core = DenseCore::resolve(&catalog, &view, &manifest, &shape, DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 })?;
        println!("encoded core on {gpus} GPUs: {:#?}", core.programs);
        for name in &core.programs { ensure!(manifest["programs"].as_array().unwrap().iter().any(|entry| entry["name"] == **name), "{name} is missing"); }
    }

    // The check itself notices a wrong order, a wrong size, a missing scalar and a missing program.
    for edit in [
        (|entry: &mut Value| entry["pointers"].as_array_mut().unwrap().swap(0, 1)) as fn(&mut Value),
        |entry| entry["pointers"][0]["shape"] = "[rows,64,575]".into(),
        |entry| { entry["scalars"].as_array_mut().unwrap().pop(); },
        |entry| entry["name"] = "gone".into(),
        |entry| { entry["pointers"].as_array_mut().unwrap().pop(); },
        |entry| entry["capacity_rows"] = 63.into(),
    ] {
        let mut broken = manifest.clone();
        let entry = broken["programs"].as_array_mut().unwrap().iter_mut()
            .find(|entry| entry["name"] == "glm54_loop_sparse_mla_decode_m64_live").context("no loop attention")?;
        edit(entry);
        assert_eq!(differences(&cfg, &broken, Route::decode(64)?, Rank::ONE, 64)?.len(), 1);
    }
    Ok(())
}

/// From the server's command line to the plan and the list of programs, with the files of a build and packages of the real
/// sizes that hold no weights. `CUTEAFD_GLM54_KEEP` names an empty folder that keeps the packages and the drafter.
#[test]
#[ignore = "needs CUTEAFD_GLM54_PROGRAMS, the PROGRAMS.json of a build"]
fn the_command_line_finds_its_programs_in_the_build() -> Result<()> {
    use super::{fixture_tests::options, startup::{open, Machine, Planned}};
    use cuteafd_loader_glm54::families::glm54::admission::Cards;
    const GIB: u64 = 1 << 30;
    let programs = std::env::var("CUTEAFD_GLM54_PROGRAMS")?;
    let manifest: Value = serde_json::from_slice(&std::fs::read(&programs)?)?;
    let there = manifest["programs"].as_array().context("programs")?.iter().filter_map(|entry| entry["name"].as_str()).collect::<BTreeSet<_>>();
    let temporary = tempfile::tempdir()?;
    let root = std::env::var_os("CUTEAFD_GLM54_KEEP").map_or(temporary.path().to_path_buf(), Into::into);
    let folder = |name: &str| -> Result<String> {
        std::fs::create_dir(root.join(name))?;
        Ok(root.join(name).display().to_string())
    };
    let (four, three, drafter) = (folder("fq4")?, folder("fq3")?, folder("drafter")?);
    testing::write_experts(four.as_ref(), |_| "fq4");
    testing::write_experts(three.as_ref(), |_| "fq3");
    testing::write_drafter(drafter.as_ref());
    let line = |package: &str, gpus: usize, sparks: usize, more: &[&str]| {
        let peers = (0..sparks).map(|n| format!("127.0.0.1:{}", 19441 + n)).collect::<Vec<_>>().join(",");
        let mut line = ["--snapshot", package, "--native-lib", "none", "--manifest", &programs, "--draft", &drafter, "--peers", &peers].map(String::from).to_vec();
        if gpus == 2 { line.extend(["--split-device", "1"].map(String::from)); }
        line.extend(more.iter().map(|option| option.to_string()));
        options(line)
    };
    for (package, gpus, sparks, more) in [(&three, 1, 2, &[][..]), (&four, 1, 4, &[]), (&three, 2, 2, &[]), (&four, 2, 4, &[]),
        (&three, 1, 2, &["--vision", "off", "--prefix-point-boundaries", "2"]), (&three, 1, 2, &["--mla-kv-cache", "i8"]),
        (&three, 1, 2, &["--exl3-prefill", "core:exact", "--exl3-decode", "core:exact,rtx:int8"])] {
        let args = line(package, gpus, sparks, more)?;
        let what = format!("{gpus} RTX + {sparks} Sparks, {}, {more:?}", args.snapshot.file_name().unwrap().display());
        let view = CheckpointView::select(&args.snapshot, CoreView::Original)?;
        // The 170 SMs of a 5090 have programs of their own.
        for sms in [170, 188] {
            let (launch, prefill) = open(&args, &view, &vec![sms; gpus]).with_context(|| format!("{what}, {sms} SMs"))?;
            let missing = launch.program_set().names.into_iter().filter(|name| !there.contains(name.as_str())).collect::<Vec<_>>();
            ensure!(missing.is_empty(), "{what}, {sms} SMs: the build lacks {missing:?}");
            if sms == 170 { continue; }
            let planned = Planned::solve(&args, launch, prefill, &vec![sms; gpus], Machine { cards: Cards::Planned(vec![95 * GIB; gpus]),
                sparks: vec![115 * GIB; sparks], host: (256 * GIB, 240 * GIB) }, Default::default()).with_context(|| what.clone())?;
            println!("{what}: {} programs, {} expert layers on the cards, {} KV tokens, {} snapshots, {:?}", planned.launch.program_set().names.len(),
                planned.on_cards().len(), planned.admitted.placement.pool_tokens, planned.inputs.mark_slots, planned.sizes()?);
        }
    }
    Ok(())
}
