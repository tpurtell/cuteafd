use super::*;
use crate::shared::experts::layer::ExpertLayer;
use crate::shared::memory::LoadStream;

struct Graph<'a> { library: &'a NativeLibrary, exec: *mut c_void, stream: *mut c_void }
impl Drop for Graph<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.library.cuda_stream_synchronize(self.stream);
            let _ = self.library.cuda_graph_exec_destroy(self.exec);
        }
    }
}

#[test]
#[ignore = "requires EXL3 target+MTP checkpoint, coordinator packages and one CUDA device"]
fn independently_backed_target_and_draft_share_serial_scratch_exactly() -> Result<()> {
    let catalog = cuteafd_loader::read_expert_catalog(Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
    let geometry = catalog.routed_experts().geometry()?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("expert geometry already selected"))?;
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(0)?;
    let root = PathBuf::from(std::env::var("CUTEAFD_EXL3_AOT")?);
    let rows = 64usize;
    let paths = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(rows)?
        .into_iter().map(|capacity| root.join(format!("m{capacity}"))).collect::<Vec<_>>();
    let device = crate::shared::memory::device::Device { library: &library, id: 0 };
    let stream = crate::shared::memory::device::Stream::new(device)?;
    let target = Rc::new(vec![Exl3Weights::load(&library, &catalog, ExpertLayer::BackboneFull { layer: 0 }, usize::MAX)?]);
    let draft = Rc::new(vec![Exl3Weights::load(&library, &catalog, ExpertLayer::Dspark { stage: 0 }, usize::MAX)?]);
    let output_bytes = rows * geometry.hidden as usize * 4;
    let arena = Exl3Workspace::serial(&library, &paths, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, stream.raw, output_bytes)?;
    let output = arena.serial_output(&library, stream.raw, output_bytes)?;
    let mut private = Vec::new();
    let mut shared = Vec::new();
    for weights in [target, draft] {
        // SAFETY: these trusted package bindings run exclusively on stream below.
        private.push(unsafe { Exl3Execution::with_input_format(&library, weights.clone(), paths.last().unwrap(),
            Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)? });
        // SAFETY: both independently backed sets share the arena on one serialized stream.
        shared.push(unsafe { Exl3Execution::with_shared_workspace(&library, weights, paths.last().unwrap(),
            Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, Some(arena.clone()))? });
    }
    let (hidden, topk) = (geometry.hidden as usize, geometry.topk as usize);
    let pitch = hidden + hidden / 32;
    let input = [DeviceAllocation::new(&library, rows * pitch, crate::shared::memory::TEST)?,
        DeviceAllocation::new(&library, rows * topk * 4, crate::shared::memory::TEST)?,
        DeviceAllocation::new(&library, rows * topk * 4, crate::shared::memory::TEST)?];
    let mut wire = vec![0u8; rows * pitch];
    for (row, values) in wire.chunks_exact_mut(pitch).enumerate() {
        for (column, value) in values[..hidden].iter_mut().enumerate() { *value = 0x30 + ((row + column) % 16) as u8; }
        values[hidden..].fill(127);
    }
    library.copy_h2d(input[0].buffer, &wire)?;
    library.copy_h2d(input[1].buffer, &(0..rows * topk).flat_map(|i| ((i % topk) as i32).to_ne_bytes()).collect::<Vec<_>>())?;
    library.copy_h2d(input[2].buffer, &(0..rows * topk).flat_map(|_| (1.0f32 / topk as f32).to_ne_bytes()).collect::<Vec<_>>())?;
    let buffers = || input.each_ref().map(|input| input.buffer);
    let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
        let mut bytes = vec![0; rows * hidden * 4];
        let extent = bytes.len();
        library.copy_d2h_quiescent(&mut bytes, CuteafdDeviceBuffer { bytes: extent, ..buffer })?;
        Ok(bytes)
    };
    let mut expected = Vec::new();
    for binding in &mut private {
        // SAFETY: live distinct input/output, one stream and retained weight owners.
        let output = unsafe { binding.launch(buffers(), rows, stream.raw)? };
        stream.drain()?;
        expected.push(read(output)?);
    }
    for index in [0usize, 1, 0, 1] {
        // SAFETY: target/draft never overlap; output is one retained serial backing.
        unsafe { shared[index].launch_layer_into(0, buffers(), rows, stream.raw, output.buffer)?; }
        stream.drain()?;
        ensure!(read(output.buffer)? == expected[index], "shared target/draft output differs for binding {index}");
    }
    Ok(())
}

#[test]
#[ignore = "requires EXL3 snapshot, TP2 package, native library and two CUDA devices"]
fn shared_capacity_scratch_matches_private_and_graph_replay() -> Result<()> {
    let catalog = cuteafd_loader::read_expert_catalog(Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
    let geometry = catalog.routed_experts().geometry()?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("expert geometry already selected"))?;
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    let h = geometry.hidden as usize;
    let k = geometry.topk as usize;
    let pitch = h + h / 32;
    let root = PathBuf::from(std::env::var("CUTEAFD_EXL3_AOT")?);
    let tp1 = std::env::var_os("CUTEAFD_EXL3_TEST_TP1").is_some();
    let capacities = [1usize, 16, 80, 256, 1024, 4096];
    let directories: Vec<_> = capacities.iter().map(|c| root.join(format!("m{c}"))).collect();
    let format = Exl3InputFormat::Fp8K32;
    for device in 0..2 {
        library.cuda_set_device(device)?;
        let weights = Rc::new(vec![Exl3Weights::load(&library, &catalog,
            if tp1 { ExpertLayer::BackboneFull { layer: 0 } } else { ExpertLayer::BackboneTp2 { layer: 0, rank: device as usize } }, 7_000_000_000)?]);
        let arena = Exl3Workspace::new(&library, &directories, format, Exl3Epilogue::Sum)?;
        let mut states = directories.iter().map(|path| unsafe {
            Exl3Execution::with_shared_workspace(&library, weights.clone(), path, format,
                Exl3Epilogue::Sum, Some(arena.clone()))
        }).collect::<Result<Vec<_>>>()?;
        let actual_bytes = arena.bytes()
            + states.iter().map(|s| s.workspace_bytes()).sum::<usize>();
        let planned = Exl3Workspace::plan(&directories, format, Exl3Epilogue::Sum)?;
        ensure!(actual_bytes == planned, "shared allocation budget mismatch");
        let old = directories.iter().map(|p| Exl3Execution::plan(p, format, Exl3Epilogue::Sum)).collect::<Result<Vec<_>>>()?
            .into_iter().sum::<usize>();
        ensure!(planned < old, "workspace sharing did not reduce storage");
        let inputs = [DeviceAllocation::new(&library, 4096*pitch, crate::shared::memory::TEST)?,
            DeviceAllocation::new(&library, 4096*k*4, crate::shared::memory::TEST)?, DeviceAllocation::new(&library, 4096*k*4, crate::shared::memory::TEST)?];
        let mut wire = vec![0;4096*pitch];
        for (row, bytes) in wire.chunks_exact_mut(pitch).enumerate() {
            for (col, value) in bytes[..h].iter_mut().enumerate() { *value = 0x30 + ((row+col)%16) as u8; }
            bytes[h..].fill(127);
        }
        library.copy_h2d(inputs[0].buffer, &wire)?;
        library.copy_h2d(inputs[1].buffer, &(0..(4096*k) as i32).flat_map(|i| (i%k as i32).to_ne_bytes()).collect::<Vec<_>>())?;
        library.copy_h2d(inputs[2].buffer, &(0..4096*k).flat_map(|_| (1f32/k as f32).to_ne_bytes()).collect::<Vec<_>>())?;
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; buffer.bytes]; library.copy_d2h_quiescent(&mut bytes, buffer)?; Ok(bytes)
        };
        let input_buffers = || std::array::from_fn(|i| inputs[i].buffer);
        let mut graphs = Vec::new();
        for (i, &capacity) in capacities.iter().enumerate() {
            let mut private = unsafe { Exl3Execution::with_input_format(&library, weights.clone(),
                &directories[i], format, Exl3Epilogue::Sum)? };
            let output = unsafe { private.launch(input_buffers(), capacity, stream.raw)? };
            unsafe { library.cuda_stream_synchronize(stream.raw)?; }
            let expected = read(output)?;
            ensure!(expected.chunks_exact(4).any(|b| f32::from_ne_bytes(b.try_into().unwrap()) != 0.), "zero reference");
            let actual = unsafe { states[i].launch(input_buffers(), capacity, stream.raw)? };
            unsafe { library.cuda_stream_synchronize(stream.raw)?; }
            ensure!(read(actual)? == expected, "private/shared mismatch at {capacity}");
            unsafe { library.cuda_graph_begin_capture(stream.raw)?; }
            let captured = unsafe { states[i].launch(input_buffers(), capacity, stream.raw) };
            let graph = Graph { library: &library,
                exec: unsafe { library.cuda_graph_end_capture_for_test(stream.raw)? }, stream: stream.raw };
            graphs.push((graph, captured?, expected));
        }
        // Replay every capacity after larger and smaller kernels have overwritten
        // the arena, with both zeroed and restored inputs. Counters stay private.
        for i in (0..capacities.len()).rev().chain(0..capacities.len()) {
            let (graph, output, expected) = &graphs[i];
            let mut zero = wire.clone();
            for row in zero.chunks_exact_mut(pitch) { row[..h].fill(0); }
            library.copy_h2d(inputs[0].buffer, &zero)?;
            unsafe { library.cuda_graph_launch(graph.exec, stream.raw)?; library.cuda_stream_synchronize(stream.raw)?; }
            ensure!(read(*output)?.chunks_exact(4).all(|b| f32::from_ne_bytes(b.try_into().unwrap()) == 0.), "stale graph input");
            library.copy_h2d(inputs[0].buffer, &wire)?;
            unsafe { library.cuda_graph_launch(graph.exec, stream.raw)?; library.cuda_stream_synchronize(stream.raw)?; }
            ensure!(read(*output)? == *expected, "shared graph mismatch at {}", capacities[i]);
        }
        eprintln!("GPU {device}: shared={planned} private={old} saved={} bytes; six capacities, changed-input graph replay exact", old-planned);
    }
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn retained_modules_are_measured_once_and_consumed_without_reload() -> Result<()> {
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::{V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer};
    use crate::shared::experts::exl3::WeightBuffer;
    use crate::shared::experts::layer::ExpertLoadBudget;
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    let directory = fixture.directory();
    let native = directory.join("liblifetime_fixture.so");
    for name in ["libcuteafd_exl3.so", "libv41_exl3_routes.so"] {
        std::os::unix::fs::symlink(&native, directory.join(name))?;
    }
    std::fs::write(directory.join("routes.json"), b"{}")?;
    std::fs::write(directory.join("lut"), [0u8; 16])?;
    let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../../../../third_party/sparkinfer.lock.json"))?;
    let mut buffers = serde_json::Map::new();
    for (name, bytes, dtype) in [("output", 5120*4, "torch.float32"), ("fc2", 16, "torch.float32"),
        ("packed_route_indices", 16, "torch.int32"), ("block_expert_ids", 16, "torch.int32"),
        ("packed_route_count", 16, "torch.int32"), ("expert_offsets", 16, "torch.int32"),
        ("expert_counts", 16, "torch.int32")] {
        buffers.insert(name.into(), serde_json::json!({"bytes":bytes,"dtype":dtype,"allocation":name,"zero_on_create":false}));
    }
    let meta = serde_json::json!({
        "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":"fp32", "sparkinfer_revision":lock["revision"],
        "hidden":5120,"intermediate":1152,"experts":6,"capacity":1,"top_k":6,"bits":[3,4],
        "swiglu_limit":cuteafd_core::expert_geometry().swiglu_limit(),"direct":false,"sms":1,"blocks_per_sm":1,
        "buffers":buffers,"objects":[
            {"label":"v41_exl3_core","pointer_slots":["rotation_input_ptr"],"scalar_slots":["active_m"]},
            {"label":"v41_exl3_sum","pointer_slots":["output_ptr"],"scalar_slots":["active_m"]}],
        "trellis_lut":{"file":"lut","bytes":16,"sha256":format!("{:x}", Sha256::digest([0u8;16]))},
        "route_preparation":{"manifest":"routes.json","sha256":format!("{:x}",Sha256::digest(b"{}"))}
    });
    std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
    library.cuda_set_device(0)?;
    let mut lanes = Vec::new();
    let inventory = crate::shared::inventory::RuntimeInventory::measure(&library, &[1], crate::shared::inventory::InventoryPhase::PreWeight, |_| {
        for _ in 0..2 {
            // SAFETY: CPU-only fixture implements the trusted module ABI.
            lanes.push(unsafe { Exl3Modules::load(&library, directory, Exl3InputFormat::Fp8K32)? });
        }
        Ok(())
    })?;
    assert_eq!(library.cuda_get_device()?, 0);
    assert_eq!(inventory.gpus[0].module_bytes, 2*(4096+1024+512));
    assert_eq!(fixture.events()?, "KRWKRW", "inventory must retain every context");
    library.cuda_set_device(1)?;
    let mut names: Vec<String> = ["descriptor_map", "global_to_combined", "intermediate_rotations", "gate_suh", "up_suh", "down_svh", "dummy_scales", "unit_scales"]
        .into_iter().map(str::to_owned).collect();
    for tier in 0..2 { for suffix in ["w13", "w2"] { names.push(format!("tier{tier}_{suffix}")); } }
    // A resident descriptor map carries its initial words, as every planned
    // residency does (legacy 3-row descriptors: rows x experts x tiers).
    let specs: Vec<_> = names.into_iter().map(|name| {
        let descriptor = name == "descriptor_map";
        V41Exl3ResidentBuffer { bytes: if descriptor {3*6*2*4} else {16},
            initial_words: if descriptor { vec![0; 3*6*2] } else { vec![] }, name }
    }).collect();
    let arena = DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST)?;
    let weights = Rc::new(vec![Exl3Weights {
        buffers: specs.iter().map(|s| WeightBuffer { buffer: CuteafdDeviceBuffer { bytes:s.bytes, ..arena.buffer } }).collect(),
        _arena: crate::shared::experts::exl3::ArenaOwner::Mount(arena),
        layout: V41Exl3Residency { layer:V41Exl3Layer::Backbone(0),world:2,rank:1,ep_groups:1,ep_rank:0,total_experts:6,
            codebook:cuteafd_loader_io::Exl3Codebook::Mcg, ergo_unit_major:false, ergo_spark_grouped:false, fitq2_abi:Default::default(),
            partial_residency: false, resident_bitset: None,
            intermediate_start:1152,experts:6,intermediate:1152,tiers:vec![3,4],projection_counts:vec![[0;3];2],unit_map:None,buffers:specs,loads:vec![] },
        budget: ExpertLoadBudget { resident_bytes:1024,device_staging_bytes:0,pinned_host_bytes:0,read_scratch_bytes:0 },
        fitq_ws_a8_bound: Default::default(),
        fitq_ws_a8_shared_suh: Default::default(),
        layer_wide: None,
    }]);
    let mut executions = Vec::new();
    for modules in lanes {
        // SAFETY: private scratch, no queued work or graphs in the CPU fixture.
        executions.push(unsafe { Exl3Execution::with_modules(&library, weights.clone(), modules,
            Exl3Epilogue::Sum, None)? });
    }
    assert_eq!(fixture.events()?.chars().filter(|c| "KRW".contains(*c)).collect::<String>(), "KRWKRW",
        "execution must consume the measured handles, never reload");
    // Dropping retained native contexts restores their own device even from a peer.
    library.cuda_set_device(0)?;
    drop(executions);
    assert_eq!(library.cuda_get_device()?, 0);
    assert_eq!(fixture.events()?.chars().filter(|c| "krw".contains(*c)).collect::<String>(), "krwkrw");
    library.cuda_set_device(1)?;
    drop(weights);
    assert_eq!(library.cuda_memory_info()?, (1 << 30, 1 << 30));

    // An admission that never constructs execution still owns device-correct cleanup.
    let before = fixture.events()?.len();
    // SAFETY: CPU-only fixture implements the trusted module ABI.
    let unused = unsafe { Exl3Modules::load(&library, directory, Exl3InputFormat::Fp8K32)? };
    library.cuda_set_device(0)?;
    drop(unused);
    assert_eq!(library.cuda_get_device()?, 0);
    assert_eq!(&fixture.events()?[before..], "KRWkrw");

    // A later module failure releases the already loaded core before inventory exits.
    let mut invalid = meta;
    invalid["route_preparation"]["sha256"] = serde_json::json!("invalid");
    std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&invalid)?)?;
    let before = fixture.events()?.len();
    let error = crate::shared::inventory::RuntimeInventory::measure(&library, &[1], crate::shared::inventory::InventoryPhase::PreWeight, |_| {
        // SAFETY: the trusted fixture intentionally carries a failing route hash.
        let _modules = unsafe { Exl3Modules::load(&library, directory, Exl3InputFormat::Fp8K32)? };
        Ok(())
    }).expect_err("invalid route hash must fail admission");
    assert!(format!("{error:#}").contains("EXL3 route export hash mismatch"));
    assert_eq!(library.cuda_get_device()?, 0);
    assert_eq!(&fixture.events()?[before..], "Kk");
    library.cuda_set_device(1)?;
    assert_eq!(library.cuda_memory_info()?, (1 << 30, 1 << 30));
    library.cuda_set_device(0)?;
    Ok(())
}

/// FITQ binds each tier's raw F32 row-scale tables to the `w13_global`/`w2_global`
/// slots; MCG and MUL1 keep FP32 unit scales there. Every source a FITQ
/// residency is bound with exists in the loader's plan.
#[test]
fn fitq_tier_globals_bind_row_scales_and_mcg_mul1_bind_unit_scales() {
    use cuteafd_loader_io::Exl3Codebook;
    for tier in 0..2 {
        for codebook in [Exl3Codebook::Mcg, Exl3Codebook::Mul1, Exl3Codebook::FitqF32] {
            let sources = tier_weight_sources(codebook, tier);
            let global = |field: &str| sources.iter().find(|(f, _)| *f == field).unwrap().1.clone();
            let (w13, w2) = if codebook.is_fitq() {
                (format!("tier{tier}_w13_srow"), format!("tier{tier}_w2_srow"))
            } else { ("unit_scales".to_owned(), "unit_scales".to_owned()) };
            assert_eq!((global("w13_global"), global("w2_global")), (w13, w2));
            assert_eq!((global("w13"), global("w2")), (format!("tier{tier}_w13"), format!("tier{tier}_w2")));
            assert_eq!((global("w13_scales"), global("w2_scales")), ("dummy_scales".to_owned(), "dummy_scales".to_owned()));
        }
    }
}

/// #993 Phase 3: real exported ungated `clamped_relu2` FITQ 2.0 Format 3 manifests
/// (`fitq_abi=1`, `bits=[10325, 10235]`, `swiglu_limit=16.0`, `rotation_gate` direct owner,
/// `fc1` single-width, zero `gate_suh`, SM120 A16/WS-A8 + SM121 A16) validate cleanly through
/// `check_aot_manifest`, `Exl3Execution::validate_artifact`, `validate_planned_residency`,
/// `Exl3Workspace::plan`, and `Exl3ReductionPlan`, while refusing `shared_fc1_rotation` on ungated.
#[test]
fn nemochonk_ungated_clamped_relu2_fitq2_slot_manifest_and_residency_contract() -> Result<()> {
    use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
    use cuteafd_core::ExpertGeometry;
    use cuteafd_loader_io::formats::{
        exl3_storage::{fitq_fixed_factor, Exl3Codebook, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q_SROW_HEADER_BYTES},
        fitq2::slots::{SlotClass, SlotKernel},
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi},
        V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer,
    };

    let geom = ExpertGeometry::NEMOCHONK_FLASH;
    let hidden = geom.hidden as usize;
    let width = 3584usize;
    let experts = geom.experts as usize;
    let tiers = vec![FITQ_Q3K2P5, FITQ_Q2K3P5];
    let header_words = |bits: usize| vec![0i32, 0, 0, fitq_fixed_factor(bits).unwrap() as i32];
    // Up and down of expert e lie in the same slot, at the same local index; the gate row is absent.
    let mut descriptor = vec![-1i32; 3 * experts];
    let mut counts = [0usize; 2];
    for e in 0..experts {
        let slot = usize::from(e % 4 == 0);
        let word = ((slot << 9) | counts[slot]) as i32;
        counts[slot] += 1;
        descriptor[experts + e] = word;
        descriptor[2 * experts + e] = word;
    }
    let buf = |name: &str, bytes: usize, initial_words: Vec<i32>| V41Exl3ResidentBuffer {
        name: name.into(),
        bytes,
        initial_words,
    };
    let residency = V41Exl3Residency {
        layer: V41Exl3Layer::Backbone(5),
        world: 2,
        rank: 0,
        ep_groups: 1,
        ep_rank: 0,
        total_experts: experts,
        codebook: Exl3Codebook::FitqF32,
        ergo_unit_major: false,
        ergo_spark_grouped: false,
        fitq2_abi: Fitq2RoutedAbi::Slots,
        partial_residency: false, resident_bitset: None,
        intermediate_start: 0,
        experts,
        intermediate: width,
        projection_counts: counts.map(|count| [0, count, count]).to_vec(),
        unit_map: None,
        buffers: vec![
            buf("tier0_w13", 16, vec![]),
            buf("tier0_w2", 16, vec![]),
            buf("tier1_w13", 16, vec![]),
            buf("tier1_w2", 16, vec![]),
            buf("up_suh", experts * hidden * 2, vec![]),
            buf("down_svh", experts * hidden * 2, vec![]),
            buf("intermediate_rotations", experts * width * 2 * 2, vec![]),
            buf("descriptor_map", descriptor.len() * 4, descriptor),
            buf("global_to_combined", experts * 4, (0..experts as i32).collect()),
            buf("dummy_scales", 4, vec![0]),
            buf("unit_scales", experts * 4, vec![0x3f800000; experts]),
            buf("tier0_w13_srow", FITQ_Q_SROW_HEADER_BYTES + counts[0] * width * 4, header_words(tiers[0])),
            buf("tier0_w2_srow", FITQ_Q_SROW_HEADER_BYTES + counts[0] * hidden * 4, header_words(tiers[0])),
            buf("tier1_w13_srow", FITQ_Q_SROW_HEADER_BYTES + counts[1] * width * 4, header_words(tiers[1])),
            buf("tier1_w2_srow", FITQ_Q_SROW_HEADER_BYTES + counts[1] * hidden * 4, header_words(tiers[1])),
        ],
        tiers,
        loads: vec![],
    };

    let write_manifest = |dir: &Path, compute: [u32; 2], cap: u32, kernel: SlotKernel| -> Result<serde_json::Value> {
        std::fs::create_dir_all(dir)?;
        let output = if compute == [12, 1] { "bf16" } else { "fp32" };
        let doc = slot_export_manifest(geom, 2, 1, SlotClass::M, kernel, ExpertTileOrder::InputMajor, compute, output, cap);
        std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
        Ok(doc)
    };

    let tmp = tempfile::tempdir()?;
    // 1. SM120 coordinator A16 decode capacities (m1, m16, m80, m128) + the SM121 Spark A16 prefill.
    let mut rtx_dirs = Vec::new();
    for cap in [1u32, 16, 80, 128] {
        let dir = tmp.path().join(format!("rtx/m{cap}"));
        let doc = write_manifest(&dir, [12, 0], cap, SlotKernel::A16Decode)?;
        Exl3Codebook::FitqF32.check_aot_manifest(&doc)?;
        Exl3Execution::validate_artifact(&dir)?;
        Exl3Execution::validate_planned_residency(&dir, &residency, geom)?;
        rtx_dirs.push(dir);
    }
    Exl3ReductionPlan::new(&rtx_dirs)?;
    assert!(Exl3Workspace::plan(&rtx_dirs, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)? > 0);

    let spark_m256 = tmp.path().join("spark/m256");
    write_manifest(&spark_m256, [12, 1], 256, SlotKernel::A16Prefill)?;
    Exl3Execution::validate_artifact(&spark_m256)?;
    Exl3Execution::validate_planned_residency(&spark_m256, &residency, geom)?;

    // 2. INT8 prefill reads one SUH row for every expert, on a card (FP32 sums, finalized after the kernel) and on a
    //    Spark (BF16 sums, finalized in the kernel). A shared FC1 row is for gated experts only.
    let a8_ok = tmp.path().join("rtx/m256-a8");
    write_manifest(&a8_ok, [12, 0], 256, SlotKernel::A8Prefill)?;
    Exl3Execution::validate_artifact(&a8_ok)?;
    Exl3Execution::validate_planned_residency(&a8_ok, &residency, geom)?;

    let a8_spark = tmp.path().join("spark/m256-a8");
    let spark = write_manifest(&a8_spark, [12, 1], 256, SlotKernel::A8Prefill)?;
    let contract = &spark["fitq_ws_a8"];
    assert_eq!((&contract["broadcast_suh"], &contract["shared_fc1_rotation"], &contract["in_kernel_finalize"]),
        (&true.into(), &false.into(), &true.into()));
    Exl3Execution::validate_artifact(&a8_spark)?;
    Exl3Execution::validate_planned_residency(&a8_spark, &residency, geom)?;

    let mut shared = spark;
    shared["fitq_ws_a8"]["broadcast_suh"] = false.into();
    shared["fitq_ws_a8"]["shared_fc1_rotation"] = true.into();
    std::fs::write(a8_spark.join("v41_exl3.json"), serde_json::to_vec(&shared)?)?;
    let err = Exl3Execution::validate_artifact(&a8_spark).unwrap_err().to_string();
    assert!(err.contains("ungated FITQ WS A8 does not support shared_fc1_rotation"), "{err}");

    // 3. Wrong swiglu_limit (null instead of 16.0) fails planned residency check cleanly.
    let bad_limit = tmp.path().join("rtx/m1-bad-limit");
    let mut bad = write_manifest(&bad_limit, [12, 0], 1, SlotKernel::A16Decode)?;
    assert_eq!(bad["swiglu_limit"], 16.0);
    bad["swiglu_limit"] = serde_json::Value::Null;
    std::fs::write(bad_limit.join("v41_exl3.json"), serde_json::to_vec_pretty(&bad)?)?;
    assert!(Exl3Execution::validate_planned_residency(&bad_limit, &residency, geom).is_err());

    Ok(())
}

#[test]
fn validate_fitq2_manifest_enforces_option_c_srow_geometry_and_glmf_delegation() -> Result<()> {
    use cuteafd_core::ExpertGeometry;
    use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
    use cuteafd_loader_io::formats::{exl3_storage::FITQ_Q4K6, fitq2::slots::{SlotClass, SlotKernel}};
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

    let make_manifest = |geometry: ExpertGeometry,
                         compute: [u32; 2],
                         cap: u32,
                         tp: usize,
                         ep: usize,
                         class: SlotClass,
                         output_dtype: &str,
                         order: ExpertTileOrder|
     -> serde_json::Value {
        let kernel = if cap <= Exl3Prefill::DECODE_ROWS { SlotKernel::A16Decode } else { SlotKernel::A16Prefill };
        slot_export_manifest(geometry, tp, ep, class, kernel, order, compute, output_dtype, cap)
    };

    // Valid matrices: Qwen4 (SM120, SM121 TP4 & EP2xTP4, InputMajor & N64Major), GLM Flash (SM120 InputMajor),
    // NemoChonk Nano and Flash ungated (SM120 & SM121).
    for (geom, compute, cap, tp, ep, class, out, order) in [
        (ExpertGeometry::QWEN4_MOE, [12, 0], 1, 1, 1, SlotClass::X, "fp32", ExpertTileOrder::InputMajor),
        (ExpertGeometry::QWEN4_MOE, [12, 0], 1024, 2, 1, SlotClass::X, "fp32", ExpertTileOrder::N64Major),
        (ExpertGeometry::QWEN4_MOE, [12, 1], 256, 4, 1, SlotClass::M, "bf16", ExpertTileOrder::InputMajor),
        (ExpertGeometry::QWEN4_MOE, [12, 1], 256, 4, 2, SlotClass::X, "bf16", ExpertTileOrder::InputMajor),
        (ExpertGeometry::GLM5_FLASH, [12, 0], 80, 2, 1, SlotClass::M, "fp32", ExpertTileOrder::InputMajor),
        (ExpertGeometry::NEMOCHONK_FLASH, [12, 0], 128, 2, 1, SlotClass::M, "fp32", ExpertTileOrder::InputMajor),
        (ExpertGeometry::NEMOCHONK_FLASH, [12, 1], 1024, 4, 1, SlotClass::M, "bf16", ExpertTileOrder::N64Major),
        (ExpertGeometry::NEMOCHONK_NANO, [12, 0], 16, 1, 1, SlotClass::M, "fp32", ExpertTileOrder::InputMajor),
    ] {
        let doc = make_manifest(geom, compute, cap, tp, ep, class, out, order);
        let compute = compute.map(|word| word as i32);
        Exl3Execution::validate_fitq2_manifest(&doc, geom, cap, tp, ep, order, compute)?;
        // Mismatched tile order must fail closed with Option-C diagnostic.
        let other = match order {
            ExpertTileOrder::InputMajor => ExpertTileOrder::N64Major,
            ExpertTileOrder::N64Major => ExpertTileOrder::InputMajor,
        };
        let err = Exl3Execution::validate_fitq2_manifest(&doc, geom, cap, tp, ep, other, compute)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Option-C"), "{err}");
        // Cross-device compute mismatch MUST fail closed (SM121 refused for RTX [12,0],
        // SM120 refused for Spark [12,1]).
        let wrong_compute = if compute == [12, 0] { [12, 1] } else { [12, 0] };
        assert!(
            Exl3Execution::validate_fitq2_manifest(&doc, geom, cap, tp, ep, order, wrong_compute)
                .is_err(),
            "manifest for {compute:?} must be refused for target device {wrong_compute:?}"
        );
        let parsed: Manifest = serde_json::from_value(doc)?;
        parsed.check_fitq2_layout(order, compute)?;
        assert!(parsed.check_fitq2_layout(order, wrong_compute).is_err());
        assert!(parsed.check_fitq2_layout(order, [9, 0]).is_err());
    }

    // Fail-closed matrix on Qwen4 MoE TP2 InputMajor (SM120 RTX).
    let base = make_manifest(ExpertGeometry::QWEN4_MOE, [12, 0], 128, 2, 1, SlotClass::X, "fp32",
        ExpertTileOrder::InputMajor);
    // 1. Missing fitq2_routed_layout
    let mut missing_layout = base.clone();
    missing_layout.as_object_mut().unwrap().remove("fitq2_routed_layout");
    assert!(
        Exl3Execution::validate_fitq2_manifest(
            &missing_layout,
            ExpertGeometry::QWEN4_MOE,
            128,
            2,
            1,
            ExpertTileOrder::InputMajor,
            [12, 0],
        )
        .unwrap_err()
        .to_string()
        .contains("Option-C")
    );
    // 2. Omitted fitq_abi and fitq_abi == 2
    let mut omitted_srow = base.clone();
    omitted_srow.as_object_mut().unwrap().remove("fitq_abi");
    assert!(Exl3Execution::validate_fitq2_manifest(
        &omitted_srow,
        ExpertGeometry::QWEN4_MOE,
        128,
        2,
        1,
        ExpertTileOrder::InputMajor,
        [12, 0],
    )
    .is_err());
    let mut srow2 = base.clone();
    srow2["fitq_abi"] = serde_json::json!(2);
    assert!(Exl3Execution::validate_fitq2_manifest(
        &srow2,
        ExpertGeometry::QWEN4_MOE,
        128,
        2,
        1,
        ExpertTileOrder::InputMajor,
        [12, 0],
    )
    .is_err());
    // 3. Non-fitq codebook
    let mut non_fitq = base.clone();
    non_fitq["codebook"] = serde_json::json!("mul1");
    assert!(Exl3Execution::validate_fitq2_manifest(
        &non_fitq,
        ExpertGeometry::QWEN4_MOE,
        128,
        2,
        1,
        ExpertTileOrder::InputMajor,
        [12, 0],
    )
    .is_err());
    // 4. Row-addressed / segments manifest claiming `option_c_input_major` MUST be refused!
    let mut segments = base.clone();
    segments["row_addresses"] = serde_json::json!(true);
    segments["decode_capacity"] = serde_json::json!(false);
    assert!(
        Exl3Execution::validate_fitq2_manifest(
            &segments,
            ExpertGeometry::QWEN4_MOE,
            128,
            2,
            1,
            ExpertTileOrder::InputMajor,
            [12, 0],
        )
        .is_err(),
        "row-addressed / segments manifest claiming option_c_input_major must fail closed"
    );
    let parsed_segments: Manifest = serde_json::from_value(segments)?;
    assert!(
        parsed_segments
            .check_fitq2_layout(ExpertTileOrder::InputMajor, [12, 0])
            .is_err()
    );
    // 5. Wrong tp, ep, capacity, geometry, tp=0, ep=0, cross-device compute.
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::QWEN4_MOE, 128, 1, 1, ExpertTileOrder::InputMajor, [12, 0]).is_err());
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::QWEN4_MOE, 128, 0, 1, ExpertTileOrder::InputMajor, [12, 0]).is_err());
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::QWEN4_MOE, 128, 2, 0, ExpertTileOrder::InputMajor, [12, 0]).is_err());
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::QWEN4_MOE, 128, 2, 2, ExpertTileOrder::InputMajor, [12, 0]).is_err());
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::QWEN4_MOE, 256, 2, 1, ExpertTileOrder::InputMajor, [12, 0]).is_err());
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::GLM5_FLASH, 128, 2, 1, ExpertTileOrder::InputMajor, [12, 0]).is_err());
    assert!(Exl3Execution::validate_fitq2_manifest(&base, ExpertGeometry::QWEN4_MOE, 128, 2, 1, ExpertTileOrder::InputMajor, [12, 1]).is_err());

    // GLM Flash validate_glmf_fitq2 delegates cleanly and preserves Option-C error, SM120 compute,
    // non-segment guard, and the class menu check.
    let glmf = make_manifest(ExpertGeometry::GLM5_FLASH, [12, 0], 1024, 2, 1, SlotClass::M, "fp32",
        ExpertTileOrder::InputMajor);
    Exl3Execution::validate_glmf_fitq2(glmf.clone(), 1024, 2)?;
    let mut glmf_unmarked = glmf.clone();
    glmf_unmarked.as_object_mut().unwrap().remove("fitq2_routed_layout");
    assert!(
        Exl3Execution::validate_glmf_fitq2(glmf_unmarked, 1024, 2)
            .unwrap_err()
            .to_string()
            .contains("Option-C")
    );
    let mut glmf_sm121 = glmf.clone();
    glmf_sm121["compute"] = serde_json::json!([12, 1]);
    assert!(Exl3Execution::validate_glmf_fitq2(glmf_sm121, 1024, 2).is_err());
    let mut glmf_wrong_tiers = glmf;
    glmf_wrong_tiers["bits"] = serde_json::json!([4, FITQ_Q4K6]);
    assert!(Exl3Execution::validate_glmf_fitq2(glmf_wrong_tiers, 1024, 2).is_err());

    Ok(())
}

#[test]
fn validate_glmf_fitq2_accepts_slot_exports_and_rejects_broken_slot_contracts() -> Result<()> {
    use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

    let geom = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let order = ExpertTileOrder::InputMajor;
    for class in SlotClass::ALL {
        for tp in [1usize, 2] {
            for (cap, kernel) in [
                (1u32, SlotKernel::C6Decode),
                (80, SlotKernel::C6Decode),
                (1, SlotKernel::A16Decode),
                (128, SlotKernel::A16Decode),
                (256, SlotKernel::A16Prefill),
                (1024, SlotKernel::A8Prefill),
            ] {
                if !kernel.serves(class) { continue; }
                let doc = slot_export_manifest(geom, tp, 1, class, kernel, order, [12, 0], "fp32", cap);
                Exl3Execution::validate_glmf_fitq2(doc, cap, tp)?;
            }
        }
    }
    // Fail-closed slot rejections.
    let base = slot_export_manifest(geom, 2, 1, SlotClass::M, SlotKernel::C6Decode, order, [12, 0], "fp32", 80);
    // 1. Missing fitq2_slots while native_info_version == 4.
    let mut no_slots = base.clone();
    no_slots.as_object_mut().unwrap().remove("fitq2_slots");
    assert!(Exl3Execution::validate_glmf_fitq2(no_slots, 80, 2).is_err());
    // 2. BF16 output on RTX SM120.
    let bf16 = slot_export_manifest(geom, 2, 1, SlotClass::M, SlotKernel::A16Decode, order, [12, 0], "bf16", 80);
    assert!(Exl3Execution::validate_glmf_fitq2(bf16, 80, 2).is_err());
    // 3. SM121 Spark compute on RTX validator.
    let sm121 = slot_export_manifest(geom, 2, 1, SlotClass::M, SlotKernel::A16Decode, order, [12, 1], "fp32", 80);
    assert!(Exl3Execution::validate_glmf_fitq2(sm121, 80, 2).is_err());
    // 4. N64-major layout on GLM Flash.
    let n64 = slot_export_manifest(geom, 2, 1, SlotClass::M, SlotKernel::A16Decode, ExpertTileOrder::N64Major, [12, 0], "fp32", 80);
    assert!(Exl3Execution::validate_glmf_fitq2(n64, 80, 2).is_err());
    // 5. C6 decode above 80 rows (m128).
    let c6_wide = slot_export_manifest(geom, 2, 1, SlotClass::M, SlotKernel::C6Decode, order, [12, 0], "fp32", 128);
    assert!(Exl3Execution::validate_glmf_fitq2(c6_wide, 128, 2).is_err());
    // 6. Wrong TP width.
    assert!(Exl3Execution::validate_glmf_fitq2(base.clone(), 80, 1).is_err());
    // 7. Corrupted code menu mask.
    let mut bad_mask = base;
    bad_mask["fitq2_slots"]["fitq_code_menu"] = serde_json::json!(0x1);
    assert!(Exl3Execution::validate_glmf_fitq2(bad_mask, 80, 2).is_err());
    Ok(())
}

/// `#1571` execution-level regression for the `Exl3Execution::launch_rows_into` guard:
/// a partial-residency FITQ 2.0 layer with a **cold expert 0** (row 0 of `gate_suh`/`up_suh`
/// zeroed) MUST fail closed on FITQ WS A8 (`core_output_slot.is_some()`) strictly BEFORE any
/// native wire/route/core/sum dispatch, while the same layer still accepts decode (both A16
/// decode and A8 decode) and a complete layer in the same execution still accepts FITQ WS A8.
#[test]
fn partial_residency_with_cold_expert_zero_rejects_fitq_ws_a8_before_native_dispatch_and_accepts_decode()
-> Result<()> {
    const CHILD: &str = "CUTEAFD_EXL3_PARTIAL_WS_A8_GUARD_CHILD";
    const RAN: &str = "partial layer with cold expert 0 rejected FITQ WS A8 before dispatch";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "shared::experts::exl3::execution::shared_tests::partial_residency_with_cold_expert_zero_rejects_fitq_ws_a8_before_native_dispatch_and_accepts_decode",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        ensure!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN),
            "child failed: status={}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    use crate::shared::{
        experts::{
            exl3::fitq2::{mount_fitq2_layers, residency_for_fitq2_layer},
            rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, slot_export_manifest},
        },
        memory::{
            device::{Allocation, Device, Stream},
            TEST,
        },
    };
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
    use cuteafd_loader_ling33::families::ling33::{catalog::Catalog, routed::GEOMETRY, testing};
    use cuteafd_loader_placement::{
        formats::fitq2::{
            plan_partial_routed_layer_staging, plan_routed_layer_staging, ExpertTileOrder,
        },
        plan::checkpoint::{CheckpointView, CoreView},
        V41Exl3Layer,
    };

    const WS_ROWS: usize = 256;
    cuteafd_core::set_expert_geometry(GEOMETRY)
        .map_err(|set| anyhow::anyhow!("expert geometry already set to {set:?}"))?;
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    let device = Device { library: &library, id: 0 };
    let stream = Stream::new(device)?;

    let pkg_dir = tempfile::tempdir_in(fixture.directory())?;
    testing::write_stock_package(
        pkg_dir.path(),
        testing::dense_code_4bpw,
        testing::expert_code_2bpw,
        |_| {},
    );
    let view = CheckpointView::select(pkg_dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let routed = catalog.routed_programs(&view)?;
    let order = ExpertTileOrder::InputMajor;

    // Layer 4 is complete (whole-pinned); layer 14 is partial with cold expert 0 (`[5, 17, 42]`).
    let whole_plan =
        plan_routed_layer_staging(&view, "model.layers.4.mlp", 1, 0, false, true, order)?;
    let partial_plan = plan_partial_routed_layer_staging(
        &view,
        "model.layers.14.mlp",
        1,
        0,
        false,
        true,
        order,
        &[5, 17, 42],
    )?;
    assert!(!whole_plan.is_partial_residency());
    assert!(partial_plan.is_partial_residency());
    let whole_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(4), &whole_plan)?;
    let partial_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(14), &partial_plan)?;
    // The same partial layer in a start that admitted split prefill (#1645).
    let mut split_plan = partial_plan.clone();
    split_plan.layer_wide.as_mut().context("partial plan without layer-wide facts")?.split_prefill = true;
    assert_eq!([&whole_plan, &partial_plan, &split_plan].map(|plan| plan.runs_ws_a8_prefill()), [true, false, true]);
    let split_weights = Rc::new(mount_fitq2_layers(
        device,
        &view,
        vec![(split_plan, residency_for_fitq2_layer(V41Exl3Layer::Backbone(14), &partial_plan)?)],
        0,
        usize::MAX,
    )?);
    let weights = Rc::new(mount_fitq2_layers(
        device,
        &view,
        vec![(whole_plan, whole_res), (partial_plan, partial_res)],
        0,
        usize::MAX,
    )?);

    // Expert 0 is cold, but `gate_suh` row 0 holds the layer's input signs (#1645): one-SUH
    // prefill programs read that row for every route. Cold expert 1's row stays zero.
    assert!(weights[1].layout.partial_residency);
    let mask = weights[1]
        .layout
        .resident_bitset
        .as_deref()
        .context("partial layer lacks resident_bitset")?;
    assert_eq!(mask[0] & 1, 0, "expert 0 must be cold in partial layer 14");
    assert_ne!(mask[0] & (1u64 << 5), 0, "expert 5 must be resident in partial layer 14");
    let gate_suh = weights[1].buffer("gate_suh")?;
    let row_bytes = GEOMETRY.hidden as usize * 2;
    let read_suh = |row: usize| -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; row_bytes];
        let src = CuteafdDeviceBuffer {
            // SAFETY: `row * row_bytes .. +row_bytes` lies inside the resident `gate_suh` table.
            ptr: unsafe { gate_suh.ptr.cast::<u8>().add(row * row_bytes).cast() },
            bytes: row_bytes,
            ..gate_suh
        };
        device.run(|| library.copy_d2h_quiescent(&mut bytes, src))?;
        Ok(bytes)
    };
    let row5 = read_suh(5)?;
    assert!(
        row5.chunks_exact(2).all(|half| matches!(u16::from_le_bytes([half[0], half[1]]), 0x3c00 | 0xbc00)),
        "resident expert 5 gate_suh must be unpacked F16 signs"
    );
    assert_eq!(read_suh(0)?, row5, "gate_suh row 0 must hold the layer's input signs");
    assert!(read_suh(1)?.iter().all(|&byte| byte == 0), "cold expert 1 gate_suh row must be zeroed");

    // Write real SM120 FITQ 2.0 slot manifests for A16 decode (`m1`), A8 decode (`m64-a8-decode`),
    // and FITQ WS A8 prefill (`m256-a8`), then install CPU fixture slot modules for each.
    let exp_root = tempfile::tempdir_in(fixture.directory())?;
    let specs = [
        ("m1", 1u32, SlotKernel::A16Decode),
        ("m64-a8-decode", 64u32, SlotKernel::A8Decode),
        ("m256-a8", WS_ROWS as u32, SlotKernel::A8Prefill),
    ];
    let mut dirs = Vec::with_capacity(specs.len());
    for (name, cap, kernel) in specs {
        let dir = exp_root.path().join(name);
        std::fs::create_dir_all(&dir)?;
        let doc = slot_export_manifest(
            GEOMETRY,
            1,
            1,
            routed.class,
            kernel,
            order,
            [12, 0],
            "fp32",
            cap,
        );
        std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
        dirs.push(dir);
    }
    let handles = install_cpu_slot_modules(&dirs, GEOMETRY, 1, routed.class, 4)?;
    let [decode_a16_mod, decode_a8_mod, a8_prefill_mod] = <[_; 3]>::try_from(handles)
        .map_err(|_| anyhow::anyhow!("expected 3 installed slot module handles"))?;

    let arena = device.run(|| {
        Exl3Workspace::new(&library, &dirs, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)
    })?;
    let bind_split = |dir: &Path, split: bool| -> Result<Exl3Execution<'_>> {
        device.run(|| {
            // SAFETY: CPU fixture slot modules implement the trusted EXL3 ABI.
            let modules = unsafe { Exl3Modules::load(&library, dir, Exl3InputFormat::Fp8K32)? };
            // SAFETY: all executions serialize on `stream` below; `with_package` passes
            // `GEOMETRY` explicitly without touching process-global geometry.
            unsafe {
                Exl3Execution::with_package(
                    &library,
                    if split { split_weights.clone() } else { weights.clone() },
                    if split { vec![0] } else { vec![0, 1] },
                    GEOMETRY,
                    modules,
                    Exl3Epilogue::Sum,
                    arena.clone(),
                )
            }
        })
    };
    let bind = |dir: &Path| bind_split(dir, false);
    let mut decode_a16 = bind(&dirs[0])?;
    let mut decode_a8 = bind(&dirs[1])?;
    let mut prefill_ws_a8 = bind(&dirs[2])?;
    let mut split_prefill_ws_a8 = bind_split(&dirs[2], true)?;
    assert!(!decode_a16.fitq_ws_a8(), "A16 decode must not carry FITQ WS A8 contract");
    assert!(!decode_a8.fitq_ws_a8(), "A8 decode must not carry FITQ WS A8 contract");
    assert!(prefill_ws_a8.fitq_ws_a8(), "m256-a8 must bind FITQ WS A8 (`core_output_slot`)");

    let plane = |bytes: usize| Allocation::new(device, bytes, TEST);
    let hidden = GEOMETRY.hidden as usize;
    let topk = GEOMETRY.topk as usize;
    let wire = plane(WS_ROWS * (hidden + hidden / 32))?;
    let ids = plane(WS_ROWS * topk * 4)?;
    let route_weights = plane(WS_ROWS * topk * 4)?;
    let output = plane(WS_ROWS * hidden * 4)?;
    let inputs = [wire.buffer, ids.buffer, route_weights.buffer];

    // Clear any prior fixture launch records before exercising the launch guard.
    for handle in [&library, &decode_a16_mod, &decode_a8_mod, &a8_prefill_mod] {
        Fixture::take_exl3_launches(handle)?;
    }

    // 1) Partial layer 1 (`Backbone(14)`, cold expert 0) MUST reject FITQ WS A8 BEFORE native
    //    dispatch (zero wire decode, route prep, core, or sum launches recorded!).
    // SAFETY: live aligned device buffers covering `WS_ROWS` on idle startup stream.
    let err = device
        .run(|| unsafe {
            prefill_ws_a8.launch_rows_into(1, inputs, WS_ROWS, stream.raw, output.buffer, None)
        })
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("FITQ WS A8 prefill cannot launch on partial-residency layer")
            && err.contains("Backbone(14)"),
        "unexpected FITQ WS A8 partial-layer error: {err}"
    );
    assert!(
        Fixture::take_exl3_launches(&a8_prefill_mod)?.is_empty(),
        "FITQ WS A8 guard must reject before dispatching native route/core/sum kernels"
    );
    assert!(
        Fixture::take_exl3_launches(&library)?.is_empty(),
        "FITQ WS A8 guard must reject before dispatching native wire decode"
    );

    // 2) Same FITQ WS A8 execution still succeeds on complete layer 0 (`Backbone(4)`).
    // SAFETY: live aligned device buffers covering `WS_ROWS` on idle startup stream.
    device.run(|| unsafe {
        prefill_ws_a8.launch_rows_into(0, inputs, WS_ROWS, stream.raw, output.buffer, None)
    })?;
    stream.drain()?;
    let whole_a8_launches = Fixture::take_exl3_launches(&a8_prefill_mod)?;
    assert!(
        whole_a8_launches.iter().any(|l| l.kind == 'c')
            && whole_a8_launches.iter().any(|l| l.kind == 's'),
        "complete layer 4 must dispatch FITQ WS A8 core and sum: {whole_a8_launches:?}"
    );
    Fixture::take_exl3_launches(&library)?;

    // 2b) So does the partial layer where split prefill was admitted.
    // SAFETY: live aligned device buffers covering `WS_ROWS` on idle startup stream.
    device.run(|| unsafe {
        split_prefill_ws_a8.launch_rows_into(0, inputs, WS_ROWS, stream.raw, output.buffer, None)
    })?;
    stream.drain()?;
    let split_a8_launches = Fixture::take_exl3_launches(&a8_prefill_mod)?;
    assert!(
        split_a8_launches.iter().any(|l| l.kind == 'c') && split_a8_launches.iter().any(|l| l.kind == 's'),
        "partial layer 14 with split prefill must dispatch FITQ WS A8 core and sum: {split_a8_launches:?}"
    );
    Fixture::take_exl3_launches(&library)?;

    // 3) Same partial layer 1 (`Backbone(14)`, cold expert 0) still accepts BOTH A16 decode
    //    and A8 decode and dispatches their native core and sum kernels.
    for (label, exec, rows, handle) in [
        ("A16 decode", &mut decode_a16, 1usize, &decode_a16_mod),
        ("A8 decode", &mut decode_a8, 64usize, &decode_a8_mod),
    ] {
        // SAFETY: live aligned device buffers covering `rows` on idle startup stream.
        device.run(|| unsafe {
            exec.launch_rows_into(1, inputs, rows, stream.raw, output.buffer, None)
        })?;
        stream.drain()?;
        let launches = Fixture::take_exl3_launches(handle)?;
        assert!(
            launches.iter().any(|l| l.kind == 'c') && launches.iter().any(|l| l.kind == 's'),
            "{label} on partial layer 14 (cold expert 0) must dispatch core and sum: {launches:?}"
        );
    }

    // Keep module handles alive past execution drops.
    drop((decode_a16, decode_a8, prefill_ws_a8, arena, weights));
    drop((decode_a16_mod, decode_a8_mod, a8_prefill_mod));
    println!("{RAN}");
    Ok(())
}
