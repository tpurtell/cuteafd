//! Device check of the FITQ 2.0 slot programs (#1053): one layer of a real Qwen4 MoE checkpoint, staged by the
//! engine's own plan and mount, through the exported programs, their manifests and shared workspaces. It runs on
//! an RTX card and on a Spark. `scripts/dev/fitq2_slot_oracle.py` writes the inputs and compares every output.
use super::*;
use crate::shared::experts::exl3::fitq2::{mount_fitq2_layers, mount_fitq2_spark_layers, residency_for_fitq2_layer};
use crate::shared::memory::device::{Device, Stream};
use cuteafd_loader_placement::{plan::checkpoint::{CheckpointView, CoreView}, V41Exl3Layer};
use cuteafd_loader_qwen4::families::qwen4::fitq2::{
    plan_qwen4_routed_layer_staging, Qwen4Fitq2Catalog, Qwen4Fitq2RankPartition};

#[derive(serde::Deserialize)]
struct Case { layer: usize, world: usize, rank: usize, most: usize, runs: Vec<(String, Vec<usize>)> }

#[test]
#[ignore = "requires an SM120 or SM121 GPU, CUTEAFD_NATIVE_LIB, CUTEAFD_FITQ2_SNAPSHOT (Qwen4 MoE), CUTEAFD_FITQ2_LAYOUT \
    (a slot package's layout directory) and CUTEAFD_FITQ2_CASE (the oracle's directory)"]
fn fitq2_slot_programs_device() -> Result<()> {
    let path = |name: &str| std::env::var_os(name).map(PathBuf::from).with_context(|| format!("{name} is not set"));
    let (dir, layout) = (path("CUTEAFD_FITQ2_CASE")?, path("CUTEAFD_FITQ2_LAYOUT")?);
    let case: Case = serde_json::from_slice(&std::fs::read(dir.join("case.json"))?)?;
    let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
    cuteafd_core::set_expert_geometry(geometry).map_err(|set| anyhow::anyhow!("expert geometry already {set:?}"))?;
    let (hidden, topk) = (geometry.hidden as usize, geometry.topk as usize);
    let (width, experts) = (geometry.intermediate as usize / case.world, geometry.experts as usize);
    // SAFETY: this opt-in test loads only operator-selected build artifacts.
    let library = unsafe { NativeLibrary::load(path("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(0)?;
    let device = Device { library: &library, id: 0 };
    let manifests = case.runs.iter().map(|(program, _)| -> Result<serde_json::Value> {
        Ok(serde_json::from_slice(&std::fs::read(layout.join(program).join("v41_exl3.json"))?)?)
    }).collect::<Result<Vec<_>>>()?;
    let order = serde_json::from_value(manifests[0]["fitq2_slots"]["tile_order"].clone())?;
    let spark = manifests[0]["gpu"] == "sm121";

    let view = CheckpointView::select(&path("CUTEAFD_FITQ2_SNAPSHOT")?, CoreView::Original)?;
    let catalog = Qwen4Fitq2Catalog::open(&view)?;
    let part = Qwen4Fitq2RankPartition { rank: case.rank, ep_world: 1, ep_rank: 0, tp_world: case.world,
        tp_rank: case.rank, width, intermediate_start: case.rank * width, expert_count: experts,
        compiled_experts: experts, layout_name: format!("tp{}-rank{}", case.world, case.rank) };
    let staged = plan_qwen4_routed_layer_staging(&view, &catalog, case.layer, &part, spark, true, order)?;
    let residency = residency_for_fitq2_layer(V41Exl3Layer::Backbone(case.layer), &staged)?;
    println!("layer {} codes {:?} counts {:?}", case.layer, residency.tiers, residency.projection_counts);
    let mount = if spark { mount_fitq2_spark_layers } else { mount_fitq2_layers };
    let weights = Rc::new(mount(device, &view, vec![(staged, residency)], 0, usize::MAX)?);

    let programs = case.runs.iter().map(|(program, _)| layout.join(program)).collect::<Vec<_>>();
    // One workspace holds one program per row capacity, as in the engine: each program joins the first set that has
    // none of its capacity yet.
    let mut sets = Vec::<BTreeMap<u64, usize>>::new();
    let mut set_of = Vec::new();
    for (index, manifest) in manifests.iter().enumerate() {
        let capacity = manifest["capacity"].as_u64().context("capacity")?;
        let set = sets.iter().position(|set| !set.contains_key(&capacity)).unwrap_or(sets.len());
        if set == sets.len() { sets.push(BTreeMap::new()); }
        sets[set].insert(capacity, index);
        set_of.push(set);
    }
    let workspaces = sets.iter().map(|set| Exl3Workspace::new(&library,
        &set.values().map(|&index| programs[index].clone()).collect::<Vec<_>>(), Exl3InputFormat::Bf16, Exl3Epilogue::Sum))
        .collect::<Result<Vec<_>>>()?;
    let stream = Stream::new(device)?;
    let upload = |name: &str, bytes: usize| -> Result<DeviceAllocation<'_>> {
        let data = std::fs::read(dir.join(name))?;
        ensure!(data.len() == bytes, "{name}: {} bytes, expected {bytes}", data.len());
        let owner = DeviceAllocation::new(&library, bytes, crate::shared::memory::TEST)?;
        library.copy_h2d(owner.buffer, &data)?;
        Ok(owner)
    };
    let inputs = [upload("x.bin", case.most * hidden * 2)?, upload("ids.bin", case.most * topk * 4)?,
        upload("weights.bin", case.most * topk * 4)?];
    let output = DeviceAllocation::new(&library, case.most * hidden * 4, crate::shared::memory::TEST)?;
    let read = |source: CuteafdDeviceBuffer, bytes: usize| -> Result<Vec<u8>> {
        ensure!(bytes <= source.bytes, "{bytes} bytes of a {}-byte buffer", source.bytes);
        stream.drain()?;
        let mut data = vec![0u8; bytes];
        library.copy_d2h_quiescent(&mut data, CuteafdDeviceBuffer { bytes, ..source })?;
        Ok(data)
    };
    // SAFETY: trusted exports; every program runs on `stream`, so users of a workspace serialize.
    let mut executions = programs.iter().zip(&set_of).map(|(program, &set)| unsafe { Exl3Execution::with_shared_workspace(&library,
        weights.clone(), program, Exl3InputFormat::Bf16, Exl3Epilogue::Sum, Some(workspaces[set].clone())) })
        .collect::<Result<Vec<_>>>()?;
    let mut shifts = BTreeMap::new();
    // The second pass runs every program again, in reverse, over whatever the others left in the workspace.
    for pass in 0..2 {
        let mut turns = (0..case.runs.len()).collect::<Vec<_>>();
        if pass == 1 { turns.reverse(); }
        for index in turns {
            let (program, rows) = &case.runs[index];
            let execution = &mut executions[index];
            for &rows in rows {
                library.copy_h2d(output.buffer, &vec![0xffu8; case.most * hidden * 4])?;
                // SAFETY: inputs and output cover `rows`, stay live past the drain in `read` and do not overlap.
                unsafe { execution.launch_layer_into(0, inputs.each_ref().map(|input| input.buffer), rows, stream.raw,
                    output.buffer)?; }
                let bytes = rows * hidden * execution.output_element_bytes();
                let data = read(output.buffer, case.most * hidden * 4)?;
                ensure!(data[bytes..].iter().all(|&byte| byte == 0xff), "{program} rows {rows}: wrote past its output");
                let file = dir.join(format!("{program}.m{rows}.out.bin"));
                if pass == 1 {
                    ensure!(std::fs::read(&file)? == data[..bytes], "{program} rows {rows}: the second pass differs");
                    continue;
                }
                std::fs::write(&file, &data[..bytes])?;
                if let Some(at) = manifests[index]["objects"][0]["scalar_slots"].as_array().context("scalar slots")?
                    .iter().position(|name| name == "accum_shift") {
                    shifts.insert(program.clone(), execution.layers[0].as_ref().context("empty layer")?.core.scalars[at]);
                    let stride = manifests[index]["fitq_ws_a8"]["activated_stride_bytes"].as_u64().context("stride")?;
                    let activated = workspaces[set_of[index]].buffer("activated").context("activated buffer")?;
                    std::fs::write(dir.join(format!("{program}.m{rows}.activated.bin")),
                        read(activated, rows * topk * stride as usize)?)?;
                }
            }
        }
    }
    std::fs::write(dir.join("shifts.json"), serde_json::to_vec(&shifts)?)?;
    println!("{} slot programs ran twice, workspaces {:?} bytes", programs.len(),
        workspaces.iter().map(|workspace| workspace.bytes()).collect::<Vec<_>>());
    Ok(())
}
