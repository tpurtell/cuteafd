//! Ling #505 C3 hardware owner gate: the Spark EXL3 class-bank worker
//! (`Exl3Worker::with_banks`, fixed m80 once0/post10 banks from the Spark role
//! kit) on the real K4 MUL1 experts of layers 63, 64 and 71 at one TP rank,
//! against the same-format F64 oracle of that rank's routed partial.
use super::*;
use crate::shared::experts::{layer::ExpertLayer, ling_banks::LingBankStore,
    ling_hw::{self, Mode, ROW_BYTES, TOPK}};
use cuteafd_loader::{families::ling3::routed::{LingRoutedFormat, LingRoutedRole},
    plan::experts::{ling_bank_recipe, LingHome}};
use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
    ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2SourceKind};

/// Rows per launch: the Spark owner brick (`families::ling3::experts::SPARK_ROWS`).
const STRIPE: usize = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY;

#[test]
#[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB, CUTEAFD_LING_K4_SNAPSHOT (Ling-3.2-flash-EXL3-K4), \
    CUTEAFD_LING_PROGRAMS (PROGRAMS.json with ling3_spark banks), CUTEAFD_LING_ORACLE \
    (scripts/dev/ling505_owner_oracle.py), CUTEAFD_LING_WORLD and CUTEAFD_LING_RANK; CUTEAFD_LING_REPORT collects JSON"]
fn ling_exl3_bank_worker_real_layers_match_oracle_and_are_batch_invariant() -> Result<()> {
    let snapshot = ling_hw::env_path("CUTEAFD_LING_K4_SNAPSHOT")?;
    let programs = ling_hw::env_path("CUTEAFD_LING_PROGRAMS")?;
    let oracle = ling_hw::Oracle::open(&ling_hw::env_path("CUTEAFD_LING_ORACLE")?)?;
    let world: usize = ling_hw::env("CUTEAFD_LING_WORLD")?.parse()?;
    let rank: usize = ling_hw::env("CUTEAFD_LING_RANK")?.parse()?;
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|g| anyhow::anyhow!("process geometry already {g:?}"))?;
    // SAFETY: this opt-in test loads only the operator-selected native library.
    let library = unsafe { NativeLibrary::load(ling_hw::env("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(0)?;
    let baseline = ling_hw::Baseline::take(&library, 0)?;
    let cfg = ling_hw::config(&snapshot)?;
    let other = ling_hw::other_layers(&cfg);
    let recipe = ling_bank_recipe(&cfg, LingRoutedFormat::Exl3K45Mul1, LingHome { world: 1, layers: &other },
        LingHome { world, layers: &ling_hw::LAYERS })?;
    let banks = recipe.ranks(LingRoutedRole::Spark).get(rank).context("rank outside the world")?;
    let store = LingBankStore::open(&programs, LingRoutedRole::Spark, banks)?;
    let kit = store.kit().digest().to_owned();
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    let mut records = Vec::new();
    {
        let weights = Rc::new(ling_hw::LAYERS.iter().map(|&layer| Exl3Weights::load(&library, &catalog,
            ExpertLayer::BackboneExl3Tp { layer, rank, world }, usize::MAX)).collect::<Result<Vec<_>>>()?);
        let modules = Exl3Worker::warm_banks(&library, banks, &store)?;
        let budget = library.cuda_allocatable_memory_info()?.0;
        let prefill = Exl3Worker::with_banks(&library, weights.clone(), banks, &store, STRIPE, STRIPE as u32, budget, &modules)?;
        let budget = library.cuda_allocatable_memory_info()?.0;
        let mut worker = Exl3Worker::with_banks(&library, weights, banks, &store, STRIPE, STRIPE as u32, budget, &modules)?;
        assert!(modules.iter().all(|m| Rc::strong_count(&m[&80]) == 3));
        drop(prefill);
        assert!(modules.iter().all(|m| Rc::strong_count(&m[&80]) == 2));
        drop(modules); // The remaining worker must keep both banks live through the oracle run.
        ensure!(worker.capacity == STRIPE, "Ling bank worker capacity {}", worker.capacity);
        let mut exchange = HostExpertExchange::new(STRIPE as u32)?;
        let poison = vec![0xffu8; STRIPE * ROW_BYTES];
        let mut sequence = 0u64;
        for (index, layer) in ling_hw::LAYERS.into_iter().enumerate() {
            let rows = oracle.rows(layer)?;
            let binding = *banks.layer(layer).context("bank binding")?;
            let slice = binding.slice;
            worker.bind_layer(index)?;
            let mut run = |first: usize, n: usize, mode: Mode| -> Result<Vec<u8>> {
                sequence += 1;
                let request = ExpertProtocolV2Request::new(sequence, 1, layer as u32, ling_hw::HIDDEN as u32,
                    ExpertV2Dtype::Bf16,
                    (0..n as u32).map(|row| ExpertProtocolV2RowDescriptor { row_id: u64::from(row),
                        source_kind: ExpertV2SourceKind::Decode, source_request_id: sequence,
                        token_position: (first + row as usize) as u64, route_offset: row * TOPK as u32,
                        route_count: TOPK as u32 }).collect(),
                    (0..n * TOPK).map(|route| ExpertProtocolV2RouteEntry { row_index: (route / TOPK) as u32,
                        expert_id: rows.ids[first * TOPK + route] as u32,
                        gate_weight: rows.weights[first * TOPK + route] }).collect(),
                    rows.x(first, n).to_vec());
                let mut request = request?;
                request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                let frame = request.encode()?;
                let parsed = BackboneRequest::parse(&frame, STRIPE as u32)?;
                exchange.partials[..n * ROW_BYTES].fill(0xff);
                let executor = worker.executor_id;
                worker.execute(&parsed, executor, &mut exchange, None, None)?;
                if mode == Mode::Eager {
                    return Ok(exchange.partials[..n * ROW_BYTES].to_vec());
                }
                // Graph: the same bank execution over the operands the eager
                // call left in the worker's inputs, captured and replayed.
                let (selected, local) = worker.selection.select(worker.layer, n,
                    worker.executions.iter().map(|e| e.capacity()))?;
                let inputs = [worker.inputs[0].buffer, worker.inputs[1].buffer, worker.inputs[2].buffer];
                let stream = worker.stream.raw;
                // SAFETY: the worker's inputs, weights and workspace outlive the replay drained below.
                unsafe {
                    library.cuda_graph_begin_capture(stream)?;
                    let launched = worker.executions[selected].launch_layer(local, inputs, n, stream);
                    let exec = library.cuda_graph_end_capture_for_test(stream)?;
                    let output = launched?;
                    library.copy_h2d(output, &poison[..n * ROW_BYTES])?;
                    let replay = library.cuda_graph_launch(exec, stream)
                        .and_then(|_| library.cuda_stream_synchronize(stream));
                    library.cuda_graph_exec_destroy(exec)?;
                    replay?;
                    let mut out = vec![0u8; n * ROW_BYTES];
                    worker.stream.copy_d2h(&mut out, output)?;
                    Ok(out)
                }
            };
            let (output, invariance) = ling_hw::sweep(STRIPE, &mut run)?;
            let reference = format!("exl3/{layer}/w{}r{}", slice.width, slice.first / slice.width);
            let numerics = ling_hw::metrics(&ling_hw::bf16_values(&output), &oracle.reference(&reference)?)?;
            records.push(serde_json::json!({"gate": "ling505-c3-exl3-banks", "layer": layer, "world": world,
                "rank": rank, "class": binding.key.class().tag(), "slice": [slice.first, slice.width],
                "bank": binding.bank_index, "oracle_tensor": reference, "kit": kit, "oracle": oracle.sha256,
                "stripe": STRIPE, "invariance": invariance, "bar2": numerics}));
            ling_hw::report(records.last().unwrap())?;
        }
        baseline.sample_live();
        drop(worker);
    }
    drop(catalog);
    drop(store);
    let teardown = baseline.teardown(&library)?;
    ling_hw::report(&serde_json::json!({"gate": "ling505-c3-exl3-banks", "world": world, "rank": rank,
        "teardown": teardown}))?;
    for record in &records {
        ensure!(record["bar2"]["pass"] == true, "bar 2 failed: {record}");
        for mode in ["eager", "graph"] {
            ensure!(record["invariance"][mode]["rows_mismatched"] == 0, "byte invariance failed: {record}");
        }
    }
    Ok(())
}
