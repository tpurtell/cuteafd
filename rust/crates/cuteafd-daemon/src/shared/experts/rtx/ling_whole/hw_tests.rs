//! Ling #505 C3 hardware owner gate: the one-RTX FP8 dual-class whole owner on
//! the real routed experts of layers 63 (once0), 64 and 71 (post10), loaded
//! from the authenticated RTX role kit, against the same-format oracle.
use super::*;
use crate::shared::experts::ling_hw::{self, Mode, ROW_BYTES, TOPK};
use crate::shared::memory::device::Stream;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::plan::experts::{ling_bank_recipe, LingHome};

#[test]
#[ignore = "requires an SM120 GPU (CUTEAFD_LING_DEVICE), CUTEAFD_NATIVE_LIB, CUTEAFD_LING_FP8_SNAPSHOT \
    (inclusionAI/Ling-3.2-flash), CUTEAFD_LING_PROGRAMS (PROGRAMS.json beside ling3/rtx/kit.json) and \
    CUTEAFD_LING_ORACLE (scripts/dev/ling505_owner_oracle.py); CUTEAFD_LING_REPORT collects JSON"]
fn ling_fp8_whole_owner_real_layers_match_oracle_and_are_batch_invariant() -> Result<()> {
    let snapshot = ling_hw::env_path("CUTEAFD_LING_FP8_SNAPSHOT")?;
    let programs = ling_hw::env_path("CUTEAFD_LING_PROGRAMS")?;
    let oracle = ling_hw::Oracle::open(&ling_hw::env_path("CUTEAFD_LING_ORACLE")?)?;
    let id: i32 = ling_hw::env("CUTEAFD_LING_DEVICE")?.parse()?;
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|g| anyhow::anyhow!("process geometry already {g:?}"))?;
    // SAFETY: this opt-in test loads only the operator-selected native library.
    let library = unsafe { NativeLibrary::load(ling_hw::env("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(id)?;
    let device = Device { library: &library, id };
    let baseline = ling_hw::Baseline::take(&library, id)?;
    let cfg = ling_hw::config(&snapshot)?;
    let other = ling_hw::other_layers(&cfg);
    let recipe = ling_bank_recipe(&cfg, LingRoutedFormat::Fp8, LingHome { world: 1, layers: &ling_hw::LAYERS },
        LingHome { world: 1, layers: &other })?;
    let banks = &recipe.ranks(LingRoutedRole::Rtx)[0];
    let store = LingBankStore::open(&programs, LingRoutedRole::Rtx, banks)?;
    let kit = store.kit().digest().to_owned();
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    let tensors = catalog.fp8().context("Ling FP8 catalog")?;
    let mut records = Vec::new();
    {
        let budget = library.cuda_allocatable_memory_info()?.0;
        // SAFETY: the kit is the operator-selected release share.
        let code = unsafe { LingWholeCode::load(device, &store, banks)? };
        let mut whole = LingWhole::load(code, tensors, budget)?;
        ensure!(whole.layers() == ling_hw::LAYERS, "owner layers {:?}", whole.layers());
        let stream = Stream::new(device)?;
        let input = Allocation::new(device, ROWS * ROW_BYTES, Tag::workspace("test/ling-input"))?;
        let ids = Allocation::new(device, ROWS * TOPK * 4, Tag::workspace("test/ling-ids"))?;
        let weights = Allocation::new(device, ROWS * TOPK * 4, Tag::workspace("test/ling-weights"))?;
        let routes = Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr };
        let stage = |rows: &ling_hw::Rows, first: usize, n: usize| -> Result<()> {
            library.copy_h2d(input.buffer, rows.x(first, n))?;
            library.copy_h2d(ids.buffer, &rows.ids_bytes(first, n))?;
            library.copy_h2d(weights.buffer, &rows.weight_bytes(first, n))
        };
        // First use of each class package, outside any capture.
        stage(&oracle.rows(63)?, 0, ROWS)?;
        // SAFETY: ROWS initialized rows of a once0 layer; the stream is idle.
        unsafe { whole.prime(ExpertInput::Bf16(input.buffer.ptr), routes, stream.raw)? };
        let poison = vec![0xffu8; ROWS * ROW_BYTES];
        for layer in ling_hw::LAYERS {
            let rows = oracle.rows(layer)?;
            let bank = whole.bank(layer)?;
            let mut run = |first: usize, n: usize, mode: Mode| -> Result<Vec<u8>> {
                stage(&rows, first, n)?;
                library.copy_h2d(whole.output.buffer, &poison[..n * ROW_BYTES])?;
                let operands = (ExpertInput::Bf16(input.buffer.ptr), routes);
                match mode {
                    // SAFETY: staged operands stay unchanged until the drain below.
                    Mode::Eager => unsafe {
                        whole.enqueue(layer, n, operands.0, operands.1, stream.raw, &mut || {})?;
                    },
                    Mode::Graph => unsafe {
                        library.cuda_graph_begin_capture(stream.raw)?;
                        let launched = whole.run(layer, n, operands.0, operands.1, stream.raw);
                        let exec = library.cuda_graph_end_capture_for_test(stream.raw)?;
                        launched?;
                        library.copy_h2d(whole.output.buffer, &poison[..n * ROW_BYTES])?;
                        let replay = library.cuda_graph_launch(exec, stream.raw).and_then(|_| stream.drain());
                        library.cuda_graph_exec_destroy(exec)?;
                        replay?;
                    },
                }
                stream.drain()?;
                let mut out = vec![0u8; n * ROW_BYTES];
                stream.copy_d2h(&mut out, whole.output.buffer)?;
                Ok(out)
            };
            let (output, invariance) = ling_hw::sweep(ROWS, &mut run)?;
            let numerics = ling_hw::metrics(&ling_hw::bf16_values(&output),
                &oracle.reference(&format!("fp8/{layer}/out"))?)?;
            records.push(serde_json::json!({"gate": "ling505-c3-fp8-whole", "layer": layer,
                "class": banks.layer(layer).context("bank")?.key.class().tag(), "bank": bank,
                "kit": kit, "oracle": oracle.sha256, "device": id, "stripe": ROWS,
                "invariance": invariance, "bar2": numerics}));
            ling_hw::report(records.last().unwrap())?;
        }
        baseline.sample_live();
        drop(input); drop(ids); drop(weights);
        stream.destroy()?;
    }
    drop(store);
    let teardown = baseline.teardown(&library)?;
    ling_hw::report(&serde_json::json!({"gate": "ling505-c3-fp8-whole", "teardown": teardown}))?;
    for record in &records {
        ensure!(record["bar2"]["pass"] == true, "bar 2 failed: {record}");
        for mode in ["eager", "graph"] {
            ensure!(record["invariance"][mode]["rows_mismatched"] == 0, "byte invariance failed: {record}");
        }
    }
    Ok(())
}
