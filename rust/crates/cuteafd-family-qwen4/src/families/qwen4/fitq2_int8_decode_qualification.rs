//! Device check of INT8 decode (#1057): the serving engine's own programs, weights and scratch on the inputs of
//! `scripts/dev/qwen4_int8_decode_oracle.py`, which then compares every output with SparkInfer's CPU reference.
//! Compiled into the family test binary only.
use super::*;
use clap::Parser;

#[derive(Parser)]
struct Invocation {
    #[command(flatten)]
    engine: crate::families::qwen4::EngineArgs,
}

#[derive(serde::Deserialize)]
struct Case { rows: Vec<usize>, dense: Vec<(usize, String)>, routed: Vec<usize> }

#[test]
#[ignore = "requires an SM120 GPU, CUTEAFD_QWEN_INT8_ARGV (engine arguments) and CUTEAFD_QWEN_INT8_CASE (the oracle's directory)"]
fn int8_decode_device() -> Result<()> {
    let argv: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_QWEN_INT8_ARGV")?)?;
    let args = Invocation::try_parse_from(std::iter::once("int8-decode").chain(argv.iter().map(String::as_str)))?.engine;
    let dir = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN_INT8_CASE")?);
    let opened = crate::families::qwen4::open(&args)?;
    let fitq2 = opened.fitq2.as_deref().context("expected a FITQ 2.0 checkpoint")?;
    let request = fitq2.topology.decode;
    ensure!(request.core == Policy::Int8 && request.routed == Policy::Int8, "expected --exl3-decode int8, got {request}");
    opened.with_fitq2_moe_engine_media(&args, fitq2, None, || Ok(Default::default()), None, |engine| {
        engine.prepare_serving_workspaces()?;
        engine.int8_decode_case(&dir)
    })
}

impl Qwen4Engine<'_> {
    fn int8_decode_case(&self, dir: &std::path::Path) -> Result<()> {
        let case: Case = serde_json::from_slice(&std::fs::read(dir.join("case.json"))?)?;
        let most = *case.rows.iter().max().context("no row counts")?;
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let device = self.gdn_banks[0].device;
        let stream = self.execution_stream();
        let tag = Tag::workspace("test/int8-decode");
        let workspace = self.workspace_slot(0, true)?.borrow();
        let w = workspace.as_ref().context("decode workspace")?;
        let upload = |name: String, bytes: usize| -> Result<Allocation<'_>> {
            let data = std::fs::read(dir.join(&name))?;
            ensure!(data.len() == bytes, "{name}: {} bytes, expected {bytes}", data.len());
            let owner = Allocation::new(device, bytes, tag)?;
            self.library.copy_h2d(owner.buffer, &data)?;
            Ok(owner)
        };
        let save = |name: String, source: Buffer, bytes: usize| -> Result<()> {
            // SAFETY: the engine is idle; its one stream drains before the read.
            unsafe { self.library.cuda_stream_synchronize(stream)? };
            let mut data = vec![0u8; bytes];
            ensure!(bytes <= source.bytes, "{name}: {bytes} bytes of a {}-byte buffer", source.bytes);
            self.library.copy_d2h_quiescent(&mut data, Buffer { bytes, ..source })?;
            Ok(std::fs::write(dir.join(name), data)?)
        };
        for (layer, name) in &case.dense {
            let weights = self.weights.layers[*layer].trellis_projections().find(|(n, _)| n == name)
                .with_context(|| format!("layer {layer} has no {name}"))?.1;
            let [n, k] = weights.shape;
            let input = upload(format!("dense.k{k}.x.bin"), most * k * 2)?;
            let output = Allocation::new(device, most * n * 2, tag)?;
            for &rows in &case.rows {
                self.compact_linear(w, &self.weights.layers[*layer], name, input.buffer.ptr, output.buffer.ptr, rows)?;
                let (_, slot) = self.compact_slot(w)?;
                let scratch = &slot.projection()?.buffers;
                let accumulator = scratch.get("accumulator").or_else(|| scratch.get("static accumulator"))
                    .context("accumulator")?;
                let file = |what: &str| format!("dense.{layer}.{name}.m{rows}.{what}.bin");
                save(file("rotated"), scratch["rotated"], rows * k * 2)?;
                save(file("scales"), scratch["scales"], k / 128 * 2)?;
                save(file("core"), *accumulator, rows * n * 4)?;
                save(file("out"), output.buffer, rows * n * 2)?;
            }
        }
        let Some(Experts::Hybrid(experts)) = &self.experts else { anyhow::bail!("no routed experts") };
        let Some(LocalRouted::Whole(whole)) = &experts.local else { anyhow::bail!("expected one RTX holding every layer") };
        let shared = Allocation::new(device, most * h * 2, tag)?;
        self.library.copy_h2d(shared.buffer, &vec![0u8; most * h * 2])?;
        let output = Allocation::new(device, most * h * 2, tag)?;
        for layer in &case.routed {
            let x = upload(format!("routed.{layer}.x.bin"), most * h * 2)?;
            let ids = upload(format!("routed.{layer}.ids.bin"), most * topk * 4)?;
            let route_weights = upload(format!("routed.{layer}.weights.bin"), most * topk * 4)?;
            let routes = crate::shared::experts::rtx::Routes { ids: ids.buffer.ptr, weights: route_weights.buffer.ptr };
            for &rows in &case.rows {
                // SAFETY: the operands above cover `rows`, live until the drain in `save`, on the engine's one stream.
                unsafe { whole.enqueue_phase(UsagePhase::Decode, *layer, rows,
                    crate::shared::experts::rtx::ExpertInput::Bf16(x.buffer.ptr), routes, shared.buffer, output.buffer,
                    stream, &mut || panic!("routed INT8 decode aborted"))? };
                save(format!("routed.{layer}.m{rows}.out.bin"), output.buffer, rows * h * 2)?;
            }
        }
        println!("INT8 decode: {} dense projections and {} routed layers at rows {:?}", case.dense.len(),
            case.routed.len(), case.rows);
        Ok(())
    }
}
