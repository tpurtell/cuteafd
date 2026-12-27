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
    opened.with_fitq2_moe_engine_media(&args, fitq2, None, |_| Ok(Default::default()), None, |engine| {
        engine.prepare_serving_workspaces()?;
        engine.int8_decode_case(&dir)
    })
}

/// Every stacked INT8 decode launch of the checkpoint (#1119) against its matrices launched one by one, plain and as a
/// replayed graph.
#[test]
#[ignore = "requires an SM120 GPU and CUTEAFD_QWEN_INT8_ARGV (engine arguments)"]
fn stacked_int8_decode_device() -> Result<()> {
    let argv: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_QWEN_INT8_ARGV")?)?;
    let args = Invocation::try_parse_from(std::iter::once("int8-decode").chain(argv.iter().map(String::as_str)))?.engine;
    let opened = crate::families::qwen4::open(&args)?;
    let fitq2 = opened.fitq2.as_deref().context("expected a FITQ 2.0 checkpoint")?;
    ensure!(fitq2.topology.decode.core == Policy::Int8, "expected --exl3-decode int8, got {}", fitq2.topology.decode);
    opened.with_fitq2_moe_engine_media(&args, fitq2, None, |_| Ok(Default::default()), None, |engine| {
        engine.prepare_serving_workspaces()?;
        engine.stacked_int8_decode_case(&[1, 2, 4, 7, 8, 9, 16, 17, 32, 33, 64])
    })
}

/// `bytes` of BF16 values in +-[0.25, 1), another set for every `seed`.
fn bf16_noise(bytes: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..bytes / 2).flat_map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bits = (state >> 40) as u16;
        // Sign, exponent of 0.25 or 0.5, seven mantissa bits.
        ((bits & 0x8000) | (0x3e80 + (bits & 0x80)) | (bits & 0x7f)).to_le_bytes()
    }).collect()
}

impl Qwen4Engine<'_> {
    fn stacked_int8_decode_case(&self, counts: &[usize]) -> Result<()> {
        let device = self.gdn_banks[0].device;
        let (stream, tag) = (self.execution_stream(), Tag::workspace("test/int8-decode-stack"));
        let workspace = self.workspace_slot(0, true)?.borrow();
        let w = workspace.as_ref().context("decode workspace")?;
        let most = *counts.iter().max().context("no row counts")?;
        let (rank, slot) = self.compact_slot(w)?;
        let planes = &slot.projection()?.buffers;
        // SAFETY (all four): the engine is idle and this is its one stream, drained before every host access.
        let drain = || unsafe { self.library.cuda_stream_synchronize(stream) };
        let read = |source: Buffer, bytes: usize| -> Result<Vec<u8>> {
            drain()?;
            let mut data = vec![0u8; bytes];
            self.library.copy_d2h_quiescent(&mut data, Buffer { bytes, ..source })?;
            Ok(data)
        };
        let input = Allocation::new(device, most * self.cfg.hidden * 2, tag)?;
        let mut groups = 0;
        for (index, layer) in self.weights.layers.iter().enumerate() {
            for group in A8_STACKS {
                if !group.iter().all(|(name, _)| layer.trellis_projections().any(|(n, _)| n == *name)) { continue; }
                let (stack, matrices) = Self::layer_stack(rank, layer, group)
                    .with_context(|| format!("layer {index}: {} runs its matrices one by one", group[0].0))?;
                let (k, n) = (stack.key().input(), stack.key().output());
                let output = Allocation::new(device, most * n * 2, tag)?;
                let alone = matrices.iter().map(|m| Allocation::new(device, most * m.shape[0] * 2, tag)).collect::<Result<Vec<_>, _>>()?;
                for &rows in counts {
                    let x = Buffer { bytes: rows * k * 2, ..input.buffer };
                    // Fresh input rows, and nothing useful left in the planes the launch writes.
                    let prepare = |seed: usize| -> Result<()> {
                        drain()?;
                        self.library.copy_h2d(x, &bf16_noise(x.bytes, (index * 1000 + rows * 10 + seed) as u64))?;
                        for plane in ["a8", "accumulator"] {
                            let plane = *planes.get(plane).with_context(|| format!("no {plane} plane"))?;
                            self.library.copy_h2d(plane, &vec![0xa5 ^ seed as u8; plane.bytes])?;
                        }
                        Ok(self.library.copy_h2d(output.buffer, &vec![0xff; output.buffer.bytes])?)
                    };
                    let expected = || -> Result<Vec<u8>> {
                        for ((name, _), out) in group.iter().zip(&alone) {
                            self.compact_linear(w, layer, name, x.ptr, out.buffer.ptr, rows)?;
                        }
                        let parts = matrices.iter().zip(&alone).map(|(m, out)| read(out.buffer, rows * m.shape[0] * 2)).collect::<Result<Vec<_>>>()?;
                        Ok((0..rows).flat_map(|row| matrices.iter().zip(&parts)
                            .flat_map(move |(m, part)| part[row * m.shape[0] * 2..(row + 1) * m.shape[0] * 2].iter().copied())).collect())
                    };
                    let launch = || self.compact_stacked(w, layer, group, x.ptr, output.buffer, rows);
                    prepare(0)?;
                    let want = expected()?;
                    prepare(0)?;
                    ensure!(launch()?, "nothing launched");
                    ensure!(read(output.buffer, rows * n * 2)? == want, "layer {index} {} at {rows} rows differs", group[0].0);
                    // SAFETY: the segment only launches on this stream, and every operand outlives the graph.
                    unsafe { self.library.cuda_graph_begin_capture(stream)? };
                    let captured = launch();
                    let graph = unsafe { self.library.cuda_graph_end_capture_for_test(stream) }?;
                    let replayed = (|| -> Result<()> {
                        captured?;
                        for seed in 1..4 {
                            prepare(seed)?;
                            let want = expected()?;
                            prepare(seed)?;
                            unsafe { self.library.cuda_graph_launch(graph, stream)? };
                            ensure!(read(output.buffer, rows * n * 2)? == want,
                                "layer {index} {} at {rows} rows: replay {seed} differs", group[0].0);
                        }
                        Ok(())
                    })();
                    drain()?;
                    unsafe { self.library.cuda_graph_exec_destroy(graph)? };
                    replayed?;
                }
                groups += 1;
            }
        }
        ensure!(groups > 0, "no layer has a stacked group");
        println!("stacked INT8 decode: {groups} groups, the same bytes at rows {counts:?}, plain and in replayed graphs");
        Ok(())
    }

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
                let (rank, slot) = self.compact_slot(w)?;
                let scratch = &slot.projection()?.buffers;
                let accumulator = scratch.get("accumulator").or_else(|| scratch.get("static accumulator"))
                    .context("accumulator")?;
                let file = |what: &str| format!("dense.{layer}.{name}.m{rows}.{what}.bin");
                save(file("core"), *accumulator, rows * n * 4)?;
                save(file("out"), output.buffer, rows * n * 2)?;
                // The INT8 input step quantizes its rotated rows in registers; the 16-bit one writes the same rows.
                let Backend::Trellis(projections) = &rank.backend else { anyhow::bail!("expected a trellis core") };
                projections[&key(weights)].local_from(rows, self.buffer(input.buffer.ptr, rows * k * 2), weights,
                    slot.projection()?, InputStep::Rotate, DispatchStep::Prefill, output.buffer, None, stream)?;
                save(file("rotated"), scratch["rotated"], rows * k * 2)?;
                save(file("scales"), scratch["scales"], k / 128 * 2)?;
            }
        }
        // As the engine launches a layer: one input step for the matrices of one input. Each result is the matrix's alone.
        for layer in case.dense.iter().map(|(layer, _)| *layer).collect::<std::collections::BTreeSet<_>>() {
            let weights = &self.weights.layers[layer];
            let shapes = weights.trellis_projections().map(|(name, w)| (name.to_string(), w.shape)).collect::<BTreeMap<_, _>>();
            for group in SAME_INPUT.iter().filter(|group| shapes.contains_key(group[0])) {
                let k = shapes[group[0]][1];
                let input = upload(format!("dense.k{k}.x.bin"), most * k * 2)?;
                let planes = || group.iter().map(|name| Allocation::new(device, most * shapes[*name][0] * 2, tag)).collect::<Result<Vec<_>, _>>();
                let (alone, shared) = (planes()?, planes()?);
                for &rows in &case.rows {
                    for (name, output) in group.iter().zip(&alone) {
                        self.compact_linear(w, weights, name, input.buffer.ptr, output.buffer.ptr, rows)?;
                    }
                    let matrices = group.iter().zip(&shared).map(|(&name, output)| (name, output.buffer.ptr)).collect::<Vec<_>>();
                    self.compact_linears(w, weights, &matrices, input.buffer.ptr, rows)?;
                    // SAFETY: the engine is idle; its one stream drains before the reads.
                    unsafe { self.library.cuda_stream_synchronize(stream)? };
                    for ((name, alone), shared) in group.iter().zip(&alone).zip(&shared) {
                        let bytes = rows * shapes[*name][0] * 2;
                        let [mut a, mut b] = [vec![0u8; bytes], vec![0u8; bytes]];
                        self.library.copy_d2h_quiescent(&mut a, Buffer { bytes, ..alone.buffer })?;
                        self.library.copy_d2h_quiescent(&mut b, Buffer { bytes, ..shared.buffer })?;
                        ensure!(a == b, "layer {layer} {name} at {rows} rows differs behind a shared input step");
                    }
                }
                println!("layer {layer} {group:?}: the same bytes with one input step");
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
