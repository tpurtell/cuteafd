//! Real-GPU check that graphs with one shape but different kernel functions
//! never donate to each other (#68). Kernel arguments and launch extents are
//! deliberately outside the signature, so only the function handle can
//! separate such graphs. Proves nothing about quality, speed or any KV record.
use super::*;
use super::super::device::{snapshots, Basis, Cycle, Preference, Site};
use super::super::{begin_capture, launch, GraphOwner};
use crate::shared::memory::{DeviceAllocation, LoadStream, TEST};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use cuteafd_ffi::test_support::{load_sealed_library, CaptureInspector, CapturedGraph};
use cuteafd_ffi::{GraphSource, NativeLibrary};
use std::ffi::c_void;

/// Both decode the same K6 payload and differ only in their codebook.
const PAIR: [&str; 2] = ["dense_trellis_k6_trellis_glmf_kv_a_mcg", "dense_trellis_k6_trellis_glmf_kv_a_mul1"];
const POINTERS: [&str; 5] = ["rotated_inputs", "payload", "input_block_scales", "partial", "output"];
/// The nearest published relative of an integer-KV launch. Its shared memory
/// differs, so it is compared and reported but is not the controlled pair.
const READERS: [&str; 2] = ["glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m64_bf16"];
const READER_POINTERS: [&str; 6] = ["q", "kv_cache", "indices", "lengths", "out", "scratch"];
const K: usize = 4096;
const N: usize = 512;
const SPLITS: usize = 4;
/// Rows above this take the prefill route, which has no partials.
const MAX_ROWS: usize = 129;
/// Production refuses graphs of at most two nodes.
const LAUNCHES: usize = 3;
const RESERVE: u64 = 1 << 30;

/// One operand set. Every buffer is distinct, so two sets share no pointer.
struct Operands<'a> {
    rows: usize,
    _input: DeviceAllocation<'a>,
    buffers: [DeviceAllocation<'a>; 5],
}

impl<'a> Operands<'a> {
    fn new(library: &'a NativeLibrary, rows: usize, seed: u64) -> Result<Self> {
        ensure!(rows <= MAX_ROWS, "this test only sizes decode-route partials");
        let mut state = seed;
        let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        // Finite, nonzero BF16 and F16 values of both signs; any payload bits decode.
        let input: Vec<u8> = (0..rows * K).flat_map(|_| {
            let bits = next();
            (0x3f00 | (bits as u16 & 0xff) | ((bits >> 16) as u16 & 0x8000)).to_le_bytes()
        }).collect();
        let scales: Vec<u8> = (0..K / 128).flat_map(|_| (0x3c00 | (next() as u16 & 0x3ff)).to_le_bytes()).collect();
        let payload: Vec<u8> = (0..K * N * 6 / 8).map(|_| next() as u8).collect();
        let allocate = |bytes| DeviceAllocation::new(library, bytes, TEST);
        let values = allocate(input.len())?;
        library.copy_h2d(values.buffer, &input)?;
        let buffers = [allocate(8)?, allocate(payload.len())?, allocate(scales.len())?,
            allocate(MAX_ROWS * SPLITS * N * 4)?, allocate(MAX_ROWS * N * 4)?];
        library.copy_h2d(buffers[0].buffer, &(values.buffer.ptr as u64).to_le_bytes())?;
        library.copy_h2d(buffers[1].buffer, &payload)?;
        library.copy_h2d(buffers[2].buffer, &scales)?;
        Ok(Self { rows, _input: values, buffers })
    }

    fn pointers(&self) -> [*mut c_void; 5] { std::array::from_fn(|index| self.buffers[index].buffer.ptr) }
}

/// What one graph runs: a program on one operand set.
#[derive(Clone, Copy)]
struct Work<'t, 'p, 'a> { name: &'static str, program: &'t Program<'p>, operands: &'t Operands<'a> }

struct Gpu<'a> { library: &'a NativeLibrary, stream: &'a LoadStream<'a>, inspector: CaptureInspector, ctas: i32 }

impl<'a> Gpu<'a> {
    fn enqueue(&self, work: Work) -> Result<()> {
        // SAFETY: every operand has the manifest extent for these rows and
        // outlives the stream, which is drained before anything is released.
        unsafe { work.program.launch(&work.operands.pointers(), &[Scalar::I32(work.operands.rows as i32),
            Scalar::I32(0), Scalar::I32(self.ctas)], self.stream.raw) }
    }

    /// Overwrite the output with a pattern, run `submit` and return the output,
    /// so stale output can never pass as a result.
    fn output(&self, work: Work, submit: impl FnOnce() -> Result<()>) -> Result<Vec<u8>> {
        let buffer = work.operands.buffers[4].buffer;
        let mut bytes = vec![0xa5; work.operands.rows * N * 4];
        // SAFETY: the stream is live, and this joins everything queued on it.
        unsafe { self.library.cuda_stream_synchronize(self.stream.raw)?; }
        self.library.copy_h2d(buffer, &bytes)?;
        submit()?;
        self.stream.copy_d2h(&mut bytes, buffer)?;
        ensure!(bytes.chunks_exact(4).all(|word| {
            word != [0xa5; 4] && f32::from_le_bytes(word.try_into().unwrap()).is_finite()
        }), "{}: output was not fully written with finite values", work.name);
        Ok(bytes)
    }

    /// Finish an open capture as production does. `record` must only enqueue.
    fn end(&self, record: impl FnOnce() -> Result<()>) -> Result<(GraphSource<'a>, CapturedGraph)> {
        let recorded = record();
        // SAFETY: this thread owns the stream, and its capture is open.
        let seen = unsafe { self.inspector.capturing(self.stream.raw) };
        // SAFETY: same capture. Every recorded operand outlives this test's graphs.
        let source = unsafe { self.library.cuda_graph_capture_source(self.stream.raw) };
        recorded?;
        Ok((source?, seen?))
    }

    fn repeat(&self, work: Work) -> Result<()> { (0..LAUNCHES).try_for_each(|_| self.enqueue(work)) }

    /// A real capture that never enters a cache.
    fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<(GraphSource<'a>, CapturedGraph)> {
        // SAFETY: this thread owns the stream, and `end` closes this capture.
        unsafe { self.library.cuda_graph_begin_capture(self.stream.raw)?; }
        self.end(record)
    }

    fn run(&self, raw: *mut c_void, work: Work) -> Result<Vec<u8>> {
        // SAFETY: `raw` is live, its operands are live, and `output` drains it.
        self.output(work, || unsafe { launch(self.library, raw, self.stream.raw, None) })
    }
}

/// Names every captured field, other than the function handle, that differs.
fn differences(left: &CapturedGraph, right: &CapturedGraph) -> Vec<String> {
    let mut found = Vec::new();
    if left.edges != right.edges { found.push("edges".to_owned()); }
    if left.kernels.len() != right.kernels.len() { found.push("node count".to_owned()); }
    for (index, (a, b)) in left.kernels.iter().zip(&right.kernels).enumerate() {
        let mut note = |same: bool, what: &str| if !same { found.push(format!("node {index} {what}")); };
        note(a.grid == b.grid, "grid");
        note(a.block == b.block, "block");
        note(a.dynamic_shared_bytes == b.dynamic_shared_bytes, "dynamic shared memory");
        note(a.context == b.context, "context");
        note(a.attributes == b.attributes, "attributes");
        let layout = |node: &cuteafd_ffi::test_support::KernelNode| node.parameters.iter()
            .map(|parameter| (parameter.offset, parameter.size)).collect::<Vec<_>>();
        note(layout(a) == layout(b), "argument layout");
        note(a.parameters.iter().map(|p| &p.value).eq(b.parameters.iter().map(|p| &p.value)), "argument values");
    }
    found
}

/// For a kernel-only graph the words are `[nodes, (kind, function)*, edges, edge*]`.
/// Confirms that the signature belongs to the graph the driver described.
fn check_signature_matches_graph(name: &str, signature: &[u64], graph: &CapturedGraph) {
    let nodes = graph.kernels.len();
    assert_eq!(signature.len(), 2 + 2 * nodes + 5 * graph.edges.len(), "{name}: signature length");
    assert_eq!(signature[0], nodes as u64, "{name}: signature node count");
    for (index, kernel) in graph.kernels.iter().enumerate() {
        assert_eq!(signature[1 + 2 * index..3 + 2 * index], [0, kernel.function as u64],
            "{name}: node {index} is not (kernel, its function)");
    }
    assert_eq!(signature[1 + 2 * nodes], graph.edges.len() as u64, "{name}: signature edge count");
}

fn describe(name: &str, graph: &CapturedGraph) {
    for (index, node) in graph.kernels.iter().enumerate() {
        let readable: Vec<_> = node.attributes.iter().filter(|(_, status, _)| *status == 0).map(|(id, ..)| *id).collect();
        println!("{name}: node {index} function={:#x} grid={:?} block={:?} dynamic_shared={} context={:#x} argument_layout={:?} readable_attributes={readable:?} attributes={}",
            node.function, node.grid, node.block, node.dynamic_shared_bytes, node.context,
            node.parameters.iter().map(|p| (p.offset, p.size)).collect::<Vec<_>>(), attributes(node));
        assert!(!readable.is_empty(), "{name}: node {index} exposes no launch attribute, so comparing them proves nothing");
    }
    println!("{name}: edges={:?}", graph.edges);
}

/// Both programs must agree on everything the manifest records except their
/// names, objects and the listed arithmetic choice.
fn check_manifest(manifest: &serde_json::Value, names: [&str; 2], choice: &[&str], card_plans: bool) -> Result<()> {
    let entry = |name: &str| -> Result<serde_json::Value> {
        let mut entry = manifest["programs"].as_array().context("manifest has no programs")?.iter()
            .find(|entry| entry["name"] == name)
            .with_context(|| format!("this test needs {name}; build the GLM Flash programs"))?.clone();
        ensure!(entry.get("card_plans").is_some() == card_plans,
            "{name}: expected card plans = {card_plans}; a different library kind could explain the result");
        let mut scrub = |value: &mut serde_json::Value| {
            for key in ["name", "entry", "object_sha256", "label"] { value.as_object_mut().unwrap().remove(key); }
            for group in ["params", "geometry"] {
                if let Some(fields) = value.get_mut(group).and_then(|v| v.as_object_mut()) {
                    for key in choice { fields.remove(*key); }
                }
            }
        };
        scrub(&mut entry);
        if let Some(plans) = entry.get_mut("card_plans").and_then(|plans| plans.as_array_mut()) {
            plans.iter_mut().for_each(&mut scrub);
        }
        Ok(entry)
    };
    ensure!(entry(names[0])? == entry(names[1])?, "{names:?} differ in more than {choice:?}");
    Ok(())
}

fn site() -> Site {
    Site { name: "signature-gpu-test", cycle: Cycle::Decode, preference: Preference::Capture,
        bootstrap: 4 << 20, basis: Basis::Bytes, spans_devices: false }
}

/// Keep `donor`'s graph as a cold candidate, then capture `request` in another
/// bank through production's ticket, lookup, update, transfer and upload.
fn donate<'a>(gpu: &Gpu<'a>, donor: Work, request: Work, signatures: [&[u64]; 2], expected: bool) -> Result<()> {
    let label = format!("{} (rows {}) -> {} (rows {})", donor.name, donor.operands.rows,
        request.name, request.operands.rows);
    let reference = [gpu.output(donor, || gpu.enqueue(donor))?, gpu.output(request, || gpu.enqueue(request))?];
    let mut banks: [GraphBank<u32, GraphOwner<'a, ()>>; 2] = [GraphBank::new(), GraphBank::new()];
    for (bank, lane) in banks.iter_mut().zip([1, 0]) {
        bank.attach_device(gpu.library, 0, RESERVE, site())?;
        bank.cache_lane_owner(lane);
    }
    let cache = banks[0].device.as_ref().unwrap().cache.clone();
    let counters = || snapshots().into_iter().find(|row| row.device == 0)
        .and_then(|row| row.cycles.get(&Cycle::Decode).cloned()).unwrap_or_default();
    let capture = |bank: &mut GraphBank<u32, GraphOwner<'a, ()>>, key: u32, work: Work, updating: bool| -> Result<_> {
        let mut ticket = bank.cache_ticket(&key, false, None)
            .with_context(|| format!("{label}: production did not admit capture {key}"))?;
        let id = ticket.id;
        assert_eq!(cache.lock().unwrap().updating(id), updating, "{label}: capture {key} is a donor request");
        // Policy only: leave room for an ordinary capture if no donor matches.
        if updating { cache.lock().unwrap().set_soft_limit_for_fixture(RESERVE - 1); }
        // SAFETY: this thread owns the stream, and all operands outlive both banks.
        unsafe { begin_capture(gpu.library, gpu.stream.raw, &ticket)?; }
        let (source, _) = gpu.end(|| gpu.repeat(work))?;
        assert_eq!(source.signature, signatures[key as usize], "{label}: capture {key} has the signature compared above");
        let (raw, nodes, width, spans, _) = ticket.complete_source(gpu.library, source, gpu.stream.raw)
            .with_context(|| format!("{label}: completing capture {key}"))?;
        let (id, updated) = (ticket.id, ticket.updated);
        // SAFETY: the graph is new, and its operands outlive both banks.
        let owner = unsafe { GraphOwner::new(gpu.library, 0, raw, ())? };
        bank.cache_commit(key, owner, ticket, nodes as u64, width, spans);
        Ok((raw, id, updated))
    };

    let (donor_raw, donor_id, updated) = capture(&mut banks[0], 0, donor, false)?;
    assert!(!updated, "{label}: the first graph cannot be an update");
    assert_eq!(gpu.run(donor_raw, donor)?, reference[0], "{label}: the donor graph matches its eager output");
    // Policy only: charge the graph, reach the soft cap and age it past the
    // production safety floor. `run` has already drained its last launch.
    banks[0].cache_measured(1);
    {
        let mut cache = cache.lock().unwrap();
        cache.advance_for_update_fixture(1, 2);
        cache.set_soft_limit_for_fixture(1);
        assert_eq!(cache.cold_donor_for_fixture(signatures[0]), Some(donor_id),
            "{label}: the lookup must find the cold donor by its own signature");
        assert_eq!(cache.cold_donor_for_fixture(signatures[1]), expected.then_some(donor_id),
            "{label}: donor lookup for the requested graph");
        assert_eq!(cache.cold_donor_for_fixture(&[]), None, "{label}: an empty signature must never find a donor");
    }
    let before = counters();
    let (raw, _, updated) = capture(&mut banks[1], 1, request, true)?;
    let after = counters();
    assert_eq!(updated, expected, "{label}: production used a donor update");
    assert_eq!((after.updates_soft - before.updates_soft, after.no_cold_donor_soft - before.no_cold_donor_soft,
        after.update_failures - before.update_failures), if expected { (1, 0, 0) } else { (0, 1, 0) },
        "{label}: (updates, requests with no donor, failed updates)");
    assert_eq!(banks[0].contains(&0), !expected, "{label}: the donor graph survives unless it was used");
    assert_ne!(raw, donor_raw, "{label}: the request has its own handle");
    assert_eq!(gpu.run(raw, request)?, reference[1], "{label}: the requested graph matches its eager output");
    if !expected {
        assert_eq!(gpu.run(donor_raw, donor)?, reference[0], "{label}: the unused donor graph still works");
    }
    // A fresh graph that never used a donor must give the same output.
    let (source, _) = gpu.capture(|| gpu.repeat(request))?;
    let fresh = source.instantiate(gpu.stream.raw)?;
    let output = gpu.run(fresh, request);
    // SAFETY: `run` drained this test-owned graph, or the error ends the test.
    unsafe { gpu.library.cuda_graph_exec_destroy(fresh)?; }
    assert_eq!(output?, reference[1], "{label}: a fresh capture gives the same output");
    println!("PASS {label}: donor update = {updated}");
    Ok(())
}

#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAM_MANIFEST with the GLM Flash programs, and one CUDA GPU"]
fn same_shape_graphs_with_different_functions_never_donate() -> Result<()> {
    let path = |key: &str| std::env::var_os(key).map(std::path::PathBuf::from)
        .with_context(|| format!("{key} is not set; this test needs a real GPU and published programs"));
    let (native, manifest_path) = (path("CUTEAFD_NATIVE_LIB")?, path("CUTEAFD_PROGRAM_MANIFEST")?);
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    check_manifest(&manifest, PAIR, &["codebook"], false)?;
    check_manifest(&manifest, READERS, &["attention_precision"], true)?;

    let library = load_sealed_library(&native)?;
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    // The native launcher never unloads a program it has loaded, so both
    // functions stay valid for every comparison below.
    let programs: Programs = library.programs()?.with_manifest(&manifest_path)?;
    let sms = library.sm_count()?;
    println!("sm_count={sms}; {PAIR:?} have no card plans, so both use their only library; {READERS:?} both use the {}-SM library",
        if sms >= 188 { 188 } else { 170 });
    let pair = [programs.program(PAIR[0], &POINTERS)?, programs.program(PAIR[1], &POINTERS)?];
    let readers = [programs.program(READERS[0], &READER_POINTERS)?, programs.program(READERS[1], &READER_POINTERS)?];
    // Same decode route (49..=129 rows) but different rows, buffers and contents.
    let operands = [Operands::new(&library, 56, 0x9e37_79b9_7f4a_7c15)?, Operands::new(&library, 100, 0xd1b5_4a32_d192_ed03)?];
    let dummy = DeviceAllocation::new(&library, 4096, TEST)?;
    // Declared after every buffer: it drains before any operand is released.
    let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
    let gpu = Gpu { library: &library, stream: &stream, inspector: CaptureInspector::new()?, ctas: (sms * 4).try_into()? };
    let work = |program: usize, set: usize| Work { name: PAIR[program], program: &pair[program], operands: &operands[set] };
    let (a, a_again, b) = (work(0, 0), work(0, 1), work(1, 0));
    // Eager runs first, outside any capture. The two functions must also
    // compute different results, so running the wrong one would be visible.
    let eager = [a, a_again, b].map(|work| gpu.output(work, || gpu.enqueue(work)));
    let [eager_a, eager_again, eager_b] = eager;
    let (eager_a, eager_again, eager_b) = (eager_a?, eager_again?, eager_b?);
    assert_ne!(eager_a, eager_b, "A and B must compute different outputs from the same operands");
    assert_ne!(eager_a, eager_again[..eager_a.len()], "the second operand set must change A's output");

    let (source_a, graph_a) = gpu.capture(|| gpu.repeat(a))?;
    let (source_again, graph_again) = gpu.capture(|| gpu.repeat(a_again))?;
    let (source_b, graph_b) = gpu.capture(|| gpu.repeat(b))?;
    describe("A", &graph_a);
    describe("A, second operands", &graph_again);
    describe("B", &graph_b);
    assert!(!source_a.signature.is_empty(), "A's signature is empty, so A can never be compared or reused");
    assert!(!source_again.signature.is_empty(), "A's second signature is empty, so it can never be compared or reused");
    assert!(!source_b.signature.is_empty(), "B's signature is empty, so B can never be compared or reused");

    // Positive control: one function, other operands and launch extents.
    let changed = differences(&graph_a, &graph_again);
    println!("A against A with other operands differs in {changed:?}");
    for field in ["argument values", "grid"] {
        assert!(changed.iter().any(|name| name.ends_with(field)), "the control must change {field}");
    }
    assert_eq!(source_a.signature, source_again.signature, "A captured twice must keep one signature");

    // Nothing except the function may differ between A and B.
    assert_eq!(differences(&graph_a, &graph_b), Vec::<String>::new(), "A and B must match in every other field");
    assert!(graph_a.kernels.iter().zip(&graph_b.kernels).any(|(a, b)| a.function != b.function),
        "A and B must use different kernel functions");
    assert_ne!(source_a.signature, source_b.signature,
        "A and B must differ: same-shape graphs with different kernel functions have equal signatures");
    for (name, source, graph) in [("A", &source_a, &graph_a), ("A again", &source_again, &graph_again), ("B", &source_b, &graph_b)] {
        check_signature_matches_graph(name, &source.signature, graph);
    }

    // The nearest real reader pair: capture only, so its operands are never read.
    let reader = |program: &Program| gpu.capture(|| (0..LAUNCHES).try_for_each(|_| {
        // SAFETY: recording stores these addresses; this graph never runs.
        unsafe { program.launch(&[dummy.buffer.ptr; 6], &[Scalar::I32(1), Scalar::I32(64)], gpu.stream.raw) }
    }));
    let ((source_fp8, graph_fp8), (source_bf16, graph_bf16)) = (reader(&readers[0])?, reader(&readers[1])?);
    println!("readers differ, besides the function, in {:?}", differences(&graph_fp8, &graph_bf16));
    assert!(!source_fp8.signature.is_empty(), "the FP8 reader's signature is empty");
    assert!(!source_bf16.signature.is_empty(), "the BF16 reader's signature is empty");
    assert_ne!(source_fp8.signature, source_bf16.signature, "the FP8 and BF16 readers must differ");

    let (key_a, key_b) = (source_a.signature.clone(), source_b.signature.clone());
    donate(&gpu, a, a_again, [&key_a, &source_again.signature], true)?;
    donate(&gpu, a, b, [&key_a, &key_b], false)?;
    donate(&gpu, b, a, [&key_b, &key_a], false)?;

    // Information only, never a pass condition: production refuses this pairing
    // before the driver sees it. CUDA allows some function changes. This graph
    // never launches, and it is destroyed whatever the driver answers.
    let scratch = source_a.instantiate(stream.raw)?;
    // SAFETY: waits for this graph's upload; the stream is live.
    unsafe { library.cuda_stream_synchronize(stream.raw)?; }
    let direct = source_b.update(scratch as usize);
    // SAFETY: this test alone owns the graph, and it never launched.
    unsafe { library.cuda_graph_exec_destroy(scratch)?; }
    println!("information only: a direct driver update of A's graph to B's function returned {direct:?}");
    println!("all signature and donor checks passed");
    Ok(())
}

/// Every attribute as `id:status:value`, with trailing zero bytes left out.
fn attributes(node: &cuteafd_ffi::test_support::KernelNode) -> String {
    node.attributes.iter().map(|(id, status, value)| {
        let used = value.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1);
        format!("{id}:{status}:{}", value[..used].iter().map(|byte| format!("{byte:02x}")).collect::<String>())
    }).collect::<Vec<_>>().join(",")
}
