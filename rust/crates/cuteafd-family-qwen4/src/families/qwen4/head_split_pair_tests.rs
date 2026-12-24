//! The head split's MoE sum alone on two GPUs (#863): real EXL3 halves of two Flash Next layers, an
//! FP32 shared half per GPU, the link and the rank-order sum, against the same arithmetic on the CPU.
//! Rows and shared halves are random; the shared halves' own programs are tested in SparkInfer, and
//! `Pair`'s route logic without GPUs in `experts::rtx::pair`.
use crate::shared::experts::rtx::{exl3::{Exl3Tp2, Exl3Tp2Weights}, pair::Pair, ExchangeDtype, ExpertInput, Routes,
    RtxExpertLayer, RtxSelectionPolicy, SharedHalf};
use crate::shared::memory::{device::{Allocation, Device, Stream}, Tag};
use crate::shared::peer_split::{PeerExchange, RankDevice};
use anyhow::{ensure, Context, Result};

const ROWS: usize = 64;
const GEOMETRY: cuteafd_core::ExpertGeometry = cuteafd_core::ExpertGeometry::QWEN4;
const HIDDEN: usize = GEOMETRY.hidden as usize;
const TOPK: usize = GEOMETRY.topk as usize;
const LAYERS: [usize; 2] = [0, 1];

struct Random(u64);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 { (self.next() >> 7) as f32 / (1u32 << 24) as f32 }
}

fn bytes(values: &[f32]) -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() }
fn f32s(bytes: &[u8]) -> Vec<f32> { bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() }
/// Nearest BF16, ties to even.
fn bf16(value: f32) -> u16 { let bits = value.to_bits(); ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16 }
fn widen(bits: u16) -> f32 { f32::from_bits(u32::from(bits) << 16) }

/// What one GPU sends: `routed + shared`, rounded at most once; and the value the other GPU reads back.
fn payload(link: ExchangeDtype, routed: &[f32], shared: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let exact = routed.iter().zip(shared).map(|(r, s)| r + s);
    match link {
        ExchangeDtype::F32 => { let sent: Vec<_> = exact.collect(); (bytes(&sent), sent) }
        ExchangeDtype::Bf16 => { let sent: Vec<_> = exact.map(bf16).collect();
            (sent.iter().flat_map(|v| v.to_le_bytes()).collect(), sent.into_iter().map(widen).collect()) }
    }
}

/// One set of rows for both GPUs, and each GPU's shared half.
struct Inputs { wire: Vec<u8>, ids: Vec<u32>, scores: Vec<f32>, shared: [Vec<f32>; 2] }

impl Inputs {
    /// FP8 values below 2 and scales from 1/4 to 4, distinct experts per row, weights that sum to about 1.
    fn new(random: &mut Random) -> Self {
        let wire = (0..ROWS).flat_map(|_| (0..HIDDEN + HIDDEN / 32).map(|i| if i < HIDDEN { random.next() as u8 & 0xbf }
            else { 125 + (random.next() % 5) as u8 }).collect::<Vec<_>>()).collect();
        let (mut ids, mut scores) = (Vec::new(), Vec::new());
        for _ in 0..ROWS {
            let (first, stride) = (random.next() % GEOMETRY.experts, 2 * (random.next() % 100) + 1);
            ids.extend((0..TOPK as u32).map(|k| (first + k * stride) % GEOMETRY.experts));
            scores.extend((0..TOPK).map(|_| random.unit() / 5.0));
        }
        let shared = [1.0f32, 0.05].map(|scale| (0..ROWS * HIDDEN).map(|_| (2.0 * random.unit() - 1.0) * scale).collect());
        Self { wire, ids, scores, shared }
    }
    fn load(&self, ranks: &[Rank<'_>; 2]) -> Result<()> {
        for (rank, shared) in ranks.iter().zip(&self.shared) {
            rank.write(&rank.wire, &self.wire)?;
            rank.write(&rank.ids, &id_bytes(&self.ids))?;
            rank.write(&rank.weights, &bytes(&self.scores))?;
            rank.write(&rank.shared, &bytes(shared))?;
        }
        Ok(())
    }
}

fn id_bytes(ids: &[u32]) -> Vec<u8> { ids.iter().flat_map(|id| id.to_le_bytes()).collect() }

/// What both GPUs must send and hold: payloads, and the sum's bytes.
struct Expected { sent: [Vec<u8>; 2], total: Vec<u8> }

impl Expected {
    fn new(link: ExchangeDtype, routed: &[Vec<f32>; 2], shared: &[Vec<f32>; 2]) -> Self {
        let [a, b] = [0, 1].map(|rank| payload(link, &routed[rank], &shared[rank]));
        let total = a.1.iter().zip(&b.1).flat_map(|(a, b)| bf16(a + b).to_le_bytes()).collect();
        Self { sent: [a.0, b.0], total }
    }
    fn check(&self, got: &[[Vec<u8>; 2]; 2], rows: usize, what: &str) -> Result<()> {
        for rank in 0..2 {
            ensure!(got[rank][0] == self.sent[rank][..got[rank][0].len()], "{what}, {rows} rows: GPU {rank} payload differs");
            ensure!(got[rank][1] == self.total[..rows * HIDDEN * 2], "{what}, {rows} rows: GPU {rank} sum differs");
        }
        Ok(())
    }
}

struct Rank<'a> {
    stream: Stream<'a>,
    wire: Allocation<'a>,
    ids: Allocation<'a>,
    weights: Allocation<'a>,
    scratch: Allocation<'a>,
    shared: Allocation<'a>,
    sum: Allocation<'a>,
    payload: Allocation<'a>,
    out: Allocation<'a>,
}

impl<'a> Rank<'a> {
    fn new(device: Device<'a>) -> Result<Self> {
        let plane = |bytes| Allocation::new(device, bytes, Tag::workspace("test/head-split-pair"));
        Ok(Self { stream: Stream::new(device)?, wire: plane(ROWS * (HIDDEN + HIDDEN / 32))?, ids: plane(ROWS * TOPK * 4)?,
            weights: plane(ROWS * TOPK * 4)?, scratch: plane(ROWS * TOPK * 8 + 32)?, shared: plane(ROWS * HIDDEN * 4)?,
            sum: plane(ROWS * HIDDEN * 4)?, payload: plane(ROWS * HIDDEN * 4)?, out: plane(ROWS * HIDDEN * 2)? })
    }
    fn routes(&self) -> Routes { Routes { ids: self.ids.buffer.ptr, weights: self.weights.buffer.ptr } }
    fn half(&self) -> SharedHalf { SharedHalf::F32 { half: self.shared.buffer, sum: self.sum.buffer } }
    fn write(&self, plane: &Allocation<'a>, bytes: &[u8]) -> Result<()> {
        self.stream.device.run(|| self.stream.device.library.copy_h2d(plane.buffer, bytes))
    }
    fn read(&self, plane: &Allocation<'a>, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        self.stream.copy_d2h(&mut out, plane.buffer)?;
        Ok(out)
    }
}

/// A captured part of one GPU's step.
struct Graph<'s, 'a>(*mut std::ffi::c_void, &'s Stream<'a>);

impl<'s, 'a> Graph<'s, 'a> {
    fn capture(stream: &'s Stream<'a>, work: impl FnOnce() -> Result<()>) -> Result<Self> {
        let library = stream.device.library;
        // SAFETY: the work launches kernels on this idle stream only; its planes outlive the graph.
        stream.device.run(|| unsafe {
            library.cuda_graph_begin_capture(stream.raw)?;
            let launched = work();
            let graph = Self(library.cuda_graph_end_capture_for_test(stream.raw)?, stream);
            launched.map(|()| graph)
        })
    }
    fn launch(&self) -> Result<()> {
        // SAFETY: the stream orders every replay; the planes are live.
        self.1.device.run(|| unsafe { self.1.device.library.cuda_graph_launch(self.0, self.1.raw) })
    }
}

impl Drop for Graph<'_, '_> {
    fn drop(&mut self) {
        self.1.drain_or_abort("head split test graph");
        // SAFETY: no replay is in flight.
        let _ = self.1.device.run(|| unsafe { self.1.device.library.cuda_graph_exec_destroy(self.0) });
    }
}

/// One MoE sum between two GPUs, as the engine runs it.
struct Sum<'s, 'a> { pair: &'s Pair<'a>, exchange: &'s PeerExchange<'a>, ranks: &'s [Rank<'a>; 2] }

impl<'s, 'a> Sum<'s, 'a> {
    fn abort(&self) { let _ = self.pair.routes.publish_abort(); let _ = self.exchange.publish_abort(); }
    fn slot(layer: usize) -> usize { 2 * (layer % 2) + 1 }
    fn halves(&self) -> [SharedHalf; 2] { [self.ranks[0].half(), self.ranks[1].half()] }

    fn half(&self, index: usize, layer: usize, rows: usize, half: SharedHalf) -> Result<()> {
        let rank = &self.ranks[index];
        // SAFETY: this rank's initialized planes are disjoint and live until the streams drain.
        unsafe { self.pair.enqueue(index, layer, 0, rows, ExpertInput::Fp8K32(rank.wire.buffer.ptr), rank.routes(),
            rank.scratch.buffer, half, rank.payload.buffer.ptr, &mut || self.abort()) }
    }

    fn sum(&self, index: usize, layer: usize, rows: usize) -> Result<()> {
        let rank = &self.ranks[index];
        let (own, peer) = (rank.payload.buffer.ptr, self.exchange.recv(index, Self::slot(layer))?);
        let (first, second) = if index == 0 { (own, peer) } else { (peer, own) };
        // SAFETY: the caller queued the wait for the peer's payload before this.
        rank.stream.device.run(|| unsafe { self.pair.combine.sum(first, second, rank.out.buffer.ptr.cast(), rows, HIDDEN, rank.stream.raw) })
    }

    /// Both halves, both pushes, then each GPU's wait and sum, all queued on both GPUs before either
    /// drains; with `graphs` (halves, then sums) as replays. Returns each GPU's payload and sum.
    fn step(&self, layer: usize, rows: usize, halves: [SharedHalf; 2], graphs: Option<&[[Graph<'_, '_>; 2]; 2]>)
        -> Result<[[Vec<u8>; 2]; 2]> {
        let (sent, slot) = (self.pair.combine.payload_bytes(rows, HIDDEN), Self::slot(layer));
        for rank in self.ranks {
            rank.write(&rank.payload, &vec![0xff; ROWS * HIDDEN * 4])?;
            rank.write(&rank.out, &vec![0xff; ROWS * HIDDEN * 2])?;
        }
        let queued = (|| -> Result<()> {
            for index in 0..2 {
                match graphs { Some([halves, _]) => halves[index].launch()?, None => self.half(index, layer, rows, halves[index])? }
                self.exchange.push(index, slot, self.ranks[index].payload.buffer.ptr, sent)?;
            }
            for index in 0..2 {
                self.exchange.wait(index, slot)?;
                match graphs { Some([_, sums]) => sums[index].launch()?, None => self.sum(index, layer, rows)? }
            }
            Ok(())
        })();
        if queued.is_err() { self.abort(); }
        for rank in self.ranks { rank.stream.drain()?; }
        queued?;
        let read = |rank: &Rank<'_>| Ok::<_, anyhow::Error>([rank.read(&rank.payload, sent)?, rank.read(&rank.out, rows * HIDDEN * 2)?]);
        Ok([read(&self.ranks[0])?, read(&self.ranks[1])?])
    }

    fn capture(&self, layer: usize, rows: usize) -> Result<[[Graph<'s, 'a>; 2]; 2]> {
        let half = |index: usize| Graph::capture(&self.ranks[index].stream, || self.half(index, layer, rows, self.halves()[index]));
        let sum = |index: usize| Graph::capture(&self.ranks[index].stream, || self.sum(index, layer, rows));
        Ok([[half(0)?, half(1)?], [sum(0)?, sum(1)?]])
    }
}

#[test]
#[ignore = "requires CUTEAFD_PUSH_QWEN4 (a Flash Next EXL3 snapshot), CUTEAFD_NATIVE_LIB with its EXL3 packages and two RTX GPUs"]
fn the_moe_sum_is_exact_at_every_row_count_over_both_links() -> Result<()> {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PUSH_QWEN4").context("set CUTEAFD_PUSH_QWEN4")?);
    let native = std::path::PathBuf::from(std::env::var_os("CUTEAFD_NATIVE_LIB").context("set CUTEAFD_NATIVE_LIB")?);
    cuteafd_core::set_expert_geometry(GEOMETRY).map_err(|g| anyhow::anyhow!("process geometry already {g:?}"))?;
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&snapshot,
        cuteafd_loader_qwen4::FAMILIES)?;
    ensure!(catalog.exl3().is_some(), "the head split runs EXL3 experts");
    // SAFETY: this opt-in test loads only the operator-selected native library.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load(&native)? };
    library.cuda_set_device(0)?;
    let devices = [0, 1].map(|id| Device { library: &library, id });
    let packages = cuteafd_loader_qwen4::placement::families::qwen4::dual_packages(&catalog, &native)?;
    // Loaded in half order, each half on the GPU that holds it in the engine, then used in GPU order.
    let holders = [0, 1].map(|half| cuteafd_loader_qwen4::placement::families::qwen4::expert_half(cuteafd_loader_placement::placement::AttentionPlacement::Heads, half));
    let mut weights: [Exl3Tp2Weights<'_>; 2] = Exl3Tp2::load_pair_weights(holders.map(|gpu| devices[gpu]), &catalog, GEOMETRY,
        packages.each_ref().map(|path| path.as_path()), LAYERS.to_vec(), ROWS, [usize::MAX; 2],
        RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16)?;
    if holders[0] == 1 { weights.swap(0, 1); }
    let ranks = [Rank::new(devices[0])?, Rank::new(devices[1])?];
    let peers = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: ranks[rank].stream.raw });
    let mut random = Random(0x863);
    let inputs = [Inputs::new(&mut random), Inputs::new(&mut random)];

    // The routed halves alone, from the FP32 link, are what the CPU adds the shared halves to.
    let mut routed = std::collections::BTreeMap::new();
    for link in [ExchangeDtype::F32, ExchangeDtype::Bf16] {
        inputs[0].load(&ranks)?;
        let halves: [Box<dyn RtxExpertLayer>; 2] = [Box::new(weights[0].execution()?), Box::new(weights[1].execution()?)];
        let mut pair = devices[0].run(|| Pair::new(&library, peers, halves, HIDDEN, TOPK, ROWS, ROWS, 1, link))?;
        pair.check_routes_every(1);
        ensure!(pair.uses_fp8_input(), "Flash Next's EXL3 experts read FP8 rows");
        let exchange = devices[0].run(|| PeerExchange::new_abortable(&library, peers, 4, ROWS * HIDDEN * 4, ROWS * HIDDEN * 4))?;
        for (index, rank) in ranks.iter().enumerate() {
            // SAFETY: initialized maximum-row planes on a drained stream; no wait is queued.
            unsafe { pair.prime(index, ExpertInput::Fp8K32(rank.wire.buffer.ptr), rank.routes(), ROWS, rank.half(),
                rank.payload.buffer.ptr)?; }
        }
        let run = Sum { pair: &pair, exchange: &exchange, ranks: &ranks };
        if link == ExchangeDtype::F32 {
            for layer in LAYERS { for (set, input) in inputs.iter().enumerate() {
                input.load(&ranks)?;
                let alone = run.step(layer, ROWS, [SharedHalf::Bf16(std::ptr::null()); 2], None)?.map(|[payload, _]| f32s(&payload));
                ensure!(alone.iter().flatten().all(|v| v.is_finite()) && alone[0] != alone[1], "implausible routed halves");
                routed.insert((layer, set), alone);
            } }
        }
        let expected = |layer: usize, set: usize| Expected::new(link, &routed[&(layer, set)], &inputs[set].shared);
        for layer in LAYERS {
            let expected = [expected(layer, 0), expected(layer, 1)];
            for rows in 1..=ROWS {
                inputs[0].load(&ranks)?;
                // A checked step calls every layer.
                pair.begin_checks(&[rows], true)?;
                run.step(LAYERS[0] + LAYERS[1] - layer, rows, run.halves(), None)?;
                let eager = run.step(layer, rows, run.halves(), None);
                pair.finish_checks()?;
                expected[0].check(&eager?, rows, &format!("{link:?} layer {layer}, route check"))?;
                ensure!(pair.routes_replicated(), "equal routes must stay replicated");
                // The same graphs with the rows they were captured on, then with others.
                let graphs = run.capture(layer, rows)?;
                for set in 0..2 {
                    inputs[set].load(&ranks)?;
                    expected[set].check(&run.step(layer, rows, run.halves(), Some(&graphs))?, rows,
                        &format!("{link:?} layer {layer}, graph, inputs {set}"))?;
                }
            }
            eprintln!("PASS {link:?} layer {layer}: payloads and sums exact at 1 to {ROWS} rows, with route check and as graphs");
        }
        // Other routes on GPU 1: a startup check finds them, and from then on both GPUs use GPU 0's.
        inputs[0].load(&ranks)?;
        let wrong: Vec<u32> = inputs[0].ids.iter().map(|id| (id + 1) % GEOMETRY.experts).collect();
        ranks[1].write(&ranks[1].ids, &id_bytes(&wrong))?;
        pair.begin_checks(&[ROWS], false)?;
        ensure!(pair.checking(), "the startup check didn't run");
        let differing = run.step(LAYERS[0], ROWS, run.halves(), None);
        run.step(LAYERS[1], ROWS, run.halves(), None)?;
        pair.finish_checks()?;
        ensure!(differing?[1][0] != expected(LAYERS[0], 0).sent[1] && !pair.routes_replicated(), "the route check missed different routes");
        for layer in LAYERS { for rows in [1, 7, ROWS] {
            expected(layer, 0).check(&run.step(layer, rows, run.halves(), None)?, rows, &format!("{link:?} layer {layer}, GPU 0's routes"))?;
        } }
        // A strict check compares the GPUs' own routes and ends the run.
        pair.begin_checks(&[ROWS], true)?;
        for layer in LAYERS { run.step(layer, ROWS, run.halves(), None)?; }
        ensure!(pair.finish_checks().is_err_and(|e| e.to_string().contains("route mismatch")), "a strict check let different routes pass");
        eprintln!("PASS {link:?}: different routes are replaced by GPU 0's after a startup check and refused by a strict one");
    }
    Ok(())
}

/// Overlapped prefill MoE combine + copy-stream push/wait against unsplit single-copy at
/// prefill widths (including non-divisible row counts) over real EXL3 halves (#955).
#[test]
#[ignore = "requires CUTEAFD_PUSH_QWEN4 (a Flash Next EXL3 snapshot), CUTEAFD_NATIVE_LIB with its EXL3 packages and two RTX GPUs"]
fn overlapped_copy_stream_moe_sum_is_bitwise_identical_at_prefill_widths() -> Result<()> {
    const MAX_PREFILL: usize = 4096;
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PUSH_QWEN4").context("set CUTEAFD_PUSH_QWEN4")?);
    let native = std::path::PathBuf::from(std::env::var_os("CUTEAFD_NATIVE_LIB").context("set CUTEAFD_NATIVE_LIB")?);
    cuteafd_core::set_expert_geometry(GEOMETRY).map_err(|g| anyhow::anyhow!("process geometry already {g:?}"))?;
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&snapshot,
        cuteafd_loader_qwen4::FAMILIES)?;
    ensure!(catalog.exl3().is_some(), "the head split runs EXL3 experts");
    // SAFETY: opt-in GPU test loads only the operator-selected native library.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load(&native)? };
    library.cuda_set_device(0)?;
    let devices = [0, 1].map(|id| Device { library: &library, id });
    let packages = cuteafd_loader_qwen4::placement::families::qwen4::dual_packages(&catalog, &native)?;
    let holders = [0, 1].map(|half| cuteafd_loader_qwen4::placement::families::qwen4::expert_half(
        cuteafd_loader_placement::placement::AttentionPlacement::Heads, half));
    let mut weights: [Exl3Tp2Weights<'_>; 2] = Exl3Tp2::load_pair_weights(holders.map(|gpu| devices[gpu]), &catalog, GEOMETRY,
        packages.each_ref().map(|path| path.as_path()), vec![LAYERS[0]], MAX_PREFILL, [usize::MAX; 2],
        RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16)?;
    if holders[0] == 1 { weights.swap(0, 1); }

    let mut random = Random(0x955);
    let wire: Vec<u8> = (0..MAX_PREFILL).flat_map(|_| (0..HIDDEN + HIDDEN / 32).map(|i| if i < HIDDEN {
        random.next() as u8 & 0xbf
    } else { 125 + (random.next() % 5) as u8 }).collect::<Vec<_>>()).collect();
    let (mut ids, mut scores) = (Vec::with_capacity(MAX_PREFILL * TOPK), Vec::with_capacity(MAX_PREFILL * TOPK));
    for _ in 0..MAX_PREFILL {
        let (first, stride) = (random.next() % GEOMETRY.experts, 2 * (random.next() % 100) + 1);
        ids.extend((0..TOPK as u32).map(|k| (first + k * stride) % GEOMETRY.experts));
        scores.extend((0..TOPK).map(|_| random.unit() / 5.0));
    }
    let shared: [Vec<f32>; 2] = [1.0f32, 0.05].map(|scale| (0..MAX_PREFILL * HIDDEN)
        .map(|_| (2.0 * random.unit() - 1.0) * scale).collect());

    struct WideRank<'a> {
        stream: Stream<'a>,
        wire: Allocation<'a>,
        ids: Allocation<'a>,
        weights: Allocation<'a>,
        scratch: Allocation<'a>,
        shared: Allocation<'a>,
        sum: Allocation<'a>,
        payload: Allocation<'a>,
        out: Allocation<'a>,
    }
    fn make_rank<'a>(
        library: &'a cuteafd_ffi::NativeLibrary,
        device: Device<'a>,
        wire: &[u8],
        ids: &[u32],
        scores: &[f32],
        shared_vals: &[f32],
    ) -> Result<WideRank<'a>> {
        let plane = |bytes| Allocation::new(device, bytes, Tag::workspace("test/head-split-overlap"));
        let r = WideRank {
            stream: Stream::new(device)?,
            wire: plane(MAX_PREFILL * (HIDDEN + HIDDEN / 32))?,
            ids: plane(MAX_PREFILL * TOPK * 4)?,
            weights: plane(MAX_PREFILL * TOPK * 4)?,
            scratch: plane(MAX_PREFILL * TOPK * 8 + 32)?,
            shared: plane(MAX_PREFILL * HIDDEN * 4)?,
            sum: plane(MAX_PREFILL * HIDDEN * 4)?,
            payload: plane(MAX_PREFILL * HIDDEN * 4)?,
            out: plane(MAX_PREFILL * HIDDEN * 2)?,
        };
        device.run(|| {
            library.copy_h2d(r.wire.buffer, wire)?;
            library.copy_h2d(r.ids.buffer, &id_bytes(ids))?;
            library.copy_h2d(r.weights.buffer, &bytes(scores))?;
            library.copy_h2d(r.shared.buffer, &bytes(shared_vals))
        })?;
        Ok(r)
    }
    let ranks = [
        make_rank(&library, devices[0], &wire, &ids, &scores, &shared[0])?,
        make_rank(&library, devices[1], &wire, &ids, &scores, &shared[1])?,
    ];
    let peers = [0, 1].map(|r| RankDevice { device: devices[r].id, stream: ranks[r].stream.raw });

    for link in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
        let halves: [Box<dyn RtxExpertLayer>; 2] = [Box::new(weights[0].execution()?), Box::new(weights[1].execution()?)];
        let pair = devices[0].run(|| Pair::new(&library, peers, halves, HIDDEN, TOPK, MAX_PREFILL, ROWS, 1, link))?;
        let exchange = devices[0].run(|| PeerExchange::new_abortable(
            &library, peers, 4, MAX_PREFILL * HIDDEN * 4, ROWS * HIDDEN * 4)?.with_copy_streams(4))?;
        for (idx, r) in ranks.iter().enumerate() {
            // SAFETY: initialized maximum-row planes on drained streams.
            unsafe {
                pair.prime(idx, ExpertInput::Fp8K32(r.wire.buffer.ptr),
                    Routes { ids: r.ids.buffer.ptr, weights: r.weights.buffer.ptr }, MAX_PREFILL,
                    SharedHalf::F32 { half: r.shared.buffer, sum: r.sum.buffer }, r.payload.buffer.ptr)?;
            }
        }
        let elem = link.element_bytes();
        for rows in [700usize, 1023, 1024, 1025, 4096] {
            let sent = rows * HIDDEN * elem;
            // 1. Unsplit baseline.
            for r in 0..2 {
                let rk = &ranks[r];
                // SAFETY: initialized device planes live until drain.
                unsafe {
                    pair.enqueue(r, LAYERS[0], 0, rows, ExpertInput::Fp8K32(rk.wire.buffer.ptr),
                        Routes { ids: rk.ids.buffer.ptr, weights: rk.weights.buffer.ptr },
                        rk.scratch.buffer, SharedHalf::F32 { half: rk.shared.buffer, sum: rk.sum.buffer },
                        rk.payload.buffer.ptr, &mut || {})?;
                }
                exchange.push(r, 1, rk.payload.buffer.ptr, sent)?;
            }
            for r in 0..2 {
                exchange.wait(r, 1)?;
                let (own, peer) = (ranks[r].payload.buffer.ptr, exchange.recv(r, 1)?);
                let (a, b) = if r == 0 { (own, peer) } else { (peer, own) };
                // SAFETY: wait ordered peer buffer; stream-ordered sum.
                ranks[r].stream.device.run(|| unsafe {
                    pair.combine.sum(a, b, ranks[r].out.buffer.ptr.cast(), rows, HIDDEN, ranks[r].stream.raw)
                })?;
            }
            for rk in &ranks { rk.stream.drain()?; }
            let mut baseline = [vec![0u8; rows * HIDDEN * 2], vec![0u8; rows * HIDDEN * 2]];
            for r in 0..2 { ranks[r].stream.copy_d2h(&mut baseline[r], cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows * HIDDEN * 2, ..ranks[r].out.buffer })?; }

            // 2. Overlapped blocked combine + copy stream.
            let blocks: Vec<std::ops::Range<usize>> = {
                let count = (rows / 256).min(4);
                let tiles = rows / 64;
                let (q, rem) = (tiles / count, tiles % count);
                let mut out = Vec::with_capacity(count);
                let mut s = 0;
                for b in 0..count {
                    let e = if b + 1 == count { rows } else { s + (q + usize::from(b < rem)) * 64 };
                    out.push(s..e);
                    s = e;
                }
                out
            };
            for r in 0..2 {
                let rk = &ranks[r];
                rk.stream.device.run(|| library.cuda_zero_bytes(rk.out.buffer, rows * HIDDEN * 2))?;
                // SAFETY: initialized device planes live until drain.
                unsafe {
                    pair.enqueue_blocked(r, LAYERS[0], 0, rows, ExpertInput::Fp8K32(rk.wire.buffer.ptr),
                        Routes { ids: rk.ids.buffer.ptr, weights: rk.weights.buffer.ptr },
                        rk.scratch.buffer, SharedHalf::F32 { half: rk.shared.buffer, sum: rk.sum.buffer },
                        rk.payload.buffer.ptr, &blocks, &mut |b, range| {
                            exchange.record_copy_ready(r, b)?;
                            let off = range.start * HIDDEN * elem;
                            exchange.push_slice_on_copy_stream(r, 1, rk.payload.buffer.ptr.wrapping_byte_add(off),
                                off, range.len() * HIDDEN * elem, Some(b))
                        }, &mut || {})?;
                }
                exchange.record_copy_done(r)?;
            }
            for r in 0..2 {
                let row_bytes = HIDDEN * elem;
                for range in &blocks {
                    exchange.wait(r, 1)?;
                    let off = range.start * row_bytes;
                    let own = ranks[r].payload.buffer.ptr.wrapping_byte_add(off);
                    let peer = exchange.recv(r, 1)?.wrapping_byte_add(off);
                    let (a, b) = if r == 0 { (own, peer) } else { (peer, own) };
                    let out = ranks[r].out.buffer.ptr.wrapping_byte_add(range.start * HIDDEN * 2);
                    // SAFETY: wait ordered peer slice; stream-ordered sum.
                    ranks[r].stream.device.run(|| unsafe {
                        pair.combine.sum(a, b, out.cast(), range.len(), HIDDEN, ranks[r].stream.raw)
                    })?;
                }
                exchange.wait_copy_done(r)?;
            }
            for rk in &ranks { rk.stream.drain()?; }
            exchange.drain_copy_streams()?;
            for r in 0..2 {
                let mut got = vec![0u8; rows * HIDDEN * 2];
                ranks[r].stream.copy_d2h(&mut got, cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows * HIDDEN * 2, ..ranks[r].out.buffer })?;
                ensure!(got == baseline[r], "{link:?} {rows} rows GPU {r}: overlapped MoE sum differed from baseline");
            }
            eprintln!("PASS {link:?} {rows} rows ({} blocks): bit-identical overlapped MoE sum on both GPUs", blocks.len());
        }
    }
    Ok(())
}
