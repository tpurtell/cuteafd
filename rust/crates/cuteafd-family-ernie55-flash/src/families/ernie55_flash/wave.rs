//! Private end-to-end proposal waves. The shared scheduler owns how many of
//! the seven returned positions to admit for each request.
use super::{draft::DraftWeights, draft_context::DraftContext, forward::{F32Meet, Forward},
    proposal, stage::{self, WaveOperands}};
use crate::shared::{distributed_head::Handoff, memory::{HostAllocation, Tag, device::{Device, Stream}},
    peer_split::PeerExchange};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::dspark::{DraftWindow, MEMBERS, WIDTH}};
use cuteafd_loader::families::ernie55_flash::{fit::{DraftRank, DRAFT_EXPERT_ROWS as ROWS, WAVE_INPUT_BYTES}, execution::PairTransportAdmission};

/// ERNIE 5.5 Flash vocabulary: target embedding rows and dSpark head rows.
const VOCAB: usize = 201216;

#[derive(Clone, Copy)]
pub(super) struct Member { pub slot: usize, pub end: u64, pub anchor: u32 }
/// One member's proposal. `valid` leading positions have in-vocabulary ids and
/// finite probabilities; the scheduler never verifies past them (#492).
pub(super) struct Prediction { pub ids: [u32; WIDTH], pub probabilities: [f32; WIDTH], pub valid: usize }

struct PackedWave {
    tokens: [u32; ROWS],
    positions: [i32; ROWS],
    windows: [DraftWindow; MEMBERS],
    anchors: [i32; MEMBERS],
}
impl PackedWave {
    fn new(members: &[Member], noise: u32, phase_rows: usize) -> Result<Self> {
        ensure!((noise as usize) < VOCAB && (1..=1048576).contains(&phase_rows), "ERNIE wave model geometry");
        let slots = members.iter().map(|m| (m.slot, m.end)).collect::<Vec<_>>();
        let mut out = Self { tokens: [noise; ROWS], positions: [0; ROWS], windows: DraftWindow::wave(&slots)?, anchors: [-1; MEMBERS] };
        for (i, m) in members.iter().enumerate() {
            ensure!((m.anchor as usize) < VOCAB && m.end.checked_add(WIDTH as u64).is_some_and(|end| end <= phase_rows as u64),
                "ERNIE proposal anchor or absolute position exceeds admission");
            out.tokens[i * WIDTH] = m.anchor;
            out.anchors[i] = m.anchor as i32;
            for pos in 0..WIDTH { out.positions[i * WIDTH + pos] = (m.end + pos as u64) as i32; }
        }
        Ok(out)
    }
    fn encode(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == WAVE_INPUT_BYTES, "ERNIE wave input staging");
        let mut words = dst.chunks_exact_mut(4);
        for word in self.tokens.map(u32::to_ne_bytes).into_iter()
            .chain(self.positions.map(i32::to_ne_bytes))
            .chain(self.windows.iter().flat_map(|w| w.words().map(i32::to_ne_bytes)))
            .chain(self.anchors.map(i32::to_ne_bytes)) {
            words.next().context("ERNIE wave metadata extent")?.copy_from_slice(&word);
        }
        ensure!(words.next().is_none(), "ERNIE wave metadata footprint");
        Ok(())
    }
}

pub(super) struct WaveIo<'a> {
    device: Device<'a>,
    host: HostAllocation<'a>,
    upload_fence: super::UploadFence<'a>,
    wait: crate::shared::memory::BlockingWait<'a>,
}
impl<'a> WaveIo<'a> {
    pub fn new(device: Device<'a>, rank: usize, admitted: &DraftRank) -> Result<Self> {
        ensure!(admitted.wave_pinned == cuteafd_loader::families::ernie55_flash::fit::wave_pinned(rank),
            "ERNIE wave pinned admission differs");
        let host = device.run(|| HostAllocation::new(device.library, admitted.wave_pinned, Tag::staging("ernie55_flash/dspark-wave")))?;
        let upload_fence = super::UploadFence::new(device)?;
        let wait = crate::shared::memory::BlockingWait::new(device.library);
        Ok(Self { device, host, upload_fence, wait })
    }

    unsafe fn upload(&mut self, packed: &PackedWave, destination: Buffer, phase: Buffer, stream: &Stream<'_>) -> Result<(Buffer, Buffer, WaveOperands)> {
        ensure!(stream.device.id == self.device.id && phase.device_id == self.device.id && phase.bytes % 256 == 0
            && destination.device_id == self.device.id && destination.bytes == WAVE_INPUT_BYTES, "ERNIE wave metadata device");
        self.upload_fence.wait_before_reuse()?;
        let bytes = &mut self.host.bytes_mut()[..WAVE_INPUT_BYTES];
        packed.encode(bytes)?;
        // SAFETY: `upload_fence` proves the prior H2D completed before host staging mutation;
        // destination stays live through the wave on `stream`.
        self.device.run(|| unsafe {
            self.device.library.copy_h2d_async(destination, bytes, stream.raw)?;
            self.upload_fence.record(stream)
        })?;
        let b = |off, bytes| Buffer {ptr: destination.ptr.wrapping_byte_add(off), bytes, ..destination};
        let positions = b(ROWS * 4, ROWS * 4);
        let windows = b(ROWS * 8, MEMBERS * 12);
        let anchors = b(ROWS * 8 + MEMBERS * 12, MEMBERS * 4);
        Ok((b(0, ROWS * 4), anchors, WaveOperands { positions, windows, plain_phase: phase, phase_rows: phase.bytes / 256 }))
    }

    unsafe fn collect(&mut self, members: &[Member], ids: Buffer, confidence: Buffer, stream: &Stream<'_>) -> Result<Vec<Prediction>> {
        let count = members.len();
        ensure!((1..=MEMBERS).contains(&count), "ERNIE wave result member count");
        let bytes = &mut self.host.bytes_mut()[WAVE_INPUT_BYTES..];
        let (tokens_all, scores_all) = bytes.split_at_mut(MEMBERS * (WIDTH + 1) * 4);
        let token_bytes = count * (WIDTH + 1) * 4;
        let score_bytes = count * WIDTH * 4;
        let tokens = &mut tokens_all[..token_bytes];
        let scores = &mut scores_all[..score_bytes];
        ensure!(stream.device.id == self.device.id
            && ids.device_id == self.device.id && ids.bytes >= token_bytes
            && confidence.device_id == self.device.id && confidence.bytes >= score_bytes, "ERNIE result receipt");
        let ids_view = Buffer { bytes: token_bytes, ..ids };
        let conf_view = Buffer { bytes: score_bytes, ..confidence };
        self.device.run(|| unsafe {
            self.device.library.copy_d2h_async(tokens, ids_view, stream.raw)?;
            self.device.library.copy_d2h_async(scores, conf_view, stream.raw)?;
            self.wait.wait(stream.raw)?;
            self.device.library.check_peer_wait_timeout()
        })?;
        let mut out = Vec::with_capacity(count);
        for (m, member) in members.iter().enumerate() {
            let first = m * (WIDTH + 1) * 4;
            let anchor = u32::from_ne_bytes(tokens[first..first + 4].try_into()?);
            ensure!(anchor == member.anchor, "ERNIE proposal anchor changed");
            let mut row = Prediction { ids: [0; WIDTH], probabilities: [0.; WIDTH], valid: 0 };
            for i in 0..WIDTH {
                let at = first + (i + 1) * 4;
                row.ids[i] = u32::from_ne_bytes(tokens[at..at + 4].try_into()?);
                let at = (m * WIDTH + i) * 4;
                row.probabilities[i] = f32::from_ne_bytes(scores[at..at + 4].try_into()?);
            }
            out.push(validated(row, member.slot));
        }
        Ok(out)
    }
}
impl Drop for WaveIo<'_> {
    fn drop(&mut self) {
        if !self.device.library.is_quarantined_after_failed_drain() {
            crate::shared::decode_graph::fatal_drain(
                self.upload_fence.wait_before_reuse(),
                "ERNIE wave host staging teardown",
            );
        }
    }
}
/// A non-finite drafter state (NaN taps from the target) or a corrupt id
/// costs that member its speculation from the first bad position; the wave's
/// device work completed, so it never fails the wave or stops the scheduler.
fn validated(mut row: Prediction, slot: usize) -> Prediction {
    row.valid = crate::shared::draft::valid_proposal_len(&row.ids, VOCAB, Some(&row.probabilities));
    if row.valid < WIDTH { crate::shared::draft::note_invalid_proposal("ernie55_flash", slot, row.valid, WIDTH); }
    row
}
fn check_frontiers(ctx: &DraftContext<'_>, members: &[Member]) -> Result<()> {
    for member in members { ensure!(ctx.frontier(member.slot)?.unwrap_or(0) == member.end, "ERNIE stale proposal frontier"); }
    Ok(())
}

/// # Safety
/// The target and draft use the same serialized stream. The caller holds all
/// context slots, phase tables and weight sets until this wave returns.
pub(super) unsafe fn one<'a>(weights: &mut DraftWeights<'a>, target: &Forward<'_, 'a>,
    ctx: &DraftContext<'a>, phase: Buffer, stream: &Stream<'_>, members: &[Member],
    graphs: &super::graphs::TargetGraphs<'a>, abort: &mut dyn FnMut()) -> Result<Vec<Prediction>> {
    check_frontiers(ctx, members)?;
    let count = if graphs.active() { graphs.draft_bucket_rows(members.len()) } else { members.len() };
    let rows = count * WIDTH;
    let packed = PackedWave::new(members, weights.noise, phase.bytes / 256)?;
    let result = (|| unsafe {
        let (tokens, anchors, wave) = weights.io.upload(&packed, weights.stages.b("wave")?, phase, stream)?;
        let input = weights.stages.b("output_residual")?;
        graphs.draft_run(0, count, super::graphs::Section::DraftOne, false, || {
            if weights.whole_outer {
                super::forward::embed_table(weights.projections.tensor("model.embed_tokens.weight")?, 4096,
                    tokens, input, rows, stream)?;
            } else {
                target.embed(tokens, input, rows, stream)?;
            }
            let residual = stage::run_one(weights, ctx, wave, count, input, stream, abort)?;
            let outer = if weights.whole_outer { &weights.projections } else { target.weights };
            proposal::propose_one(weights, outer, residual, anchors, count, stream)
        })?;
        weights.io.collect(members, weights.proposal.ids, weights.proposal.confidence.context("ERNIE lead confidence")?, stream)
    })();
    if result.is_err() {
        abort();
        stream.drain_or_abort("ERNIE draft failed wave");
        weights.io.upload_fence.clear();
    }
    result
}

/// # Safety
/// Both target/draft shard pairs, physical ring slots, exchange and handoff are
/// exclusively owned until all queued lead reads complete and any peer handoff waits settle.
pub(super) unsafe fn pair<'a>(mut weights: [&mut DraftWeights<'a>; 2], targets: [&Forward<'_, 'a>; 2],
    contexts: [&DraftContext<'a>; 2], phases: [Buffer; 2], members: &[Member], exchange: &PeerExchange<'_>,
    meet: &F32Meet<'_>, handoff: &Handoff<'_>, graphs: [&super::graphs::TargetGraphs<'a>; 2],
    abort: &mut dyn FnMut()) -> Result<Vec<Prediction>> {
    ensure!(weights[0].noise == weights[1].noise && phases[0].bytes == phases[1].bytes, "ERNIE pair proposal geometry");
    let count = if graphs[0].active() && graphs[1].active() {
        graphs[0].draft_bucket_rows(members.len()).max(graphs[1].draft_bucket_rows(members.len()))
    } else {
        members.len()
    };
    let rows = count * WIDTH;
    let packed = PackedWave::new(members, weights[0].noise, phases[0].bytes / 256)?;
    let streams = handoff.streams();
    for i in 0..2 {
        check_frontiers(contexts[i], members)?;
        ensure!(exchange.device(i) == streams[i].device.id && exchange.stream(i) == streams[i].raw
            && exchange.abort_word(i)?.is_some(), "ERNIE paired wave transport");
    }
    exchange.require_live()?;
    let result = (|| unsafe {
        let mut waves = Vec::with_capacity(2);
        let mut input = [Buffer::default(); 2];
        let mut anchors = Buffer::default();
        let slot = PairTransportAdmission::VHA;
        for i in 0..2 {
            let w = &mut weights[i];
            let (tokens, a, wave) = w.io.upload(&packed, w.stages.b("wave")?, phases[i], streams[i])?;
            if i == 0 { anchors = a; }
            waves.push(wave);
            // The attention residual is overwritten after local embedding columns have been joined.
            let local = w.stages.b("attention_residual")?;
            targets[i].embed(tokens, local, rows, streams[i])?;
            exchange.push(i, slot, local.ptr, rows * 4 * 2048 * 2)?;
        }
        for i in 0..2 {
            exchange.wait(i, slot)?;
            let peer = exchange.recv_buffer(i, slot)?;
            let local = weights[i].stages.b("attention_residual")?;
            let halves = if i == 0 { [local, peer] } else { [peer, local] };
            input[i] = weights[i].stages.b("output_residual")?;
            super::executor::join_embedding_halves(halves, input[i], rows, streams[i])?;
        }
        handoff.barrier()?;
        let [w0, w1] = &mut weights;
        stage::run_pair([w0, w1], contexts, [waves[0], waves[1]], count, input, streams, exchange, meet, graphs, abort)?;
        proposal::propose_pair([w0, w1], targets.map(|t| t.weights), anchors, count, handoff, graphs)?;
        let ids = w0.proposal.ids;
        let confidence = w0.proposal.confidence.context("ERNIE lead confidence")?;
        w0.io.collect(members, ids, confidence, streams[0])
    })();
    if result.is_err() {
        abort();
        for (w, stream) in weights.iter_mut().zip(streams) {
            stream.drain_or_abort("ERNIE paired draft failed wave");
            w.io.upload_fence.clear();
        }
    }
    result
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::families::ernie55_flash) fn validated_for_test(row: Prediction, slot: usize) -> Prediction {
        validated(row, slot)
    }

    #[test]
    fn ernie_invalid_proposal_output_is_a_member_value_not_a_wave_error() {
        let row = |ids: [u32; WIDTH], probabilities: [f32; WIDTH]| validated(Prediction { ids, probabilities, valid: 0 }, 0).valid;
        assert_eq!(row([7; WIDTH], [0.5; WIDTH]), WIDTH);
        assert_eq!(row([7; WIDTH], [f32::NAN; WIDTH]), 0);
        let mut ids = [7; WIDTH];
        ids[2] = VOCAB as u32;
        assert_eq!(row(ids, [0.5; WIDTH]), 2);
        let mut probabilities = [0.5; WIDTH];
        probabilities[5] = 1.0 + f32::EPSILON;
        assert_eq!(row([7; WIDTH], probabilities), 5);
        // The wave reports values; it has no proposal-output error left to stop the scheduler with.
        let source = include_str!("wave.rs");
        assert!(!source.contains(&["invalid ERNIE ", "proposal output"].concat()));
    }
    #[test]
    fn ernie_fixed_proposal_wave_packs_noise_and_absolute_positions() -> Result<()> {
        let cfg = ErnieConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        assert_eq!(cfg.dspark_block, WIDTH);
        for count in [1, 8, 32, 33, 64] {
            let members = (0..count).map(|slot| Member { slot, anchor: 201215 - slot as u32, end: 126 + slot as u64 }).collect::<Vec<_>>();
            for slice in members.chunks(MEMBERS) {
                let wave = PackedWave::new(slice, 1024, 4096)?;
                for (i, m) in slice.iter().enumerate() {
                    assert_eq!(wave.tokens[i * WIDTH], m.anchor);
                    assert!(wave.tokens[i * WIDTH + 1..(i+1)*WIDTH].iter().all(|&t| t == 1024));
                    assert_eq!(wave.positions[i*WIDTH..(i+1)*WIDTH], (m.end as i32..m.end as i32+7).collect::<Vec<_>>());
                }
                assert!(wave.windows[slice.len()..].iter().all(|d| *d == DraftWindow::MASKED));
                assert!(wave.anchors[slice.len()..].iter().all(|&id| id == -1));
                assert!(wave.positions[slice.len()*WIDTH..].iter().all(|&pos| pos == 0));
                let mut bytes = [0u8; WAVE_INPUT_BYTES];
                wave.encode(&mut bytes)?;
            }
        }
        assert!(PackedWave::new(&[Member { slot: 0, end: u64::MAX, anchor: 5 }], 1024, 4096).is_err());
        Ok(())
    }

    #[test]
    fn ernie_wave_io_uploads_fences_and_collects_active_member_slices() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        use cuteafd_ffi::ernie55_flash::draft_head::HeadShard;
        use cuteafd_loader::families::ernie55_flash::fit::{DraftRank, draft_context_arena,
            draft_ring_arena, draft_stage_arena, proposal_arena, wave_pinned};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let cfg = ErnieConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        let dummy = draft_context_arena(0, 128, 1, 64)?;
        let admitted = DraftRank { ranks: 1, ring_layout: cuteafd_core::DsparkRingKvLayout::Fp8, whole_outer: false, state_slots: 64,
            tap_rows: 128, tap_slots: 1,
            context: dummy.clone(),
            rings: draft_ring_arena(0, 64, cuteafd_core::DsparkRingKvLayout::Fp8)?,
            stages: draft_stage_arena(&cfg, 0, 1)?,
            write_descriptor_pinned: cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES,
            wave_pinned: wave_pinned(0),
            arena: dummy,
            projection_scratch: 0,
            proposal: proposal_arena(0, 1)?,
            expert_workspace: Vec::new(),
        };
        let mut io = WaveIo::new(device, 0, &admitted)?;
        let wave_dst = Allocation::new(device, WAVE_INPUT_BYTES, Tag::staging("ernie55_flash/test-wave-dst"))?;
        let phase = Allocation::new(device, 4096 * 256, Tag::staging("ernie55_flash/test-phase"))?;
        let shard = HeadShard::new(0, 1)?;
        let ids_dev = Allocation::new(device, shard.ids(), Tag::staging("ernie55_flash/test-ids"))?;
        let conf_dev = Allocation::new(device, shard.probabilities(), Tag::staging("ernie55_flash/test-conf"))?;
        let before = fixture.events()?.matches('S').count();
        for count in [1usize, 8, 16] {
            let members: Vec<_> = (0..count).map(|slot| Member {
                slot,
                end: 128 + slot as u64,
                anchor: 1000 + slot as u32,
            }).collect();
            let packed = PackedWave::new(&members, 1024, 4096)?;
            unsafe {
                let (tokens, anchors, ops) = io.upload(&packed, wave_dst.buffer, phase.buffer, &stream)?;
                assert_eq!((tokens.bytes, anchors.bytes, ops.windows.bytes),
                    (ROWS * 4, MEMBERS * 4, MEMBERS * 12));
            }
            let mut ids_bytes = vec![0u8; count * (WIDTH + 1) * 4];
            let mut conf_bytes = vec![0u8; count * WIDTH * 4];
            for (m, member) in members.iter().enumerate() {
                let first = m * (WIDTH + 1) * 4;
                ids_bytes[first..first + 4].copy_from_slice(&member.anchor.to_ne_bytes());
                for i in 0..WIDTH {
                    let tok = (2000 + m * WIDTH + i) as u32;
                    let prob = (i + 1) as f32 * 0.1;
                    ids_bytes[first + (i + 1) * 4..first + (i + 2) * 4].copy_from_slice(&tok.to_ne_bytes());
                    let at = (m * WIDTH + i) * 4;
                    conf_bytes[at..at + 4].copy_from_slice(&prob.to_ne_bytes());
                }
            }
            library.copy_h2d(Buffer { bytes: ids_bytes.len(), ..ids_dev.buffer }, &ids_bytes)?;
            library.copy_h2d(Buffer { bytes: conf_bytes.len(), ..conf_dev.buffer }, &conf_bytes)?;
            let predictions = unsafe { io.collect(&members, ids_dev.buffer, conf_dev.buffer, &stream)? };
            assert_eq!(predictions.len(), count);
            for (m, p) in predictions.iter().enumerate() {
                for i in 0..WIDTH {
                    assert_eq!(p.ids[i], (2000 + m * WIDTH + i) as u32);
                    assert!((p.probabilities[i] - (i + 1) as f32 * 0.1).abs() < 1e-6);
                }
            }
        }
        assert_eq!(fixture.events()?.matches('S').count(), before,
            "WaveIo::collect must use BlockingWait instead of stream.drain()");
        Ok(())
    }
    use cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig as ErnieConfig;
}
