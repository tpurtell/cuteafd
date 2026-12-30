//! One GPU1 DFlash owner; the target retains its single embedding and head.
//! The GLM families' binding of the shared device-driven draft bridge
//! (`shared::draft::remote`): taps, input rows, hidden rows and logits. GLM
//! Flash taps the mean of its mHC streams, GLM 5.3 and Mistral Large 4 their
//! plain residual rows; both write only target-side staging on the target stream.
use crate::shared::speculation::dflash::{ContextRow, Draft, DraftGraphs, DraftInput, DraftSeq, DflashDrafter, ReplayDrafter, Rotary, TargetHead, TargetProjection, TAP_ROWS};
use crate::shared::draft::remote::{Prepared, RemoteBridge};
use crate::shared::memory::device::{Allocation, Device, DeviceOwner};
use crate::shared::peer_split::RankDevice;
use crate::shared::token_io::TokenEmbedding;
use anyhow::{ensure, Result};
use cuteafd_ffi::peer_exchange::PeerPlane;
use cuteafd_ffi::programs::VocabularyHead;
use cuteafd_ffi::CuteafdDeviceBuffer;
use std::ffi::c_void;
use crate::shared::memory::Tag;


fn tap_frontier(rows: &[ContextRow]) -> Result<Option<(usize, usize)>> {
    let Some(first) = rows.iter().map(|r| r.tap_row).min() else { return Ok(None) };
    let last = rows.iter().map(|r| r.tap_row).max().unwrap();
    ensure!(last < TAP_ROWS, "remote tap row {last} past {TAP_ROWS}");
    Ok(Some((first, last)))
}

struct TargetBuffers<'a> {
    taps: Allocation<'a>,
    ids: Allocation<'a>,
    input: Allocation<'a>,
    hidden: Allocation<'a>,
    logits: Allocation<'a>,
    head: Option<VocabularyHead<'a>>,
    _head_workspace: Allocation<'a>,
}

pub struct RemoteDflash<'a> {
    pub draft: DeviceOwner<'a, DflashDrafter<'a>>,
    target: DeviceOwner<'a, TargetBuffers<'a>>,
    // The drafter drops before the bridge's stream it borrows.
    bridge: RemoteBridge<'a>,
    rows: usize,
}

impl<'a> RemoteDflash<'a> {
    pub fn new(draft: DeviceOwner<'a, DflashDrafter<'a>>, prepared: Prepared<'a>, target_projection: TargetProjection) -> Result<Self> {
        let library = draft.device.library;
        ensure!(draft.device.id == prepared.stream.device.id, "remote draft owner disagrees with prepared stream");
        let c = &draft.cfg;
        if target_projection == TargetProjection::Bf16 {
            c.require_bf16_head_supported()?;
        }
        let rows = draft.max_batch_sequences().checked_mul(c.block)
            .ok_or_else(|| anyhow::anyhow!("remote draft rows overflow"))?;
        let inventory = cuteafd_loader_plan::placement::draft::remote_dflash_bridge_demands(
            c.hidden as u64, c.vocab as u64, c.taps.len() as u64, rows as u64, 0)?;
        let bridge = RemoteBridge::new(prepared);
        ensure!(bridge.head_rank() == 0 && bridge.head_device() == bridge.target_device(),
            "GLM Flash target head must remain on its owning rank 0");
        let device = Device { library, id: bridge.target_device() };
        let target = device.own(|| {
            let _scope = cuteafd_ffi::memory_ledger::scope("drafter/bridge");
            let alloc = |name| -> Result<Allocation<'a>> {
                let bytes = inventory.demands.iter().find(|d| d.group == name).unwrap().bytes;
                Allocation::new(device, usize::try_from(bytes)?, Tag::drafter_workspace("shared/dflash-bridge"))
            };
            let workspace = alloc("DFlash bridge head scratch")?;
            let head = if target_projection == TargetProjection::Bf16 {
                // SAFETY: this owner retains the scratch until after the head drops.
                Some(unsafe { library.vocabulary_head_rows(workspace.buffer.ptr,
                    c.hidden as u32, rows as u32, c.vocab as u32, cuteafd_ffi::programs::HeadMode::Gemm)? })
            } else { None };
            Ok(TargetBuffers { taps: alloc("DFlash bridge taps")?, ids: alloc("DFlash bridge input ids")?,
                input: alloc("DFlash bridge gathered input")?, hidden: alloc("DFlash bridge normalized hidden")?,
                logits: alloc("DFlash bridge logits")?, head, _head_workspace: workspace })
        })?;
        // Recorded (pushed) weights prime only after their commit lands.
        if !crate::shared::experts::rtx::dense::is_recording() { draft.device.run(|| draft.prepare_workspace())?; }
        Ok(Self { draft, target, bridge, rows })
    }

    /// All draft and target-head first-use work finishes without peer waits.
    pub fn prime(&self, embedding: &TokenEmbedding<'_>, head: TargetHead<'_>) -> Result<()> {
        self.checked(|| {
            self.draft.device.run(|| self.draft.prime_remote())?;
            self.target.device.run(|| {
                let library = self.draft.device.library;
                library.cuda_zero_bytes(self.target.taps.buffer, self.target.taps.buffer.bytes)?;
                library.cuda_zero_bytes(self.target.hidden.buffer, self.target.hidden.buffer.bytes)?;
                for count in 1..=self.draft.max_batch_sequences() {
                    let rows = count * self.draft.cfg.block;
                    embedding.embed(&vec![self.draft.cfg.mask_token; rows], self.target.ids.buffer, 1,
                        self.target.input.buffer, self.bridge.exchange.stream(0))?;
                    self.launch_head(&head, rows, true)?;
                    self.launch_head(&head, rows, false)?;
                    // SAFETY: retire gathers before synchronous ids reuse on the
                    // next width; this target stream has no peer wait during priming.
                    unsafe { library.cuda_stream_synchronize(self.bridge.exchange.stream(0))?; }
                }
                Ok(())
            })
        })
    }

    fn launch_head(&self, head: &TargetHead<'_>, rows: usize, serving: bool) -> Result<()> {
        self.launch_head_at(head, self.target.hidden.buffer.ptr.cast_const(),
            self.target.logits.buffer.ptr, rows, serving, self.bridge.exchange.stream(0))
    }

    fn launch_head_at(&self, head: &TargetHead<'_>, hidden: *const c_void, logits: *mut c_void,
        rows: usize, serving: bool, stream: *mut c_void) -> Result<()> {
        self.target.device.run(|| {
            // The target's BF16 head, by its owner or as a view of the target's weights on this card.
            let weight = match head {
                TargetHead::Bf16(weight) => weight.buffer.ptr,
                TargetHead::Bf16Buffer(buffer) => borrowed_head(buffer, self.target.device.id, self.draft.cfg.vocab, self.draft.cfg.hidden)?,
                TargetHead::Launch(launch) => return launch(hidden, logits.cast(), rows, stream),
            };
            self.draft.cfg.require_bf16_head_supported()?;
            let program = self.target.head.as_ref().ok_or_else(|| anyhow::anyhow!("BF16 bridge head was not prepared before serving"))?;
            if serving {
                // SAFETY: target-owned weight and admitted scratch stay live on this stream.
                unsafe { crate::shared::draft::launch_bf16_head(program, hidden.cast(), weight.cast(), logits.cast(), rows, stream) }
            } else {
                // SAFETY: target head and admitted operands share the target stream.
                unsafe { crate::shared::speculation::dflash::launch_draft_head(self.draft.device.library, program, hidden,
                    weight.cast_const(), logits.cast(), rows, self.draft.cfg.hidden, self.draft.cfg.vocab, stream,
                    self.draft.draft_head_mode()) }
            }
        })
    }

    pub fn replay_write_ranges(&self) -> Vec<(i32, String, CuteafdDeviceBuffer)> {
        let mut ranges: Vec<_> = self.draft.replay_write_ranges().into_iter()
            .map(|(name, buffer)| (self.draft.device.id, name, buffer)).collect();
        for (name, buffer) in [("taps", &self.target.taps), ("ids", &self.target.ids),
            ("input", &self.target.input), ("hidden", &self.target.hidden),
            ("logits", &self.target.logits), ("head_workspace", &self.target._head_workspace)] {
            ranges.push((self.target.device.id, format!("bridge/{name}"), buffer.buffer));
        }
        ranges
    }

    pub fn require_live(&self) -> Result<()> { self.bridge.require_live() }

    /// The bridge stream used to record and replay the draft graph.
    pub(super) fn graph_stream(&self) -> &crate::shared::memory::device::Stream<'a> { &self.bridge.stream }

    /// The drafter's stream on its own GPU.
    pub fn draft_stream(&self) -> *mut c_void { self.bridge.stream.raw }

    pub fn publish_abort(&self) -> Result<()> { self.bridge.publish_abort() }

    pub fn synchronize(&self) -> Result<()> { self.bridge.synchronize() }

    pub fn finish_request(&self) -> Result<()> { self.bridge.finish_request() }

    pub fn finish_terminal(&self, drained: bool) { self.bridge.finish_terminal(drained) }

    fn checked<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> { self.bridge.checked(work) }

    /// [`Self::tap_streams_at`] for plain `[rows, hidden]` residual rows.
    pub fn tap_at(&self, layer: usize, hidden: *const c_void, first: usize, n: usize, to: usize) -> Result<()> {
        let Some(index) = self.draft.tap_index(layer) else { return Ok(()) };
        let c = &self.draft.cfg;
        let width = c.taps.len() * c.hidden;
        ensure!(to.checked_add(n).is_some_and(|end| end <= TAP_ROWS), "remote tap rows exceed {TAP_ROWS}");
        self.checked(|| self.bridge.exchange.on(0, || {
            // SAFETY: target rows are final on its stream; admitted local tap
            // storage outlives every captured graph and its queued reader.
            unsafe { self.draft.device.library.glm_dflash_tap(
                hidden.cast::<u8>().add(first * c.hidden * 2).cast(),
                self.target.taps.buffer.ptr.cast::<u8>().add(to * width * 2).cast(),
                n, c.hidden, width, index * c.hidden, self.bridge.exchange.stream(0)) }
        }))
    }

    /// The bridge's target-side owners, for the startup census.
    pub fn bridge_buffers(&self) -> [(&'static str, CuteafdDeviceBuffer); 6] {
        self.bridge_target_owners().map(|(name, _, buffer)| (name, buffer))
    }

    /// The bridge's target-side owners paired with their planner group labels.
    pub fn bridge_target_owners(&self) -> [(&'static str, &'static str, CuteafdDeviceBuffer); 6] {
        [
            ("taps", "DFlash bridge taps", self.target.taps.buffer),
            ("ids", "DFlash bridge input ids", self.target.ids.buffer),
            ("input", "DFlash bridge gathered input", self.target.input.buffer),
            ("hidden", "DFlash bridge normalized hidden", self.target.hidden.buffer),
            ("logits", "DFlash bridge logits", self.target.logits.buffer),
            ("head_workspace", "DFlash bridge head scratch", self.target._head_workspace.buffer),
        ]
    }

    /// The bridge's peer-exchange control, receive, and abort owners on both GPUs.
    pub fn bridge_exchange_buffers(&self) -> Vec<(usize, String, CuteafdDeviceBuffer)> {
        self.bridge.exchange.allocation_buffers()
    }

    /// Target graph segments write only their own staging. Remote work is
    /// enqueued by `update`, never while a rank0 segment is being captured.
    pub fn tap_streams_at(&self, layer: usize, streams: *const c_void, hc: usize, first: usize,
        n: usize, to: usize) -> Result<()> {
        let Some(index) = self.draft.tap_index(layer) else { return Ok(()) };
        let c = &self.draft.cfg;
        let width = c.taps.len() * c.hidden;
        ensure!(to.checked_add(n).is_some_and(|end| end <= TAP_ROWS), "remote tap rows exceed {TAP_ROWS}");
        self.checked(|| self.bridge.exchange.on(0, || {
            // SAFETY: target rows are final on its stream; admitted local tap
            // storage outlives every captured graph and its queued reader.
            unsafe { self.draft.device.library.glm_dflash_tap_mean(
                streams.cast::<u8>().add(first * hc * c.hidden * 2).cast(),
                self.target.taps.buffer.ptr.cast::<u8>().add(to * width * 2).cast(),
                n, c.hidden, hc, width, index * c.hidden, self.bridge.exchange.stream(0)) }
        }))
    }

    pub fn validate_target_peer(&self, producer: RankDevice) -> Result<()> {
        self.bridge.validate_target_peer(producer)
    }

    pub fn update(&self, rows: &[ContextRow]) -> Result<()> { self.update_at(rows, None) }

    /// [`Self::update`] for rows whose rotary positions are not their places in the sequence.
    pub fn update_rotary(&self, rows: &[ContextRow], rotary: &[Rotary]) -> Result<()> { self.update_at(rows, Some(rotary)) }

    fn update_at(&self, rows: &[ContextRow], rotary: Option<&[Rotary]>) -> Result<()> {
        let Some((first, last)) = tap_frontier(rows)? else { return Ok(()) };
        let pitch = self.draft.cfg.taps.len() * self.draft.cfg.hidden * 2;
        self.checked(|| {
            self.draft.device.run(|| self.draft.update_at(rows, rotary, || {
                // SAFETY: the checked row frontier is inside both tap owners.
                let plane = unsafe { PeerPlane {
                    source: self.target.taps.buffer.ptr.cast::<u8>().add(first * pitch).cast(),
                    destination: self.draft.taps.buffer.ptr.cast::<u8>().add(first * pitch).cast(),
                    rows: (last - first + 1) as u64, row_bytes: pitch as u64,
                    source_pitch: pitch as u64, destination_pitch: pitch as u64,
                } };
                // Waits for the previous acknowledgement, pushes, and orders the
                // draft-side wait behind the cooperative peer target producer.
                self.bridge.publish_context(&[plane])
            }))?;
            self.bridge.acknowledge_context()
        })
    }

    pub fn put_taps(&self, rows: &[u8]) -> Result<()> {
        self.checked(|| {
            ensure!(rows.len() <= self.target.taps.buffer.bytes, "remote replay taps past staging capacity");
            self.synchronize()?;
            self.target.device.run(|| self.draft.device.library.copy_h2d(
                CuteafdDeviceBuffer { bytes: rows.len(), ..self.target.taps.buffer }, rows))
        })
    }

    pub fn draft_device(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_device_from(sequences, None, embedding, head, true, None)
    }

    /// [`Self::draft_device`] for sequences whose block rows stand `shifts` ahead of their places in the sequence for
    /// the rotary embedding.
    pub fn draft_device_rotary(&self, sequences: &[DraftSeq], shifts: &[i64], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_device_from(sequences, Some(shifts), embedding, head, true, None)
    }

    pub fn draft_device_diagnostic(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_device_from(sequences, None, embedding, head, false, None)
    }

    pub(super) fn draft_device_from(&self, sequences: &[DraftSeq], shifts: Option<&[i64]>, embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>, serving: bool, graphs: Option<&DraftGraphs<'a>>) -> Result<Vec<Draft>> {
        ensure!(graphs.is_none() || (serving && shifts.is_none()), "remote graph outside ordinary serving");
        self.checked(|| {
            let input = |ids: &[u32], out: CuteafdDeviceBuffer, stream: *mut c_void| {
                ensure!(stream == self.bridge.stream.raw && ids.len() <= self.rows, "remote draft input capacity/stream");
                self.target.device.run(|| embedding.embed(ids, self.target.ids.buffer, 1,
                    self.target.input.buffer, self.bridge.exchange.stream(0)))?;
                self.bridge.send_input(self.target.input.buffer.ptr.cast_const(), out.ptr,
                    ids.len() * embedding.hidden() * 2)
            };
            let launch = |hidden: *const c_void, logits: *mut f32, rows: usize, stream: *mut c_void| {
                ensure!(stream == self.bridge.stream.raw && rows <= self.rows, "remote draft head capacity/stream");
                self.bridge.round_trip_head(hidden, self.target.hidden.buffer.ptr,
                    rows * self.draft.cfg.hidden * 2,
                    |hidden, logits, stream| self.launch_head_at(&head, hidden, logits, rows, serving, stream),
                    self.target.logits.buffer.ptr.cast_const(), logits.cast(), rows * self.draft.cfg.vocab * 4)
            };
            self.draft.device.run(|| match (shifts, graphs) {
                (_, Some(graphs)) => self.draft.draft_graphed(sequences, DraftInput::Launch(&input),
                    TargetHead::Launch(Box::new(launch)), graphs, &self.bridge.stream),
                (None, None) => self.draft.draft_device_with(sequences, &input, TargetHead::Launch(Box::new(launch))),
                (Some(shifts), None) => self.draft.draft_device_with_rotary(sequences, shifts, &input, TargetHead::Launch(Box::new(launch))),
            })
        })
    }
}

impl Drop for RemoteDflash<'_> {
    fn drop(&mut self) {
        // No complete owner (including target graph operands) may release its
        // storage unless the engine and this extra compute stream drained.
        crate::shared::decode_graph::fatal_drain(self.synchronize(), "remote DFlash owner");
    }
}

/// The weight of a head borrowed from the target: it must be the whole BF16 `[vocab, hidden]` on the card that launches it.
fn borrowed_head(buffer: &CuteafdDeviceBuffer, device: i32, vocab: usize, hidden: usize) -> Result<*mut c_void> {
    ensure!(buffer.device_id == device && !buffer.ptr.is_null() && buffer.bytes == vocab * hidden * 2,
        "the bridge's head is borrowed from device {} with {} bytes, not from the target's card with [{vocab}, {hidden}] in BF16",
        buffer.device_id, buffer.bytes);
    Ok(buffer.ptr)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_borrowed_head_is_the_whole_bf16_matrix_on_the_targets_card() {
        let (vocab, hidden) = (157_184, 4096);
        let head = CuteafdDeviceBuffer { ptr: 64 as *mut c_void, bytes: vocab * hidden * 2, device_id: 0, flags: 0 };
        assert_eq!(borrowed_head(&head, 0, vocab, hidden).unwrap(), head.ptr);
        for wrong in [CuteafdDeviceBuffer { device_id: 1, ..head }, CuteafdDeviceBuffer { bytes: 384 * 512 * 2, ..head },
            CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), ..head }] {
            assert!(borrowed_head(&wrong, 0, vocab, hidden).unwrap_err().to_string().contains("[157184, 4096] in BF16"));
        }
    }

    use super::*;
    use crate::shared::draft::remote::{HIDDEN, INPUT};
    use crate::shared::memory::device::Stream;
    use crate::shared::peer_split::TerminalState;
    use cuteafd_ffi::NativeLibrary;

    fn row(tap_row: usize) -> ContextRow { ContextRow { tap_row, slot: 0, position: tap_row } }

    #[test]
    fn tap_frontier_is_empty_or_bounded_and_keeps_holes() {
        assert_eq!(tap_frontier(&[]).unwrap(), None);
        assert_eq!(tap_frontier(&[row(5), row(2), row(5)]).unwrap(), Some((2, 5)));
        assert_eq!(tap_frontier(&[row(TAP_ROWS - 1)]).unwrap(), Some((TAP_ROWS - 1, TAP_ROWS - 1)));
        assert!(tap_frontier(&[row(TAP_ROWS)]).is_err());
    }

    /// Component transport/ownership gate, not a target-model quality gate.
    #[test]
    #[ignore = "requires both RTX GPUs, native CUDA library and explicit checkpoint paths"]
    fn remote_dflash_cuda_matches_local_and_drains_terminal_waits() -> Result<()> {
        use crate::shared::speculation::dflash::{self, DflashConfig};
        use crate::shared::fp8_linear::{Fp8Rows, Fp8Scales};
        use crate::shared::memory::DeviceAllocation;
        use crate::shared::token_io::{EmbedPlacement, EmbedSource};
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
        use std::os::unix::fs::FileExt;
        use std::path::PathBuf;

        let target_path = PathBuf::from(std::env::var("CUTEAFD_REMOTE_DFLASH_TARGET")?);
        let draft_path = PathBuf::from(std::env::var("CUTEAFD_REMOTE_DFLASH_CHECKPOINT")?);
        // SAFETY: this library outlives every fixture stream and device owner.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let programs = library.programs()?.with_manifest(&PathBuf::from(std::env::var("CUTEAFD_PROGRAM_MANIFEST")?))?;
        let device = Device { library: &library, id: 0 };
        let lead = Stream::new(device)?;
        let peer_target = Stream::new(Device { library: &library, id: 1 })?;
        let cfg = DflashConfig::read(&draft_path)?;
        let inventory = Checkpoint::open_for_role(&target_path, "remote-draft-component", |name|
            name.ends_with("embed_tokens.weight") || name == "lm_head.weight")?;
        let embedding_tensor = inventory.tensors.iter().find(|t| t.meta.name.ends_with("embed_tokens.weight"))
            .ok_or_else(|| anyhow::anyhow!("target embedding tensor missing"))?;
        let head_tensor = inventory.tensors.iter().find(|t| t.meta.name == "lm_head.weight")
            .ok_or_else(|| anyhow::anyhow!("target head tensor missing"))?;
        ensure!(head_tensor.meta.shape == [cfg.vocab, cfg.hidden]
            && head_tensor.meta.dtype == cuteafd_core::DType::Bf16, "component target head geometry/dtype");
        let (embedding, ()) = TokenEmbedding::load(&library, EmbedSource::new(&target_path,
            &embedding_tensor.shard, &embedding_tensor.meta, cfg.hidden)?, EmbedPlacement::Gpu, || Ok(()))?;
        let head = DeviceAllocation::new(&library, usize::try_from(head_tensor.meta.byte_length)?, crate::shared::memory::TEST)?;
        let mut head_bytes = vec![0; head.buffer.bytes];
        std::fs::File::open(target_path.join(&head_tensor.shard))?
            .read_exact_at(&mut head_bytes, head_tensor.meta.byte_offset)?;
        library.copy_h2d(head.buffer, &head_bytes)?;
        drop(head_bytes);
        let file = dflash::prefetch(&draft_path).join().map_err(|_| anyhow::anyhow!("fixture draft read panicked"))??;
        let mask = embedding.host_rows(&[cfg.mask_token])?;
        for representation in [GlmDraftRepresentation::Fp8Only, GlmDraftRepresentation::Bf16Only] {
            let prepared = Prepared::new(&library, RankDevice { device: 0, stream: lead.raw },
                RankDevice { device: 1, stream: peer_target.raw }, 0, "remote-dflash-component", crate::shared::draft::remote::decode_extent(4 * cfg.block, cfg.hidden, cfg.vocab, 0)?)?;
            let local = DflashDrafter::load(&library, &programs, crate::shared::speculation::dflash::TargetProjection::Bf16, &draft_path, file.clone(), lead.raw, 4, 4,
                mask.clone(), true, representation, Fp8Scales::Pow2, Fp8Rows::W8a8, cuteafd_core::GqaPlaneKvLayout::Bf16)?;
            let draft_device = prepared.stream.device;
            let draft = draft_device.own(|| DflashDrafter::load(&library, &programs, TargetProjection::Native, &draft_path, file.clone(),
                prepared.stream.raw, 4, 4, mask.clone(), true, representation, Fp8Scales::Pow2, Fp8Rows::W8a8, cuteafd_core::GqaPlaneKvLayout::Bf16))?;
            let remote = RemoteDflash::new(draft, prepared, TargetProjection::Bf16)?;
            let result = (|| -> Result<()> {
                remote.prime(&embedding, TargetHead::Bf16(&head))?;
                let width = cfg.taps.len() * cfg.hidden;
                for round in 0..8 {
                    let count = [1, 2, 4, 2][round % 4];
                    let position = 8 + round;
                    // Nonzero BF16 taps and holes exercise frontier copies, ring
                    // reuse and sequence-count changes without a target executor.
                    let taps: Vec<u8> = (0..8 * width).flat_map(|i| {
                        let value = if (i + round) % 3 == 0 { 0x3d80u16 } else { 0xbd00u16 };
                        value.to_le_bytes()
                    }).collect();
                    let context: Vec<_> = (0..count).map(|slot| ContextRow {
                        tap_row: 1 + slot * 2, slot, position: position - 1 }).collect();
                    let sequences: Vec<_> = (0..count).map(|slot| DraftSeq { slot,
                        anchor: (1 + slot + round) as u32, position, valid_from: 7 }).collect();
                    local.put_taps(&taps)?;
                    local.update(&context)?;
                    lead.drain()?;
                    let expected = local.draft_device(&sequences, &embedding, TargetHead::Bf16(&head))?;
                    let expected_hidden = local.last_hidden(count)?;
                    remote.put_taps(&taps)?;
                    remote.update(&context)?;
                    let actual = remote.draft_device(&sequences, &embedding, TargetHead::Bf16(&head))?;
                    let actual_hidden = remote.last_hidden(count)?;
                    ensure!(expected_hidden == actual_hidden, "remote hidden mismatch {representation:?} round {round}");
                    for (expected, actual) in expected.iter().zip(&actual) {
                        ensure!(expected.tokens == actual.tokens, "remote token mismatch {representation:?} round {round}");
                        let bits = |draft: &Draft| draft.features.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
                        ensure!(bits(expected) == bits(actual), "remote selector mismatch {representation:?} round {round}");
                    }
                    lead.drain()?;
                }
                // Queue genuine unmatched CUDA waits on both sides, then fail
                // validation before metadata uploads or any blocking drain.
                remote.bridge.exchange.wait(0, HIDDEN)?;
                remote.bridge.exchange.wait(1, INPUT)?;
                for rank in 0..2 {
                    remote.bridge.exchange.on(rank, || {
                        // SAFETY: query observes live fixture-owned streams.
                        ensure!(!unsafe { library.cuda_stream_query(remote.bridge.exchange.stream(rank))? },
                            "fixture wait unexpectedly completed on rank {rank}");
                        Ok(())
                    })?;
                }
                ensure!(remote.put_taps(&vec![0; remote.target.taps.buffer.bytes + 1]).is_err(),
                    "invalid remote staging must fail");
                ensure!(remote.require_live().is_err(), "terminal remote bridge became reusable");
                lead.drain()?;
                remote.synchronize()?;
                remote.finish_terminal(true);
                ensure!(remote.bridge.exchange.terminal_state() == TerminalState::Drained,
                    "remote bridge did not finish terminal drainage");
                eprintln!("remote_dflash_component representation={representation:?} rounds=8 hidden_exact=true tokens_exact=true selector_exact=true terminal_drained=true target_quality=false");
                Ok(())
            })();
            if result.is_err() {
                crate::shared::decode_graph::fatal_drain(remote.publish_abort(), "remote component abort");
            }
            crate::shared::decode_graph::fatal_drain(lead.drain(), "remote component target");
            crate::shared::decode_graph::fatal_drain(remote.synchronize(), "remote component draft");
            result?;
        }
        Ok(())
    }
}

impl ReplayDrafter for RemoteDflash<'_> {
    fn block(&self) -> usize { self.draft.cfg.block }
    fn sequences(&self) -> usize { self.draft.max_batch_sequences() }
    fn resident_modes(&self) -> Vec<crate::shared::speculation::dflash::ReplayMode> { self.draft.resident_modes() }
    fn context(&self, taps: &[u8], first: usize) -> Result<()> {
        let width = self.draft.cfg.taps.len() * self.draft.cfg.hidden * 2;
        ensure!(taps.len() % width == 0, "remote replay tap row width");
        self.put_taps(taps)?;
        self.update(&(0..taps.len() / width).map(|r| ContextRow { tap_row: r, slot: 0,
            position: first + r }).collect::<Vec<_>>())?;
        self.synchronize()
    }
    fn draft_tokens(&self, _: &[(usize, u32, usize)], _: &[u8], _: *const c_void) -> Result<Vec<Vec<u32>>> {
        anyhow::bail!("GPU1 DFlash replay requires the target-owned bridge callback")
    }
    fn tap_rows(&self) -> usize { TAP_ROWS }
    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
        self.draft.device.run(|| self.draft.last_hidden(sequences))
    }
}
