//! NextN catch-up on the target's physical history pages. The shared NextN block
//! splitter and input gathering apply here. The target parity pool already owns
//! admission, writable-tail forks, snapshot lifetimes and release on cancellation.
use super::*;
use crate::shared::bms_seal::{append_pieces, commit_seals, BmsSeal};

/// Catch-up stops once both banks are written. No selection, peer query pushes,
/// attention, experts or head. In particular it cannot overwrite target logits.
pub(super) fn update_ops(first: &[Op]) -> Result<Vec<Op>> {
    let end = first.iter().position(|op| matches!(op, Op::Program { kernel: Kernel::IndexPost, .. }))
        .context("native MTP lacks the index writer")?;
    let ops: Vec<_> = first[..=end].iter().filter(|op| !matches!(op,
        Op::Project { matrix: Matrix::QB, .. } |
        Op::Program { kernel: Kernel::Absorb | Kernel::QueryRope, .. } |
        Op::Push { swap: Swap::Queries, .. })).cloned().collect();
    ensure!(ops.iter().any(|op| matches!(op, Op::Program { kernel: Kernel::RankPack, .. })), "missing native MTP latent writer");
    ensure!(ops.iter().all(|op| !op.reads_table() && !op.per_sequence()), "native MTP cache writer reads history");
    Ok(ops)
}

#[derive(Default)]
struct Update<'a> {
    spans: Vec<Span<'a>>,
    tokens: Vec<u32>,
    inputs: Vec<Input>,
    /// (slot, final target hidden row)
    pending: Vec<(usize, usize)>,
    /// Image injection follows the successor token, including across unit boundaries.
    media: MediaChunk,
}

/// The predictor's shifted first row can still finish the previous page,
/// even for a verify launch clamped to a single target page. Complete its
/// seal before any row of the following page reuses the same BF16 slot.
#[derive(Default)]
struct Piece<'a> {
    spans: Vec<Span<'a>>,
    rows: Range<usize>,
    slots: Vec<i32>,
    seals: Vec<BmsSeal>,
}

fn pieces<'a>(spans: &[Span<'a>], bms: bool) -> Result<Vec<Piece<'a>>> {
    let mut out = Vec::new();
    let mut part = Piece::default();
    for span in spans {
        for rows in append_pieces(span.start..span.start + span.rows, bms) {
            if rows.start > span.start {
                let next = part.rows.end;
                out.push(part);
                part = Piece { rows: next..next, ..Default::default() };
            }
            part.spans.push(Span { start: rows.start, rows: rows.len(), ..*span });
            part.rows.end += rows.len();
            if bms {
                let slot = i32::try_from(span.slot)?;
                part.slots.extend(std::iter::repeat_n(slot, rows.len()));
                part.seals.extend(commit_seals(slot, span.pages, PAGE_ROWS, rows.start, rows.end)?);
            }
        }
    }
    if !part.rows.is_empty() { out.push(part); }
    Ok(out)
}

fn append_media(dest: &mut MediaChunk, offset: usize, media: &MediaChunk, rows: Range<usize>, pitch: usize) -> Result<()> {
    if media.indices.is_empty() { return Ok(()); }
    let from = media.indices.partition_point(|&row| (row as usize) < rows.start);
    let to = media.indices.partition_point(|&row| (row as usize) < rows.end);
    for &row in &media.indices[from..to] {
        dest.indices.push((offset + (row as usize - rows.start)).try_into()?);
    }
    dest.features.extend_from_slice(media.features.get(from*pitch..to*pitch).context("short MTP image rows")?);
    Ok(())
}

impl<'a> Update<'a> {
    fn block(spans: &[Span<'a>], updates: &[Catchup], block: &[(usize, usize, usize)], media: &MediaChunk, pitch: usize) -> Result<Self> {
        let mut out = Self::default();
        for &(index, offset, rows) in block {
            let (s, u) = (&spans[index], &updates[index]);
            ensure!(s.slot == u.slot && s.start == u.start && s.rows == u.tokens.len(), "misaligned native MTP catch-up");
            let (start, first) = (u.start + offset, u.first + offset);
            out.pending.push((s.slot, first + rows - 1));
            let skip = usize::from(start == 0);
            if skip == rows { continue; }
            out.spans.push(Span { start: start.saturating_sub(1), rows: rows - skip, ..*s });
            if start > 0 { out.inputs.push(Input::Sidecar(s.slot.try_into()?)); }
            out.inputs.extend((first..first + rows - 1).map(Input::Source));
            append_media(&mut out.media, out.tokens.len(), media, first + skip..first + rows, pitch)?;
            out.tokens.extend_from_slice(&u.tokens[offset + skip..offset + rows]);
        }
        Ok(out)
    }
}

impl<'a> Engine<'a> {
    /// Queue the exact successor-shifted cache from the final-normed target hidden.
    /// The verify wave aliases the draft workspace, so stage *all* kept inputs and
    /// their new pending rows before the first projection can clobber a target row.
    pub(crate) fn mtp_update(&self, wave: usize, spans: &[Span<'_>], updates: &[Catchup], media: &MediaChunk) -> Result<()> {
        let native = self.mtp.as_ref().context("missing native MTP")?;
        let capacity = self.layout.decode_rows;
        let blocks = driver::blocks(updates, capacity);
        ensure!(spans.len() == updates.len() && (wave > 0 || blocks.len() <= 1), "native MTP catch-up exceeds verify capacity");
        let (lead, pitch) = (self.lead(), self.cfg.hidden * 2);
        let source = self.buffer(0, wave, Buf::Input)?;
        let staged = self.buffer(0, 0, Buf::CycleInput)?;
        let pending = view(native.pending.buffer, 0, native.slots * pitch)?;
        for block in blocks {
            let update = Update::block(spans, updates, &block, media, pitch)?;
            lead.stream.device.run(|| {
                for (input, dest, rows) in driver::gather(&update.inputs) {
                    let (from, first) = match input {
                        Input::Source(row) => (source, row),
                        Input::Sidecar(slot) => (pending, slot as usize),
                        Input::Feedback(_) => bail!("feedback in native MTP commit"),
                    };
                    self.copy_hidden(staged, dest, from, first, rows)?;
                }
                for &(slot, row) in &update.pending { self.copy_hidden(pending, slot, source, row, 1)?; }
                Ok(())
            })?;
            if update.tokens.is_empty() { continue; }
            for piece in pieces(&update.spans, native.banks[0].bms.is_some())? {
                let live = piece.rows.len();
                let mut part = MediaChunk::default();
                let images = if live == update.tokens.len() { &update.media } else {
                    append_media(&mut part, 0, &update.media, piece.rows.clone(), pitch)?;
                    &part
                };
                if let Some(bms) = &lead.bms { lead.upload(bms.pages.slots(true)?, bytes(&piece.slots))?; }
                let bucket = self.bucket(live);
                let geometry = WindowPages::new(&self.cfg, self.gpus.len());
                let tables = (0..self.gpus.len()).map(|rank|
                    StepTables::mtp_update(&self.layout, geometry, &piece.spans, bucket, rank)).collect::<Result<Vec<_>>>()?;
                self.count_rows(live, bucket)?;
                for (gpu, table) in self.gpus.iter().zip(&tables) {
                    gpu.write(0, Buf::RopePositions, bytes(&table.rope_positions))?;
                    gpu.write(0, Buf::HistorySlots, bytes(&table.history_slots))?;
                }
                let frame = Frame { wave: 0, route: self.decode_route, tables, gathered: None, seals: None };
                lead.stream.device.run(|| native.fuse(self, piece.rows.start, &update.tokens[piece.rows.clone()], &frame.tables[0].positions[..live], images))?;
                let cycle = if wave == 0 { Cycle::Verify } else { Cycle::Prefill };
                native.update.run(self, native, &frame, cycle, || bail!("unexpected head in native MTP catch-up"))?;
                if let Some(draft) = &native.banks[0].bms { draft.seal(&piece.seals)?; }
            }
            // A record-only launch has no final TP reduction. Order the next
            // broadcast into rank one's Hidden after its last consumer here.
            if let Some(exchange) = &self.exchange {
                exchange.halves.signal(1, DIRECT)?;
                exchange.halves.wait(0, DIRECT)?;
            }
        }
        Ok(())
    }

    pub(super) fn copy_hidden(&self, dst: Buffer, to: usize, src: Buffer, from: usize, rows: usize) -> Result<()> {
        let (pitch, stream) = (self.cfg.hidden * 2, &self.lead().stream);
        let bytes = rows * pitch;
        let (dst, src) = (view(dst, to * pitch, bytes)?, view(src, from * pitch, bytes)?);
        // SAFETY: disjoint, bounds-checked BF16 planes on the lead stream. Engine
        // lifetime and terminal drain cover every record and pending-row copy.
        unsafe { copy_device_ordered(stream.device.library, dst, src, bytes, stream.raw) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_glm54::families::glm54::testing;
    use cuteafd_loader_io::media::rope::RopePositions;

    #[test]
    fn native_mtp_bms_seals_only_completed_shifted_pages_before_reusing_their_slots() -> Result<()> {
        use super::super::super::super::schedule::Value;
        use cuteafd_core::MlaKvLayout;
        let rope = RopePositions::default();
        let spans = [Span { slot: 3, pages: &[7, 6], start: 63, rows: 3, rope: &rope },
            Span { slot: 1, pages: &[8, 9], start: 62, rows: 2, rope: &rope }];
        let chunks = pieces(&spans, true)?;
        assert_eq!(chunks.len(), 2);
        assert_eq!((&chunks[0].rows, &chunks[1].rows), (&(0..1), &(1..5)));
        assert_eq!(chunks[0].slots, [3]);
        assert_eq!(chunks[1].slots, [3, 3, 1, 1]);
        assert_eq!(chunks[0].seals, [BmsSeal { slot: 3, unit: 7, row: 0, start: -1 }]);
        assert_eq!(chunks[1].seals, [BmsSeal { slot: 1, unit: 8, row: 0, start: -1 }]);
        assert_eq!(pieces(&spans, false)?.len(), 1);
        let cfg = GlmLoopConfig::from_hf(&testing::config())?.with_kv_cache(MlaKvLayout::I4m);
        for reuse in [false, true] {
            let ops = Schedule::mtp_step(&cfg, false, reuse);
            assert!(ops.iter().any(|op| matches!(op, Op::Program { kernel: Kernel::RankPack, pointers, scalars }
                if pointers.iter().any(|(_, buf)| *buf == Buf::OpenRows(0)) && scalars.contains(&Value::OpenStride(64 * 512)))));
        }
        Ok(())
    }

    #[test]
    fn native_mtp_catchup_writes_both_banks_without_peer_queries_or_logits() -> Result<()> {
        let cfg = GlmLoopConfig::from_hf(&testing::config())?;
        for pair in [false, true] {
            let ops = update_ops(&Schedule::mtp_step(&cfg, pair, false))?;
            let kernels: Vec<_> = ops.iter().filter_map(|op| match op { Op::Program { kernel, .. } => Some(*kernel), _ => None }).collect();
            assert_eq!(kernels, [Kernel::RopeRows, Kernel::Norm, Kernel::RankPack, Kernel::IndexPost]);
            for op in &ops {
                if let Op::Program { pointers, .. } = op {
                    assert!(pointers.iter().all(|(_, buf)| !matches!(buf, Buf::Positions | Buf::WindowSlots | Buf::PageTable |
                        Buf::WindowTable | Buf::CacheLengths | Buf::TopkLengths)));
                }
            }
            assert_eq!(ops.iter().filter(|op| op.joins()).count(), usize::from(pair));
            assert_eq!(ops.iter().filter(|op| matches!(op, Op::Share)).count(), usize::from(pair));
        }
        Ok(())
    }

    #[test]
    fn native_mtp_catchup_leaves_one_pending_across_blocks_and_shifts_media() -> Result<()> {
        let rope = RopePositions::default();
        let spans = [Span { slot: 1, pages: &[0, 1, 2], start: 0, rows: 130, rope: &rope }];
        let updates = [Catchup { slot: 1, start: 0, tokens: (0..130).collect(), first: 0 }];
        let media = MediaChunk { indices: vec![63, 64, 128], features: vec![1, 2, 3, 4, 5, 6], ..Default::default() };
        let mut next = 0;
        let mut features = Vec::new();
        for block in driver::blocks(&updates, 64) {
            let launch = Update::block(&spans, &updates, &block, &media, 2)?;
            assert_eq!(launch.spans[0].start, next);
            for (row, (&token, input)) in launch.tokens.iter().zip(&launch.inputs).enumerate() {
                assert_eq!(token as usize, next + 1);
                assert_eq!(*input, if row == 0 && next > 0 { Input::Sidecar(1) } else { Input::Source(next) });
                next += 1;
            }
            assert_eq!(launch.pending, [(1, next)]);
            for (&row, bytes) in launch.media.indices.iter().zip(launch.media.features.chunks_exact(2)) {
                features.push((launch.tokens[row as usize], bytes.to_vec()));
            }
        }
        assert_eq!(next, 129);
        assert_eq!(features, [(63, vec![1, 2]), (64, vec![3, 4]), (128, vec![5, 6])]);
        Ok(())
    }

    #[test]
    fn native_mtp_rebuilds_only_kept_rows_and_skips_rejected_hidden() -> Result<()> {
        let rope = RopePositions::default();
        // First member accepts its anchor, second is cancelled, third keeps three of four.
        let spans = [Span { slot: 2, pages: &[2, 3], start: 64, rows: 1, rope: &rope },
            Span { slot: 1, pages: &[4, 5], start: 63, rows: 3, rope: &rope }];
        let updates = [Catchup { slot: 2, start: 64, tokens: vec![7], first: 0 },
            Catchup { slot: 1, start: 63, tokens: vec![9, 10, 11], first: 7 }];
        let blocks = driver::blocks(&updates, 64);
        let update = Update::block(&spans, &updates, &blocks[0], &MediaChunk::default(), 2)?;
        assert_eq!(update.inputs, [Input::Sidecar(2), Input::Sidecar(1), Input::Source(7), Input::Source(8)]);
        assert_eq!(update.pending, [(2, 0), (1, 9)]);
        assert_eq!(update.tokens, [7, 9, 10, 11]);
        assert_eq!(update.spans.iter().map(|s| (s.slot, s.start, s.rows)).collect::<Vec<_>>(), [(2, 63, 1), (1, 62, 3)]);
        Ok(())
    }
}
