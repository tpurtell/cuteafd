//! What a pushed arena still needs once its bytes have landed: parts of it are read back, changed on the host and
//! written up again, in one window of pinned memory and with several threads. Nothing is in flight when a call returns.
//! That holds because a failed drain aborts the process. With a drain that returns instead, [`rewrite`] must not be used:
//! its window would be filled again or freed under a copy that still uses it.
use super::{HostAllocation, device::Stream, weight_arena::DeliveredArena};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::CuteafdHostBuffer;

/// Threads of one rank that change bytes at once.
pub(super) const THREADS: usize = 8;
/// The most pinned bytes of a window, unless a single piece needs more. The receive ring is larger, is gone by then and
/// sets the admitted peak, so a window costs no memory in the plan.
pub(super) const WINDOW: usize = 96 << 20;

/// `read` bytes at `at` become `write` bytes at the same place. Nothing is read back for a piece with `read` 0.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub at: usize,
    pub read: usize,
    pub write: usize,
}

/// The pinned bytes for `pieces`: all of them at once, or `most` bytes, at least the largest one.
pub(super) fn window(most: usize, pieces: impl IntoIterator<Item = Result<Piece>>) -> Result<usize> {
    let (mut all, mut largest) = (0usize, 0usize);
    for piece in pieces {
        let piece = piece?;
        let bytes = piece.read.checked_add(piece.write).context("push window overflow")?;
        all = all.saturating_add(bytes);
        largest = largest.max(bytes);
    }
    Ok(all.min(most).max(largest))
}

/// The part of the pinned `window` that starts at `offset`.
pub(super) fn part(window: CuteafdHostBuffer, offset: usize, bytes: usize) -> Result<CuteafdHostBuffer> {
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= window.bytes), "part outside the pinned push window");
    // SAFETY: the checked offset stays inside the allocation of `window`.
    Ok(CuteafdHostBuffer { ptr: unsafe { window.ptr.cast::<u8>().add(offset) }.cast(), bytes, flags: window.flags })
}

/// Neighbours on the device as one copy each.
fn runs(ranges: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in ranges {
        match out.last_mut() {
            Some((start, len)) if *start + *len == at => *len += bytes,
            _ => out.push((at, bytes)),
        }
    }
    out
}

/// Runs `work(what, input, output)` for every piece: `input` is what landed there, `output` takes its place. Only the
/// pieces of one window are kept at a time. A rank has thousands per GiB, and the plan counts no memory for them.
/// A round takes at most `most` bytes of `scratch`, or one larger piece. Neighbours go up as one copy, so pieces in the order
/// of the arena take the fewest. Returns the number of copies up.
pub(super) fn rewrite<T: Sync>(
    arena: &DeliveredArena<'_>,
    stream: &Stream<'_>,
    scratch: &mut HostAllocation<'_>,
    most: usize,
    pieces: impl IntoIterator<Item = Result<(Piece, T)>>,
    work: impl Fn(&T, &[u8], &mut [u8]) -> Result<()> + Sync,
) -> Result<usize> {
    let (device, window) = (arena.device(), scratch.buffer);
    let (most, mut copies) = (most.min(window.bytes), 0);
    let mut pieces = pieces.into_iter();
    let mut next = pieces.next().transpose()?;
    while next.is_some() {
        let (mut round, mut read, mut write) = (Vec::new(), 0, 0);
        while let Some((piece, what)) = next.take_if(|(piece, _)| {
            read + write + piece.read + piece.write <= if round.is_empty() { window.bytes } else { most }
        }) {
            (read, write) = (read + piece.read, write + piece.write);
            round.push((piece, what));
            next = pieces.next().transpose()?;
        }
        ensure!(!round.is_empty(), "a piece is larger than the admitted push window");
        let (mut input, mut output) = scratch.bytes_mut()[..read + write].split_at_mut(read);
        let mut from = 0;
        for (at, bytes) in runs(round.iter().filter(|(piece, _)| piece.read > 0).map(|(piece, _)| (piece.at, piece.read))) {
            if let Err(error) = stream.copy_d2h(&mut input[from..from + bytes], arena.buffer(at..at + bytes)?) {
                stream.drain_or_abort("pushed weight readback");
                return Err(error);
            }
            from += bytes;
        }
        let mut jobs = Vec::with_capacity(round.len());
        for (piece, what) in &round {
            let (raw, next) = std::mem::take(&mut input).split_at_mut(piece.read);
            let (out, free) = std::mem::take(&mut output).split_at_mut(piece.write);
            (input, output) = (next, free);
            jobs.push((what, &*raw, out));
        }
        let work = &work;
        std::thread::scope(|scope| {
            let threads: Vec<_> = jobs.chunks_mut(round.len().div_ceil(THREADS)).map(|jobs| {
                scope.spawn(move || jobs.iter_mut().try_for_each(|(what, raw, out)| work(what, raw, out)))
            }).collect();
            // Every thread is joined, then the first error counts: the scope itself panics over one it finds panicked.
            threads.into_iter().fold(Ok(()), |result, thread| {
                let done = thread.join().map_err(|_| anyhow::anyhow!("a thread that finishes pushed weights panicked"));
                result.and(done.flatten())
            })
        })?;
        let mut from = read;
        for (at, bytes) in runs(round.iter().map(|(piece, _)| (piece.at, piece.write))) {
            // A blocking copy: the window is free again when it returns.
            let (dst, src) = (arena.buffer(at..at + bytes)?, part(window, from, bytes)?);
            device.run(|| device.library.copy_host_buffer_h2d(dst, src, bytes))?;
            from += bytes;
            copies += 1;
        }
    }
    Ok(copies)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::{TEST_ARENA, Tag, device::Device, weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena}};
    use cuteafd_ffi::{NativeLibrary, native_library_lifetime_fixture::Fixture};

    const BYTES: usize = 4096;

    fn delivered<'a>(library: &'a NativeLibrary, bytes: &[u8]) -> Result<DeliveredArena<'a>> {
        let device = Device { library, id: 0 };
        let mut arena = LoadingArena::new(device, ArenaLayout::new([BYTES], BYTES)?,
            ExpectedCoverage::spans(&[(0, BYTES as u64)]), TEST_ARENA)?;
        library.copy_h2d(arena.destination(0, BYTES)?, bytes)?;
        arena.copied(0, BYTES as u64)?;
        arena.done()
    }

    fn landed(arena: &DeliveredArena<'_>) -> Result<Vec<u8>> {
        let mut bytes = vec![0; BYTES];
        arena.device().library.copy_d2h_quiescent(&mut bytes, arena.buffer(0..BYTES)?)?;
        Ok(bytes)
    }

    /// Pieces with gaps, neighbours and growing pieces, in windows of every size from one piece to all of them.
    #[test]
    fn every_window_rewrites_exactly_the_pieces() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let before = (0..BYTES).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        // The third grows from 64 to 128 bytes, as packed rows do that become BF16.
        let mut pieces = vec![(Piece { at: 0, read: 64, write: 64 }, 1u8), (Piece { at: 64, read: 64, write: 64 }, 2),
            (Piece { at: 256, read: 64, write: 128 }, 3)];
        pieces.extend((0..20).map(|i| (Piece { at: 1024 + 128 * i, read: 128, write: 128 }, 4 + i as u8)));
        let mut want = before.clone();
        for (piece, add) in &pieces {
            for i in 0..piece.write { want[piece.at + i] = before[piece.at + i % piece.read].wrapping_add(*add); }
        }
        let all = window(WINDOW, pieces.iter().map(|(piece, _)| Ok(*piece)))?;
        assert_eq!(all, pieces.iter().map(|(p, _)| p.read + p.write).sum::<usize>());
        for bytes in [256, 300, 1000, all] {
            let arena = delivered(&library, &before)?;
            let stream = Stream::new(arena.device())?;
            let mut scratch = HostAllocation::new(&library, bytes, Tag::staging("test/push-finish"))?;
            rewrite(&arena, &stream, &mut scratch, WINDOW, pieces.iter().copied().map(Ok), |add, raw, out| {
                for (i, out) in out.iter_mut().enumerate() { *out = raw[i % raw.len()].wrapping_add(*add); }
                Ok(())
            })?;
            assert!(landed(&arena)? == want, "window of {bytes} bytes");
        }
        let arena = delivered(&library, &before)?;
        let stream = Stream::new(arena.device())?;
        let mut short = HostAllocation::new(&library, 255, Tag::staging("test/push-finish"))?;
        assert!(rewrite(&arena, &stream, &mut short, WINDOW, pieces[3..].iter().copied().map(Ok), |_, _, _| Ok(())).is_err());
        Ok(())
    }

    /// The first bad piece fails the rank: the caller gets its error and nothing of that window goes up.
    #[test]
    fn a_failed_piece_fails_the_rank_before_its_window_goes_up() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let before = vec![7; BYTES];
        let arena = delivered(&library, &before)?;
        let stream = Stream::new(arena.device())?;
        let pieces = (0..16).map(|i| Ok((Piece { at: 256 * i, read: 256, write: 256 }, i)));
        let mut scratch = HostAllocation::new(&library, 2 * BYTES, Tag::staging("test/push-finish"))?;
        let error = rewrite(&arena, &stream, &mut scratch, WINDOW, pieces, |&i, _, out| {
            out.fill(9);
            ensure!(i != 11, "piece {i} is bad");
            Ok(())
        }).unwrap_err();
        assert_eq!(error.to_string(), "piece 11 is bad");
        assert!(landed(&arena)? == before);
        Ok(())
    }

    /// Two threads that panic are an error of the rank, not a panic of the thread that receives.
    #[test]
    fn two_panicking_pieces_are_an_error() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let before = vec![7; BYTES];
        let arena = delivered(&library, &before)?;
        let stream = Stream::new(arena.device())?;
        // 16 pieces are two for each thread, so 3 and 12 are on different ones.
        let pieces = (0..16).map(|i| Ok((Piece { at: 256 * i, read: 256, write: 256 }, i)));
        let mut scratch = HostAllocation::new(&library, 2 * BYTES, Tag::staging("test/push-finish"))?;
        let error = rewrite(&arena, &stream, &mut scratch, WINDOW, pieces, |&i, _, _| {
            assert!(i != 3 && i != 12, "piece {i} panics");
            Ok(())
        }).unwrap_err();
        assert_eq!(error.to_string(), "a thread that finishes pushed weights panicked");
        assert!(landed(&arena)? == before);
        Ok(())
    }

    /// Two streams of 8 parts with nothing to read, as signs are, and then one larger part: the parts of a stream go up
    /// together, only the end of a window splits them, and the larger part goes alone.
    #[test]
    fn neighbours_go_up_as_one_copy_up_to_the_end_of_a_window() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let pieces = [0, 1024].into_iter().flat_map(|start| (0..8).map(move |i| (Piece { at: start + 32 * i, read: 0, write: 32 }, i as u8 + 1)))
            .chain([(Piece { at: 2048, read: 0, write: 512 }, 9)]).collect::<Vec<_>>();
        let mut want = vec![7; BYTES];
        for (piece, value) in &pieces { want[piece.at..piece.at + piece.write].fill(*value); }
        // 100 bytes are three parts: 3, 3, 2 + 1 of the next stream, 3, 3, 1.
        for (most, copies) in [(100, 8), (256, 3), (WINDOW, 3)] {
            let arena = delivered(&library, &vec![7; BYTES])?;
            let stream = Stream::new(arena.device())?;
            let bytes = window(most, pieces.iter().map(|(piece, _)| Ok(*piece)))?;
            assert_eq!(bytes, most.clamp(512, 1024));
            let mut scratch = HostAllocation::new(&library, 2 * bytes, Tag::staging("test/push-finish"))?;
            let found = rewrite(&arena, &stream, &mut scratch, most, pieces.iter().copied().map(Ok), |&value, raw, out| {
                assert!(raw.is_empty());
                out.fill(value);
                Ok(())
            })?;
            assert_eq!(found, copies, "at most {most} bytes");
            assert!(landed(&arena)? == want);
        }
        Ok(())
    }
}
