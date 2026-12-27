//! What a pushed arena still needs once its bytes have landed: parts of it are read back, changed on the host and
//! written up again, in one window of pinned memory and with several threads. Nothing is in flight when a call returns.
//! That holds because a failed drain aborts the process. With a drain that returns instead, [`rewrite`] and [`scatter`]
//! must not be used: their window would be filled again or freed under a copy that still reads it.
use super::{HostAllocation, device::Stream, weight_arena::DeliveredArena};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer};

/// Threads of one rank that change bytes at once.
pub(super) const THREADS: usize = 8;
/// The most pinned bytes of a window, unless a single piece needs more. The receive ring is larger, is gone by then and
/// sets the admitted peak, so a window costs no memory in the plan.
pub(super) const WINDOW: usize = 96 << 20;

/// `read` bytes at `at` become `write` bytes at the same place.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub at: usize,
    pub read: usize,
    pub write: usize,
}

/// The pinned bytes for `pieces`: all of them at once, or as many as fit in [`WINDOW`], at least the largest one.
pub(super) fn window(pieces: impl IntoIterator<Item = Result<Piece>>) -> Result<usize> {
    let (mut all, mut largest) = (0usize, 0usize);
    for piece in pieces {
        let piece = piece?;
        let bytes = piece.read.checked_add(piece.write).context("push window overflow")?;
        all = all.saturating_add(bytes);
        largest = largest.max(bytes);
    }
    Ok(all.min(WINDOW).max(largest))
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
pub(super) fn rewrite<T: Sync>(
    arena: &DeliveredArena<'_>,
    stream: &Stream<'_>,
    scratch: &mut HostAllocation<'_>,
    pieces: impl IntoIterator<Item = Result<(Piece, T)>>,
    work: impl Fn(&T, &[u8], &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    let (device, window) = (arena.device(), scratch.buffer);
    let mut pieces = pieces.into_iter();
    let mut next = pieces.next().transpose()?;
    while next.is_some() {
        let (mut round, mut read, mut write) = (Vec::new(), 0, 0);
        while let Some((piece, what)) = next.take_if(|(piece, _)| read + write + piece.read + piece.write <= window.bytes) {
            (read, write) = (read + piece.read, write + piece.write);
            round.push((piece, what));
            next = pieces.next().transpose()?;
        }
        ensure!(!round.is_empty(), "a piece is larger than the admitted push window");
        let (mut input, mut output) = scratch.bytes_mut()[..read + write].split_at_mut(read);
        let mut from = 0;
        for (at, bytes) in runs(round.iter().map(|(piece, _)| (piece.at, piece.read))) {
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
        }
    }
    Ok(())
}

/// Copies many small parts of the pinned `window` to the device and waits for all of them.
pub(super) fn scatter(
    stream: &Stream<'_>,
    window: CuteafdHostBuffer,
    writes: impl Iterator<Item = Result<(CuteafdDeviceBuffer, usize)>>,
) -> Result<()> {
    let (mut dsts, mut srcs, mut lens) = (Vec::new(), Vec::new(), Vec::new());
    for write in writes {
        let (dst, offset) = write?;
        srcs.push(part(window, offset, dst.bytes)?);
        lens.push(dst.bytes);
        dsts.push(dst);
    }
    let device = stream.device;
    // SAFETY: checked parts of the live arena and window; both outlive the drain below, on every path.
    let queued = device.run(|| unsafe { device.library.copy_host_buffers_h2d_batch_async(&dsts, &srcs, &lens, stream.raw) });
    // A failed call may have queued a part of the batch. Without a drain the window can neither be filled again nor freed.
    stream.drain_or_abort("pushed weight upload");
    queued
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
        let all = window(pieces.iter().map(|(piece, _)| Ok(*piece)))?;
        assert_eq!(all, pieces.iter().map(|(p, _)| p.read + p.write).sum::<usize>());
        for bytes in [256, 300, 1000, all] {
            let arena = delivered(&library, &before)?;
            let stream = Stream::new(arena.device())?;
            let mut scratch = HostAllocation::new(&library, bytes, Tag::staging("test/push-finish"))?;
            rewrite(&arena, &stream, &mut scratch, pieces.iter().copied().map(Ok), |add, raw, out| {
                for (i, out) in out.iter_mut().enumerate() { *out = raw[i % raw.len()].wrapping_add(*add); }
                Ok(())
            })?;
            assert!(landed(&arena)? == want, "window of {bytes} bytes");
        }
        let arena = delivered(&library, &before)?;
        let stream = Stream::new(arena.device())?;
        let mut short = HostAllocation::new(&library, 255, Tag::staging("test/push-finish"))?;
        assert!(rewrite(&arena, &stream, &mut short, pieces[3..].iter().copied().map(Ok), |_, _, _| Ok(())).is_err());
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
        let error = rewrite(&arena, &stream, &mut scratch, pieces, |&i, _, out| {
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
        let error = rewrite(&arena, &stream, &mut scratch, pieces, |&i, _, _| {
            assert!(i != 3 && i != 12, "piece {i} panics");
            Ok(())
        }).unwrap_err();
        assert_eq!(error.to_string(), "a thread that finishes pushed weights panicked");
        assert!(landed(&arena)? == before);
        Ok(())
    }

    /// The fixture copies nothing before a drain: when the call returns, every part has arrived, and the window is free.
    #[test]
    fn scattered_parts_have_arrived_when_the_call_returns() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let arena = delivered(&library, &vec![0; BYTES])?;
        let stream = Stream::new(arena.device())?;
        let mut scratch = HostAllocation::new(&library, 64, Tag::staging("test/push-finish"))?;
        for round in 0..2u8 {
            for (i, byte) in scratch.bytes_mut().iter_mut().enumerate() { *byte = 1 + round + (i / 32) as u8; }
            // One part goes to two places, as the experts' shared input signs do.
            let at = 1024 * usize::from(round);
            let writes = [(at, 0), (at + 512, 0), (at + 256, 32)];
            scatter(&stream, scratch.buffer, writes.iter().map(|&(at, from)| Ok((arena.buffer(at..at + 32)?, from))))?;
            scratch.bytes_mut().fill(0xff);
            let bytes = landed(&arena)?;
            for (at, from) in writes { assert!(bytes[at..at + 32].iter().all(|&b| b == 1 + round + (from / 32) as u8)); }
        }
        assert!(scatter(&stream, scratch.buffer, [Ok((arena.buffer(0..32)?, 33))].into_iter()).is_err());
        Ok(())
    }

    /// A batch that fails after some of its copies were queued: they are done when the call returns with the error, so the
    /// window can be filled again. The fixture copies at the drain, and would take the new bytes otherwise.
    #[test]
    fn a_half_queued_batch_is_drained_before_the_window_is_used_again() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let arena = delivered(&library, &vec![0; BYTES])?;
        let stream = Stream::new(arena.device())?;
        let mut scratch = HostAllocation::new(&library, 128, Tag::staging("test/push-finish"))?;
        scratch.bytes_mut().fill(5);
        let window = scratch.buffer;
        let send = || scatter(&stream, window, (0..4).map(|i| Ok((arena.buffer(512 * i..512 * i + 32)?, 32 * i))));
        fixture.fail_h2d_async_after(&library, 2)?;
        assert!(send().is_err());
        scratch.bytes_mut().fill(9);
        stream.drain()?;
        let bytes = landed(&arena)?;
        assert_eq!([0, 512, 1024, 1536].map(|at| bytes[at]), [5, 5, 0, 0]);
        send()?;
        assert_eq!([0, 512, 1024, 1536].map(|at| landed(&arena).unwrap()[at + 31]), [9; 4]);
        Ok(())
    }
}
