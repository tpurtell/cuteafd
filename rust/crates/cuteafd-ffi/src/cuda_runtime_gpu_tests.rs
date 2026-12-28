//! #1527 on real hardware: host-to-device lists that make `cudaMemcpyBatchAsync` crash, hang or
//! skip copies (first copy shorter than later ones, 512 copies and more) go through both
//! wrappers, and every byte of the destination arena is compared afterwards.
//!
//! CUTEAFD_NATIVE_LIB=/path/libcuteafd_native.so cargo test -p cuteafd-ffi --lib \
//!   cuda_runtime::gpu_tests::gpu_long_host_to_device_lists_arrive_whole -- --ignored --exact --nocapture
use super::*;
use crate::{memory_ledger, CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use anyhow::Context;

/// One copy: `len` bytes from the host buffer at `host` to the device arena at `dev`.
#[derive(Clone, Copy)]
struct Entry {
    dev: usize,
    host: usize,
    len: usize,
}

/// xorshift64*: fixed lists on every machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

/// Device offsets packed in list order; host offsets packed in list order (`forward`: neighbours
/// touch on both sides wherever the lengths allow) or in reverse list order.
fn packed(lens: &[usize], forward: bool) -> Vec<Entry> {
    let total: usize = lens.iter().sum();
    let (mut dev, mut host) = (0, 0);
    lens.iter().map(|&len| {
        let entry = Entry { dev, host: if forward { host } else { total - host - len }, len };
        dev += len;
        host += len;
        entry
    }).collect()
}

fn random_lens(rng: &mut Rng, count: usize) -> Vec<usize> {
    let mut lens: Vec<usize> = (0..count).map(|_| 256 * (1 + rng.next() % 64) as usize).collect();
    // The shortest copy first: the order that fails in the batch call.
    let shortest = lens.iter().enumerate().min_by_key(|&(_, &len)| len).map(|(i, _)| i).unwrap();
    lens.swap(0, shortest);
    lens
}

fn lists() -> Vec<(&'static str, Vec<Entry>)> {
    let mut rng = Rng(1527);
    let mut first_short = vec![8192; 4096];
    first_short[0] = 64;
    let mut first_half = vec![8192; 4096];
    first_half[0] = 4096;
    let ascending = random_lens(&mut rng, 8192);
    let mut shuffled = packed(&random_lens(&mut rng, 600), true);
    rng.shuffle(&mut shuffled[1..]);
    // Two streams in turns, 1280 then 8192 bytes, as the sign lists of #1432.
    let turns: Vec<usize> = (0..4096).map(|i| if i % 2 == 0 { 1280 } else { 8192 }).collect();
    let mut woven = packed(&turns, true);
    let short_bytes = 2048 * 1280;
    let (mut a, mut b) = (0, short_bytes);
    for entry in &mut woven {
        if entry.len == 1280 { entry.dev = a; a += 1280; } else { entry.dev = b; b += 8192; }
    }
    vec![
        ("4096 x 8192, first 64, sources continue", packed(&first_short, true)),
        ("4096 x 8192, first 64, sources reversed", packed(&first_short, false)),
        ("4096 x 8192, first 4096, sources reversed", packed(&first_half, false)),
        ("8192 random lengths ascending, shortest first, sources reversed", packed(&ascending, false)),
        ("600 random lengths shuffled, shortest first", shuffled),
        ("4096 in turns 1280 / 8192 on two streams", woven),
        ("16 random lengths, shortest first", packed(&random_lens(&mut rng, 16), false)),
        ("17 random lengths, shortest first", packed(&random_lens(&mut rng, 17), false)),
    ]
}

/// Source words encode their own offset, so a wrong byte names where it came from.
fn pattern(bytes: usize, salt: u64) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    for (index, word) in out.chunks_exact_mut(8).enumerate() {
        word.copy_from_slice(&(salt << 48 | index as u64).to_le_bytes());
    }
    out
}

const FILLER: u8 = 0xA5;

#[test]
#[ignore = "requires one idle GPU and CUTEAFD_NATIVE_LIB; run alone (--exact)"]
fn gpu_long_host_to_device_lists_arrive_whole() -> Result<()> {
    let path = std::env::var_os("CUTEAFD_NATIVE_LIB").context("set CUTEAFD_NATIVE_LIB")?;
    // SAFETY: the opt-in path names a built native library.
    let library = unsafe { NativeLibrary::load(&path)? };
    library.cuda_set_device(0)?;
    let runtime = CudaRuntime::load().context("the native library did not bring a CUDA runtime with the batch call")?;
    let stream = library.cuda_stream_create()?;
    let mut checked = 0usize;
    for (salt, (name, list)) in lists().into_iter().enumerate() {
        let arena_bytes = list.iter().map(|e| e.dev + e.len).max().unwrap().next_multiple_of(4096);
        let host_bytes = list.iter().map(|e| e.host + e.len).max().unwrap().next_multiple_of(4096);
        let mut host = library.alloc_host_buffer(host_bytes, memory_ledger::TEST)?;
        let mut arena = library.alloc_device_buffer(arena_bytes, memory_ledger::TEST)?;
        for wrapper in ["native", "runtime"] {
            let source = pattern(host_bytes, 1 + salt as u64 * 2 + u64::from(wrapper == "runtime"));
            // SAFETY: `host` is a live allocation of host_bytes bytes, idle between submissions.
            unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), host.ptr.cast::<u8>(), host_bytes); }
            library.copy_h2d(arena, &vec![FILLER; arena_bytes])?;
            let mut expected = vec![FILLER; arena_bytes];
            for e in &list {
                expected[e.dev..e.dev + e.len].copy_from_slice(&source[e.host..e.host + e.len]);
            }
            let sizes: Vec<usize> = list.iter().map(|e| e.len).collect();
            // SAFETY: every entry lies inside the two live allocations, the destinations are
            // disjoint, and the stream is drained before either is read or freed.
            unsafe {
                if wrapper == "native" {
                    let dsts: Vec<CuteafdDeviceBuffer> = list.iter().map(|e| CuteafdDeviceBuffer {
                        ptr: arena.ptr.wrapping_byte_add(e.dev), bytes: e.len, ..arena }).collect();
                    let srcs: Vec<CuteafdHostBuffer> = list.iter().map(|e| CuteafdHostBuffer {
                        ptr: host.ptr.wrapping_byte_add(e.host), bytes: e.len, ..host }).collect();
                    library.copy_host_buffers_h2d_batch_async(&dsts, &srcs, &sizes, stream)?;
                } else {
                    let dsts: Vec<*mut c_void> = list.iter().map(|e| arena.ptr.wrapping_byte_add(e.dev)).collect();
                    let srcs: Vec<*const c_void> = list.iter().map(|e| host.ptr.wrapping_byte_add(e.host).cast_const()).collect();
                    runtime.memcpy_batch_async(CopyKind::HostToDevice, &dsts, &srcs, &sizes, stream, &mut 0)?;
                }
                library.cuda_stream_synchronize(stream)?;
            }
            let mut actual = vec![0u8; arena_bytes];
            // SAFETY: the stream that wrote `arena` is the one this copy is ordered on.
            unsafe { library.copy_d2h(&mut actual, arena, stream)?; }
            if actual != expected {
                let at = actual.iter().zip(&expected).position(|(a, b)| a != b).unwrap();
                let wrong = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
                anyhow::bail!("{name} through the {wrapper} wrapper: {wrong} wrong bytes of {arena_bytes}, the first at {at}");
            }
            checked += arena_bytes;
            println!("fine: {name}, {wrapper} wrapper, {} copies, {arena_bytes} bytes compared", list.len());
        }
        // Device to host keeps the batch call at every count: the same list backwards.
        if list.len() > HOST_TO_DEVICE_BATCH_MAX_COPIES {
            let image = pattern(arena_bytes, 100 + salt as u64);
            library.copy_h2d(arena, &image)?;
            // SAFETY: as above; the host buffer is written only by this drained batch.
            unsafe {
                std::ptr::write_bytes(host.ptr.cast::<u8>(), FILLER, host_bytes);
                let dsts: Vec<*mut c_void> = list.iter().map(|e| host.ptr.wrapping_byte_add(e.host)).collect();
                let srcs: Vec<*const c_void> = list.iter().map(|e| arena.ptr.wrapping_byte_add(e.dev).cast_const()).collect();
                let sizes: Vec<usize> = list.iter().map(|e| e.len).collect();
                runtime.memcpy_batch_async(CopyKind::DeviceToHost, &dsts, &srcs, &sizes, stream, &mut 0)?;
                library.cuda_stream_synchronize(stream)?;
            }
            let mut expected = vec![FILLER; host_bytes];
            for e in &list {
                expected[e.host..e.host + e.len].copy_from_slice(&image[e.dev..e.dev + e.len]);
            }
            // SAFETY: the stream is drained; `host` holds host_bytes readable bytes.
            let actual = unsafe { std::slice::from_raw_parts(host.ptr.cast::<u8>(), host_bytes) };
            anyhow::ensure!(actual == expected.as_slice(), "{name} device to host: wrong bytes");
            checked += host_bytes;
            println!("fine: {name}, device to host, {} copies, {host_bytes} bytes compared", list.len());
        }
        library.free_device_buffer(&mut arena)?;
        library.free_host_buffer(&mut host)?;
    }
    // SAFETY: drained above, and nothing else uses this stream.
    unsafe { library.cuda_stream_destroy(stream)?; }
    println!("every list arrived whole: {checked} bytes compared, CUDA runtime {}", runtime.version());
    Ok(())
}
