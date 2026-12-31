use super::*;

#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA GPUs"]
fn k7_sparse_reservation_preserves_k5_accounting_and_stable_query_storage() -> Result<()> {
    let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    for gpu in 0..2 {
        crate::shared::memory::device::Device { library: &lib, id: gpu }.run(|| {
            let budget = SparseAttentionWave::device_bytes(80)?;
            let mut wave = SparseAttentionWave::new(&lib, 80, budget)?;
            let used = |wave: &SparseAttentionWave<'_>| wave.storage.query.buffer.bytes + wave.storage.output.buffer.bytes
                + wave.storage.metadata.buffer.bytes + wave.storage.replay_begins.buffer.bytes
                + wave.storage.descriptors.buffer.bytes + wave.storage.split_scratch.buffer.bytes;
            assert_eq!(used(&wave), budget);
            let query = wave.storage.query.buffer.ptr;
            let output = wave.storage.output.buffer.ptr;
            let original_scratch = wave.storage.split_scratch.buffer.ptr;
            wave.reserve_decode_rows(48)?;
            assert_eq!(wave.storage.split_scratch.buffer.ptr, original_scratch);
            assert_eq!(used(&wave), budget);
            wave.reserve_decode_rows(64)?;
            assert_eq!(used(&wave) - budget, 16 * (10 * 64 * 514 * 4 + 120));
            assert_eq!(wave.storage.query.buffer.ptr, query);
            assert_eq!(wave.storage.output.buffer.ptr, output);
            let scratch = wave.storage.split_scratch.buffer.ptr;
            wave.reserve_decode_rows(64)?;
            assert_eq!(wave.storage.split_scratch.buffer.ptr, scratch);
            assert!(wave.reserve_decode_rows(65).is_err());
            let mut banks = 0;
            wave.visit_graph_banks(&mut |device, site, spans, _| {
                assert_eq!(device, gpu);
                assert_eq!(site, "sparse_attention");
                assert!(!spans);
                banks += 1;
                Ok(())
            })?;
            assert_eq!(banks, 1, "reserved storage retains its shared-cache owner");
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA GPUs"]
fn committed_prefix_survives_append_but_private_boundary_stays_exact() -> Result<()> {
    let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    for gpu in 0..2 {
        crate::shared::memory::device::Device {
            library: &lib,
            id: gpu,
        }
        .run(|| {
            let kernel = lib.v41_sparse_attention()?;
            let allocate = |bytes, value| -> Result<DeviceAllocation<'_>> {
                let allocation = DeviceAllocation::new(&lib, bytes, crate::shared::memory::TEST)?;
                lib.copy_h2d(allocation.buffer, &vec![value; bytes])?;
                Ok(allocation)
            };
            let query = allocate(65536, 0)?;
            let sink = allocate(256, 0)?;
            let metadata = allocate(80, 0)?;
            let selected = allocate(2048, 255)?;
            let mut ids = vec![-1i32; 512];
            ids[0] = 0;
            lib.copy_h2d(
                selected.buffer,
                &ids.iter().flat_map(|n| n.to_ne_bytes()).collect::<Vec<_>>(),
            )?;
            let window_values = allocate(128 * 512, 0x38)?;
            let window_scales = allocate(128 * 16, 0x38)?;
            let window_end = allocate(8, 0)?;
            let source_values = allocate(256 * V41Kv::COMPRESSED_VALUE_BYTES, 0x22)?;
            let source_scales = allocate(256 * V41Kv::COMPRESSED_SCALE_BYTES, 0x38)?;
            let source_end = allocate(8, 0)?;
            let pages = allocate(4, 0)?;
            let output = allocate(65536, 0)?;
            let scratch = allocate(V41SparseAttention::split_scratch_bytes(1, 10)?, 0)?;
            let window = V41SparseWindow {
                values: window_values.buffer,
                scales: window_scales.buffer,
                proposals: window_values.buffer,
                proposal_scales: window_scales.buffer,
                end: window_end.buffer,
                proposal_capacity: 128,
                replay_begins: None,
            };
            let source = V41SparseSource {
                values: source_values.buffer,
                scales: source_scales.buffer,
                proposals: source_values.buffer,
                proposal_scales: source_scales.buffer,
                pages: pages.buffer,
                end: source_end.buffer,
                capacity: 256,
                proposal_capacity: 1,
                page_stride: 1,
            };
            let stream = LoadStream {
                library: &lib,
                raw: unsafe { lib.cuda_stream_create()? },
            };
            let append_stream = LoadStream {
                library: &lib,
                raw: unsafe { lib.cuda_stream_create()? },
            };
            let appended_values = allocate(V41Kv::COMPRESSED_VALUE_BYTES, 0x66)?;
            let appended_scales = allocate(V41Kv::COMPRESSED_SCALE_BYTES, 0x40)?;
            let destination = allocate(8, 0)?;
            lib.copy_h2d(destination.buffer, &1u64.to_ne_bytes())?;
            let mut append_end = HostAllocation::new(&lib, 8, crate::shared::memory::TEST)?;
            append_end.bytes_mut().copy_from_slice(&2u64.to_ne_bytes());
            let outputs = allocate(64 * 65536, 0)?;
            let kv = lib.v41_compressed_kv()?;
            for split in [None, Some((scratch.buffer, 10))] {
                let run = |end: u64, private: u64| -> Result<Vec<u8>> {
                    let values = [0u64, 0, 1, 0, 0, 1, 1, private, 0, 1];
                    lib.copy_h2d(
                        metadata.buffer,
                        &values
                            .iter()
                            .flat_map(|n| n.to_ne_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                    lib.copy_h2d(source_end.buffer, &end.to_ne_bytes())?;
                    unsafe {
                        kernel.launch(
                            query.buffer,
                            sink.buffer,
                            metadata.buffer,
                            Some(selected.buffer),
                            &window,
                            Some(&source),
                            output.buffer,
                            1,
                            0,
                            split,
                            stream.raw,
                        )?;
                        lib.cuda_stream_synchronize(stream.raw)?;
                    }
                    let mut bytes = vec![0; output.buffer.bytes];
                    lib.copy_d2h_quiescent(&mut bytes, output.buffer)?;
                    Ok(bytes)
                };
                let prefix = run(1, 0)?;
                assert!(
                    prefix.iter().any(|&byte| byte != 0),
                    "valid prefix produced no attention"
                );
                assert_eq!(
                    run(2, 0)?,
                    prefix,
                    "append invalidated a committed causal prefix"
                );
                assert!(
                    run(0, 0)?.iter().all(|&byte| byte == 0),
                    "shortened backing accepted"
                );
                assert!(
                    run(1, 1)?.iter().any(|&byte| byte != 0),
                    "valid private boundary rejected"
                );
                assert!(
                    run(2, 1)?.iter().all(|&byte| byte == 0),
                    "stale private boundary accepted"
                );
                let prefix = run(1, 0)?;
                // A follower writes distinct values to the next physical row
                // and extends the shared length while prefix kernels execute.
                for iteration in 0..64 {
                    let out = CuteafdDeviceBuffer {
                        ptr: unsafe { outputs.buffer.ptr.cast::<u8>().add(iteration * 65536).cast() },
                        bytes: 65536, ..outputs.buffer
                    };
                    unsafe {
                        kernel.launch(query.buffer, sink.buffer, metadata.buffer,
                            Some(selected.buffer), &window, Some(&source), out,
                            1, 0, split, stream.raw)?;
                        kv.store(appended_values.buffer, appended_scales.buffer,
                            destination.buffer, source_values.buffer, source_scales.buffer,
                            1, 256, append_stream.raw)?;
                        lib.copy_h2d_async(source_end.buffer, append_end.bytes_mut(), append_stream.raw)?;
                    }
                }
                unsafe {
                    lib.cuda_stream_synchronize(stream.raw)?;
                    lib.cuda_stream_synchronize(append_stream.raw)?;
                }
                let mut bytes = vec![0; outputs.buffer.bytes];
                lib.copy_d2h_quiescent(&mut bytes, outputs.buffer)?;
                for (iteration, actual) in bytes.chunks_exact(65536).enumerate() {
                    assert!(actual == prefix,
                        "concurrent append changed prefix attention: gpu={gpu}, iteration={iteration}, split={}", split.is_some());
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn compact_wave_budget_preserves_full_geometry() -> Result<()> {
    for capacity in [1,48,80,4096] {
        let scratch=V41SparseAttention::split_scratch_bytes(capacity.min(cuteafd_core::V41_VERIFY_ROWS),10)?;
        let descriptors=V41SparseAttention::batch_descriptor_bytes(capacity.min(cuteafd_core::V41_VERIFY_ROWS))?;
        assert_eq!(SparseAttentionWave::device_bytes(capacity)?,capacity*131160+scratch+descriptors);
        assert_eq!(CompactSparseAttentionWave::device_bytes(capacity)?,capacity*(65536+88)+scratch/2+descriptors);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB with compact attention and two CUDA GPUs"]
fn compact_wave_batch_graph_consumes_local_buffers() -> Result<()> {
    let lib=unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    for gpu in 0..2 {
        crate::shared::memory::device::Device { library:&lib,id:gpu }.run(|| {
            let mut wave=CompactSparseAttentionWave::new(&lib,80,CompactSparseAttentionWave::device_bytes(80)?)?;
            let input=wave.input().ptr;
            wave.reserve_decode_rows(64)?;
            assert_eq!(wave.input().ptr,input);
            assert_eq!(wave.storage.split_scratch.buffer.bytes,64*10*32*514*4);
            let allocate=|bytes,value|->Result<DeviceAllocation<'_>> {
                let allocation=DeviceAllocation::new(&lib,bytes, crate::shared::memory::TEST)?;
                lib.copy_h2d(allocation.buffer,&vec![value;bytes])?;Ok(allocation)
            };
            let values=allocate(128*512,0x38)?;
            let scales=allocate(128*16,127)?;
            let end=allocate(8,0)?;
            let sink=allocate(32*4,0)?;
            lib.copy_h2d(wave.storage.query.buffer,&vec![0;wave.storage.query.buffer.bytes])?;
            lib.copy_h2d(wave.storage.replay_begins.buffer,&vec![0;wave.storage.replay_begins.buffer.bytes])?;
            // One committed row and one or three proposals. Vary only the
            // pinned lower bounds to include/exclude that row on graph replay.
            lib.copy_h2d(end.buffer, &1u64.to_ne_bytes())?;
            let fields:Vec<u64>=[(1,0),(3,0),(3,1),(3,2)].into_iter()
                .flat_map(|(count,pos)|[1,0,count,pos+1,0,0,0,0,0,0]).collect();
            lib.copy_h2d(slice(wave.storage.metadata.buffer,0,4*80),
                &fields.iter().flat_map(|v|v.to_ne_bytes()).collect::<Vec<_>>())?;
            let window=||V41SparseWindow { values:values.buffer,scales:scales.buffer,
                proposals:values.buffer,proposal_scales:scales.buffer,end:end.buffer,
                proposal_capacity:128,replay_begins:Some(wave.storage.replay_begins.buffer) };
            let windows=[window(),window()];
            let batch=wave.storage.kernel.prepare_batch(wave.storage.query.buffer,sink.buffer,wave.storage.metadata.buffer,None,
                &[(&windows[0],None,1),(&windows[1],None,3)],wave.storage.output.buffer,
                wave.storage.descriptors.buffer,wave.storage.replay_begins.buffer,wave.storage.split_scratch.buffer)?;
            assert_eq!(batch.backend_key(),2);
            lib.copy_h2d(wave.storage.descriptors.buffer,batch.bytes())?;
            use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
            wave.graphs.attach_device(&lib, gpu, 64 << 20, Site { name: "sparse_attention",
                cycle: Cycle::Other, preference: Preference::Capture, bootstrap: 2 << 20,
                basis: Basis::Bytes, spans_devices: false })?;
            let ticket = wave.graphs.cache_ticket(&(0, vec![]), false, None).expect("test reserve fits");
            let mut plan=ColdSparse { layer:0,rows:4,sink:sink.buffer,launches:vec![],selected:None,
                batch:Some(batch),fingerprint:vec![],needed:0,tail_identity:None,ticket };
            wave.replay_staging.region(0).1[..4*8].fill(0);
            unsafe { wave.enqueue(plan.sink,&plan.launches,None,plan.batch.as_ref())?; }
            wave.synchronize()?;
            let graph=unsafe { wave.capture_plan(&mut plan,&mut None)? };
            wave.insert_graph((0,vec![]),graph.0,plan.ticket,graph.1,graph.2,graph.3)?;
            eprintln!("compact graph device={gpu} nodes={}", graph.1);
            let graph = graph.0;
            for replay in 0..3 {
                if replay==1 {
                    wave.replay_staging.region(0).1[..32].copy_from_slice(&1u64.to_ne_bytes().repeat(4));
                }
                if replay==2 { lib.copy_h2d(values.buffer,&vec![0;values.buffer.bytes])?; }
                unsafe { lib.cuda_graph_launch(graph,wave.storage.stream.raw)?; }
                wave.synchronize()?;
                let mut output=vec![0u8;4*32768];
                lib.copy_d2h_quiescent(&mut output,slice(wave.storage.output.buffer,0,4*32768))?;
                for (row,n) in [1,1,2,3].into_iter().enumerate() {
                    let visible = (n + usize::from(replay == 0)) as f32;
                    let bits=(visible / (visible + 1.0)).to_bits();
                    let expected=if replay!=2 { ((bits+0x7fff+((bits>>16)&1))>>16) as u16 } else { 0 };
                    for item in output[row*32768..(row+1)*32768].chunks_exact(2) {
                        assert_eq!(u16::from_ne_bytes([item[0],item[1]]),expected);
                    }
                }
            }
            wave.clear_graph()?;
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn sparse_startup_has_keyed_capture_hit_and_census_identity() -> Result<()> {
    let production = include_str!("../v41_sparse_attention.rs");
    let insertion = production.split("fn insert_graph(").nth(1).unwrap().split("pub fn visit_graph_banks").next().unwrap();
    assert!(insertion.contains("census_capture_device_key(\"sparse_attention\", device, &key, graph)"));
    assert!(production.contains("self.graphs.cache_ticket(&key"));
    assert!(production.contains("self.graphs.cached_launch("));
    crate::shared::decode_graph::census::keyed_site_fixture("sparse_attention", -164_403,
        (3usize, vec![16usize, 1, 32, 0]),
        "families::deepseek_v41::v41_sparse_attention::prefix_tests::sparse_startup_has_keyed_capture_hit_and_census_identity")
}
