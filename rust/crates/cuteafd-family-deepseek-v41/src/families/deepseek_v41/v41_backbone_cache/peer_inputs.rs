//! Reusable private inputs for one lane's peer attention half.
use super::*;
use crate::shared::memory::Tag;
use crate::shared::memory::{device::Allocation,proposal_replica::{ProposalReplica,ProposalFormat}};
use crate::families::deepseek_v41::v41_index_selection::IndexSelectionOutput;
use crate::families::deepseek_v41::v41_compressor::IndexBinding;
use cuteafd_ffi::{CuteafdDeviceBuffer,V41PeerCopy};
use std::ffi::c_void;

pub struct PeerAttentionInputs<'a> {
    device:Device<'a>,
    window:ProposalReplica<'a>,
    sources:[ProposalReplica<'a>;4],
    source_bindings:[std::cell::Cell<[Option<IndexBinding>; cuteafd_core::V41_MAX_REQUESTS]>;4],
    selected:Allocation<'a>,
    copy:V41PeerCopy<'a>,
    capacity:usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::deepseek_v41::{
        graph_policy, v41_attention_output::AttentionOutputWave, v41_block::FfnGraphState,
        v41_sparse_attention::{AttentionGraphTail, QueuedSparseAttention, dual::DualAttentionWave},
    };
    use crate::shared::decode_graph::{DecodeGraphBuckets, device};

    // Run the checkpoint WO-A/B continuation, stopping before the block FFN.
    // Projection has no host phase to restore on capture, rollback or replay.
    struct Projection<'s, 'w, 'a> {
        wave: &'s mut AttentionOutputWave<'w, 'a>,
        tokens: &'s [u64],
        frequencies: CuteafdDeviceBuffer,
        gather: CuteafdDeviceBuffer,
        projected: Option<CuteafdDeviceBuffer>,
    }
    impl AttentionGraphTail for Projection<'_, '_, '_> {
        fn identity(&self) -> Vec<usize> { self.wave.chain_graph_identity(self.frequencies).to_vec() }
        fn checkpoint(&self) -> Option<FfnGraphState> { None }
        fn rollback(&mut self, _: Option<FfnGraphState>) {}
        unsafe fn restore_warmup(&mut self) -> Result<()> { Ok(()) }
        unsafe fn replay_state(&mut self) -> Result<()> { Ok(()) }
        unsafe fn prepare(&mut self, _: *mut c_void) -> Result<()> {
            self.wave.prepare_chain_graph(self.tokens, self.frequencies)
        }
        unsafe fn enqueue(&mut self, attention: &QueuedSparseAttention, stream: *mut c_void) -> Result<()> {
            assert_eq!(attention.values.ptr, self.gather.ptr);
            assert_eq!(attention.values.device_id, self.gather.device_id);
            self.projected = Some(unsafe { self.wave.enqueue_chain_graph(attention, self.frequencies, stream)? });
            Ok(())
        }
    }

    fn counts(dual: &mut DualAttentionWave<'_>) -> Result<[(u64, u64, u64); 2]> {
        dual.visit_graph_banks(&mut |_, _, _, bank| { bank.tick(); Ok(()) })?;
        let mut result = [(0, 0, 0); 2];
        for snapshot in device::snapshots() {
            let counters = &mut result[snapshot.device as usize];
            for c in snapshot.cycles.values() {
                counters.0 += c.captures;
                counters.1 += c.hits;
                counters.2 += c.segments_launched;
            }
        }
        Ok(result)
    }

    #[test]
    #[ignore = "requires compact attention, SM peer copy, CUTEAFD_SNAPSHOT and two CUDA GPUs"]
    fn checkpoint_private_inputs_reach_peer_with_original_bindings()->Result<()> {
        checkpoint_inputs(5, false)
    }

    #[test]
    #[ignore = "requires compact attention, CUTEAFD_SNAPSHOT and two CUDA GPUs"]
    fn dual_decode_startup_hits_both_halves_and_projection() -> Result<()> {
        for rows in [1, 54] { checkpoint_inputs(rows, true)?; }
        Ok(())
    }

    fn checkpoint_inputs(rows: usize, graphs: bool) -> Result<()> {
        let _capacity = graph_policy::server_rows_for_test(64);
        let tokens: Vec<u64> = (0..rows as u64).collect();
        let lib=unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let catalog=cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let map=CachePlacement::encoder_decoder();
        for layer in [2,20] {
            let source=Device { library:&lib,id:map.attention(layer)? as i32 };
            let peer=Device { library:&lib,id:1-source.id };
            let mut bank=BackboneCache::new_replicated(&lib,map,2,[2;4],
                BackboneCache::replicated_device_bytes(map,2,[2;4])?)?;
            let lease=bank.begin_request(0,42)?;
            let batch=bank.plan(&[CacheWork { lease,tokens:rows as u32,kind:ExpertV2SourceKind::Prefill }])?;
            let ww=source.own(||crate::families::deepseek_v41::v41_window::WindowWeights::load(&lib,&catalog,layer,
                crate::families::deepseek_v41::v41_window::WindowWeights::device_bytes(&lib,&catalog,layer)?,1<<20))?;
            let cw=source.own(||crate::families::deepseek_v41::v41_compressor::CompressorWeights::load(&lib,&catalog,layer,
                crate::families::deepseek_v41::v41_compressor::CompressorWeights::device_bytes(&catalog,layer)?,1<<20))?;
            let mut window=source.own(||ww.wave(64,usize::MAX))?;
            let mut compressed=source.own(||cw.wave(64,usize::MAX))?;
            let qw=source.own(||crate::families::deepseek_v41::v41_attention_query::AttentionQueryWeights::load(&lib,&catalog,layer,
                crate::families::deepseek_v41::v41_attention_query::AttentionQueryWeights::device_bytes(&lib,&catalog,layer)?,1<<20))?;
            let mut query=source.own(||qw.wave(64,usize::MAX))?;
            let iw=source.own(||crate::families::deepseek_v41::v41_index_query::IndexQueryWeights::load(&lib,&catalog,layer,
                crate::families::deepseek_v41::v41_index_query::IndexQueryWeights::device_bytes(&lib,&catalog,layer)?,1<<20))?;
            let mut index=source.own(||iw.wave(64,usize::MAX))?;
            let mut selection=source.own(||crate::families::deepseek_v41::v41_index_selection::IndexSelectionWave::new(&lib,64,usize::MAX))?;
            let mut full=source.own(||crate::families::deepseek_v41::v41_sparse_attention::SparseAttentionWave::new(&lib,64,usize::MAX))?;
            let ow=source.own(||crate::families::deepseek_v41::v41_attention_output::AttentionOutputWeights::load(&lib,&catalog,layer,
                crate::families::deepseek_v41::v41_attention_output::AttentionOutputWeights::device_bytes(&lib,&catalog,layer)?,1<<20))?;
            let mut reference_projection=source.own(||ow.wave(64,usize::MAX))?;
            let mut projection=source.own(||ow.wave(64,usize::MAX))?;
            let mut dual=DualAttentionWave::new([source,peer],64,
                DualAttentionWave::device_bytes(64)?)?;
            let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64, None, None)?;
            source.run(|| full.install_attention_plan(plan))?;
            dual.install_attention_plan(plan)?;
            let sink_name=format!("layers.{layer}.attn.attn_sink");
            let sink_weights=source.own(||crate::families::deepseek_v41::v41_tensors::NativeRtxTensors::load(
                &lib,&catalog,&[sink_name.clone()],256,1<<20))?;
            let sink=sink_weights.get().get(&sink_name)?;
            let runtime=tokio::runtime::Builder::new_current_thread().build()?;
            let inputs=PeerAttentionInputs::new(source,peer,64,PeerAttentionInputs::device_bytes(64)?)?;
            let stream=crate::shared::memory::device::Stream::new(peer)?;
            use crate::families::deepseek_v41::v41_core_matrix::Step;
            for (seed, step) in [(0, Step::Prefill), (7, Step::Decode)] {
                full.set_step(step);
                dual.set_step(step);
                let host:Vec<u8>=(0..rows*5120).flat_map(|i| {
                    let value=((i+seed)%17) as f32/32.0-0.25;
                    ((value.to_bits()>>16) as u16).to_ne_bytes()
                }).collect();
                source.run(|| {
                    lib.copy_h2d(window.input(),&host)?;lib.copy_h2d(compressed.input(),&host)?;
                    unsafe {
                        window.execute(bank.window(&batch,layer)?,&batch.window_chunks(layer)?)?;
                        compressed.execute(bank.source(&batch,layer)?,&batch.source_chunks(layer)?)?;
                    } Ok(())
                })?;
                let original=bank.attention(&batch,layer,&window,Some(&compressed))?;
                source.run(|| {
                    lib.copy_h2d(query.input(),&host)?;
                    unsafe { query.execute_tokens(&tokens)?; }
                    Ok(())
                })?;
                let q=query.output()?;
                assert_eq!(query.frequencies().ptr, q.frequencies.ptr, "startup and live query bindings differ");
                source.run(||unsafe {
                    let iq=index.execute_attention(&q)?;
                    selection.execute(&iq,&original.selection_requests()?,None)?; Ok(())
                })?;
                let selected=selection.output()?;
                let requests=original.attention_requests();
                let (expected,expected_projection)=source.run(||unsafe {
                    let output=full.execute_query(&q,sink,&requests,Some(&selected))?;
                    let mut bytes=vec![0;output.values.bytes];lib.copy_d2h_quiescent(&mut bytes,output.values)?;
                    let projected=reference_projection.execute_attention(&output)?;
                    // The standalone projection recomputes RoPE from positions.
                    // Compare that table with the exact plane the tail reuses.
                    let mut table = vec![0; projected.frequencies.bytes];
                    let mut borrowed = vec![0; q.frequencies.bytes];
                    lib.copy_d2h_quiescent(&mut table, projected.frequencies)?;
                    lib.copy_d2h_quiescent(&mut borrowed, q.frequencies)?;
                    assert_eq!(table, borrowed, "projection and query RoPE tables differ");
                    let mut projected_bytes=vec![0;projected.projected.bytes];
                    lib.copy_d2h_quiescent(&mut projected_bytes,projected.projected)?;
                    Ok((bytes,projected_bytes))
                })?;
                if graphs {
                    // Attach real banks even for non-windowed prefill. Neither
                    // half nor the projection tail may capture or replay there.
                    let modes: &[&str] = if step == Step::Prefill { &["prefill"] }
                        else { &["eager", "lazy", "startup"] };
                    for &mode in modes {
                        let mut wave = DualAttentionWave::new([source, peer], 64, DualAttentionWave::device_bytes(64)?)?;
                        wave.install_attention_plan(plan)?;
                        wave.set_step(step);
                        let input = projection.input();
                        // Prefill stages the guarded gather into WO-A on the
                        // projection stream. Decode gathers directly into WO-A.
                        let gather = if step == Step::Prefill {
                            let arena = wave.prefill_output_for_test();
                            assert_ne!(arena.ptr, input.ptr);
                            arena
                        } else { input };
                        let mut tail = Projection { wave: &mut projection, tokens: &tokens,
                            frequencies: q.frequencies, gather, projected: None };
                        if mode != "eager" {
                            let layout = graph_policy::DecodeLayout { ranks: 2, lanes: 1, dual: Some(map) };
                            graph_policy::attach(&lib, layout, true, DecodeGraphBuckets::Off,
                                |visit| wave.visit_graph_banks(visit))?;
                        }
                        // SAFETY: all checkpoint weights and bindings outlive wave. No
                        // producers are in flight, and each step completes before reuse.
                        let before = counts(&mut wave)?;
                        if mode == "startup" {
                            eprintln!("start capture owner={} rows={rows}", source.id);
                            source.run(|| unsafe { wave.capture_startup(layer, rows, sink,
                                Some(selected.selected), true, input, &mut tail) })?;
                            eprintln!("end capture owner={} rows={rows}", source.id);
                        }
                        let mut prev = counts(&mut wave)?;
                        for gpu in 0..2 {
                            let n = if gpu == source.id as usize { 2 } else { 1 };
                            assert_eq!(prev[gpu].0 - before[gpu].0, if mode == "startup" { n } else { 0 });
                        }
                        for pass in 0..2 {
                            eprintln!("start owner={} rows={rows} mode={mode} pass={pass}", source.id);
                            source.run(|| {
                                lib.copy_h2d(input, &vec![0xa5; input.bytes])?;
                                if let Some(out) = tail.projected {
                                    lib.copy_h2d(out, &vec![0xa5; out.bytes])?;
                                }
                                unsafe {
                                    wave.enqueue_cached_owned(&q, sink, &bank, &original, Some(&selected))?;
                                    runtime.block_on(wave.complete_owned_tail(input, &mut tail))?;
                                }
                                for (mut buffer, want) in [(input, &expected), (tail.projected.unwrap(), &expected_projection)] {
                                    buffer.bytes = want.len();
                                    let mut actual = vec![0; want.len()];
                                    lib.copy_d2h_quiescent(&mut actual, buffer)?;
                                    ensure!(actual == *want, "byte mismatch in {} bytes", want.len());
                                }
                                Ok(())
                            })?;
                            let next = counts(&mut wave)?;
                            for gpu in 0..2 {
                                let n = if gpu == source.id as usize { 2 } else { 1 };
                                let expected_counts = match (mode, pass) {
                                    ("eager" | "prefill", _) => (0, 0, 0),
                                    ("lazy", 0) => (n, 0, n),
                                    _ => (0, n, n),
                                };
                                let (c, h, l) = next[gpu];
                                let (pc, ph, pl) = prev[gpu];
                                assert_eq!((c-pc, h-ph, l-pl), expected_counts, "captures/hits/launches gpu={gpu}");
                            }
                            prev = next;
                            eprintln!("end owner={} rows={rows} mode={mode} pass={pass}", source.id);
                        }
                    }
                    continue;
                }
                // Cancel before completing cold preparation or a warm replay,
                // then immediately reuse the same copies and both attention waves.
                drop(unsafe { dual.enqueue_cached(&q,sink,&bank,&original,Some(&selected))? });
                unsafe { dual.enqueue_cached_owned(&q,sink,&bank,&original,Some(&selected))?; }
                let failed=runtime.block_on(unsafe { dual.complete_owned_then(|output,stream| {
                    projection.prepare_chain_graph(q.tokens()?, q.frequencies)?;
                    projection.enqueue_chain_graph(&output, q.frequencies, stream)?;
                    Err::<(),_>(anyhow::anyhow!("injected projection continuation error"))
                }) });
                assert!(failed.unwrap_err().to_string().contains("injected projection continuation error"));
                for direct in [false, true] {
                    let input = projection.input();
                    let consume = |output: crate::families::deepseek_v41::v41_sparse_attention::QueuedSparseAttention, stream| unsafe {
                        projection.prepare_chain_graph(q.tokens()?, q.frequencies)?;
                        let projected=projection.enqueue_chain_graph(&output, q.frequencies, stream)?;
                        Ok((output,projected))
                    };
                    let (output,projected) = if direct {
                        // SAFETY: the exclusive projection wave and all original
                        // producers remain live through the same stream wait.
                        let pending = unsafe { dual.enqueue_cached(&q,sink,&bank,&original,Some(&selected))? };
                        runtime.block_on(unsafe { pending.complete_into(input, consume) })?
                    } else {
                        unsafe { dual.enqueue_cached_owned(&q,sink,&bank,&original,Some(&selected))?; }
                        assert!(unsafe { dual.enqueue_cached_owned(&q,sink,&bank,&original,Some(&selected)) }.is_err());
                        runtime.block_on(unsafe { dual.complete_owned_then(consume) })?
                    };
                    assert_eq!(output.values.ptr == input.ptr, direct);
                    let mut actual=vec![0;output.values.bytes];
                    source.run(||lib.copy_d2h_quiescent(&mut actual,output.values))?;
                    assert_eq!(actual.len(),expected.len());
                    let mut max_error=0f32;
                    for (a,b) in actual.chunks_exact(2).zip(expected.chunks_exact(2)) {
                        let decode=|v:&[u8]|f32::from_bits(u32::from(u16::from_ne_bytes([v[0],v[1]]))<<16);
                        let (a,b)=(decode(a),decode(b));
                        max_error=max_error.max((a-b).abs());
                        assert!(a.is_finite() && b.is_finite() && (a-b).abs()<=0.02+0.02*b.abs(),
                            "dual attention differs: layer={layer} seed={seed} actual={a} expected={b}");
                    }
                    eprintln!("dual cached attention layer={layer} seed={seed} max_abs_error={max_error}");
                    assert_eq!(actual,expected,"compact attention differs from full-head attention");
                    let mut actual_projection=vec![0;projected.bytes];
                    source.run(||lib.copy_d2h_quiescent(&mut actual_projection,projected))?;
                    assert_eq!(actual_projection,expected_projection,"dual attention projection continuation differs");
                }
                // Repeated consumption of the same source must preserve its copy.
                for _ in 0..2 {
                    let mirrored=unsafe { inputs.enqueue(&bank,&original,stream.raw)? };
                    stream.drain()?;
                    let (requests,n)=mirrored.attention_requests();assert_eq!(n,1);
                    let a=&original.windows[0];let b=requests[0].window;
                    assert_eq!(a.binding,b.binding);assert_eq!(a.metadata(4)?,b.metadata(4)?);
                    let compare=|a:CuteafdDeviceBuffer,b:CuteafdDeviceBuffer,offset:usize,bytes:usize|->Result<()> {
                        let slice=|buffer:CuteafdDeviceBuffer|CuteafdDeviceBuffer {
                            ptr:unsafe { buffer.ptr.cast::<u8>().add(offset).cast() },bytes,..buffer };
                        let mut left=vec![0;bytes];let mut right=left.clone();
                        source.run(||lib.copy_d2h_quiescent(&mut left,slice(a)))?;
                        peer.run(||lib.copy_d2h_quiescent(&mut right,slice(b)))?;
                        assert_eq!(left,right);Ok(())
                    };
                    compare(a.values,b.values,0,5*512)?;compare(a.scales,b.scales,0,5*16)?;
                    let a=&original.sources[0];let b=requests[0].source.unwrap();
                    assert_eq!(a.binding(),b.binding());assert_eq!(a.metadata(4)?,b.metadata(4)?);
                    let metadata=a.metadata(4)?;
                    for row in 0..metadata[3] as usize {
                        let physical=metadata[4] as usize+row*metadata[5] as usize;
                        compare(a.kv_values,b.kv_values,physical*256,256)?;
                        compare(a.kv_scales,b.kv_scales,physical*32,32)?;
                    }
                }
            }
        }
        Ok(())
    }
}
pub struct PeerCacheAttention<'s> {
    windows:[Option<WindowProposal<'s>>; cuteafd_core::V41_MAX_REQUESTS],
    sources:[Option<IndexProposal<'s>>; cuteafd_core::V41_MAX_REQUESTS],
    positions:&'s [Vec<u64>],
}
impl PeerCacheAttention<'_> {
    /// Fixed stack storage; callers pass only the first returned count entries.
    pub fn attention_requests(&self)->([AttentionRequest<'_>; cuteafd_core::V41_MAX_REQUESTS],usize) {
        let n=self.positions.len();
        (std::array::from_fn(|i| {
            let i=if i<n {i} else {0};
            AttentionRequest { window:self.windows[i].as_ref().unwrap(),
                source:self.sources[i].as_ref(),positions:&self.positions[i] }
        }),n)
    }
}
impl<'a> PeerAttentionInputs<'a> {
    pub(in crate::families::deepseek_v41) fn selection_buffer(&self) -> CuteafdDeviceBuffer {
        self.selected.buffer
    }
    pub fn device_bytes(capacity:usize)->Result<usize> {
        Ok(ProposalReplica::device_bytes(capacity,ProposalFormat::WindowFp8)?
            +4*ProposalReplica::device_bytes(capacity,ProposalFormat::CompressedFp4)?+capacity*2048)
    }
    pub fn new(source:Device<'a>,peer:Device<'a>,capacity:usize,budget:usize)->Result<Self> {
        ensure!(Self::device_bytes(capacity)?<=budget,"peer attention inputs exceed budget");
        let source_buffer=||ProposalReplica::new(source,peer,capacity,ProposalFormat::CompressedFp4);
        Ok(Self { device:peer,window:ProposalReplica::new(source,peer,capacity,ProposalFormat::WindowFp8)?,
            sources:[source_buffer()?,source_buffer()?,source_buffer()?,source_buffer()?],
            source_bindings:std::array::from_fn(|_|std::cell::Cell::new([None; cuteafd_core::V41_MAX_REQUESTS])),selected:Allocation::new(peer,capacity*2048,Tag::workspace("v41/peer-attention-inputs"))?,
            copy:peer.run(||peer.library.v41_peer_copy())?,capacity })
    }
    /// # Safety
    /// Original producers and committed replica writes are complete or precede
    /// stream, which belongs to the peer device. Retain this owner, bank and
    /// original views through all consumers. Drain stream on any error/cancellation.
    /// No earlier attention may still consume this lane's window/selection buffers.
    pub unsafe fn enqueue<'s>(&'s self,bank:&'s BackboneCache<'_>,original:&'s CacheAttention<'_>,
        stream:*mut c_void)->Result<PeerCacheAttention<'s>> {
        let n=original.windows.len();
        ensure!(n>0 && n<=cuteafd_core::V41_MAX_REQUESTS && original.positions.len()==n
            && (original.sources.is_empty() || original.sources.len()==n),"invalid peer attention requests");
        ensure!(original.positions.iter().map(Vec::len).sum::<usize>()<=self.capacity,
            "peer attention rows exceed capacity");
        let mut windows=std::array::from_fn(|_|None);
        let mut sources=std::array::from_fn(|_|None);
        for (i,proposal) in original.windows.iter().enumerate() {
            let state=bank.windows.get(proposal.layer).context("invalid peer window layer")?;
            let replica=state.replica_ref().context("peer window cache absent")?;
            ensure!(replica.device().id==self.device.id,"peer window device differs");
            unsafe { proposal.copy_peer(&self.window,stream)?; }
            let (values,scales)=self.window.buffers();
            windows[i]=Some(unsafe { replica.proposal(state,proposal,values,scales)? });
        }
        if let Some(first)=original.sources.first() {
            let index=SOURCES.iter().position(|&l|l==first.source_layer).context("invalid peer source layer")?;
            ensure!(original.sources.iter().all(|s|s.source_layer==first.source_layer),"peer source layers differ");
            let bindings=std::array::from_fn(|i|original.sources.get(i).map(IndexProposal::binding));
            let changed=self.source_bindings[index].get()!=bindings;
            // Recopy after any partially failed submission; publish the key last.
            if changed { self.source_bindings[index].set([None; cuteafd_core::V41_MAX_REQUESTS]); }
            let state=&bank.sources[index];
            let replica=state.replica_ref().context("peer source cache absent")?;
            ensure!(replica.device().id==self.device.id,"peer source device differs");
            let storage=&self.sources[index];
            for (i,proposal) in original.sources.iter().enumerate() {
                if changed { unsafe { proposal.copy_peer(storage,stream)?; } }
                let (values,scales)=storage.buffers();
                sources[i]=Some(unsafe { proposal.peer_attention(state,replica,values,scales)? });
            }
            self.source_bindings[index].set(bindings);
        }
        Ok(PeerCacheAttention { windows,sources,positions:&original.positions })
    }
    /// # Safety
    /// Same stream/owner contract as enqueue. Selection production is complete.
    pub unsafe fn selection<'s>(&'s self,original:&'s IndexSelectionOutput<'_>,stream:*mut c_void)
        ->Result<IndexSelectionOutput<'s>> {
        ensure!(original.rows>0 && original.rows<=self.capacity,"peer selection exceeds capacity");
        let selected=CuteafdDeviceBuffer { bytes:original.rows*2048,..self.selected.buffer };
        self.device.run(||unsafe { self.copy.launch(selected,original.selected,selected.bytes,stream) })?;
        unsafe { original.peer_attention(selected) }
    }
}

#[cfg(test)]
mod shared_cache_tests {
    use super::*;
    use crate::shared::memory::{chain::StageChain,device::Stream,row_window::ScratchGuard};
    fn run(guarded:bool)->Result<()> {
        let lib=unsafe {NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)?};lib.cuda_set_device(0)?;
        let catalog=cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let map=CachePlacement::encoder_decoder();let source=Device {library:&lib,id:map.attention(2)? as i32};
        let peer=Device {library:&lib,id:1-source.id};
        let mut bank=BackboneCache::new_replicated(&lib,map,2,[2;4],BackboneCache::replicated_device_bytes(map,2,[2;4])?)?;
        let leases=[bank.begin_request(0,42)?,bank.begin_request(1,43)?];
        let batches=leases.map(|lease|bank.plan(&[CacheWork {lease,tokens:5,kind:ExpertV2SourceKind::Prefill}]))
            .into_iter().collect::<Result<Vec<_>>>()?;
        use crate::families::deepseek_v41::{v41_window::WindowWeights,v41_compressor::CompressorWeights};
        let ww=source.own(||WindowWeights::load(&lib,&catalog,2,WindowWeights::device_bytes(&lib,&catalog,2)?,1<<20))?;
        let cw=source.own(||CompressorWeights::load(&lib,&catalog,2,CompressorWeights::device_bytes(&catalog,2)?,1<<20))?;
        let mut windows=[source.own(||ww.wave(16,usize::MAX))?,source.own(||ww.wave(16,usize::MAX))?];
        let mut sources=[source.own(||cw.wave(16,usize::MAX))?,source.own(||cw.wave(16,usize::MAX))?];
        for i in 0..2 {
            let host:Vec<u8>=(0..5*5120).flat_map(|n| {
                let f=((n*7+i*11)%29) as f32/32.0-0.4;((f.to_bits()>>16) as u16).to_ne_bytes()
            }).collect();
            source.run(||unsafe {
                lib.copy_h2d(windows[i].input(),&host)?;lib.copy_h2d(sources[i].input(),&host)?;
                windows[i].execute(bank.window(&batches[i],2)?,&batches[i].window_chunks(2)?)?;
                sources[i].execute(bank.source(&batches[i],2)?,&batches[i].source_chunks(2)?)
            })?;
        }
        let originals=[bank.attention(&batches[0],2,&windows[0],Some(&sources[0]))?,
            bank.attention(&batches[1],2,&windows[1],Some(&sources[1]))?];
        let arena=PeerAttentionInputs::new(source,peer,16,PeerAttentionInputs::device_bytes(16)?)?;
        let writer=Stream::new(peer)?;let reader=Stream::new(peer)?;
        let guard=ScratchGuard::new(&lib,&[source.id,peer.id])?;
        let metadata=originals[0].sources[0].metadata(4)?;
        let (offset,count,step)=(metadata[4] as usize,metadata[3] as usize,metadata[5] as usize);
        assert!(count>0);
        let bytes=(offset+(count-1)*step+1)*256;
        let saved=[Allocation::new(peer,bytes, crate::shared::memory::TEST)?,Allocation::new(peer,bytes, crate::shared::memory::TEST)?];
        let read=|buffer:CuteafdDeviceBuffer,device:Device<'_>|->Result<Vec<u8>> {
            let mut raw=vec![0;bytes];device.run(||lib.copy_d2h_quiescent(&mut raw,CuteafdDeviceBuffer {bytes,..buffer}))?;
            Ok((0..count).flat_map(|row|raw[(offset+row*step)*256..(offset+row*step+1)*256].iter().copied()).collect())
        };
        let expected=[read(originals[0].sources[0].kv_values,source)?,read(originals[1].sources[0].kv_values,source)?];
        assert_ne!(expected[0],expected[1]);
        let copy=|index:usize,dst:CuteafdDeviceBuffer,stream:*mut c_void|->Result<()> {
            let mirrored=unsafe {arena.enqueue(&bank,&originals[index],writer.raw)?};
            let (requests,_)=mirrored.attention_requests();
            let values=requests[0].source.unwrap().kv_values;
            peer.run(||unsafe {lib.copy_d2d_async(dst,values,bytes,stream)})
        };
        // Exact peer copies and readers are warm before the device gate.
        for i in 0..2 {copy(i,saved[i].buffer,writer.raw)?;writer.drain()?;}
        let chains=[StageChain::on_devices(&lib,&[source.id,peer.id])?,StageChain::on_devices(&lib,&[source.id,peer.id])?];
        let runtime=tokio::runtime::Builder::new_current_thread().build()?;
        let gate=peer.run(||unsafe {cuteafd_ffi::test_support::CudaStreamGate::new(&lib,reader.raw)})?;
        runtime.block_on(chains[0].handle().scope(async {
            let mirrored=unsafe {arena.enqueue(&bank,&originals[0],writer.raw)?};
            let (requests,_)=mirrored.attention_requests();let values=requests[0].source.unwrap().kv_values;
            peer.run(||unsafe {
                crate::shared::memory::chain::finish(&lib,writer.raw)?;
                crate::shared::memory::chain::join(&lib,reader.raw)?;
                lib.copy_d2d_async(saved[0].buffer,values,bytes,reader.raw)?;
                crate::shared::memory::chain::finish(&lib,reader.raw)
            })?;guard.release()
        }))?;
        runtime.block_on(chains[1].handle().scope(async {
            if guarded {peer.run(||unsafe {guard.acquire(writer.raw)})?;}
            copy(1,saved[1].buffer,writer.raw)?;
            peer.run(||unsafe {crate::shared::memory::chain::finish(&lib,writer.raw)})
        }))?;
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(if guarded {2}else {30});let mut done=false;
        while std::time::Instant::now()<deadline {if peer.run(||unsafe {lib.cuda_stream_query(writer.raw)})? {done=true;break;}
            std::thread::sleep(std::time::Duration::from_millis(10));}
        peer.run(|| {drop(gate);Ok(())})?;for chain in &chains {chain.drain()?;}reader.drain()?;
        assert_eq!(done,!guarded,"mirrored B completion before A reader release");
        if guarded {assert_eq!(read(saved[0].buffer,peer)?,expected[0]);}
        else {assert_ne!(read(saved[0].buffer,peer)?,expected[0],"unguarded mirror failed to clobber");}
        assert_eq!(read(saved[1].buffer,peer)?,expected[1]);
        // A remains live throughout B. A -> B -> A must recopy A with caching enabled.
        copy(0,saved[0].buffer,writer.raw)?;writer.drain()?;
        assert_eq!(read(saved[0].buffer,peer)?,expected[0]);
        Ok(())
    }
    #[test]
    #[ignore = "requires V4.1 snapshot, peer proposal kernels and two GPUs"]
    fn mirrored_shared_cache_aba_preserves_gated_live_bindings()->Result<()> {for _ in 0..3 {run(true)?;}Ok(())}
    #[test]
    #[ignore = "requires V4.1 snapshot, peer proposal kernels and two GPUs"]
    fn mirrored_without_guard_clobbers_live_binding_reader()->Result<()> {for _ in 0..3 {run(false)?;}Ok(())}
}
