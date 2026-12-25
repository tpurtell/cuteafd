//! One request lane's distributed backbone execution and transaction progress.
use super::placement::PendingPlacedProduction;
use super::*;

pub struct DistributedExecution<'w, 'a> {
    weights: &'w CacheProducerWeights<'a>,
    pub producers: PlacedProducerWaves<'w, 'a>,
    progress: PassProgress,
    produced: Option<Produced>,
    publication: Option<(u64, usize)>,
}
pub struct PendingDistributedProduction<'p, 'w, 'i, 'a> {
    pending: PendingPlacedProduction<'p, 'w, 'i, 'a>,
    produced: &'p mut Option<Produced>,
    batch: u64,
    layer: usize,
    indexed: bool,
    started: std::time::Instant,
}
impl PendingDistributedProduction<'_, '_, '_, '_> {
    /// # Safety
    /// Retain the original query/cache owners until completion or drained drop.
    pub unsafe fn poll(&mut self, bank: &BackboneCache<'_>, batch: &CacheBatch) -> Result<bool> {
        if !unsafe { self.pending.poll(bank, batch)? } {
            return Ok(false);
        }
        self.finish();
        Ok(true)
    }
    /// # Safety
    /// As for poll; additionally abort queued publication before request release.
    pub unsafe fn poll_encoder(
        &mut self,
        bank: &mut BackboneCache<'_>,
        batch: &CacheBatch,
    ) -> Result<bool> {
        if !unsafe { self.pending.poll_encoder(bank, batch)? } {
            return Ok(false);
        }
        self.finish();
        Ok(true)
    }
    fn finish(&mut self) {
        *self.produced = Some(Produced {
            batch: self.batch,
            layer: self.layer,
            started: self.started,
            producer_us: self.started.elapsed().as_micros() as u64,
            indexed: self.indexed,
        });
    }
}
/// Scope every poll and cancellation of attention/FFN work to this layer's GPU.
pub struct PlacedPreparedLayer<'l, 'w, 'a> {
    device: Device<'a>,
    prepared: Option<PreparedLayer<'l, 'w, 'a>>,
}
impl PlacedPreparedLayer<'_, '_, '_> {
    #[cfg(test)]
    pub async unsafe fn trace_ffn_input(mut self, destination: cuteafd_ffi::CuteafdDeviceBuffer, stream: *mut std::ffi::c_void)
        -> Result<(Self, (u64, usize, usize))> {
        let prepared = self.prepared.take().context("trace owner absent")?;
        let (prepared, record) = self.device.future(unsafe {
            prepared.trace_ffn_input(self.device.library, destination, stream)
        }).await?;
        self.prepared = Some(prepared);
        Ok((self, record))
    }
    /// # Safety
    /// Retain this batch's producers/index, lane, transport and modality mask
    /// through completion or drained cancellation, as for PreparedLayer::execute.
    pub async unsafe fn execute<'t>(
        mut self,
        transport: &'t mut NativeTp4Wave<'_>,
        placement: u64,
        image_mask: &[u8],
    ) -> Result<CompletedLayer<'t>> {
        self.device
            .future(unsafe {
                self.prepared
                    .take()
                    .expect("prepared layer present")
                    .execute(transport, placement, image_mask)
            })
            .await
    }
}
impl PlacedPreparedLayer<'_, '_, '_> {
    /// Finish the attention on its GPU and release the lane borrow (a prefill
    /// unit's FFN runs in a later executor hook).
    pub async fn into_unit(mut self) -> Result<super::UnitPreparedLayer> {
        let prepared = self.prepared.take().context("prepared layer absent")?;
        self.device.future(prepared.into_unit()).await
    }
}
impl Drop for PlacedPreparedLayer<'_, '_, '_> {
    fn drop(&mut self) {
        if let Some(prepared) = self.prepared.take() {
            if let Err(error) = self.device.run(|| {
                drop(prepared);
                Ok(())
            }) {
                tracing::error!(%error,"draining unexecuted placed attention");
            }
        }
    }
}
impl<'w, 'a> DistributedExecution<'w, 'a> {
    pub fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn crate::shared::decode_graph::CacheAttached) -> Result<()>) -> Result<()> {
        for wave in &mut self.producers.windows { wave.get_mut().visit_graph_banks(f)?; }
        for wave in &mut self.producers.sources { wave.get_mut().visit_graph_banks(f)?; }
        Ok(())
    }
    pub fn startup_sinks(&self) -> &[cuteafd_ffi::CuteafdDeviceBuffer; 40] { &self.weights.sink_views }
    pub fn startup_source(&self, bank: &BackboneCache<'a>, layer: usize, rows: usize)
        -> Result<crate::families::deepseek_v41::v41_compressor::IndexScoreGeometry> {
        let index = [2, 8, 14, 20].iter().position(|&source| source == layer)
            .context("startup index source absent")?;
        let wave = &self.producers.sources[index];
        let state = &bank.sources()[index];
        ensure!(wave.device.id == state.device.id, "startup index source device differs");
        wave.get().startup_index_geometry(state.get(), rows)
    }
    /// As [`super::BackboneExecution::abort_queries`], on each producer's GPU.
    pub fn abort_queries(&mut self) -> Result<()> {
        self.produced = None;
        let mut result = Ok(());
        for wave in &mut self.producers.windows {
            let device = wave.device;
            if let Err(error) = device.run(|| wave.get_mut().abort_query()) { result = Err(error); }
        }
        for wave in &mut self.producers.sources {
            let device = wave.device;
            if let Err(error) = device.run(|| wave.get_mut().abort_query()) { result = Err(error); }
        }
        result
    }
    pub fn new(
        weights: &'w CacheProducerWeights<'a>,
        capacity: u32,
        budgets: [usize; 2],
    ) -> Result<Self> {
        Ok(Self {
            weights,
            producers: PlacedProducerWaves::new(weights, capacity, budgets)?,
            progress: PassProgress::default(),
            produced: None,
            publication: None,
        })
    }
    /// Every prefill slot's producers on one placed storage set per GPU.
    pub fn on_storage(weights: &'w CacheProducerWeights<'a>, storage: &super::PlacedProducerStorage<'a>) -> Result<Self> {
        Ok(Self {
            weights,
            producers: PlacedProducerWaves::on_storage(weights, storage)?,
            progress: PassProgress::default(),
            produced: None,
            publication: None,
        })
    }
    pub fn select_window(&mut self, window: crate::shared::memory::row_window::RowWindow) -> Result<()> {
        self.producers.select_window(window)
    }
    /// All external readers/writers have completed or drained before restarting.
    pub fn restart_for(&mut self, stage: CacheStage) {
        self.progress = PassProgress::for_stage(stage);
        self.produced = None;
    }
    /// # Safety
    /// Query is complete. Its owner and this batch's bank slots remain immutable
    /// through production and subsequent attention completion/cancellation.
    pub unsafe fn enqueue_production<'p, 'i>(
        &'p mut self,
        bank: &BackboneCache<'_>,
        batch: &CacheBatch,
        lane: &BackboneLane<'_, '_>,
        index: Option<&'p mut DeviceOwner<'a, IndexLane<'i, 'a>>>,
    ) -> Result<PendingDistributedProduction<'p, 'w, 'i, 'a>> {
        ensure!(
            self.produced.is_none() && batch.stage() == self.progress.stage,
            "distributed production phase or pending result differs"
        );
        ensure!(
            self.publication.is_none(),
            "encoder publication still pending"
        );
        let query = lane.query_output()?;
        let layer = query.layer;
        if batch.stage() == CacheStage::Encoder && layer == 20 {
            self.progress.begin_decoder_source(batch.identity())?;
        } else {
            self.progress.begin(batch.identity(), layer)?;
        }
        let indexed = index.is_some();
        ensure!(
            indexed == (INDEX.contains(&layer) && batch.stage().windows().contains(&layer)),
            "distributed index producer presence differs"
        );
        let started = std::time::Instant::now();
        let pending = unsafe {
            match index {
                Some(index) => self
                    .producers
                    .enqueue_production_and_index(bank, batch, &query, index)?,
                None => self.producers.enqueue_production(bank, batch, &query)?,
            }
        };
        Ok(PendingDistributedProduction {
            pending,
            produced: &mut self.produced,
            batch: batch.identity(),
            layer,
            indexed,
            started,
        })
    }
    /// # Safety
    /// Completed cache/index proposals are retained until this prepared layer's
    /// attention consumer completes or drains. The bank borrow ends on return.
    pub unsafe fn prepare_layer<'l, 'lw>(
        &mut self,
        bank: &BackboneCache<'_>,
        batch: &CacheBatch,
        lane: &'l mut DeviceOwner<'a, BackboneLane<'lw, 'a>>,
        index: Option<&IndexLane<'_, '_>>,
    ) -> Result<PlacedPreparedLayer<'l, 'lw, 'a>> {
        let produced = self
            .produced
            .take()
            .context("distributed layer production incomplete")?;
        ensure!(
            self.progress.invalid
                && self.progress.batch == Some(batch.identity())
                && self.progress.next == produced.layer
                && produced.batch == batch.identity()
                && self.progress.stage == batch.stage()
                && batch.stage().windows().contains(&produced.layer),
            "distributed prepared layer identity differs"
        );
        let layer = produced.layer;
        let device = lane.device;
        ensure!(
            device.id == bank.attention_device(layer)?.id,
            "distributed lane and cache GPUs differ"
        );
        let source = SOURCES
            .iter()
            .rposition(|&l| l <= layer)
            .filter(|&i| !batch.stage().reuses_sources() && !batch.is_reserved())
            .map(|i| self.producers.sources[i].get());
        let cache = bank.attention(batch, layer, &self.producers.windows[layer], source)?;
        let indexed_us = produced.started.elapsed().as_micros() as u64;
        let sink = self.weights.sink_views[layer];
        let rows = batch.expert_rows();
        let pending = device.run(|| unsafe {
            lane.get_mut().enqueue_attention_replicated_ffn(sink,bank,&cache,index)
        })?;
        Ok(PlacedPreparedLayer {
            device,
            prepared: Some(PreparedLayer {
                ffn: PreparedFfn::Pending(pending),
                rows,
                batch: batch.identity(),
                layer,
                started: produced.started,
                produced_us: produced.producer_us,
                indexed_us,
                attended_us: indexed_us,
            }),
        })
    }
    /// # Safety
    /// The completed transport and lane describe this exact layer/batch. Retain
    /// both until the final mHC producer completes or drains on cancellation.
    pub async unsafe fn complete_layer(
        &mut self,
        batch: &CacheBatch,
        lane: &mut DeviceOwner<'a, BackboneLane<'_, 'a>>,
        completed: CompletedLayer<'_>,
    ) -> Result<()> {
        ensure!(
            self.progress.invalid
                && self.progress.batch == Some(completed.batch)
                && batch.identity() == completed.batch
                && self.progress.next == completed.layer
                && self.progress.stage == batch.stage(),
            "distributed completion identity differs"
        );
        let device = lane.device;
        ensure!(
            completed.result.values.device_id == device.id,
            "distributed FFN result GPU differs"
        );
        device
            .future(unsafe {
                lane.get_mut()
                    .finish_ffn_cooperative(completed.result.binding(), completed.result.values)
            })
            .await?;
        completed.log_cost(lane);
        tracing::debug!(target: "cuteafd::timing", layer=completed.layer, rows=completed.rows,
            production_and_index_us=completed.indexed_us,
            attention_us=completed.attended_us-completed.indexed_us,
            experts_us=completed.experts_us-completed.attended_us,
            finish_us=completed.started.elapsed().as_micros() as u64-completed.experts_us,
            "distributed target layer");
        self.progress.finish();
        Ok(())
    }
    pub fn finish_decoder_source(&mut self, batch: &CacheBatch) -> Result<()> {
        let produced = self
            .produced
            .take()
            .context("distributed encoder boundary incomplete")?;
        ensure!(
            self.progress.invalid
                && self.progress.next == 20
                && self.progress.stage == CacheStage::Encoder
                && produced.layer == 20
                && produced.batch == batch.identity()
                && self.progress.batch == Some(batch.identity()),
            "distributed encoder boundary identity differs"
        );
        self.progress.finish_decoder_source();
        Ok(())
    }
    /// Queue publication only after this layer's attention/FFN consumers drain.
    /// # Safety
    /// Retain bank and producer owners until publication or explicit abort.
    pub unsafe fn enqueue_encoder_publication(
        &mut self,
        bank: &BackboneCache<'_>,
        batch: &CacheBatch,
        layer: usize,
    ) -> Result<()> {
        ensure!(
            batch.is_reserved()
                && batch.stage() == CacheStage::Encoder
                && self.publication.is_none()
                && !self.progress.invalid
                && self.progress.batch == Some(batch.identity())
                && layer < 20
                && self.progress.next == layer + 1,
            "encoder publication requires this completed layer"
        );
        self.publication = Some((batch.identity(), layer));
        if layer < 20 {
            unsafe {
                bank.enqueue_encoder_window(batch, layer, &mut self.producers.windows[layer])?;
            }
        }
        Ok(())
    }
    /// A prefill unit publishes layer `layer`'s window KV right after its
    /// attention was queued (as one RTX does), before its FFN: the next unit
    /// attends `layer` before this one lands it (shared executor order).
    /// # Safety
    /// As [`Self::enqueue_encoder_publication`]; the layer's production completed.
    pub unsafe fn enqueue_unit_window_publication(&mut self, bank: &BackboneCache<'_>,
        batch: &CacheBatch, layer: usize) -> Result<()> {
        ensure!(batch.is_reserved() && batch.stage() == CacheStage::Encoder && self.publication.is_none()
            && self.progress.invalid && self.progress.batch == Some(batch.identity())
            && layer < 20 && self.progress.next == layer,
            "unit window publication requires this layer's queued attention");
        self.publication = Some((batch.identity(), layer));
        unsafe { bank.enqueue_encoder_window(batch, layer, &mut self.producers.windows[layer]) }
    }
    /// Device-ordered prefill units (#815 option (i)): publish layer `layer`'s
    /// window as a chained direct commit right after its queued attention, no
    /// host wait; the next unit's attention orders after it by the unit's
    /// publication event.
    pub fn publish_unit_window(&mut self, bank: &mut BackboneCache<'_>, batch: &CacheBatch, layer: usize) -> Result<()> {
        ensure!(crate::shared::memory::chain::deferred(), "chained window publication needs a device-ordered scope");
        ensure!(batch.is_reserved() && batch.stage() == CacheStage::Encoder && self.publication.is_none()
            && self.progress.invalid && self.progress.batch == Some(batch.identity())
            && layer < 20 && self.progress.next == layer,
            "unit window publication requires this layer's queued attention");
        bank.publish_encoder_window(batch, layer, &mut self.producers.windows[layer])
    }
    pub fn poll_encoder_publication(&self) -> Result<bool> {
        use crate::families::deepseek_v41::v41_backbone_cache::CacheWave;
        let (_, layer) = self.publication.context("encoder publication absent")?;
        if layer < 20 && !self.producers.windows[layer].on_device(|wave| wave.poll_commit())? {
            return Ok(false);
        }
        Ok(true)
    }
    pub fn finish_encoder_publication(
        &mut self,
        bank: &mut BackboneCache<'_>,
        batch: &CacheBatch,
    ) -> Result<()> {
        let (identity, layer) = self.publication.context("encoder publication absent")?;
        ensure!(
            identity == batch.identity() && self.poll_encoder_publication()?,
            "encoder publication identity differs or writes pending"
        );
        if layer < 20 {
            bank.publish_encoder_window(batch, layer, &mut self.producers.windows[layer])?;
        }
        self.publication = None;
        Ok(())
    }
    /// # Safety
    /// Retain cache bank and lane owners until publication or explicit abort.
    pub unsafe fn enqueue_cache_commit(
        &mut self,
        bank: &BackboneCache<'_>,
        batch: &CacheBatch,
        accepted: &[u32],
    ) -> Result<()> {
        ensure!(
            self.publication.is_none(),
            "encoder publication still pending"
        );
        self.progress.commit(batch.identity())?;
        unsafe { self.producers.enqueue_cache_commit(bank, batch, accepted) }
    }
    pub fn poll_cache_commit(&self) -> Result<bool> {
        self.producers.poll_cache_commit()
    }
    pub fn finish_cache_commit(
        &mut self,
        bank: &mut BackboneCache<'_>,
        batch: &CacheBatch,
        accepted: &[u32],
    ) -> Result<()> {
        self.producers.finish_cache_commit(bank, batch, accepted)?;
        self.restart_for(batch.stage());
        Ok(())
    }
    pub fn abort_cache_commit(&mut self, bank: &mut BackboneCache<'_>) -> Result<()> {
        self.progress.invalid = true;
        self.produced = None;
        let result = self.producers.abort_cache_commit(bank);
        self.publication = None;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::deepseek_v41::v41_backbone_cache::CacheWork;
    use crate::families::deepseek_v41::v41_backbone_lane::BackboneLaneWeights;
    use crate::families::deepseek_v41::v41_backbone_shared::tp2::Weights as SharedWeights;
    use crate::families::deepseek_v41::v41_experts::tp2_ffn;
    use crate::families::deepseek_v41::v41_index_lane::IndexLaneWeights;
    use crate::families::deepseek_v41::v41_target_embedding::TargetEmbeddingWave;
    use cuteafd_transport::{ExpertV2SourceKind, TcpTransportConfig, expert::SparkExperts};
    use std::rc::Rc;
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT and two CUDA GPUs"]
    fn distributed_layer_zero_tp2_matches_single_gpu_execution_and_handoff() -> Result<()> {
        let lib = unsafe {
            NativeLibrary::load_for_experts(
                std::env::var("CUTEAFD_NATIVE_LIB")?,
                cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            )?
        };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?),
        )?;
        lib.cuda_set_device(0)?;
        let devices = [
            Device {
                library: &lib,
                id: 0,
            },
            Device {
                library: &lib,
                id: 1,
            },
        ];
        // Exercise the entire layer on GPU1 and the next-layer handoff to GPU0.
        let map = CachePlacement::new(std::array::from_fn(|layer| usize::from(layer == 0)))?;
        let weights = BackboneLaneWeights::load_distributed(
            &lib,
            &catalog,
            map,
            BackboneLaneWeights::distributed_device_bytes(&lib, &catalog, map)?,
            1024 * 1024,
        )?;
        let cache_weights = CacheProducerWeights::load_distributed(
            &lib,
            &catalog,
            map,
            CacheProducerWeights::distributed_device_bytes(&lib, &catalog, map)?,
            1024 * 1024,
        )?;
        let single_weights = BackboneLaneWeights::load(
            &lib,
            &catalog,
            BackboneLaneWeights::device_bytes(&lib, &catalog)?,
            1024 * 1024,
        )?;
        let single_cache_weights = CacheProducerWeights::load(
            &lib,
            &catalog,
            CacheProducerWeights::device_bytes(&lib, &catalog)?,
            1024 * 1024,
        )?;
        let index_weights = IndexLaneWeights::load(
            &lib,
            &catalog,
            IndexLaneWeights::device_bytes(&lib, &catalog)?,
            1024 * 1024,
        )?;
        let names = ["embed.weight".to_string()];
        let tables = devices
            .iter()
            .map(|d| {
                d.own(|| {
                    NativeRtxTensors::load(
                        &lib,
                        &catalog,
                        &names,
                        NativeRtxTensors::plan(&catalog, &names)?,
                        1024 * 1024,
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut embeddings = tables
            .iter()
            .map(|t| {
                t.device.own(|| {
                    TargetEmbeddingWave::new(&lib, t, 16, TargetEmbeddingWave::device_bytes(16)?)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut lane = BackboneLane::new_on_device(
            &weights,
            16,
            BackboneLane::placed_workspace_bytes(&lib, 16)?,
            1,
        )?;
        let mut next = BackboneLane::new_on_device(
            &weights,
            16,
            BackboneLane::placed_workspace_bytes(&lib, 16)?,
            0,
        )?;
        let mut single = BackboneLane::new(
            &single_weights,
            16,
            BackboneLane::workspace_bytes(&lib, 16)?.iter().sum(),
        )?;
        let mut index = IndexLane::new(
            &index_weights,
            16,
            IndexLane::workspace_bytes(&lib, 16)?.iter().sum(),
        )?;
        let mut execution = DistributedExecution::new(
            &cache_weights,
            16,
            PlacedProducerWaves::device_bytes(&lib, map, 16)?,
        )?;
        let mut reference = BackboneExecution::new(
            &single_cache_weights,
            16,
            BackboneExecution::workspace_bytes(&lib, 16)?,
        )?;
        let pages = [2, 2, 2, 4];
        let mut bank = BackboneCache::new_distributed(
            &lib,
            map,
            1,
            pages,
            BackboneCache::distributed_device_bytes(map, 1, pages)?,
        )?;
        let mut single_bank =
            BackboneCache::new(&lib, 1, pages, BackboneCache::device_bytes(1, pages)?)?;
        let lease = bank.begin_request(0, 1)?;
        let single_lease = single_bank.begin_request(0, 1)?;
        let routed = tp2_ffn::load_routed_weights(
            devices, &catalog, 1, 16, [4_000_000_000; 2],
        )?;
        let shared = [
            Rc::new(vec![SharedWeights::load(
                devices[0],
                &catalog,
                0,
                SharedWeights::load_peak_device_bytes(),
            )?]),
            Rc::new(vec![SharedWeights::load(
                devices[1],
                &catalog,
                0,
                SharedWeights::load_peak_device_bytes(),
            )?]),
        ];
        let peers = [1u16, 2, 3, 4].map(|port| std::net::SocketAddr::from(([127, 0, 0, 1], port)));
        let roce = SparkExperts::new_world(cuteafd_transport::expert::SparkWorld::canonical(peers.len())?, &peers, 16, crate::families::deepseek_v41::v41_native_serve::transport_config(crate::families::deepseek_v41::v41_native_serve::protocol_v2_timing()), 0)?;
        let mut transport = NativeTp4Wave::new(&lib, roce, NativeTp4Wave::device_bytes(16)?)?;
        transport.install_tp2(tp2_ffn::Wave::new(routed, shared, 1, 16, [None, None])?)?;
        let spec = cuteafd_loader_deepseek::placement::families::deepseek_v41::execution_hops(2);
        let modes = (0..40).map(|layer| Ok(cuteafd_loader_placement::placement::LayerMode::Whole {
            gpu: map.attention(layer)? as u8, ffn: cuteafd_loader_placement::placement::FfnMode::Owner,
        })).collect::<Result<Vec<_>>>()?;
        let hops: Vec<_> = cuteafd_loader_placement::placement::plan_hops(&modes, &spec)?
            .into_iter().filter(|hop| hop.from == 1 && hop.to == 0).collect();
        let mut handoff = crate::shared::peer_split::hop::DirectInputHop::new(devices[1], devices[0], spec)?;
        handoff.bind(&hops, spec)?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        for rows in [1usize, 16, 1] {
            execution.restart_for(CacheStage::Full);
            reference.restart();
            devices[1].run(|| lane.restart())?;
            single.restart()?;
            index.restart()?;
            let batch = bank.plan(&[CacheWork {
                lease,
                tokens: rows as u32,
                kind: ExpertV2SourceKind::Prefill,
            }])?;
            let rb = single_bank.plan(&[CacheWork {
                lease: single_lease,
                tokens: rows as u32,
                kind: ExpertV2SourceKind::Prefill,
            }])?;
            let tokens: Vec<u32> = (0..rows).map(|i| 100 + i as u32).collect();
            let positions: Vec<u64> = (0..rows as u64).collect();
            for gpu in 0..2 {
                devices[gpu].run(|| {
                    let embedded = embeddings[gpu].execute(&tokens, &positions)?;
                    if gpu == 0 {
                        unsafe {
                            single.begin_embedded(&embedded)?;
                        }
                    } else {
                        unsafe {
                            lane.begin_embedded(&embedded)?;
                        }
                    }
                    Ok(())
                })?;
            }
            let mut pending = unsafe { execution.enqueue_production(&bank, &batch, &lane, None)? };
            runtime.block_on(async {
                while !unsafe { pending.poll(&bank, &batch)? } {
                    tokio::task::yield_now().await;
                }
                Ok::<_, anyhow::Error>(())
            })?;
            drop(pending);
            let prepared = unsafe { execution.prepare_layer(&bank, &batch, &mut lane, None)? };
            let mask = vec![0; rows];
            let prepared = if rows == 1 {
                // Unpolled execution still owns queued attention. Its drop must
                // scope cleanup to GPU1 even though the caller is on GPU0.
                drop(unsafe { prepared.execute(&mut transport, 0, &mask) });
                assert_eq!(lib.cuda_get_device()?, 0);
                execution.restart_for(CacheStage::Full);
                devices[1].run(|| {
                    lane.restart()?;
                    let embedded = embeddings[1].output()?;
                    unsafe {
                        lane.begin_embedded(&embedded)?;
                    }
                    Ok(())
                })?;
                let mut pending =
                    unsafe { execution.enqueue_production(&bank, &batch, &lane, None)? };
                runtime.block_on(async {
                    while !unsafe { pending.poll(&bank, &batch)? } {
                        tokio::task::yield_now().await;
                    }
                    Ok::<_, anyhow::Error>(())
                })?;
                drop(pending);
                unsafe { execution.prepare_layer(&bank, &batch, &mut lane, None)? }
            } else {
                prepared
            };

            let completed =
                runtime.block_on(unsafe { prepared.execute(&mut transport, 0, &mask) })?;
            runtime.block_on(unsafe { execution.complete_layer(&batch, &mut lane, completed) })?;
            let prepared = unsafe {
                reference.prepare_layer_cooperative(&single_bank, &rb, &mut single, &mut index)?
            };
            let completed =
                runtime.block_on(unsafe { prepared.execute(&mut transport, 0, &mask) })?;
            runtime.block_on(unsafe {
                reference.complete_layer_cooperative(&rb, &mut single, completed)
            })?;
            let actual = lane.output()?;
            let expected = single.output()?;
            for (a, b) in [
                (actual.residual, expected.residual),
                (actual.pre, expected.pre),
            ] {
                let mut left = vec![0; a.bytes];
                let mut right = vec![0; b.bytes];
                devices[1].run(|| lib.copy_d2h_quiescent(&mut left, a))?;
                lib.copy_d2h_quiescent(&mut right, b)?;
                assert_eq!(left, right, "distributed layer-zero TP2 result differs");
            }
            runtime.block_on(unsafe {
                next.get_mut()
                    .import_previous_cooperative(&actual, &mut handoff)
            })?;
            assert_eq!(next.pending_engram()?.0, 1);
            assert!(
                next.prepared_input().is_err(),
                "handoff bypassed layer-one Engram"
            );
            assert!(
                unsafe { execution.enqueue_cache_commit(&bank, &batch, &[rows as u32]) }.is_err(),
                "partial pass published a cache commit"
            );
            assert_eq!(lib.cuda_get_device()?, 0);
        }
        Ok(())
    }
}
