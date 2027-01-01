//! Official backbone routing with block-bound inputs and canonical TP4 requests.
use crate::families::deepseek_v41::v41_core_matrix::Step;
use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_block::FfnInput;
use crate::shared::decode_graph::{CacheAttached, LayerGraphs};
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, HostAllocation, LoadStream};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41ExpertInputQuantizer, V41Router};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::marker::PhantomData;
use std::rc::Rc;
use crate::shared::memory::row_window::RowWindow;
#[cfg(test)]
thread_local! {
    static PRIVATE_ALIAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
use cuteafd_loader_deepseek::serving_capacity::v41_router_planes::{self, ROW_BYTES};

unsafe fn record_v41_routes(usage: Option<&cuteafd_ffi::expert_usage::ExpertUsage<'_>>,
    device: i32, layer: usize, ids: *const std::ffi::c_void, rows: usize,
    phase: cuteafd_ffi::expert_usage::UsagePhase, stream: *mut std::ffi::c_void) -> Result<()> {
    let Some(usage) = usage else { return Ok(()); };
    let tally = usage.routes(device, layer, phase)?;
    // Count the live rows in one launch outside the router's phase-less graph.
    // SAFETY: the caller retains rows * 6 ids on the router's producer stream.
    unsafe { tally.record(ids, rows, None, 511, true, stream) }
}

/// Reserve planes: hidden, mask, scores, ids, routing, wire. These outputs
/// may survive hooks or be read on fork streams. Pinned staging and the ring
/// remain per-slot: host reads its [40][unit][6] ring only after its stream
/// drains, so another slot's queued D2H can never write the read allocation.
pub struct BackboneRouterStorage<'a> {
    stream: LoadStream<'a>,
    /// Single contiguous allocation holding all six router planes so both
    /// `input` (BF16, index 0) and `expert_input` (FP8 K32, index 5) precede
    /// `scores` (1536 B/row) and their enclosing host pages never run past the
    /// allocation (`register_device_dmabuf`), with unchanged [`Self::storage_bytes`].
    arena: DeviceAllocation<'a>,
    buffers: [CuteafdDeviceBuffer; 6],
    rows: u32,
    unit: u32,
}
impl<'a> BackboneRouterStorage<'a> {
    pub fn storage_bytes(rows: u32, unit: u32) -> Result<usize> {
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS,
            "invalid router storage rows/unit");
        Ok(cuteafd_core::aligned_device::aligned_64k_raw_bytes(v41_router_planes::layout(rows as usize).1)?)
    }
    pub fn new(library: &'a NativeLibrary, rows: u32, unit: u32) -> Result<Rc<Self>> {
        Self::storage_bytes(rows, unit)?;
        let (offsets, logical) = v41_router_planes::layout(rows as usize);
        let arena = DeviceAllocation::aligned_64k(library, logical, Tag::workspace("v41/backbone-router"))?;
        let buffers = [0, 1, 2, 3, 4, 5].map(|plane| CuteafdDeviceBuffer {
            ptr: arena.buffer.ptr.cast::<u8>().wrapping_add(offsets[plane]).cast(),
            bytes: ROW_BYTES[plane] * rows as usize,
            ..arena.buffer
        });
        Ok(Rc::new(Self {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            arena,
            buffers,
            rows, unit,
        }))
    }

    /// Whole contiguous in-place Spark request plane inside `self.arena`
    /// (`input` for BF16/NVFP4 checkpoints, `expert_input` for FP8 K32).
    ///
    /// # Safety
    /// As [`crate::shared::spark_waves::RequestPlane::new_at`].
    pub unsafe fn request_plane(&self, nvfp4: bool) -> Result<crate::shared::spark_waves::RequestPlane> {
        let plane = if nvfp4 { self.buffers[0] } else { self.buffers[5] };
        // SAFETY: forwarded from caller; `plane` lies inside `self.arena.buffer`.
        unsafe { crate::shared::spark_waves::RequestPlane::new(plane, self.arena.buffer) }
    }
}

/// Constructs the optional in-place [`crate::shared::spark_waves::RequestPlane`] for a
/// [`BackboneRouterWave`]. Decode lanes ([`Step::Decode`]) stay strictly staged and
/// never construct a `RequestPlane` so `< 62`-row NVFP4 arenas (e.g. `--decode-rows 32`,
/// `< 1 MiB` CUDA small block with potentially non-4K base) cannot fail startup (I1).
/// Serving prefill slots (`Step::Prefill` and `storage.rows >= 64`) require a valid plane and fail closed.
fn build_router_request_plane(
    storage: &BackboneRouterStorage<'_>,
    nvfp4: bool,
    step: Step,
) -> Result<Option<crate::shared::spark_waves::RequestPlane>> {
    if step == Step::Decode {
        return Ok(None);
    }
    if storage.rows >= 64 {
        // SAFETY: each slot's wave writes its disjoint row window of `storage` in
        // chain order before `send_from` and never rewrites it until `land` queues
        // `Landed` (on failure or cancellation, queue pairs quiesce before waits
        // release); `PrefillSlots::drop` retires every Spark link (destroying QPs
        // and MRs) after streams drain and before `BackboneRouterStorage` frees its arena.
        return Ok(Some(unsafe { storage.request_plane(nvfp4)? }));
    }
    // Tiny `< 64`-row shared-storage test arenas may be `< 1 MiB` with a non-4K CUDA base.
    // SAFETY: same as above when the small test storage happens to be page-contained.
    Ok(unsafe { storage.request_plane(nvfp4).ok() })
}
impl Drop for BackboneRouterStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: this storage owns its stream; drain before freeing planes.
        crate::shared::decode_graph::fatal_drain(unsafe {
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }, "router storage");
    }
}

pub struct BackboneRouterWeights<'a> {
    library: &'a NativeLibrary,
    layer: usize,
    tensors: NativeRtxTensors<'a>,
    nvfp4: bool,
}

fn router_uses_bf16_wire(catalog: &OfficialV41Catalog) -> bool {
    // Only NVFP4 bypasses the FP8 K32 expert-input quantizer; EXL3 keeps FP8 K32
    // (5280 B/row) on both RTX experts and Sparks so `expert_input` is always populated.
    catalog.nvfp4().is_some()
}
fn request_hidden_format(nvfp4: bool) -> (cuteafd_transport::ExpertV2Dtype, usize) {
    if nvfp4 {
        (cuteafd_transport::ExpertV2Dtype::Bf16, 10240)
    } else {
        (cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32, 5280)
    }
}
impl<'a> BackboneRouterWeights<'a> {
    /// Whether the router sends its experts BF16 rows (NVFP4) instead of FP8 K32 rows.
    pub fn request_nvfp4(&self) -> bool { self.nvfp4 }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.tensors.inventory(inventory)
    }
    pub(super) fn names(layer: usize) -> Result<Vec<String>> {
        ensure!(layer < 40, "invalid backbone router layer");
        Ok(["weight", "bias", "bias_vl"]
            .map(|n| format!("layers.{layer}.ffn.gate.{n}"))
            .to_vec())
    }
    pub fn device_bytes(catalog: &OfficialV41Catalog, layer: usize) -> Result<usize> {
        let bytes = NativeRtxTensors::plan(catalog, &Self::names(layer)?)?;
        ensure!(
            bytes == 3_935_232,
            "unexpected backbone router weight geometry"
        );
        Ok(bytes)
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
        budget: usize,
        staging: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, layer, budget, staging, None)
    }
    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, layer: usize,
        budget: usize, staging: usize, arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>) -> Result<Self> {
        ensure!(
            Self::device_bytes(catalog, layer)? <= budget,
            "backbone router weights exceed budget"
        );
        Ok(Self {
            library,
            layer,
            nvfp4: router_uses_bf16_wire(catalog),
            tensors: NativeRtxTensors::load_in(
                library, catalog, &Self::names(layer)?, budget, staging, arena,
            )?,
        })
    }

    /// The buffers a decode step reads (L2 prefetch): gate weight and biases.
    pub fn decode_reads(&self) -> Vec<CuteafdDeviceBuffer> {
        Self::names(self.layer).into_iter().flatten().filter_map(|name| self.tensors.get(&name).ok()).collect()
    }
    pub fn wave(&self, capacity: u32, budget: usize) -> Result<BackboneRouterWave<'_, 'a>> {
        ensure!(
            BackboneRouterWave::device_bytes(capacity)? <= budget,
            "backbone router wave exceeds budget"
        );
        self.on_storage_inner(BackboneRouterStorage::new(self.library, capacity, capacity)?, Step::Decode)
    }
    pub fn on_storage(&self, storage: Rc<BackboneRouterStorage<'a>>) -> Result<BackboneRouterWave<'_, 'a>> {
        self.on_storage_inner(storage, Step::Prefill)
    }
    fn on_storage_inner(&self, storage: Rc<BackboneRouterStorage<'a>>, step: Step) -> Result<BackboneRouterWave<'_, 'a>> {
        ensure!(std::ptr::eq(storage.stream.library, self.library)
            && storage.buffers[0].device_id == self.library.cuda_get_device()?, "router storage device/library differs");
        let capacity = storage.unit;
        let request_plane = build_router_request_plane(&storage, self.nvfp4, step)?;
        Ok(BackboneRouterWave {
            #[cfg(test)]
            private_stream: if PRIVATE_ALIAS.with(|flag| flag.get()) {
                Some(LoadStream { library: self.library, raw: self.library.cuda_stream_create()? })
            } else { None },
            storage,
            request_plane,
            expert_usage: None,
            window: RowWindow::NONE,
            kernel: self.library.v41_router()?,
            input_quantizer: self.library.v41_expert_input_quantizer()?,
            // Explicit route diagnostics and the non-deferred mask upload only;
            // ordinary router execution never downloads route ids.
            request_staging: HostAllocation::new(self.library, capacity as usize * 24, Tag::staging("v41/backbone-router"))?,
            mask_staging: HostAllocation::new(self.library, capacity as usize, Tag::staging("v41/backbone-router"))?,
            route_ring: Some(HostAllocation::new(self.library, 40 * capacity as usize * 24, Tag::staging("v41/backbone-router"))?),
            ring_capture: false,
            ring_pending: Vec::with_capacity(40),
            weights: self,
            tokens: Vec::new(),
            layer: self.layer,
            capacity,
            graphs: LayerGraphs::new(self.library, super::graph_policy::max_decode_rows(), "deepseek_v41"),
            other_graphs: LayerGraphs::new(self.library, super::graph_policy::max_decode_rows(), "deepseek_v41"),
            full_request: true,
            ready: None,
            origin: None,
            wait: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(self.library)),
        })
    }
}
pub struct RouterOutput<'a> {
    pub layer: usize,
    pub rows: u32,
    pub input: CuteafdDeviceBuffer,
    pub expert_input: CuteafdDeviceBuffer,
    request_plane: Option<crate::shared::spark_waves::RequestPlane>,
    request_nvfp4: bool,
    pub mask: CuteafdDeviceBuffer,
    pub scores: CuteafdDeviceBuffer,
    pub ids: CuteafdDeviceBuffer,
    pub routing: CuteafdDeviceBuffer,
    pub tokens: &'a [u64],
    request_staging: cuteafd_ffi::CuteafdHostBuffer,
    full_request: bool,
    origin: Option<QueryBinding>,
    /// The router's stream, on which these outputs complete (a remote layer's
    /// wave stages from it).
    pub stream: *mut std::ffi::c_void,
    _owner: PhantomData<&'a ()>,
}
impl RouterOutput<'_> {
    /// # Safety
    /// The router output and its producer stream stay live and unchanged through
    /// this copy; this diagnostic may block until queued router work completes.
    pub unsafe fn capture_route_ids(&self, library: &NativeLibrary, output: &mut Vec<[u32; 6]>) -> Result<()> {
        ensure!(self.rows > 0 && self.rows <= 4096 && self.ids.bytes == self.rows as usize * 24,
            "invalid route capture extent");
        output.resize(self.rows as usize, [0; 6]);
        // Arrays have contiguous u32 layout; every bit pattern is valid. The
        // vector is exclusively borrowed and fully initialized before copying.
        let bytes = unsafe { std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u8>(), self.ids.bytes) };
        ensure!(bytes.len() <= self.request_staging.bytes, "route capture staging extent differs");
        // Keep this diagnostic outside the graph, ordered after the producer.
        // SAFETY: the owner retains ids and pinned staging through the drain,
        // including a failed enqueue, before either buffer is read or reused.
        let copied = unsafe { library.copy_d2h_host_buffer_async(
            self.request_staging, self.ids, bytes.len(), self.stream) };
        let drained = unsafe { library.cuda_stream_synchronize(self.stream) };
        copied.and(drained)?;
        // SAFETY: the producer and diagnostic copy have completed into this staging.
        unsafe { std::ptr::copy_nonoverlapping(self.request_staging.ptr.cast::<u8>(), bytes.as_mut_ptr(), bytes.len()); }
        Ok(())
    }
    pub fn binding(&self) -> Result<QueryBinding> {
        self.origin
            .context("backbone router output has no block origin")
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;
    use cuteafd_loader_placement::read_official_v41_catalog;

    #[test]
    fn expert_request_wire_format_tracks_nvfp4_checkpoint() {
        use cuteafd_transport::ExpertV2Dtype;
        assert_eq!(request_hidden_format(false), (ExpertV2Dtype::Fp8E4m3Ue8m0K32, 5280));
        assert_eq!(request_hidden_format(true), (ExpertV2Dtype::Bf16, 10240));
        for nvfp4 in [false, true] {
            for rows in [1usize, 16, 80, 4096] {
                let (_, width) = request_hidden_format(nvfp4);
                let hidden = rows * width;
                let ids = rows * 24;
                let arena = vec![0xa5u8; rows * (width + 48)];
                let (h, routes) = arena.split_at(hidden);
                let (i, w) = routes.split_at(ids);
                assert_eq!((h.len(), i.len(), w.len()), (rows * width, rows * 24, rows * 24));
            }
        }
    }

    #[test]
    fn exl3_catalog_keeps_fp8_k32_router_wire_and_input_quantizer() -> Result<()> {
        use cuteafd_core::{DType, ExpertActivation};
        use cuteafd_loader_io::formats::exl3_storage::trellis_width;
        use cuteafd_loader_io::{RoutedExpertShape, SafetensorsTensorMetadata};
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::deepseek_v4_exl3_catalog_input;
        use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
        use cuteafd_loader_placement::plan::Checkpoint;
        use cuteafd_transport::ExpertV2Dtype;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir()?;
        let config = serde_json::json!({
            "num_hidden_layers": 1,
            "quantization_config": {
                "quant_method": "exl3",
                "bits": 2,
                "codebook": "mul1",
            },
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config)?)?;

        let shape = RoutedExpertShape {
            layers: 1,
            first_layer: 0,
            experts: 1,
            topk: 1,
            hidden: 256,
            intermediate: 384,
            draft_stages: 0,
            draft_experts: 0,
            activation: ExpertActivation::SiluUnclamped,
        };
        let header = |name: &str, dtype: DType, dims: Vec<usize>, elem_bytes: u64| SafetensorsTensorMetadata {
            byte_length: elem_bytes * dims.iter().product::<usize>() as u64,
            name: name.to_owned(),
            dtype,
            shape: dims,
            byte_offset: 0,
        };
        let mut metas = vec![
            header("layers.0.attn.wq_a.trellis", DType::I16, vec![5120 / 16, 1280 / 16, trellis_width(5)], 2),
            header("layers.0.attn.wq_a.suh", DType::F16, vec![5120], 2),
            header("layers.0.attn.wq_a.svh", DType::F16, vec![1280], 2),
            header("layers.0.attn.wq_a.mul1", DType::I32, vec![1], 4),
        ];
        for (proj, input, output) in [("gate_proj", 256usize, 384usize), ("up_proj", 256, 384), ("down_proj", 384, 256)] {
            let stem = format!("model.layers.0.mlp.experts.0.{proj}");
            metas.push(header(&format!("{stem}.trellis"), DType::I16, vec![input / 16, output / 16, trellis_width(2)], 2));
            metas.push(header(&format!("{stem}.suh"), DType::F16, vec![input], 2));
            metas.push(header(&format!("{stem}.svh"), DType::F16, vec![output], 2));
            metas.push(header(&format!("{stem}.mul1"), DType::I32, vec![1], 4));
        }
        let mut weight_map = BTreeMap::new();
        let mut tensors = Vec::with_capacity(metas.len());
        for meta in metas {
            weight_map.insert(meta.name.clone(), "model-00001-of-00001.safetensors".to_owned());
            tensors.push(CheckpointTensor { shard: "model-00001-of-00001.safetensors".to_owned(), meta });
        }
        let checkpoint = Checkpoint {
            view: None,
            snapshot: dir.path().to_path_buf(),
            config,
            quantize_config: None,
            weight_map: weight_map.clone(),
            tensors,
            missing_shards: Vec::new(),
            shard_bytes: 0,
        };
        let catalog = deepseek_v4_exl3_catalog_input(dir.path(), &weight_map, shape, &[2], Some(&checkpoint))?;
        assert!(catalog.exl3().is_some());
        assert!(super::super::v41_trellis_core::has_exl3_core(&catalog));
        assert!(catalog.nvfp4().is_none());
        let uses_bf16 = router_uses_bf16_wire(&catalog);
        assert!(!uses_bf16, "EXL3 must keep nvfp4=false so router runs the FP8 K32 input quantizer");
        assert_eq!(request_hidden_format(uses_bf16), (ExpertV2Dtype::Fp8E4m3Ue8m0K32, 5280));
        Ok(())
    }
    fn bytes(library: &NativeLibrary, buffer: CuteafdDeviceBuffer) -> Result<Vec<u8>> {
        let mut result = vec![0; buffer.bytes];
        library.copy_d2h_quiescent(&mut result, buffer)?;
        Ok(result)
    }
    #[test]
    fn local_router_graphs_preserve_ids_without_remote_payload() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_ROUTER_REUSE_LIBRARY") else {
            eprintln!("skip local router GPU test: CUTEAFD_ROUTER_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_ROUTER_REUSE_MODEL").context("CUTEAFD_ROUTER_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog = read_official_v41_catalog(std::path::Path::new(&model))?;
        let weights = (0..2).map(|layer| BackboneRouterWeights::load(&library, &catalog, layer, 1 << 30, 16 << 20))
            .collect::<Result<Vec<_>>>()?;
        for rows in [1, 16, 80, 256] {
            let mut lane = weights[0].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
            lane.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            let mut handles = std::collections::HashMap::new();
            for (cycle, local) in [false, true, false, true].into_iter().enumerate() {
                for layer in 0..2 {
                    lane.rebind(&weights[layer])?;
                    lane.set_local_mode(local)?;
                    let hidden: Vec<u8> = (0..rows as usize * 5120).flat_map(|i| {
                        let x = ((i + cycle * 3 + layer) % 17) as f32 / 32.;
                        ((x.to_bits() >> 16) as u16).to_ne_bytes()
                    }).collect();
                    let mask: Vec<u8> = (0..rows).map(|i| (i % 2) as u8).collect();
                    let [input, modality] = lane.inputs();
                    library.copy_h2d(input, &hidden)?;
                    library.copy_h2d(modality, &mask)?;
                    let mut fresh = weights[layer].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
                    let [fresh_input, fresh_mask] = fresh.inputs();
                    library.copy_h2d(fresh_input, &hidden)?;
                    library.copy_h2d(fresh_mask, &mask)?;
                    // Neither eager execution nor replay may download routes.
                    unsafe { std::ptr::write_bytes(lane.request_staging.buffer.ptr, 0xa5, lane.request_staging.buffer.bytes); }
                    let actual = unsafe { lane.execute_captured(rows)? };
                    let reference = unsafe { fresh.execute(rows)? };
                    let staging = unsafe { std::slice::from_raw_parts(actual.request_staging.ptr.cast::<u8>(), actual.request_staging.bytes) };
                    assert!(staging.iter().all(|&b| b == 0xa5));
                    for (a,b) in [(actual.ids,reference.ids),(actual.routing,reference.routing),
                                  (actual.expert_input,reference.expert_input)] {
                        assert_eq!(bytes(&library,a)?,bytes(&library,b)?);
                    }
                    let mut ids = vec![[u32::MAX;6]; rows as usize + 5];
                    unsafe { actual.capture_route_ids(&library, &mut ids)?; }
                    assert_eq!(ids.len(),rows as usize);
                    let captured: Vec<u8> = ids.iter().flatten().flat_map(|v| v.to_ne_bytes()).collect();
                    assert_eq!(captured,bytes(&library,reference.ids)?);
                    assert_eq!(unsafe { actual.download_request(&library) }.is_err(),local);
                    // Two-node router/quantizer graphs may remain eager under
                    // the shared tiny-graph policy; retained handles stay stable.
                    let handle = lane.graphs.get(layer,&weights[layer]).map(|entry| entry.0);
                    if let Some(previous) = handles.insert((local,layer),handle) { assert_eq!(previous,handle); }
                    if let (Some(handle), Some(Some(other))) = (handle, handles.get(&(!local,layer))) {
                        assert_ne!(*other,handle);
                    }
                }
            }
        }
        eprintln!("PASS 32 local/remote router graph transitions with exact IDs, routes and FP8 input");
        Ok(())
    }

    /// Bucketed decode graphs: one graph per rung serves every live count up to
    /// it, bit-identical to an exact-row eager run on the live rows, and no
    /// exact-row graph is captured for a non-rung count.
    #[test]
    fn bucketed_router_graphs_match_exact_rows_bitwise() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_ROUTER_REUSE_LIBRARY") else {
            eprintln!("skip bucketed router GPU test: CUTEAFD_ROUTER_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_ROUTER_REUSE_MODEL").context("CUTEAFD_ROUTER_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog = read_official_v41_catalog(std::path::Path::new(&model))?;
        let weights = BackboneRouterWeights::load(&library, &catalog, 3, 1 << 30, 16 << 20)?;
        let capacity = super::super::graph_policy::max_decode_rows();
        let _buckets = super::super::graph_policy::buckets_for_test(true);
        let mut lane = weights.wave(capacity, BackboneRouterWave::device_bytes(capacity)?)?;
        lane.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
            crate::shared::decode_graph::device::Site { name,
                cycle: crate::shared::decode_graph::device::Cycle::Other,
                preference: crate::shared::decode_graph::device::Preference::Capture,
                bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                spans_devices: spans }))?;
        let (mut compared, mut replayed) = (0, 0);
        // Twice through: the first pass captures each rung, the second replays.
        for pass in 0..2 {
            for rows in [1u32, 2, 3, 4, 5, 13, 16, 17, 31, 33, 47, 49, 63, capacity] {
                let bucket = super::super::graph_policy::graph_rows(rows, capacity);
                let hidden: Vec<u8> = (0..rows as usize * 5120).flat_map(|i| {
                    let x = ((i * 7 + rows as usize + pass) % 29) as f32 / 64. - 0.2;
                    ((x.to_bits() >> 16) as u16).to_ne_bytes()
                }).collect();
                let mask: Vec<u8> = (0..rows).map(|i| (i % 3 == 0) as u8).collect();
                // Poison the padded rows: they must not reach any live output.
                let [input, modality] = lane.inputs();
                library.copy_h2d(input, &vec![0x7fu8; capacity as usize * 10240])?;
                library.copy_h2d(input, &hidden)?;
                library.copy_h2d(modality, &mask)?;
                let mut fresh = weights.wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
                let [fresh_input, fresh_mask] = fresh.inputs();
                library.copy_h2d(fresh_input, &hidden)?;
                library.copy_h2d(fresh_mask, &mask)?;
                let actual = unsafe { lane.execute_captured(rows)? };
                assert_eq!(actual.ids.bytes, rows as usize * 24);
                let reference = unsafe { fresh.execute(rows)? };
                for (a, b) in [(actual.ids, reference.ids), (actual.routing, reference.routing),
                               (actual.expert_input, reference.expert_input)] {
                    assert_eq!(bytes(&library, a)?, bytes(&library, b)?, "rows={rows} bucket={bucket} pass={pass}");
                }
                compared += 1;
                if pass == 1 && lane.graphs.get_shape(3, &weights, bucket).is_some() { replayed += 1; }
                if bucket != rows {
                    assert!(lane.graphs.get_shape(3, &weights, rows).is_none(), "exact graph for {rows}");
                }
            }
        }
        assert!(replayed > 0, "no bucketed router graph was retained (tiny-graph policy kept every rung eager)");
        eprintln!("PASS {compared} router runs ({replayed} bucketed replays) bit-identical to exact-row eager output");
        Ok(())
    }

    #[test]
    fn real_router_rebinding_matches_fresh_owners() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_ROUTER_REUSE_LIBRARY") else {
            eprintln!("skip router reuse GPU test: CUTEAFD_ROUTER_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_ROUTER_REUSE_MODEL")
            .context("CUTEAFD_ROUTER_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog =
            read_official_v41_catalog(std::path::Path::new(&model))?;
        let weights = (0..40)
            .map(|layer| {
                BackboneRouterWeights::load(&library, &catalog, layer, 3_935_232, 1024 * 1024)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut comparisons = 0;
        for rows in [1u32, 6, 16, 80, 81, 4096] {
            let layers: Vec<usize> = if rows > 80 {
                vec![0, 20, 39]
            } else {
                (0..40).collect()
            };
            let mut lane = weights[0].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
            lane.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            let pointers = lane.inputs().map(|b| b.ptr);
            let mut handles = std::collections::HashMap::new();
            for cycle in 0..2usize {
                for &layer in &layers {
                    lane.rebind(&weights[layer])?;
                    assert!(lane.output().is_err());
                    assert_eq!(lane.inputs().map(|b| b.ptr), pointers);
                    let hidden: Vec<u8> = (0..rows as usize * 5120)
                        .flat_map(|i| {
                            let value =
                                (((i * 7 + cycle * 19 + layer * 3) % 31) as i32 - 15) as f32 / 128.;
                            ((value.to_bits() >> 16) as u16).to_ne_bytes()
                        })
                        .collect();
                    let mask: Vec<u8> = (0..rows as usize)
                        .map(|i| ((i + cycle + layer) % 2) as u8)
                        .collect();
                    let [input, modality] = lane.inputs();
                    library.copy_h2d(input, &hidden)?;
                    library.copy_h2d(modality, &mask)?;
                    let mut fresh =
                        weights[layer].wave(rows, BackboneRouterWave::device_bytes(rows)?)?;
                    let [fresh_input, fresh_mask] = fresh.inputs();
                    library.copy_d2d(fresh_input, input, input.bytes)?;
                    library.copy_d2d(fresh_mask, modality, modality.bytes)?;
                    // Poison both GPU inputs and the shared host arena before
                    // staging from an independent completed device input.
                    library.copy_h2d(input, &vec![0xff; input.bytes])?;
                    library.copy_h2d(modality, &vec![0xff; modality.bytes])?;
                    unsafe {
                        std::ptr::write_bytes(
                            lane.request_staging.buffer.ptr,
                            0xa5,
                            lane.request_staging.buffer.bytes,
                        );
                        lane.stage_inputs(fresh_input, &mask)?;
                    }
                    let actual = unsafe { lane.execute_captured(rows)? };
                    let reference = unsafe { fresh.execute(rows)? };
                    assert_eq!(actual.layer, layer);
                    for (a, b) in [
                        (actual.scores, reference.scores),
                        (actual.ids, reference.ids),
                        (actual.routing, reference.routing),
                        (actual.expert_input, reference.expert_input),
                    ] {
                        assert_eq!(bytes(&library, a)?, bytes(&library, b)?);
                    }
                    let (hidden, ids, routing) = unsafe { actual.download_request(&library)? };
                    assert_eq!(hidden, bytes(&library,
                        if reference.request_nvfp4 { reference.input } else { reference.expert_input })?);
                    assert_eq!(ids, bytes(&library, reference.ids)?);
                    assert_eq!(routing, bytes(&library, reference.routing)?);
                    for buffer in [actual.scores, actual.routing] {
                        assert!(bytes(&library, buffer)?
                            .chunks_exact(4)
                            .all(|b| f32::from_ne_bytes(b.try_into().unwrap()).is_finite()));
                    }
                    let handle = lane.graphs.get(layer, &weights[layer]).map(|entry| entry.0);
                    if cycle == 0 {
                        handles.insert(layer, handle);
                    } else {
                        assert_eq!(handles[&layer], handle);
                    }
                    comparisons += 1;
                }
                eprintln!("PASS real router rows={rows} cycle={cycle} layers={} scores/ids/routing/encoded-input exact; stable inputs and cached handles",layers.len());
            }
            assert!(unsafe { lane.execute_captured(0) }.is_err());
            assert!(lane.output().is_err());
            lane.rebind(&weights[0])?;
            unsafe {
                lane.execute_captured(rows)?;
            }
            lane.clear_graph()?;
            assert!(lane.output().is_err());
        }
        assert_eq!(comparisons, 332);
        eprintln!("PASS 332 real-weight router comparisons and invalid-row recovery");
        Ok(())
    }
}
pub struct BackboneRouterWave<'w, 'a> {
    expert_usage: Option<Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>,
    storage: Rc<BackboneRouterStorage<'a>>,
    request_plane: Option<crate::shared::spark_waves::RequestPlane>,
    #[cfg(test)]
    private_stream: Option<LoadStream<'a>>,
    window: RowWindow,
    kernel: V41Router<'a>,
    input_quantizer: V41ExpertInputQuantizer<'a>,
    weights: &'w BackboneRouterWeights<'a>,
    request_staging: HostAllocation<'a>,
    /// The modality mask's own pinned source under device-ordered passes, where
    /// the host stages the next layer while this layer's route download into
    /// the request arena may still be queued.
    mask_staging: HostAllocation<'a>,
    /// Device-ordered passes: each local layer's route ids, downloaded into
    /// its own slot (`[40][capacity][6]` u32) and read after the pass drains.
    route_ring: Option<HostAllocation<'a>>,
    ring_capture: bool,
    ring_pending: Vec<(usize, u32)>,
    tokens: Vec<u64>,
    layer: usize,
    capacity: u32,
    graphs: LayerGraphs<'w, 'a, BackboneRouterWeights<'a>>,
    other_graphs: LayerGraphs<'w, 'a, BackboneRouterWeights<'a>>,
    full_request: bool,
    ready: Option<u32>,
    origin: Option<QueryBinding>,
    /// The per-layer host wait (`--host-wait`: block spins briefly, then sleeps).
    wait: std::cell::RefCell<crate::shared::memory::BlockingWait<'a>>,
}
impl<'w, 'a> BackboneRouterWave<'w, 'a> {
    pub fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn CacheAttached) -> Result<()>) -> Result<()> {
        let device = self.b(0).device_id;
        let (current, other) = if self.full_request {
            ("v41.router.remote", "v41.router.local")
        } else { ("v41.router.local", "v41.router.remote") };
        f(device, current, false, &mut self.graphs)?;
        f(device, other, false, &mut self.other_graphs)
    }

    pub fn rebind(&mut self, weights: &'w BackboneRouterWeights<'a>) -> Result<()> {
        self.invalidate();
        ensure!(
            std::ptr::eq(self.stream().library, weights.library),
            "router rebound library differs"
        );
        ensure!(self.weights.nvfp4 == weights.nvfp4,
            "router cannot rebind across expert wire formats");
        for name in BackboneRouterWeights::names(weights.layer)? {
            ensure!(
                weights.tensors.get(&name)?.device_id == self.b(0).device_id,
                "router rebound weight device differs"
            );
        }
        if !crate::shared::memory::chain::active() { self.stream().require_complete()?; }
        self.weights = weights;
        self.layer = weights.layer;
        Ok(())
    }
}
impl<'a> BackboneRouterWave<'_, 'a> {
    fn stream(&self) -> &LoadStream<'a> {
        #[cfg(test)]
        if let Some(stream) = &self.private_stream { return stream; }
        &self.storage.stream
    }
    /// Raw CUDA stream executing router launches (and GPU 0 `split_routes_by_bitset` on 2× RTX).
    pub fn stream_raw(&self) -> *mut std::ffi::c_void {
        self.stream().raw
    }

    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        crate::shared::memory::row_window::require_rest(!self.ring_pending.is_empty(), "router", "its route ring is undrained")?;
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows as usize
                && range.len() <= self.capacity as usize, "router window outside storage/unit");
        }
        self.invalidate();
        self.window = window;
        Ok(())
    }

    /// Device-ordered passes keep captured local routes in the ring.
    pub fn set_ring_capture(&mut self, enabled: bool) {
        self.ring_capture = enabled && self.route_ring.is_some();
        self.ring_pending.clear();
    }
    /// Whether this wave captures this layer's routes into its ring (no host
    /// read now): every remote layer, and local layers of device-ordered passes.
    /// Whether this layer's routes are read on the device only, so the router
    /// need not complete on the host: remote layers (unless route-policy
    /// tracing reads them from the staging) and, in device-ordered passes,
    /// local layers. Requires an active chain (later stages join its head).
    fn device_read(&self) -> bool {
        let trace = tracing::enabled!(target: "cuteafd::route_policy", tracing::Level::DEBUG);
        crate::shared::memory::chain::active() && if self.full_request { self.ring_capture || !trace }
            else { crate::shared::memory::chain::deferred() }
    }
    pub fn ring_capture(&self) -> bool {
        self.ring_capture && (self.full_request || crate::shared::memory::chain::deferred())
    }
    /// After a failed or cancelled pass: its ring copies complete (the pinned
    /// ring is reused) and its captures are dropped, so the router can move
    /// to another window; a failed pass's routes describe nothing.
    pub fn discard_ring(&mut self) -> Result<()> {
        if self.ring_pending.is_empty() { return Ok(()); }
        self.synchronize()?;
        self.ring_pending.clear();
        Ok(())
    }
    /// After the pass drained: every ring-captured layer's routes into `output[layer]`.
    pub fn drain_ring(&mut self, output: &mut [Vec<[u32; 6]>]) -> Result<Vec<usize>> {
        self.synchronize()?;
        let ring = match &self.route_ring { Some(ring) => ring.bytes(), None => return Ok(Vec::new()) };
        let mut layers = Vec::with_capacity(self.ring_pending.len());
        for (layer, rows) in self.ring_pending.drain(..) {
            let slot = &ring[layer * self.capacity as usize * 24..][..rows as usize * 24];
            let rows_out = output.get_mut(layer).context("ring layer outside the capture")?;
            rows_out.clear();
            rows_out.extend(slot.chunks_exact(24).map(|row| std::array::from_fn(|i|
                u32::from_ne_bytes(row[4 * i..4 * i + 4].try_into().unwrap()))));
            layers.push(layer);
        }
        Ok(layers)
    }
    pub fn set_local_mode(&mut self, local: bool) -> Result<()> {
        if self.full_request == !local { return Ok(()); }
        if !crate::shared::memory::chain::active() { self.stream().require_complete()?; }
        self.invalidate();
        std::mem::swap(&mut self.graphs, &mut self.other_graphs);
        self.full_request = !local;
        Ok(())
    }
    pub fn device_bytes(capacity: u32) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid backbone router capacity"
        );
        BackboneRouterStorage::storage_bytes(capacity, capacity)
    }
    pub fn install_expert_usage(&mut self, usage: Option<Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>) {
        self.expert_usage = usage;
    }
    unsafe fn record_routes(&self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<()> {
        let (Some(usage), Some(phase)) = (&self.expert_usage, phase) else { return Ok(()); };
        let ids = self.b(3);
        // SAFETY: the wave owns the real router rows until this stream drains.
        unsafe { record_v41_routes(Some(usage), ids.device_id, self.layer, ids.ptr,
            rows as usize, phase, self.stream().raw) }
    }
    fn b(&self, i: usize) -> CuteafdDeviceBuffer {
        {
            #[cfg(test)]
            if self.private_stream.is_some() { return self.storage.buffers[i]; }
            self.window.apply(self.storage.buffers[i], ROW_BYTES[i])
        }
    }
    pub fn inputs(&self) -> [CuteafdDeviceBuffer; 2] {
        [self.b(0), self.b(1)]
    }
    fn synchronize(&self) -> Result<()> {
        // SAFETY: the router's live stream, on the current device.
        unsafe { self.wait.borrow_mut().wait(self.stream().raw) }
    }
    fn invalidate(&mut self) {
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
    }
    fn validate(&mut self, rows: u32) -> Result<()> {
        self.invalidate();
        ensure!(
            rows > 0 && rows <= self.capacity && self.window.admits(rows as usize),
            "backbone router rows exceed capacity"
        );
        Ok(())
    }
    unsafe fn enqueue(&mut self, rows: u32) -> Result<()> {
        let names = BackboneRouterWeights::names(self.layer)?;
        unsafe {
            self.kernel.launch(
                self.b(0),
                self.weights.tensors.get(&names[0])?,
                self.weights.tensors.get(&names[1])?,
                self.weights.tensors.get(&names[2])?,
                Some(self.b(1)),
                self.b(2),
                self.b(3),
                self.b(4),
                rows as usize,
                384,
                self.stream().raw,
            )?;
            // NVFP4 consumes BF16 directly; its FP8 buffer has no consumer.
            if !self.weights.nvfp4 {
                self.input_quantizer
                    .launch(self.b(0), self.b(5), rows, self.stream().raw)?;
            }
            // Experts and the shared exchange consume the device route planes.
            // Only explicit capture/tracing downloads ids, outside this graph.
            Ok(())
        }
    }
    /// # Safety
    /// Hidden input is finite and initialized; mask bytes are 0 or 1 in the same
    /// row order. Both inputs are exclusively owned until the call drains.
    pub unsafe fn execute(&mut self, rows: u32) -> Result<RouterOutput<'_>> {
        unsafe { self.execute_counted(rows, None) }
    }
    unsafe fn execute_counted(&mut self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<RouterOutput<'_>> {
        self.validate(rows)?;
        // The ring copy (if captured) completes with the host wait.
        let launched = unsafe { self.enqueue(rows) }.and_then(|()| unsafe { self.record_routes(rows, phase) })
            .and_then(|()| unsafe { self.ring_download(rows) });
        launched.and(self.synchronize())?;
        self.ready = Some(rows);
        self.output()
    }
    /// # Safety
    /// Same contract as execute. Warmup is drained before capture.
    pub unsafe fn capture(&mut self, rows: u32) -> Result<()> {
        self.invalidate();
        let key = self.graph_rows(rows);
        ensure!(
            self.graphs.get_shape(self.layer, self.weights, key).is_none(),
            "backbone router graph already captured"
        );
        unsafe {
            self.execute(rows)?;
        }
        unsafe { self.capture_ready(key) }
    }
    /// Graph key for `rows` live rows (its bucket when bucketed decode graphs
    /// are active). Padded rows route stale hidden rows into this wave's planes
    /// only: route counts, the ring download and expert dispatch all use the
    /// host live count, outside capture.
    fn graph_rows(&self, rows: u32) -> u32 {
        super::graph_policy::graph_rows(rows, self.capacity)
    }
    pub fn capture_startup(&mut self, rows: u32) -> Result<()> {
        self.validate(rows)?;
        self.stream().require_complete()?;
        // The caller selects this layer's actual placement mode. Warming the
        // opposite bank would pin an executable that live traffic never uses.
        let capacity = self.capacity;
        super::graph_policy::startup_capture(self, rows, capacity,
            |this, key| this.graphs.get_shape(this.layer, this.weights, key).is_some(),
            // SAFETY: capture records stable owned buffers and borrowed weights;
            // no kernel executes and no routes are published during startup.
            |this, key| unsafe { this.capture_ready(key) })
    }
    // Warmup has completed. Capture never yields with the stream in capture mode.
    unsafe fn capture_ready(&mut self, rows: u32) -> Result<()> {
        let Some(mut ticket) = self.graphs.cache_ticket(&(self.layer, rows), super::graph_policy::pinned_shape(self.b(0).device_id, rows), None) else {
            super::graph_policy::note_miss(format!("backbone_router rows={rows} layer={}", self.layer), self.graphs.miss_site(), || "graph cache selected eager".into());
            return Ok(());
        };
        self.invalidate();
        let (library, stream) = (self.stream().library, self.stream().raw);
        // SAFETY: recording queues this wave's own work on its stream and runs nothing.
        let captured = unsafe { crate::shared::decode_graph::capture(library, stream, &mut ticket,
            || self.enqueue(rows)) }?;
        let Some((graph, nodes, width, spans, _)) = captured else { return Ok(()) };
        if let Err(error) = unsafe {
            self.graphs.cache_insert(self.layer, self.weights, rows, graph, ticket, nodes as u64, width, spans)
        } {
            // SAFETY: insertion failed before taking this executable, which never launched.
            unsafe { library.cuda_graph_exec_destroy(graph)?; }
            return Err(error);
        }
        Ok(())
    }
    /// # Safety
    /// Same contract as execute; graph live row count must match.
    pub unsafe fn replay(&mut self, rows: u32) -> Result<RouterOutput<'_>> {
        unsafe { self.replay_counted(rows, None) }
    }
    unsafe fn replay_counted(&mut self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<RouterOutput<'_>> {
        self.validate(rows)?;
        let key = self.graph_rows(rows);
        let Some((graph, count)) = self.graphs.cached_launch(self.layer, self.weights, key) else {
            return unsafe { self.execute_counted(rows, phase) };
        };
        ensure!(count == key, "backbone router captured rows differ");
        let launched = unsafe {
            crate::shared::decode_graph::launch(&self.stream().library, graph, self.stream().raw, self.graphs.launch_tally())
        };
        // Device-read routes ([`Self::device_read`]): later stages join the
        // chain; the remote layer's collect is its host wait.
        let device_read = self.device_read();
        launched.and_then(|()| unsafe { self.record_routes(rows, phase) })
            .and_then(|()| unsafe { self.ring_download(rows) })
            .and_then(|()| if device_read { unsafe { crate::shared::memory::chain::finish(self.stream().library, self.stream().raw) } }
                else { self.synchronize() })
            .or_else(|error| self.synchronize().and(Err(error)))?;
        self.ready = Some(rows);
        self.output()
    }
    /// Captured routes of ring layers (remote layers, whose routes go to the
    /// Spark exchange from the device, and local layers of a device-ordered
    /// pass) download to this layer's ring slot, read once the pass drained,
    /// on every path including a cold shape.
    ///
    /// # Safety
    /// The router's outputs for `rows` rows are queued on its stream.
    unsafe fn ring_download(&mut self, rows: u32) -> Result<()> {
        if !self.ring_capture() { return Ok(()); }
        let ring = self.route_ring.as_ref().context("route ring absent")?.buffer;
        let slot = self.layer * self.capacity as usize * 24;
        let target = cuteafd_ffi::CuteafdHostBuffer {
            // SAFETY: the slot lies inside the [40][capacity][6] u32 ring.
            ptr: unsafe { ring.ptr.cast::<u8>().add(slot) }.cast(), bytes: rows as usize * 24, ..ring };
        // SAFETY: the ring is pinned and owned by this wave; read only after the pass drains.
        unsafe { self.stream().library.copy_d2h_host_buffer_async(target, self.b(3), rows as usize * 24,
            self.stream().raw)?; }
        // A cold shape runs eagerly, then replays: one entry per layer.
        self.ring_pending.retain(|&(layer, _)| layer != self.layer);
        self.ring_pending.push((self.layer, rows));
        Ok(())
    }
    /// Stage completed input on the router stream. The mask uses the beginning
    /// of the pinned request arena; explicit route diagnostics reuse it only
    /// after the producer stream consumes the mask upload.
    /// The caller must drain even if subsequent graph preparation fails.
    unsafe fn stage_inputs(&mut self, input: CuteafdDeviceBuffer, mask: &[u8]) -> Result<()> {
        ensure!(
            !mask.is_empty()
                && mask.len() <= self.capacity as usize
                && input.bytes == mask.len() * 10240
                && input.device_id == self.b(0).device_id
                && mask.iter().all(|&v| v <= 1)
                && mask.len() <= self.request_staging.buffer.bytes,
            "invalid router staged input"
        );
        // Deferred passes stage every layer's (identical) mask in its own
        // buffer: rewriting the same bytes cannot race the queued H2D.
        let source = if crate::shared::memory::chain::deferred() {
            self.mask_staging.buffer
        } else {
            self.request_staging.buffer
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                mask.as_ptr(),
                source.ptr.cast::<u8>(),
                mask.len(),
            );
        }
        let staged = (|| unsafe {
            crate::shared::memory::chain::join(self.stream().library, self.stream().raw)?;
            self.stream()
                .library
                .copy_d2d_async(self.b(0), input, input.bytes, self.stream().raw)?;
            self.stream().library.copy_host_buffer_h2d_async(
                self.b(1),
                source,
                mask.len(),
                self.stream().raw,
            )
        })();
        if staged.is_err() {
            return staged.and(self.synchronize());
        }
        Ok(())
    }
    /// # Safety
    /// The completed block input stays immutable through the copy. This wave has
    /// exclusive storage; image mask matches those tokens (0=text, 1=image).
    pub unsafe fn execute_ffn(
        &mut self,
        input: &FfnInput<'_>,
        image_mask: &[u8],
        phase: cuteafd_ffi::expert_usage::UsagePhase,
    ) -> Result<RouterOutput<'_>> {
        self.invalidate();
        ensure!(
            input.layer == self.layer
                && input.binding().layer() == self.layer
                && !input.tokens.is_empty()
                && input.tokens.len() <= self.capacity as usize
                && input.values.bytes == input.tokens.len() * 10240
                && input.values.device_id == self.b(0).device_id
                && image_mask.len() == input.tokens.len()
                && image_mask.iter().all(|&v| v <= 1),
            "backbone router block input differs"
        );
        let rows = input.tokens.len() as u32;
        let executed = (|| unsafe {
            self.stage_inputs(input.values, image_mask)?;
            self.execute_selected(rows, Some(phase)).map(|_| ())
        })();
        if executed.is_err() {
            // A staged copy may precede a graph preparation failure. Always
            // drain before permitting the input or pinned arena to be reused.
            return executed.and(self.synchronize()).and_then(|_| self.output());
        }
        self.origin = Some(input.binding());
        self.tokens.extend_from_slice(input.tokens);
        self.output()
    }
    /// # Safety
    /// Same initialized finite hidden and binary-mask contract as execute.
    pub unsafe fn execute_captured(&mut self, rows: u32) -> Result<RouterOutput<'_>> {
        unsafe { self.execute_selected(rows, None) }
    }
    unsafe fn execute_selected(&mut self, rows: u32, phase: Option<cuteafd_ffi::expert_usage::UsagePhase>) -> Result<RouterOutput<'_>> {
        self.invalidate();
        if self.window.is_windowed() || !super::graph_policy::captures_shape(rows) {
            return unsafe { self.execute_counted(rows, phase) };
        }
        if self
            .graphs
            .get_shape(self.layer, self.weights, self.graph_rows(rows))
            .is_none()
        {
            unsafe {
                self.capture(rows)?;
            }
        }
        unsafe { self.replay_counted(rows, phase) }
    }
    /// # Safety
    /// Same input contract as execute_ffn; the future retains this wave and input
    /// until completion. Cancellation drains before their storage can be reused.
    pub async unsafe fn execute_ffn_cooperative(&mut self, input: &FfnInput<'_>, image_mask: &[u8], phase: cuteafd_ffi::expert_usage::UsagePhase) -> Result<RouterOutput<'_>> {
        self.invalidate();
        ensure!(
            input.layer == self.layer
                && input.binding().layer() == self.layer
                && !input.tokens.is_empty()
                && input.tokens.len() <= self.capacity as usize
                && input.values.bytes == input.tokens.len() * 10240
                && input.values.device_id == self.b(0).device_id
                && image_mask.len() == input.tokens.len()
                && image_mask.iter().all(|&v| v <= 1),
            "backbone router block input differs"
        );
        let rows = input.tokens.len() as u32;
        let key = self.graph_rows(rows);
        let cold = self.graphs.get_shape(self.layer, self.weights, key).is_none();
        let launched = (|| unsafe {
            self.stage_inputs(input.values, image_mask)?;
            let graph = if self.window.is_windowed() { None } else { self.graphs.cached_launch(self.layer, self.weights, key).map(|(raw, _)| raw) };
            let library = self.stream().library; let stream = self.stream().raw;
            if crate::shared::decode_graph::census::dispatch(library, stream, c"layer_row", rows as usize,
                graph, || self.enqueue(rows))? { self.graphs.record_launch(); }
            self.record_routes(rows, Some(phase))
        })();
        if let Err(error) = launched { self.synchronize()?; return Err(error); }
        unsafe { self.ring_download(rows)?; }
        // Every expert that reads the routes on the device lets later stages
        // join the chain instead of the host waiting here: local layers of a
        // device-ordered pass, and every remote layer (the shared exchange
        // stages its request from the device). A host-ordered pass (1 RTX)
        // then host-waits once per remote layer at its collect, after the
        // request, shared FFN and prefetch are queued; that wait, behind this
        // router in the chain, is what its owners' per-layer rebinds rely on
        // (`LoadStream::require_complete`). Local layers of a host-ordered
        // pass keep this wait (their experts complete on the host). A cold
        // shape always completes here: its eager run precedes the capture.
        // Route-policy tracing reads routes from the pinned staging on the
        // host, so it keeps the wait too.
        let device_read = self.device_read();
        // A shape that is never captured (a prompt's tail unit) has no capture
        // to follow its eager run, so it chains like a replay instead of
        // stalling the issuing thread on every layer.
        let captures = !self.window.is_windowed() && super::graph_policy::captures_shape(rows)
            && !crate::shared::decode_graph::census::eager("layer_row");
        // SAFETY: this wave retains all queued input and output storage.
        unsafe { crate::shared::memory::chain::finish_or_wait(self.stream(),
            (!cold || !captures) && device_read).await?; }

        if cold && !self.window.is_windowed() && super::graph_policy::captures_shape(rows)
            && !crate::shared::decode_graph::census::eager("layer_row") {
            // The eager execution above already completed these inputs. Capture
            // records future launches without executing them; publish that result
            // instead of running the same work again on every cache miss.
            unsafe { self.capture_ready(key)?; }
        }
        self.ready = Some(rows);
        self.origin = Some(input.binding());
        self.tokens.extend_from_slice(input.tokens);
        self.output()
    }
    pub fn output(&self) -> Result<RouterOutput<'_>> {
        let rows = self.ready.context("backbone router output unpublished")?;
        let b = |i: usize, n: usize| {
            let mut b = self.b(i);
            b.bytes = rows as usize * n;
            b
        };
        let input = b(0, 10240);
        let expert_input = b(5, 5280);
        let active = if self.weights.nvfp4 { input } else { expert_input };
        let request_plane = self.request_plane.as_ref().map(|base| -> Result<_> {
            // Narrow to this slot's selected `RowWindow` first (so `active` cannot escape
            // the slot slice), then to the live `rows` prefix.
            let slot_plane = if let Some(range) = self.window.range() {
                let plane_idx = if self.weights.nvfp4 { 0 } else { 5 };
                let stride = if self.weights.nvfp4 { 10240 } else { 5280 };
                let mut slot_buf = self.b(plane_idx);
                slot_buf.bytes = range.len() * stride;
                // SAFETY: `self.window` is this slot's disjoint row range of `self.storage`.
                unsafe { base.view(slot_buf)? }
            } else {
                // SAFETY: unwindowed prefill owns the full storage slice.
                unsafe { base.view(base.slice())? }
            };
            // SAFETY: `active` is the live `rows` prefix inside this slot's slice.
            unsafe { slot_plane.view(active) }
        }).transpose()?;
        Ok(RouterOutput {
            layer: self.layer,
            rows,
            input,
            expert_input,
            request_plane,
            request_nvfp4: self.weights.nvfp4,
            mask: b(1, 1),
            scores: b(2, 1536),
            ids: b(3, 24),
            routing: b(4, 24),
            tokens: &self.tokens,
            request_staging: self.request_staging.buffer,
            full_request: self.full_request,
            origin: self.origin,
            stream: self.stream().raw,
            _owner: PhantomData,
        })
    }
    /// Clear only this layer; other layers retain their captured shape.
    pub fn clear_graph(&mut self) -> Result<()> {
        self.invalidate();
        self.synchronize()?;
        unsafe {
            let current = self.graphs.remove(self.layer);
            let other = self.other_graphs.remove(self.layer);
            current.and(other)?;
        }
        Ok(())
    }
}
impl Drop for BackboneRouterWave<'_, '_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.synchronize(), "backbone router");
        let current = unsafe { self.graphs.clear() };
        let other = unsafe { self.other_graphs.clear() };
        if let Err(e) = current.and(other) {
            tracing::error!(%e,"draining backbone router");
        }
    }
}

/// The next native expert request id (one process-wide sequence, so every
/// remote request is distinct).
fn next_request_id() -> Result<u64> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .ok().context("native expert request IDs exhausted")
}

/// Scheduler metadata in exactly the block's token order.
pub struct ExpertRow {
    pub request_id: u64,
    pub position: u64,
    pub kind: cuteafd_transport::ExpertV2SourceKind,
}
impl RouterOutput<'_> {
    /// Whether the Spark request carries BF16 rows (NVFP4 experts) instead of FP8 wire rows.
    pub fn request_nvfp4(&self) -> bool {
        self.request_nvfp4
    }
    pub fn validate_request_rows(&self, rows: &[ExpertRow]) -> Result<QueryBinding> {
        let binding = self.binding()?;
        ensure!(
            binding.layer() == self.layer
                && rows.len() == self.rows as usize
                && self.tokens.len() == rows.len()
                && rows.iter().zip(self.tokens).all(|(r, &p)| r.position == p),
            "router request rows differ from block"
        );
        Ok(binding)
    }
    /// The remote request rows from the device buffers (tests; serving sends
    /// them from the device via `wave_sources`).
    /// # Safety
    /// The completed output and its owning stream remain exclusively borrowed
    /// until all transfers drain, including after a partial enqueue failure.
    #[cfg(test)]
    unsafe fn download_request(
        &self,
        library: &NativeLibrary,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        ensure!(self.full_request, "local router output has no remote request payload");
        let hidden_row_bytes = request_hidden_format(self.request_nvfp4).1;
        let mut hidden = vec![0; self.rows as usize * hidden_row_bytes];
        let mut ids = vec![0; self.rows as usize * 24];
        let mut weights = vec![0; self.rows as usize * 24];
        library.copy_d2h_quiescent(&mut hidden, if self.request_nvfp4 { self.input } else { self.expert_input })?;
        library.copy_d2h_quiescent(&mut ids, self.ids)?;
        library.copy_d2h_quiescent(&mut weights, self.routing)?;
        Ok((hidden, ids, weights))
    }

    /// The shared exchange's staging of this remote layer's wave: `rows x 6`
    /// route ids and gate weights, then the expert input rows in the request's
    /// wire format (FP8 K32, or BF16 for NVFP4 experts), all on the router's
    /// device and complete in the router stream's order.
    pub fn wave_sources(&self) -> Result<(crate::shared::experts::staging::RouteStaging, [CuteafdDeviceBuffer; 3])> {
        ensure!(self.full_request, "local router output has no remote request payload");
        let width = request_hidden_format(self.request_nvfp4).1;
        let layout = crate::shared::experts::staging::RouteStaging::new(self.rows as usize, 6, width)?;
        let input = if self.request_nvfp4 { self.input } else { self.expert_input };
        Ok((layout, [self.ids, self.routing, input]))
    }

    /// The slot's [`crate::shared::spark_waves::RequestPlane`] backing
    /// `wave_sources()[2]`, sharing one registered region per GPU across all
    /// windows for pure-prefill waves sent via [`crate::shared::spark_waves::Waves::send_from`].
    /// Returns `Ok(None)` for decode-lane outputs (which never construct a `RequestPlane`).
    pub fn request_plane(&self) -> Result<Option<&crate::shared::spark_waves::RequestPlane>> {
        ensure!(self.full_request, "local router output has no remote request payload");
        let Some(plane) = self.request_plane.as_ref() else { return Ok(None); };
        let active = if self.request_nvfp4 { self.input } else { self.expert_input };
        ensure!(plane.slice().ptr == active.ptr && plane.slice().bytes == active.bytes,
            "router output request plane differs from active wire slice");
        Ok(Some(plane))
    }

    /// The worker-side builder of this layer's Spark request: the same request
    /// request bytes (one request id per
    /// call, taken now, in issue order), from the staged routes and wire rows.
    pub fn request_builder(&self, placement: u64, rows: &[ExpertRow])
        -> Result<(QueryBinding, crate::shared::spark_waves::BuildRequest)> {
        use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor};
        let binding = self.validate_request_rows(rows)?;
        ensure!(self.full_request, "local router output has no remote request payload");
        let request_id = next_request_id()?;
        let descriptors: Vec<_> = rows.iter().enumerate().map(|(i, r)| ExpertProtocolV2RowDescriptor {
            row_id: i as u64, source_kind: r.kind, source_request_id: r.request_id, token_position: r.position,
            route_offset: i as u32 * 6, route_count: 6,
        }).collect();
        let (layer, count, dtype) = (self.layer as u32, self.rows, request_hidden_format(self.request_nvfp4).0);
        Ok((binding, Box::new(move |routes, wire| {
            let mut request = ExpertProtocolV2Request::new_bytes(request_id, placement, layer, 5120, dtype,
                descriptors, routes, wire)?;
            request.header.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            cuteafd_transport::expert::BackboneRequest::validate_owned(&request, count)?;
            Ok(request)
        })))
    }

}

#[cfg(test)]
impl BackboneRouterWeights<'_> {
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.tensors.visit(prefix, f);
    }
}

#[cfg(test)]
mod host_order_tests {
    use crate::shared::memory::{chain::{self, StageChain}, DeviceAllocation, HostAllocation, LoadStream};
    use anyhow::Result;

    #[test]
    fn route_readback_is_explicit_and_completion_is_device_ordered() {
        let router = include_str!("v41_backbone_router.rs");
        let enqueue = &router[router.find("    unsafe fn enqueue(&mut self, rows:").unwrap()..];
        let enqueue = &enqueue[..enqueue.find("    pub unsafe fn execute(").unwrap()];
        assert!(!enqueue.contains("copy_d2h"), "router graphs must retain device route ids");
        let capture = &router[router.find("    pub unsafe fn capture_route_ids(").unwrap()..];
        let capture = &capture[..capture.find("    pub fn binding(").unwrap()];
        assert!(capture.contains("copy_d2h_host_buffer_async"));
        assert!(capture.find("copy_d2h_host_buffer_async").unwrap() < capture.find("cuda_stream_synchronize").unwrap());
        let coordinator = include_str!("v41_experts/coordinator.rs");
        let finish = &coordinator[coordinator.find("    async unsafe fn finish_values(").unwrap()..];
        let finish = &finish[..finish.find("#[cfg(test)]").unwrap()];
        for forbidden in [".landed(", ".pull_arrived(", "yield_now", "backoff"] {
            assert!(!finish.contains(forbidden), "network completion must not poll: {forbidden}");
        }
        assert!(finish.contains("exchange.land(self.ticket, self.stream.raw)?"));
        assert!(finish.contains("finish_or_wait(self.stream, false).await?"),
            "non-deferred staging and rebinds retain their final lifetime fence");
    }

    #[test]
    fn device_landing_retains_independent_slots_and_failure_release() {
        let coordinator = include_str!("v41_experts/coordinator.rs");
        let slots = &coordinator[coordinator.find("    pub fn unlinked(").unwrap()..];
        let slots = &slots[..slots.find("    pub fn bootstrap(").unwrap()];
        assert!(slots.contains("raw: library.cuda_stream_create()?"));
        let collect = &coordinator[coordinator.find("    pub async unsafe fn collect_unit<'w>(").unwrap()..];
        let collect = &collect[..collect.find("    pub async unsafe fn unit_shared(").unwrap()];
        assert!(collect.contains("stream: &self.stream"));
        let units = include_str!("v41_target_pass/encoder_units.rs");
        let land = &units[units.find("    async fn land_experts(&mut self,").unwrap()..];
        let land = &land[..land.find("    async fn end_unit(").unwrap()];
        assert!(land.contains("self.slots[unit.slot].pass.unit_chain()?"));
        assert!(land.contains("chain.scope(self.land_experts_inner"));
        let pass = include_str!("v41_target_pass.rs");
        let chain = &pass[pass.find("    pub(super) fn unit_chain(").unwrap()..];
        assert!(chain[..chain.find("    pub(super) fn library(").unwrap()]
            .contains("chain.set_device_order(true)"));
        assert!(pass.contains("chain::watchdog("));
        assert!(pass.contains("and_then(|()| crate::shared::spark_waves::healthy())"));
        let wait = crate::shared::source_paths::read_shared_source("memory.rs");
        let wait = &wait[wait.find("    pub async fn wait(&self)").unwrap()..];
        let wait = &wait[..wait.find("impl Drop for LoadStream").unwrap()];
        assert!(wait.contains("cuda_stream_query(self.raw)?"));
        assert!(wait.contains("tokio::task::yield_now().await"));
        let waves = crate::shared::source_paths::read_shared_source("spark_waves.rs");
        assert!(waves.contains("since.elapsed() < timeout"));
        let failure = &waves[waves.find("fn finish_worker<").unwrap()..];
        let failure = &failure[..failure.find("/// A reply frame").unwrap()];
        assert!(failure.contains("health::record_failure"));
        assert!(failure.contains("release_until_closed(native, inbox, highest)"));
        let release = &waves[waves.find("    fn fail(&mut self, sequence: u32) {\n        // Descriptors first:").unwrap()..];
        let release = &release[..release.find("\n    }\n").unwrap()];
        for required in ["self.pulls.clear", "Counter::Arrived(rank)", "self.publish(sequence)"] {
            assert!(release.contains(required), "failed link must release queued waits: {required}");
        }
    }

    #[test]
    fn explicit_route_capture_reads_current_device_ids_not_stale_staging() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let ids = DeviceAllocation::new(&library, 24, crate::shared::memory::TEST)?;
        let mut staging = HostAllocation::new(&library, 24, crate::shared::memory::TEST)?;
        let mut captured = vec![[u32::MAX; 6]; 5];
        for seed in [0u32, 101, 0] {
            let expected = std::array::from_fn::<_, 6, _>(|i| seed + i as u32);
            let bytes: Vec<_> = expected.iter().flat_map(|id| id.to_ne_bytes()).collect();
            library.copy_h2d(ids.buffer, &bytes)?;
            staging.bytes_mut().fill(0xa5);
            let routed = super::RouterOutput {
                layer: 0, rows: 1, input: ids.buffer, expert_input: ids.buffer,
                request_plane: None,
                request_nvfp4: false, mask: ids.buffer, scores: ids.buffer,
                ids: ids.buffer, routing: ids.buffer, tokens: &[],
                request_staging: staging.buffer, full_request: true, origin: None,
                stream: stream.raw, _owner: std::marker::PhantomData,
            };
            // SAFETY: both planes and the producer stream live through this explicit capture.
            unsafe { routed.capture_route_ids(&library, &mut captured)?; }
            assert_eq!(captured, vec![expected]);
        }
        Ok(())
    }
    #[test]
    fn host_ordered_passes_wait_once_per_layer_after_issuing_it() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.trace_stream_queries(&library)?;
        let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let storage = DeviceAllocation::new(&library, 4, crate::shared::memory::TEST)?;
        let pass = StageChain::new(&library)?;
        pass.set_device_order(false);
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        runtime.block_on(pass.handle().scope(async {
            for layer in 0..2u8 {
                let before = fixture.events()?.len();
                // Router, request issue, shared FFN and reduce use the real
                // chain/wait helpers over a CPU fake stream, in serving order.
                // SAFETY: storage, source bytes and stream outlive every copy.
                unsafe {
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    chain::finish_or_wait(&stream, true).await?;
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    assert!(!fixture.events()?[before..].contains('q'),
                        "remote router must not wait before request/shared issue");
                    library.copy_h2d_async(storage.buffer, &[layer; 4], stream.raw)?;
                    chain::finish_cooperative(&stream).await?;
                    chain::finish_or_wait(&stream, false).await?;
                }
                let events = fixture.events()?;
                let work = &events[before..];
                assert_eq!(work.chars().filter(|&v| v == 'q').count(), 1,
                    "one host wait per completed remote layer: {work}");
                assert!(work.rfind('Q').unwrap() < work.find('q').unwrap(),
                    "completion wait must follow all issued work: {work}");
                assert_eq!(work.chars().filter(|&v| v == 'Q').count(), 4);
                stream.require_complete()?;
            }
            let before = fixture.events()?.len();
            // Local layers retain the router's host completion point.
            // SAFETY: the same live owners retain this queued copy.
            unsafe {
                library.copy_h2d_async(storage.buffer, &[0; 4], stream.raw)?;
                chain::finish_or_wait(&stream, false).await?;
            }
            assert_eq!(&fixture.events()?[before..], "Qq");
            Ok::<_, anyhow::Error>(())
        }))?;
        pass.drain()?;
        stream.require_complete()?;
        Ok(())
    }
}

#[cfg(test)]
mod expert_usage_tests {
    use super::*;
    use cuteafd_core::expert_usage::{Geometry, Reader};
    use cuteafd_ffi::expert_usage::{ExpertUsage, UsageDevice, UsagePhase};

    #[test]
    fn disabled_expert_usage_never_touches_router_operands_or_captures() {
        let captures = cuteafd_ffi::graph_capture_sites();
        for phase in [UsagePhase::Prefill, UsagePhase::Decode] {
            // SAFETY: disabled telemetry must not inspect these deliberately invalid operands.
            unsafe { record_v41_routes(None, -1, usize::MAX, std::ptr::null(),
                usize::MAX, phase, std::ptr::null_mut()).unwrap(); }
        }
        assert_eq!(cuteafd_ffi::graph_capture_sites(), captures);
    }

    #[test]
    #[ignore = "requires two CUDA GPUs, CUTEAFD_NATIVE_LIB and CUTEAFD_SNAPSHOT"]
    fn v41_expert_usage_real_router_phase_replay_and_bounded_rows() -> Result<()> {
        // SAFETY: the matching native library outlives every fixture allocation and graph.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(
            &std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let reader = Reader::default();
        reader.configure(true, false).map_err(anyhow::Error::msg)?;
        let usage = Rc::new(ExpertUsage::new(&library, Geometry { layers: 40, experts: 384,
            topk: 6, routed_layers: (0..40).collect() },
            &[UsageDevice { logical: 0, cuda: 0 }, UsageDevice { logical: 1, cuda: 1 }], reader.clone())?);
        let mut expected_prefill = vec![0u64; 40 * 384];
        let mut expected_decode = vec![0u64; 40 * 384];
        for (device, layer) in [(0, 2), (1, 20)] {
            library.cuda_set_device(device)?;
            let weights = BackboneRouterWeights::load(&library, &catalog, layer, usize::MAX, 1 << 20)?;
            let capacity = 2768;
            let mut wave = weights.wave(capacity, usize::MAX)?;
            wave.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            wave.install_expert_usage(Some(usage.clone()));
            wave.set_local_mode(true)?;
            let [input, mask] = wave.inputs();
            let hidden = (0..capacity as usize * 5120).flat_map(|i| {
                let x = ((i * 7 % 31) as f32 - 15.0) / 128.0;
                ((x.to_bits() >> 16) as u16).to_ne_bytes()
            }).collect::<Vec<_>>();
            library.copy_h2d(input, &hidden)?;
            library.copy_h2d(mask, &vec![0; capacity as usize])?;
            // Warmup and cold capture use the uncounted low-level entrypoint.
            // SAFETY: all capacity rows and masks are initialized and wave-owned.
            unsafe { wave.execute_captured(13)?; }
            let graph = wave.graphs.get_shape(layer, &weights, 13).unwrap().0;
            let captures = cuteafd_ffi::graph_capture_sites();
            for phase in [UsagePhase::Prefill, UsagePhase::Decode, UsagePhase::Decode, UsagePhase::Decode] {
                // SAFETY: the real launch uses 13 initialized rows, never capacity 144.
                let output = unsafe { wave.execute_selected(13, Some(phase))? };
                let mut ids = vec![0; 13 * 24];
                library.copy_d2h_quiescent(&mut ids, output.ids)?;
                let expected = match phase { UsagePhase::Prefill => &mut expected_prefill,
                    UsagePhase::Decode => &mut expected_decode };
                for bytes in ids.chunks_exact(4) {
                    let expert = u32::from_ne_bytes(bytes.try_into().unwrap()) & 511;
                    ensure!(expert < 384, "router selected invalid expert");
                    expected[layer * 384 + expert as usize] += 1;
                }
                assert_eq!(wave.graphs.get_shape(layer, &weights, 13).unwrap().0, graph);
            }
            assert_eq!(cuteafd_ffi::graph_capture_sites(), captures);
            // Each tally covers only live rows, including a full prefill unit;
            // metadata and poison in the capacity suffix must not affect counts.
            for rows in [0, 129, 2752] {
                let words = (0..capacity as usize * 6).map(|i| if i < rows * 6 {
                    (i % 384) as u32 | 0xa000_0000
                } else { 383 }).collect::<Vec<_>>();
                let bytes = words.iter().flat_map(|n| n.to_ne_bytes()).collect::<Vec<_>>();
                library.copy_h2d(wave.b(3), &bytes)?;
                // SAFETY: rows complete ID rows remain live on this wave's stream.
                unsafe { wave.record_routes(rows as u32, Some(UsagePhase::Prefill))?; }
                wave.synchronize()?;
                for &word in &words[..rows * 6] { expected_prefill[layer * 384 + (word & 511) as usize] += 1; }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let value = reader.snapshot();
        ensure!(value["error"].is_null(), "snapshot worker failed");
        let total = &value["windows"]["total"];
        assert_eq!(total["prefill_routed_rows"], serde_json::json!(expected_prefill));
        assert_eq!(total["decode_routed_rows"], serde_json::json!(expected_decode));
        assert_eq!(expected_prefill.iter().sum::<u64>(), 2 * (13 + 129 + 2752) * 6);
        assert_eq!(expected_decode.iter().sum::<u64>(), 2 * 3 * 13 * 6);
        library.cuda_set_device(0)?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn test_router_output<'a>(
    plane: Option<crate::shared::spark_waves::RequestPlane>,
    request_nvfp4: bool,
    rows: u32,
) -> RouterOutput<'a> {
    let buf = plane.as_ref().map_or_else(CuteafdDeviceBuffer::default, |p| p.slice());
    RouterOutput {
        layer: 0, rows, input: buf, expert_input: buf, request_plane: plane,
        request_nvfp4, mask: buf, scores: buf, ids: buf, routing: buf, tokens: &[],
        request_staging: cuteafd_ffi::CuteafdHostBuffer { ptr: std::ptr::null_mut(), bytes: 0, flags: 0 },
        full_request: true, origin: None, stream: std::ptr::null_mut(), _owner: PhantomData,
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn test_decode_router_output<'a>(
    layer: usize,
    rows: u32,
    tokens: &'a [u64],
    input: CuteafdDeviceBuffer,
    expert_input: CuteafdDeviceBuffer,
    ids: CuteafdDeviceBuffer,
    routing: CuteafdDeviceBuffer,
    binding: QueryBinding,
) -> RouterOutput<'a> {
    RouterOutput {
        layer,
        rows,
        input,
        expert_input,
        request_plane: None,
        request_nvfp4: false,
        mask: CuteafdDeviceBuffer::default(),
        scores: CuteafdDeviceBuffer::default(),
        ids,
        routing,
        tokens,
        request_staging: cuteafd_ffi::CuteafdHostBuffer {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            flags: 0,
        },
        full_request: true,
        origin: Some(binding),
        stream: std::ptr::null_mut(),
        _owner: PhantomData,
    }
}

#[cfg(test)]
mod storage_bytes_tests {
    use super::*;
    #[test]
    fn router_storage_bytes_equal_planned_allocations() -> Result<()> {
        for unit in [4096, 2752, 2048] {
            let logical = v41_router_planes::layout(8192).1;
            assert_eq!(
                BackboneRouterStorage::storage_bytes(8192, unit)?,
                cuteafd_core::aligned_device::aligned_64k_raw_bytes(logical)?
            );
        }
        Ok(())
    }

    /// The routed experts take hidden, wire, ids and routing from here and refuse a plane that isn't 16-byte aligned: with an odd
    /// `--decode-rows` the routing plane was not, and the server's first decode round failed.
    #[test]
    fn decode_lanes_of_any_row_count_hand_the_experts_aligned_planes() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        for rows in 1..=256 {
            let storage = BackboneRouterStorage::new(&lib, rows, rows)?;
            let arena = storage.arena.buffer.ptr as usize..storage.arena.buffer.ptr as usize + storage.arena.buffer.bytes;
            for (plane, buffer) in storage.buffers.iter().enumerate() {
                let start = buffer.ptr as usize;
                assert!(start % 16 == 0 && arena.contains(&start) && start + buffer.bytes <= arena.end
                    && buffer.bytes == ROW_BYTES[plane] * rows as usize, "plane {plane} of {rows} rows");
            }
        }
        Ok(())
    }

    /// Every serving prefill geometry (including 3 waves x 2752 = 8256 rows, where
    /// `8256 * 5280 % 4096 == 2048`) keeps exact planned `storage_bytes`, meets
    /// every kernel alignment contract, encloses both BF16 (`input`) and FP8 K32
    /// (`expert_input`) whole host pages inside the single `arena`, and resolves
    /// every slot & dynamic prompt window into ONE fixed registered region.
    #[test]
    fn router_in_place_regions_are_page_contained_and_single_mr_across_windows() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 1 << 40)?;
        for (waves, unit) in [(1u32, 256u32), (1, 2048), (2, 4096), (3, 2752), (4, 2048)] {
            let reserve = waves * unit;
            let owner = format!("test/v41-router-{waves}x{unit}");
            let storage = {
                let _guard = cuteafd_ffi::memory_ledger::owner(&owner);
                BackboneRouterStorage::new(&lib, reserve, unit)?
            };
            let actual = cuteafd_ffi::memory_ledger::snapshot()
                .by_owner(cuteafd_ffi::memory_ledger::Space::Device, lib.cuda_get_device()?)
                .get(owner.as_str()).copied().unwrap_or(0);
            assert_eq!(actual, BackboneRouterStorage::storage_bytes(reserve, unit)?,
                "plan == runtime mismatch for {waves}x{unit}");

            // Relative and absolute 64 KiB alignments of the hot router activation planes.
            let base = storage.arena.buffer.ptr as usize;
            let rel = |i: usize| storage.buffers[i].ptr as usize - base;
            assert_eq!(storage.buffers[0].ptr as usize % cuteafd_core::aligned_device::DEVICE_ALIGN_64K, 0,
                "input 64 KiB aligned");
            assert_eq!(storage.buffers[5].ptr as usize % cuteafd_core::aligned_device::DEVICE_ALIGN_64K, 0,
                "expert_input 64 KiB aligned");
            for plane in 0..6 { assert_eq!(rel(plane) % v41_router_planes::ALIGN, 0, "plane {plane} aligned"); }

            for nvfp4 in [false, true] {
                let width = request_hidden_format(nvfp4).1;
                // SAFETY: test-only fixture buffers; no RDMA transfer is posted.
                let base_plane = unsafe { storage.request_plane(nvfp4)? };
                let plane_idx = if nvfp4 { 0 } else { 5 };
                assert_eq!(base_plane.region().ptr, storage.buffers[plane_idx].ptr);
                assert_eq!(base_plane.region().bytes, storage.buffers[plane_idx].bytes);
                let end = rel(plane_idx) + storage.buffers[plane_idx].bytes;
                assert!(end.next_multiple_of(4096) <= storage.arena.buffer.bytes,
                    "nvfp4={nvfp4} {waves}x{unit} must cover 4K pages");
                assert!(end.next_multiple_of(65536) <= storage.arena.buffer.bytes,
                    "nvfp4={nvfp4} {waves}x{unit} must cover 64K pages");
                // Dynamic prompt cuts and non-unit slot 0 all map into the ONE registered region.
                for cut in [unit, unit.min(1280), unit.min(1088), 64] {
                    for slot in 0..waves {
                        let start = (slot * cut) as usize;
                        let rows = (cut as usize).min(reserve as usize - start);
                        let window = RowWindow::rows(start..start + rows);
                        let mut view = window.apply(storage.buffers[plane_idx], width);
                        view.bytes = rows * width;
                        let sliced = unsafe { base_plane.view(view)? };
                        assert_eq!(sliced.region().ptr, base_plane.region().ptr);
                        assert_eq!(sliced.region().bytes, base_plane.region().bytes);
                        assert_eq!(sliced.offset(), start * width);
                        assert_eq!(sliced.slice().bytes, rows * width);
                    }
                }
                let mut slot0 = RowWindow::NONE.apply(storage.buffers[plane_idx], width);
                slot0.bytes = unit as usize * width;
                let sliced = unsafe { base_plane.view(slot0)? };
                assert_eq!(sliced.offset(), 0);
                assert_eq!(sliced.slice().bytes, unit as usize * width);
            }
        }
        Ok(())
    }

    /// I1 regression: a `< 62`-row NVFP4 decode lane (e.g. `--decode-rows 32`, arena
    /// `< 1 MiB`) whose CUDA base is not 4 KiB-aligned must succeed without constructing
    /// a `RequestPlane`, while prefill slots (`reserve >= 64`) require a valid plane and
    /// fail closed on a non-4K base.
    #[test]
    fn decode_wave_skips_request_plane_even_with_non_4k_base_while_prefill_requires_it() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 1 << 40)?;
        let shift_non_4k = |storage: &mut BackboneRouterStorage<'_>| {
            // Simulate CUDA's `< 1 MiB` small-block 256-byte (non-4K) base alignment.
            let orig_ptr = storage.arena.buffer.ptr as usize;
            let shift = 256usize;
            storage.arena.buffer.ptr = (orig_ptr + shift) as *mut std::ffi::c_void;
            storage.arena.buffer.bytes -= shift;
            for b in &mut storage.buffers {
                b.ptr = (b.ptr as usize + shift) as *mut std::ffi::c_void;
            }
            orig_ptr
        };
        let restore_arena = |storage: &mut BackboneRouterStorage<'_>, orig_ptr: usize, orig_bytes: usize| {
            storage.arena.buffer.ptr = orig_ptr as *mut std::ffi::c_void;
            storage.arena.buffer.bytes = orig_bytes;
        };

        // 1) Decode lane (`rows = 32 < 62`, NVFP4, non-4K base): `storage.request_plane(true)`
        //    would fail, but `build_router_request_plane(..., Step::Decode)` returns `Ok(None)`.
        let mut decode_storage = Rc::try_unwrap(BackboneRouterStorage::new(&lib, 32, 32)?)
            .map_err(|_| anyhow::anyhow!("unique storage"))?;
        let decode_orig_bytes = decode_storage.arena.buffer.bytes;
        assert!(decode_orig_bytes < (1 << 20), "32-row router arena is < 1 MiB");
        let decode_orig_ptr = shift_non_4k(&mut decode_storage);
        assert!(unsafe { decode_storage.request_plane(true) }.is_err(),
            "non-4K NVFP4 base must be rejected by RequestPlane::new");
        let decode_plane = build_router_request_plane(&decode_storage, true, Step::Decode)?;
        assert!(decode_plane.is_none(), "decode wave must never construct a RequestPlane");
        // Small `< 64`-row shared-storage test also falls back cleanly instead of failing.
        let small_test_plane = build_router_request_plane(&decode_storage, true, Step::Prefill)?;
        assert!(small_test_plane.is_none());
        restore_arena(&mut decode_storage, decode_orig_ptr, decode_orig_bytes);
        drop(decode_storage);

        // 2) Serving prefill slot (`reserve = 256 >= 64`): constructs `Some(RequestPlane)` cleanly
        //    when aligned and fails closed if misaligned.
        let mut prefill_storage = Rc::try_unwrap(BackboneRouterStorage::new(&lib, 256, 256)?)
            .map_err(|_| anyhow::anyhow!("unique storage"))?;
        let prefill_orig_bytes = prefill_storage.arena.buffer.bytes;
        for nvfp4 in [false, true] {
            let plane = build_router_request_plane(&prefill_storage, nvfp4, Step::Prefill)?
                .context("prefill slot must construct RequestPlane")?;
            assert_eq!(plane.region().ptr, prefill_storage.buffers[if nvfp4 { 0 } else { 5 }].ptr);
        }
        let prefill_orig_ptr = shift_non_4k(&mut prefill_storage);
        assert!(build_router_request_plane(&prefill_storage, true, Step::Prefill).is_err(),
            "prefill slot must fail closed on non-4K NVFP4 base");
        restore_arena(&mut prefill_storage, prefill_orig_ptr, prefill_orig_bytes);
        drop(prefill_storage);

        // Verify `wave()` passes `Step::Decode` and `on_storage()` passes `Step::Prefill`.
        let src = include_str!("v41_backbone_router.rs");
        let wave_fn = &src[src.find("pub fn wave(").unwrap()..src.find("pub fn on_storage(").unwrap()];
        assert!(wave_fn.contains("self.on_storage_inner(") && wave_fn.contains(", Step::Decode)"));
        let on_storage_fn = &src[src.find("pub fn on_storage(").unwrap()..src.find("fn on_storage_inner(").unwrap()];
        assert!(on_storage_fn.contains("self.on_storage_inner(storage, Step::Prefill)"));
        Ok(())
    }
}

#[cfg(test)]
mod shared_storage_tests {
    use super::*;
    use crate::shared::memory::chain::StageChain;
    fn run(ordered: bool) -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let weights = BackboneRouterWeights::load(&lib, &catalog, 2, usize::MAX, 1 << 20)?;
        let (rows, unit, reserve) = (13usize, 16u32, 48u32);
        let inputs = [0, 1].map(|seed| -> Result<_> {
            let hidden: Vec<u8> = (0..rows * 5120).flat_map(|i| {
                let f = ((i * 7 + seed * 11) % 29) as f32 / 32.0 - 0.4;
                ((f.to_bits() >> 16) as u16).to_ne_bytes()
            }).collect();
            let source = DeviceAllocation::new(&lib, hidden.len(), crate::shared::memory::TEST)?;
            lib.copy_h2d(source.buffer, &hidden)?; Ok(source)
        }).into_iter().collect::<Result<Vec<_>>>()?;
        let read = |wave: &BackboneRouterWave<'_, '_>| -> Result<Vec<Vec<u8>>> {
            (0..6).map(|i| {
                let mut bytes = vec![0; rows * ROW_BYTES[i]];
                lib.copy_d2h_quiescent(&mut bytes, wave.b(i))?; Ok(bytes)
            }).collect()
        };
        let mut expected = Vec::new();
        for source in &inputs {
            let mut wave = weights.wave(unit, usize::MAX)?;
            lib.copy_h2d(wave.b(0), &vec![0; unit as usize * 10240])?;
            lib.copy_h2d(wave.b(1), &vec![0; unit as usize])?;
            unsafe { lib.copy_d2d_async(wave.b(0), source.buffer, source.buffer.bytes, wave.stream().raw)?; }
            unsafe { wave.execute(rows as u32)?; }
            expected.push(read(&wave)?);
        }
        assert_ne!(expected[0][2], expected[1][2]);
        let storage = BackboneRouterStorage::new(&lib, reserve, unit)?;
        PRIVATE_ALIAS.with(|flag| flag.set(!ordered));
        let built = (|| -> Result<_> { Ok([weights.on_storage(storage.clone())?, weights.on_storage(storage.clone())?]) })();
        PRIVATE_ALIAS.with(|flag| flag.set(false));
        let mut slots = built?;
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.select_window(RowWindow::within(i * unit as usize..i * unit as usize + rows, reserve as usize)?)?;
            slot.set_ring_capture(true);
            lib.copy_h2d(slot.b(1), &vec![0; rows])?;
        }
        let chains = [StageChain::new(&lib)?, StageChain::new(&lib)?];
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        // Warm the exact shared kernels and pinned D2H paths before gating.
        for (i, slot) in slots.iter_mut().enumerate() {
            unsafe {
                lib.copy_d2d_async(slot.b(0), inputs[i].buffer, rows * 10240, slot.stream().raw)?;
                slot.enqueue(rows as u32)?;
                slot.ring_download(rows as u32)?;
            }
            slot.synchronize()?;
            slot.ring_pending.clear();
        }
        let mut gate = None;
        for i in 0..2 {
            runtime.block_on(chains[i].handle().scope(async {
                let slot = &mut slots[i]; let stream = slot.stream().raw;
                // SAFETY: sources and planes outlive both chains and the gate.
                unsafe {
                    crate::shared::memory::chain::join(&lib, stream)?;
                    lib.copy_d2d_async(slot.b(0), inputs[i].buffer, rows * 10240, stream)?;
                    if i == 0 { gate = Some(cuteafd_ffi::test_support::CudaStreamGate::new(&lib, stream)?); }
                    slot.enqueue(rows as u32)?;
                    slot.ring_download(rows as u32)?;
                    crate::shared::memory::chain::finish(&lib, stream)
                }
            }))?;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(if ordered { 2 } else { 30 });
        let mut done = false;
        while std::time::Instant::now() < deadline {
            if unsafe { lib.cuda_stream_query(slots[1].stream().raw)? } { done = true; break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(done, !ordered, "router B completion before gate release");
        drop(gate);
        for chain in &chains { chain.drain()?; }
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.synchronize()?;
            let got = read(slot)?;
            if ordered || i == 1 { assert_eq!(got, expected[i]); }
            else { assert_ne!(got, expected[i], "negative control failed to detect aliased planes"); }
            let mut ring = vec![Vec::new(); 40];
            assert_eq!(slot.drain_ring(&mut ring)?, vec![2]);
            let route_bytes: Vec<u8> = ring[2].iter().flat_map(|row| row.iter().flat_map(|id| id.to_ne_bytes())).collect();
            assert_eq!(route_bytes, got[3]);
        }
        eprintln!("PASS router shared storage ordered={ordered}, B_completed_before_gate={done}");
        Ok(())
    }
    #[test]
    #[ignore = "requires snapshot, native library and CUDA"]
    fn router_shared_planes_match_private_runs_behind_gate() -> Result<()> {
        for _ in 0..3 { run(true)?; } Ok(())
    }
    #[test]
    #[ignore = "requires snapshot, native library and CUDA"]
    fn router_private_streams_and_aliased_planes_clobber_gated_run() -> Result<()> {
        for _ in 0..3 { run(false)?; } Ok(())
    }
}
