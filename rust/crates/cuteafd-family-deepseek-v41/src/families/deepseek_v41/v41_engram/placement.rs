//! GPU projections follow Engram layers; CPU table gathering stays unchanged.
use super::layer::{EngramGate, EngramLayerWeights};
use super::*;
use crate::families::deepseek_v41::v41_backbone_cache::CachePlacement;
use crate::families::deepseek_v41::v41_backbone_lane::BackboneLane;
use crate::shared::memory::device::{Device, DeviceOwner};
use cuteafd_loader_placement::OfficialV41Catalog;

pub struct PlacedEngramWeights<'a> {
    weights: [DeviceOwner<'a, EngramLayerWeights<'a>>; 2],
}
impl<'a> PlacedEngramWeights<'a> {
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for weights in &self.weights { weights.inventory(inventory)?; }
        Ok(())
    }
    pub fn device_bytes(
        library: &NativeLibrary,
        catalog: &OfficialV41Catalog,
        map: CachePlacement,
    ) -> Result<[usize; 2]> {
        let mut bytes = [0usize; 2];
        for (index, layer) in [1, 14].into_iter().enumerate() {
            let gpu = map.attention(layer)?;
            bytes[gpu] = bytes[gpu]
                .checked_add(EngramLayerWeights::device_bytes(library, catalog, index)?)
                .context("placed Engram weight budget overflow")?;
        }
        Ok(bytes)
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        map: CachePlacement,
        budgets: [usize; 2],
        staging: usize,
    ) -> Result<Self> {
        ensure!(
            Self::device_bytes(library, catalog, map)?
                .into_iter()
                .zip(budgets)
                .all(|(n, b)| n <= b),
            "Engram weights exceed a GPU budget"
        );
        Self::load_in(library, catalog, map, staging, None)
    }
    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        map: CachePlacement, staging: usize,
        arenas: Option<&crate::families::deepseek_v41::weight_layout::TargetArenas<'a>>) -> Result<Self> {
        Self::load_in_with_programs(library, catalog, map, staging, arenas, None)
    }
    pub fn load_in_with_programs(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        map: CachePlacement,
        staging: usize,
        arenas: Option<&crate::families::deepseek_v41::weight_layout::TargetArenas<'a>>,
        programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>,
    ) -> Result<Self> {
        let weights = [1, 14]
            .into_iter()
            .enumerate()
            .map(|(index, layer)| {
                let device = Device {
                    library,
                    id: map.attention(layer)? as i32,
                };
                let arena = arenas.map(|arenas| arenas.get(device.id)).transpose()?;
                device.own(|| {
                    EngramLayerWeights::load_in_with_programs(
                        library, catalog, index,
                        EngramLayerWeights::device_bytes(library, catalog, index)?,
                        staging, arena, programs,
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .ok()
            .expect("two Engram layers");
        Ok(Self { weights })
    }
}
/// One reserve's upload row planes and unit-cap gate scratch, shared by slots.
pub struct PlacedEngramStorage<'a> {
    gates: [DeviceOwner<'a, Rc<layer::EngramGateStorage<'a>>>; 2],
    uploads: [Option<DeviceOwner<'a, Rc<EngramRowsStorage<'a>>>>; 2],
}
/// Per-unit streams, readiness and windows; only immutable storage is shared.
pub struct PlacedEngram<'w, 'a> {
    gates: [DeviceOwner<'a, EngramGate<'w, 'a>>; 2],
    uploads: [Option<DeviceOwner<'a, EngramDeviceRows<'a>>>; 2],
}
impl<'w, 'a> PlacedEngram<'w, 'a> {
    pub fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn crate::shared::decode_graph::CacheAttached) -> Result<()>) -> Result<()> {
        for gate in &mut self.gates { gate.get_mut().visit_graph_banks(f)?; }
        Ok(())
    }
    pub fn capture_startup(&mut self, rows: &[usize]) -> Result<()> {
        for gate in &mut self.gates {
            let device = gate.device;
            device.run(|| gate.get_mut().capture_startup(rows))?;
        }
        Ok(())
    }
    fn gate_bytes_for(weights: &PlacedEngramWeights<'_>, unit: usize) -> Result<[usize; 2]> {
        use crate::families::deepseek_v41::v41_core_matrix::Step;
        let mut gate_bytes = [0usize; 2];
        for (idx, weight) in weights.weights.iter().enumerate() {
            gate_bytes[idx] = weight
                .device
                .run(|| EngramGate::device_bytes_for(weight, unit, Step::Decode))?;
        }
        Ok(gate_bytes)
    }
    fn budget_from_gate_bytes(
        weights: &PlacedEngramWeights<'_>,
        reserve: usize,
        gate_bytes: &[usize; 2],
    ) -> Result<[usize; 2]> {
        let upload = EngramDeviceRows::device_bytes(reserve)?;
        let mut bytes = [0usize; 2];
        for (idx, weight) in weights.weights.iter().enumerate() {
            let gpu = weight.device.id as usize;
            ensure!(gpu < bytes.len(), "placed Engram GPU index {gpu} out of range");
            if bytes[gpu] == 0 {
                bytes[gpu] = upload;
            }
            bytes[gpu] = bytes[gpu]
                .checked_add(gate_bytes[idx])
                .context("placed Engram workspace overflow")?;
        }
        Ok(bytes)
    }
    pub fn device_bytes(
        weights: &PlacedEngramWeights<'_>,
        capacity: usize,
    ) -> Result<[usize; 2]> {
        Self::device_bytes_windowed(weights, capacity, capacity)
    }
    /// Upload row planes span the whole reserve once per GPU hosting a gate;
    /// the gates' guarded scratch is shared at the widest unit, not k times.
    /// Each gate is sized for its actual loaded backend (`Fp8` or FITQ 2.0 `Trellis`).
    pub fn device_bytes_windowed(
        weights: &PlacedEngramWeights<'_>,
        reserve: usize,
        unit: usize,
    ) -> Result<[usize; 2]> {
        ensure!(unit <= reserve, "Engram unit exceeds reserve");
        let gate_bytes = Self::gate_bytes_for(weights, unit)?;
        Self::budget_from_gate_bytes(weights, reserve, &gate_bytes)
    }
    pub fn new(
        weights: &'w PlacedEngramWeights<'a>,
        capacity: usize,
        budgets: [usize; 2],
    ) -> Result<Self> {
        let library = weights.weights[0].device.library;
        let upload_bytes = EngramDeviceRows::device_bytes(capacity)?;
        let gate_bytes = Self::gate_bytes_for(weights, capacity)?;
        let required = Self::budget_from_gate_bytes(weights, capacity, &gate_bytes)?;
        ensure!(
            required.into_iter().zip(budgets).all(|(n, b)| n <= b),
            "Engram workspace exceeds a GPU budget"
        );
        let gates = weights
            .weights
            .iter()
            .enumerate()
            .map(|(idx, w)| w.device.own(|| EngramGate::new(w, capacity, gate_bytes[idx])))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .ok()
            .expect("two Engram gates");
        let mut uploads = [None, None];
        for gpu in 0..2 {
            if required[gpu] > 0 {
                uploads[gpu] = Some(
                    Device {
                        library,
                        id: gpu as i32,
                    }
                    .own(|| EngramDeviceRows::new(library, capacity, upload_bytes))?,
                );
            }
        }
        Ok(Self { gates, uploads })
    }
    pub fn storage(weights: &PlacedEngramWeights<'a>, reserve: usize, unit: usize)
        -> Result<PlacedEngramStorage<'a>> {
        use crate::families::deepseek_v41::v41_core_matrix::Step;
        let gates = weights.weights.iter().map(|w| w.device.own(||
            EngramGate::storage_for(w, reserve, unit, Step::Prefill)))
            .collect::<Result<Vec<_>>>()?.try_into().ok().expect("two Engram gate storages");
        let mut uploads = [None, None];
        for weight in &weights.weights {
            let device = weight.device;
            if uploads[device.id as usize].is_none() {
                uploads[device.id as usize] = Some(device.own(||
                    EngramDeviceRows::storage(device.library, reserve, unit))?);
            }
        }
        Ok(PlacedEngramStorage { gates, uploads })
    }
    pub fn on_storage(weights: &'w PlacedEngramWeights<'a>, storage: &PlacedEngramStorage<'a>) -> Result<Self> {
        let gates = weights.weights.iter().zip(&storage.gates).map(|(w, s)| {
            ensure!(w.device.id == s.device.id, "Engram gate storage placement differs");
            w.device.own(|| EngramGate::on_storage(w, s.get().clone()))
        }).collect::<Result<Vec<_>>>()?.try_into().ok().expect("two Engram gates");
        let mut uploads = [None, None];
        for (gpu, stored) in storage.uploads.iter().enumerate() {
            if let Some(stored) = stored {
                uploads[gpu] = Some(stored.device.own(|| EngramDeviceRows::on_storage(stored.get().clone()))?);
            }
        }
        Ok(Self { gates, uploads })
    }
    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        for gate in &mut self.gates {
            let device = gate.device;
            device.run(|| gate.get_mut().select_window(window.clone()))?;
        }
        for upload in self.uploads.iter_mut().flatten() {
            let device = upload.device;
            device.run(|| upload.get_mut().select_window(window.clone()))?;
        }
        Ok(())
    }
    pub fn reset_uploads(&mut self) -> Result<()> {
        for upload in self.uploads.iter_mut().flatten() {
            let device = upload.device;
            device.run(|| upload.get_mut().reset())?;
        }
        Ok(())
    }
    pub fn staged(&self, layer: usize) -> bool {
        self.uploads[self.gates[layer].device.id as usize].as_ref().is_some_and(|u| u.staged(layer))
    }
    pub fn can_enqueue(&self, layer: usize) -> Result<bool> {
        let device = self.gates[layer].device;
        let upload = self.uploads[device.id as usize].as_ref().context("Engram upload GPU absent")?;
        device.run(|| upload.can_enqueue(layer))
    }
    pub async fn wait_enqueue(&self, layer: usize, timeout: std::time::Duration) -> Result<()> {
        let device = self.gates[layer].device;
        let upload = self.uploads[device.id as usize].as_ref().context("Engram upload GPU absent")?;
        device.future(upload.wait_enqueue(layer, timeout)).await
    }
    pub fn enqueue_lease(&mut self, lease: EngramGatherLease, wave: &EngramWave) -> Result<()> {
        let layer = lease.view()?.layer_index;
        let device = self.gates[layer].device;
        let upload = self.uploads[device.id as usize].as_mut().context("Engram upload GPU absent")?;
        device.run(|| upload.get_mut().enqueue_lease(lease, wave))
    }
    /// # Safety
    /// The lane's pending gate matches the uploaded lease and unit window.
    pub async unsafe fn apply_staged(&mut self, lane: &mut DeviceOwner<'a, BackboneLane<'_, 'a>>, layer: usize) -> Result<()> {
        let gate = &mut self.gates[layer];
        let device = gate.device;
        ensure!(device.id == lane.device.id, "Engram lane/GPU mismatch");
        let upload = self.uploads[device.id as usize].as_mut().context("Engram upload GPU absent")?;
        device.future(async {
            let rows = upload.get_mut().consume(layer)?;
            // SAFETY: uploaded unit and lane remain exclusively owned here.
            unsafe { lane.get_mut().apply_engram_cooperative(gate.get_mut(), &rows).await?; }
            upload.release_scratch()
        }).await
    }
    /// # Safety
    /// The gathered CPU rows identify this prepared lane's pending Engram layer
    /// and exact request/token order. Retain the gather lease and lane through
    /// completion or drained cancellation. Each request lane owns its own gates.
    pub async unsafe fn apply(
        &mut self,
        lane: &mut DeviceOwner<'a, BackboneLane<'_, 'a>>,
        gathered: &EngramGatherView<'_>,
    ) -> Result<()> {
        let index = gathered.layer_index;
        ensure!(index < 2, "invalid gathered Engram layer");
        let gate = &mut self.gates[index];
        let device = gate.device;
        ensure!(
            device.id == lane.device.id && lane.pending_engram()?.0 == gate.layer(),
            "placed Engram lane/layer/GPU differs"
        );
        let upload = self.uploads[device.id as usize]
            .as_mut()
            .context("Engram upload GPU absent")?;
        device
            .future(async {
                let rows = upload.upload_cooperative(gathered).await?;
                unsafe {
                    lane.get_mut()
                        .apply_engram_cooperative(gate.get_mut(), &rows)
                        .await
                }
            })
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitq2_placed_engram_budgets_match_gate_trellis_scratch_same_and_split_gpu() -> Result<()> {
        use crate::families::deepseek_v41::v41_core_matrix::Step;
        use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;

        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let lib = fixture.load()?;
        for bits in [FITQ_Q4K6, 8usize] {
            let same_weights = PlacedEngramWeights {
                weights: [
                    Device { library: &lib, id: 0 }
                        .own(|| Ok(EngramLayerWeights::mock_fitq2_for_budget_test(&lib, 0, bits)))?,
                    Device { library: &lib, id: 0 }
                        .own(|| Ok(EngramLayerWeights::mock_fitq2_for_budget_test(&lib, 1, bits)))?,
                ],
            };
            let split_weights = PlacedEngramWeights {
                weights: [
                    Device { library: &lib, id: 0 }
                        .own(|| Ok(EngramLayerWeights::mock_fitq2_for_budget_test(&lib, 0, bits)))?,
                    Device { library: &lib, id: 1 }
                        .own(|| Ok(EngramLayerWeights::mock_fitq2_for_budget_test(&lib, 1, bits)))?,
                ],
            };
            for capacity in [16usize, 64, 128] {
                let gate = EngramGate::device_bytes_for(&same_weights.weights[0], capacity, Step::Decode)?;
                let upload = EngramDeviceRows::device_bytes(capacity)?;
                let same = PlacedEngram::device_bytes(&same_weights, capacity)?;
                let split = PlacedEngram::device_bytes(&split_weights, capacity)?;
                assert_eq!(same, [upload + 2 * gate, 0], "bits={bits} cap={capacity}");
                assert_eq!(split, [upload + gate, upload + gate], "bits={bits} cap={capacity}");
                assert_eq!(
                    PlacedEngram::device_bytes_windowed(&same_weights, capacity * 2, capacity)?,
                    [EngramDeviceRows::device_bytes(capacity * 2)? + 2 * gate, 0],
                );
                // Budget below FITQ 2.0 trellis requirement (e.g. stale FP8-only budget) must fail
                // closed in `PlacedEngram::new` with the exact budget mismatch diagnostic.
                let err = format!(
                    "{:#}",
                    PlacedEngram::new(&same_weights, capacity, [same[0] - 1, 0])
                        .err()
                        .context("expected budget rejection")?
                );
                assert!(err.contains("Engram workspace exceeds a GPU budget"), "{err}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT and two CUDA GPUs"]
    fn placed_engram_budgets_share_uploads_only_within_gpu() -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?),
        )?;
        lib.cuda_set_device(0)?;
        let same = CachePlacement::encoder_decoder();
        let split = CachePlacement::new(std::array::from_fn(|layer| usize::from(layer >= 14)))?;
        let mut observed = Vec::new();
        for map in [same, split] {
            let weight_bytes = PlacedEngramWeights::device_bytes(&lib, &catalog, map)?;
            let weights =
                PlacedEngramWeights::load(&lib, &catalog, map, weight_bytes, 1024 * 1024)?;
            let mut resident = [0usize; 2];
            for w in &weights.weights {
                resident[w.device.id as usize] += w.resident_bytes();
            }
            assert_eq!(resident, weight_bytes);
            let bytes = PlacedEngram::device_bytes(&weights, 16)?;
            observed.push(bytes);
            assert!(PlacedEngram::new(&weights, 16, [bytes[0] - 1, bytes[1]]).is_err());
            let lane = PlacedEngram::new(&weights, 16, bytes)?;
            for (index, layer) in [1, 14].into_iter().enumerate() {
                let gpu = map.attention(layer)?;
                assert_eq!(lane.gates[index].device.id, gpu as i32);
                assert_eq!(lane.uploads[gpu].as_ref().unwrap().device.id, gpu as i32);
            }
            for gpu in 0..2 {
                assert_eq!(lane.uploads[gpu].is_some(), bytes[gpu] > 0);
            }
            assert_eq!(lib.cuda_get_device()?, 0);
            eprintln!("placed Engram weight bytes={weight_bytes:?}; lane C16 bytes={bytes:?}");
        }
        let [same_bytes, split_bytes] = [observed[0], observed[1]];
        assert_eq!(same_bytes[1], 0);
        assert_eq!(
            split_bytes.iter().sum::<usize>(),
            same_bytes[0] + EngramDeviceRows::device_bytes(16)?
        );
        Ok(())
    }
}

#[cfg(test)]
impl PlacedEngramWeights<'_> {
    pub fn visit(&self, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        for (i, w) in self.weights.iter().enumerate() { w.visit(&format!("gpu{}.engram{i}.", w.device.id), f); }
    }
}
