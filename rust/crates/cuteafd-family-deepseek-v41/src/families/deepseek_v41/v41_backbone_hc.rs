//! Official backbone mHC parameters around attention and routed FFN execution.
use crate::families::deepseek_v41::v41_hc::{HcBinding, HcSublayer};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use anyhow::{ensure, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::OfficialV41Catalog;
pub struct BackboneHcWeights<'a> {
    library: &'a NativeLibrary,
    layer: usize,
    tensors: NativeRtxTensors<'a>,
}
impl<'a> BackboneHcWeights<'a> {
    #[cfg(test)]
    pub fn fixture(library: &'a NativeLibrary) -> Result<Self> {
        Ok(Self { library, layer: 0, tensors: NativeRtxTensors::hc_fixture(library)? })
    }
    #[cfg(test)]
    pub fn tensors(&self) -> &NativeRtxTensors<'a> { &self.tensors }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.tensors.inventory(inventory)
    }
    pub fn layer(&self) -> usize { self.layer }
    /// The buffers one sublayer's mHC reads (L2 prefetch): function, scale, base, norm.
    pub fn decode_reads(&self, attention: bool) -> Vec<cuteafd_ffi::CuteafdDeviceBuffer> {
        Self::names(self.layer, attention).into_iter().flatten().filter_map(|name| self.tensors.get(&name).ok()).collect()
    }
    pub fn prepare_bindings<'w>(
        &'w self,
        attention: &HcSublayer<'w, 'a>,
        ffn: &HcSublayer<'w, 'a>,
    ) -> Result<[HcBinding<'w, 'a>; 2]> {
        Ok([
            attention.prepare_binding(&self.tensors, Self::names(self.layer, true)?)?,
            ffn.prepare_binding(&self.tensors, Self::names(self.layer, false)?)?,
        ])
    }
    pub(super) fn names(layer: usize, attention: bool) -> Result<[String; 4]> {
        ensure!(layer < 40, "invalid backbone mHC layer");
        let kind = if attention { "attn" } else { "ffn" };
        Ok([
            format!("layers.{layer}.hc_{kind}_fn"),
            format!("layers.{layer}.hc_{kind}_scale"),
            format!("layers.{layer}.hc_{kind}_base"),
            format!("layers.{layer}.{kind}_norm.weight"),
        ])
    }
    pub fn device_bytes(catalog: &OfficialV41Catalog, layer: usize) -> Result<usize> {
        let names = [Self::names(layer, true)?, Self::names(layer, false)?].concat();
        let bytes = NativeRtxTensors::plan(catalog, &names)?;
        ensure!(bytes == 3_952_856, "unexpected backbone mHC tensor sizes");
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
            "backbone mHC weights exceed budget"
        );
        let names = [Self::names(layer, true)?, Self::names(layer, false)?].concat();
        Ok(Self {
            library,
            layer,
            tensors: NativeRtxTensors::load_in(library, catalog, &names, budget, staging, arena)?,
        })
    }
    pub fn block(
        &self,
        capacity: usize,
        budget: usize,
    ) -> Result<crate::families::deepseek_v41::v41_block::BackboneBlockWave<'_, 'a>> {
        ensure!(
            crate::families::deepseek_v41::v41_block::BackboneBlockWave::device_bytes(capacity)? <= budget,
            "backbone block exceeds budget"
        );
        Ok(crate::families::deepseek_v41::v41_block::BackboneBlockWave::new(
            self.library,
            self.layer,
            self.boundary(true, capacity, HcSublayer::device_bytes(capacity)?)?,
            self.boundary(false, capacity, HcSublayer::device_bytes(capacity)?)?,
            capacity,
        ))
    }
    pub fn block_on_storage(&self,
        attention: std::rc::Rc<crate::families::deepseek_v41::v41_hc::HcStorage<'a>>,
        ffn: std::rc::Rc<crate::families::deepseek_v41::v41_hc::HcStorage<'a>>,
        unit: usize,
    ) -> Result<crate::families::deepseek_v41::v41_block::BackboneBlockWave<'_, 'a>> {
        Ok(crate::families::deepseek_v41::v41_block::BackboneBlockWave::new(
            self.library, self.layer,
            HcSublayer::on_storage(self.library, &self.tensors, Self::names(self.layer, true)?, attention, unit)?,
            HcSublayer::on_storage(self.library, &self.tensors, Self::names(self.layer, false)?, ffn, unit)?, unit))
    }
    pub fn boundary(
        &self,
        attention: bool,
        capacity: usize,
        budget: usize,
    ) -> Result<HcSublayer<'_, 'a>> {
        HcSublayer::new(
            self.library,
            &self.tensors,
            Self::names(self.layer, attention)?,
            capacity,
            budget,
        )
    }
}

#[cfg(test)]
impl BackboneHcWeights<'_> {
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.tensors.visit(prefix, f);
    }
}
