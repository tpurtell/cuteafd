//! NemoChonk routed MXFP4 expert execution (`W4A8` ungated `clamped_relu2` in latent space).
//!
//! Trunk routed sublayers (`layers.{sublayer}.experts.{e}.w{1,2}.*`) run through
//! the shared `Whole<'a>` RTX owner over `<libdir>/fp8/fp8-nemochonk_{nano,flash}/tp1`.
//! Native MTP routed experts (`mtp_layers.0.experts.{e}.w{1,2}.*`, logical layer
//! `cfg.n_layers`) share the same compiled MXFP4 package with their own weight arena,
//! scratch, and completion fence (`MtpExperts<'a>`).
use crate::shared::{
    experts::{
        fp8::{self, Fp8Experts, Fp8Modules, Fp8Weights},
        rtx::{whole::Whole, ExpertInput, Routes, RtxExpertLayer},
    },
    memory::{
        device::{copy_device_ordered, Allocation, Device, DeviceOwner},
        Tag,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_placement::formats::fp8_experts::{ExpertFormat, Fp8ExpertTensors};
use std::{
    ffi::c_void,
    path::{Path, PathBuf},
};

/// Resolve `<libdir>/fp8/fp8-nemochonk_{nano,flash}/tp<tp>` for the process expert geometry.
pub fn package_directory(native_lib: &Path, tp: usize) -> PathBuf {
    fp8::package_directory(native_lib, tp, ExpertFormat::Mxfp4)
}

/// Preload the compiled MXFP4 expert package inside `InventoryPhase::PreWeight` so
/// its CUDA module footprint is captured in the pre-weight sample.
pub fn preload_modules(native_lib: &Path, tp: usize) -> Result<Fp8Modules> {
    let dir = package_directory(native_lib, tp);
    let policy = cuteafd_loader_plan::plan::fp8_prefill::Policy::from_env()
        .map_err(anyhow::Error::msg)?;
    Fp8Modules::load(&dir, None, &policy)
        .with_context(|| format!("preloading NemoChonk MXFP4 expert package {}", dir.display()))
}

/// Native 1-layer MTP MXFP4 routed experts (`mtp_layers.0.experts.*`, layer `cfg.n_layers`).
pub struct MtpExperts<'a> {
    device: Device<'a>,
    layer: usize,
    latent_dim: usize,
    max_rows: usize,
    workspace_bytes: usize,
    experts: DeviceOwner<'a, Fp8Experts<'a>>,
    output: Allocation<'a>,
}

impl<'a> MtpExperts<'a> {
    /// Static package metadata query returning exact `scratch_bytes + output_bytes`
    /// with zero CUDA allocations, for exact placement admission before weight loading.
    pub fn plan_workspace_bytes(
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        layer: usize,
        max_rows: usize,
    ) -> Result<u64> {
        ensure!(max_rows > 0, "NemoChonk MTP experts require positive max_rows");
        ensure!(tensors.has_layer(layer), "NemoChonk checkpoint lacks MTP expert layer {layer}");
        let dir = package_directory(native_lib, 1);
        let layer_tensors = tensors.for_coordinator().for_layer_metadata(layer)?;
        let (dir, _slicing) = fp8::exact_layout(&dir, &layer_tensors, 1, 0);
        // SAFETY: only trusted generated native packages are accepted by the service.
        let metadata = unsafe { cuteafd_ffi::fp8_moe::Fp8MoeMetadata::read(&dir) }
            .with_context(|| format!("reading NemoChonk MTP MXFP4 metadata {}", dir.display()))?;
        let (_, _, workspace_bytes) = cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace(
            metadata.scratch_for(max_rows)?,
            tensors.shape().hidden,
            max_rows,
        )?;
        Ok(u64::try_from(workspace_bytes)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layer: usize,
        max_rows: usize,
        budget: usize,
        preloaded: Option<Fp8Modules>,
    ) -> Result<Self> {
        ensure!(max_rows > 0, "NemoChonk MTP experts require positive max_rows");
        ensure!(tensors.has_layer(layer), "NemoChonk checkpoint lacks MTP expert layer {layer}");
        let latent_dim = tensors.shape().hidden;
        let output_bytes = max_rows
            .checked_mul(latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk MTP expert output bytes overflow")?;
        let layer_tensors = tensors.for_coordinator().for_layer_metadata(layer)?;
        let (dir, _slicing) = fp8::exact_layout(directory, &layer_tensors, 1, 0);
        let experts = device.own(|| -> Result<Fp8Experts<'a>> {
            let weights = Fp8Weights::load_with_modules(
                device.library,
                &layer_tensors,
                &dir,
                None,
                &[layer],
                1,
                0,
                max_rows,
                budget.saturating_sub(output_bytes),
                preloaded,
            )?;
            ensure!(
                !weights.wire_input(),
                "NemoChonk coordinator MTP MXFP4 package must take BF16 latent inputs"
            );
            Fp8Experts::from_shared(device.library, weights, max_rows)
        })?;
        let scratch_bytes = experts.scratch_bytes();
        let workspace_bytes = scratch_bytes
            .checked_add(output_bytes)
            .context("NemoChonk MTP expert workspace overflow")?;
        let output = Allocation::new(
            device,
            output_bytes,
            Tag::drafter_workspace("nemochonk.mtp.experts.output"),
        )?;
        Ok(Self {
            device,
            layer,
            latent_dim,
            max_rows,
            workspace_bytes,
            experts,
            output,
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    /// Execute `mtp_layers.0` routed experts for `rows` latent rows into `latent_out` (`BF16 [rows, latent]`).
    ///
    /// # Safety
    /// `latent_in`, `ids`, `weights`, and `latent_out` are valid non-overlapping device buffers
    /// on `stream`'s device retained through stream completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_routed(
        &mut self,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "NemoChonk MTP expert rows {rows} outside 1..={}",
            self.max_rows
        );
        let bytes = rows
            .checked_mul(self.latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk MTP expert output extent overflow")?;
        ensure!(
            latent_in.bytes >= bytes && latent_out.bytes >= bytes,
            "NemoChonk MTP expert latent buffer smaller than {bytes} B"
        );
        self.device.run(|| {
            // SAFETY: caller upholds retained operand buffers and stream serialization.
            unsafe {
                self.experts.run(
                    0,
                    rows,
                    latent_in.ptr,
                    ids.ptr,
                    weights.ptr,
                    self.output.buffer.ptr,
                    stream,
                )?;
                let src = Buffer { bytes, ..self.output.buffer };
                let dst = Buffer { bytes, ..latent_out };
                copy_device_ordered(self.device.library, dst, src, bytes, stream)
            }
        })
    }
}

/// Onboarded RTX routed MXFP4 expert owners for trunk MoE blocks and optional MTP layer 0.
pub struct RoutedExperts<'a> {
    pub trunk: Option<Whole<'a>>,
    pub mtp: Option<MtpExperts<'a>>,
}

impl<'a> RoutedExperts<'a> {
    /// Static package metadata query returning exact `scratch_bytes + output_bytes`
    /// for onboarded trunk routed layers (`Whole::plan`), with zero CUDA allocations.
    pub fn plan_trunk_workspace_bytes(
        device: i32,
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        sublayers: &[usize],
        max_rows: usize,
    ) -> Result<u64> {
        let dir = package_directory(native_lib, 1);
        let plan = Whole::plan(device, tensors, &dir, sublayers, max_rows)?;
        Ok(u64::try_from(plan.workspace_bytes)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk(
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        sublayers: Vec<usize>,
        max_rows: usize,
        budget: usize,
        preloaded: Option<Fp8Modules>,
    ) -> Result<Whole<'a>> {
        let dir = package_directory(native_lib, 1);
        let whole = Whole::load_with_modules(device, tensors, &dir, sublayers, max_rows, budget, preloaded)?;
        ensure!(
            !whole.uses_fp8_input(),
            "NemoChonk coordinator RTX MXFP4 package must accept BF16 latent activations"
        );
        Ok(whole)
    }

    pub fn has_trunk(&self, sublayer: usize) -> bool {
        self.trunk
            .as_ref()
            .is_some_and(|w| w.layers().binary_search(&sublayer).is_ok())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn trunk_workspace_bytes(&self) -> usize {
        self.trunk.as_ref().map_or(0, |w| w.workspace_bytes())
    }

    pub fn mtp_workspace_bytes(&self) -> usize {
        self.mtp.as_ref().map_or(0, MtpExperts::workspace_bytes)
    }

    pub fn validate_trunk(&self, required_sublayers: &[usize]) -> Result<()> {
        for &sublayer in required_sublayers {
            ensure!(
                self.has_trunk(sublayer),
                "NemoChonk routed MXFP4 sublayer {sublayer} has no RTX expert owner"
            );
        }
        Ok(())
    }

    /// Execute onboarded trunk routed MXFP4 experts for consolidated `sublayer`.
    ///
    /// # Safety
    /// All operand buffers are live on `stream`'s device and retained until stream drain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_trunk(
        &mut self,
        sublayer: usize,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let whole = self
            .trunk
            .as_mut()
            .with_context(|| format!("NemoChonk trunk routed sublayer {sublayer} not onboarded"))?;
        unsafe {
            whole.enqueue_routed(
                sublayer,
                rows,
                ExpertInput::Bf16(latent_in.ptr),
                Routes {
                    ids: ids.ptr,
                    weights: weights.ptr,
                },
                latent_out.ptr,
                stream,
                &mut || {},
            )
        }
    }

    /// Execute onboarded MTP routed MXFP4 experts (`mtp_layers.0`).
    ///
    /// # Safety
    /// All operand buffers are live on `stream`'s device and retained until stream drain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_mtp(
        &mut self,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let mtp = self
            .mtp
            .as_mut()
            .context("NemoChonk MTP routed experts not mounted")?;
        unsafe { mtp.enqueue_routed(rows, latent_in, ids, weights, latent_out, stream) }
    }
}
