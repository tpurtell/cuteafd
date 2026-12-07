//! Mounted RTX-native MXFP4 and K4 MUL1 EXL3 routed experts. Inputs remain BF16;
//! both native executors group device routes; every rank emits unweighted BF16
//! partials combined by the same Ergo coordinator kernel as Spark replies.
use super::operators::{Mxfp4Rank, RankRows, Reply};
use crate::shared::{
    experts::{
        exl3::{self, Exl3Weights, ergo::PackedLayer},
        fp8::Fp8Layer,
        layer::ExpertLayer,
        weight_layout,
    },
    memory::{
        Tag,
        device::{Allocation, Device},
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    ergo::{
        EXL3_GROUPED_ADDRESS_BYTES, Exl3Grouped, Exl3GroupedBatch, Mxfp4InputFormat,
        exl3_grouped_scratch_extents, exl3_grouped_workspace,
    },
    programs::Programs,
};
use cuteafd_loader::{
    OfficialV41Catalog,
    formats::fp8_experts::{ExpertFormat, Fp8ExpertTensors},
    placement::families::ergo::{local_exl3_load_bytes, local_mxfp4_workspace},
};
use std::ffi::c_void;

enum Backend<'a> {
    Mxfp4 {
        kernel: Mxfp4Rank<'a>,
        weights: Vec<Fp8Layer<'a>>,
        identity: Allocation<'a>,
        scratch: Allocation<'a>,
    },
    Exl3 {
        kernel: Exl3Grouped<'a>,
        weights: Vec<Exl3Weights<'a>>,
        addresses: Vec<Allocation<'a>>,
        _scratch: Allocation<'a>,
        scratch: [Buffer; 7],
        cta_limit: usize,
    },
}
pub(crate) struct LocalRank<'a> {
    device: Device<'a>,
    backend: Backend<'a>,
    partials: Allocation<'a>,
}
impl<'a> LocalRank<'a> {
    pub(crate) fn preload(
        programs: &Programs<'_>,
        device: Device<'_>,
        ranks: usize,
        capacity: usize,
        exl3: bool,
    ) -> Result<()> {
        device.run(|| {
            if exl3 {
                Exl3Grouped::load(programs, 4096 / ranks, capacity)?;
                return Ok(());
            }
            Mxfp4Rank::load(
                programs,
                4096 / ranks,
                Mxfp4InputFormat::Bf16,
                Reply::LOCAL,
                capacity,
            )?;
            Ok(())
        })
    }
    pub(crate) fn mount(
        programs: &'a Programs<'a>,
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        rank: usize,
        ranks: usize,
        layers: usize,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            layers > 0
                && layer_limit(layers)
                && matches!(ranks, 1 | 2)
                && rank < ranks
                && tensors.format() == ExpertFormat::Mxfp4,
            "Ergo native local expert geometry"
        );
        device.run(|| {
            let tensors = tensors.for_coordinator();
            let slicing = tensors.exact_slicing(ranks);
            let width = tensors.rank_width(ranks, rank, slicing)?;
            ensure!(width == 4096 / ranks, "Ergo local exact slice width");
            let range = (1..=layers).collect::<Vec<_>>();
            let regions = cuteafd_loader::serving_capacity::fp8_expert_regions(
                &tensors, &range, ranks, rank, slicing,
            )?;
            // One static packed arena for this independently retired local rank's weights.
            let arena = weight_layout::arena(device, "ergo-mxfp4-local", regions)?;
            let weights = range
                .iter()
                .map(|&layer| {
                    Fp8Layer::load_into(
                        device.library,
                        &tensors,
                        layer,
                        ranks,
                        rank,
                        slicing,
                        &arena,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let kernel = Mxfp4Rank::load(
                programs,
                width,
                Mxfp4InputFormat::Bf16,
                Reply::LOCAL,
                capacity,
            )?;
            let identity = Allocation::new(
                device,
                (capacity * 4).max(256),
                Tag::workspace("ergo/local-identity"),
            )?;
            let bytes = (0..u32::try_from(capacity)?)
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>();
            device.library.copy_h2d(identity.buffer, &bytes)?;
            let scratch = Allocation::new(
                device,
                kernel.scratch_bytes(),
                Tag::workspace("ergo/local-mxfp4-scratch"),
            )?;
            ensure!(
                identity.buffer.bytes + scratch.buffer.bytes
                    == local_mxfp4_workspace(width, capacity)?,
                "Ergo local native workspace differs from planner"
            );
            let partials = Allocation::new(
                device,
                capacity * 8 * 8192 * 2,
                Tag::transport("ergo/local-partials"),
            )?;
            Ok(Self {
                device,
                backend: Backend::Mxfp4 {
                    kernel,
                    weights,
                    identity,
                    scratch,
                },
                partials,
            })
        })
    }
    pub(crate) fn mount_exl3(
        programs: &'a Programs<'a>,
        device: Device<'a>,
        catalog: &OfficialV41Catalog,
        rank: usize,
        ranks: usize,
        layers: usize,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            layers > 0 && layer_limit(layers) && matches!(ranks, 1 | 2) && rank < ranks,
            "Ergo grouped EXL3 local geometry"
        );
        device.run(|| {
            let width = 4096 / ranks;
            let select = |layer| {
                if ranks == 1 {
                    ExpertLayer::BackboneFull { layer }
                } else {
                    ExpertLayer::BackboneTp2 { layer, rank }
                }
            };
            let selections = (1..=layers).map(select).collect::<Vec<_>>();
            let mut regions = exl3::regions(catalog, selections.iter().copied())?;
            // Address tables are immutable in the same single rank arena as
            // the packed planes, not new separately allocated tensors.
            for layer in 1..=layers {
                regions.push((
                    format!("grouped.addresses.{layer}"),
                    EXL3_GROUPED_ADDRESS_BYTES,
                ));
            }
            let arena = weight_layout::arena(device, "ergo-exl3-local", regions)?;
            let kernel = Exl3Grouped::load(programs, width, capacity)?;
            let (offsets, bytes) = exl3_grouped_workspace(width, capacity)?;
            let extents = exl3_grouped_scratch_extents(width, capacity)?;
            // Resident owners precede loading, so the measured allocation
            // chronology matches the planner's simultaneous Load envelope.
            let scratch_owner =
                Allocation::new(device, bytes, Tag::workspace("ergo/local-exl3-grouped"))?;
            let scratch = std::array::from_fn(|i| Buffer {
                // SAFETY: exact aligned preplanned disjoint regions.
                ptr: unsafe { scratch_owner.buffer.ptr.cast::<u8>().add(offsets[i]).cast() },
                bytes: extents[i],
                ..scratch_owner.buffer
            });
            let partials = Allocation::new(
                device,
                capacity * 8 * 8192 * 2,
                Tag::transport("ergo/local-partials"),
            )?;
            let mut weights = Vec::with_capacity(layers);
            let mut addresses = Vec::with_capacity(layers);
            for (layer, selected) in selections.into_iter().enumerate() {
                let plan = exl3::planned_residency(catalog, selected)?;
                let budget = Exl3Weights::plan(catalog, selected)?;
                let (pack, pinned, host) = local_exl3_load_bytes(catalog, &plan)?;
                ensure!(
                    (pack, pinned, host)
                        == (
                            budget.device_staging_bytes,
                            budget.pinned_host_bytes,
                            budget.read_scratch_bytes
                        ),
                    "Ergo local EXL3 mount staging differs from planner"
                );
                let w = Exl3Weights::load_into(
                    device.library,
                    catalog,
                    selected,
                    budget.peak_device_bytes()?,
                    &arena,
                )?;
                let packed = PackedLayer::bind(&w)?;
                let table = packed.grouped_addresses(width, device.id)?;
                let allocation = arena.view(
                    &format!("grouped.addresses.{}", layer + 1),
                    EXL3_GROUPED_ADDRESS_BYTES,
                )?;
                device.library.copy_h2d(allocation.buffer, &table)?;
                drop(packed);
                weights.push(w);
                addresses.push(allocation);
            }
            let cta_limit = device
                .library
                .sm_count()?
                .checked_mul(4)
                .context("Ergo grouped CTA limit overflow")?;
            Ok(Self {
                device,
                backend: Backend::Exl3 {
                    kernel,
                    weights,
                    addresses,
                    _scratch: scratch_owner,
                    scratch,
                    cta_limit,
                },
                partials,
            })
        })
    }
    pub(crate) fn layers(&self) -> usize {
        match &self.backend {
            Backend::Mxfp4 { weights, .. } => weights.len(),
            Backend::Exl3 { weights, .. } => weights.len(),
        }
    }
    pub(crate) fn output(&self) -> Buffer {
        self.partials.buffer
    }
    /// The `_live` twin a bucketed local-expert section needs and the package lacks.
    pub(crate) fn missing_live(&self) -> Option<String> {
        match &self.backend {
            Backend::Mxfp4 { kernel, .. } => kernel.missing_live(),
            Backend::Exl3 { kernel, .. } => kernel.missing_live(),
        }
    }
    /// Loads the local-expert `_live` twin once bucketed decode resolves active.
    pub(crate) fn bind_live(&mut self) -> Result<()> {
        match &mut self.backend {
            Backend::Mxfp4 { kernel, .. } => kernel.bind_live(),
            Backend::Exl3 { kernel, .. } => kernel.bind_live(),
        }
    }
    pub(crate) fn enqueue(
        &self,
        layer: usize,
        rows: usize,
        input: Buffer,
        ids: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let index = layer.checked_sub(1).context("Ergo local dense layer")?;
        self.device.run(|| unsafe {
            match &self.backend {
                Backend::Mxfp4 {
                    kernel,
                    weights,
                    identity,
                    scratch,
                } => kernel.launch(
                    weights
                        .get(index)
                        .context("Ergo local MXFP4 layer absent")?,
                    &RankRows {
                        rows,
                        x: input,
                        ids,
                        identity_map: identity.buffer,
                        partials: self.partials.buffer,
                        scratch: scratch.buffer,
                    },
                    stream,
                ),
                Backend::Exl3 {
                    kernel,
                    weights,
                    addresses,
                    scratch,
                    cta_limit,
                    ..
                } => {
                    // SAFETY: weights and sealed addresses are held by this
                    // owner, and captured graph/caller owns input/output lifetime.
                    ensure!(index < weights.len(), "Ergo local EXL3 layer absent");
                    kernel.launch_live(
                        &Exl3GroupedBatch {
                            rows,
                            cta_limit: *cta_limit,
                            x: input,
                            ids,
                            addresses: addresses[index].buffer,
                            scratch: *scratch,
                            out: self.partials.buffer,
                        },
                        super::live_rows::current(),
                        stream,
                    )
                }
            }
        })
    }
}
fn layer_limit(layers: usize) -> bool {
    layers <= 63
}
