//! Official checkpoint storage and fixed RTX/Spark-TP4 placement contracts.
use crate::{
    read_official_v41_config, read_safetensors_metadata, OfficialV41Config,
    SafetensorsTensorMetadata,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

thread_local! {
    static PROJECTION_READ_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn projection_read(file: &impl crate::expert_reader::PositionedRead, destination: &mut [u8], offset: u64) -> std::io::Result<()> {
    file.read_exact_at(destination, offset)?;
    PROJECTION_READ_BYTES.with(|counter| counter.set(counter.get().saturating_add(destination.len())));
    Ok(())
}

#[derive(Debug, thiserror::Error)]
#[error("--dspark requires bundled dSpark tensors in the checkpoint")]
pub struct MissingBundledDspark;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V41TensorPlacement {
    CoordinatorRtx,
    HostMappedEngram,
    /// Every Spark holds one intermediate-dimension quarter of every backbone expert.
    BackboneExpertTp4 {
        layer: usize,
        expert: usize,
        axis: usize,
    },
    /// Packed EXL3 projection; rotations and unequal aligned TP slices require
    /// the projection descriptor rather than the native FP4 slicing rule.
    BackboneExl3,
    /// Per-tensor NVFP4 metadata replicated to every TP rank (global weight
    /// scale and activation scale). Small enough to read whole.
    BackboneExpertReplicated {
        layer: usize,
        expert: usize,
    },
}

#[derive(Debug, Clone)]
pub struct V41Tensor {
    pub shard: String,
    pub metadata: SafetensorsTensorMetadata,
    pub placement: V41TensorPlacement,
}

/// Routed-expert extents every expert path reads, independent of the model
/// family's full configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedExpertShape {
    /// Layer id bound; routed experts live in `first_layer..layers` (earlier
    /// layers are dense).
    pub layers: usize,
    pub first_layer: usize,
    pub experts: usize,
    pub topk: usize,
    pub hidden: usize,
    pub intermediate: usize,
    /// MTP draft stages and their routed experts (0 when the draft is dense).
    pub draft_stages: usize,
    pub draft_experts: usize,
    /// Routed-expert activation / SwiGLU clamp class.
    pub activation: cuteafd_core::ExpertActivation,
}

impl RoutedExpertShape {
    /// Routed-expert layers of the target model (`RTX_EXPERT_LAYERS=all`).
    /// Drafter and MTP stages are not part of this extent.
    pub fn routed_layers(&self) -> usize {
        self.layers.saturating_sub(self.first_layer)
    }

    pub(crate) fn of_v41(config: &OfficialV41Config) -> Self {
        let text = config.text();
        Self {
            layers: text.num_hidden_layers,
            first_layer: 0,
            experts: text.n_routed_experts,
            topk: text.num_experts_per_tok,
            hidden: text.hidden_size,
            intermediate: text.moe_intermediate_size,
            draft_stages: text.num_nextn_predict_layers,
            draft_experts: text.dspark_n_routed_experts,
            activation: cuteafd_core::ExpertActivation::SiluClamp10,
        }
    }

    pub fn geometry(&self) -> Result<cuteafd_core::ExpertGeometry> {
        let narrow = |value: usize| u32::try_from(value).context("routed expert extent overflow");
        Ok(cuteafd_core::ExpertGeometry {
            hidden: narrow(self.hidden)?,
            experts: narrow(self.experts)?,
            topk: narrow(self.topk)?,
            intermediate: narrow(self.intermediate)?,
            layers: narrow(self.layers)?,
            activation: self.activation,
        })
    }
}

#[derive(Debug)]
pub struct OfficialV41Catalog {
    source: CatalogSource,
    reader: crate::expert_reader::ExpertReader,
    format: crate::plan::checkpoint::CheckpointFormat,
    /// The strict V4.1 contract; `None` for other families, which only expose
    /// their routed experts through this catalog.
    config: Option<OfficialV41Config>,
    experts: RoutedExpertShape,
    snapshot: PathBuf,
    tensors: Vec<V41Tensor>,
    exl3: Option<crate::V41Exl3Manifest>,
    exl3_arena_bytes: std::sync::Mutex<BTreeMap<(usize, usize), Vec<u64>>>,
    nvfp4: Option<crate::V41Nvfp4Contract>,
    fp8: Option<crate::formats::fp8_experts::Fp8ExpertTensors>,
}

/// A selected catalog can never fall back to an unselected disk inventory.
#[derive(Debug, Default)]
enum CatalogSource {
    #[default]
    Legacy,
    Selected(crate::plan::checkpoint::CheckpointView),
}

/// Bounded range reads for a validated, unsharded coordinator tensor.
pub struct V41CoordinatorTensorReader {
    file: File,
    offset: u64,
    bytes: u64,
}
impl V41CoordinatorTensorReader {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn read_into(&self, offset: u64, destination: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let end = offset
            .checked_add(u64::try_from(destination.len())?)
            .context("coordinator tensor read extent overflow")?;
        ensure!(
            end <= self.bytes,
            "coordinator tensor range exceeds payload"
        );
        self.file.read_exact_at(
            destination,
            self.offset
                .checked_add(offset)
                .context("coordinator tensor file offset overflow")?,
        )?;
        Ok(())
    }
}

impl OfficialV41Catalog {
    /// Transport tests use miniature payloads, never a serving admission contract.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn exlr8_transport_fixture(snapshot: &Path, experts: RoutedExpertShape) -> Self {
        Self { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::Exlr8,
            config: None, experts, snapshot: snapshot.into(), tensors: Vec::new(),
            exl3: None, nvfp4: None, fp8: None }
    }

    pub(super) fn has_indexed_tensor(&self, name: &str) -> bool {
        match &self.source {
            CatalogSource::Selected(view) => view.weight_map().is_some_and(|map| map.contains_key(name)),
            CatalogSource::Legacy => false,
        }
    }

    pub(crate) fn shard_file(&self, shard: &str) -> std::io::Result<crate::expert_reader::ShardFile> {
        if let Some(fp8) = &self.fp8 { return fp8.shard_file(shard); }
        self.reader.open(&self.snapshot.join(shard))
    }

    /// Release loader-only handles and I/O workers after every staging read has joined.
    pub fn finish_expert_reads(&self) {
        self.reader.clear();
        if let Some(fp8) = &self.fp8 { fp8.finish_reads(); }
    }

    fn inventory(&self) -> Result<crate::plan::Checkpoint> {
        match &self.source {
            CatalogSource::Selected(view) => crate::plan::Checkpoint::inventory_view(view),
            CatalogSource::Legacy => crate::plan::Checkpoint::inventory(&self.snapshot),
        }
    }

    /// Resolve bundled dSpark from the checkpoint's own spec and catalog, not its family name.
    pub fn bundled_dspark_ownership(&self, requested: bool) -> Result<crate::plan::spec::DraftOwnership> {
        use crate::plan::{spec::{DraftOwnership, SpeculatorSpec}, Component};
        if !requested { return Ok(DraftOwnership::None); }
        let checkpoint = self.inventory()?;
        let family = crate::plan::family::detect(&checkpoint).context("catalog family")?;
        let model = family.open(&checkpoint)?;
        let bundled = matches!(model.spec().speculator,
            Some(SpeculatorSpec::BundledDspark { .. } | SpeculatorSpec::Dspark { .. }))
            && self.tensors.iter().any(|tensor| family.classify(model.spec(), &tensor.metadata.name)
                .is_some_and(|role| role.component == Component::Speculator));
        if !bundled { return Err(MissingBundledDspark.into()); }
        Ok(DraftOwnership::BundledDspark)
    }

    /// Restrict the coordinator catalog to the selected checkpoint drafter.
    /// Spark workers always select `None`: bundled draft experts are local.
    pub fn select_draft(&mut self, ownership: crate::plan::spec::DraftOwnership) -> Result<()> {
        self.exl3_arena_bytes.get_mut().expect("catalog arena cache poisoned").clear();
        if self.pmul1x().is_some() {
            ensure!(!ownership.uses_checkpoint(), "Kimi PMUL1x has no bundled draft experts");
            return Ok(());
        }
        if self.format == crate::plan::checkpoint::CheckpointFormat::Exlr8 {
            ensure!(!ownership.uses_checkpoint(), "EXLR8 MTP drafter not wired; use the default GLM DFlash2 external drafter");
            self.experts.draft_stages = 0;
            self.experts.draft_experts = 0;
            return Ok(());
        }
        if ownership.uses_checkpoint() { return Ok(()); }
        let checkpoint = self.inventory()?;
        let family = crate::plan::family::detect(&checkpoint).context("catalog family")?;
        let model = family.open(&checkpoint)?;
        let keep = |name: &str| family.classify(model.spec(), name)
            .is_none_or(|role| ownership.includes(role.component));
        self.tensors.retain(|tensor| keep(&tensor.metadata.name));
        if let Some(manifest) = &mut self.exl3 {
            manifest.projections.retain(|name, _| keep(name));
            manifest.experts.draft_stages = 0;
            manifest.experts.draft_experts = 0;
        }
        self.experts.draft_stages = 0;
        self.experts.draft_experts = 0;
        if let Some(tensors) = &mut self.fp8 { tensors.retain_backbone(); }
        Ok(())
    }

    pub fn format(&self) -> crate::plan::checkpoint::CheckpointFormat { self.format }

    pub fn pmul1x(&self) -> Option<&crate::plan::exlr8::pmul1x::Pmul1xCatalog> {
        self.selected_view().and_then(|view| view.opened_pmul1x())
    }

    pub fn exlr8_codec(&self) -> Option<crate::plan::checkpoint::Exlr8Codec> {
        use crate::plan::checkpoint::{CheckpointFormat, Exlr8Codec};
        if self.format == CheckpointFormat::Exlr8 { Some(Exlr8Codec::E4m3V2) }
        else { self.selected_view().and_then(|view| view.hybrid_codec()) }
    }

    /// Package-fixed MXFP4 scale layout. Other native families retain UE8M0
    /// until their packages adopt the same checked transform.
    pub fn mxfp4_scale_codes(&self) -> bool { self.config.is_some() }

    pub fn exl3(&self) -> Option<&crate::V41Exl3Manifest> {
        self.exl3.as_ref()
    }

    /// Private catalog headers are immutable between explicit draft selections.
    /// Reuse each layer's validated rank costs across admission candidates.
    pub(crate) fn exl3_spark_arena_bytes(&self, layer: usize, world: usize) -> Result<Vec<u64>> {
        let mut cache = self.exl3_arena_bytes.lock().expect("catalog arena cache poisoned");
        if let Some(bytes) = cache.get(&(layer, world)) { return Ok(bytes.clone()); }
        let manifest = self.exl3().context("Spark EXL3 budget needs EXL3 headers")?;
        let bytes = manifest.resident_arena_bytes_all_ranks(crate::V41Exl3Layer::Backbone(layer), world, true)?;
        cache.insert((layer, world), bytes.clone());
        Ok(bytes)
    }

    /// The checkpoint's own FP8 routed experts (E4M3 + FP32 128x128 block
    /// scales), served without re-quantization by the `fp8` family.
    pub fn fp8(&self) -> Option<&crate::formats::fp8_experts::Fp8ExpertTensors> {
        self.fp8.as_ref()
    }
    /// Validated ModelOpt NVFP4 expert contract, when the checkpoint has one.
    pub fn nvfp4(&self) -> Option<&crate::V41Nvfp4Contract> {
        self.nvfp4.as_ref()
    }
    pub fn coordinator_tensor_reader(&self, name: &str) -> Result<V41CoordinatorTensorReader> {
        let tensor = self.tensor(name)?;
        ensure!(
            matches!(tensor.placement, V41TensorPlacement::CoordinatorRtx),
            "only unsharded RTX tensors support coordinator range reads"
        );
        Ok(V41CoordinatorTensorReader {
            file: File::open(self.snapshot.join(&tensor.shard))?,
            offset: tensor.metadata.byte_offset,
            bytes: tensor.metadata.byte_length,
        })
    }
    /// The V4.1 configuration. Catalogs of other families carry only their
    /// routed experts; V4.1-only callers never receive one.
    pub fn config(&self) -> &OfficialV41Config {
        self.config
            .as_ref()
            .expect("only DeepSeek V4.1 catalogs carry the official configuration")
    }
    pub fn routed_experts(&self) -> &RoutedExpertShape {
        &self.experts
    }
    pub fn selected_view(&self) -> Option<&crate::plan::checkpoint::CheckpointView> {
        match &self.source { CatalogSource::Selected(view) => Some(view), CatalogSource::Legacy => None }
    }

    pub fn snapshot(&self) -> &Path {
        &self.snapshot
    }
    pub fn tensors(&self) -> &[V41Tensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Result<&V41Tensor> {
        let index = self
            .tensors
            .binary_search_by(|tensor| tensor.metadata.name.as_str().cmp(name))
            .map_err(|_| anyhow::anyhow!("unknown official tensor {name}"))?;
        Ok(&self.tensors[index])
    }

    /// Count bytes delivered by positioned projection reads on this thread.
    /// This measures requested storage I/O even when the OS serves a cached page,
    /// not block-device traffic. Reader threads must each enter their own scope.
    pub fn count_storage_reads<T>(read: impl FnOnce() -> Result<T>) -> Result<(T, usize)> {
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) { PROJECTION_READ_BYTES.with(|counter| counter.set(self.0)); }
        }
        let _restore = Restore(PROJECTION_READ_BYTES.with(|counter| counter.replace(0)));
        let value = read()?;
        Ok((value, PROJECTION_READ_BYTES.with(|counter| counter.get())))
    }

    /// One complete physical projection read, counted at the I/O boundary.
    /// TP2 callers validate that the union of their slices covers this extent.
    pub fn read_projection_once(&self, name: &str, destination: &mut [u8]) -> Result<usize> {
        let tensor = self.tensor(name)?;
        let bytes = usize::try_from(tensor.metadata.byte_length)?;
        ensure!(destination.len() == bytes, "projection staging size mismatch for {name}");
        projection_read(&self.shard_file(&tensor.shard)?, destination, tensor.metadata.byte_offset)
            .with_context(|| format!("shared TP2 projection read {name}"))?;
        Ok(bytes)
    }

    /// Shape of one native TP2 slice, suitable for a pitched H2D copy from a
    /// complete physical projection without a second host-side packed copy.
    pub fn backbone_tp2_slice(&self, name: &str, rank: usize) -> Result<crate::V41Exl3TensorSlice> {
        let tensor = self.tensor(name)?;
        ensure!(rank < 2, "invalid TP2 rank");
        let axis = match tensor.placement {
            V41TensorPlacement::BackboneExpertTp4 { axis, .. } => axis,
            V41TensorPlacement::CoordinatorRtx if name.starts_with("mtp.") && name.contains(".ffn.experts.") => usize::from(name.contains(".w2.")),
            _ => anyhow::bail!("TP2 slice requires a native routed projection"),
        };
        let bytes = usize::try_from(tensor.metadata.byte_length)?;
        ensure!(bytes % 2 == 0, "uneven TP2 projection bytes");
        let slice = if axis == 0 {
            crate::V41Exl3TensorSlice { rows: 1, source_row_bytes: bytes,
                column_start_bytes: rank * (bytes / 2), selected_row_bytes: bytes / 2 }
        } else {
            ensure!(axis == 1 && tensor.metadata.shape.len() == 2, "invalid TP2 projection axis");
            let rows = tensor.metadata.shape[0];
            ensure!(rows > 0 && bytes % rows == 0 && (bytes / rows) % 2 == 0,
                "uneven TP2 projection rows");
            crate::V41Exl3TensorSlice { rows, source_row_bytes: bytes / rows,
                column_start_bytes: rank * (bytes / rows / 2), selected_row_bytes: bytes / rows / 2 }
        };
        Ok(slice)
    }

    pub fn device_tensor_bytes(&self, name: &str, spark_rank: Option<usize>) -> Result<u64> {
        let tensor = self.tensor(name)?;
        match tensor.placement {
            V41TensorPlacement::BackboneExl3 => {
                let rank = spark_rank.context("EXL3 backbone requires a Spark rank")?;
                self.exl3_tensor_bytes(name, 4, rank)
            }
            V41TensorPlacement::HostMappedEngram => {
                anyhow::bail!("engram tables must be mapped, not eagerly loaded")
            }
            V41TensorPlacement::CoordinatorRtx => {
                ensure!(
                    spark_rank.is_none(),
                    "RTX tensor {name} cannot be loaded as a Spark shard"
                );
                Ok(tensor.metadata.byte_length)
            }
            V41TensorPlacement::BackboneExpertTp4 { .. } => {
                ensure!(
                    spark_rank.is_some_and(|rank| rank < 4),
                    "backbone expert {name} requires a Spark TP rank in 0..4"
                );
                Ok(tensor.metadata.byte_length / 4)
            }
            V41TensorPlacement::BackboneExpertReplicated { .. } => Ok(tensor.metadata.byte_length),
        }
    }

    /// Read the selected physical tensor/shard into caller-owned staging memory.
    /// Column-sharded W2 uses bounded scratch to coalesce file reads, then packs rows.
    pub fn read_device_tensor_into(
        &self,
        name: &str,
        spark_rank: Option<usize>,
        dst: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<usize> {
        if matches!(self.tensor(name)?.placement, V41TensorPlacement::BackboneExl3) {
            return self.read_exl3_tensor_into(name, 4,
                spark_rank.context("EXL3 backbone requires a Spark rank")?, dst, scratch);
        }
        if let V41TensorPlacement::BackboneExpertReplicated { .. } = self.tensor(name)?.placement {
            let bytes = usize::try_from(self.tensor(name)?.metadata.byte_length)?;
            ensure!(
                dst.len() >= bytes,
                "replicated expert scalar {name} needs {bytes} bytes"
            );
            let tensor = self.tensor(name)?;
            self.shard_file(&tensor.shard)?
                .read_exact_at(&mut dst[..bytes], tensor.metadata.byte_offset)
                .with_context(|| format!("staging replicated expert scalar {name}"))?;
            return Ok(bytes);
        }
        let bytes = usize::try_from(self.device_tensor_bytes(name, spark_rank)?)?;
        let axis = match self.tensor(name)?.placement {
            V41TensorPlacement::BackboneExpertTp4 { axis, .. } => Some(axis),
            _ => None,
        };
        self.read_tensor_partition(name, spark_rank, 4, axis, bytes, dst, scratch)
    }

    pub(crate) fn read_backbone_tp2_into(
        &self, name: &str, rank: usize, dst: &mut [u8], scratch: &mut [u8],
    ) -> Result<usize> {
        let tensor = self.tensor(name)?;
        if name.starts_with("mtp.") && name.contains(".ffn.experts.") {
            return self.read_coordinator_tp2_into(name, usize::from(name.contains(".w2.")), rank, dst, scratch);
        }
        ensure!(rank < 2 && matches!(tensor.placement, V41TensorPlacement::BackboneExpertTp4 { .. }),
            "TP2 read requires a backbone expert and rank in 0..2");
        let bytes = usize::try_from(tensor.metadata.byte_length / 2)?;
        let V41TensorPlacement::BackboneExpertTp4 { axis, .. } = tensor.placement else { unreachable!() };
        self.read_tensor_partition(name, Some(rank), 2, Some(axis), bytes, dst, scratch)
    }

    /// Read a row or column half of an ordinary coordinator matrix. Shapes and
    /// dtype remain native; column reads use caller-owned full-row scratch.
    pub fn read_coordinator_tp2_into(&self, name: &str, axis: usize, rank: usize,
        dst: &mut [u8], scratch: &mut [u8]) -> Result<usize> {
        let tensor = self.tensor(name)?;
        ensure!(matches!(tensor.placement, V41TensorPlacement::CoordinatorRtx)
            && tensor.metadata.shape.len() == 2 && axis < 2 && rank < 2,
            "TP2 coordinator reads require a matrix, axis 0/1, and rank 0/1");
        ensure!(tensor.metadata.shape[axis] % 2 == 0 && tensor.metadata.byte_length % 2 == 0,
            "coordinator matrix cannot be divided in half");
        let bytes = usize::try_from(tensor.metadata.byte_length / 2)?;
        self.read_tensor_partition(name, Some(rank), 2, Some(axis), bytes, dst, scratch)
    }

    fn read_tensor_partition(
        &self, name: &str, spark_rank: Option<usize>, partitions: usize, axis: Option<usize>, bytes: usize,
        dst: &mut [u8], scratch: &mut [u8],
    ) -> Result<usize> {
        ensure!(
            dst.len() >= bytes,
            "tensor staging buffer for {name} needs {bytes} bytes"
        );
        let tensor = self.tensor(name)?;
        let metadata = &tensor.metadata;
        let file = self.shard_file(&tensor.shard)?;
        match axis {
            Some(0) => {
                let offset = metadata
                    .byte_offset
                    .checked_add(
                        (bytes as u64)
                            .checked_mul(spark_rank.unwrap() as u64)
                            .context("TP row offset overflow")?,
                    )
                    .context("TP file offset overflow")?;
                projection_read(&file, &mut dst[..bytes], offset)?;
            }
            Some(1) => {
                let rows = metadata.shape[0];
                let row_bytes = usize::try_from(metadata.byte_length / rows as u64)?;
                ensure!(
                    scratch.len() >= row_bytes,
                    "W2 scratch needs at least {row_bytes} bytes"
                );
                let shard_bytes = row_bytes / partitions;
                let column = spark_rank.unwrap() * shard_bytes;
                let rows_per_read = scratch.len() / row_bytes;
                for start in (0..rows).step_by(rows_per_read) {
                    let count = rows_per_read.min(rows - start);
                    let offset = metadata
                        .byte_offset
                        .checked_add(
                            (start as u64)
                                .checked_mul(row_bytes as u64)
                                .context("TP column row offset overflow")?,
                        )
                        .context("TP column file offset overflow")?;
                    projection_read(&file, &mut scratch[..count * row_bytes], offset)?;
                    for row in 0..count {
                        dst[(start + row) * shard_bytes..(start + row + 1) * shard_bytes].copy_from_slice(
                            &scratch[row * row_bytes + column..row * row_bytes + column + shard_bytes],
                        );
                    }
                }
            }
            None => {
                projection_read(&file, &mut dst[..bytes], metadata.byte_offset)?
            }
            _ => anyhow::bail!("unsupported device tensor placement"),
        }
        Ok(bytes)
    }

    /// Bytes of one Engram row as the row cache stores it (weight then scale),
    /// from the checkpoint's own headers: 264 for FP8, 144 for NVFP4.
    pub fn engram_row_bytes(&self) -> Result<usize> {
        let layer = *self.config().text().engram_layer_ids.first().context("checkpoint has no engram layer")?;
        if self.config().strided_engram() { return Ok(264); }
        ["weight", "scale"].iter().try_fold(0, |sum, suffix| {
            let metadata = &self.tensor(&format!("layers.{layer}.engram.embed.{suffix}"))?.metadata;
            ensure!(metadata.shape.len() == 2, "engram tensor {suffix} is not 2-D");
            Ok(sum + metadata.shape[1])
        })
    }

    /// # Safety
    /// Checkpoint files must remain immutable for the lifetime of the returned maps.
    pub unsafe fn map_engram(&self, layer: usize) -> Result<crate::EngramTable> {
        ensure!(
            self.config().text().engram_layer_ids.contains(&layer),
            "no engram table at layer {layer}"
        );
        let map = |suffix: &str| -> Result<crate::MappedTable> {
            let tensor = self.tensor(&format!("layers.{layer}.engram.embed.{suffix}"))?;
            let metadata = &tensor.metadata;
            ensure!(metadata.shape.len() == 2, "engram tensor {suffix} is not 2-D");
            // SAFETY: forwarded from this function's contract.
            let table = unsafe {
                crate::MappedTable::single(
                    &self.snapshot.join(&tensor.shard),
                    metadata.byte_offset,
                    metadata.shape[0] as u64,
                    // One byte per element for every engram encoding (FP8, UE8M0, packed NVFP4 bytes).
                    crate::RowFormat { dtype: metadata.dtype.clone(), width: metadata.shape[1], row_bytes: metadata.shape[1] },
                )?
            };
            table.name_stats(format!("engram.{layer}.{suffix}"));
            Ok(table)
        };
        if self.config().strided_engram() {
            let parts = self.config().engram_parts(layer).iter().map(|part| {
                let tensor = self.tensor(&part.tensor)?;
                Ok(crate::TablePart { path: self.snapshot.join(&tensor.shard),
                    offset: tensor.metadata.byte_offset, rows: part.rows as u64 })
            }).collect::<Result<Vec<_>>>()?;
            // SAFETY: forwarded from this function's immutable checkpoint contract.
            let table = unsafe { crate::MappedTable::open(&parts, crate::RowFormat::of(DType::U8, 264)?)? };
            table.name_stats(format!("engram.{layer}.strided"));
            return crate::EngramTable::new_strided(table);
        }
        crate::EngramTable::new(map("weight")?, map("scale")?)
    }

    /// Physical checkpoint bytes only; packing, caches and execution scratch are additional.
    pub fn storage_budget(&self) -> Result<V41StorageBudget> {
        let mut budget = V41StorageBudget::default();
        for tensor in &self.tensors {
            let bytes = tensor.metadata.byte_length;
            match tensor.placement {
                V41TensorPlacement::CoordinatorRtx => {
                    budget.coordinator_bytes = budget
                        .coordinator_bytes
                        .checked_add(bytes)
                        .context("RTX weight byte overflow")?;
                    if tensor.metadata.name.starts_with("mtp.") {
                        budget.dspark_bytes = budget
                            .dspark_bytes
                            .checked_add(bytes)
                            .context("dSpark weight byte overflow")?;
                    }
                }
                V41TensorPlacement::HostMappedEngram => {
                    budget.host_mapped_bytes = budget
                        .host_mapped_bytes
                        .checked_add(bytes)
                        .context("engram byte overflow")?;
                }
                V41TensorPlacement::BackboneExpertTp4 { .. } => {
                    ensure!(
                        bytes % 4 == 0,
                        "TP4 tensor byte count is not divisible by four"
                    );
                    budget.per_spark_bytes = budget
                        .per_spark_bytes
                        .checked_add(bytes / 4)
                        .context("Spark weight byte overflow")?;
                    for rank_bytes in &mut budget.spark_rank_bytes {
                        *rank_bytes = rank_bytes.checked_add(bytes / 4).context("Spark rank budget overflow")?;
                    }
                }
                V41TensorPlacement::BackboneExl3 => {
                    for rank in 0..4 {
                        budget.spark_rank_bytes[rank] = budget.spark_rank_bytes[rank]
                            .checked_add(self.exl3_tensor_bytes(&tensor.metadata.name, 4, rank)?)
                            .context("EXL3 Spark rank budget overflow")?;
                    }
                }
                V41TensorPlacement::BackboneExpertReplicated { .. } => {
                    for rank_bytes in &mut budget.spark_rank_bytes {
                        *rank_bytes = rank_bytes
                            .checked_add(bytes)
                            .context("replicated expert scalar budget overflow")?;
                    }
                }
            }
        }
        budget.per_spark_bytes = *budget.spark_rank_bytes.iter().max().unwrap();
        Ok(budget)
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct V41StorageBudget {
    pub coordinator_bytes: u64,
    /// Included in coordinator_bytes; shared embedding/output tensors are counted only once.
    pub dspark_bytes: u64,
    pub per_spark_bytes: u64,
    /// Exact per-rank bytes; per_spark_bytes is their maximum for legacy callers.
    pub spark_rank_bytes: [u64; 4],
    pub host_mapped_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct Template {
    pattern: String,
    axes: Vec<Vec<usize>>,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Debug, Clone)]
struct ExpectedTensor {
    dtype: DType,
    shape: Vec<usize>,
    bytes: u64,
}

fn expected_tensors() -> Result<BTreeMap<String, ExpectedTensor>> {
    let templates: Vec<Template> = serde_json::from_str(include_str!("official-v41-tensors.json"))?;
    let mut expected = BTreeMap::new();
    for template in templates {
        let dtype = DType::from_safetensors(&template.dtype);
        let width = match dtype {
            DType::Bf16 => 2,
            DType::F32 => 4,
            DType::F8E4M3 | DType::F8E8M0 | DType::I8 => 1,
            _ => anyhow::bail!("unsupported official tensor dtype {}", template.dtype),
        };
        let bytes = template
            .shape
            .iter()
            .try_fold(width, |n: u64, &dim| n.checked_mul(dim as u64))
            .context("tensor size overflow")?;
        let mut names = vec![template.pattern];
        for axis in template.axes {
            names = names
                .into_iter()
                .flat_map(|name| {
                    axis.iter()
                        .map(move |i| name.replacen("{}", &i.to_string(), 1))
                })
                .collect();
        }
        for name in names {
            ensure!(!name.contains("{}"), "incomplete tensor template {name}");
            ensure!(
                expected
                    .insert(
                        name.clone(),
                        ExpectedTensor {
                            dtype: dtype.clone(),
                            shape: template.shape.clone(),
                            bytes
                        }
                    )
                    .is_none(),
                "duplicate tensor template {name}"
            );
        }
    }
    ensure!(
        expected.len() == 96085,
        "incomplete official tensor contract"
    );
    Ok(expected)
}

/// NVFP4 backbone experts shard like native FP4 weights, except the
/// per-tensor FP32 global weight and activation scales, which replicate.
fn nvfp4_placement(name: &str) -> V41TensorPlacement {
    if name.ends_with(".weight_scale_2") || name.ends_with(".input_scale") {
        let parts: Vec<_> = name.split('.').collect();
        return V41TensorPlacement::BackboneExpertReplicated {
            layer: parts[1].parse().expect("validated NVFP4 layer"),
            expert: parts[4].parse().expect("validated NVFP4 expert"),
        };
    }
    placement(name)
}

fn placement(name: &str) -> V41TensorPlacement {
    // Keep the complete draft model local, including its distinct routed
    // experts. Decide this before applying any backbone offload rules.
    if name.starts_with("mtp.") {
        return V41TensorPlacement::CoordinatorRtx;
    }
    if name.contains(".engram.embed.") {
        return V41TensorPlacement::HostMappedEngram;
    }
    let parts: Vec<_> = name.split('.').collect();
    if parts.len() == 7 && parts[0] == "layers" && parts[2] == "ffn" && parts[3] == "experts" {
        V41TensorPlacement::BackboneExpertTp4 {
            layer: parts[1].parse().expect("validated official layer"),
            expert: parts[4].parse().expect("validated official expert"),
            axis: usize::from(parts[5] == "w2"),
        }
    } else {
        V41TensorPlacement::CoordinatorRtx
    }
}

pub fn read_official_v41_catalog(snapshot: &Path) -> Result<OfficialV41Catalog> {
    read_official_v41_role_catalog(snapshot, "full catalog", |_| true)
}

/// Official-format worker inventory, without opening coordinator-only shards.
pub fn read_official_v41_spark_catalog(snapshot: &Path, rank: usize, world: usize) -> Result<OfficialV41Catalog> {
    ensure!(rank < world, "Spark rank {rank} outside TP{world}");
    read_official_v41_role_catalog(snapshot, &format!("spark{rank} (TP{world})"),
        |name| name.starts_with("layers.") && name.contains(".ffn.experts."))
}

/// Official-format Engram-only header inventory, without opening expert or attention shards.
pub fn read_official_v41_engram_catalog(snapshot: &Path) -> Result<OfficialV41Catalog> {
    read_official_v41_role_catalog(snapshot, "engram", |name| name.contains(".engram.embed."))
}

/// Ergo Spark worker inventory: opens only routed-expert shards (`ReadRole::Spark`)
/// directly from `view`'s index so workers never touch or fail on coordinator shards.
pub fn read_ergo_spark_catalog_view(
    view: &crate::plan::checkpoint::CheckpointView,
    rank: usize,
    world: usize,
) -> Result<OfficialV41Catalog> {
    ensure!(
        rank < world && (1..=8).contains(&world),
        "Ergo Spark rank {rank} outside TP{world}"
    );
    let config = view.config()?;
    let shape = ergo_expert_shape(&config)?;
    let norm_name = format!(
        "layers.{}.feed_forward.expert_output_norm.scale",
        shape.first_layer
    );
    match config["quantization_config"]["quant_method"].as_str() {
        Some("mxfp4") => {
            ensure!(
                view.weight_map().is_some_and(|map| map.contains_key(&norm_name)),
                "Ergo Spark catalog requires indexed {norm_name}"
            );
            let fp8 = crate::formats::fp8_experts::Fp8ExpertTensors::read_ergo_spark_view(view, shape)?;
            let catalog = OfficialV41Catalog {
                source: CatalogSource::Selected(view.clone()),
                reader: Default::default(),
                exl3_arena_bytes: Default::default(),
                format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
                config: None,
                experts: shape,
                snapshot: view.snapshot().to_path_buf(),
                tensors: Vec::new(),
                exl3: None,
                nvfp4: None,
                fp8: Some(fp8),
            };
            ensure_ergo_mxfp4_format(&catalog)?;
            Ok(catalog)
        }
        Some("exl3") => {
            let role_cp = crate::plan::Checkpoint::open_view_for_spark_role(
                view,
                &format!("spark{rank} (TP{world})"),
                |name| {
                    crate::plan::families::ergo::is_exl3_routed_expert_tensor(name)
                        && hf_layer(name)
                            .is_some_and(|layer| (shape.first_layer..shape.layers).contains(&layer))
                },
            )?;
            ensure!(
                role_cp.weight_map.contains_key(&norm_name),
                "Ergo Spark catalog requires indexed {norm_name}"
            );
            let mut catalog = deepseek_v4_exl3_catalog_input_with_role(
                view.snapshot(),
                &role_cp.weight_map,
                shape,
                &[4, 5],
                Some(&role_cp),
                true,
            )?;
            let exl3 = catalog
                .exl3()
                .context("Ergo EXL3 Spark catalog missing EXL3 manifest")?;
            ensure!(
                exl3.codebook() == crate::Exl3Codebook::Mul1,
                "Ergo EXL3 routed experts require MUL1 codebook (found {})",
                exl3.codebook().marker()
            );
            catalog.source = CatalogSource::Selected(view.clone());
            Ok(catalog)
        }
        other => anyhow::bail!(
            "Ergo routed experts serve from native MXFP4 or EXL3 MUL1 checkpoints, found {other:?}"
        ),
    }
}

/// Inventory for a role that reads only the tensors `needed` selects. The
/// index is checked in full, but only shards holding a needed tensor are
/// opened and validated, so a host may omit the rest (e.g. the
/// coordinator-only Engram shards).
pub fn read_official_v41_role_catalog(snapshot: &Path, role: &str, needed: impl Fn(&str) -> bool)
    -> Result<OfficialV41Catalog> {
    let raw_config: serde_json::Value = crate::families::deepseek_v41::v41_exl3::read_json(&snapshot.join("config.json"), 1024 * 1024)?;
    ensure!(raw_config["quantization_config"]["quant_method"] != "exl3",
        "unsupported: EXL3 for DeepSeek V4/V4.1 Flash");
    let nvfp4 = crate::read_v41_nvfp4_contract(snapshot)?;
    let config = match &nvfp4 {
        Some(contract) => contract.config.clone(),
        None => read_official_v41_config(snapshot)?,
    };
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let mut bytes = Vec::new();
    File::open(crate::plan::checkpoint::index_path(snapshot)?)?
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= 64 * 1024 * 1024,
        "checkpoint index exceeds sixty-four MiB"
    );
    let index: Index = serde_json::from_slice(&bytes)?;
    let mut expected = expected_tensors()?;
    if config.strided_engram() {
        ensure!(nvfp4.is_none(), "strided FP8 engram requires native official quantization");
        for layer in &config.text().engram_layer_ids {
            let prefix = format!("layers.{layer}.engram.embed");
            let weight = expected.remove(&format!("{prefix}.weight")).context("missing engram weight")?;
            let scale = expected.remove(&format!("{prefix}.scale")).context("missing engram scale")?;
            let parts = config.engram_parts(*layer);
            ensure!(parts.iter().map(|part| part.rows).sum::<usize>() == weight.shape[0]
                && weight.bytes + scale.bytes == weight.shape[0] as u64 * 264, "invalid strided row count");
            for part in parts {
                expected.insert(part.tensor.clone(), ExpectedTensor {
                    dtype: DType::U8, shape: vec![part.rows, 264], bytes: part.rows as u64 * 264,
                });
            }
        }
    }
    if let Some(contract) = &nvfp4 {
        // ModelOpt NVFP4 replaces the two native routed-expert tensors with a
        // packed E2M1 payload, an E4M3 per-16 scale plane, a global weight
        // scale and an activation scale for W4A4. Draft experts keep the
        // native FP4 contract.
        apply_nvfp4_expert_contract(&mut expected, contract, config.text())?;
    }
    ensure!(
        index.weight_map.len() == expected.len(),
        "official tensor inventory count mismatch: expected {}, got {}",
        expected.len(),
        index.weight_map.len()
    );
    let mut allowed_shards: BTreeSet<String> = (1..=48u32)
        .map(|i| format!("model-{i:05}-of-00048.safetensors"))
        .collect();
    if config.strided_engram() {
        for layer in &config.text().engram_layer_ids {
            for (number, part) in config.engram_parts(*layer).iter().enumerate() {
                let shard = format!("engram-{layer:02}-part-{number:05}.safetensors");
                ensure!(index.weight_map.get(&part.tensor) == Some(&shard),
                    "strided part {} must be in {shard}", part.tensor);
                allowed_shards.insert(shard);
            }
        }
    }
    let shard_count = allowed_shards.len();
    let mut shards: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, shard) in &index.weight_map {
        ensure!(
            expected.contains_key(name),
            "unexpected checkpoint tensor {name}"
        );
        ensure!(
            allowed_shards.contains(shard),
            "unsupported checkpoint shard {shard}"
        );
        shards
            .entry(shard.clone())
            .or_default()
            .insert(name.clone());
    }
    ensure!(
        shards.len() == shard_count,
        "checkpoint requires all {shard_count} shards"
    );
    let mut tensors = Vec::with_capacity(expected.len());
    for (shard, names) in shards {
        let Some(first_needed) = names.iter().find(|name| needed(name)) else { continue };
        let path = snapshot.join(&shard);
        let metadata = read_safetensors_metadata(&path).with_context(|| format!(
            "role {role} needs tensor {first_needed} in shard {shard} at snapshot {}",
            snapshot.display()))?;
        ensure!(
            metadata.len() == names.len(),
            "index/header tensor count mismatch in {shard}"
        );
        let mut intervals = Vec::with_capacity(metadata.len());
        for tensor in metadata {
            ensure!(
                names.contains(&tensor.name),
                "tensor {} appears in unexpected shard {shard}",
                tensor.name
            );
            let spec = &expected[&tensor.name];
            validate_tensor(&tensor, spec)?;
            let target = if nvfp4.is_some() && tensor.name.starts_with("layers.")
                && tensor.name.contains(".ffn.experts.") {
                nvfp4_placement(&tensor.name)
            } else { placement(&tensor.name) };
            if let V41TensorPlacement::BackboneExpertTp4 { axis, .. } = target {
                ensure!(
                    tensor.shape[axis] % 4 == 0,
                    "TP4 axis cannot be divided for {}",
                    tensor.name
                );
            }
            intervals.push((
                tensor.byte_offset,
                tensor
                    .byte_offset
                    .checked_add(tensor.byte_length)
                    .context("tensor end overflow")?,
            ));
            tensors.push(V41Tensor {
                shard: shard.clone(),
                metadata: tensor,
                placement: target,
            });
        }
        intervals.sort_unstable();
        let mut header_len = [0u8; 8];
        File::open(&path)?.read_exact(&mut header_len)?;
        let mut cursor = u64::from_le_bytes(header_len)
            .checked_add(8)
            .context("header offset overflow")?;
        for (start, end) in intervals {
            ensure!(
                start == cursor,
                "overlap or gap in {shard} at byte {cursor}"
            );
            cursor = end;
        }
        ensure!(
            cursor == path.metadata()?.len(),
            "unindexed trailing bytes in {shard}"
        );
    }
    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        experts: RoutedExpertShape::of_v41(&config),
        config: Some(config),
        snapshot: snapshot.to_path_buf(),
        tensors,
        exl3: None,
        nvfp4,
        fp8: None,
    })
}

/// Opens the routed experts of any supported checkpoint: the strict V4.1
/// contract, or a DeepSeek V4 (Flash/Pro) checkpoint whose experts share the
/// V4.1 storage (packed FP4 in I8, E8M0 scales per 32 values).
pub fn read_expert_catalog_view(view: &crate::plan::checkpoint::CheckpointView) -> Result<OfficialV41Catalog> {
    if view.hybrid_codec().is_some() {
        return read_kimi_pmul_catalog(view);
    }
    let (checkpoint, validation) = crate::plan::Checkpoint::open_view_with_header_validation(view)?;
    expert_catalog_from_checkpoint(&checkpoint, &validation)
}

pub fn read_expert_catalog(snapshot: &Path) -> Result<OfficialV41Catalog> {
    let config = crate::plan::checkpoint::CheckpointView::select_config(snapshot, crate::plan::checkpoint::CoreView::Original)?;
    read_expert_catalog_with_checkpoint(snapshot, &config, None)
}

pub(crate) fn expert_catalog_from_checkpoint(checkpoint: &crate::plan::Checkpoint,
    validation: &Result<(), String>) -> Result<OfficialV41Catalog> {
    if checkpoint.config["quantization_config"]["quant_method"] == "exl3"
        || crate::families::ling3::Ling3Config::detect(&checkpoint.config) {
        validation.as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
        ensure!(checkpoint.missing_shards.is_empty(), "expert catalog needs readable shards: {:?}", checkpoint.missing_shards);
    }
    let mut catalog = read_expert_catalog_with_checkpoint(&checkpoint.snapshot, &checkpoint.config, Some(checkpoint))?;
    if let Some(view) = &checkpoint.view { catalog.source = CatalogSource::Selected(view.clone()); }
    Ok(catalog)
}

fn read_expert_catalog_with_checkpoint(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    if crate::families::ernie55_flash::Ernie55FlashConfig::detect(config) {
        let cfg = crate::families::ernie55_flash::Ernie55FlashConfig::from_hf(config)?;
        ensure!(config["quantization_config"]["quant_method"] == "exl3",
            "ERNIE target experts require native EXL3 MUL1");
        let shape = RoutedExpertShape { layers: cfg.layers, first_layer: cfg.first_dense,
            experts: cfg.experts, topk: cfg.topk, hidden: cfg.latent,
            intermediate: cfg.moe_intermediate, draft_stages: cfg.dspark_stages(), draft_experts: cfg.experts,
            activation: cuteafd_core::ExpertActivation::Situ4_25 };
        let catalog = exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)?;
        ensure!(catalog.exl3().is_some_and(|m| m.codebook() == crate::formats::exl3_storage::Exl3Codebook::Mul1),
            "ERNIE target experts require the MUL1 codebook");
        return Ok(catalog);
    }
    if config["model_type"] == "inkling2" {
        let cfg = crate::families::inkling2::Inkling2Config::from_hf(config)?;
        let shape = RoutedExpertShape { layers: cfg.layers, first_layer: 0,
            experts: cfg.experts, topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.intermediate,
            draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::Situ4_25 };
        if config["quantization_config"]["quant_method"] == "exl3" {
            return exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint);
        }
        return fp8_catalog(snapshot, shape);
    }
    if config["model_type"] == "inkling2_loop" {
        let cfg = crate::families::inkling2_mini::Inkling2MiniConfig::from_hf(config)?;
        let t = &cfg.text;
        let shape = RoutedExpertShape { layers: t.layers, first_layer: 0,
            experts: t.experts, topk: t.topk, hidden: t.hidden, intermediate: t.intermediate,
            draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::Situ4_25 };
        return fp8_catalog(snapshot, shape);
    }
    if config["model_type"] == "minimax_m3_vl" {
        let cfg = crate::families::minimax_m3::config::MiniMaxM3Config::from_hf(config)?;
        let first_layer = cfg.moe.iter().position(|&moe| moe).context("MiniMax M3 has no routed layers")?;
        let end = cfg.moe.iter().rposition(|&moe| moe).unwrap() + 1;
        ensure!(cfg.moe[first_layer..end].iter().all(|&moe| moe), "MiniMax M3 routed layer set is not contiguous");
        return fp8_catalog(snapshot, RoutedExpertShape { layers: end, first_layer,
            experts: cfg.experts, topk: cfg.topk, hidden: cfg.hidden,
            intermediate: cfg.moe_intermediate, draft_stages: 0, draft_experts: 0,
            activation: cuteafd_core::ExpertActivation::SwigluOai7 });
    }
    if kimi_catalog_config(config) {
        return read_kimi_expert_catalog(snapshot, config, checkpoint);
    }
    if crate::families::muse_spark::MuseSparkConfig::is_muse_spark(config) {
        return read_muse_spark_expert_catalog(snapshot, config, checkpoint);
    }
    if crate::families::ergo::ErgoConfig::is_ergo(config) {
        return read_ergo_expert_catalog(snapshot, config, checkpoint);
    }
    if config.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next") {
        return read_glm_dsa_expert_catalog(snapshot, config, checkpoint);
    }
    if config.get("model_type").and_then(serde_json::Value::as_str) == Some("qwen4_exp") {
        return read_qwen4_expert_catalog(snapshot, config, checkpoint);
    }
    if config.get("model_type").and_then(serde_json::Value::as_str) == Some("mistral_large4") {
        return read_mistral_large4_expert_catalog(snapshot, config, checkpoint);
    }
    if matches!(config["model_type"].as_str(), Some("step5" | "step5_vl")) {
        let checkpoint_arg = checkpoint;
        let inventory;
        let checkpoint = match checkpoint {
            Some(checkpoint) => checkpoint,
            None => {
                inventory = crate::plan::Checkpoint::inventory(snapshot)?;
                &inventory
            }
        };
        let cfg = crate::plan::families::step5::Config::parse(checkpoint)?;
        // The final target layer is dense; bundled MTP stages are separately owned.
        let first_layer = cfg.moe[..cfg.layers].iter().position(|&moe| moe).context("Step-5 has no routed layers")?;
        let end = cfg.moe[..cfg.layers].iter().rposition(|&moe| moe).unwrap() + 1;
        ensure!(cfg.moe[first_layer..end].iter().all(|&moe| moe), "Step-5 routed layer set is not contiguous");
        let shape = RoutedExpertShape { layers: end, first_layer, experts: cfg.experts,
            topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.intermediate, draft_stages: 0, draft_experts: 0,
            activation: cuteafd_core::ExpertActivation::SiluPostClamp7 };
        if crate::plan::families::step5::exl3::is_exl3(checkpoint) {
            // K4 experts with K6 tails: the shared two-tier package exl3-step5-k46.
            return exl3_catalog_or_read(snapshot, shape, &[4, 6], checkpoint_arg);
        }
        let fp8 = crate::formats::fp8_experts::Fp8ExpertTensors::read_layers(snapshot, shape,
            &(first_layer..end).collect())?;
        return Ok(OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed, config: None, experts: shape, snapshot: snapshot.to_path_buf(),
            tensors: Vec::new(), exl3: None, nvfp4: None, fp8: Some(fp8) });
    }
    if config["model_type"] == "hy_v4_vl" {
        let cfg = crate::families::hy4::Hy4Config::from_hf(config)?;
        cfg.release_geometry()?;
        let first_layer = cfg.dense_layer.iter().position(|&dense| !dense)
            .context("Hy4 config has no routed layers")?;
        let end = cfg.dense_layer.iter().rposition(|&dense| !dense).unwrap() + 1;
        ensure!(cfg.dense_layer[first_layer..end].iter().all(|&dense| !dense),
            "Hy4 routed layer set is not contiguous");
        let shape = RoutedExpertShape {
            layers: end,
            first_layer,
            experts: cfg.experts,
            topk: cfg.topk,
            hidden: cfg.hidden,
            intermediate: cfg.moe_intermediate,
            draft_stages: 0,
            draft_experts: 0,
            activation: cuteafd_core::ExpertActivation::SiluClamp10,
        };
        let is_exl3 = config["quantization_config"]["quant_method"] == "exl3"
            || checkpoint.is_some_and(|c| c.contains_tensor(&format!("model.layers.{first_layer}.mlp.experts.0.gate_proj.trellis")));
        ensure!(is_exl3, "Hy4 expert catalog supports EXL3 MUL1 checkpoints; BF16 fused experts have no Spark/RTX package");
        return exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint);
    }
    if config["model_type"] == "hy_v4_flash" {
        let cfg = crate::families::hy4_flash::Hy4FlashConfig::from_hf(config)?;
        cfg.release_geometry()?;
        let first_layer = cfg.dense_layer.iter().position(|&dense| !dense)
            .context("Hy4-flash config has no routed layers")?;
        let end = cfg.dense_layer.iter().rposition(|&dense| !dense).unwrap() + 1;
        ensure!(cfg.dense_layer[first_layer..end].iter().all(|&dense| !dense),
            "Hy4-flash routed layer set is not contiguous");
        let shape = RoutedExpertShape {
            layers: end,
            first_layer,
            experts: cfg.experts,
            topk: cfg.topk,
            hidden: cfg.routed_expert_hidden,
            intermediate: cfg.moe_intermediate,
            draft_stages: 0,
            draft_experts: 0,
            activation: cuteafd_core::ExpertActivation::SiluClamp10,
        };
        let is_exl3 = config["quantization_config"]["quant_method"] == "exl3"
            || checkpoint.is_some_and(|c| c.contains_tensor(&format!("model.layers.{first_layer}.mlp.experts.0.gate_proj.trellis")));
        ensure!(is_exl3, "Hy4-flash expert catalog supports EXL3 MUL1 checkpoints; BF16 fused experts have no Spark/RTX package");
        return exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint);
    }
    if crate::families::ling3::Ling3Config::detect(config) {
        return read_ling3_expert_catalog(snapshot, checkpoint);
    }
    // Before the V4.1 `text_config` fallback: Qwen4-35B-A3B nests its text config too.
    if config.get("model_type").and_then(serde_json::Value::as_str) == Some("qwen4_moe") {
        return read_qwen4_moe_expert_catalog(snapshot, config, checkpoint);
    }
    if config.get("text_config").is_some() {
        return read_official_v41_catalog(snapshot);
    }
    match config.get("model_type").and_then(serde_json::Value::as_str) {
        Some("deepseek_v4") => read_deepseek_v4_expert_catalog(snapshot, checkpoint),
        Some("glm_moe_dsa") => read_glm_dsa_expert_catalog(snapshot, config, checkpoint),
        Some("mimo_v2_flash" | "mimo_v2") => read_mimo_v2_expert_catalog(snapshot, &config),
        other => anyhow::bail!(
            "the Spark expert service does not know model_type {other:?}; add a family \
             reader next to read_deepseek_v4_expert_catalog that maps its routed expert \
             tensors onto the six-region W1,W3,W2,S1,S3,S2 staging plan"
        ),
    }
}

/// Ling's retained draft is validated with the backbone inventory but remains
/// a distinct coordinator owner, including on K4-MUL1 checkpoints.
fn read_ling3_expert_catalog(snapshot: &Path, checkpoint: Option<&crate::plan::Checkpoint>)
    -> Result<OfficialV41Catalog> {
    use crate::plan::families::ling3::RoutedCatalogFormat;
    let owned;
    let cp = match checkpoint {
        Some(checkpoint) => checkpoint,
        None => {
            let (loaded, validation) = crate::plan::Checkpoint::open_with_header_validation(snapshot)?;
            validation.map_err(anyhow::Error::msg)?;
            owned = loaded;
            &owned
        }
    };
    let (shape, format, mtp) = crate::plan::families::ling3::routed_catalog_contract(cp)?;
    match format {
        RoutedCatalogFormat::Fp8 => {
            let catalog = fp8_catalog_with_checkpoint(snapshot, shape, Some(cp))?;
            let experts = catalog.fp8().context("missing Ling FP8 catalog")?;
            for layer in shape.first_layer..shape.layers + usize::from(mtp) {
                let view = experts.for_layer(layer)?;
                ensure!(view.format() == crate::formats::fp8_experts::ExpertFormat::Fp8Block128
                    && view.activation(layer).is_some(), "missing native Ling FP8 layer contract at {layer}");
            }
            Ok(catalog)
        }
        RoutedCatalogFormat::Exl3K4 => {
            let mut catalog = exl3_catalog_or_read(snapshot, shape, &[4, 5], Some(cp))?;
            let manifest = catalog.exl3.as_mut().context("missing Ling EXL3 manifest")?;
            ensure!(manifest.codebook() == crate::Exl3Codebook::Mul1
                && manifest.decoder_tiers() == [4, 5]
                && manifest.projections.values().all(|p| p.bits == 4),
                "Ling EXL3 routed experts require uniform K4 MUL1 with an empty K5 tier");
            ensure!(manifest.ling3.is_none(), "Ling EXL3 manifest already bound to a config");
            manifest.ling3 = Some(crate::families::ling3::Ling3Config::from_hf(&cp.config)?);
            Ok(catalog)
        }
    }
}

fn exl3_catalog_or_read(snapshot: &Path, shape: RoutedExpertShape, tiers: &[usize],
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    if let Some(checkpoint) = checkpoint {
        return deepseek_v4_exl3_catalog_input(snapshot, &checkpoint.weight_map, shape, tiers, Some(checkpoint));
    }
    #[derive(Deserialize)]
    struct Index { weight_map: BTreeMap<String, String> }
    let index: Index = serde_json::from_value(crate::families::deepseek_v41::v41_exl3::read_json(
        &crate::plan::checkpoint::index_path(snapshot)?, 64 * 1024 * 1024)?)?;
    deepseek_v4_exl3_catalog(snapshot, &index.weight_map, shape, tiers)
}

fn kimi_catalog_config(config: &serde_json::Value) -> bool {
    matches!(config["model_type"].as_str(), Some("kimi_k3" | "kimi_k31" | "kimi_linear"))
        || config["architectures"].as_array().is_some_and(|architectures| architectures.iter().any(|name|
            matches!(name.as_str(), Some("KimiK3ForConditionalGeneration" | "KimiK31ForConditionalGeneration" | "KimiLinearForCausalLM"))))
}

fn kimi_expert_shape(config: &serde_json::Value) -> Result<RoutedExpertShape> {
    let cfg = crate::families::kimi_k3::config::KimiK3Config::from_hf(config)?;
    cfg.release_geometry()?;
    let first_layer = cfg.dense.iter().position(|dense| !dense).context("Kimi config has no routed layers")?;
    ensure!(cfg.dense[first_layer..].iter().all(|dense| !dense), "Kimi routed layers must follow dense layers");
    Ok(RoutedExpertShape { layers: cfg.layers, first_layer, experts: cfg.experts,
        topk: cfg.topk, hidden: cfg.latent, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::Situ4_25 })
}

fn read_kimi_pmul_catalog(view: &crate::plan::checkpoint::CheckpointView) -> Result<OfficialV41Catalog> {
    let shape = kimi_expert_shape(&view.config()?)?;
    view.pmul1x_catalog()?;
    let format = if view.is_native_exlr8_v4() {
        crate::plan::checkpoint::CheckpointFormat::Exlr8V4
    } else {
        crate::plan::checkpoint::CheckpointFormat::HfIndexed
    };
    Ok(OfficialV41Catalog {
        source: CatalogSource::Selected(view.clone()), reader: Default::default(),
        exl3_arena_bytes: Default::default(), format,
        config: None, experts: shape, snapshot: view.snapshot().into(), tensors: Vec::new(),
        exl3: None, nvfp4: None, fp8: None,
    })
}

fn read_kimi_expert_catalog(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    let selected;
    let view = match checkpoint.and_then(|cp| cp.view.as_ref()) {
        Some(view) => view,
        None => {
            selected = crate::plan::checkpoint::CheckpointView::select(snapshot, crate::plan::checkpoint::CoreView::Original)?;
            &selected
        }
    };
    if view.hybrid_codec().is_some() { return read_kimi_pmul_catalog(view); }
    let shape = kimi_expert_shape(config)?;
    ensure!(config["quantization_config"]["quant_method"] == "exl3",
        "Kimi Spark experts require the checkpoint's native EXL3 K2/K3 format");
    let catalog = if let Some(checkpoint) = checkpoint {
        deepseek_v4_exl3_catalog_input(snapshot, &checkpoint.weight_map, shape, &[2, 3], Some(checkpoint))?
    } else {
        let checkpoint = crate::plan::Checkpoint::inventory(snapshot)?;
        deepseek_v4_exl3_catalog(snapshot, &checkpoint.weight_map, shape, &[2, 3])?
    };
    ensure!(catalog.experts.draft_stages == 0, "Kimi K3 has no native draft expert stages");
    Ok(catalog)
}

/// Muse Spark routed experts: every layer is MoE and the experts run at the
/// `moe_hidden_size` width of the coordinator's `pre_expert_proj` stream. Only
/// EXL3 publications (split per expert, `model.language_model.layers.L.mlp.
/// experts.E.{gate,up,down}_proj`) have an expert package; the BF16 release
/// fuses each layer's experts into `[256, ...]` tensors.
fn read_muse_spark_expert_catalog(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(config)?;
    ensure!(config["quantization_config"]["quant_method"] == "exl3",
        "Muse Spark routed experts serve from an EXL3 publication (K4 experts + K6 core); \
         the BF16 release's fused [256, ...] expert tensors have no expert package");
    let shape = RoutedExpertShape { layers: cfg.layers, first_layer: 0, experts: cfg.experts,
        topk: cfg.topk, hidden: cfg.expert_hidden, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped };
    // muse:exl3-k45 (uniform K4 publishes with the adjacent empty K5 tier).
    exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)
}

fn ergo_expert_shape(config: &serde_json::Value) -> Result<RoutedExpertShape> {
    let cfg = crate::families::ergo::ErgoConfig::from_hf(config)?;
    let first_layer = cfg.dense.iter().position(|dense| !dense).context("Ergo config has no MoE layer")?;
    ensure!(
        cfg.dense[first_layer..].iter().all(|dense| !dense),
        "Ergo MoE layers must follow the dense prefix"
    );
    Ok(RoutedExpertShape {
        layers: cfg.layers,
        first_layer,
        experts: cfg.experts,
        topk: cfg.topk,
        hidden: cfg.hidden,
        intermediate: cfg.moe_intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::Relu2,
    })
}

fn ensure_ergo_mxfp4_format(catalog: &OfficialV41Catalog) -> Result<()> {
    let actual = catalog.fp8().map(|fp8| fp8.format());
    ensure!(
        actual == Some(crate::formats::fp8_experts::ExpertFormat::Mxfp4),
        "Ergo MXFP4 catalog expected MXFP4 experts, found {actual:?}"
    );
    Ok(())
}

/// Ergo routed experts (layers `num_dense_blocks..layers`, ungated 2-projection ReLU^2):
/// official stacked 3D MXFP4 (`up_proj`/`down_proj` + UE8M0 K32 scales) or EXL3 MUL1.
fn read_ergo_expert_catalog(
    snapshot: &Path,
    config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>,
) -> Result<OfficialV41Catalog> {
    let shape = ergo_expert_shape(config)?;
    match config["quantization_config"]["quant_method"].as_str() {
        Some("mxfp4") => {
            let catalog = fp8_catalog_with_checkpoint(snapshot, shape, checkpoint)?;
            ensure_ergo_mxfp4_format(&catalog)?;
            Ok(catalog)
        }
        Some("exl3") => {
            let catalog = exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)?;
            if let Some(exl3) = catalog.exl3() {
                ensure!(
                    exl3.codebook() == crate::Exl3Codebook::Mul1,
                    "Ergo EXL3 routed experts require MUL1 codebook (found {})",
                    exl3.codebook().marker()
                );
            }
            Ok(catalog)
        }
        other => anyhow::bail!(
            "Ergo routed experts serve from native MXFP4 or EXL3 MUL1 checkpoints, found {other:?}"
        ),
    }
}

/// GLM 5.x (glm_moe_dsa) and GLM 5.3 Flash (glm5_next) routed experts. Only EXL3 publications serve from
/// the Sparks today (the official FP8 experts need ~675 GiB); dense layers
/// come first, and the MTP layer after the backbone keeps its experts on the
/// coordinator.
fn read_glm_dsa_expert_catalog(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    // The geometry from the coordinator's own config readers, so the Spark
    // ranks and serve-glm / serve-glmf agree on the routed layers.
    let is_flash = config.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next");
    let (dense, shape) = if is_flash {
        let cfg = crate::families::glm5_flash::GlmNextConfig::from_hf(config)?;
        (cfg.dense.clone(), (cfg.layers, cfg.experts, cfg.topk, cfg.hidden, cfg.moe_intermediate))
    } else {
        let cfg = crate::families::glm5::GlmDsaConfig::from_hf(config)?;
        let dense = (0..cfg.layers).map(|layer| layer < cfg.first_moe_layer).collect::<Vec<_>>();
        (dense, (cfg.layers, cfg.experts, cfg.topk, cfg.hidden, cfg.moe_intermediate))
    };
    let (layers, experts, topk, hidden, intermediate) = shape;
    let first_layer = dense.iter().position(|dense| !dense).context("GLM config has no MoE layer")?;
    ensure!(dense[first_layer..].iter().all(|dense| !dense), "GLM MoE layers must follow the dense ones");
    let shape = RoutedExpertShape {
        layers,
        first_layer,
        experts,
        topk,
        hidden,
        intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: if is_flash {
            cuteafd_core::ExpertActivation::SiluClamp10
        } else {
            cuteafd_core::ExpertActivation::SiluUnclamped
        },
    };
    let format = match checkpoint.and_then(|checkpoint| checkpoint.view.as_ref()) {
        Some(view) => crate::plan::checkpoint::CheckpointFormat::detect_view(view)?,
        None => crate::plan::checkpoint::CheckpointFormat::detect(snapshot)?,
    };
    if format == crate::plan::checkpoint::CheckpointFormat::Exlr8 {
        let (_, _, family) = crate::plan::exlr8::native::family_geometry(config)?;
        crate::plan::Checkpoint::inventory(snapshot)?;
        let draft_layers = crate::plan::exlr8::draft_layers(snapshot, config)?;
        let mut shape = shape;
        // Flash uses an external drafter; its published MTP is not a worker owner.
        shape.draft_stages = if family == cuteafd_ffi::exlr8::KernelFamily::GlmFlash { 0 } else { draft_layers.len() };
        shape.draft_experts = if shape.draft_stages == 0 { 0 } else { shape.experts };
        return Ok(OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::Exlr8,
            config: None, experts: shape, snapshot: snapshot.into(), tensors: Vec::new(),
            exl3: None, nvfp4: None, fp8: None });
    }
    if let Some(catalog) = nvfp4_catalog(snapshot, config, shape)? {
        return Ok(catalog);
    }
    if config["quantization_config"]["quant_method"] == "fp8" {
        // Both GLM runtimes select external drafters. Native nextn experts
        // after the backbone are not part of the worker or placement inventory.
        return fp8_catalog(snapshot, shape);
    }
    ensure!(
        config["quantization_config"]["quant_method"] == "exl3",
        "GLM routed experts serve from EXL3 publications (e.g. wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1), \
         ModelOpt NVFP4 releases or, coordinator-local, from the official FP8 checkpoint"
    );
    // The tier pair of the family's expert packages (glmf:exl3-k34, glm:exl3-k45).
    let tiers: &[usize] = if config.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next") {
        &[3, 4]
    } else {
        &[4, 5]
    };
    exl3_catalog_or_read(snapshot, shape, tiers, checkpoint)
}

/// Qwen 3.8 Flash Next (qwen4_exp) routed experts: every layer is MoE (512
/// experts, top-10). The official FP8 checkpoint stores E4M3 experts with BF16
/// 128x128 block scales; the EXL3 publications (wrldsuksgo2mars
/// Qwen3.8-Flash-Next-EXL3-K4.25-*) mixed K4/K5 Trellis projections with the
/// MTP experts under `mtp.layers.0`. The BF16 release fuses each layer's
/// experts into `[512, ...]` tensors and NVIDIA's release is NVFP4: neither
/// has an expert package.
/// Official-format coordinator-local Qwen MTP experts. EXL3 remains on the
/// complete catalog path until its per-projection metadata is role-filtered.
pub fn read_qwen4_mtp_expert_catalog(snapshot: &Path, stages: usize) -> Result<OfficialV41Catalog> {
    let config = crate::plan::checkpoint::read_json(&snapshot.join("config.json"))?;
    if config["quantization_config"]["quant_method"] == "exl3" {
        return read_qwen4_expert_catalog(snapshot, &config, None);
    }
    let cfg = crate::families::qwen4::Qwen4Config::from_hf(&config)?;
    ensure!(stages > 0 && stages <= cfg.mtp_layers, "Qwen MTP role requests {stages} stages, config provides {}", cfg.mtp_layers);
    let shape = RoutedExpertShape { layers: cfg.layers, first_layer: 0, experts: cfg.experts,
        topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.moe_intermediate, draft_stages: 0, draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped };
    let layers = (cfg.layers..cfg.layers + stages).collect();
    let fp8 = crate::formats::fp8_experts::Fp8ExpertTensors::read_layers(snapshot, shape, &layers)?;
    for layer in layers { fp8.for_layer(layer)?; }
    Ok(OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed, config: None, experts: shape, snapshot: snapshot.to_path_buf(), tensors: Vec::new(),
        exl3: None, nvfp4: None, fp8: Some(fp8) })
}

fn read_qwen4_expert_catalog(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    let cfg = crate::families::qwen4::Qwen4Config::from_hf(config)?;
    let shape = RoutedExpertShape {
        layers: cfg.layers,
        first_layer: 0,
        experts: cfg.experts,
        topk: cfg.topk,
        hidden: cfg.hidden,
        intermediate: cfg.moe_intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped,
    };
    if let Some(catalog) = nvfp4_catalog(snapshot, config, shape)? {
        return Ok(catalog);
    }
    let quant = &config["quantization_config"];
    if quant["quant_method"] == "fp8" {
        ensure!(quant["weight_block_size"] == serde_json::json!([128, 128]),
            "Qwen FP8 routed experts must use 128x128 weight blocks");
        return fp8_catalog(snapshot, shape);
    }
    if quant["quant_method"] == "exl3" {
        // qwen4:exl3-k45.
        return exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint);
    }
    if quant.get("config_groups").is_some() || quant["quant_method"] == "modelopt" {
        anyhow::bail!("Qwen ModelOpt routed experts other than NVFP4 have no expert package: serve the \
            NVFP4, FP8 (Qwen/Qwen3.8-Flash-Next-FP8) or EXL3 (wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-*) release");
    }
    anyhow::bail!("Qwen BF16 routed experts are fused [512, ...] tensors with no expert package: serve the \
        FP8 (Qwen/Qwen3.8-Flash-Next-FP8) or EXL3 (wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-*) release")
}

/// Qwen4-35B-A3B (qwen4_moe) MC quants' routed experts (#610, #619): 40 layers of 256
/// per-expert EXL3 projections (`model.language_model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj`):
/// uniform K4 MCG or MUL1 (`qwen4moe:exl3-k45[-mul1]`), K2 MCG or MUL1
/// (`qwen4moe:exl3-k23[-mul1]`), FITQ t4 (`qwen4moe:exl3-k46-fitq`) or FITQ SyAv t2/t3
/// (`qwen4moe:exl3-k23-fitq`). The native MTP layer's experts (`mtp.layers.0.mlp.experts.*`,
/// when stored as EXL3) are draft stage 0 and do not select the decoder tiers; native MTP runs
/// them whole on RTX rank 0 when the routed package decodes their width (#615). The official
/// FP8 release's experts are the unit-major `qwen4moe:fp8` sets (`moe_experts::mount::ExpertSources`).
fn read_qwen4_moe_expert_catalog(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    let cfg = crate::families::qwen4::Qwen4Config::from_moe_hf(config)?;
    let shape = RoutedExpertShape {
        layers: cfg.layers,
        first_layer: 0,
        experts: cfg.experts,
        topk: cfg.topk,
        hidden: cfg.hidden,
        intermediate: cfg.moe_intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped,
    };
    match config["quantization_config"]["quant_method"].as_str() {
        // The decoder tiers follow the target layers' stored widths: k45 (K4) or k23 (K2) for
        // MCG/MUL1, k46 (t4) or k23 (SyAv t2/t3) for FITQ.
        Some("exl3") => exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint),
        Some("fp8") => anyhow::bail!("Qwen4 MoE FP8 routed experts are the unit-major qwen4moe:fp8 sets \
            (ExpertSources), not an expert catalog"),
        other => anyhow::bail!("Qwen4 MoE routed experts stored as {other:?} have no expert package: serve the \
            official FP8 release or an MC EXL3 quant (wrldsuksgo2mars/Qwen4-35B-A3B-*-K<n>-MC)"),
    }
}

/// Mistral Large 4 routed experts in consolidated naming
/// (`layers.{L}.experts.{E}.w1|w3|w2`), layers 1..72. Spark ranks serve the
/// EXL3 K4 + Core-K6 publication (ml4:exl3-k45); the official FP8 block-128
/// release is only the quantization source and fidelity root.
fn read_mistral_large4_expert_catalog(snapshot: &Path, config: &serde_json::Value,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    let cfg = crate::families::mistral_large4::Ml4Config::from_hf(config)?;
    let shape = RoutedExpertShape {
        layers: cfg.layers,
        first_layer: cfg.first_moe_layer,
        experts: cfg.experts,
        topk: cfg.topk,
        hidden: cfg.hidden,
        intermediate: cfg.moe_intermediate,
        // The bundled mtp_dspark drafter is dense: no draft experts.
        draft_stages: 0,
        draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped,
    };
    match config["quantization_config"]["quant_method"].as_str() {
        Some("exl3") => exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint),
        Some("fp8") => anyhow::bail!("Mistral Large 4 serves from the EXL3 K4 + original FP8/BF16 core publication \
            (wrldsuksgo2mars/Mistral-Large-4-EXL3-K4); the official FP8 release is the \
            quantization source and fidelity root, with no Spark expert package"),
        other => anyhow::bail!("Mistral Large 4 routed experts stored as {other:?} have no expert package"),
    }
}

/// MiMo V2 (mimo_v2_flash) routed experts: the checkpoint's FP8 E4M3 weights
/// with FP32 128x128 block scales (`model.layers.{l}.mlp.experts.{e}.
/// {gate,up,down}_proj.weight[_scale_inv]`); layer 0 is dense. V2.6 Pro
/// (mimo_v2) stores them MXFP4 (`weight` + UE8M0 `weight_scale`, quantization
/// `store_dtype: mxfp4`); the same catalog detects the format.
fn read_mimo_v2_expert_catalog(snapshot: &Path, config: &serde_json::Value) -> Result<OfficialV41Catalog> {
    let cfg = crate::families::mimo_v2::MimoV2Config::from_hf(config)?;
    let first_layer = cfg.dense.iter().position(|dense| !dense).context("MiMo config has no MoE layer")?;
    ensure!(cfg.dense[first_layer..].iter().all(|dense| !dense), "MiMo MoE layers must follow the dense ones");
    ensure!(cfg.routed_scale == 1.0, "MiMo routed scaling must be 1");
    ensure!(config["quantization_config"]["quant_method"] == "fp8"
        && config["quantization_config"]["weight_block_size"] == serde_json::json!([128, 128]),
        "MiMo routed experts serve from the checkpoint's FP8 128x128 block weights");
    fp8_catalog(snapshot, RoutedExpertShape {
        layers: cfg.layers,
        first_layer,
        experts: cfg.experts,
        topk: cfg.topk,
        hidden: cfg.hidden,
        intermediate: cfg.moe_intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped,
    })
}

/// The routed experts of a ModelOpt export whose metadata (hf_quant_config.json,
/// config.json) declares them NVFP4: the backbone's routed layers through the
/// `fp8` family's NVFP4 packages. `None` for other checkpoints.
fn nvfp4_catalog(snapshot: &Path, config: &serde_json::Value, shape: RoutedExpertShape)
    -> Result<Option<OfficialV41Catalog>> {
    let Some(modelopt) = crate::formats::modelopt::ModelOpt::read(snapshot, config)? else {
        return Ok(None);
    };
    if !modelopt.experts_nvfp4() {
        return Ok(None);
    }
    let catalog = fp8_catalog(snapshot, shape)?;
    let tensors = catalog.fp8().context("NVFP4 catalog")?;
    ensure!(tensors.format() == crate::formats::fp8_experts::ExpertFormat::Nvfp4,
        "{} declares NVFP4 routed experts, but layer {} stores {:?}", modelopt.source, shape.first_layer,
        tensors.format());
    Ok(Some(catalog))
}

fn fp8_catalog(snapshot: &Path, shape: RoutedExpertShape) -> Result<OfficialV41Catalog> {
    fp8_catalog_with_checkpoint(snapshot, shape, None)
}

fn fp8_catalog_with_checkpoint(
    snapshot: &Path,
    shape: RoutedExpertShape,
    checkpoint: Option<&crate::plan::Checkpoint>,
) -> Result<OfficialV41Catalog> {
    let owned;
    let cp = match checkpoint {
        Some(checkpoint) => checkpoint,
        None => {
            let view = crate::plan::checkpoint::CheckpointView::select(
                snapshot,
                crate::plan::checkpoint::CoreView::Original,
            )?;
            owned = crate::plan::Checkpoint::open_metadata_view(&view)?;
            &owned
        }
    };
    let fp8 = crate::formats::fp8_experts::Fp8ExpertTensors::read_with_checkpoint(shape, cp)?;
    // The coordinator's tensors (serve-glm reads its weights through the catalog):
    // everything but the backbone's routed experts, which Fp8ExpertTensors serves.
    let is_routed = |name: &str| {
        name.contains(".mlp.experts.")
            || name.contains(".block_sparse_moe.experts.")
            || name.split_once(".feed_forward.").is_some_and(|(_, leaf)| {
                matches!(leaf, "up_proj" | "up_proj_scale" | "down_proj" | "down_proj_scale")
            })
    };
    let raw_headers: Vec<(String, SafetensorsTensorMetadata)> =
        if !cp.tensors.is_empty() && cp.missing_shards.is_empty() && cp.tensors.len() == cp.weight_map.len() {
            cp.tensors
                .iter()
                .map(|tensor| (tensor.shard.clone(), tensor.meta.clone()))
                .collect()
        } else {
            read_index_headers(snapshot, &cp.weight_map)?
        };
    let mut coordinator: Vec<V41Tensor> = raw_headers
        .into_iter()
        .filter(|(_, tensor)| !(is_routed(&tensor.name)
            && hf_layer(&tensor.name).is_some_and(|layer| (shape.first_layer..shape.layers).contains(&layer))))
        .map(|(shard, metadata)| V41Tensor { shard, metadata, placement: V41TensorPlacement::CoordinatorRtx })
        .collect();
    coordinator.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(OfficialV41Catalog {
        source: cp.view.clone().map_or(CatalogSource::Legacy, CatalogSource::Selected),
        reader: Default::default(),
        exl3_arena_bytes: Default::default(),
        format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        config: None,
        experts: shape,
        snapshot: snapshot.to_path_buf(),
        tensors: coordinator,
        exl3: None,
        nvfp4: None,
        fp8: Some(fp8),
    })
}

/// DeepSeek V4 routed experts; every other tensor stays with the coordinator
/// and is not validated here.
fn read_deepseek_v4_expert_catalog(snapshot: &Path,
    checkpoint: Option<&crate::plan::Checkpoint>) -> Result<OfficialV41Catalog> {
    let v4 = crate::families::deepseek_v4::DeepseekV4Config::read(snapshot, 0)?;
    let (hidden, intermediate) = (v4.dim, v4.moe_inter_dim);
    ensure!(
        hidden % 32 == 0 && intermediate % 32 == 0,
        "DeepSeek V4 expert extents {hidden}x{intermediate} are not K32-aligned"
    );
    let backbone = RoutedExpertShape {
        layers: v4.n_layers,
        first_layer: 0,
        experts: v4.n_routed_experts,
        topk: v4.n_activated_experts,
        hidden,
        intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluClamp10,
    };
    let raw_config = crate::families::deepseek_v41::v41_exl3::read_json(&snapshot.join("config.json"), 1024 * 1024)?;
    if raw_config["quantization_config"]["quant_method"] == "exl3" {
        ensure!(hidden != 4096, "unsupported: EXL3 for DeepSeek V4/V4.1 Flash");
        // dsv4p:exl3-k23.
        return exl3_catalog_or_read(snapshot, backbone, &[2, 3], checkpoint);
    }
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let index: Index = crate::families::deepseek_v41::v41_exl3::read_json(&crate::plan::checkpoint::index_path(snapshot)?, 64 * 1024 * 1024)
        .and_then(|value| Ok(serde_json::from_value(value)?))?;
    let draft_stages = index.weight_map.keys()
        .filter_map(|name| name.strip_prefix("mtp.")?.split('.').next()?.parse::<usize>().ok())
        .max()
        .map_or(0, |stage| stage + 1);
    let draft_experts = index.weight_map.keys()
        .filter(|name| name.starts_with("mtp.0.ffn.experts.") && name.ends_with(".w1.weight"))
        .count();
    let expect = |name: &str| -> Option<(DType, [usize; 2])> {
        let parts: Vec<_> = name.split('.').collect();
        let routed = parts.len() == 7 && parts[0] == "layers" && parts[2] == "ffn" && parts[3] == "experts";
        if !routed {
            return None;
        }
        let (rows, cols) = if parts[5] == "w2" { (hidden, intermediate) } else { (intermediate, hidden) };
        match parts[6] {
            "weight" => Some((DType::I8, [rows, cols / 2])),
            "scale" => Some((DType::F8E8M0, [rows, cols / 32])),
            _ => None,
        }
    };
    let mut shards: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, shard) in &index.weight_map {
        shards.entry(shard).or_default().insert(name);
    }
    let mut tensors = Vec::with_capacity(index.weight_map.len());
    let mut routed = 0usize;
    for (shard, names) in shards {
        let metadata = read_safetensors_metadata(&snapshot.join(shard))
            .with_context(|| format!("reading {shard}"))?;
        crate::plan::checkpoint::validate_index_headers(shard, &names, &metadata)?;
        for tensor in metadata.into_iter().filter(|tensor| names.contains(tensor.name.as_str())) {
            let placement = match expect(&tensor.name) {
                Some((dtype, shape)) => {
                    ensure!(
                        tensor.dtype == dtype && tensor.shape == shape,
                        "routed expert {} is {:?} {:?}, expected {dtype:?} {shape:?} (packed FP4 with E8M0 K32 scales)",
                        tensor.name, tensor.dtype, tensor.shape
                    );
                    routed += 1;
                    placement(&tensor.name)
                }
                None => V41TensorPlacement::CoordinatorRtx,
            };
            tensors.push(V41Tensor { shard: shard.to_string(), metadata: tensor, placement });
        }
    }
    ensure!(
        routed == v4.n_layers * v4.n_routed_experts * 6,
        "checkpoint has {routed} routed expert tensors, expected {} layers x {} experts x 6",
        v4.n_layers,
        v4.n_routed_experts
    );
    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        config: None,
        experts: RoutedExpertShape {
            layers: v4.n_layers,
            first_layer: 0,
            experts: v4.n_routed_experts,
            topk: v4.n_activated_experts,
            hidden,
            intermediate,
            draft_stages,
            draft_experts,
            activation: cuteafd_core::ExpertActivation::SiluClamp10,
        },
        snapshot: snapshot.to_path_buf(),
        tensors,
        exl3: None,
        nvfp4: None,
        fp8: None,
    })
}

/// Read a decoder layer from the actual header name, independent of its wrapper.
/// Separate MTP modules are draft stages, not backbone layers.
fn hf_layer(name: &str) -> Option<usize> {
    if name.starts_with("mtp.") { return None; }
    let mut segments = name.split('.');
    while let Some(segment) = segments.next() {
        if segment == "layers" { return segments.next()?.parse().ok(); }
    }
    None
}

/// Every tensor header of the shards `weight_map` names, each in its shard.
fn read_index_headers(
    snapshot: &Path,
    weight_map: &BTreeMap<String, String>,
) -> Result<Vec<(String, SafetensorsTensorMetadata)>> {
    let mut shards: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, shard) in weight_map {
        shards.entry(shard).or_default().insert(name);
    }
    let mut headers = Vec::with_capacity(weight_map.len());
    for (shard, names) in shards {
        let metadata = read_safetensors_metadata(&snapshot.join(shard))
            .with_context(|| format!("reading {shard}"))?;
        crate::plan::checkpoint::validate_index_headers(shard, &names, &metadata)?;
        for tensor in metadata.into_iter().filter(|tensor| names.contains(tensor.name.as_str())) {
            headers.push((shard.to_string(), tensor));
        }
    }
    Ok(headers)
}

/// DeepSeek V4, GLM 5.x and Qwen 3.8 EXL3 routed experts: the storage layout
/// comes from the headers (a storage map, when present, must agree), every
/// projection's trellis/suh/svh/mcg is checked against its header; backbone
/// projections are sliced onto the Sparks, draft projections stay with the
/// coordinator. `tiers`: the family's package tier pair.
fn deepseek_v4_exl3_catalog(
    snapshot: &Path,
    weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape,
    tiers: &[usize],
) -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_input(snapshot, weight_map, backbone, tiers, None)
}

fn deepseek_v4_exl3_catalog_input(snapshot: &Path, weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape, tiers: &[usize], checkpoint: Option<&crate::plan::Checkpoint>)
    -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_input_with_role(snapshot, weight_map, backbone, tiers, checkpoint, false)
}

fn deepseek_v4_exl3_catalog_input_with_role(snapshot: &Path, weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape, tiers: &[usize], checkpoint: Option<&crate::plan::Checkpoint>, routed_only: bool)
    -> Result<OfficialV41Catalog> {
    let headers = match checkpoint {
        Some(checkpoint) => checkpoint.tensors.iter().map(|tensor| (tensor.shard.clone(), tensor.meta.clone())).collect(),
        None => read_index_headers(snapshot, weight_map)?,
    };
    let default_view;
    let view = match checkpoint.and_then(|checkpoint| checkpoint.view.as_ref()) {
        Some(view) => view,
        None => {
            default_view = crate::plan::checkpoint::CheckpointView::select(snapshot,
                crate::plan::checkpoint::CoreView::Original)?;
            &default_view
        }
    };
    let manifest = if routed_only {
        crate::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_spark_manifest_view(
            view, backbone, headers.iter().map(|(_, tensor)| tensor), tiers)?
    } else {
        crate::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_manifest_view(
            view, backbone, headers.iter().map(|(_, tensor)| tensor), tiers)?
    };
    let mut tensors = Vec::with_capacity(headers.len());
    let mut routed = 0usize;
    for (shard, tensor) in headers {
        let projection = tensor
            .name
            .rsplit_once('.')
            .and_then(|(prefix, _)| manifest.projections.get(prefix));
        let placement = match projection {
            Some(projection) => {
                projection.validate_tensor(&tensor)?;
                routed += 1;
                let backbone = hf_layer(&tensor.name).is_some_and(|layer| layer < manifest.experts.layers);
                if backbone {
                    V41TensorPlacement::BackboneExl3
                } else {
                    V41TensorPlacement::CoordinatorRtx
                }
            }
            None => {
                // Experts past the backbone (a native MTP layer) stay on the coordinator.
                let past_backbone = hf_layer(&tensor.name).is_some_and(|layer| layer >= manifest.experts.layers);
                // Only numbered expert projections are EXL3 modules; per-layer
                // expert-side tensors (Muse Spark's post_expert_norm) are not.
                let numbered = tensor.name.split_once(".experts.").is_some_and(|(_, tail)|
                    tail.split('.').next().is_some_and(|id| id.parse::<usize>().is_ok()));
                ensure!(
                    past_backbone || !numbered || (tensor.name.starts_with("model.mtp.")
                        && manifest.naming != crate::V41Exl3Naming::Ernie55Flash),
                    "routed expert tensor {} is not in the EXL3 storage map",
                    tensor.name
                );
                V41TensorPlacement::CoordinatorRtx
            }
        };
        tensors.push(V41Tensor { shard, metadata: tensor, placement });
    }
    let declared: usize = manifest.projections.values().map(crate::V41Exl3Projection::stored_tensors).sum();
    ensure!(
        routed == declared,
        "checkpoint has {routed} EXL3 expert tensors, the storage map declares {declared} ({} projections)",
        manifest.projections.len()
    );
    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        config: None,
        experts: manifest.experts,
        snapshot: snapshot.to_path_buf(),
        tensors,
        exl3: Some(manifest),
        nvfp4: None,
        fp8: None,
    })
}

fn validate_tensor(tensor: &SafetensorsTensorMetadata, spec: &ExpectedTensor) -> Result<()> {
    ensure!(
        tensor.dtype == spec.dtype,
        "{} dtype mismatch: expected {:?}, got {:?}",
        tensor.name,
        spec.dtype,
        tensor.dtype
    );
    ensure!(
        tensor.shape == spec.shape,
        "{} shape mismatch: expected {:?}, got {:?}",
        tensor.name,
        spec.shape,
        tensor.shape
    );
    ensure!(
        tensor.byte_length == spec.bytes,
        "{} storage length mismatch: expected {}, got {}",
        tensor.name,
        spec.bytes,
        tensor.byte_length
    );
    Ok(())
}

/// Replace the official native routed-expert tensors with the ModelOpt NVFP4
/// contract. Draft (`mtp.*`) experts keep the native FP4 layout.
fn apply_nvfp4_expert_contract(
    expected: &mut BTreeMap<String, ExpectedTensor>,
    contract: &crate::V41Nvfp4Contract,
    text: &crate::V41TextConfig,
) -> Result<()> {
    let group = contract.group_size;
    ensure!(group == 16, "NVFP4 expert contract requires 16-wide groups");
    for layer in 0..text.num_hidden_layers {
        for expert in 0..text.n_routed_experts {
            for (stem, down) in [("w1", false), ("w3", false), ("w2", true)] {
                let prefix = format!("layers.{layer}.ffn.experts.{expert}.{stem}");
                let (rows, columns) = if down {
                    (text.hidden_size, text.moe_intermediate_size)
                } else {
                    (text.moe_intermediate_size, text.hidden_size)
                };
                ensure!(
                    columns % 16 == 0,
                    "NVFP4 expert column extent is not a multiple of 16"
                );
                expected.remove(&format!("{prefix}.weight"));
                expected.remove(&format!("{prefix}.scale"));
                for (suffix, dtype, shape, bytes) in [
                    (
                        "weight",
                        DType::U8,
                        vec![rows, columns / 2],
                        (rows as u64) * (columns as u64) / 2,
                    ),
                    (
                        "weight_scale",
                        DType::F8E4M3,
                        vec![rows, columns / group],
                        (rows as u64) * (columns as u64) / group as u64,
                    ),
                    ("weight_scale_2", DType::F32, vec![], 4),
                    ("input_scale", DType::F32, vec![], 4),
                ] {
                    expected.insert(
                        format!("{prefix}.{suffix}"),
                        ExpectedTensor {
                            dtype: dtype.clone(),
                            shape,
                            bytes,
                        },
                    );
                }
            }
        }
    }
    let backbone = expected
        .keys()
        .filter(|name| name.starts_with("layers.") && name.contains(".ffn.experts."))
        .count();
    ensure!(
        backbone == text.num_hidden_layers * text.n_routed_experts * 3 * 4,
        "NVFP4 routed-expert tensor count mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;


    pub(super) fn official_config() -> OfficialV41Config {
        OfficialV41Config::from_json(include_bytes!("official-v41-config.json")).unwrap()
    }

    #[test]
    fn native_layer_census_checks_every_expert_and_source_header() {
        let config = official_config();
        let mut shape = RoutedExpertShape::of_v41(&config);
        shape.layers = 1;
        shape.experts = 2;
        let mut tensors = Vec::new();
        for expert in 0..shape.experts {
            for (slot, suffix) in ["w1.weight", "w3.weight", "w2.weight", "w1.scale", "w3.scale", "w2.scale"]
                .into_iter().enumerate() {
                let divisor = if slot < 3 { 2 } else { 32 };
                let name = format!("layers.0.ffn.experts.{expert}.{suffix}");
                tensors.push(V41Tensor { shard: "unused".into(), placement: placement(&name),
                    metadata: SafetensorsTensorMetadata { name,
                        dtype: if slot < 3 { DType::I8 } else { DType::F8E8M0 },
                        shape: if slot % 3 == 2 { vec![shape.hidden, shape.intermediate / divisor] }
                            else { vec![shape.intermediate, shape.hidden / divisor] },
                        byte_offset: 0, byte_length: (shape.hidden * shape.intermediate / divisor) as u64 } });
            }
        }
        tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
        let mut catalog = OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(config), experts: shape, snapshot: PathBuf::new(), tensors,
            exl3: None, nvfp4: None, fp8: None };
        catalog.validate_native_spark_layer(0).unwrap();
        for index in 0..catalog.tensors.len() {
            let valid = catalog.tensors[index].clone();
            catalog.tensors[index].metadata.dtype = DType::Bf16;
            assert!(catalog.validate_native_spark_layer(0).is_err());
            catalog.tensors[index] = valid.clone();
            catalog.tensors[index].metadata.shape.swap(0, 1);
            assert!(catalog.validate_native_spark_layer(0).is_err());
            catalog.tensors[index] = valid.clone();
            catalog.tensors[index].metadata.byte_length -= 1;
            assert!(catalog.validate_native_spark_layer(0).is_err());
            catalog.tensors[index] = valid.clone();
            catalog.tensors[index].placement = V41TensorPlacement::CoordinatorRtx;
            assert!(catalog.validate_native_spark_layer(0).is_err());
            catalog.tensors[index] = valid;
        }
        catalog.tensors.pop();
        assert!(catalog.validate_native_spark_layer(0).is_err());
        assert!(catalog.validate_native_spark_layer(1).is_err());
    }

    #[test]
    fn exact_k32_mount_and_push_reconstruct_every_source_plane() -> Result<()> {
        use std::os::unix::fs::FileExt;
        use crate::push_load::builder::{Builder, Destination};
        let hidden = 256;
        for intermediate in [2048, 2304, 3072] {
            let dir = tempfile::tempdir()?;
            let suffixes = ["w1.weight", "w3.weight", "w2.weight", "w1.scale", "w3.scale", "w2.scale"];
            let descriptions = suffixes.iter().enumerate().map(|(slot, suffix)| {
                let divisor = if slot < 3 { 2 } else { 32 };
                let shape = if slot % 3 == 2 { vec![hidden, intermediate / divisor] }
                    else { vec![intermediate, hidden / divisor] };
                (format!("layers.0.ffn.experts.0.{suffix}"),
                    if slot < 3 { "I8" } else { "F8_E8M0" }, shape)
            }).collect::<Vec<_>>();
            let path = dir.path().join("fixture.safetensors");
            crate::plan::testing::write_safetensors(&path, &descriptions);
            let metadata = crate::read_safetensors_metadata(&path)?;
            let file = std::fs::OpenOptions::new().write(true).open(&path)?;
            let mut originals = std::collections::BTreeMap::new();
            for tensor in &metadata {
                let slot = suffixes.iter().position(|suffix| tensor.name.ends_with(suffix)).unwrap();
                let pitch = tensor.shape[1];
                let bytes = (0..tensor.byte_length as usize).map(|i|
                    ((i / pitch * 73 + i % pitch * 37 + (i % pitch) / 251 + slot * 53) % 251 + 1) as u8)
                    .collect::<Vec<_>>();
                file.write_all_at(&bytes, tensor.byte_offset)?;
                originals.insert(slot, bytes);
            }
            // Alias one six-plane safetensors payload at every absolute layer;
            // only ownership changes, so reconstruction has an independent oracle.
            let mut tensors = Vec::new();
            for layer in 0..8 { for expert in 0..2 { for source in &metadata {
                let mut metadata = source.clone();
                metadata.name = metadata.name.replace("layers.0.", &format!("layers.{layer}."))
                    .replace("experts.0.", &format!("experts.{expert}."));
                let axis = usize::from(metadata.name.contains(".w2."));
                tensors.push(V41Tensor { shard: "fixture.safetensors".into(), metadata,
                    placement: V41TensorPlacement::BackboneExpertTp4 { layer, expert, axis } });
            }}}
            tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
            let catalog = OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(),
                format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
                config: None, experts: RoutedExpertShape { layers: 8, first_layer: 0, experts: 2,
                    topk: 1, hidden, intermediate, draft_stages: 0, draft_experts: 0,
                    activation: cuteafd_core::ExpertActivation::SiluClamp10 },
                snapshot: dir.path().into(), tensors, exl3: None, nvfp4: None, fp8: None };
            for world in 2..=8 { for layer in 0..world {
                let mut reconstructed = originals.values().map(|bytes| vec![0u8; bytes.len()]).collect::<Vec<_>>();
                let mut coverage = vec![0u8; intermediate / 32];
                for rank in 0..world {
                    let unit = cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world);
                    let units = intermediate / unit;
                    let canonical = if units % world == 0 { rank } else { (rank + world - layer) % world };
                    let first = (canonical * (units / world) + canonical.min(units % world)) * unit;
                    let width = (units / world + usize::from(canonical < units % world)) * unit;
                    coverage[first / 32..(first + width) / 32].iter_mut().for_each(|n| *n += 1);
                    let staging = catalog.expert_staging(crate::V41ExpertSelection::BackboneTp {
                        layer, expert: rank % 2, world, rank })?;
                    assert_eq!(staging.intermediate_size(), width);
                    let mut raw = vec![0; staging.staging_bytes()];
                    staging.prefetch()?;
                    staging.read_into(&mut raw, &mut vec![0; staging.minimum_read_scratch_bytes() * hidden])?;
                    let mut builder = Builder::new(dir.path(), vec![raw.len() as u64]);
                    builder.v41_regions(&catalog, staging.tensor_names(), staging.tensor_ranges(),
                        world as u32, rank as u32, Destination { rank: 0, offset: 0, bytes: raw.len() as u64 })?;
                    let pushed = builder.finish()?;
                    let mut landed = vec![0; raw.len()];
                    let file = File::open(&path)?;
                    for entry in &pushed.plan.entries {
                        for (source, destination) in pushed.plan.patterns[entry.pattern as usize].runs() {
                            let start = (entry.dst_base + destination) as usize;
                            let bytes = pushed.plan.patterns[entry.pattern as usize].run as usize;
                            file.read_exact_at(&mut landed[start..start + bytes], entry.src_base + source)?;
                        }
                    }
                    assert_eq!(landed, raw, "I{intermediate} TP{world} L{layer} R{rank}: push/mount");
                    for (slot, range) in staging.tensor_ranges().iter().enumerate() {
                        let divisor = if slot < 3 { 2 } else { 32 };
                        let down = slot % 3 == 2;
                        let pitch = if down { intermediate / divisor } else { hidden / divisor };
                        let count = if down { hidden } else { width };
                        let row_width = if down { width / divisor } else { pitch };
                        let offset = if down { first / divisor } else { first * pitch };
                        assert_eq!(range.len(), count * row_width);
                        for row in 0..count {
                            let source = offset + row * pitch;
                            let actual = &raw[range.start + row * row_width..range.start + (row + 1) * row_width];
                            assert_eq!(actual, &originals[&slot][source..source + row_width],
                                "I{intermediate} TP{world} L{layer} R{rank} plane{slot} row{row}");
                            reconstructed[slot][source..source + row_width].copy_from_slice(actual);
                        }
                    }
                }
                assert!(coverage.iter().all(|&n| n == 1));
                for slot in 0..6 { assert_eq!(reconstructed[slot], originals[&slot]); }
            }}
            // Equal NVFP4 geometry remains explicitly separate from MXFP4 rotation.
            for world in [5, 7] {
                assert!(super::super::v41_expert_staging::V41BackboneTpGeometry::equal(
                    intermediate, hidden, world, 0).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn minimax_dispatch_uses_native_experts_before_v41_text_config() -> Result<()> {
        use crate::plan::testing::{t, write_snapshot};
        let dir = tempfile::tempdir()?;
        let mut config = crate::families::minimax_m3::config::tests::release_config();
        config["text_config"]["num_hidden_layers"] = 4.into();
        config["text_config"]["num_local_experts"] = 4.into();
        config["text_config"]["moe_layer_freq"] = serde_json::json!([0, 0, 0, 1]);
        for key in ["sparse_attention_freq", "sparse_disable_index_value"] {
            config["text_config"]["sparse_attention_config"][key].as_array_mut().unwrap().truncate(4);
        }
        let norm = "language_model.model.layers.3.post_attention_layernorm.weight";
        let shared = "language_model.model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight";
        let mut headers = vec![t(norm, "BF16", &[6144]), t(shared, "F8_E4M3", &[3072, 6144])];
        for expert in 0..4 {
            for (stem, n, k) in [("w1", 3072, 6144), ("w3", 3072, 6144), ("w2", 6144, 3072)] {
                let name = format!("language_model.model.layers.3.block_sparse_moe.experts.{expert}.{stem}");
                headers.extend([t(format!("{name}.weight_packed"), "U8", &[n, k / 2]),
                    t(format!("{name}.weight_scale"), "F8_E4M3", &[n, k / 16]),
                    t(format!("{name}.weight_global_scale"), "F32", &[]),
                    t(format!("{name}.input_global_scale"), "F32", &[])]);
            }
        }
        write_snapshot(dir.path(), &config, &headers, None);
        let catalog = read_expert_catalog(dir.path())?;
        assert_eq!((catalog.experts.first_layer, catalog.experts.layers), (3, 4));
        assert_eq!((catalog.experts.hidden, catalog.experts.intermediate), (6144, 3072));
        let fp8 = catalog.fp8().context("MiniMax did not select the native worker")?;
        assert_eq!(fp8.format(), crate::formats::fp8_experts::ExpertFormat::Nvfp4);
        fp8.validate_layer(3)?;
        assert!(!fp8.has_layer(2));
        assert_eq!(catalog.tensors.len(), 2);
        assert!(catalog.tensor(norm).is_ok());
        assert!(catalog.tensor(shared).is_ok());
        assert!(catalog.tensor("language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_packed").is_err());
        config["text_config"]["moe_layer_freq"] = serde_json::json!([0, 1, 0, 1]);
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config)?)?;
        assert!(format!("{:#}", read_expert_catalog(dir.path()).unwrap_err()).contains("not contiguous"));
        Ok(())
    }

    #[test]
    fn kimi_dispatch_uses_declared_family_before_v41_text_config() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let v41: serde_json::Value = serde_json::from_slice(include_bytes!("official-v41-config.json"))?;
        assert!(!kimi_catalog_config(&v41));
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&v41)?)?;
        let direct = format!("{:#}", read_official_v41_catalog(dir.path()).unwrap_err());
        let dispatched = format!("{:#}", read_expert_catalog(dir.path()).unwrap_err());
        assert_eq!(dispatched, direct, "V4.1 must retain its official catalog route");
        for (model_type, architecture) in [
            ("kimi_k3", "KimiK3ForConditionalGeneration"),
            ("kimi_k31", "KimiK31ForConditionalGeneration"),
        ] {
            let mut kimi = crate::plan::testing::kimi_k3_config();
            kimi["model_type"] = model_type.into();
            kimi["architectures"] = serde_json::json!([architecture]);
            if model_type == "kimi_k31" {
                kimi["text_config"]["dsa_config"] = serde_json::json!({
                    "dsa_layers": kimi["text_config"]["linear_attn_config"]["full_attn_layers"],
                    "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
                    "index_rope_dim": 0, "index_k_norm_type": "layernorm",
                    "index_topk_freq": 1, "index_skip_topk_offset": 1,
                });
            }
            assert!(kimi_catalog_config(&kimi), "{model_type} must route to Kimi catalog");
            kimi["quantization_config"]["quant_method"] = "unsupported".into();
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&kimi)?)?;
            let error = format!("{:#}", read_expert_catalog(dir.path()).unwrap_err());
            assert!(error.contains("Kimi Spark experts require"), "{model_type}: {error}");
            kimi.as_object_mut().unwrap().remove("model_type");
            assert!(kimi_catalog_config(&kimi), "declared architecture {architecture} also identifies Kimi");
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&kimi)?)?;
            let arch_error = format!("{:#}", read_expert_catalog(dir.path()).unwrap_err());
            assert!(arch_error.contains("Kimi Spark experts require"), "{architecture}: {arch_error}");
        }
        assert!(!kimi_catalog_config(&serde_json::json!({"text_config": {"hidden_size": 7168}})),
            "nested shape alone cannot choose Kimi");
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only isolated startup RSS trace; requires CUTEAFD_KIMI_EXL3_SNAPSHOT"]
    fn mounted_expert_startup_host_rss() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("checkpoint required")?;
        let snapshot = Path::new(&snapshot);
        let sample = |phase: &str| -> Result<()> {
            let status = std::fs::read_to_string("/proc/self/status")?;
            let fields = status.lines().filter(|line| line.starts_with("VmRSS:") || line.starts_with("VmHWM:"))
                .collect::<Vec<_>>().join(" ");
            eprintln!("expert startup CPU RSS: phase={phase} {fields}");
            Ok(())
        };
        sample("start")?;
        // Mirror the shared worker's host-only startup, stopping before native load.
        let inventory = crate::plan::Checkpoint::inventory(snapshot)?;
        sample("inventory")?;
        let catalog = read_expert_catalog(snapshot)?;
        sample("catalog_before_native")?;
        let identity = crate::plan::checkpoint::identity::CheckpointIdentity::from_snapshot(snapshot, None)?;
        assert!(!identity.fingerprint.is_empty());
        sample("identity")?;
        let status = std::fs::read_to_string("/proc/self/status")?;
        let peak_kib: u64 = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))
            .context("peak RSS unavailable")?.split_whitespace().next().context("peak RSS empty")?.parse()?;
        ensure!(peak_kib < 1536 * 1024, "metadata startup exceeded 1.5 GiB peak: {peak_kib} KiB");
        assert_eq!(catalog.routed_experts().geometry()?.family(), Some("kimik3"));
        assert!(inventory.weight_map.len() > 900_000);
        drop(inventory);
        sample("inventory_dropped")?;
        drop(catalog);
        sample("catalog_dropped")?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_KIMI_EXL3_SNAPSHOT; reads headers and metadata, not weight payloads"]
    fn mounted_kimi_exl3_catalog_and_six_rank_residency() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("Kimi snapshot not set")?;
        let snapshot = Path::new(&snapshot);
        let mut catalog = read_expert_catalog(snapshot)?;
        catalog.select_draft(crate::plan::spec::DraftOwnership::None)?;
        assert_eq!(catalog.routed_experts().geometry()?.family(), Some("kimik3"));
        let manifest = catalog.exl3().context("Kimi EXL3 manifest absent")?;
        assert_eq!(manifest.projections.len(), 92 * 896 * 3);
        assert_eq!(manifest.decoder_tiers(), &[2, 3]);
        for layer in 1..=4 {
            for rank in 0..6 {
                let plan = manifest.residency(crate::V41Exl3Layer::Backbone(layer), 6, rank)?;
                assert_eq!((plan.experts, plan.intermediate, plan.intermediate_start), (896, 512, rank * 512));
                plan.device_arena_layout()?;
                for load in &plan.loads {
                    let tensor = catalog.tensor(&load.tensor)?;
                    ensure!(tensor.placement == V41TensorPlacement::BackboneExl3,
                        "Kimi expert was not assigned to Spark residency");
                    let stem = load.tensor.rsplit_once('.').context("missing tensor suffix")?.0;
                    manifest.projections[stem].validate_tensor(&tensor.metadata)?;
                    catalog.exl3_tensor_slice(&load.tensor, 6, rank)?;
                }
            }
        }
        let headers = crate::plan::files::open_role(snapshot, crate::plan::files::ReadRole::Spark { rank: 0, world: 6 })?;
        let recipe = crate::plan::experts::checkpoint_spark_recipe(&headers, 6, &[1, 2, 3, 4])?;
        assert_eq!(recipe.widths, vec![512; 6]);
        let spark_manifest = std::env::var_os("CUTEAFD_KIMI_SPARK_PROGRAM_MANIFEST")
            .context("set CUTEAFD_KIMI_SPARK_PROGRAM_MANIFEST to the sealed Spark inventory")?;
        let spark_manifest = Path::new(&spark_manifest);
        let packages = std::env::var_os("CUTEAFD_KIMI_SPARK_PACKAGE")
            .context("set CUTEAFD_KIMI_SPARK_PACKAGE to the sealed Spark package")?;
        let packages = Path::new(&packages);
        crate::families::kimi_k3::validate_expert_inventory_for_codebook(
            spark_manifest, packages, manifest.codebook(),
        )?;
        for rank in 0..6 {
            recipe.validate_installed(&packages, rank, recipe.slicing, 512)?;
        }
        eprintln!("Kimi CPU startup gate: {} projections; six ranks x four hosted layers; recipe {:?}",
            manifest.projections.len(), recipe.required_layouts);
        Ok(())
    }

    #[test]
    fn layer_ordinals_follow_header_segments_not_a_wrapper_allowlist() {
        for prefix in ["model", "model.language_model", "language_model.model", "custom.encoder.text"] {
            assert_eq!(hf_layer(&format!("{prefix}.layers.17.block_sparse_moe.experts.895.gate_proj.trellis")), Some(17));
        }
        for name in ["mtp.layers.0.mlp.experts.0.gate_proj.trellis", "model.layers.bad.weight", "layers_not.2.weight"] {
            assert_eq!(hf_layer(name), None);
        }
    }

    fn assert_glm_coordinator_tensors(catalog: &OfficialV41Catalog) {
        for name in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"] {
            let tensor = catalog.tensor(name).unwrap();
            assert_eq!(tensor.placement, V41TensorPlacement::CoordinatorRtx);
            assert_eq!(tensor.metadata.dtype, DType::Bf16);
        }
    }

    #[test]
    fn bundled_dspark_selection_keeps_all_published_ml4_names_only_when_requested() -> Result<()> {
        use crate::plan::{spec::DraftOwnership, testing};
        let dir = tempfile::tempdir()?;
        testing::write_mistral_large4_snapshot(dir.path(), None, true);
        let published: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/ml4-published-native-headers.json"))?;
        let names = published["headers"].as_object().unwrap().keys()
            .filter(|name| name.starts_with("mtp_dspark.")).collect::<Vec<_>>();
        assert_eq!(names.len(), 38);
        let checkpoint = crate::plan::Checkpoint::inventory(dir.path())?;
        let family = crate::plan::family::detect(&checkpoint).unwrap();
        let model = family.open(&checkpoint)?;
        assert!(matches!(model.spec().speculator,
            Some(crate::plan::spec::SpeculatorSpec::BundledDspark { layers: 3 })));
        for requested in [false, true] {
            let mut selected = read_expert_catalog(dir.path())?;
            let ownership = selected.bundled_dspark_ownership(requested)?;
            assert_eq!(ownership, if requested { DraftOwnership::BundledDspark } else { DraftOwnership::None });
            selected.select_draft(ownership)?;
            for name in &names { assert_eq!(selected.tensor(name).is_ok(), requested, "{name}"); }
        }
        let mut missing = read_expert_catalog(dir.path())?;
        missing.tensors.retain(|tensor| !names.iter().any(|name| **name == tensor.metadata.name));
        assert!(missing.bundled_dspark_ownership(true).unwrap_err().is::<MissingBundledDspark>());
        Ok(())
    }

    #[test]
    fn glm_fp8_catalog_keeps_coordinator_tensors_before_and_after_draft_selection() {
        use crate::plan::testing::{fp8, glm5_config, t, write_snapshot};
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = vec![
            t("model.embed_tokens.weight", "BF16", &[64, 6144]),
            t("lm_head.weight", "BF16", &[64, 6144]),
            t("model.norm.weight", "BF16", &[6144]),
            t("model.layers.2.enorm.weight", "BF16", &[6144]),
        ];
        for layer in [1, 2] {
            for (projection, rows, cols) in [("gate_proj", 2048, 6144),
                ("up_proj", 2048, 6144), ("down_proj", 6144, 2048)] {
                tensors.extend(fp8(&format!("model.layers.{layer}.mlp.experts.0.{projection}"), rows, cols, None));
            }
        }
        let mut config = glm5_config();
        config["num_nextn_predict_layers"] = serde_json::json!(1);
        write_snapshot(dir.path(), &config, &tensors, None);
        let mut catalog = read_expert_catalog(dir.path()).unwrap();
        assert_glm_coordinator_tensors(&catalog);
        assert!(catalog.tensor("model.layers.1.mlp.experts.0.gate_proj.weight").is_err());
        assert!(catalog.tensor("model.layers.2.enorm.weight").is_ok());
        assert_eq!(catalog.bundled_dspark_ownership(false).unwrap(), crate::plan::spec::DraftOwnership::None,
            "external DFlash2 does not claim target checkpoint drafter tensors");
        assert!(catalog.bundled_dspark_ownership(true).unwrap_err().is::<MissingBundledDspark>());
        catalog.select_draft(catalog.bundled_dspark_ownership(false).unwrap()).unwrap();
        assert_glm_coordinator_tensors(&catalog);
        assert!(catalog.tensor("model.layers.2.enorm.weight").is_err());
        assert!(catalog.fp8().unwrap().has_layer(1));
        assert!(!catalog.fp8().unwrap().has_layer(2));
    }

    #[test]
    #[ignore = "requires CUTEAFD_GLM_FP8_SNAPSHOT and CUTEAFD_GLM_EXL3_SNAPSHOT"]
    fn mounted_glm_fp8_and_exl3_keep_coordinator_tensors() {
        for key in ["CUTEAFD_GLM_FP8_SNAPSHOT", "CUTEAFD_GLM_EXL3_SNAPSHOT"] {
            let snapshot = std::env::var_os(key).expect(key);
            let mut catalog = read_expert_catalog(Path::new(&snapshot)).unwrap();
            assert_eq!(catalog.fp8().is_some(), key == "CUTEAFD_GLM_FP8_SNAPSHOT");
            assert_eq!(catalog.exl3().is_some(), key == "CUTEAFD_GLM_EXL3_SNAPSHOT");
            assert_glm_coordinator_tensors(&catalog);
            catalog.select_draft(crate::plan::spec::DraftOwnership::None).unwrap();
            assert_glm_coordinator_tensors(&catalog);
        }
    }

    #[test]
    fn checkpoint_contract_keeps_native_types_and_local_draft_experts() {
        let tensors = expected_tensors().unwrap();
        assert_eq!(tensors["head.weight"].dtype, DType::Bf16);
        assert_eq!(tensors["layers.0.attn.wo_a.weight"].dtype, DType::F8E4M3);
        assert_eq!(tensors["layers.0.attn.wo_a.scale"].shape, [256, 128]);
        assert_eq!(
            tensors["mtp.0.ffn.experts.127.w1.weight"].shape,
            [2304, 2560]
        );
        assert!(!tensors.contains_key("mtp.0.ffn.experts.128.w1.weight"));
        assert_eq!(
            placement("mtp.0.ffn.experts.127.w1.weight"),
            V41TensorPlacement::CoordinatorRtx
        );
        assert_eq!(
            placement("layers.39.ffn.experts.383.w2.scale"),
            V41TensorPlacement::BackboneExpertTp4 {
                layer: 39,
                expert: 383,
                axis: 1
            }
        );
        assert_eq!(
            placement("layers.14.engram.embed.weight"),
            V41TensorPlacement::HostMappedEngram
        );
    }
    #[test]
    fn selected_bundled_dspark_keeps_tensors_and_worker_selection_drops_them() {
        use crate::plan::spec::DraftOwnership;
        let dir = tempfile::tempdir().unwrap();
        let cfg = official_config();
        let names = ["layers.0.ffn.experts.0.w1.weight", "mtp.0.ffn.experts.0.w1.weight", "mtp.0.main_norm.weight"];
        std::fs::write(dir.path().join("config.json"), include_bytes!("official-v41-config.json")).unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), serde_json::json!({
            "weight_map": names.iter().map(|name| (*name, "fixture.safetensors")).collect::<BTreeMap<_, _>>()
        }).to_string()).unwrap();
        let shape = RoutedExpertShape::of_v41(&cfg);
        let mut catalog = OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(cfg), experts: shape, snapshot: dir.path().to_path_buf(),
            tensors: names.iter().map(|name| V41Tensor {
                shard: "fixture.safetensors".into(), placement: placement(name),
                metadata: SafetensorsTensorMetadata { name: (*name).into(), dtype: DType::Bf16,
                    shape: vec![128], byte_offset: 0, byte_length: 256 },
            }).collect(), exl3: Some(crate::V41Exl3Manifest {
                experts: shape, naming: crate::V41Exl3Naming::CheckpointNative,
                codebook: crate::formats::exl3_storage::Exl3Codebook::Mcg,
                projections: names[..2].iter().map(|name| {
                    let name = name.strip_suffix(".weight").unwrap().to_owned();
                    (name.clone(), crate::V41Exl3Projection { name, kind: crate::V41Exl3ProjectionKind::Gate,
                        codebook: crate::formats::exl3_storage::Exl3Codebook::Mcg,
                        bits: 4, input_features: 128, output_features: 128 })
                }).collect(), decoder_tiers: vec![4],
                storage: crate::formats::exl3_storage::Exl3StorageSource::Headers,
                ling3: None,
                resident_bytes: Default::default(),
            }), nvfp4: None, fp8: None,
        };
        // Keep the frozen selection after its on-disk metadata is removed.
        let view = crate::plan::checkpoint::CheckpointView::select(dir.path(),
            crate::plan::checkpoint::CoreView::Original).unwrap();
        let fingerprint = view.fingerprint().to_owned();
        catalog.source = CatalogSource::Selected(view);
        std::fs::remove_file(dir.path().join("config.json")).unwrap();
        std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
        assert_eq!(catalog.inventory().unwrap().view.unwrap().fingerprint(), fingerprint);
        assert_eq!(catalog.bundled_dspark_ownership(true).unwrap(), DraftOwnership::BundledDspark);
        catalog.select_draft(DraftOwnership::selected("deepseek_v41", "dspark")).unwrap();
        assert_eq!(catalog.tensors.len(), 3);
        assert_eq!(catalog.exl3().unwrap().projections.len(), 2);
        assert_eq!(catalog.experts, shape);
        catalog.select_draft(DraftOwnership::None).unwrap();
        assert_eq!(catalog.tensors.len(), 1);
        assert_eq!(catalog.tensors[0].metadata.name, names[0]);
        assert_eq!(catalog.experts.draft_stages, 0);
        assert_eq!(catalog.experts.draft_experts, 0);
        assert_eq!(catalog.experts.layers, shape.layers);
        let manifest = catalog.exl3().unwrap();
        assert_eq!(manifest.projections.len(), 1);
        assert!(manifest.projections.keys().all(|name| !name.starts_with("mtp.")));
        assert_eq!(manifest.experts.draft_stages, 0);
        assert_eq!(manifest.experts.draft_experts, 0);
    }

    #[test]
    fn role_catalog_opens_only_shards_with_needed_tensors() {
        use std::io::Write;
        // Shard 1 holds the vision tensors and is the only shard on disk; the
        // rest (Engram included) are indexed but absent, as on a Spark host.
        let vision = |name: &str| name.starts_with("vision.") || name.starts_with("aligner.")
            || name.starts_with("image_");
        let expected = expected_tensors().unwrap();
        let shard = |i: usize| format!("model-{i:05}-of-00048.safetensors");
        let weight_map: BTreeMap<_, _> = expected.keys().enumerate().map(|(i, name)| {
            (name.clone(), if vision(name) { shard(1) } else { shard(2 + i % 47) })
        }).collect();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), include_bytes!("official-v41-config.json")).unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": weight_map }).to_string()).unwrap();
        let mut header = serde_json::Map::new();
        let mut offset = 0u64;
        for (name, spec) in expected.iter().filter(|(name, _)| vision(name)) {
            let dtype = match spec.dtype { DType::Bf16 => "BF16", DType::F32 => "F32", _ => unreachable!() };
            header.insert(name.clone(), serde_json::json!({
                "dtype": dtype, "shape": spec.shape, "data_offsets": [offset, offset + spec.bytes] }));
            offset += spec.bytes;
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut file = File::create(dir.path().join(shard(1))).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.set_len(8 + header.len() as u64 + offset).unwrap();

        let error = format!("{:#}", read_official_v41_catalog(dir.path()).unwrap_err());
        assert!(error.contains("role full catalog needs tensor") && error.contains(&shard(2)), "{error}");
        let catalog = read_official_v41_role_catalog(dir.path(), "vision", vision).unwrap();
        assert_eq!(catalog.tensors().len(), expected.keys().filter(|name| vision(name)).count());
        let norm = catalog.tensor("vision.norm.weight").unwrap();
        assert_eq!((norm.shard.as_str(), norm.metadata.dtype.clone()), (shard(1).as_str(), DType::Bf16));
        let error = format!("{:#}", read_official_v41_role_catalog(dir.path(), "vision",
            |name| vision(name) || name == "layers.1.engram.embed.scale").unwrap_err());
        assert!(error.contains("role vision needs tensor layers.1.engram.embed.scale"), "{error}");
    }
    #[test]
    fn strided_role_catalog_requires_declared_exact_headers_and_maps_one_table() -> Result<()> {
        use std::io::Write;
        let dir = tempfile::tempdir()?;
        let mut config: serde_json::Value = serde_json::from_slice(include_bytes!("official-v41-config.json"))?;
        let mut parts = serde_json::Map::new();
        let mut expected = expected_tensors()?;
        for layer in [1, 14] {
            let prefix = format!("layers.{layer}.engram.embed");
            let weight = expected.remove(&format!("{prefix}.weight")).unwrap();
            expected.remove(&format!("{prefix}.scale")).unwrap();
            let chunk = weight.shape[0].div_ceil(3);
            let mut declared = Vec::new();
            for number in 0..3 {
                let rows = chunk.min(weight.shape[0] - number * chunk);
                let name = format!("{prefix}.strided_{number:05}");
                declared.push(serde_json::json!({"tensor": name, "rows": rows}));
                expected.insert(name, ExpectedTensor { dtype: DType::U8,
                    shape: vec![rows, 264], bytes: rows as u64 * 264 });
            }
            parts.insert(layer.to_string(), declared.into());
        }
        config["engram_storage"] = serde_json::json!({"layout": "fp8_row_interleaved_v1",
            "weight_bytes": 256, "scale_bytes": 8, "tensor_suffix": "strided", "parts": parts});
        std::fs::write(dir.path().join("config.json"), config.to_string())?;
        let selected = |name: &str| name.contains(".engram.embed.strided_");
        let shard = |i: usize| format!("model-{i:05}-of-00048.safetensors");
        let part_shard = |name: &str| {
            let fields: Vec<_> = name.split('.').collect();
            format!("engram-{:02}-part-{}.safetensors", fields[1].parse::<usize>().unwrap(),
                fields[4].strip_prefix("strided_").unwrap())
        };
        let mut weight_map: BTreeMap<_, _> = expected.keys().enumerate().map(|(i, name)| {
            (name.clone(), if selected(name) { part_shard(name) } else { shard(1 + i % 48) })
        }).collect();
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(&index, serde_json::json!({"weight_map": weight_map}).to_string())?;
        let write_header = |dtype: &str, width: usize| -> Result<()> {
            for (name, spec) in expected.iter().filter(|(name, _)| selected(name)) {
                let header = serde_json::to_vec(&serde_json::json!({name: {"dtype": dtype,
                    "shape": [spec.shape[0], width], "data_offsets": [0, spec.bytes]}}))?;
                let mut file = File::create(dir.path().join(part_shard(name)))?;
                file.write_all(&(header.len() as u64).to_le_bytes())?;
                file.write_all(&header)?;
                file.set_len(8 + header.len() as u64 + spec.bytes)?;
            }
            Ok(())
        };
        write_header("U8", 264)?;
        let catalog = read_official_v41_role_catalog(dir.path(), "engram", selected)?;
        assert_eq!(catalog.tensors().len(), 6);
        // SAFETY: this immutable sparse fixture outlives both mapped tables.
        let table = unsafe { catalog.map_engram(1)? };
        assert!(table.is_strided());
        assert!(table.scales().is_none());
        assert_eq!(table.weights().row_bytes(), 264);
        drop(table);
        let mut generic = cuteafd_core::TensorCatalog {
            model_id: "synthetic-strided".into(), snapshot_path: dir.path().to_string_lossy().into(),
            facts: Default::default(), tensors: catalog.tensors().iter().filter(|t| t.metadata.name.starts_with("layers.1.")).map(|t| {
                cuteafd_core::TensorInfo { name: t.metadata.name.clone(), file: t.shard.clone(),
                    dtype: t.metadata.dtype.clone(), shape: t.metadata.shape.clone(),
                    byte_offset: t.metadata.byte_offset, byte_length: t.metadata.byte_length,
                    role: cuteafd_core::TensorRole::Other, layer_id: Some(1), expert_id: None,
                    is_quantization_metadata: false }
            }).collect(),
        };
        // SAFETY: the sparse fixture is immutable while this mapped table is alive.
        let generic_table = unsafe { crate::EngramTable::from_catalog(&generic, 1)? };
        assert_eq!(generic_table.weights().rows(), 384_006_168);
        let boundary = generic.tensors[0].shape[0] as u64;
        let mut gathered = [1; 4 * 264];
        generic_table.weights().gather_into(&[boundary - 1, boundary, boundary + 1, 384_006_167], &mut gathered)?;
        assert_eq!(gathered, [0; 4 * 264]);
        drop(generic_table);
        generic.tensors[1].shape[0] -= 1;
        // SAFETY: unchanged fixture; invalid catalog is rejected before mapping.
        assert!(unsafe { crate::EngramTable::from_catalog(&generic, 1) }.is_err());
        write_header("I8", 264)?;
        assert!(read_official_v41_role_catalog(dir.path(), "engram", selected).is_err());
        write_header("U8", 263)?;
        assert!(read_official_v41_role_catalog(dir.path(), "engram", selected).is_err());
        write_header("U8", 264)?;
        weight_map.insert("layers.1.engram.embed.weight".into(), shard(1));
        std::fs::write(&index, serde_json::json!({"weight_map": weight_map}).to_string())?;
        assert!(read_official_v41_role_catalog(dir.path(), "engram", selected).is_err());
        weight_map.remove("layers.1.engram.embed.weight");
        std::fs::write(&index, serde_json::json!({"weight_map": weight_map}).to_string())?;
        config.as_object_mut().unwrap().remove("engram_storage");
        std::fs::write(dir.path().join("config.json"), config.to_string())?;
        assert!(read_official_v41_role_catalog(dir.path(), "engram", selected).is_err());
        Ok(())
    }

    #[test]
    fn immutable_catalog_arena_cache_matches_native_ranks_and_draft_selection_clears_it() -> Result<()> {
        let manifest = super::super::v41_exl3_residency::tests::fixture_geometry(&[2, 3], 5120, 2304, 16);
        let mut catalog = OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: None, experts: manifest.experts, snapshot: PathBuf::new(), tensors: Vec::new(),
            exl3: Some(manifest), nvfp4: None, fp8: None };
        for world in [1, 2, 4, 6] {
            let expected = (0..world).map(|rank| {
                let plan = catalog.exl3().unwrap().balanced_residency(crate::V41Exl3Layer::Backbone(0), world, rank)?;
                Ok(plan.device_arena_layout()?.1 as u64)
            }).collect::<Result<Vec<_>>>()?;
            for _ in 0..3 { assert_eq!(catalog.exl3_spark_arena_bytes(0, world)?, expected); }
        }
        assert_eq!(catalog.exl3_arena_bytes.lock().unwrap().len(), 4);
        assert!(catalog.exl3_spark_arena_bytes(catalog.experts.layers, 6).is_err());
        assert!(catalog.exl3_spark_arena_bytes(0, 0).is_err());
        assert!(catalog.exl3_spark_arena_bytes(0, 9).is_err());
        catalog.select_draft(crate::plan::spec::DraftOwnership::selected("deepseek_v41", "dspark"))?;
        assert!(catalog.exl3_arena_bytes.lock().unwrap().is_empty());
        assert_eq!(catalog.exl3_spark_arena_bytes(0, 6)?.len(), 6);
        Ok(())
    }

    #[test]
    fn rejects_same_byte_count_with_wrong_representation() {
        let spec = ExpectedTensor {
            dtype: DType::I8,
            shape: vec![2304, 2560],
            bytes: 5898240,
        };
        let mut tensor = SafetensorsTensorMetadata {
            name: "expert".into(),
            dtype: DType::I8,
            shape: vec![2304, 2560],
            byte_offset: 8,
            byte_length: 5898240,
        };
        validate_tensor(&tensor, &spec).unwrap();
        tensor.shape = vec![2560, 2304];
        assert!(validate_tensor(&tensor, &spec).is_err());
        tensor.shape = spec.shape.clone();
        tensor.dtype = DType::F8E4M3;
        assert!(validate_tensor(&tensor, &spec).is_err());
        tensor.dtype = DType::I8;
        tensor.byte_length -= 1;
        assert!(validate_tensor(&tensor, &spec).is_err());
    }
    #[test]
    fn tp4_staging_reads_columns_and_rows_beyond_two_gib() {
        use std::os::unix::fs::FileExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixture");
        let offset = (1u64 << 31) + 64;
        let file = File::create(&path).unwrap();
        file.set_len(offset + 32).unwrap();
        file.write_all_at(&(0u8..32).collect::<Vec<_>>(), offset)
            .unwrap();
        let name = "layers.0.ffn.experts.0.w2.weight";
        let mut catalog = OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(official_config()),
            experts: RoutedExpertShape::of_v41(&official_config()),
            exl3: None,
            nvfp4: None,
            fp8: None,
            snapshot: dir.path().into(),
            tensors: vec![V41Tensor {
                shard: "fixture".into(),
                metadata: SafetensorsTensorMetadata {
                    name: name.into(),
                    dtype: DType::I8,
                    shape: vec![4, 8],
                    byte_offset: offset,
                    byte_length: 32,
                },
                placement: V41TensorPlacement::BackboneExpertTp4 {
                    layer: 0,
                    expert: 0,
                    axis: 1,
                },
            }],
        };
        for rank in 0..4 {
            let mut out = [255u8; 8];
            catalog
                .read_device_tensor_into(name, Some(rank), &mut out, &mut [0; 16])
                .unwrap();
            let expected: Vec<_> = (0..4)
                .flat_map(|r| [r * 8 + rank * 2, r * 8 + rank * 2 + 1])
                .map(|v| v as u8)
                .collect();
            assert_eq!(out.as_slice(), expected);
        }
        assert!(catalog.device_tensor_bytes(name, None).is_err());
        assert!(catalog.device_tensor_bytes(name, Some(4)).is_err());
        catalog.tensors[0].placement = V41TensorPlacement::BackboneExpertTp4 {
            layer: 0,
            expert: 0,
            axis: 0,
        };
        let mut out = [0; 8];
        catalog
            .read_device_tensor_into(name, Some(3), &mut out, &mut [])
            .unwrap();
        assert_eq!(out, [24, 25, 26, 27, 28, 29, 30, 31]);
        for axis in 0..2 {
            catalog.tensors[0].placement = V41TensorPlacement::BackboneExpertTp4 { layer: 0, expert: 0, axis };
            let pair = [catalog.backbone_tp2_slice(name, 0).unwrap(), catalog.backbone_tp2_slice(name, 1).unwrap()];
            crate::V41Exl3TensorSlice::validate_pair(pair, 32).unwrap();
            let mut shared = [0; 32];
            let (bytes, storage) = OfficialV41Catalog::count_storage_reads(||
                catalog.read_projection_once(name, &mut shared)).unwrap();
            assert_eq!((bytes, storage), (32, 32));
            for (rank, slice) in pair.into_iter().enumerate() {
                let mut legacy = [0; 16];
                let (_, storage) = OfficialV41Catalog::count_storage_reads(||
                    catalog.read_backbone_tp2_into(name, rank, &mut legacy, &mut [0; 16])).unwrap();
                assert_eq!(storage, if axis == 0 { 16 } else { 32 });
                let pitched: Vec<_> = (0..slice.rows).flat_map(|row| {
                    let start = row * slice.source_row_bytes + slice.column_start_bytes;
                    shared[start..start + slice.selected_row_bytes].iter().copied()
                }).collect();
                assert_eq!(pitched, legacy);
            }
        }
        catalog.tensors[0].placement = V41TensorPlacement::CoordinatorRtx;
        for axis in 0..2 {
            for rank in 0..2 {
                let mut out = [255u8; 20];
                let bytes = catalog.read_coordinator_tp2_into(name, axis, rank, &mut out, &mut [0; 17]).unwrap();
                assert_eq!(bytes, 16);
                let expected: Vec<u8> = if axis == 0 {
                    (rank*16..(rank+1)*16).map(|v| v as u8).collect()
                } else {
                    (0..4).flat_map(|r| (r*8+rank*4..r*8+(rank+1)*4).map(|v| v as u8)).collect()
                };
                assert_eq!(&out[..16], expected);
                assert_eq!(&out[16..], &[255; 4]);
            }
        }
        // V4 stage experts retain coordinator placement but use backbone TP2
        // projection slicing in both paired mount and coordinator-push loads.
        for (projection, axis) in [("w1", 0), ("w3", 0), ("w2", 1)] {
            let name = format!("mtp.0.ffn.experts.0.{projection}.weight");
            catalog.tensors[0].metadata.name = name.clone();
            let pair = [catalog.backbone_tp2_slice(&name, 0).unwrap(), catalog.backbone_tp2_slice(&name, 1).unwrap()];
            crate::V41Exl3TensorSlice::validate_pair(pair, 32).unwrap();
            for rank in 0..2 {
                let mut actual = [0; 16];
                let mut expected = [0; 16];
                catalog.read_backbone_tp2_into(&name, rank, &mut actual, &mut [0; 16]).unwrap();
                catalog.read_coordinator_tp2_into(&name, axis, rank, &mut expected, &mut [0; 16]).unwrap();
                assert_eq!(actual, expected);
            }
        }
        catalog.tensors[0].metadata.name = "mtp.0.main_proj.weight".into();
        assert!(catalog.backbone_tp2_slice("mtp.0.main_proj.weight", 0).is_err());
        catalog.tensors[0].metadata.name = name.into();
        assert!(catalog.read_coordinator_tp2_into(name, 1, 0, &mut [0; 16], &mut [0; 7]).is_err());
        assert!(catalog.read_coordinator_tp2_into(name, 0, 2, &mut [0; 16], &mut []).is_err());
        assert!(catalog.read_coordinator_tp2_into(name, 2, 0, &mut [0; 16], &mut []).is_err());
        assert!(catalog.read_coordinator_tp2_into(name, 0, 0, &mut [0; 15], &mut []).is_err());
        catalog.tensors[0].placement = V41TensorPlacement::HostMappedEngram;
        assert!(catalog.device_tensor_bytes(name, None).is_err());
        assert!(catalog.read_coordinator_tp2_into(name, 0, 0, &mut [0; 16], &mut []).is_err());
    }

    #[test]
    #[ignore = "requires CUTEAFD_NVFP4_SNAPSHOT pointing to a local ModelOpt NVFP4 publication"]
    fn nvfp4_catalog_keeps_native_draft_experts() {
        let path = std::env::var_os("CUTEAFD_NVFP4_SNAPSHOT").expect("CUTEAFD_NVFP4_SNAPSHOT");
        let catalog =
            read_official_v41_catalog(Path::new(&path))
                .unwrap();
        let contract = catalog.nvfp4().expect("NVFP4 contract");
        assert_eq!(contract.group_size, 16);
        let mut tp4 = 0usize;
        let mut replicated = 0usize;
        let mut native_mtp = 0usize;
        let mut nvfp4_scalars = 0usize;
        for tensor in &catalog.tensors {
            let name = &tensor.metadata.name;
            if name.starts_with("layers.") && name.contains(".ffn.experts.") {
                match &tensor.placement {
                    V41TensorPlacement::BackboneExpertTp4 { .. } => tp4 += 1,
                    V41TensorPlacement::BackboneExpertReplicated { .. } => {
                        replicated += 1;
                        if tensor.metadata.dtype == DType::F32 {
                            nvfp4_scalars += 1;
                        }
                    }
                    other => panic!("unexpected NVFP4 placement {other:?} for {name}"),
                }
            } else if name.starts_with("mtp.") && name.contains(".ffn.experts.") {
                native_mtp += 1;
            }
        }
        // 384 experts x 3 projections x (weight, weight_scale) per layer.
        assert_eq!(tp4, 40 * 384 * 3 * 2);
        assert_eq!(replicated, 40 * 384 * 3 * 2);
        assert_eq!(nvfp4_scalars, 40 * 384 * 3 * 2);
        assert_eq!(native_mtp, 3 * 128 * 6);
        println!(
            "NVFP4 catalog: {} tensors, {tp4} TP4 payload/scale, {replicated} replicated, {native_mtp} native draft",
            catalog.tensors.len()
        );
    }


}

#[cfg(test)]
mod expert_staging_tests {
    use super::tests::official_config;
    use super::*;
    use crate::V41ExpertSelection;
    use std::os::unix::fs::FileExt;

    #[test]
    fn native_expert_staging_covers_all_tp_ranks_and_full_experts() {
        let dir = tempfile::tempdir().unwrap();
        let file = File::create(dir.path().join("fixture")).unwrap();
        let mut offset = (1u64 << 31) + 128;
        let specs = expected_tensors().unwrap();
        let mut tensors = Vec::new();
        let suffixes = [
            "w1.weight",
            "w3.weight",
            "w2.weight",
            "w1.scale",
            "w3.scale",
            "w2.scale",
        ];
        let mut payloads = Vec::new();
        for (slot, suffix) in suffixes.iter().enumerate() {
            let name = format!("layers.39.ffn.experts.383.{suffix}");
            let spec = &specs[&name];
            let cols = spec.shape[1];
            let payload: Vec<u8> = (0..spec.bytes as usize)
                .map(|index| ((index / cols * 7 + index % cols * 13 + slot * 19) & 255) as u8)
                .collect();
            file.write_all_at(&payload, offset).unwrap();
            for prefix in ["layers.39.ffn.experts.383", "mtp.2.ffn.experts.127"] {
                let name = format!("{prefix}.{suffix}");
                tensors.push(V41Tensor {
                    shard: "fixture".into(),
                    placement: placement(&name),
                    metadata: SafetensorsTensorMetadata {
                        name,
                        dtype: spec.dtype.clone(),
                        shape: spec.shape.clone(),
                        byte_offset: offset,
                        byte_length: spec.bytes,
                    },
                });
            }
            payloads.push(payload);
            offset += spec.bytes;
        }
        tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
        let catalog = OfficialV41Catalog { source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(official_config()),
            experts: RoutedExpertShape::of_v41(&official_config()),
            exl3: None,
            nvfp4: None,
            fp8: None,
            snapshot: dir.path().into(),
            tensors,
        };
        let select = |rank| V41ExpertSelection::Backbone {
            layer: 39,
            expert: 383,
            rank,
        };
        for rank in 0..4 {
            let plan = catalog.expert_staging(select(rank)).unwrap();
            assert_eq!(plan.staging_bytes(), 4_700_160);
            assert_eq!(plan.intermediate_size(), 576);
            assert_eq!(plan.minimum_read_scratch_bytes(), 1152);
            // An odd number of physical rows exercises the final partial read batch.
            let mut scratch = vec![0; 1152 * 7 + 3];
            let mut staging = vec![205; plan.staging_bytes() + 32];
            assert!(plan
                .read_into(&mut staging[..plan.staging_bytes() - 1], &mut scratch)
                .is_err());
            assert!(plan.read_into(&mut staging, &mut scratch[..1151]).is_err());
            assert!(staging.iter().all(|&byte| byte == 205));
            plan.prefetch().unwrap();
            plan.read_into(&mut staging, &mut scratch).unwrap();
            for (slot, range) in plan.tensor_ranges().iter().enumerate() {
                assert_eq!(range.start % 16, 0);
                let source = &payloads[slot];
                let expected = if slot == 2 || slot == 5 {
                    let row = source.len() / 5120;
                    source
                        .chunks_exact(row)
                        .flat_map(|r| r[rank * row / 4..(rank + 1) * row / 4].iter().copied())
                        .collect::<Vec<_>>()
                } else {
                    source[rank * source.len() / 4..(rank + 1) * source.len() / 4].to_vec()
                };
                assert_eq!(&staging[range.clone()], expected.as_slice());
            }
            assert!(staging[plan.staging_bytes()..]
                .iter()
                .all(|&byte| byte == 205));
        }
        // Two RTX halves reconstruct the official row and column partitions.
        for rank in 0..2 {
            let plan = catalog.expert_staging(V41ExpertSelection::BackboneTp2 {
                layer: 39, expert: 383, rank,
            }).unwrap();
            assert_eq!(plan.intermediate_size(), 1152);
            assert_eq!(plan.staging_bytes(), 9_400_320);
            assert_eq!(plan.minimum_read_scratch_bytes(), 1152);
            let mut staging = vec![205; plan.staging_bytes() + 32];
            let mut scratch = vec![0; 1152 * 7 + 3];
            assert!(plan.read_into(&mut staging[..plan.staging_bytes()-1], &mut scratch).is_err());
            assert!(plan.read_into(&mut staging, &mut scratch[..1151]).is_err());
            assert!(staging.iter().all(|&v| v == 205));
            plan.prefetch().unwrap();
            plan.read_into(&mut staging, &mut scratch).unwrap();
            for (slot, range) in plan.tensor_ranges().iter().enumerate() {
                let source = &payloads[slot];
                let expected = if slot == 2 || slot == 5 {
                    let row = source.len() / 5120;
                    source.chunks_exact(row).flat_map(|r|
                        r[rank*row/2..(rank+1)*row/2].iter().copied()).collect::<Vec<_>>()
                } else {
                    source[rank*source.len()/2..(rank+1)*source.len()/2].to_vec()
                };
                assert_eq!(&staging[range.clone()], expected.as_slice());
            }
            assert!(staging[plan.staging_bytes()..].iter().all(|&v| v == 205));
        }
        // The generic explicit-TP shard path (used by the replicated TP2/TP3
        // groups and the pure unreplicated TP6 layout) slices W1/W3 output rows
        // and W2 input columns; every slice must stay byte- and scale-aligned.
        for (world, intermediate, staging_bytes, column_bytes, scale_column_bytes) in
            [(3usize, 768usize, 6_266_880usize, 384usize, 24usize),
             (6, 384, 3_133_440, 192, 12)]
        {
            for rank in 0..world {
                let plan = catalog
                    .expert_staging(V41ExpertSelection::BackboneTp { layer: 39, expert: 383, rank, world })
                    .unwrap();
                assert_eq!(plan.intermediate_size(), intermediate, "TP{world} rank {rank}");
                assert_eq!(plan.staging_bytes(), staging_bytes, "TP{world} rank {rank}");
                assert_eq!(plan.minimum_read_scratch_bytes(), 1152);
                let mut staging = vec![205; plan.staging_bytes() + 32];
                let mut scratch = vec![0; 1152 * 7 + 3];
                assert!(plan
                    .read_into(&mut staging[..plan.staging_bytes() - 1], &mut scratch)
                    .is_err());
                assert!(plan.read_into(&mut staging, &mut scratch[..1151]).is_err());
                assert!(staging.iter().all(|&byte| byte == 205));
                plan.prefetch().unwrap();
                plan.read_into(&mut staging, &mut scratch).unwrap();
                for (slot, range) in plan.tensor_ranges().iter().enumerate() {
                    assert_eq!(range.start % 16, 0);
                    let source = &payloads[slot];
                    let expected = if slot == 2 {
                        let row = source.len() / 5120;
                        source
                            .chunks_exact(row)
                            .flat_map(|r| {
                                r[rank * column_bytes..(rank + 1) * column_bytes].iter().copied()
                            })
                            .collect::<Vec<_>>()
                    } else if slot == 5 {
                        // Every rank owns whole 32-value scale groups, so the W2
                        // scale column slice is exactly shard_intermediate/32.
                        let row = source.len() / 5120;
                        source
                            .chunks_exact(row)
                            .flat_map(|r| {
                                r[rank * scale_column_bytes..(rank + 1) * scale_column_bytes]
                                    .iter()
                                    .copied()
                            })
                            .collect::<Vec<_>>()
                    } else {
                        source[rank * source.len() / world..(rank + 1) * source.len() / world].to_vec()
                    };
                    assert_eq!(&staging[range.clone()], expected.as_slice(), "TP{world} rank {rank} slot {slot}");
                }
                assert!(staging[plan.staging_bytes()..].iter().all(|&byte| byte == 205));
            }
        }
        // Full backbone reads must preserve every official byte, including W2
        // columns that the TP4 path normally slices into separate ranks.
        let full = catalog.expert_staging(V41ExpertSelection::BackboneFull {
            layer: 39, expert: 383,
        }).unwrap();
        assert_eq!(full.staging_bytes(), 18_800_640);
        assert_eq!(full.intermediate_size(), 2304);
        assert_eq!(full.minimum_read_scratch_bytes(), 0);
        let mut full_staging = vec![205; full.staging_bytes() + 32];
        assert!(full.read_into(&mut full_staging[..full.staging_bytes() - 1], &mut []).is_err());
        assert!(full_staging.iter().all(|&byte| byte == 205));
        full.prefetch().unwrap();
        full.read_into(&mut full_staging, &mut []).unwrap();
        for (range, expected) in full.tensor_ranges().iter().zip(&payloads) {
            assert_eq!(&full_staging[range.clone()], expected.as_slice());
        }
        assert!(full_staging[full.staging_bytes()..].iter().all(|&byte| byte == 205));
        let plan = catalog
            .expert_staging(V41ExpertSelection::Dspark {
                stage: 2,
                expert: 127,
            })
            .unwrap();
        assert_eq!(plan.staging_bytes(), 18_800_640);
        assert_eq!(plan.minimum_read_scratch_bytes(), 0);
        assert_eq!(plan.intermediate_size(), 2304);
        let mut staging = vec![0; plan.staging_bytes()];
        plan.prefetch().unwrap();
        plan.read_into(&mut staging, &mut []).unwrap();
        for (range, expected) in plan.tensor_ranges().iter().zip(&payloads) {
            assert_eq!(&staging[range.clone()], expected.as_slice());
        }
        // Draft halves use the same packed row/column split, while preserving
        // all 128 expert IDs independently on each RTX rank.
        for rank in 0..2 {
            let plan=catalog.expert_staging(V41ExpertSelection::DsparkTp2 {stage:2,expert:127,rank}).unwrap();
            assert_eq!(plan.intermediate_size(),1152);
            assert_eq!(plan.staging_bytes(),9_400_320);
            assert_eq!(plan.minimum_read_scratch_bytes(),1152);
            let mut staging=vec![205;plan.staging_bytes()+32];
            let mut scratch=vec![0;1152*7+3];
            assert!(plan.read_into(&mut staging[..plan.staging_bytes()-1],&mut scratch).is_err());
            assert!(plan.read_into(&mut staging,&mut scratch[..1151]).is_err());
            assert!(staging.iter().all(|&v|v==205));
            plan.prefetch().unwrap();
            plan.read_into(&mut staging,&mut scratch).unwrap();
            for (slot,range) in plan.tensor_ranges().iter().enumerate() {
                let source=&payloads[slot];
                let expected=if slot==2 || slot==5 {
                    let row=source.len()/5120;
                    source.chunks_exact(row).flat_map(|r|
                        r[rank*row/2..(rank+1)*row/2].iter().copied()).collect::<Vec<_>>()
                } else {source[rank*source.len()/2..(rank+1)*source.len()/2].to_vec()};
                assert_eq!(&staging[range.clone()],expected.as_slice());
            }
            assert!(staging[plan.staging_bytes()..].iter().all(|&v|v==205));
        }
        for selection in [
            select(4),
            V41ExpertSelection::DsparkTp2 {stage:3,expert:0,rank:0},
            V41ExpertSelection::DsparkTp2 {stage:0,expert:128,rank:0},
            V41ExpertSelection::DsparkTp2 {stage:0,expert:0,rank:2},
            V41ExpertSelection::BackboneTp2 { layer: 0, expert: 0, rank: 2 },
            V41ExpertSelection::BackboneTp2 { layer: 40, expert: 0, rank: 0 },
            V41ExpertSelection::BackboneTp2 { layer: 0, expert: 384, rank: 0 },
            V41ExpertSelection::BackboneFull { layer: 40, expert: 0 },
            V41ExpertSelection::BackboneFull { layer: 0, expert: 384 },
            V41ExpertSelection::Backbone {
                layer: 40,
                expert: 0,
                rank: 0,
            },
            V41ExpertSelection::Backbone {
                layer: 0,
                expert: 384,
                rank: 0,
            },
            V41ExpertSelection::Dspark {
                stage: 3,
                expert: 0,
            },
            V41ExpertSelection::Dspark {
                stage: 0,
                expert: 128,
            },
        ] {
            assert!(catalog.expert_staging(selection).is_err());
        }
        // Catalog metadata alone is insufficient after a file changes: propagate I/O failure.
        file.set_len(0).unwrap();
        assert!(full.read_into(&mut full_staging, &mut []).is_err());
        assert!(plan.read_into(&mut staging, &mut []).is_err());
    }
}
