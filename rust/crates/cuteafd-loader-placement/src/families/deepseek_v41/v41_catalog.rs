//! Official checkpoint storage and fixed RTX/Spark-TP4 placement contracts.
use cuteafd_loader_io::{read_safetensors_metadata, SafetensorsTensorMetadata};
use crate::{read_official_v41_config, OfficialV41Config};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

pub mod drafter;
pub mod exl3;
pub mod fitq2;
pub use exl3::open_v41_catalog;

thread_local! {
    static PROJECTION_READ_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn projection_read(file: &impl cuteafd_loader_io::expert_reader::PositionedRead, destination: &mut [u8], offset: u64) -> std::io::Result<()> {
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


pub use cuteafd_loader_io::routed_shape::RoutedExpertShape;

pub fn v41_routed_shape(config: &OfficialV41Config) -> RoutedExpertShape {
    let text = config.text();
    RoutedExpertShape {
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
#[derive(Debug, Default)]
struct SparkLayerBytes {
    arenas: Vec<u64>,
    // Per rank. The three buffers are independently reused across layers.
    mount: BTreeMap<usize, [u64; 3]>,
}

#[derive(Debug)]
pub struct OfficialV41Catalog {
    source: CatalogSource,
    reader: cuteafd_loader_io::expert_reader::ExpertReader,
    format: crate::plan::checkpoint::CheckpointFormat,
    /// The strict V4.1 contract; `None` for other families, which only expose
    /// their routed experts through this catalog.
    config: Option<OfficialV41Config>,
    experts: RoutedExpertShape,
    snapshot: PathBuf,
    tensors: Vec<V41Tensor>,
    exl3: Option<crate::V41Exl3Manifest>,
    /// Dense matrices stored as EXL3 or FITQ 2.0 modules (V4.1: attention, shared experts,
    /// indexer, drafter, head, Engram wkv), by stem.
    exl3_core: BTreeMap<String, crate::formats::trellis_core::CoreProjection>,
    exl3_arena_bytes: std::sync::Mutex<BTreeMap<(usize, usize), SparkLayerBytes>>,
    /// Standalone FITQ 2.0 DeepSeek V4.1 dense + native `#1405` vision + Engram metadata.
    fitq2: Option<fitq2::V41Fitq2Catalog>,
    nvfp4: Option<crate::V41Nvfp4Contract>,
    fp8: Option<crate::formats::fp8_experts::Fp8ExpertTensors>,
    /// The checkpoint that supplies the dSpark tensors in place of this one ([`Self::draft`]).
    drafter: Option<Box<OfficialV41Catalog>>,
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
    pub(super) fn has_indexed_tensor(&self, name: &str) -> bool {
        match &self.source {
            CatalogSource::Selected(view) => view.weight_map().is_some_and(|map| map.contains_key(name)),
            CatalogSource::Legacy => false,
        }
    }

    pub fn shard_file(&self, shard: &str) -> std::io::Result<cuteafd_loader_io::expert_reader::ShardFile> {
        if let Some(fp8) = &self.fp8 { return fp8.shard_file(shard); }
        self.reader.open(&self.snapshot.join(shard))
    }

    /// Release loader-only handles and I/O workers after every staging read has joined.
    pub fn finish_expert_reads(&self) {
        self.reader.clear();
        if let Some(fp8) = &self.fp8 { fp8.finish_reads(); }
    }

    pub fn inventory(&self) -> Result<crate::plan::Checkpoint> {
        match &self.source {
            CatalogSource::Selected(view) => crate::plan::Checkpoint::inventory_view(view),
            CatalogSource::Legacy => crate::plan::Checkpoint::inventory(&self.snapshot),
        }
    }


    pub fn from_fp8(snapshot: &Path, experts: RoutedExpertShape, fp8: crate::formats::fp8_experts::Fp8ExpertTensors) -> Self {
        Self {
            drafter: None,
            source: CatalogSource::Legacy,
            reader: Default::default(),
            exl3_arena_bytes: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: None,
            experts,
            snapshot: snapshot.to_path_buf(),
            tensors: Vec::new(),
            exl3: None, exl3_core: Default::default(),
            fitq2: None,
            nvfp4: None,
            fp8: Some(fp8),
        }
    }

    pub fn from_native_tensors(snapshot: &Path, experts: RoutedExpertShape, tensors: Vec<V41Tensor>) -> Self {
        Self {
            drafter: None,
            source: CatalogSource::Legacy,
            reader: Default::default(),
            exl3_arena_bytes: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: None,
            experts,
            snapshot: snapshot.to_path_buf(),
            tensors,
            exl3: None, exl3_core: Default::default(),
            fitq2: None,
            nvfp4: None,
            fp8: None,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn from_test_exl3(
        config: Option<OfficialV41Config>,
        experts: RoutedExpertShape,
        snapshot: PathBuf,
        tensors: Vec<V41Tensor>,
        exl3: crate::V41Exl3Manifest,
    ) -> Self {
        Self {
            drafter: None,
            source: CatalogSource::Legacy,
            reader: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config,
            experts,
            snapshot,
            tensors,
            exl3: Some(exl3), exl3_core: Default::default(),
            exl3_arena_bytes: Default::default(),
            fitq2: None,
            nvfp4: None,
            fp8: None,
        }
    }

    pub fn set_selected_source(&mut self, view: crate::plan::checkpoint::CheckpointView) {
        self.source = CatalogSource::Selected(view);
    }

    pub fn exl3_mut(&mut self) -> Option<&mut crate::V41Exl3Manifest> {
        self.exl3.as_mut()
    }

    pub fn has_tensor_matching(&self, pred: impl Fn(&str) -> bool) -> bool {
        self.tensors.iter().any(|tensor| pred(&tensor.metadata.name))
    }

    /// Clear cached per-layer EXL3 arena sizing before mutating draft selection.
    pub fn clear_exl3_arena_cache(&mut self) {
        self.exl3_arena_bytes.get_mut().expect("catalog arena cache poisoned").clear();
    }

    pub fn retain_non_draft(&mut self, keep: impl Fn(&str) -> bool) -> Result<()> {
        self.tensors.retain(|tensor| keep(&tensor.metadata.name));
        if let Some(manifest) = &mut self.exl3 {
            manifest.projections.retain(|name, _| keep(name));
            manifest.experts.draft_stages = 0;
            manifest.experts.draft_experts = 0;
            manifest.draft_decoder_tiers = None;
        }
        self.exl3_core.retain(|stem, _| keep(&format!("{stem}.trellis")));
        if let Some(fitq2) = &mut self.fitq2 {
            fitq2.dense.retain(|stem, _| keep(&format!("{stem}.trellis")));
            if !keep("mtp.0.main_proj.weight") {
                fitq2.mtp_records = 0;
                fitq2.has_bf16_mtp = false;
            }
        }
        self.experts.draft_stages = 0;
        self.experts.draft_experts = 0;
        if let Some(tensors) = &mut self.fp8 {
            tensors.retain_backbone();
        }
        Ok(())
    }

    pub fn format(&self) -> crate::plan::checkpoint::CheckpointFormat { self.format }

    /// Package-fixed MXFP4 scale layout. Other native families retain UE8M0
    /// until their packages adopt the same checked transform.
    pub fn mxfp4_scale_codes(&self) -> bool { self.config.is_some() }

    pub fn exl3(&self) -> Option<&crate::V41Exl3Manifest> {
        self.exl3.as_ref()
    }

    /// Codebook for prefill and decode eligibility. Standalone FITQ 2.0 has no EXL3 manifest.
    pub fn trellis_codebook(&self) -> Option<cuteafd_loader_io::Exl3Codebook> {
        self.fitq2().map(|_| cuteafd_loader_io::Exl3Codebook::FitqF32)
            .or_else(|| self.exl3().map(|manifest| manifest.codebook()))
    }

    /// The dense EXL3 or FITQ 2.0 modules of a quantized V4.1 checkpoint; empty for native ones.
    pub fn exl3_core(&self) -> &BTreeMap<String, crate::formats::trellis_core::CoreProjection> {
        &self.exl3_core
    }

    /// Standalone DeepSeek V4.1 FITQ 2.0 metadata, when this catalog was opened from a FITQ 2.0
    /// checkpoint.
    pub fn fitq2(&self) -> Option<&fitq2::V41Fitq2Catalog> {
        self.fitq2.as_ref()
    }

    /// Parsed FITQ 2.0 manifest retained on the checkpoint view for full-catalog loads.
    pub fn fitq2_manifest(&self) -> Option<&cuteafd_loader_io::formats::fitq2::Manifest> {
        self.selected_view().and_then(|view| view.fitq2())
    }

    /// Private catalog headers are immutable between explicit draft selections.
    /// Reuse each layer's validated rank costs across admission candidates.
    pub fn exl3_spark_arena_bytes(&self, layer: usize, world: usize) -> Result<Vec<u64>> {
        let manifest = self.exl3().context("Spark EXL3 budget needs EXL3 headers")?;
        let mut cache = self.exl3_arena_bytes.lock().expect("catalog arena cache poisoned");
        if let Some(bytes) = cache.get(&(layer, world)) { return Ok(bytes.arenas.clone()); }
        let bytes = manifest.resident_arena_bytes_all_ranks(crate::V41Exl3Layer::Backbone(layer), world, true)?;
        cache.insert((layer, world), SparkLayerBytes { arenas: bytes.clone(), ..Default::default() });
        Ok(bytes)
    }

    /// Device packing, pinned upload and pageable reads on one Spark.
    /// Cache the header walk alongside the arena for repeated candidate solves.
    pub fn exl3_spark_mount_bytes(&self, layer: usize, world: usize, rank: usize) -> Result<[u64; 3]> {
        use cuteafd_loader_io::{EXL3_READ_BANKS, EXL3_READ_SCRATCH_FACTOR, EXPERT_READ_LANES, EXPERT_READ_WINDOW_BYTES};
        self.exl3_spark_arena_bytes(layer, world)?;
        let mut cache = self.exl3_arena_bytes.lock().expect("catalog arena cache poisoned");
        let entry = cache.get_mut(&(layer, world)).context("missing Spark EXL3 arena")?;
        ensure!(rank < entry.arenas.len(), "invalid Spark EXL3 rank");
        if let Some(bytes) = entry.mount.get(&rank) { return Ok(*bytes); }
        let plan = self.exl3_spark_residency(crate::V41Exl3Layer::Backbone(layer), world, rank)?;
        let projections = if plan.buffers.iter().any(|b| b.name == "gate_suh") { 3 } else { 2 };
        let jobs = projections * plan.loads_per_projection();
        ensure!(plan.loads.len() == plan.experts * jobs, "EXL3 staging inventory mismatch");
        let upload = plan.loads.chunks_exact(jobs)
            .map(|group| group.iter().map(|load| load.bytes).sum::<usize>())
            .chain(plan.buffers.iter().map(|b| b.initial_words.len() * 4)).max().unwrap_or(0);
        let read = plan.scratch_bytes(self)?.checked_mul(EXL3_READ_SCRATCH_FACTOR)
            .context("EXL3 scratch overflow")?.max(EXPERT_READ_WINDOW_BYTES);
        let readers = EXPERT_READ_LANES * EXL3_READ_BANKS;
        let bytes = [u64::try_from(plan.packing_scratch_bytes())?,
            u64::try_from(upload.checked_mul(readers).context("EXL3 pinned overflow")?)?,
            u64::try_from(read.checked_mul(readers).context("EXL3 read overflow")?)?];
        entry.mount.insert(rank, bytes);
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
    /// [`crate::plan::checkpoint::model_name`] of this checkpoint.
    pub fn model_name(&self) -> String { crate::plan::checkpoint::model_name(&self.snapshot) }
    /// What this checkpoint's routed experts prefill with under `request`, from a package that `ships_a8`
    /// ([`Request::routed_for`](crate::plan::fitq_prefill::Request::routed_for)). A refusal names the model.
    pub fn routed_prefill(&self, request: crate::plan::fitq_prefill::Request, ships_a8: bool)
        -> anyhow::Result<crate::plan::fitq_prefill::Policy> {
        request.routed_for(self.exl3().map(|exl3| exl3.codebook()), ships_a8)
            .map_err(|error| anyhow::anyhow!("{}: {error}", self.model_name()))
    }
    /// GLM Flash's coordinator has no Spark package to inspect. FITQ exports
    /// carry Spark A8 for gated SiLU experts (both clamped `SiluClamp10` and
    /// unclamped `SiluUnclamped`, #1194); ungated experts stay A16-only.
    pub fn worker_prefill_by_codebook(&self, request: crate::plan::fitq_prefill::Request)
        -> anyhow::Result<crate::plan::fitq_prefill::Policy> {
        use cuteafd_core::ExpertActivation;
        let gated_silu = matches!(
            self.experts.activation,
            ExpertActivation::SiluClamp10 | ExpertActivation::SiluUnclamped
        );
        let ships_a8 = self.exl3().is_some_and(|exl3| {
            exl3.codebook().is_fitq()
                && gated_silu
        });
        self.routed_prefill(request, ships_a8)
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

    pub fn read_backbone_tp2_into(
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

    /// Bytes of one Engram row as the row cache stores it (weight then scale):
    /// 264 for FP8/StridedPLE, 258 for FITQ 2.0 `int8row`, 194 for FITQ 2.0 `packedrow (fq6)`,
    /// or 144 for NVFP4.
    pub fn engram_row_bytes(&self) -> Result<usize> {
        if let Some(fitq2) = &self.fitq2 {
            return fitq2.engram_row_bytes();
        }
        if let Some(manifest) = self.selected_view().and_then(|view| view.fitq2()) {
            return crate::placement::shared_helpers::engram_row_bytes_from_fitq2_manifest(manifest);
        }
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
        if let Some(fitq2) = &self.fitq2 {
            let (name, record) = fitq2
                .engram_records
                .get(&layer)
                .with_context(|| format!("missing FITQ 2.0 engram record at layer {layer}"))?;
            // SAFETY: forwarded from this function's immutable checkpoint contract.
            return unsafe { crate::EngramTable::from_fitq2_record(&self.snapshot, name, record) };
        }
        let map = |suffix: &str| -> Result<cuteafd_loader_io::MappedTable> {
            let tensor = self.tensor(&format!("layers.{layer}.engram.embed.{suffix}"))?;
            let metadata = &tensor.metadata;
            ensure!(metadata.shape.len() == 2, "engram tensor {suffix} is not 2-D");
            // SAFETY: forwarded from this function's contract.
            let table = unsafe {
                cuteafd_loader_io::MappedTable::single(
                    &self.snapshot.join(&tensor.shard),
                    metadata.byte_offset,
                    metadata.shape[0] as u64,
                    // One byte per element for every engram encoding (FP8, UE8M0, packed NVFP4 bytes).
                    cuteafd_loader_io::RowFormat { dtype: metadata.dtype.clone(), width: metadata.shape[1], row_bytes: metadata.shape[1] },
                )?
            };
            table.name_stats(format!("engram.{layer}.{suffix}"));
            Ok(table)
        };
        if self.config().strided_engram() {
            let parts = self.config().engram_parts(layer).iter().map(|part| {
                let tensor = self.tensor(&part.tensor)?;
                Ok(cuteafd_loader_io::TablePart { path: self.snapshot.join(&tensor.shard),
                    offset: tensor.metadata.byte_offset, rows: part.rows as u64 })
            }).collect::<Result<Vec<_>>>()?;
            // SAFETY: forwarded from this function's immutable checkpoint contract.
            let table = unsafe { cuteafd_loader_io::MappedTable::open(&parts, cuteafd_loader_io::RowFormat::of(DType::U8, 264)?)? };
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
        if let Some(fitq2) = &self.fitq2 {
            if fitq2.routed_expert_records != 0 {
                let view = self.selected_view().context("V4.1 FITQ routed storage needs a source view")?;
                for (rank, rank_bytes) in budget.spark_rank_bytes.iter_mut().enumerate() {
                    let (_, slices) = crate::formats::fitq2::routed_rank_slices(view, 4, rank, true, false)?;
                    for matrix in slices.values() {
                        *rank_bytes = rank_bytes.checked_add(matrix.total()?).context("FITQ Spark rank budget overflow")?;
                    }
                }
            }
            for staged in fitq2.dense.values() {
                budget.coordinator_bytes = budget
                    .coordinator_bytes
                    .checked_add(staged.resident_bytes as u64)
                    .context("FITQ 2.0 dense weight byte overflow")?;
            }
            for matrix in fitq2.vision_fq6.values() {
                budget.coordinator_bytes = budget
                    .coordinator_bytes
                    .checked_add(matrix.resident_bytes as u64)
                    .context("FITQ 2.0 vision weight byte overflow")?;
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

fn raw_config(snapshot: &Path) -> Result<serde_json::Value> {
    crate::families::deepseek_v41::v41_exl3::read_json(&snapshot.join("config.json"), 1024 * 1024)
}

/// Replace the two FP8 planes of each Engram table by its row-interleaved parts.
fn strided_engram_tensors(expected: &mut BTreeMap<String, ExpectedTensor>, config: &OfficialV41Config) -> Result<()> {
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
    Ok(())
}

fn expected_tensors() -> Result<BTreeMap<String, ExpectedTensor>> {
    let templates: Vec<Template> = serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-tensors.json"))?;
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
    v41_tensor_placement(name)
}

pub fn v41_tensor_placement(name: &str) -> V41TensorPlacement {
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

/// Any V4.1 checkpoint's full inventory, with the default Engram source where it stores no tables.
pub fn read_official_v41_catalog(snapshot: &Path) -> Result<OfficialV41Catalog> {
    open_v41_catalog(snapshot, None)
}

/// Official-format worker inventory, without opening coordinator-only shards.
pub fn read_official_v41_spark_catalog(snapshot: &Path, rank: usize, world: usize) -> Result<OfficialV41Catalog> {
    ensure!(rank < world, "Spark rank {rank} outside TP{world}");
    let role = format!("spark{rank} (TP{world})");
    let config = raw_config(snapshot)?;
    if fitq2::is_v41_fitq2(&config) {
        let catalog = fitq2::open_routed_catalog(fitq2::routed_view(snapshot)?)?;
        catalog.fitq2().context("missing FITQ Spark catalog")?.rank_width(world, rank, true)?;
        return Ok(catalog);
    }
    if exl3::is_v41_exl3(&config) { return exl3::open_spark_catalog(snapshot, &role); }
    read_official_v41_role_catalog(snapshot, &role, |name| name.starts_with("layers.") && name.contains(".ffn.experts."))
}

/// Official-format Engram-only header inventory, without opening expert or attention shards.
pub fn read_official_v41_engram_catalog(snapshot: &Path) -> Result<OfficialV41Catalog> {
    let config = raw_config(snapshot)?;
    if fitq2::is_v41_fitq2(&config) {
        return fitq2::open_fitq2_role_catalog(snapshot, "engram", |name| name.contains(".engram.embed."));
    }
    ensure!(!exl3::is_v41_exl3(&config), "{}", exl3::SPARK_ENGRAM_UNSUPPORTED);
    read_official_v41_role_catalog(snapshot, "engram", |name| name.contains(".engram.embed."))
}

/// Inventory for a role that reads only the tensors `needed` selects. The
/// index is checked in full, but only shards holding a needed tensor are
/// opened and validated, so a host may omit the rest (e.g. the
/// coordinator-only Engram shards).
pub fn read_official_v41_role_catalog(snapshot: &Path, role: &str, needed: impl Fn(&str) -> bool)
    -> Result<OfficialV41Catalog> {
    let config = raw_config(snapshot)?;
    if fitq2::is_v41_fitq2(&config) { return fitq2::open_fitq2_role_catalog(snapshot, role, needed); }
    if exl3::is_v41_exl3(&config) { return exl3::open_native_role(snapshot, role, needed); }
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
        strided_engram_tensors(&mut expected, &config)?;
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
            } else { v41_tensor_placement(&tensor.name) };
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
    Ok(OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        experts: v41_routed_shape(&config),
        config: Some(config),
        snapshot: snapshot.to_path_buf(),
        tensors,
        exl3: None, exl3_core: Default::default(),
        fitq2: None,
        nvfp4,
        fp8: None,
    })
}

/// Opens the routed experts of any supported checkpoint: the strict V4.1
pub fn exl3_catalog_or_read(snapshot: &Path, shape: RoutedExpertShape, tiers: &[usize],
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


pub fn exl3_catalog_or_read_checked(
    snapshot: &Path,
    shape: RoutedExpertShape,
    tiers: &[usize],
    checkpoint: Option<&crate::plan::Checkpoint>,
    checker: Option<crate::families::deepseek_v41::v41_exl3::Exl3NativeHeaderChecker<'_>>,
) -> Result<OfficialV41Catalog> {
    if let Some(checkpoint) = checkpoint {
        return deepseek_v4_exl3_catalog_input_with_role_checked(
            snapshot, &checkpoint.weight_map, shape, tiers, Some(checkpoint), false, checker,
        );
    }
    #[derive(Deserialize)]
    struct Index { weight_map: BTreeMap<String, String> }
    let index: Index = serde_json::from_value(crate::families::deepseek_v41::v41_exl3::read_json(
        &crate::plan::checkpoint::index_path(snapshot)?, 64 * 1024 * 1024)?)?;
    deepseek_v4_exl3_catalog_input_with_role_checked(
        snapshot, &index.weight_map, shape, tiers, None, false, checker,
    )
}
/// The routed experts of a ModelOpt export whose metadata (hf_quant_config.json,
/// config.json) declares them NVFP4: the backbone's routed layers through the
/// `fp8` family's NVFP4 packages. `None` for other checkpoints.
pub fn nvfp4_catalog(snapshot: &Path, config: &serde_json::Value, shape: RoutedExpertShape)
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

pub fn fp8_catalog(snapshot: &Path, shape: RoutedExpertShape) -> Result<OfficialV41Catalog> {
    fp8_catalog_with_checkpoint(snapshot, shape, None)
}

pub fn fp8_catalog_with_checkpoint(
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
        drafter: None,
        source: cp.view.clone().map_or(CatalogSource::Legacy, CatalogSource::Selected),
        reader: Default::default(),
        exl3_arena_bytes: Default::default(),
        format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        config: None,
        experts: shape,
        snapshot: snapshot.to_path_buf(),
        tensors: coordinator,
        exl3: None, exl3_core: Default::default(),
        fitq2: None,
        nvfp4: None,
        fp8: Some(fp8),
    })
}

/// DeepSeek V4 routed experts; every other tensor stays with the coordinator
/// and is not validated here.
/// Read a decoder layer from the actual header name, independent of its wrapper.
/// Separate MTP modules are draft stages, not backbone layers.
pub fn hf_layer(name: &str) -> Option<usize> {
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
pub fn deepseek_v4_exl3_catalog(
    snapshot: &Path,
    weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape,
    tiers: &[usize],
) -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_input(snapshot, weight_map, backbone, tiers, None)
}

pub fn deepseek_v4_exl3_catalog_input(snapshot: &Path, weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape, tiers: &[usize], checkpoint: Option<&crate::plan::Checkpoint>)
    -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_input_with_role(snapshot, weight_map, backbone, tiers, checkpoint, false)
}

pub fn deepseek_v4_exl3_catalog_input_with_role(snapshot: &Path, weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape, tiers: &[usize], checkpoint: Option<&crate::plan::Checkpoint>, routed_only: bool)
    -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_input_with_role_checked(snapshot, weight_map, backbone, tiers, checkpoint, routed_only, None)
}

pub fn deepseek_v4_exl3_catalog_sparse(
    snapshot: &Path,
    weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape,
    routed_backbone_layers: &[usize],
    tiers: &[usize],
    checkpoint: Option<&crate::plan::Checkpoint>,
) -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_inner(
        snapshot,
        weight_map,
        backbone,
        tiers,
        checkpoint,
        false,
        None,
        Some(routed_backbone_layers),
    )
}

pub fn deepseek_v4_exl3_catalog_input_with_role_checked(snapshot: &Path, weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape, tiers: &[usize], checkpoint: Option<&crate::plan::Checkpoint>, routed_only: bool,
    checker: Option<crate::families::deepseek_v41::v41_exl3::Exl3NativeHeaderChecker<'_>>)
    -> Result<OfficialV41Catalog> {
    deepseek_v4_exl3_catalog_inner(snapshot, weight_map, backbone, tiers, checkpoint, routed_only, checker, None)
}

#[allow(clippy::too_many_arguments)]
fn deepseek_v4_exl3_catalog_inner(
    snapshot: &Path,
    weight_map: &BTreeMap<String, String>,
    backbone: RoutedExpertShape,
    tiers: &[usize],
    checkpoint: Option<&crate::plan::Checkpoint>,
    routed_only: bool,
    checker: Option<crate::families::deepseek_v41::v41_exl3::Exl3NativeHeaderChecker<'_>>,
    routed_backbone_layers: Option<&[usize]>,
) -> Result<OfficialV41Catalog> {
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
    let manifest = if let Some(layers) = routed_backbone_layers {
        crate::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_manifest_view_sparse(
            view, backbone, layers, headers.iter().map(|(_, tensor)| tensor), tiers)?
    } else if routed_only {
        crate::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_spark_manifest_view_checked(
            view, backbone, headers.iter().map(|(_, tensor)| tensor), tiers, checker)?
    } else {
        crate::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_manifest_view_checked(
            view, backbone, headers.iter().map(|(_, tensor)| tensor), tiers, checker)?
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
                    past_backbone || !numbered
                        || (tensor.name.starts_with("model.mtp.")
                            && manifest.naming != crate::V41Exl3Naming::Ernie55Flash)
                        || (tensor.name.starts_with("mtp_layers.")
                            && manifest.naming == crate::V41Exl3Naming::NemoChonk),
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
    Ok(OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        config: None,
        experts: manifest.experts,
        snapshot: snapshot.to_path_buf(),
        tensors,
        exl3: Some(manifest), exl3_core: Default::default(),
        fitq2: None,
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
pub mod tests {
    use super::*;
    use crate::V41ExpertSelection;
    use std::os::unix::fs::FileExt;

    pub(super) fn official_config() -> OfficialV41Config {
        OfficialV41Config::from_json(include_bytes!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap()
    }


    #[test]
    fn native_layer_census_checks_every_expert_and_source_header() {
        let config = official_config();
        let mut shape = crate::families::deepseek_v41::v41_catalog::v41_routed_shape(&config);
        shape.layers = 1;
        shape.experts = 2;
        let mut tensors = Vec::new();
        for expert in 0..shape.experts {
            for (slot, suffix) in ["w1.weight", "w3.weight", "w2.weight", "w1.scale", "w3.scale", "w2.scale"]
                .into_iter().enumerate() {
                let divisor = if slot < 3 { 2 } else { 32 };
                let name = format!("layers.0.ffn.experts.{expert}.{suffix}");
                tensors.push(V41Tensor { shard: "unused".into(), placement: v41_tensor_placement(&name),
                    metadata: SafetensorsTensorMetadata { name,
                        dtype: if slot < 3 { DType::I8 } else { DType::F8E8M0 },
                        shape: if slot % 3 == 2 { vec![shape.hidden, shape.intermediate / divisor] }
                            else { vec![shape.intermediate, shape.hidden / divisor] },
                        byte_offset: 0, byte_length: (shape.hidden * shape.intermediate / divisor) as u64 } });
            }
        }
        tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
        let mut catalog = OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(config), experts: shape, snapshot: PathBuf::new(), tensors,
            exl3: None, exl3_core: Default::default(), fitq2: None, nvfp4: None, fp8: None };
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
            let metadata = cuteafd_loader_io::read_safetensors_metadata(&path)?;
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
            let catalog = OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(),
                format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
                config: None, experts: RoutedExpertShape { layers: 8, first_layer: 0, experts: 2,
                    topk: 1, hidden, intermediate, draft_stages: 0, draft_experts: 0,
                    activation: cuteafd_core::ExpertActivation::SiluClamp10 },
                snapshot: dir.path().into(), tensors, exl3: None, exl3_core: Default::default(), fitq2: None, nvfp4: None, fp8: None };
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
    fn layer_ordinals_follow_header_segments_not_a_wrapper_allowlist() {
        for prefix in ["model", "model.language_model", "language_model.model", "custom.encoder.text"] {
            assert_eq!(hf_layer(&format!("{prefix}.layers.17.block_sparse_moe.experts.895.gate_proj.trellis")), Some(17));
        }
        for name in ["mtp.layers.0.mlp.experts.0.gate_proj.trellis", "model.layers.bad.weight", "layers_not.2.weight"] {
            assert_eq!(hf_layer(name), None);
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
            v41_tensor_placement("mtp.0.ffn.experts.127.w1.weight"),
            V41TensorPlacement::CoordinatorRtx
        );
        assert_eq!(
            v41_tensor_placement("layers.39.ffn.experts.383.w2.scale"),
            V41TensorPlacement::BackboneExpertTp4 {
                layer: 39,
                expert: 383,
                axis: 1
            }
        );
        assert_eq!(
            v41_tensor_placement("layers.14.engram.embed.weight"),
            V41TensorPlacement::HostMappedEngram
        );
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
        std::fs::write(dir.path().join("config.json"), include_bytes!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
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
        let mut config: serde_json::Value = serde_json::from_slice(include_bytes!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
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
        let mut catalog = OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(),
            format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: None, experts: manifest.experts, snapshot: PathBuf::new(), tensors: Vec::new(),
            exl3: Some(manifest), exl3_core: Default::default(), fitq2: None, nvfp4: None, fp8: None };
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
        catalog.clear_exl3_arena_cache();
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
        let mut catalog = OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(official_config()),
            experts: crate::families::deepseek_v41::v41_catalog::v41_routed_shape(&official_config()),
            exl3: None, exl3_core: Default::default(),
            fitq2: None,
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
                    placement: v41_tensor_placement(&name),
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
        let catalog = OfficialV41Catalog { drafter: None, source: CatalogSource::Legacy, reader: Default::default(), exl3_arena_bytes: Default::default(), format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
            config: Some(official_config()),
            experts: crate::families::deepseek_v41::v41_catalog::v41_routed_shape(&official_config()),
            exl3: None, exl3_core: Default::default(),
            fitq2: None,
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
