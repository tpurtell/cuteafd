//! Header-derived target and independently retired draft weight arenas. A group is an independent
//! matrix, not a dense projection across all attention heads.
use super::{
    Ernie55FlashConfig,
    weights::{self, Share, Storage},
};
use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::CoreWeightLayout};
use cuteafd_loader_placement::{formats::native_attention::NativeLayout, plan::checkpoint::Checkpoint, serving_capacity::WeightArenaLayout};
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use std::{collections::BTreeMap, ops::Range};

#[derive(Debug, Clone)]
pub struct NativeTensor {
    pub source: String,
    pub rows: Range<usize>,
    /// Byte columns within a stored row (a vector is one row).
    pub cols: Range<usize>,
}
impl NativeTensor {
    pub fn bytes(&self) -> usize {
        self.rows.len() * self.cols.len()
    }
}

#[derive(Debug, Clone)]
pub enum LinearStorage {
    Bf16(NativeTensor),
    Fp8 {
        source: String,
        layout: NativeLayout,
    },
    Trellis(CoreWeightLayout),
}

#[derive(Debug, Clone)]
pub struct Linear {
    pub shape: [usize; 2],
    pub logical_outputs: usize,
    pub partial: bool,
    pub storage: LinearStorage,
}

#[derive(Debug)]
pub struct WeightPlan {
    pub rank: usize,
    pub ranks: usize,
    pub linears: BTreeMap<String, Linear>,
    pub tensors: BTreeMap<String, NativeTensor>,
    /// Projection owners retain the BF16 sink for prefill and widen it for the F32 context merge.
    pub context_sinks: std::collections::BTreeSet<String>,
    /// E2 ABI packs three separately published F32 alpha scalars.
    pub mhc_scales: BTreeMap<String, [NativeTensor; 3]>,
    /// Whole-owned native BF16 source, packed once into UK and UV.
    pub absorbed: BTreeMap<String, NativeTensor>,
    /// Draft W1 source is [rank, vocabulary]. The arena lookup is [vocabulary, rank].
    pub markov_lookup_source: Option<NativeTensor>,
    pub arena: WeightArenaLayout,
}

fn local_axis(
    cfg: &Ernie55FlashConfig,
    name: &str,
    rank: usize,
    ranks: usize,
) -> Option<(CoreSplit, usize, usize)> {
    match weights::share(cfg, name, ranks) {
        Share::Optional => None,
        Share::Owner(owner) => (rank == owner).then_some((CoreSplit::Whole, 0, 1)),
        Share::Replicated => Some((CoreSplit::Whole, 0, 1)),
        Share::Split => Some((
            if weights::core_split(cuteafd_loader_placement::plan::format::split_stem(name).0) == CoreSplit::Input {
                CoreSplit::Input
            } else {
                CoreSplit::Output
            },
            rank,
            ranks,
        )),
    }
}

fn rect(
    name: &str,
    shape: &[usize],
    width: usize,
    split: CoreSplit,
    rank: usize,
    ranks: usize,
) -> Result<NativeTensor> {
    let n = if shape.len() == 2 { shape[0] } else { 1 };
    let k = shape.iter().product::<usize>() / n;
    let (rows, cols) = match split {
        CoreSplit::Whole => (0..n, 0..k * width),
        CoreSplit::Output if shape.len() == 2 => {
            ensure!(n % ranks == 0, "{name}: indivisible rows");
            (rank * n / ranks..(rank + 1) * n / ranks, 0..k * width)
        }
        _ => {
            ensure!(k % ranks == 0, "{name}: indivisible columns");
            (
                0..n,
                rank * k / ranks * width..(rank + 1) * k / ranks * width,
            )
        }
    };
    Ok(NativeTensor {
        source: name.into(),
        rows,
        cols,
    })
}

use cuteafd_loader_placement::formats::mul1_prefill::{self, Dense, Output, OwnerLayout, Precision};

/// Explicit TP1 qualification only. No serving default selects this owner.
#[derive(Debug, Clone, Copy)]
pub struct TargetPrefill {
    pub sms: usize,
    pub precision: Precision,
}

#[derive(Debug, Clone)]
pub struct PrefillLayout(OwnerLayout);

impl PrefillLayout {
    pub fn owner(&self) -> &OwnerLayout { &self.0 }

    pub fn receipts(&self) -> Result<[(&'static str, usize); 2]> {
        self.0.slot(None)?.owners.try_into().map_err(|_| anyhow::anyhow!("ERNIE TP1 has no raw result plane"))
    }

    /// Only A8 can release the legacy chain's prefill capacity. A16 falls
    /// back for short units and projections with fewer outputs than inputs.
    pub fn chain_rows(&self, decode: usize) -> usize {
        if self.0.precision == Precision::A8 { decode } else { self.0.capacity }
    }

    pub fn program_names(&self, manifest: &serde_json::Value) -> Result<Vec<String>> {
        ensure!(mul1_prefill::package_has(manifest, &self.0), "ERNIE requires SM120 MUL1 target prefill exports");
        let names = self.0.programs().into_iter().map(|name| format!("dense_trellis_k6_{name}")).collect::<Vec<_>>();
        let listed: std::collections::BTreeSet<_> = manifest["programs"].as_array().context("ERNIE program inventory")?
            .iter().filter_map(|p| p["name"].as_str()).collect();
        for name in &names {
            ensure!(listed.contains(name.as_str()), "ERNIE missing target prefill program {name}");
        }
        Ok(names)
    }
}

impl WeightPlan {
    pub fn prefill_layout(&self, config: TargetPrefill, rows: usize) -> Result<PrefillLayout> {
        ensure!(self.ranks == 1 && self.markov_lookup_source.is_none(), "ERNIE MUL1 prefill requires a TP1 target");
        let mut matrices = Vec::new();
        for (stem, linear) in &self.linears {
            let w = match &linear.storage {
                LinearStorage::Trellis(w) => w,
                LinearStorage::Bf16(_) => continue,
                LinearStorage::Fp8 { .. } => anyhow::bail!("ERNIE MUL1 prefill cannot bind an FP8 target"),
            };
            ensure!(!linear.partial && w.side == TrellisSide::Output && w.ranks == 1 && w.rotation == 128
                && w.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1
                && matches!(w.width(), 6 | 8) && stem != weights::HEAD_STEM && !stem.starts_with(weights::MTP_PREFIX),
                "{stem}: ERNIE target prefill requires TP1 H128 MUL1 K6/K8 body projections");
            matrices.push(Dense::new(w.shape[1], w.shape[0], w.width(), 1, Output::Bf16)?);
        }
        Ok(PrefillLayout(OwnerLayout::new(matrices, rows, config.sms, config.precision)?))
    }


    /// Per-plane maxima for the programs that can execute on this rank's one
    /// serialized target stream. BF16 projections require no external scratch.
    pub fn projection_scratch(&self, rows: usize) -> Result<Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout>> {
        use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
        let mut scratch: Option<ProjectionScratchLayout> = None;
        for linear in self.linears.values() {
            let layout = match &linear.storage {
                LinearStorage::Bf16(_) => continue,
                LinearStorage::Trellis(weight) => ProjectionScratchLayout::for_weight(weight, rows)?,
                LinearStorage::Fp8 { .. } => ProjectionScratchLayout {
                    rows, extents: BTreeMap::from([("fp8", 256)]),
                },
            };
            if let Some(existing) = &mut scratch {
                existing.merge(&layout)?;
            } else {
                scratch = Some(layout);
            }
        }
        Ok(scratch)
    }

    pub fn mla_stride(&self) -> Result<usize> {
        let mut strides = self.linears.iter()
            .filter(|(name, _)| name.ends_with(".self_attn.kv_a_proj_with_mqa"))
            .map(|(_, l)| l.shape[0]);
        let stride = strides.next().context("ERNIE target rank lacks MLA KV-A")?;
        ensure!(matches!(stride, 576 | 640) && strides.all(|n| n == stride),
            "ERNIE target rank has inconsistent native KV-A stride");
        Ok(stride)
    }

    /// The same stored shapes, output kinds and capacity selection as
    /// RankProjections::load; shared validators return actual exported names
    /// (including dense-trellis aliases), never namespace guesses.
    pub fn selected_projection_programs(&self, manifest: &serde_json::Value, rows: usize)
        -> Result<std::collections::BTreeSet<String>> {
        self.selected_projection_programs_for_rows(manifest, rows, 64)
    }

    pub fn selected_projection_programs_for_rows(
        &self,
        manifest: &serde_json::Value,
        rows: usize,
        decode_rows: usize,
    ) -> Result<std::collections::BTreeSet<String>> {
        self.selected_projection_programs_with_chain(manifest, rows, decode_rows, rows)
    }

    pub(super) fn selected_projection_programs_with_chain(
        &self, manifest: &serde_json::Value, rows: usize, decode_rows: usize, chain_rows: usize,
    ) -> Result<std::collections::BTreeSet<String>> {
        use cuteafd_ffi::{
            draft_projection::{ProjectionOutput, validate_package_geometry_with_output},
            dense_trellis::{TrellisDType, validate_package_geometry_bits},
            native_attention::validate_package_geometry as validate_fp8,
        };
        use cuteafd_loader_placement::{placement::inventory::ProgramsManifest, placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
        use std::collections::BTreeSet;
        let mut names = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut fp8_decode_requests: Vec<NativeProgram<'_>> = Vec::new();
        for (stem, linear) in &self.linears {
            let [n,k] = linear.shape;
            let output = if linear.partial { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 };
            // A single native contract is shared by repeated layers.
            match &linear.storage {
                LinearStorage::Bf16(_) => {
                    if seen.insert((0, k, n, linear.partial, 0)) {
                        names.insert(validate_package_geometry_with_output(manifest, k, n, rows, output)
                            .with_context(|| format!("ERNIE BF16 projection {stem}"))?);
                    }
                }
                LinearStorage::Fp8 { layout, .. } => {
                    if seen.insert((1, k, n, linear.partial, 0)) {
                        let (name, bytes) = validate_fp8(manifest, k, n, rows, output)
                            .with_context(|| format!("ERNIE FP8 projection {stem}"))?;
                        ensure!(bytes == 256, "ERNIE FP8 scratch differs for {stem}");
                        names.insert(name);
                        if decode_rows > 64 {
                            fp8_decode_requests.push(NativeProgram { layout, output });
                        }
                    }
                }
                LinearStorage::Trellis(weight) => {
                    ensure!(weight.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1,
                        "{stem}: ERNIE target expects MUL1");
                    if seen.insert((2, weight.shape[1], weight.shape[0], linear.partial, weight.bits)) {
                        names.extend(validate_package_geometry_bits(manifest, weight.shape[1], weight.shape[0],
                            if linear.partial { 2 } else { 1 }, weight.bits, "mul1", chain_rows, TrellisDType::Bf16)
                            .with_context(|| format!("ERNIE trellis projection {stem}"))?);
                    }
                }
            }
        }
        if !fp8_decode_requests.is_empty() {
            let native_manifest = ProgramsManifest::from_manifest(manifest)
                .context("ERNIE native FP8 decode manifest parse")?;
            let resolved = NativePrograms::resolve_decode(
                &fp8_decode_requests,
                decode_rows,
                Some(&native_manifest),
            )
            .map_err(|error| anyhow::anyhow!("ERNIE FP8 m{decode_rows} decode projections refused: {error}"))?;
            ensure!(
                resolved.fp8_scratch_bytes == 256,
                "ERNIE FP8 m{decode_rows} decode scratch {} differs from 256 B admission",
                resolved.fp8_scratch_bytes
            );
            names.extend(resolved.programs);
        }
        Ok(names)
    }

    pub fn target(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, rank: usize, ranks: usize,
        attention: cuteafd_loader_placement::placement::AttentionPlacement) -> Result<Self> {
        let context = super::fit::resolve_attention(Some(attention), ranks)? == cuteafd_loader_placement::placement::AttentionPlacement::Context;
        Self::read(cfg, checkpoint, rank, ranks, None, false, context)
    }

    /// Expert regions lead the same allocation as the selected dense draft weights.
    pub fn draft(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, rank: usize, ranks: usize,
        manifest: &cuteafd_loader_placement::V41Exl3Manifest) -> Result<Self> {
        Self::draft_with_outer(cfg, checkpoint, rank, ranks, manifest, false)
    }

    /// A whole lead draft on a split target needs its own full checkpoint
    /// embedding and vocabulary head, since the target owns only a shard.
    pub fn draft_with_outer(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, rank: usize, ranks: usize,
        manifest: &cuteafd_loader_placement::V41Exl3Manifest, whole_outer: bool) -> Result<Self> {
        ensure!(!whole_outer || (rank == 0 && ranks == 1), "ERNIE shared outer weights require whole lead draft");
        ensure!(manifest.naming == cuteafd_loader_placement::V41Exl3Naming::Ernie55Flash
            && manifest.experts.draft_stages == cfg.dspark_stages() && manifest.experts.draft_experts == cfg.experts,
            "ERNIE dSpark manifest geometry");
        Self::read(cfg, checkpoint, rank, ranks, Some(manifest), whole_outer, false)
    }

    fn read(
        cfg: &Ernie55FlashConfig,
        checkpoint: &Checkpoint,
        rank: usize,
        ranks: usize,
        draft: Option<&cuteafd_loader_placement::V41Exl3Manifest>,
        whole_outer: bool,
        context: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks,
            "ERNIE coordinator rank"
        );
        let is_draft = draft.is_some();
        let selected = |name: &str| name.starts_with(weights::MTP_PREFIX) == is_draft
            || (whole_outer && matches!(name, "model.embed_tokens.weight" | "lm_head.weight"
                | "model.lm_head.multimax_ranges" | "model.lm_head.multimax_ts"));
        let mut contract = weights::contract(cfg);
        contract.retain(|name, _| selected(name));
        let mut expected: BTreeMap<String, Vec<usize>> = contract
            .iter()
            .filter(|(_, e)| e.shape.len() == 2)
            .map(|(n, e)| {
                (
                    format!("{}.weight", n.strip_suffix(".weight").unwrap_or(n)),
                    e.shape.clone(),
                )
            })
            .collect();
        for a in contract
            .keys()
            .filter_map(|n| n.strip_suffix(".linear_o_group_proj"))
        {
            for (stem, shape) in weights::o_group_stems(cfg, a) {
                expected.insert(format!("{stem}.weight"), shape.to_vec());
            }
        }
        let core = cuteafd_loader_placement::formats::trellis_core::read_projections(
            checkpoint,
            &expected,
            |name| !name.contains(".experts.") && selected(name),
            weights::core_contract,
        )?;
        checkpoint.validate_fp8_roles_where(
            "ERNIE dense weights",
            selected,
            weights::fp8_role,
        )?;
        let mut linears = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut add_core =
            |stem: &str, p: &CoreProjection, ownership: (CoreSplit, usize, usize)| -> Result<()> {
                let (split, part, parts) = ownership;
                let partial = split == CoreSplit::Input;
                let layout = CoreWeightLayout::new(
                    p,
                    if partial {
                        TrellisSide::Input
                    } else {
                        TrellisSide::Output
                    },
                    part,
                    parts,
                )?;
                let logical_outputs = if split == CoreSplit::Output {
                    p.shape[0] / parts
                } else {
                    p.shape[0]
                };
                linears.insert(
                    stem.into(),
                    Linear {
                        shape: layout.shape,
                        logical_outputs,
                        partial,
                        storage: LinearStorage::Trellis(layout),
                    },
                );
                Ok(())
            };
        for (stem, p) in &core {
            if let Some(axis) = local_axis(cfg, &format!("{stem}.trellis"), rank, ranks) {
                add_core(stem, p, axis)?;
            }
        }
        for (name, entry) in contract {
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            if core.contains_key(stem) {
                continue;
            }
            if let Some(attn) = stem.strip_suffix(".linear_o_group_proj") {
                let groups = weights::o_group_stems(cfg, attn);
                if groups.iter().all(|(s, _)| core.contains_key(s)) {
                    continue;
                }
                ensure!(
                    groups.iter().all(|(s, _)| !core.contains_key(s)),
                    "{stem}: mixed grouped storage"
                );
                validate_header(checkpoint, &name, &entry)?;
                for (g, (group, shape)) in groups.into_iter().enumerate() {
                    if g * ranks / cfg.o_groups != rank {
                        continue;
                    }
                    let linear = native_linear(
                        checkpoint,
                        &name,
                        shape,
                        CoreSplit::Output,
                        g,
                        cfg.o_groups,
                        shape[0],
                    )?;
                    linears.insert(group, linear);
                }
                continue;
            }
            let Some((split, part, parts)) = local_axis(cfg, &name, rank, ranks) else {
                continue;
            };
            validate_header(checkpoint, &name, &entry)?;
            if entry.shape.len() == 2 && weights::core_contract(stem).is_some() {
                let [n, k] = [entry.shape[0], entry.shape[1]];
                let shape = match split {
                    CoreSplit::Output => [n / parts, k],
                    CoreSplit::Input => [n, k / parts],
                    CoreSplit::Whole => [n, k],
                };
                linears.insert(
                    stem.into(),
                    native_linear(checkpoint, &name, shape, split, part, parts, shape[0])?,
                );
            } else {
                let width = if entry.storage == Storage::Bf16 { 2 } else { 4 };
                tensors.insert(
                    name.clone(),
                    rect(&name, &entry.shape, width, split, part, parts)?,
                );
            }
        }
        let mut mhc_scales = BTreeMap::new();
        let (prefix, blocks) = if is_draft { ("model.mtp", cfg.dspark_stages()) }
            else { ("model.layers", cfg.layers) };
        for layer in 0..blocks {
            for tag in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
                let stem = format!("{prefix}.{layer}.{tag}");
                let mut scales = Vec::new();
                for alpha in ["alpha_pre", "alpha_post", "alpha_res"] {
                    scales.push(
                        tensors
                            .remove(&format!("{stem}.{alpha}"))
                            .context("ERNIE mHC alpha missing")?,
                    );
                }
                let scales: [NativeTensor; 3] = scales
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("ERNIE mHC alpha count"))?;
                ensure!(
                    scales.iter().all(|t| t.bytes() == 4),
                    "ERNIE mHC alpha geometry"
                );
                mhc_scales.insert(format!("{stem}.scale"), scales);
            }
        }
        let mut absorbed = BTreeMap::new();
        for layer in cfg.mla_layers() {
            let stem = format!("model.layers.{layer}.self_attn.kv_b_proj");
            if let Some(tensor) = tensors.remove(&format!("{stem}.weight")) {
                ensure!(
                    tensor.bytes()
                        == cfg.mla_heads
                            * (cfg.mla_qk_nope_dim + cfg.mla_v_head_dim)
                            * cfg.mla_kv_lora_rank
                            * 2,
                    "ERNIE native KV-B extent"
                );
                absorbed.insert(stem, tensor);
            }
        }
        let mut context_sinks = std::collections::BTreeSet::new();
        if context {
            for layer in cfg.mla_layers().into_iter().filter(|&l| cfg.mla_owner(l, ranks) == Some(rank)) {
                let name = format!("model.layers.{layer}.self_attn.core_attention.softmax_offset");
                let sink = tensors.get(&name).with_context(|| format!("missing MLA sink {name}"))?;
                ensure!(sink.bytes() == cfg.mla_heads * 2, "{name}: expected one BF16 sink per MLA head");
                context_sinks.insert(name);
            }
        }
        let mut members = Vec::new();
        let markov_lookup_source = if let Some(exl3) = draft {
            for stage in 0..cfg.dspark_stages() {
                let bytes = exl3.resident_arena_bytes_all_ranks(cuteafd_loader_placement::V41Exl3Layer::Dspark(stage), ranks, false)?[rank];
                members.push((format!("expert.{stage}"), usize::try_from(bytes)?));
            }
            let lookup = tensors.remove("model.mtp.markov_head.markov_w1.weight").context("ERNIE dSpark Markov W1")?;
            ensure!(lookup.rows == (0..cfg.dspark_markov_rank) && lookup.cols == (0..cfg.vocab * 2),
                "ERNIE Markov lookup source must be complete on each rank");
            members.push(("model.mtp.markov_head.lookup".into(), lookup.bytes()));
            Some(lookup)
        } else { None };
        for stem in absorbed.keys() {
            members.push((
                format!("{stem}.uk"),
                cfg.mla_heads * cfg.mla_kv_lora_rank * cfg.mla_qk_nope_dim * 2,
            ));
            members.push((
                format!("{stem}.uv"),
                cfg.mla_heads * cfg.mla_v_head_dim * cfg.mla_kv_lora_rank * 2,
            ));
        }
        members.extend(context_sinks.iter().map(|name| (format!("{name}.f32"), cfg.mla_heads * 4)));
        members.extend(mhc_scales.keys().map(|n| (n.clone(), 12)));
        for (name, tensor) in &tensors {
            members.push((name.clone(), tensor.bytes()));
        }
        for (stem, linear) in &linears {
            match &linear.storage {
                LinearStorage::Bf16(tensor) => {
                    members.push((format!("{stem}.weight"), tensor.bytes()))
                }
                LinearStorage::Fp8 { layout, .. } => {
                    let ext = layout.allocation_extents()?;
                    members.push((format!("{stem}.payload"), usize::try_from(ext[0])?));
                    members.push((format!("{stem}.scales"), usize::try_from(ext[1])?));
                }
                LinearStorage::Trellis(layout) => members.extend(layout.arena_tensors(stem)?),
            }
        }
        let owner = if is_draft { "dspark" } else { "target" };
        let arena = WeightArenaLayout::new(format!("ernie55_flash.{owner}.rank{rank}"), members)?;
        Ok(Self {
            rank,
            ranks,
            linears,
            tensors,
            mhc_scales,
            context_sinks,
            absorbed,
            markov_lookup_source,
            arena,
        })
    }
}

fn validate_header(checkpoint: &Checkpoint, name: &str, entry: &weights::Entry) -> Result<()> {
    let h = checkpoint
        .header(name)
        .with_context(|| format!("missing target header {name}"))?;
    let dtype = if entry.storage == Storage::Bf16 {
        DType::Bf16
    } else {
        DType::F32
    };
    ensure!(
        h.dtype == dtype && h.shape == entry.shape,
        "{name}: target dtype/shape mismatch {:?} {:?}",
        h.dtype,
        h.shape
    );
    Ok(())
}

fn native_linear(
    checkpoint: &Checkpoint,
    source: &str,
    mut shape: [usize; 2],
    split: CoreSplit,
    rank: usize,
    ranks: usize,
    logical_outputs: usize,
) -> Result<Linear> {
    let h = checkpoint.header(source).context("native source header")?;
    let fp8 = checkpoint.converts_to_fp8(source);
    let storage = if fp8 {
        let stored = weights::fp8_role(source).stored_shape([h.shape[0], h.shape[1]])?;
        if split == CoreSplit::Whole {
            shape = stored;
        } else {
            ensure!(
                shape[0] % 128 == 0 && shape[1] % 128 == 0,
                "{source}: FP8 rank/group block geometry"
            );
        }
        LinearStorage::Fp8 {
            source: source.into(),
            layout: NativeLayout {
                stem: source.strip_suffix(".weight").unwrap_or(source).into(),
                shape,
                fp8,
                rank,
                ranks,
                split,
            },
        }
    } else {
        LinearStorage::Bf16(rect(source, &h.shape, 2, split, rank, ranks)?)
    };
    // Grouping is an output partition of the source, never a TP input partial.
    Ok(Linear {
        shape,
        logical_outputs,
        partial: split == CoreSplit::Input,
        storage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::draft_projection::ProjectionOutput;

    fn fp8_m128_entry(k: usize, n: usize, output: ProjectionOutput) -> serde_json::Value {
        let name = cuteafd_ffi::native_attention::name_scheduled(
            k,
            n,
            128,
            output,
            cuteafd_ffi::draft_projection::ProjectionSchedule::RowTiled,
        );
        serde_json::json!({
            "name": name,
            "capacity_rows": 128,
            "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
            "scalars": [{"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": 256},
            "geometry": {
                "input_features": k,
                "output_features": n,
                "output_dtype": output.torch_dtype(),
                "max_rows": 128,
                "decode_rows": 128,
                "scale_block": 128,
                "storage": "row_major_e4m3",
                "reduction": "canonical_fp8_gemv128_w8a16"
            }
        })
    }

    fn fp8_stage_entry(k: usize, n: usize, stage: usize, output: ProjectionOutput) -> serde_json::Value {
        let name = cuteafd_ffi::native_attention::name_scheduled(
            k,
            n,
            stage,
            output,
            cuteafd_ffi::draft_projection::ProjectionSchedule::RowTiled,
        );
        serde_json::json!({
            "name": name,
            "capacity_rows": stage,
            "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
            "scalars": [{"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": 256},
            "geometry": {
                "input_features": k,
                "output_features": n,
                "output_dtype": output.torch_dtype(),
                "max_rows": stage,
                "decode_rows": if stage <= 128 { stage } else { 64 },
                "scale_block": 128,
                "storage": "row_major_e4m3",
                "reduction": "canonical_fp8_gemv64_w8a16"
            }
        })
    }

    #[test]
    fn selected_projection_programs_for_rows_enforces_fp8_m128_on_wide_decode() -> Result<()> {
        let mut linears = BTreeMap::new();
        linears.insert(
            "model.layers.0.self_attn.q_a_proj".into(),
            Linear {
                shape: [1024, 4096],
                logical_outputs: 1024,
                partial: false,
                storage: LinearStorage::Fp8 {
                    source: "model.layers.0.self_attn.q_a_proj.weight".into(),
                    layout: NativeLayout {
                        stem: "model.layers.0.self_attn.q_a_proj".into(),
                        shape: [1024, 4096],
                        fp8: true,
                        rank: 0,
                        ranks: 2,
                        split: CoreSplit::Output,
                    },
                },
            },
        );
        linears.insert(
            "model.layers.0.self_attn.o_proj".into(),
            Linear {
                shape: [4096, 8192],
                logical_outputs: 4096,
                partial: true,
                storage: LinearStorage::Fp8 {
                    source: "model.layers.0.self_attn.o_proj.weight".into(),
                    layout: NativeLayout {
                        stem: "model.layers.0.self_attn.o_proj".into(),
                        shape: [4096, 8192],
                        fp8: true,
                        rank: 0,
                        ranks: 2,
                        split: CoreSplit::Input,
                    },
                },
            },
        );
        let plan = WeightPlan {
            rank: 0,
            ranks: 2,
            linears,
            tensors: BTreeMap::new(),
            mhc_scales: BTreeMap::new(),
            context_sinks: std::collections::BTreeSet::new(),
            absorbed: BTreeMap::new(),
            markov_lookup_source: None,
            arena: WeightArenaLayout::new("test.ernie55.fp8", vec![("dummy".into(), 256)])?,
        };

        let narrow = serde_json::json!({
            "programs": [
                fp8_stage_entry(4096, 1024, 4096, ProjectionOutput::Bf16),
                fp8_stage_entry(8192, 4096, 4096, ProjectionOutput::F32),
            ]
        });
        // Narrow manifest passes decode_rows=64 and fails closed at decode_rows=128.
        let names64 = plan.selected_projection_programs_for_rows(&narrow, 2048, 64)?;
        assert!(names64.contains("native_attention_n1024_k4096_m4096"));
        assert!(names64.contains("native_attention_n4096_k8192_m4096_f32"));
        let err = plan
            .selected_projection_programs_for_rows(&narrow, 2048, 128)
            .expect_err("narrow FP8 manifest must fail closed at decode_rows=128");
        assert!(format!("{err:#}").contains("native_attention_n1024_k4096_m128") || format!("{err:#}").contains("native_attention_n4096_k8192_m128_f32"), "{err:#}");

        // Adding only the Bf16 m128 export still refuses the missing F32 m128 export.
        let partial_wide = serde_json::json!({
            "programs": [
                fp8_stage_entry(4096, 1024, 4096, ProjectionOutput::Bf16),
                fp8_stage_entry(8192, 4096, 4096, ProjectionOutput::F32),
                fp8_m128_entry(4096, 1024, ProjectionOutput::Bf16),
            ]
        });
        let err_f32 = plan
            .selected_projection_programs_for_rows(&partial_wide, 2048, 128)
            .expect_err("missing F32 m128 export must fail closed");
        assert!(format!("{err_f32:#}").contains("native_attention_n4096_k8192_m128_f32"), "{err_f32:#}");

        // Complete wide manifest passes decode_rows=128 and includes both m128 symbols.
        let wide = serde_json::json!({
            "programs": [
                fp8_stage_entry(4096, 1024, 4096, ProjectionOutput::Bf16),
                fp8_stage_entry(8192, 4096, 4096, ProjectionOutput::F32),
                fp8_m128_entry(4096, 1024, ProjectionOutput::Bf16),
                fp8_m128_entry(8192, 4096, ProjectionOutput::F32),
            ]
        });
        let names128 = plan.selected_projection_programs_for_rows(&wide, 2048, 128)?;
        assert!(names128.contains("native_attention_n1024_k4096_m128"));
        assert!(names128.contains("native_attention_n4096_k8192_m128_f32"));
        Ok(())
    }
}
