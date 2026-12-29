//! Qwen4 MoE native FITQ 2.0 `#1061` streaming staging planner and
//! `Family::fitq2_executable_plan` admission (#930 Part 2).
//!
//! Connects Qwen4 MoE's catalog, memory table, and program-bank verifier cleanly
//! to `#1061`'s shared staging descriptors (`plan_exact_staging`,
//! `plan_dense_staging`, `plan_routed_layer_staging`, `resident_accounting`) and
//! `Family::fitq2_executable_plan`, preserving zero `"other"` bytes and exact
//! byte parity across `1/2` RTX and `1/2/4/8` Sparks (including EP2 x TP4 on 8
//! Sparks).

use super::{
    layer_routed_arena_layout, manifest_shard_inventory_sha256, resolve_bank_prefill_policy,
    resolve_decode_and_swap, resolve_exact_tensor_layer, MtpNative, MtpNativeFormat,
    Fitq2ExternalDraftBank, ProgramBankVerification, Qwen4Fitq2Catalog, Qwen4Fitq2MemoryTable,
    Qwen4Fitq2RankPartition, Qwen4Fitq2Topology, ResolvedFitq2Prefill, FITQ2_DECODE_ROWS,
    FITQ2_RTX_WORLDS, FITQ2_SPARK_WORLDS,
};
use crate::{
    families::qwen4::{
        core::expected as keep_list_expected,
        core_admission::stem_layer,
        decode_capacity,
        draft_prefix::ParsedDrafter,
        moe_fp8::vision_tensors,
        packs_prefill, qwen4_moe_step_scratch_from_manifest, resident, Qwen4Attention, Qwen4Config,
    },
    placement::families::qwen4::{
        host::{
            mtp_pinned_logits_bytes, pinned_logits_bytes_rows, prefix_geometry_for_moe_rht128,
            prefix_quota, scoring_logits_bytes_rows, HostMemory, PleHost, QwenHost, UploadInputs,
            QWEN4_ENGRAM_DECODE_LANES,
        },
        encoder::{
            qwen_vision_scratch_bytes, qwen_vision_weight_bytes, rtx_planned_vision, spark_vision_owners,
            validate_tower_home, QWEN4_MOE_VISION_OUTPUT_WIDTH,
        },
        moe_plan::{
            draft_head_rows, is_public_rht128_i4mr, qwen4_moe_bms_rank_owners,
            qwen4_moe_gdn_commit_bytes, qwen4_moe_hop_layout, qwen4_moe_rank_state_requests,
            qwen4_moe_selector_allocations, qwen4_moe_spark_intake_owner,
            qwen4_moe_step_page_map_requests, qwen4_moe_step_page_map_slope, qwen4_moe_tp2_owners,
            rank_stream_peak_with_prefix_and_draft, MoeDrafter, MountMode, Qwen4MoeTp2Owners,
            STEP_BUFFER_MINIMUM,
        },
    },
    serving_capacity::{
        qwen_cache_geometry_placed_rows, qwen_cache_geometry_placed_rows_bms_candidate,
        qwen_cache_geometry_rows_for_moe_rht128, qwen_step_workspace_requests,
        qwen4_moe_resolve_reserve_for_cut, QwenGraphShapeKey, QWEN_UNIT_PAGES, QWEN_UNIT_ROWS,
    },
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{
    memory_layout::{
        Basis, Category, DeviceKind, DeviceLayout, Item as MemoryItem, ItemLifetime, MemoryLayout,
        DRIVER_PAGE_TABLES_GROUP, SPARK_WORKER_PROCESS_RESIDENT_GROUP,
    },
    memory_policy::MemoryPolicy,
    DType, Exl3RowPolicy, ExpertGeometry, SparkReplyFormat,
};
use cuteafd_loader_io::media::{ImageFamily, ProcessorConfig, QWEN_MAX_IMAGE_TOKENS};
use cuteafd_loader_io::formats::{
    exl3_contract::{mtp, routed},
    exl3_storage::{fitq_fixed_factor, fitq_srow_header_bytes},
    fitq2::{check_n64_major_geometry, check_slice, fitq2_marker_tile_bytes, Kind, Manifest, Record},
    mapped_table::table_reactor_workspace_bytes,
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            dense_staging_arena_layout, plan_dense_staging, plan_exact_staging,
            plan_routed_layer_staging_abi, plan_routed_layer_staging_ep, resident_accounting, Fitq2RoutedAbi,
            Fitq2RoutedPrograms,
            routed_projections_peak_transient_bytes, DenseProjectionStaging, ExactTensorStaging,
            ExpertTileOrder, MatrixBytes, PhysicalPart, ResidentAccounting, RoutedLayerStaging,
            RoutedProjectionKind, RoutedProjectionSource, RoutedTierStaging, RoutedWordTransform,
        },
        trellis_core::CoreSplit,
    },
    placement::{
        inventory::loaded_code_allowance,
        planner::{
            allocation_granularity_forecast, cuda_stream_slab_bytes, driver_page_table_bytes,
            portable_table_bytes, ByteCurve, ComponentKind, Context as PlanContext, Device, Domain,
            Location, ALLOCATION_GRANULARITY_GROUP,
        },
        prepare_pool, reserve, ArchContext, AttentionPlacement, Onboard, PoolFacts, PoolMemory,
    },
    plan::{
        checkpoint::{Checkpoint, CheckpointView, CoreView},
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill::{Policy, Request},
    },
    serving_capacity::{
        decode_graph_buckets::BucketsMode,
        prefill_waves::{prefill_shape, PrefillOverrides, RESERVE_ROWS},
        spark_host_transport, PrefillShape as UnitPrefillShape, WeightArenaLayout,
    },
};
use cuteafd_loader_plan::plan::{
    encoder::{candidates, EncoderGpuBudget, EncoderHardware, EncoderKind, EncoderPlacement, EncoderRequest, EncoderSparkBudget},
    family::{ExpertContract, Hint, RuntimeStatus},
    fitq2::{ExecutableDeployment, ExecutablePlan, Fitq2PlanContext},
    layout::{planner_host_memory, HostMemorySample, LayoutOptions},
    spec::{
        AttentionKind, FfnKind, LayerSpec, MappedTableSpec, ModelSpec, MoeSpec, RopeSpec,
        SpeculatorSpec,
    },
    MediaMode,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::PathBuf,
};

const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";
const FITQ2_EXACT_PREFIX: &str = "model.language_model.";

#[derive(Debug, thiserror::Error)]
enum MtpBinding {
    #[error("Qwen4 FITQ MTP needs a complete {0} core and quantized experts")]
    Checkpoint(&'static str),
    #[error("Qwen4 FITQ MTP core program bank")]
    Core,
    #[error("Qwen4 FITQ MTP TP1 program bank")]
    Routed(String),
}

/// Bind the independent whole-rank draft inside the target's decode resolution.
pub fn bind_mtp_programs(
    view: &CheckpointView,
    format: MtpNativeFormat,
    device: i32,
    manifest: &std::path::Path,
    topology: &Qwen4Fitq2Topology,
    bank: &mut ProgramBankVerification,
    rank_sms: &[usize],
) -> Result<(MtpNative, super::RtxWorkspace)> {
    let source = match format {
        MtpNativeFormat::Fq6 => "fq6",
        MtpNativeFormat::Bf16 | MtpNativeFormat::BlockFp8 => "BF16",
    };
    let plan = MtpNative::plan(view, format, bank.tile_order, device).context(MtpBinding::Checkpoint(source))?;
    plan.admit_programs(bank, topology, rank_sms, manifest).context(MtpBinding::Core)?;
    let workspace = plan.installed_workspace(manifest, topology)
        .with_context(|| MtpBinding::Routed(super::package_name(plan.programs.bits())))?;
    Ok((plan, workspace))
}

struct Fitq2ExactEntry<'a> {
    record_shape: &'a [usize],
    dtype: &'a DType,
    meta_shape: &'a [usize],
    part: PhysicalPart,
}

/// Validated lookup index over active (non-MTP) `Kind::Exact` checkpoint records, shared
/// identically between planner arena sizing, `#1061` staging parity, and live H2D upload.
pub struct Fitq2ExactIndex<'a> {
    records: HashMap<&'a str, Fitq2ExactEntry<'a>>,
}

impl<'a> Fitq2ExactIndex<'a> {
    pub fn from_view(view: &'a CheckpointView, num_layers: usize) -> Result<Self> {
        let manifest = view
            .fitq2()
            .context("Qwen4 FITQ 2.0 exact coordinator planning requires a native FITQ 2.0 CheckpointView")?;
        let mut records = HashMap::new();
        for (name, record) in &manifest.records {
            if record.kind != Kind::Exact || mtp(name, num_layers) {
                continue;
            }
            let meta = record
                .parts
                .get("data")
                .with_context(|| format!("{name}: FITQ 2.0 exact record missing data part"))?;
            let part = PhysicalPart::from_record(record, "data")
                .with_context(|| format!("{name}: FITQ 2.0 exact record missing data part"))?;
            records.insert(
                name.as_str(),
                Fitq2ExactEntry {
                    record_shape: record.shape.as_slice(),
                    dtype: &meta.dtype,
                    meta_shape: meta.shape.as_slice(),
                    part,
                },
            );
        }
        Ok(Self { records })
    }

    pub fn from_staging(rtx_exact: &'a [Vec<ExactTensorStaging>]) -> Result<Self> {
        let mut records = HashMap::new();
        for rank_tensors in rtx_exact {
            for tensor in rank_tensors {
                ensure!(
                    records
                        .insert(
                            tensor.record_name.as_str(),
                            Fitq2ExactEntry {
                                record_shape: tensor.shape.as_slice(),
                                dtype: &tensor.dtype,
                                meta_shape: tensor.shape.as_slice(),
                                part: tensor.part.clone(),
                            },
                        )
                        .is_none(),
                    "{}: duplicate FITQ 2.0 exact staging entry across RTX ranks",
                    tensor.record_name
                );
            }
        }
        Ok(Self { records })
    }

    fn get(&self, name: &str) -> Result<&Fitq2ExactEntry<'a>> {
        self.records
            .get(name)
            .with_context(|| format!("Qwen4 FITQ 2.0 exact coordinator tensor missing: {name}"))
    }

    fn get_opt(&self, name: &str) -> Option<&Fitq2ExactEntry<'a>> {
        self.records.get(name)
    }

    fn expected_byte_len(name: &str, expected_shape: &[usize], elem_bytes: usize) -> Result<usize> {
        let elems = expected_shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .with_context(|| format!("{name}: expected shape {expected_shape:?} element count overflow"))?;
        ensure!(
            elems > 0,
            "{name}: expected non-empty shape, got {expected_shape:?}"
        );
        elems
            .checked_mul(elem_bytes)
            .with_context(|| format!("{name}: expected byte length overflow for {expected_shape:?}"))
    }

    fn check_shape_and_bytes(
        name: &str,
        entry: &Fitq2ExactEntry<'_>,
        expected_shape: &[usize],
        elem_bytes: usize,
        dtype_label: &str,
    ) -> Result<usize> {
        ensure!(
            entry.record_shape == expected_shape && entry.meta_shape == expected_shape,
            "{name}: expected {dtype_label} shape {expected_shape:?}, found record {:?} / part {:?}",
            entry.record_shape,
            entry.meta_shape
        );
        let expected_bytes = Self::expected_byte_len(name, expected_shape, elem_bytes)?;
        let expected_u64 = u64::try_from(expected_bytes)
            .with_context(|| format!("{name}: expected byte length overflow"))?;
        ensure!(
            entry.part.byte_length == expected_u64,
            "{name}: expected {expected_bytes} bytes for {dtype_label} {expected_shape:?}, found {} bytes",
            entry.part.byte_length
        );
        Ok(expected_bytes)
    }

    pub fn bf16_exact(&self, name: &str, expected_shape: &[usize]) -> Result<(&PhysicalPart, usize)> {
        let entry = self.get(name)?;
        ensure!(
            *entry.dtype == DType::Bf16,
            "{name}: expected BF16 exact operand {expected_shape:?}, found {:?} {:?}",
            entry.dtype,
            entry.record_shape
        );
        let bytes = Self::check_shape_and_bytes(name, entry, expected_shape, 2, "BF16")?;
        Ok((&entry.part, bytes))
    }

    pub fn bf16_bytes(&self, name: &str, expected_shape: &[usize]) -> Result<usize> {
        Ok(self.bf16_exact(name, expected_shape)?.1)
    }

    pub fn rows_bf16_bytes(&self, specs: &[(String, [usize; 2])]) -> Result<usize> {
        ensure!(!specs.is_empty(), "empty FITQ 2.0 packed exact row list");
        let mut total = 0usize;
        let mut cols = None;
        for (name, expected_shape) in specs {
            ensure!(
                cols.is_none_or(|c| c == expected_shape[1]),
                "{name}: inconsistent expected packed row columns ({:?} vs {:?})",
                expected_shape[1],
                cols
            );
            cols = Some(expected_shape[1]);
            let len = self.bf16_bytes(name, expected_shape)?;
            total = total
                .checked_add(len)
                .with_context(|| format!("{name}: packed row byte length overflow"))?;
        }
        Ok(total)
    }

    pub fn f32_exact(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<(&'a DType, &PhysicalPart, usize, usize)> {
        let entry = self.get(name)?;
        let (elem_bytes, dtype_label) = match entry.dtype {
            DType::F32 => (4usize, "F32"),
            DType::Bf16 => (2usize, "BF16"),
            other => bail!(
                "{name}: expected BF16 or F32 exact operand {expected_shape:?}, found {other:?} {:?}",
                entry.record_shape
            ),
        };
        let raw_len =
            Self::check_shape_and_bytes(name, entry, expected_shape, elem_bytes, dtype_label)?;
        let f32_len = match entry.dtype {
            DType::F32 => raw_len,
            DType::Bf16 => raw_len
                .checked_mul(2)
                .with_context(|| format!("{name}: BF16->F32 operand overflow"))?,
            _ => unreachable!(),
        };
        Ok((entry.dtype, &entry.part, raw_len, f32_len))
    }

    pub fn f32_operand_bytes(&self, name: &str, expected_shape: &[usize]) -> Result<usize> {
        let (_, _, _, f32_len) = self.f32_exact(name, expected_shape)?;
        Ok(resident::native_operand_bytes(f32_len))
    }

    pub fn ple_scale_exact(&self, p: &str) -> Result<Option<(&'a DType, &PhysicalPart)>> {
        let scale_name = format!("{p}.ple.ple_embedding.ngram_embedding.weight_scale");
        if let Some(entry) = self.get_opt(&scale_name) {
            let expected_bytes: u64 = match entry.dtype {
                DType::F32 => 4,
                DType::Bf16 => 2,
                other => bail!("{scale_name}: expected F32 or BF16 scalar, found {other:?}"),
            };
            let elems = entry
                .record_shape
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim));
            ensure!(
                elems == Some(1)
                    && entry.meta_shape == entry.record_shape
                    && entry.part.byte_length == expected_bytes,
                "{scale_name}: expected scalar {:?} ({expected_bytes} bytes), found record {:?} / \
                 part {:?} ({} bytes)",
                entry.dtype,
                entry.record_shape,
                entry.meta_shape,
                entry.part.byte_length
            );
            return Ok(Some((entry.dtype, &entry.part)));
        }
        let shard0 = format!("{p}.ple.ple_embedding.ngram_embedding.shard_0.weight");
        if let Some(entry) = self.get_opt(&shard0) {
            ensure!(
                *entry.dtype != DType::F8E4M3,
                "{scale_name}: missing PLE weight_scale for E4M3 n-gram table"
            );
        }
        Ok(None)
    }
}

pub fn fitq2_exact_view_key(specs: &[(String, [usize; 2])]) -> String {
    specs
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join("+")
}

/// Pre-validated GPU-resident exact coordinator region specification extracted once from a
/// native FITQ 2.0 checkpoint (`embed_tokens`, final `hyper_connection_mixer`, and per-layer
/// engine-consumed exact operands). Excludes host-mapped PLE n-gram table shards, unmounted
/// vision tensors, and CPU `NgramHasher` tables so planner admission and live
/// `Qwen4Fitq2CoreArenas::allocate` construct identical per-rank [`WeightArenaLayout`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Fitq2ExactCoordinatorSpec {
    pub embedding_bytes: usize,
    pub rank0_regions: Vec<(String, usize)>,
    pub layer_regions: Vec<Vec<(String, usize)>>,
    /// Exact checkpoint record names mounted into coordinator GPU exact arenas (excludes
    /// host-mapped PLE shards, unmounted `model.visual.*`, and CPU `NgramHasher` tables).
    pub mounted_records: BTreeSet<String>,
    /// Exact operands consumed as F32 even when stored as BF16.
    pub f32_operands: BTreeSet<String>,
}

impl Qwen4Fitq2ExactCoordinatorSpec {
    pub fn is_mounted_record(&self, name: &str) -> bool {
        self.mounted_records.contains(name)
    }

    fn from_index(exact: &Fitq2ExactIndex<'_>, cfg: &Qwen4Config, require_embedding: bool) -> Result<Self> {
        let h = cfg.hidden;
        let hc = cfg.hc_width();
        let hc_lowrank = cfg.hc_lowrank;
        let mut mounted_records = BTreeSet::new();
        let mut f32_operands = BTreeSet::new();

        let embedding_bytes = if require_embedding {
            let emb_name = format!("{FITQ2_EXACT_PREFIX}embed_tokens.weight");
            let bytes = exact.bf16_bytes(&emb_name, &[cfg.vocab_size, h])?;
            mounted_records.insert(emb_name);
            bytes
        } else {
            0
        };

        // Rank 0 owns the final hyper-connection mixer (`norm`, `w_down`, `w_up`).
        let mut rank0_regions = Vec::with_capacity(3);
        let mixer_prefix = format!("{FITQ2_EXACT_PREFIX}hyper_connection_mixer");
        for (suffix, shape) in [
            ("hc_norm.weight", vec![hc]),
            ("input_mix_weight_down.weight", vec![hc_lowrank, hc]),
            ("input_mix_weight_up.weight", vec![hc, hc_lowrank]),
        ] {
            let name = format!("{mixer_prefix}.{suffix}");
            let bytes = resident::native_operand_bytes(exact.bf16_bytes(&name, &shape)?);
            mounted_records.insert(name.clone());
            rank0_regions.push((name, bytes));
        }

        let mut layer_regions = Vec::with_capacity(cfg.layers);
        for layer in 0..cfg.layers {
            let p = format!("{FITQ2_EXACT_PREFIX}layers.{layer}");
            let mut regions = Vec::new();

            for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let sp = format!("{p}.{site}");
                let norm = format!("{sp}.hc_norm.weight");
                let down = format!("{sp}.input_mix_weight_down.weight");
                let inject = format!("{sp}.block_inject_weight.weight");
                let up = format!("{sp}.input_mix_weight_up.weight");
                regions.push((
                    norm.clone(),
                    resident::native_operand_bytes(exact.bf16_bytes(&norm, &[hc])?),
                ));
                mounted_records.insert(norm);
                let di = [
                    (down, [hc_lowrank, hc]),
                    (inject, [cfg.hc_count, hc]),
                ];
                regions.push((
                    fitq2_exact_view_key(&di),
                    resident::native_operand_bytes(exact.rows_bf16_bytes(&di)?),
                ));
                for (name, _) in &di {
                    mounted_records.insert(name.clone());
                }
                regions.push((
                    up.clone(),
                    resident::native_operand_bytes(exact.bf16_bytes(&up, &[hc, hc_lowrank])?),
                ));
                mounted_records.insert(up);
            }

            match cfg.attention[layer] {
                Qwen4Attention::Gdn => {
                    let a = |leaf: &str| format!("{p}.linear_attn.{leaf}");
                    let ba = [
                        (a("in_proj_b.weight"), [cfg.gdn_value_heads, h]),
                        (a("in_proj_a.weight"), [cfg.gdn_value_heads, h]),
                    ];
                    regions.push((
                        fitq2_exact_view_key(&ba),
                        resident::native_operand_bytes(exact.rows_bf16_bytes(&ba)?),
                    ));
                    for (name, _) in &ba {
                        mounted_records.insert(name.clone());
                    }
                    let conv = a("conv1d.weight");
                    regions.push((
                        conv.clone(),
                        exact.f32_operand_bytes(&conv, &[cfg.gdn_conv_width(), 1, cfg.conv_kernel])?,
                    ));
                    f32_operands.insert(conv.clone());
                    mounted_records.insert(conv);
                    for leaf in ["A_log", "dt_bias"] {
                        let name = a(leaf);
                        regions.push((
                            name.clone(),
                            exact.f32_operand_bytes(&name, &[cfg.gdn_value_heads])?,
                        ));
                        f32_operands.insert(name.clone());
                        mounted_records.insert(name);
                    }
                    let norm = a("norm.weight");
                    regions.push((
                        norm.clone(),
                        resident::native_operand_bytes(exact.bf16_bytes(&norm, &[cfg.gdn_head_dim])?),
                    ));
                    mounted_records.insert(norm);
                }
                Qwen4Attention::Full => {
                    let a = |leaf: &str| format!("{p}.self_attn.{leaf}");
                    for (leaf, dim) in [
                        ("q_norm.weight", cfg.head_dim),
                        ("k_norm.weight", cfg.head_dim),
                        ("indexer.q_layernorm.weight", cfg.index_head_dim),
                        ("indexer.k_layernorm.weight", cfg.index_head_dim),
                    ] {
                        let name = a(leaf);
                        regions.push((
                            name.clone(),
                            resident::native_operand_bytes(exact.bf16_bytes(&name, &[dim])?),
                        ));
                        mounted_records.insert(name);
                    }
                }
            }

            let gate = format!("{p}.mlp.gate.weight");
            regions.push((
                gate.clone(),
                resident::native_operand_bytes(exact.bf16_bytes(&gate, &[cfg.experts, h])?),
            ));
            mounted_records.insert(gate);
            let shared_gate = format!("{p}.mlp.shared_expert_gate.weight");
            regions.push((
                shared_gate.clone(),
                resident::native_operand_bytes(exact.bf16_bytes(&shared_gate, &[1, h])?),
            ));
            mounted_records.insert(shared_gate);

            if cfg.ple_layers.contains(&layer) {
                let e = |leaf: &str| format!("{p}.ple.{leaf}");
                let kv = [
                    (e("key_proj.weight"), [hc, cfg.ple_dim]),
                    (e("value_proj.weight"), [h, cfg.ple_dim]),
                ];
                regions.push((
                    fitq2_exact_view_key(&kv),
                    resident::native_operand_bytes(exact.rows_bf16_bytes(&kv)?),
                ));
                for (name, _) in &kv {
                    mounted_records.insert(name.clone());
                }
                for leaf in ["norm_key.weight", "norm_query.weight", "norm_conv.weight"] {
                    let name = e(leaf);
                    regions.push((
                        name.clone(),
                        resident::native_operand_bytes(exact.bf16_bytes(&name, &[hc])?),
                    ));
                    mounted_records.insert(name);
                }
                let conv = e("conv1d.weight");
                regions.push((
                    conv.clone(),
                    exact.f32_operand_bytes(&conv, &[hc, 1, cfg.ple_conv])?,
                ));
                f32_operands.insert(conv.clone());
                mounted_records.insert(conv);
                if exact.ple_scale_exact(&p)?.is_some() {
                    mounted_records.insert(format!("{p}.ple.ple_embedding.ngram_embedding.weight_scale"));
                }
                regions.push((format!("{p}.ple.scale"), 256));
            }
            layer_regions.push(regions);
        }

        Ok(Self {
            embedding_bytes,
            rank0_regions,
            layer_regions,
            mounted_records,
            f32_operands,
        })
    }

    fn layout_id(rank: usize) -> String {
        format!("qwen4moe:fitq2.exact.rtx{rank}.coordinator")
    }

    /// Verify the committed GPU layout against the same borrowed catalog
    /// regions used at admission, without allocating a second layout map.
    pub fn verify_gpu_layout(&self, owners: &[usize], rank: usize, layout: &WeightArenaLayout) -> Result<()> {
        ensure!(owners.len() == self.layer_regions.len() && layout.id() == Self::layout_id(rank)
            && layout.base_align() == WeightArenaLayout::ALIGNMENT, "wrong FITQ exact layout for rank {rank}");
        let mut end = 0usize;
        let mut count = 0;
        let mut check = |name: &str, bytes: usize| -> Result<()> {
            let region = layout.view(name).with_context(|| format!("missing FITQ exact view {name}"))?;
            let offset = end.checked_next_multiple_of(WeightArenaLayout::ALIGNMENT)
                .context("FITQ exact alignment overflow")?;
            ensure!(region.offset() == offset && region.bytes() == bytes,
                "wrong FITQ exact extent for {name}");
            end = offset.checked_add(bytes).context("FITQ exact extent overflow")?;
            count += 1;
            Ok(())
        };
        if rank == 0 {
            check("embedding.table", self.embedding_bytes)?;
            for (name, bytes) in &self.rank0_regions {
                check(name, *bytes)?;
            }
        }
        for (&owner, regions) in owners.iter().zip(&self.layer_regions) {
            if owner == rank {
                for (name, bytes) in regions {
                    check(name, *bytes)?;
                }
            }
        }
        ensure!(layout.views().len() == count && layout.bytes() == end && layout.view_bytes() == end,
            "unexpected FITQ exact views for rank {rank}");
        Ok(())
    }

    /// Physical PLE records map to the wire. Only an absent optional
    /// scale uses local unit initialization.
    pub fn ple_scale_record(&self, layer: &str) -> Option<String> {
        let key = format!("{layer}.ple.ple_embedding.ngram_embedding.weight_scale");
        self.is_mounted_record(&key).then_some(key)
    }

    pub fn arenas(
        &self,
        owners: &[usize],
        rtx_ranks: usize,
        include_gpu_embedding: bool,
    ) -> Result<(Vec<WeightArenaLayout>, usize)> {
        ensure!(
            rtx_ranks > 0
                && owners.len() == self.layer_regions.len()
                && owners.iter().all(|&o| o < rtx_ranks),
            "Qwen4 FITQ 2.0 exact coordinator arena planning received invalid rank/owner map"
        );
        let mut regions: Vec<Vec<(String, usize)>> = vec![Vec::new(); rtx_ranks];
        let embedding_bytes = if include_gpu_embedding {
            ensure!(
                self.embedding_bytes > 0,
                "Qwen4 FITQ 2.0 exact coordinator spec missing GPU embedding extent"
            );
            regions[0].push(("embedding.table".into(), self.embedding_bytes));
            self.embedding_bytes
        } else {
            0
        };
        regions[0].extend(self.rank0_regions.iter().cloned());
        for (layer, &owner) in owners.iter().enumerate() {
            regions[owner].extend(self.layer_regions[layer].iter().cloned());
        }
        let layouts = regions
            .into_iter()
            .enumerate()
            .map(|(rank, rank_regions)| {
                WeightArenaLayout::new(
                    Self::layout_id(rank),
                    rank_regions,
                )
                .map_err(anyhow::Error::from)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((layouts, embedding_bytes))
    }
}

pub(super) fn collect_fitq2_exact_coordinator_spec(
    view: &CheckpointView,
    cfg: &Qwen4Config,
) -> Result<Qwen4Fitq2ExactCoordinatorSpec> {
    let exact = Fitq2ExactIndex::from_view(view, cfg.layers)?;
    Qwen4Fitq2ExactCoordinatorSpec::from_index(&exact, cfg, true)
}

/// Plan the preplanned exact-coordinator [`WeightArenaLayout`] for each RTX rank
/// (`0..rtx_ranks`), holding all engine-consumed exact coordinator operands
/// (`embed_tokens` on rank 0 when `include_gpu_embedding`, final `hyper_connection_mixer`
/// on rank 0, per-layer hyper-connection sites, GDN `w_ba` / F32-widened `conv_w` / `a_log`
/// / `dt_bias` / `norm_w`, Full attention norms, router `gate`, `shared.w_gate`, and
/// optional PLE exact operands) while keeping host-mapped PLE n-gram table shards,
/// unmounted vision tensors, and CPU `NgramHasher` tables off GPU VRAM.
///
/// Single source of truth shared by `Qwen4Fitq2MemoryTable::build`,
/// `solve_fitq2_memory_layout_with_draft`, `Qwen4Fitq2StagingPlan::verify_memory_table_parity`,
/// and `Qwen4Fitq2CoreArenas::allocate`.
pub fn plan_fitq2_exact_coordinator_arenas(
    view: &CheckpointView,
    cfg: &Qwen4Config,
    owners: &[usize],
    rtx_ranks: usize,
    include_gpu_embedding: bool,
) -> Result<(Vec<WeightArenaLayout>, usize)> {
    ensure!(
        rtx_ranks > 0 && owners.len() == cfg.layers && owners.iter().all(|&o| o < rtx_ranks),
        "Qwen4 FITQ 2.0 exact coordinator arena planning received invalid rank/owner map"
    );
    let exact = Fitq2ExactIndex::from_view(view, cfg.layers)?;
    let spec = Qwen4Fitq2ExactCoordinatorSpec::from_index(&exact, cfg, include_gpu_embedding)?;
    spec.arenas(owners, rtx_ranks, include_gpu_embedding)
}

/// Re-derive the per-rank exact-coordinator [`WeightArenaLayout`]s directly from `#1061`
/// [`ExactTensorStaging`] descriptors to prove exact byte/offset parity with
/// [`Qwen4Fitq2MemoryTable`].
pub fn plan_fitq2_exact_coordinator_arenas_from_staging(
    rtx_exact: &[Vec<ExactTensorStaging>],
    cfg: &Qwen4Config,
    owners: &[usize],
    include_gpu_embedding: bool,
) -> Result<(Vec<WeightArenaLayout>, usize)> {
    let rtx_ranks = rtx_exact.len();
    ensure!(
        rtx_ranks > 0 && owners.len() == cfg.layers && owners.iter().all(|&o| o < rtx_ranks),
        "Qwen4 FITQ 2.0 exact staging arena planning received invalid rank/owner map"
    );
    let exact = Fitq2ExactIndex::from_staging(rtx_exact)?;
    let spec = Qwen4Fitq2ExactCoordinatorSpec::from_index(&exact, cfg, include_gpu_embedding)?;
    spec.arenas(owners, rtx_ranks, include_gpu_embedding)
}

/// Complete `#1061`-backed native FITQ 2.0 staging plan for Qwen4 MoE across `1/2` RTX
/// coordinator ranks and `0/1/2/4/8` Spark ranks.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Fitq2StagingPlan {
    /// Model geometry from which this staging plan was constructed.
    pub geometry: Qwen4Config,
    /// Cluster topology (`rtx_ranks`, `spark_ranks`, `onboard_layers`, `total_layers`, etc.).
    pub topology: Qwen4Fitq2Topology,
    /// Optional 2-RTX contiguous layer split cut (`None` = default midpoint split).
    pub split_cut: Option<usize>,
    /// Declared manifest identity string (`catalog.weights_sha256`).
    pub weights_sha256: String,
    /// The routed programs the backbone binds (`catalog.routed`).
    pub routed: Fitq2RoutedPrograms,
    /// Active dense keep-list core code markers (`catalog.core_codes_present`).
    pub core_codes_present: BTreeSet<usize>,
    /// Resolved FITQ 2.0 prefill policy used to build this staging plan.
    pub resolved_prefill: ResolvedFitq2Prefill,
    /// GPU-mounted non-quantized (`Kind::Exact`) checkpoint tensors owned by each RTX rank
    /// (matching `Qwen4Fitq2ExactCoordinatorSpec`; excludes host-mapped PLE shards, unmounted
    /// `model.visual.*`, and CPU hasher tables).
    pub rtx_exact: Vec<Vec<ExactTensorStaging>>,
    /// Off-GPU `Kind::Exact` checkpoint records (host-mapped PLE n-gram table shards, unmounted
    /// vision weights, CPU `NgramHasher` tables) kept strictly out of RTX GPU `resident_accounting`.
    pub off_gpu_exact: Vec<ExactTensorStaging>,
    /// Total raw byte extent of `off_gpu_exact` records (never charged to RTX GPU VRAM).
    pub off_gpu_exact_bytes: u64,
    /// Validated host-mapped PLE table byte extent (reported separately from GPU VRAM, matching
    /// host admission's `MappedPlacement`).
    pub host_mapped_ple_bytes: u64,
    /// Dense keep-list projections (`fq6` / `plain8`, `CoreSplit::Whole`) owned by each RTX rank.
    pub rtx_dense: Vec<Vec<DenseProjectionStaging>>,
    /// Onboarded routed MoE layers (`0..onboard_layers`) staged on each RTX rank.
    pub rtx_routed: Vec<Vec<(usize, RoutedLayerStaging)>>,
    /// Remote routed MoE layers (`onboard_layers..total_layers`) staged on each Spark rank
    /// (supports pure TP `1/2/4` AND EP2 x TP4 `8` Sparks).
    pub spark_routed: Vec<Vec<(usize, RoutedLayerStaging)>>,
    /// Cluster-wide `#1061` exact resident accounting (`other_bytes == 0`).
    pub accounting: ResidentAccounting,
    /// Per-RTX-rank `#1061` exact resident accounting (`other_bytes == 0`).
    pub rtx_accounting: Vec<ResidentAccounting>,
    /// Per-Spark-rank `#1061` exact resident accounting (`other_bytes == 0`).
    pub spark_accounting: Vec<ResidentAccounting>,
    /// Routed expert tile storage order (`InputMajor` default, or `N64Major`).
    pub tile_order: ExpertTileOrder,
}

enum Fc1Source<'a> {
    Split {
        gate: (&'a str, &'a Record),
        up: (&'a str, &'a Record),
    },
    Fused((&'a str, &'a Record)),
}

struct ExpertRaw<'a> {
    gate: Option<(&'a str, &'a Record)>,
    up: Option<(&'a str, &'a Record)>,
    fused: Option<(&'a str, &'a Record)>,
    down: Option<(&'a str, &'a Record)>,
}

struct LayerRoutedRecords<'a> {
    prefix: String,
    experts: BTreeMap<usize, ExpertRaw<'a>>,
}

fn index_routed_records<'a>(
    manifest: &'a Manifest,
    num_layers: usize,
) -> Result<BTreeMap<usize, LayerRoutedRecords<'a>>> {
    let mut by_layer = BTreeMap::<usize, LayerRoutedRecords<'a>>::new();
    for (name, r) in &manifest.records {
        let Kind::Linear { .. } = &r.kind else {
            continue;
        };
        if mtp(name, num_layers) || !routed(name) {
            continue;
        }
        let Some((layer_prefix, tail)) = name.split_once(".experts.") else {
            bail!("{name}: routed FITQ 2.0 record missing .experts. separator");
        };
        let layer_token = layer_prefix
            .strip_prefix("model.language_model.layers.")
            .or_else(|| layer_prefix.strip_prefix("model.layers."))
            .and_then(|rest| rest.strip_suffix(".mlp"))
            .with_context(|| format!("{name}: unexpected Qwen4 MoE routed layer prefix {layer_prefix}"))?;
        let layer: usize = layer_token
            .parse()
            .with_context(|| format!("{name}: invalid layer index {layer_token:?}"))?;
        ensure!(
            layer < num_layers,
            "{name}: routed layer {layer} >= num_layers {num_layers}"
        );
        let (exp_str, proj_raw) = tail
            .split_once('.')
            .with_context(|| format!("{name}: missing expert projection suffix"))?;
        let expert: usize = exp_str
            .parse()
            .with_context(|| format!("{name}: invalid expert index {exp_str:?}"))?;
        let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
        ensure!(
            r.parts.contains_key("streams"),
            "{name}: routed FITQ 2.0 requires packed streams"
        );
        let entry = by_layer.entry(layer).or_insert_with(|| LayerRoutedRecords {
            prefix: layer_prefix.to_owned(),
            experts: BTreeMap::new(),
        });
        ensure!(
            entry.prefix == layer_prefix,
            "layer {layer}: mixed routed prefixes ({} vs {layer_prefix})",
            entry.prefix
        );
        let exp = entry.experts.entry(expert).or_insert(ExpertRaw {
            gate: None,
            up: None,
            fused: None,
            down: None,
        });
        match proj {
            "gate_proj" | "gate" | "w1" => {
                ensure!(exp.gate.replace((name.as_str(), r)).is_none(), "{name}: duplicate gate");
            }
            "up_proj" | "up" | "w3" => {
                ensure!(exp.up.replace((name.as_str(), r)).is_none(), "{name}: duplicate up");
            }
            "gate_up_proj" | "gate_up" => {
                ensure!(
                    exp.fused.replace((name.as_str(), r)).is_none(),
                    "{name}: duplicate gate_up"
                );
            }
            "down_proj" | "down" | "w2" => {
                ensure!(exp.down.replace((name.as_str(), r)).is_none(), "{name}: duplicate down");
            }
            _ => bail!("{name}: unknown routed projection {proj:?}"),
        }
    }
    Ok(by_layer)
}

fn add_u64(total: &mut u64, n: u64) -> Result<()> {
    *total = total
        .checked_add(n)
        .context("FITQ 2.0 routed staging byte overflow")?;
    Ok(())
}

/// Build the `#1061`-compatible [`RoutedLayerStaging`] descriptor for one Qwen4 MoE layer on
/// `part` (supporting both pure-TP `1/2` RTX / `1/2/4` Sparks AND EP2 x TP4 `8` Sparks, plus
/// mixed-pair checkpoints where an individual layer uses a single-code subset of the catalog's
/// pair). Slot checkpoints stage each layer's own codes through the shared slot-ABI planner.
pub fn plan_qwen4_routed_layer_staging(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    layer: usize,
    part: &Qwen4Fitq2RankPartition,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    if a8 {
        manifest.a8.require_a8()?;
    }
    let index = index_routed_records(manifest, catalog.geometry.layers)?;
    let layer_rec = index
        .get(&layer)
        .with_context(|| format!("missing FITQ 2.0 routed records for layer {layer}"))?;
    if catalog.routed.abi() == Fitq2RoutedAbi::Slots {
        return plan_slot_layer_staging(view, catalog, layer_rec, part, spark, a8, tile_order);
    }
    // When this partition owns a canonical contiguous EP group (`ep_rank * expert_count ..
    // (ep_rank + 1) * expert_count`, covering both pure-TP `ep_world == 1` and EP2 x TP4
    // `ep_world == 2`), delegate directly to `#1061` / `#1081`'s shared
    // `plan_routed_layer_staging_ep`, which stages the same checkpoint-wide pair as the catalog.
    if part.ep_world > 0
        && part.ep_rank < part.ep_world
        && part.expert_count.checked_mul(part.ep_world) == Some(catalog.geometry.experts)
        && part.expert_start == part.ep_rank * part.expert_count
    {
        return plan_routed_layer_staging_ep(
            view,
            &layer_rec.prefix,
            part.tp_world,
            part.tp_rank,
            part.ep_world,
            part.ep_rank,
            spark,
            a8,
            tile_order,
        );
    }
    build_routed_layer_staging_from_indexed(
        manifest, catalog, layer_rec, part, spark, a8, tile_order,
    )
}

/// One slot-ABI layer on `part` (#1053 (a4), DESIGN-1053 1.4(i)): the shared planner stages the
/// codes of the partition's own experts over one expert stride, as Spark workers and RTX ranks
/// bind them.
fn plan_slot_layer_staging(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    layer_rec: &LayerRoutedRecords<'_>,
    part: &Qwen4Fitq2RankPartition,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    ensure!(
        part.ep_world > 0
            && part.ep_rank < part.ep_world
            && part.expert_count.checked_mul(part.ep_world) == Some(catalog.geometry.experts)
            && part.expert_start == part.ep_rank * part.expert_count,
        "{}: FITQ 2.0 slot layers stage contiguous EP groups only, got partition {part:?}",
        layer_rec.prefix
    );
    let plan = plan_routed_layer_staging_abi(
        view,
        &layer_rec.prefix,
        part.tp_world,
        part.tp_rank,
        part.ep_world,
        part.ep_rank,
        spark,
        a8,
        tile_order,
        Fitq2RoutedAbi::Slots,
    )?;
    let tiers = plan.tiers.iter().map(|tier| tier.marker as usize).collect::<Vec<_>>();
    ensure!(
        tiers.iter().all(|code| catalog.routed.bits().contains(code)),
        "{}: FITQ 2.0 slot tiers {tiers:?} leave the package's class menu {:?}",
        layer_rec.prefix,
        catalog.routed.bits()
    );
    Ok(plan)
}

/// Stage one Qwen4 layer on `part` for the catalog's routed programs.
#[allow(clippy::too_many_arguments)]
fn stage_routed_layer(
    view: &CheckpointView,
    manifest: &Manifest,
    catalog: &Qwen4Fitq2Catalog,
    layer_rec: &LayerRoutedRecords<'_>,
    part: &Qwen4Fitq2RankPartition,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    match catalog.routed {
        Fitq2RoutedPrograms::Slots(_) => plan_slot_layer_staging(view, catalog, layer_rec, part, spark, a8, tile_order),
        Fitq2RoutedPrograms::Paired(_) => {
            build_routed_layer_staging_from_indexed(manifest, catalog, layer_rec, part, spark, a8, tile_order)
        }
    }
}

fn build_routed_layer_staging_from_indexed(
    manifest: &Manifest,
    catalog: &Qwen4Fitq2Catalog,
    layer_rec: &LayerRoutedRecords<'_>,
    part: &Qwen4Fitq2RankPartition,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    if a8 {
        manifest.a8.require_a8()?;
    }
    let layer_prefix = &layer_rec.prefix;
    let experts = part.expert_count;
    let expert_end = part
        .expert_start
        .checked_add(experts)
        .context("EP expert range overflow")?;
    ensure!(
        experts > 0 && experts <= 1024 && expert_end <= catalog.geometry.experts,
        "{layer_prefix}: invalid partition expert range {}..{} (total {})",
        part.expert_start,
        expert_end,
        catalog.geometry.experts
    );

    let hidden = catalog.geometry.hidden;
    let global_intermediate = catalog.geometry.moe_intermediate;
    let local_intermediate = part.width;
    let intermediate_start = part.intermediate_start;
    ensure!(
        global_intermediate == local_intermediate * part.tp_world
            && intermediate_start == part.tp_rank * local_intermediate,
        "{layer_prefix}: inconsistent TP partition {part:?}"
    );
    check_slice(local_intermediate, hidden)?;
    check_slice(hidden, local_intermediate)?;

    let tiers_markers: [usize; 2] = catalog
        .routed
        .pair()
        .with_context(|| format!("{layer_prefix}: the paired staging builder needs a paired checkpoint"))?;
    let mut parsed_experts = Vec::with_capacity(experts);
    for (local_expert, global_expert) in (part.expert_start..expert_end).enumerate() {
        let raw = layer_rec.experts.get(&global_expert).with_context(|| {
            format!("{layer_prefix}.experts.{global_expert}: missing routed expert")
        })?;
        let down = raw.down.with_context(|| {
            format!("{layer_prefix}.experts.{global_expert}: missing down projection")
        })?;
        let fc1 = match (raw.fused, raw.gate, raw.up) {
            (Some(fused), None, None) => Fc1Source::Fused(fused),
            (None, Some(gate), Some(up)) => Fc1Source::Split { gate, up },
            _ => bail!(
                "{layer_prefix}.experts.{global_expert}: Qwen4 MoE requires gated split gate/up or fused gate_up"
            ),
        };
        ensure!(
            down.1.shape == [hidden, global_intermediate],
            "{}: expected down shape [{hidden}, {global_intermediate}], got {:?}",
            down.0,
            down.1.shape
        );
        match &fc1 {
            Fc1Source::Fused((name, r)) => {
                ensure!(
                    r.shape == [global_intermediate * 2, hidden],
                    "{name}: expected fused shape [{}, {hidden}], got {:?}",
                    global_intermediate * 2,
                    r.shape
                );
            }
            Fc1Source::Split { gate, up } => {
                ensure!(
                    gate.1.shape == [global_intermediate, hidden]
                        && up.1.shape == [global_intermediate, hidden],
                    "{}: expected FC1 shape [{global_intermediate}, {hidden}]",
                    gate.0
                );
                let Kind::Linear {
                    marker: gm,
                    sign_in: gs,
                } = &gate.1.kind
                else {
                    unreachable!()
                };
                let Kind::Linear {
                    marker: um,
                    sign_in: us,
                } = &up.1.kind
                else {
                    unreachable!()
                };
                ensure!(
                    gm == um && gs == us,
                    "{}: gate and up require matching codes and input signs",
                    up.0
                );
            }
        }
        parsed_experts.push((local_expert, fc1, down));
    }

    let gated = true;
    let kinds_len = 3usize;
    let stride = experts * tiers_markers.len();
    let descriptor_bits = if experts <= 512 { 9 } else { 10 };
    let mut descriptor_map = vec![-1i32; 3 * stride];
    let mut counts = [[0usize; 3]; 2];
    let mut locals = vec![[0usize; 3]; experts];
    let mut expert_fc1_tiers = vec![0u8; experts];
    let mut expert_fc2_tiers = vec![0u8; experts];

    let marker_of = |r: &Record| -> u32 {
        match r.kind {
            Kind::Linear { marker, .. } => marker,
            _ => unreachable!(),
        }
    };
    let tier_of = |marker: u32| -> Result<usize> {
        tiers_markers
            .iter()
            .position(|&t| t == marker as usize)
            .with_context(|| {
                format!("{layer_prefix}: code marker {marker} absent from pair {tiers_markers:?}")
            })
    };

    for (local_expert, fc1, down) in &parsed_experts {
        let fc1_marker = match fc1 {
            Fc1Source::Fused((_, r)) => marker_of(r),
            Fc1Source::Split { up: (_, r), .. } => marker_of(r),
        };
        let fc2_marker = marker_of(down.1);
        let fc1_tier = tier_of(fc1_marker)?;
        let fc2_tier = tier_of(fc2_marker)?;
        expert_fc1_tiers[*local_expert] = fc1_tier as u8;
        expert_fc2_tiers[*local_expert] = fc2_tier as u8;

        for (kind, tier) in [
            (RoutedProjectionKind::Gate, fc1_tier),
            (RoutedProjectionKind::Up, fc1_tier),
            (RoutedProjectionKind::Down, fc2_tier),
        ] {
            let slot = kind.slot();
            let local = counts[tier][slot];
            ensure!(
                local < (1 << descriptor_bits),
                "{layer_prefix}: expert descriptor slot overflow"
            );
            locals[*local_expert][slot] = local;
            descriptor_map[slot * stride + *local_expert] =
                ((tier << descriptor_bits) | local) as i32;
            counts[tier][slot] += 1;
        }
    }

    for &marker_bits in &tiers_markers {
        let tbytes = fitq2_marker_tile_bytes(marker_bits as u32)
            .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {marker_bits}"))?;
        if tile_order == ExpertTileOrder::N64Major {
            check_n64_major_geometry(local_intermediate, hidden, tbytes)?;
            check_n64_major_geometry(hidden, local_intermediate, tbytes)?;
        }
    }

    let mut tiers = Vec::with_capacity(2);
    let mut arena_regions = Vec::<(String, usize)>::with_capacity(16);
    let mut srow_header_bytes = 0u64;
    let mut empty_tier_guard_bytes = 0u64;

    for (tier_idx, &marker_bits) in tiers_markers.iter().enumerate() {
        let tbytes = fitq2_marker_tile_bytes(marker_bits as u32)
            .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {marker_bits}"))?;
        let one = (hidden / 16) * (local_intermediate / 16) * tbytes;
        let gate_count = counts[tier_idx][0];
        let up_count = counts[tier_idx][1];
        let down_count = counts[tier_idx][2];
        let w13_logical = (gate_count + up_count) * one;
        let w2_logical = down_count * one;
        let w13_arena = w13_logical.max(16);
        let w2_arena = w2_logical.max(16);
        if w13_logical == 0 {
            add_u64(&mut empty_tier_guard_bytes, 16)?;
        }
        if w2_logical == 0 {
            add_u64(&mut empty_tier_guard_bytes, 16)?;
        }
        arena_regions.push((format!("tier{tier_idx}_w13"), w13_arena));
        arena_regions.push((format!("tier{tier_idx}_w2"), w2_arena));

        let header = fitq_srow_header_bytes(marker_bits);
        let fixed_factor = if header > 0 {
            Some(fitq_fixed_factor(marker_bits).with_context(|| {
                format!("{layer_prefix}: FITQ tier {marker_bits} lacks canonical unit factor")
            })?)
        } else {
            None
        };
        let w13_rows_bytes = (gate_count + up_count) * local_intermediate * 4;
        let w2_rows_bytes = down_count * hidden * 4;
        let srow_arena = |rows_bytes: usize,
                          guard_acc: &mut u64,
                          hdr_acc: &mut u64|
         -> Result<(usize, usize)> {
            add_u64(hdr_acc, header as u64)?;
            let logical = header + rows_bytes;
            let arena = if rows_bytes == 0 {
                add_u64(guard_acc, 16)?;
                header + 16
            } else {
                logical
            };
            Ok((logical, arena))
        };
        let (w13_srow_logical, w13_srow_arena) =
            srow_arena(w13_rows_bytes, &mut empty_tier_guard_bytes, &mut srow_header_bytes)?;
        let (w2_srow_logical, w2_srow_arena) =
            srow_arena(w2_rows_bytes, &mut empty_tier_guard_bytes, &mut srow_header_bytes)?;

        tiers.push(RoutedTierStaging {
            tier_index: tier_idx,
            marker: marker_bits as u32,
            tile_bytes: tbytes,
            word_transform: RoutedWordTransform::from_marker(marker_bits as u32)?,
            tile_order,
            srow_header_bytes: header,
            srow_fixed_factor_bits: fixed_factor,
            gate_count,
            up_count,
            down_count,
            w13_logical_bytes: w13_logical,
            w13_arena_bytes: w13_arena,
            w2_logical_bytes: w2_logical,
            w2_arena_bytes: w2_arena,
            w13_srow_logical_bytes: w13_srow_logical,
            w13_srow_arena_bytes: w13_srow_arena,
            w2_srow_logical_bytes: w2_srow_logical,
            w2_srow_arena_bytes: w2_srow_arena,
        });
    }

    let gate_suh_bytes = stride * hidden * 2;
    let up_suh_bytes = stride * hidden * 2;
    let down_svh_bytes = stride * hidden * 2;
    let inter_rot_bytes = stride * local_intermediate * kinds_len * 2;
    arena_regions.push(("gate_suh".into(), gate_suh_bytes));
    arena_regions.push(("up_suh".into(), up_suh_bytes));
    arena_regions.push(("down_svh".into(), down_svh_bytes));
    arena_regions.push(("intermediate_rotations".into(), inter_rot_bytes));

    let global_to_combined: Vec<i32> = (0..experts as i32).collect();
    let dummy_scales = vec![0i32];
    let unit_scales = vec![0x3f80_0000u32 as i32; experts];
    let descriptor_map_bytes = descriptor_map.len() * 4;
    let g2c_bytes = global_to_combined.len() * 4;
    let dummy_bytes = dummy_scales.len() * 4;
    let unit_bytes = unit_scales.len() * 4;
    arena_regions.push(("descriptor_map".into(), descriptor_map_bytes));
    arena_regions.push(("global_to_combined".into(), g2c_bytes));
    arena_regions.push(("dummy_scales".into(), dummy_bytes));
    arena_regions.push(("unit_scales".into(), unit_bytes));
    let descriptor_bytes = (descriptor_map_bytes + g2c_bytes + dummy_bytes + unit_bytes) as u64;

    for tier in &tiers {
        arena_regions.push((
            format!("tier{}_w13_srow", tier.tier_index),
            tier.w13_srow_arena_bytes,
        ));
        arena_regions.push((
            format!("tier{}_w2_srow", tier.tier_index),
            tier.w2_srow_arena_bytes,
        ));
    }

    let mut projections = Vec::with_capacity(experts * kinds_len);
    let mut matrix_bytes = MatrixBytes::default();

    let mut push_proj = |local_expert: usize,
                         kind: RoutedProjectionKind,
                         slot_idx: usize,
                         record_name: &str,
                         record: &Record,
                         n_offset: usize,
                         k_offset: usize,
                         local_n: usize,
                         local_k: usize|
     -> Result<()> {
        let Kind::Linear { marker, sign_in } = &record.kind else {
            unreachable!()
        };
        let tier_index = tier_of(*marker)?;
        let tier = &tiers[tier_index];
        let proj_slot = kind.slot();
        let tier_slot = locals[local_expert][proj_slot]
            + if kind == RoutedProjectionKind::Up {
                counts[tier_index][0]
            } else {
                0
            };
        let tiles_bytes = (local_k / 16) * (local_n / 16) * tier.tile_bytes;
        let row_scales_bytes = local_n * 4;
        let input_signs_bytes = local_k * 2;
        let output_signs_bytes = local_n * 2;

        let sign_record = manifest
            .records
            .get(sign_in)
            .with_context(|| format!("{record_name}: missing sign_in {sign_in}"))?;

        let (tiles_buffer, srow_buffer) = if kind.is_down() {
            (
                format!("tier{tier_index}_w2"),
                format!("tier{tier_index}_w2_srow"),
            )
        } else {
            (
                format!("tier{tier_index}_w13"),
                format!("tier{tier_index}_w13_srow"),
            )
        };
        let tiles_offset = tier_slot * tiles_bytes;
        let srow_offset = tier.srow_header_bytes + tier_slot * row_scales_bytes;

        let make_rot_dests = |is_hidden: bool, buf_name: &str, bytes: usize| -> Vec<(String, usize)> {
            (0..tiers_markers.len())
                .map(|copy| {
                    let global = copy * experts + local_expert;
                    let off = if is_hidden {
                        global * bytes
                    } else {
                        (global * kinds_len + slot_idx) * bytes
                    };
                    (buf_name.to_owned(), off)
                })
                .collect()
        };

        let (in_signs_destinations, out_signs_destinations) = match kind {
            RoutedProjectionKind::Gate => (
                make_rot_dests(true, "gate_suh", input_signs_bytes),
                make_rot_dests(false, "intermediate_rotations", output_signs_bytes),
            ),
            RoutedProjectionKind::Up => (
                make_rot_dests(true, "up_suh", input_signs_bytes),
                make_rot_dests(false, "intermediate_rotations", output_signs_bytes),
            ),
            RoutedProjectionKind::Down => (
                make_rot_dests(false, "intermediate_rotations", input_signs_bytes),
                make_rot_dests(true, "down_svh", output_signs_bytes),
            ),
        };

        add_u64(&mut matrix_bytes.tiles, tiles_bytes as u64)?;
        add_u64(&mut matrix_bytes.row_scales, row_scales_bytes as u64)?;
        add_u64(&mut matrix_bytes.input_signs, input_signs_bytes as u64)?;
        add_u64(&mut matrix_bytes.output_signs, output_signs_bytes as u64)?;

        projections.push(RoutedProjectionSource {
            record_name: record_name.to_owned(),
            expert: local_expert,
            kind,
            tier_index,
            tier_slot,
            marker: *marker,
            word_transform: tier.word_transform,
            tile_order,
            tile_bytes: tier.tile_bytes,
            global_shape: [record.shape[0], record.shape[1]],
            local_shape: [local_n, local_k],
            k_tile_range: k_offset / 16..(k_offset + local_k) / 16,
            n_tile_range: n_offset / 16..(n_offset + local_n) / 16,
            s_row_range: n_offset..n_offset + local_n,
            in_sign_range: k_offset..k_offset + local_k,
            out_sign_range: n_offset..n_offset + local_n,
            sign_in_record: sign_in.clone(),
            weights_part: PhysicalPart::from_record(record, "streams")?,
            s_row_part: PhysicalPart::from_record(record, "s_row")?,
            out_signs_part: PhysicalPart::from_record(record, "out_signs")?,
            in_signs_part: PhysicalPart::from_record(sign_record, "bits")?,
            tiles_bytes,
            row_scales_bytes,
            input_signs_bytes,
            output_signs_bytes,
            tiles_buffer,
            tiles_offset,
            srow_buffer,
            srow_offset,
            in_signs_destinations,
            out_signs_destinations,
        });
        Ok(())
    };

    for (local_expert, fc1, down) in parsed_experts {
        match fc1 {
            Fc1Source::Fused((name, r)) => {
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Gate,
                    0,
                    name,
                    r,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Up,
                    1,
                    name,
                    r,
                    global_intermediate + intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
            Fc1Source::Split { gate, up } => {
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Gate,
                    0,
                    gate.0,
                    gate.1,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Up,
                    1,
                    up.0,
                    up.1,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
        }
    }

    let transient_expert_staging_bytes = routed_projections_peak_transient_bytes(&projections)?;
    let total_rotation_arena_bytes =
        (gate_suh_bytes + up_suh_bytes + down_svh_bytes + inter_rot_bytes) as u64;
    let unique_rotation_bytes = matrix_bytes
        .input_signs
        .checked_add(matrix_bytes.output_signs)
        .context("FITQ 2.0 unique rotation overflow")?;
    let replicated_rotation_bytes = total_rotation_arena_bytes
        .checked_sub(unique_rotation_bytes)
        .context("FITQ 2.0 replicated rotation underflow")?;

    let arena = WeightArenaLayout::new(format!("fitq2/{layer_prefix}"), arena_regions.clone())?;
    let arena_bytes = arena.bytes() as u64;
    let arena_alignment_bytes = arena.padding_bytes() as u64;

    let plan = RoutedLayerStaging {
        layer_prefix: layer_prefix.clone(),
        spark,
        abi: Fitq2RoutedAbi::Paired,
        world: part.tp_world,
        rank: part.tp_rank,
        experts,
        hidden,
        global_intermediate,
        local_intermediate,
        intermediate_start,
        gated,
        tile_order,
        tiers,
        descriptor_map,
        global_to_combined,
        dummy_scales,
        unit_scales,
        expert_fc1_tiers,
        expert_fc2_tiers,
        projections,
        arena_regions,
        matrix_bytes,
        replicated_rotation_bytes,
        cold_rotation_bytes: 0,
        srow_header_bytes,
        empty_tier_guard_bytes,
        descriptor_bytes,
        arena_alignment_bytes,
        arena_bytes,
        transient_expert_staging_bytes,
        resident_experts: None,
    };
    plan.verify_accounting()?;
    Ok(plan)
}

impl Qwen4Fitq2StagingPlan {
    /// Whole-layer keep-list placement shared by mounted staging and push admission.
    pub fn dense_by_owner(
        view: &CheckpointView,
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        split_cut: Option<usize>,
    ) -> Result<(Vec<DenseProjectionStaging>, Vec<Vec<DenseProjectionStaging>>)> {
        ensure!(FITQ2_RTX_WORLDS.contains(&topology.rtx_ranks)
            && topology.total_layers == catalog.geometry.layers, "invalid FITQ dense topology");
        let owners = topology.layer_owners(split_cut)?;
        let expected_dense = keep_list_expected(&catalog.geometry);
        let all_dense =
            plan_dense_staging(view, &expected_dense, super::FITQ2_DENSE_WIDTHS, 0, 1, |_| Some(CoreSplit::Whole))?;
        ensure!(
            all_dense.len() == catalog.core_projections.len(),
            "FITQ 2.0 dense staging projection count ({}) differs from catalog ({})",
            all_dense.len(),
            catalog.core_projections.len()
        );
        let mut rtx_dense: Vec<Vec<DenseProjectionStaging>> = vec![Vec::new(); topology.rtx_ranks];
        for proj in &all_dense {
            let owner = match stem_layer(&proj.stem) {
                Some(layer) => owners[layer],
                None => {
                    ensure!(proj.stem == "lm_head", "unexpected non-layer dense stem {}", proj.stem);
                    0
                }
            };
            rtx_dense[owner].push(proj.clone());
        }
        Ok((all_dense, rtx_dense))
    }

    /// Build the complete `#1061` staging plan (exact, dense, routed, and `ResidentAccounting`)
    /// for `catalog` and `topology`.
    pub fn build(
        view: &CheckpointView,
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        split_cut: Option<usize>,
        resolved_prefill: ResolvedFitq2Prefill,
        tile_order: ExpertTileOrder,
    ) -> Result<Self> {
        ensure!(
            topology.total_layers == catalog.geometry.layers,
            "topology layers ({}) != catalog layers ({})",
            topology.total_layers,
            catalog.geometry.layers
        );
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        let owners = topology.layer_owners(split_cut)?;

        // 1. Split exact (`Kind::Exact`) tensors via `#1061` `plan_exact_staging` into
        //    GPU-mounted coordinator records (`Qwen4Fitq2ExactCoordinatorSpec`) partitioned by
        //    owning RTX rank vs off-GPU records (host-mapped PLE shards, unmounted vision, CPU
        //    hasher tables), so GPU `resident_accounting` never charges off-GPU exact bytes to RTX.
        let exact_spec = catalog.exact_coordinator_spec();
        let (exact_arenas, _) = exact_spec.arenas(&owners, topology.rtx_ranks, true)?;
        let all_exact = plan_exact_staging(view)?;
        let mut rtx_exact: Vec<Vec<ExactTensorStaging>> = vec![Vec::new(); topology.rtx_ranks];
        let mut mounted_exact: Vec<ExactTensorStaging> = Vec::new();
        let mut off_gpu_exact: Vec<ExactTensorStaging> = Vec::new();
        let mut off_gpu_exact_bytes = 0u64;
        for tensor in all_exact {
            if exact_spec.is_mounted_record(&tensor.record_name) {
                let owner = resolve_exact_tensor_layer(
                    &tensor.record_name,
                    tensor.layer,
                    catalog.geometry.layers,
                )?
                .map_or(0, |layer| owners[layer]);
                rtx_exact[owner].push(tensor.clone());
                mounted_exact.push(tensor);
            } else {
                off_gpu_exact_bytes = off_gpu_exact_bytes
                    .checked_add(tensor.part.byte_length)
                    .context("FITQ 2.0 off-GPU exact byte sum overflow")?;
                off_gpu_exact.push(tensor);
            }
        }

        // 2. Dense keep-list projections via `#1061` `plan_dense_staging` (`CoreSplit::Whole`),
        //    partitioned by owning RTX rank.
        let (all_dense, rtx_dense) = Self::dense_by_owner(view, catalog, topology, split_cut)?;

        // 3. Index routed records once and build per-rank `#1061` `RoutedLayerStaging` descriptors.
        let routed_index = index_routed_records(manifest, catalog.geometry.layers)?;
        // INT8 decode needs the same activation blocks as INT8 prefill.
        let rtx_a8 = topology.routed_programs(catalog.routed, resolved_prefill.rtx_routed).staging_policy() == Policy::Int8;
        let spark_a8 = resolved_prefill.spark_routed
            .is_some_and(|prefill| topology.spark_programs(prefill).staging_policy() == Policy::Int8);

        let mut rtx_routed: Vec<Vec<(usize, RoutedLayerStaging)>> =
            vec![Vec::new(); topology.rtx_ranks];
        for rank in 0..topology.rtx_ranks {
            let part = topology.rtx_partition(&catalog.geometry, rank)?;
            for layer in 0..topology.onboard_layers {
                let layer_rec = routed_index
                    .get(&layer)
                    .with_context(|| format!("missing FITQ 2.0 routed layer {layer}"))?;
                let staged = stage_routed_layer(
                    view,
                    manifest,
                    catalog,
                    layer_rec,
                    &part,
                    false,
                    rtx_a8,
                    tile_order,
                )?;
                rtx_routed[rank].push((layer, staged));
            }
        }

        let mut spark_routed: Vec<Vec<(usize, RoutedLayerStaging)>> =
            vec![Vec::new(); topology.spark_ranks];
        if topology.has_spark_layers() {
            for rank in 0..topology.spark_ranks {
                let part = topology.spark_partition(&catalog.geometry, rank)?;
                for layer in topology.onboard_layers..topology.total_layers {
                    let layer_rec = routed_index
                        .get(&layer)
                        .with_context(|| format!("missing FITQ 2.0 routed layer {layer}"))?;
                    let staged = stage_routed_layer(
                        view,
                        manifest,
                        catalog,
                        layer_rec,
                        &part,
                        true,
                        spark_a8,
                        tile_order,
                    )?;
                    spark_routed[rank].push((layer, staged));
                }
            }
        }

        // 4. Exact `#1061` GPU-resident accounting (`other_bytes == 0`) per rank and cluster-wide,
        //    charging ONLY the GPU-resident exact coordinator arenas (`exact_arenas[rank].bytes()`,
        //    e.g. `1,799,231,232 B` on 1-RTX) and never off-GPU PLE/vision exact records.
        let mut rtx_accounting = Vec::with_capacity(topology.rtx_ranks);
        let mut total_gpu_exact_bytes = 0u64;
        for rank in 0..topology.rtx_ranks {
            let routed_refs: Vec<&RoutedLayerStaging> =
                rtx_routed[rank].iter().map(|(_, l)| l).collect();
            let mut acc = resident_accounting(&rtx_exact[rank], &rtx_dense[rank], &routed_refs)?;
            let arena_bytes = exact_arenas[rank].bytes() as u64;
            acc.set_resident_exact_bytes(arena_bytes)?;
            total_gpu_exact_bytes = total_gpu_exact_bytes
                .checked_add(arena_bytes)
                .context("FITQ 2.0 GPU exact arena sum overflow")?;
            rtx_accounting.push(acc);
        }
        let mut spark_accounting = Vec::with_capacity(topology.spark_ranks);
        for rank in 0..topology.spark_ranks {
            let routed_refs: Vec<&RoutedLayerStaging> =
                spark_routed[rank].iter().map(|(_, l)| l).collect();
            spark_accounting.push(resident_accounting(&[], &[], &routed_refs)?);
        }
        let all_routed_refs: Vec<&RoutedLayerStaging> = rtx_routed
            .iter()
            .flat_map(|layers| layers.iter().map(|(_, l)| l))
            .chain(
                spark_routed
                    .iter()
                    .flat_map(|layers| layers.iter().map(|(_, l)| l)),
            )
            .collect();
        let mut accounting = resident_accounting(&mounted_exact, &all_dense, &all_routed_refs)?;
        accounting.set_resident_exact_bytes(total_gpu_exact_bytes)?;

        Ok(Self {
            geometry: catalog.geometry.clone(),
            topology: topology.clone(),
            split_cut,
            weights_sha256: catalog.weights_sha256.clone(),
            routed: catalog.routed,
            core_codes_present: catalog.core_codes_present.clone(),
            resolved_prefill,
            rtx_exact,
            off_gpu_exact,
            off_gpu_exact_bytes,
            host_mapped_ple_bytes: catalog.ple_table_bytes,
            rtx_dense,
            rtx_routed,
            spark_routed,
            accounting,
            rtx_accounting,
            spark_accounting,
            tile_order,
        })
    }

    /// Recompute RTX `rank`'s exact GPU-resident [`ResidentAccounting`] directly from this
    /// staging plan's descriptors and GPU exact coordinator arena layout (shared by
    /// `Qwen4Fitq2StagingPlan::build` and runtime staging preflight).
    pub fn recompute_rtx_accounting(&self, rank: usize) -> Result<ResidentAccounting> {
        self.validate_rank_vectors()?;
        let owners = self.topology.layer_owners(self.split_cut)?;
        let (exact_arenas, _) = plan_fitq2_exact_coordinator_arenas_from_staging(
            &self.rtx_exact,
            &self.geometry,
            &owners,
            true,
        )?;
        let exact = self
            .rtx_exact
            .get(rank)
            .with_context(|| format!("missing RTX rank {rank} exact staging descriptors"))?;
        let dense = self
            .rtx_dense
            .get(rank)
            .with_context(|| format!("missing RTX rank {rank} dense staging descriptors"))?;
        let routed = self
            .rtx_routed
            .get(rank)
            .with_context(|| format!("missing RTX rank {rank} routed staging descriptors"))?;
        let routed_refs: Vec<&RoutedLayerStaging> = routed.iter().map(|(_, l)| l).collect();
        let mut acc = resident_accounting(exact, dense, &routed_refs)?;
        acc.set_resident_exact_bytes(exact_arenas[rank].bytes() as u64)?;
        Ok(acc)
    }

    /// Validate that all per-rank vectors on this staging plan have consistent lengths matching
    /// `self.topology`.
    pub fn validate_rank_vectors(&self) -> Result<()> {
        ensure!(
            self.rtx_exact.len() == self.topology.rtx_ranks
                && self.rtx_dense.len() == self.topology.rtx_ranks
                && self.rtx_routed.len() == self.topology.rtx_ranks
                && self.rtx_accounting.len() == self.topology.rtx_ranks,
            "FITQ 2.0 staging plan RTX vector lengths disagree with topology \
             (topology.rtx_ranks={}, exact={}, dense={}, routed={}, accounting={})",
            self.topology.rtx_ranks,
            self.rtx_exact.len(),
            self.rtx_dense.len(),
            self.rtx_routed.len(),
            self.rtx_accounting.len()
        );
        ensure!(
            self.spark_routed.len() == self.topology.spark_ranks
                && self.spark_accounting.len() == self.topology.spark_ranks,
            "FITQ 2.0 staging plan Spark vector lengths disagree with topology \
             (topology.spark_ranks={}, routed={}, accounting={})",
            self.topology.spark_ranks,
            self.spark_routed.len(),
            self.spark_accounting.len()
        );
        Ok(())
    }

    /// Verify strict structural binding between this staging plan and a verified
    /// `(view, catalog, topology, bank)` tuple before any device upload is authorized.
    ///
    /// Checks `view` against `catalog`'s declared manifest identity (`fitq_manifest.json`
    /// `weights_sha256`), `CheckpointView::fingerprint()` (`config.json`, `fitq_manifest.json`,
    /// `model.safetensors.index.json`, optional `cuteafd.json`), and validated safetensors
    /// shard-header inventory (`manifest_shard_inventory_sha256`), then re-derives the
    /// canonical [`Qwen4Fitq2StagingPlan`] directly from `(view, catalog, topology, bank)`
    /// (including recomputed [`resident_accounting`] per rank and cluster-wide) and requires
    /// exact structural equality across every rank's `rtx_exact`, `rtx_dense`, `rtx_routed`,
    /// `rtx_accounting`, `spark_routed`, `spark_accounting`, and cluster `accounting`.
    ///
    /// **Scope of snapshot identity verification:** this check verifies manifest identity
    /// (`weights_sha256`), checkpoint metadata digests, and safetensors shard-header tensor
    /// layout/inventory without re-hashing multi-GiB shard payloads on rank load; raw shard
    /// payload integrity against `weights_sha256` is verified out-of-band by checkpoint
    /// publication/verification (`cuteafd-loader-io/src/formats/fitq2/integrity.rs`).
    pub fn verify_binding(
        &self,
        view: &CheckpointView,
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        bank: &ProgramBankVerification,
    ) -> Result<()> {
        self.validate_rank_vectors()?;
        self.accounting.validate()?;
        ensure!(
            self.topology == *topology,
            "FITQ 2.0 staging plan topology ({:?}) differs from verified topology ({:?})",
            self.topology,
            topology
        );
        ensure!(
            self.topology.total_layers == catalog.geometry.layers,
            "FITQ 2.0 verified topology total_layers ({}) != catalog layers ({})",
            self.topology.total_layers,
            catalog.geometry.layers
        );
        ensure!(
            self.geometry == catalog.geometry,
            "FITQ 2.0 staging plan model geometry (layers={}, hidden={}, experts={}, intermediate={}) \
             differs from verified catalog (layers={}, hidden={}, experts={}, intermediate={})",
            self.geometry.layers,
            self.geometry.hidden,
            self.geometry.experts,
            self.geometry.moe_intermediate,
            catalog.geometry.layers,
            catalog.geometry.hidden,
            catalog.geometry.experts,
            catalog.geometry.moe_intermediate
        );
        ensure!(
            self.split_cut.is_none(),
            "FITQ 2.0 staging plan split_cut ({:?}) differs from verified bank default layer split (None)",
            self.split_cut
        );
        ensure!(
            self.weights_sha256 == catalog.weights_sha256,
            "FITQ 2.0 staging plan manifest identity (weights_sha256={}) differs from verified catalog ({})",
            self.weights_sha256,
            catalog.weights_sha256
        );
        ensure!(
            self.core_codes_present == catalog.core_codes_present,
            "FITQ 2.0 staging plan dense core codes ({:?}) differ from verified catalog ({:?})",
            self.core_codes_present,
            catalog.core_codes_present
        );
        ensure!(
            self.routed == catalog.routed,
            "FITQ 2.0 staging plan routed programs ({:?}) differ from verified catalog ({:?})",
            self.routed,
            catalog.routed
        );
        ensure!(
            bank.package_name == catalog.package_name(),
            "FITQ 2.0 verified program bank package ({}) differs from catalog package ({})",
            bank.package_name,
            catalog.package_name()
        );
        ensure!(
            self.resolved_prefill == bank.resolved_prefill,
            "FITQ 2.0 staging plan resolved prefill policy ({:?}) differs from verified program bank ({:?})",
            self.resolved_prefill,
            bank.resolved_prefill
        );
        ensure!(
            self.tile_order == bank.tile_order,
            "FITQ 2.0 staging plan Option-C tile order ({:?}) differs from verified program bank ({:?})",
            self.tile_order,
            bank.tile_order
        );

        // Verify snapshot view metadata and safetensors shard-header inventory against catalog
        // before re-deriving the canonical staging plan.
        ensure!(
            view.mode() == CoreView::Original,
            "FITQ 2.0 snapshot view mode ({}) must be original (no MC views)",
            view.mode().name()
        );
        let snap_manifest = view
            .fitq2()
            .context("FITQ 2.0 snapshot view missing fitq_manifest.json")?;
        ensure!(
            snap_manifest.weights_sha256 == catalog.weights_sha256,
            "FITQ 2.0 snapshot manifest identity (weights_sha256={}) differs from verified catalog ({})",
            snap_manifest.weights_sha256,
            catalog.weights_sha256
        );
        ensure!(
            view.fingerprint() == catalog.view_fingerprint,
            "FITQ 2.0 snapshot metadata fingerprint ({}) differs from verified catalog ({})",
            view.fingerprint(),
            catalog.view_fingerprint
        );
        let snap_inventory = manifest_shard_inventory_sha256(snap_manifest);
        ensure!(
            snap_inventory == catalog.shard_inventory_sha256,
            "FITQ 2.0 snapshot safetensors shard-header inventory differs from verified catalog"
        );

        // Re-derive the canonical staging plan directly from `(view, catalog, topology, bank)`
        // (including per-rank and cluster `resident_accounting`) and verify exact structural
        // equality across every exact, dense, routed, and accounting descriptor.
        let canonical = Self::build(
            view,
            catalog,
            topology,
            None,
            bank.resolved_prefill,
            self.tile_order,
        )?;

        for rank in 0..topology.rtx_ranks {
            let got_exact = &self.rtx_exact[rank];
            let exp_exact = &canonical.rtx_exact[rank];
            if got_exact != exp_exact {
                ensure!(
                    got_exact.len() == exp_exact.len(),
                    "RTX rank {rank} exact staging entry count ({}) differs from canonical plan ({})",
                    got_exact.len(),
                    exp_exact.len()
                );
                for (idx, (got, exp)) in got_exact.iter().zip(exp_exact).enumerate() {
                    ensure!(
                        got == exp,
                        "RTX rank {rank} exact staging entry [{idx}] ({} <- {}:{}) differs from \
                         canonical entry ({} <- {}:{})",
                        got.record_name,
                        got.part.shard,
                        got.part.tensor_name,
                        exp.record_name,
                        exp.part.shard,
                        exp.part.tensor_name
                    );
                }
            }

            let got_dense = &self.rtx_dense[rank];
            let exp_dense = &canonical.rtx_dense[rank];
            if got_dense != exp_dense {
                ensure!(
                    got_dense.len() == exp_dense.len(),
                    "RTX rank {rank} dense staging projection count ({}) differs from canonical plan ({})",
                    got_dense.len(),
                    exp_dense.len()
                );
                for (idx, (got, exp)) in got_dense.iter().zip(exp_dense).enumerate() {
                    ensure!(
                        got == exp,
                        "RTX rank {rank} dense staging descriptor [{idx}] ({} <- {}:{}) differs \
                         from canonical descriptor ({} <- {}:{})",
                        got.stem,
                        got.weights_part.shard,
                        got.weights_part.tensor_name,
                        exp.stem,
                        exp.weights_part.shard,
                        exp.weights_part.tensor_name
                    );
                }
            }

            let got_routed = &self.rtx_routed[rank];
            let exp_routed = &canonical.rtx_routed[rank];
            ensure!(
                got_routed.len() == exp_routed.len(),
                "RTX rank {rank} routed layer count ({}) differs from canonical plan ({})",
                got_routed.len(),
                exp_routed.len()
            );
            for ((got_layer, got_staged), (exp_layer, exp_staged)) in
                got_routed.iter().zip(exp_routed)
            {
                ensure!(
                    got_layer == exp_layer,
                    "RTX rank {rank} routed layer {got_layer} != canonical layer {exp_layer}"
                );
                got_staged.verify_accounting()?;
                ensure!(
                    got_staged == exp_staged,
                    "RTX rank {rank} routed layer {got_layer} staging descriptor (prefix {}) \
                     differs from canonical descriptor (prefix {})",
                    got_staged.layer_prefix,
                    exp_staged.layer_prefix
                );
            }

            let got_acc = &self.rtx_accounting[rank];
            let exp_acc = &canonical.rtx_accounting[rank];
            got_acc.validate()?;
            ensure!(
                got_acc == exp_acc,
                "RTX rank {rank} resident/transient accounting ({got_acc:?}) differs from \
                 canonical descriptor accounting ({exp_acc:?})"
            );
        }

        for rank in 0..topology.spark_ranks {
            let got_routed = &self.spark_routed[rank];
            let exp_routed = &canonical.spark_routed[rank];
            ensure!(
                got_routed.len() == exp_routed.len(),
                "Spark rank {rank} routed layer count ({}) differs from canonical plan ({})",
                got_routed.len(),
                exp_routed.len()
            );
            for ((got_layer, got_staged), (exp_layer, exp_staged)) in
                got_routed.iter().zip(exp_routed)
            {
                ensure!(
                    got_layer == exp_layer,
                    "Spark rank {rank} routed layer {got_layer} != canonical layer {exp_layer}"
                );
                got_staged.verify_accounting()?;
                ensure!(
                    got_staged == exp_staged,
                    "Spark rank {rank} routed layer {got_layer} staging descriptor (prefix {}) \
                     differs from canonical descriptor (prefix {})",
                    got_staged.layer_prefix,
                    exp_staged.layer_prefix
                );
            }

            let got_acc = &self.spark_accounting[rank];
            let exp_acc = &canonical.spark_accounting[rank];
            got_acc.validate()?;
            ensure!(
                got_acc == exp_acc,
                "Spark rank {rank} resident/transient accounting ({got_acc:?}) differs from \
                 canonical descriptor accounting ({exp_acc:?})"
            );
        }

        ensure!(
            self.accounting == canonical.accounting,
            "FITQ 2.0 cluster resident/transient accounting ({:?}) differs from canonical \
             descriptor accounting ({:?})",
            self.accounting,
            canonical.accounting
        );
        ensure!(
            self == &canonical,
            "FITQ 2.0 staging plan differs structurally from canonical plan derived from \
             verified snapshot/catalog/topology/bank"
        );
        Ok(())
    }

    /// Assert exact byte-for-byte, offset-for-offset parity between this `#1061` staging plan
    /// and a [`Qwen4Fitq2MemoryTable`].
    pub fn verify_memory_table_parity(
        &self,
        catalog: &Qwen4Fitq2Catalog,
        table: &Qwen4Fitq2MemoryTable,
    ) -> Result<()> {
        self.validate_rank_vectors()?;
        self.accounting.validate()?;
        let expected_table_sparks = if self.topology.has_spark_layers() {
            self.topology.spark_ranks
        } else {
            0
        };
        ensure!(
            self.topology.rtx_ranks == table.rtx_ranks.len()
                && expected_table_sparks == table.spark_ranks.len(),
            "FITQ 2.0 staging plan rank counts differ from memory table"
        );

        let owners = self.topology.layer_owners(self.split_cut)?;
        let exact_spec = catalog.exact_coordinator_spec();
        let (staged_exact_arenas, _) = plan_fitq2_exact_coordinator_arenas_from_staging(
            &self.rtx_exact,
            &catalog.geometry,
            &owners,
            true,
        )?;

        let mut sum_resident = 0u64;
        for (rank, rtx_mem) in table.rtx_ranks.iter().enumerate() {
            let acc = self
                .rtx_accounting
                .get(rank)
                .with_context(|| format!("missing RTX rank {rank} accounting"))?;
            let dense = self
                .rtx_dense
                .get(rank)
                .with_context(|| format!("missing RTX rank {rank} dense plan"))?;
            let routed = self
                .rtx_routed
                .get(rank)
                .with_context(|| format!("missing RTX rank {rank} routed plan"))?;
            acc.validate()?;
            for tensor in &self.rtx_exact[rank] {
                ensure!(
                    exact_spec.is_mounted_record(&tensor.record_name),
                    "RTX rank {rank} rtx_exact contains off-GPU record {}",
                    tensor.record_name
                );
            }
            sum_resident = sum_resident
                .checked_add(acc.total_resident_bytes)
                .context("FITQ 2.0 RTX resident sum overflow")?;
            ensure!(
                acc.exact_bytes == rtx_mem.exact_weight_bytes,
                "RTX rank {rank} resident exact bytes mismatch: staging {} vs memory table GPU arena {}",
                acc.exact_bytes,
                rtx_mem.exact_weight_bytes
            );
            ensure!(
                staged_exact_arenas[rank] == rtx_mem.exact_arena,
                "RTX rank {rank} GPU exact coordinator WeightArenaLayout differs between #1061 \
                 staging ({} bytes, {} views) and Qwen4Fitq2MemoryTable ({} bytes, {} views)",
                staged_exact_arenas[rank].bytes(),
                staged_exact_arenas[rank].views().len(),
                rtx_mem.exact_arena.bytes(),
                rtx_mem.exact_arena.views().len()
            );
            ensure!(
                rtx_mem.exact_weight_bytes == rtx_mem.exact_arena.bytes() as u64,
                "RTX rank {rank} exact_weight_bytes ({}) != exact_arena.bytes() ({})",
                rtx_mem.exact_weight_bytes,
                rtx_mem.exact_arena.bytes()
            );
            let staged_dense_arena = dense_staging_arena_layout(
                format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
                dense,
            )?;
            ensure!(
                staged_dense_arena == rtx_mem.core.weight_arena,
                "RTX rank {rank} dense core WeightArenaLayout differs between #1061 staging \
                 ({} bytes, {} views) and Qwen4Fitq2MemoryTable ({} bytes, {} views)",
                staged_dense_arena.bytes(),
                staged_dense_arena.views().len(),
                rtx_mem.core.weight_arena.bytes(),
                rtx_mem.core.weight_arena.views().len()
            );
            ensure!(
                routed.len() == rtx_mem.onboard_layers.len(),
                "RTX rank {rank} routed layer count mismatch"
            );
            for ((layer, staged), (&mem_layer, &mem_bytes)) in routed
                .iter()
                .zip(
                    rtx_mem
                        .onboard_layers
                        .iter()
                        .zip(&rtx_mem.per_layer_routed_bytes),
                )
            {
                ensure!(*layer == mem_layer, "RTX rank {rank} routed layer order mismatch");
                verify_routed_layer_parity(catalog, *layer, &rtx_mem.partition, staged, mem_bytes)?;
            }
        }

        if table.spark_ranks.is_empty() {
            for rank in 0..self.topology.spark_ranks {
                let acc = self
                    .spark_accounting
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} accounting"))?;
                let routed = self
                    .spark_routed
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} routed plan"))?;
                acc.validate()?;
                ensure!(
                    routed.is_empty() && acc.total_resident_bytes == 0,
                    "Spark rank {rank} has unexpected routed weights with zero Spark table ranks"
                );
            }
        } else {
            for (rank, spark_mem) in table.spark_ranks.iter().enumerate() {
                let acc = self
                    .spark_accounting
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} accounting"))?;
                let routed = self
                    .spark_routed
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} routed plan"))?;
                acc.validate()?;
                sum_resident = sum_resident
                    .checked_add(acc.total_resident_bytes)
                    .context("FITQ 2.0 Spark resident sum overflow")?;
                ensure!(
                    routed.len() == spark_mem.layers.len(),
                    "Spark rank {rank} routed layer count mismatch"
                );
                for ((layer, staged), (&mem_layer, &mem_bytes)) in routed
                    .iter()
                    .zip(
                        spark_mem
                            .layers
                            .iter()
                            .zip(&spark_mem.per_layer_arena_bytes),
                    )
                {
                    ensure!(*layer == mem_layer, "Spark rank {rank} routed layer order mismatch");
                    verify_routed_layer_parity(
                        catalog,
                        *layer,
                        &spark_mem.partition,
                        staged,
                        mem_bytes,
                    )?;
                }
            }
        }

        ensure!(
            sum_resident == self.accounting.total_resident_bytes,
            "FITQ 2.0 per-rank resident sum ({sum_resident}) != cluster accounting ({})",
            self.accounting.total_resident_bytes
        );
        Ok(())
    }
}

fn verify_routed_layer_parity(
    catalog: &Qwen4Fitq2Catalog,
    layer: usize,
    part: &Qwen4Fitq2RankPartition,
    staged: &RoutedLayerStaging,
    table_layer_bytes: usize,
) -> Result<()> {
    staged.verify_accounting()?;
    let arena = staged.arena_layout(format!("parity/layer{layer}/rank{}", part.rank))?;
    let (table_bufs, table_total) = layer_routed_arena_layout(catalog, layer, part)?;
    ensure!(
        table_total == table_layer_bytes,
        "layer {layer} table bytes mismatch"
    );
    ensure!(
        table_bufs.len() == staged.arena_regions.len(),
        "layer {layer}: buffer count mismatch ({} vs {})",
        table_bufs.len(),
        staged.arena_regions.len()
    );
    for (name, table_off, table_bytes) in &table_bufs {
        let view = arena
            .view(name)
            .with_context(|| format!("layer {layer}: staged arena missing view {name}"))?;
        ensure!(
            view.offset() == *table_off,
            "layer {layer} view {name}: offset {} != table offset {table_off}",
            view.offset()
        );
        ensure!(
            view.bytes() == *table_bytes,
            "layer {layer} view {name}: size {} != table size {table_bytes}",
            view.bytes()
        );
    }
    let page = 2usize * 1024 * 1024;
    let rounded = usize::try_from(staged.arena_bytes)?
        .checked_next_multiple_of(page)
        .context("layer arena 2 MiB rounding overflow")?;
    ensure!(
        rounded == table_total,
        "layer {layer}: rounded staged arena ({rounded}) != memory table ({table_total})"
    );
    Ok(())
}

fn is_incomplete_fixture_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("missing dense core keep-list projection")
        || msg.contains("missing layer ")
        || msg.contains("has no active routed-expert codes")
}

fn qwen4_fitq2_model_spec(cfg: &Qwen4Config, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers)
        .map(|layer| match cfg.attention[layer] {
            Qwen4Attention::Gdn => LayerSpec {
                attention: AttentionKind::GatedDeltaNet,
                ffn: FfnKind::Moe,
                rope: None,
            },
            Qwen4Attention::Full => LayerSpec {
                attention: AttentionKind::Gqa {
                    heads: cfg.heads,
                    kv_heads: cfg.kv_heads,
                    head_dim: cfg.head_dim,
                },
                ffn: FfnKind::Moe,
                rope: Some(RopeSpec {
                    dims: cfg.rope_dim,
                    theta: cfg.rope_theta,
                }),
            },
        })
        .collect();
    ModelSpec {
        family: "qwen4_moe",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 1,
            shared_intermediate: cfg.shared_intermediate,
            scoring: "softmax".into(),
            routed_scaling: None,
            groups: None,
        }),
        speculator: (cfg.mtp_layers > 0).then_some(SpeculatorSpec::NativeMtp {
            layers: cfg.mtp_layers,
        }),
        tables: vec![MappedTableSpec {
            name: "ple-ngram".into(),
            layers: cfg.ple_layers.clone(),
        }],
        vision: checkpoint.config.get("vision_config").is_some(),
        notes: vec![format!(
            "hyper-connections {} (low rank {}), indexer budget {}; routed experts native FITQ 2.0 \
             (fitq_manifest.json, single fq6/plain8 core, rot_in=rot_out=128, FP32 row scales)",
            cfg.hc_count, cfg.hc_lowrank, cfg.index_budget
        )],
    }
}

#[allow(clippy::too_many_arguments)]
fn qwen4_fitq2_deployment(
    catalog: &Qwen4Fitq2Catalog,
    checkpoint: &Checkpoint,
    prefill_unit_rows: u64,
    prefill_waves: u64,
    prefill_span_rows: u64,
    prefill_reserve_rows: u64,
    onboard_layers: usize,
    sparks: usize,
    speculator: Option<&'static str>,
) -> ExecutableDeployment {
    let solved_spark_expert_layers = if sparks > 0 {
        (onboard_layers..catalog.geometry.layers)
            .map(|l| l as u32)
            .collect()
    } else {
        Vec::new()
    };
    let has_remote_experts = !solved_spark_expert_layers.is_empty();
    ExecutableDeployment {
        prefill_unit_rows: Some(prefill_unit_rows),
        prefill_waves: Some(prefill_waves),
        prefill_span_rows: Some(prefill_span_rows),
        prefill_reserve_rows: Some(prefill_reserve_rows),
        prefill_transports: Some(u64::from(has_remote_experts)),
        onboard_layers: Some(onboard_layers),
        solved_spark_expert_layers: Some(solved_spark_expert_layers),
        experts: Some(ExpertContract {
            package: catalog.planner_package_key(),
            block: 128,
            spark_worlds: FITQ2_SPARK_WORLDS.to_vec(),
            local: Ok("serve-qwen4 (native FITQ 2.0 Option-C RTX executor)".into()),
        }),
        spec: Some(qwen4_fitq2_model_spec(&catalog.geometry, checkpoint)),
        speculator,
        encoder: None,
        exl3_decode: None,
    }
}

/// Resolve `Family::fitq2_executable_plan` for `Qwen4Moe` (`#930` Part 2).
///
/// - Returns `Ok(None)` for incomplete/minimal inventory fixtures (preserving
///   `fitq2_native_plan_reports_stored_weights_without_authorizing_launch` and
///   inventory-only fail-closed behavior).
/// - Fails closed (`fits = false`, `placement_supported = false`, `runtime = Planned`)
///   when `--layout` is omitted, when the installed FITQ 2.0 AOT program bank
///   (`fitq_abi = 1` + 7 compact-core stages + `exl3-qwen4moe-k<tag>-fitq`) is
///   missing or incompatible (e.g. missing `fitq_abi`), or when launch
///   options violate Qwen4 MoE FITQ 2.0 invariants.
/// - Produces the full solved [`MemoryLayout`] (exact tensors, dense `fq6`/`plain8` core,
///   routed expert arenas/workspaces, compact stages & trellis projection scratch, GDN/GQA
///   step workspaces, GDN/PLE state & marks, CUDA graph reserve, GQA KV pool, and Spark
///   arenas/owners/RDMA/process resident, with `other_bytes == 0`) when verified.
///
/// `EXL3_DECODE=auto` runs int8 where the launch can ([`super::resolve_decode`]), and never at the cost of a launch
/// that 16-bit decode fits: the int8 programs hold a few MiB of scratch.
pub fn executable_plan(ctx: &Fitq2PlanContext<'_>) -> Result<Option<ExecutablePlan>> {
    let request = ctx.options.layout.as_ref().map_or(ctx.options.fitq_decode, |layout| layout.fitq_decode);
    let exact = request.with_auto(Policy::Exact);
    let Some(mut plan) = plan_decoding(ctx, request)? else { return Ok(None) };
    if !plan.fits && request != exact.into()
        && plan.deployment.exl3_decode.as_ref().is_some_and(|decision| decision.decode != exact)
    {
        if let Some(mut fallback) = plan_decoding(ctx, exact.into())?.filter(|candidate| candidate.fits) {
            if let Some(decision) = &mut fallback.deployment.exl3_decode {
                decision.why_exact = Some("the int8 decode programs' scratch does not fit beside this launch".into());
            }
            plan = fallback;
        }
    }
    // Resolve capacity and the exact fallback before applying the public
    // launch gate. Never let a successful CPU sizing pass authorize serving.
    if plan.deployment.speculator == Some("mtp") {
        plan.runtime = RuntimeStatus::Planned;
        plan.placement_supported = false;
        plan.fits = false;
        plan.hints.push(Hint {
            what: "Qwen4 FITQ 2.0 native MTP memory plan only. Serving remains disabled pending device qualification.".into(),
            how: "Set SPECULATOR=dflash2 or off to launch.".into(),
        });
    }
    Ok(Some(plan))
}

/// Whether the package has a vision tower. An error names what keeps a stored one from running.
fn has_tower(view: &CheckpointView, hidden: usize) -> Result<bool> {
    let stored = view.fitq2().context("expected a FITQ 2.0 manifest")?.exact_tensors("model.visual.")?;
    if stored.is_empty() {
        return Ok(false);
    }
    let expected = vision_tensors(hidden);
    for (name, shape) in &expected {
        let (_, tensor) = stored.get(name.as_str()).with_context(|| format!("incomplete vision tower: {name} is missing"))?;
        ensure!(tensor.dtype == DType::Bf16 && tensor.shape == *shape,
            "vision tower: {name} is {:?} {:?} instead of BF16 {shape:?}", tensor.dtype, tensor.shape);
    }
    ensure!(stored.len() == expected.len(), "vision tower: {} tensors instead of {}", stored.len(), expected.len());
    ProcessorConfig::from_snapshot(view.snapshot(), ImageFamily::Qwen).context("the vision tower's preprocessor_config.json")?;
    Ok(true)
}

/// The expert workers and cards the tower may take, the preferred one first, and the text-only placement where the launch may do without it.
/// An error names why a requested tower cannot run.
pub fn tower_homes(view: &CheckpointView, hidden: usize, mode: MediaMode, layout: &LayoutOptions, table: &Qwen4Fitq2MemoryTable)
    -> Result<(Vec<EncoderPlacement>, Option<EncoderPlacement>)> {
    let off = |reason: String| (Vec::new(), Some(EncoderPlacement {
        kind: EncoderKind::Off, weights: 0, scratch: 0, replicas: Vec::new(), reason, shortfall: 0,
    }));
    if mode == MediaMode::Off {
        return Ok(off("VISION=off".into()));
    }
    let tower = has_tower(view, hidden)
        .and_then(|stored| if stored { Ok(()) } else { bail!("the package has no vision tower") });
    match tower {
        Err(error) if mode == MediaMode::Auto => return Ok(off(format!("{error:#}"))),
        tower => tower?,
    }
    let workers = &table.spark_ranks;
    if let MediaMode::Spark(primary) = mode {
        ensure!(!workers.is_empty(), "vision requires a Spark holding experts, but this launch has none");
        ensure!(primary.is_none_or(|rank| rank < workers.len()) && layout.vision_replicas <= workers.len(),
            "the launch has {} Spark expert workers for {} requested replicas", workers.len(), layout.vision_replicas);
    }
    let homes = candidates(&EncoderRequest {
        mode,
        weights: qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH),
        scratch: qwen_vision_scratch_bytes(QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_MOE_VISION_OUTPUT_WIDTH),
        copies: layout.vision_replicas,
    }, &EncoderHardware {
        v41: false,
        // The solve prices each card and worker, including its transient load peak.
        gpus: layout.rtx_bytes.iter().map(|_| EncoderGpuBudget { free_bytes: u64::MAX, kv_target_bytes: 0 }).collect(),
        sparks: workers.iter().enumerate().map(|(rank, worker)| EncoderSparkBudget {
            rank, host: format!("spark{rank}"), idle: false,
            expert_bytes: worker.weight_arena.bytes() as u64,
            // A zero layout capacity defers to the launch budget at solve time.
            free_bytes: match layout.spark_capacity(rank) { 0 => u64::MAX, bytes => bytes },
        }).collect(),
    });
    ensure!(!homes.is_empty(), "the launch has {} RTX and {} Spark workers with no eligible tower placement",
        layout.rtx_bytes.len(), workers.len());
    let text = (mode == MediaMode::Auto).then(|| off(String::new()).1).flatten();
    Ok((homes, text))
}

type SolvedMemory = (MemoryLayout, bool, Vec<Hint>);

/// Prefer the first fitting set of Spark workers. Otherwise choose the RTX with the
/// largest pool, then the most free memory. Only auto may fall back to text.
pub fn place_tower(homes: Vec<EncoderPlacement>, text: Option<EncoderPlacement>, mode: MediaMode,
    solve: impl Fn(&EncoderPlacement) -> Result<SolvedMemory>) -> Result<(EncoderPlacement, SolvedMemory)> {
    let mut best: Option<(Option<(u64, i64)>, EncoderPlacement, SolvedMemory)> = None;
    for home in homes {
        let solved = solve(&home)?;
        let room = match home.kind {
            EncoderKind::Spark { .. } if solved.1 => return Ok((home, solved)),
            EncoderKind::Spark { .. } => None,
            EncoderKind::Rtx { gpu } => solved.1.then(|| (solved.0.pool_tokens, solved.0.devices[gpu].free_bytes())),
            _ => bail!("invalid vision tower candidate {:?}", home.kind),
        };
        if best.as_ref().is_none_or(|(kept, ..)| room > *kept) {
            best = Some((room, home, solved));
        }
    }
    let missing = |tower: &EncoderPlacement, hints: &[Hint]| format!(
        "the vision tower ({} bytes) does not fit beside this launch: {}", tower.admitted_bytes(),
        hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; "));
    match (best, text) {
        (Some((Some(_), home, solved)), _) => Ok((home, solved)),
        (declined, Some(mut text)) => {
            if let Some((_, tower, (_, _, hints))) = declined {
                text.reason = missing(&tower, &hints);
            }
            let solved = solve(&text)?;
            Ok((text, solved))
        }
        (Some((None, home, mut solved)), None) => {
            solved.2 = vec![Hint {
                what: format!("VISION={mode}: {}", missing(&home, &solved.2)),
                how: if matches!(mode, MediaMode::Spark(_)) {
                    "Set VISION=auto or off, reduce VISION_REPLICAS or free memory on the selected Spark workers.".into()
                } else {
                    "Set VISION=off, or free RTX memory: a smaller pool or context, or routed experts on Sparks.".into()
                },
            }];
            Ok((home, solved))
        }
        (None, None) => bail!("no place for the vision tower"),
    }
}

fn plan_decoding(ctx: &Fitq2PlanContext<'_>, decode: fitq_decode::Request) -> Result<Option<ExecutablePlan>> {
    // Minimal/partial inventory fixtures (no dense keep-list) remain inventory-only (`Ok(None)`).
    if ctx.inventory.dense_bytes == 0 {
        return Ok(None);
    }
    let catalog = match Qwen4Fitq2Catalog::open(ctx.view) {
        Ok(cat) => cat,
        Err(err) if is_incomplete_fixture_error(&err) => return Ok(None),
        Err(err) => return Err(err),
    };

    let rtx = ctx.rtx_gpus;
    let sparks = ctx.options.placement.spark_ranks();
    ensure!(
        FITQ2_RTX_WORLDS.contains(&rtx),
        "Qwen4 MoE FITQ 2.0 supports 1 or 2 RTX coordinator ranks, got {rtx}"
    );
    if sparks > 0 && !FITQ2_SPARK_WORLDS.contains(&sparks) {
        return Ok(None);
    }

    let tile_order = ExpertTileOrder::InputMajor;

    // Without `--layout` (no RTX device budgets / manifest), report exact `#1061` resident
    // accounting while keeping launch unauthorized (`fits = false`, `runtime = Planned`).
    let Some(layout) = ctx.options.layout.as_ref() else {
        let prefill_rows = if sparks == 0 { 4096 } else { 2752 };
        let prefill_waves = if sparks == 0 { 1 } else { 3 };
        let onboard = if sparks == 0 { catalog.geometry.layers } else { 0 };
        let topology = Qwen4Fitq2Topology::new(
            rtx,
            sparks,
            onboard,
            catalog.geometry.layers,
            prefill_rows,
            prefill_waves,
            FITQ2_DECODE_ROWS,
            MountMode::DirectMount,
        )?
        // Without a package nothing decides `auto`, and the resident bytes are the same either way.
        .with_decode(&catalog, decode.with_auto(Policy::Exact))?;
        let spark_reply =
            SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false);
        let caps = topology.bound_capacities()?;
        let prefill = resolve_bank_prefill_policy(
            &catalog,
            &topology,
            None,
            &caps,
            ctx.options.fitq_prefill,
            spark_reply,
        )
        .unwrap_or(ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: topology.has_spark_layers().then_some(Policy::Exact),
        });
        let staging =
            Qwen4Fitq2StagingPlan::build(ctx.view, &catalog, &topology, None, prefill, tile_order)?;
        let span_rows = (prefill_rows as u64).saturating_mul(prefill_waves as u64);
        return Ok(Some(ExecutablePlan {
            runtime: RuntimeStatus::Planned,
            accounting: staging.accounting,
            expert_tile_order: staging.tile_order,
            host_ledger: None,
            unqualified_work_warnings: Vec::new(),
            memory_layout: None,
            placement_supported: false,
            fits: false,
            hints: vec![Hint {
                what: "Qwen4 MoE native FITQ 2.0 executable admission requires --layout (device budgets and verified FITQ 2.0 PROGRAMS.json)".into(),
                how: format!(
                    "Supply --layout with RTX{} budgets and --workspace-manifest pointing to verified \
                     C5/C6 FITQ 2.0 PROGRAMS.json (fitq_abi=1) beside exl3/{}.",
                    if sparks > 0 { "/Spark" } else { "" },
                    catalog.package_name()
                ),
            }],
            deployment: qwen4_fitq2_deployment(
                &catalog,
                ctx.input.checkpoint(),
                prefill_rows as u64,
                prefill_waves as u64,
                span_rows,
                RESERVE_ROWS,
                onboard,
                sparks,
                None,
            ),
        }));
    };

    ensure!(
        layout.rtx_bytes.len() == rtx,
        "FITQ 2.0 layout RTX budget count ({}) != ctx.rtx_gpus ({rtx})",
        layout.rtx_bytes.len()
    );

    let onboard_layers = if sparks == 0 {
        catalog.geometry.layers
    } else {
        match layout.resolve_onboard(catalog.geometry.layers) {
            Some(Onboard::Layers(n)) => n.min(catalog.geometry.layers),
            None | Some(Onboard::Auto) => 0,
        }
    };
    // A sidecar-only Spark does not participate in the expert pipeline.
    let expert_ranks = if onboard_layers == catalog.geometry.layers { 0 } else { sparks };
    let limits = crate::plan::families::qwen4_moe::prefill_limits(expert_ranks == 0);
    let prefill_reserve_rows = layout.prefill_reserve_rows.unwrap_or(RESERVE_ROWS);
    let resolved_prefill_shape = prefill_shape(
        expert_ranks,
        limits,
        PrefillOverrides {
            unit_rows: layout
                .prefill_unit_rows
                .or((layout.prefill_rows > 0).then_some(layout.prefill_rows)),
            waves: cuteafd_loader_plan::plan::layout::requested_prefill_waves(layout),
            span_rows: layout.prefill_span_rows,
            reserve_rows: layout.prefill_reserve_rows,
        },
    )?;
    let topology = Qwen4Fitq2Topology::new(
        rtx,
        sparks,
        onboard_layers,
        catalog.geometry.layers,
        usize::try_from(resolved_prefill_shape.unit_rows)?,
        usize::try_from(resolved_prefill_shape.waves)?,
        FITQ2_DECODE_ROWS,
        MountMode::DirectMount,
    )?;

    let request = layout.fitq_prefill;
    let spark_reply = layout.resolved_spark_reply_format(false);
    let rank_sms: Vec<usize> = (0..rtx).map(|r| layout.coordinator_sms(r) as usize).collect();

    // Helper for computing exact staging accounting on non-launchable refusals.
    let refusal_plan = |what: String, how: String| -> Result<Option<ExecutablePlan>> {
        let caps = topology.bound_capacities()?;
        let offline_prefill = resolve_bank_prefill_policy(
            &catalog,
            &topology,
            None,
            &caps,
            Request::Exact,
            SparkReplyFormat::Bf16,
        )
        .unwrap_or(ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: topology.has_spark_layers().then_some(Policy::Exact),
        });
        let staging = Qwen4Fitq2StagingPlan::build(
            ctx.view,
            &catalog,
            &topology,
            None,
            offline_prefill,
            tile_order,
        )?;
        Ok(Some(ExecutablePlan {
            runtime: RuntimeStatus::Planned,
            accounting: staging.accounting,
            expert_tile_order: staging.tile_order,
            host_ledger: None,
            unqualified_work_warnings: Vec::new(),
            memory_layout: None,
            placement_supported: false,
            fits: false,
            hints: vec![Hint { what, how }],
            deployment: qwen4_fitq2_deployment(
                &catalog,
                ctx.input.checkpoint(),
                resolved_prefill_shape.unit_rows,
                resolved_prefill_shape.waves,
                resolved_prefill_shape.span_rows,
                prefill_reserve_rows,
                onboard_layers,
                sparks,
                None,
            ),
        }))
    };

    // Enforce Qwen4 MoE native FITQ 2.0 placement & contract guards fail-closed.
    // On 1 RTX, `ExecutorModes::check_attention(None, 1, _)` resolves auto to `Heads`
    // (single-GPU whole-layer owner); match `qwen4_moe/placement.rs` by refusing any
    // explicit non-`Layers` request on 1+ RTX and any non-`Layers` resolved mode on 2 RTX.
    if matches!(
        ctx.options.attention_placement,
        Some(other) if other != AttentionPlacement::Layers
    ) || (rtx > 1 && ctx.attention_placement != AttentionPlacement::Layers)
    {
        let bad = ctx
            .options
            .attention_placement
            .unwrap_or(ctx.attention_placement);
        return refusal_plan(
            format!(
                "Qwen4 MoE native FITQ 2.0 requires whole-layer attention (got {bad})"
            ),
            "Use ATTENTION_PLACEMENT=auto or layers.".into(),
        );
    }
    let native = layout.native_mtp_layers > 0;
    if native && (layout.qwen4_moe_drafter_snapshot.is_some()
        || layout.qwen_kv.bms_layout().is_some()
        || layout.native_mtp_layers >= FITQ2_DECODE_ROWS)
    {
        return refusal_plan(
            "Qwen4 FITQ 2.0 MTP requires non-BMS KV, no external DFlash2 and a depth below decode capacity".into(),
            "Select one drafter, or set SPECULATOR=off.".into(),
        );
    }
    if layout.qwen4_moe_warm_hf_home.is_some() {
        return refusal_plan(
            "Qwen4 MoE native FITQ 2.0 does not enable --qwen4-moe-prefix-draft (warm DFlash2 prefix rings)".into(),
            "Disable QWEN4_MOE_PREFIX_DRAFT / --qwen4-moe-prefix-draft to run cold external DFlash2.".into(),
        );
    }
    if layout.host_embedding {
        return refusal_plan(
            "Qwen4 MoE native FITQ 2.0 keeps embed_tokens on coordinator GPU 0".into(),
            "Use --embedding-placement gpu.".into(),
        );
    }
    if layout.decode_graph_buckets == BucketsMode::On {
        return refusal_plan(
            "Qwen4 MoE native FITQ 2.0 trellis core requires exact-row decode graphs".into(),
            "Disable --decode-graph-buckets=on.".into(),
        );
    }
    if let Err(err) = qwen_cache_geometry_rows_for_moe_rht128(
        &catalog.geometry,
        catalog.geometry.layers,
        false,
        layout.qwen_kv,
        FITQ2_DECODE_ROWS,
        rtx,
        sparks,
    ) {
        return refusal_plan(
            format!("Qwen4 MoE native FITQ 2.0 unsupported KV cache layout {}: {err}", layout.qwen_kv),
            "Use a supported Qwen4 MoE KV format (fp8, bf16, i8, i4m, i8:i4m, or i4mr).".into(),
        );
    }

    // Optional external DFlash2 drafter descriptor & shared `MoeDrafter` owner sizing.
    let sequences = usize::try_from(layout.resolved_state_slots(catalog.geometry.family_id()))?;
    let (parsed_drafter, external_drafter) = match layout.qwen4_moe_drafter_snapshot.as_deref() {
        Some(draft_snapshot) => {
            let parsed = match ParsedDrafter::read(draft_snapshot) {
                Ok(parsed) => parsed,
                Err(err) => {
                    return refusal_plan(
                        format!("Qwen4 MoE native FITQ 2.0 DFlash2 drafter config invalid: {err:#}"),
                        "Supply a valid RadixArk/Qwen4-35B-A3B-Dflash2 snapshot or set SPECULATOR=off.".into(),
                    );
                }
            };
            if let Err(err) = MoeDrafter::check_tap_successors(&catalog.geometry, parsed.config()) {
                return refusal_plan(
                    format!("Qwen4 MoE native FITQ 2.0 DFlash2 drafter incompatible with target: {err:#}"),
                    "Use a Qwen4-35B-A3B DFlash2 drafter matching hidden/vocab/layers without PLE-layer tap successors.".into(),
                );
            }
            let sms0 = layout
                .physical_sms
                .unwrap_or(ArchContext::coordinator(layout.rtx_bytes[0], None).sms);
            let drafter = match MoeDrafter::new(
                &catalog.geometry,
                &parsed,
                sequences,
                sequences,
                u64::from(sms0),
                layout.draft_kv_cache,
            ) {
                Ok(drafter) => drafter,
                Err(err) => {
                    return refusal_plan(
                        format!("Qwen4 MoE native FITQ 2.0 DFlash2 owner layout failed: {err:#}"),
                        "Check concurrency/slots and DRAFT_KV_CACHE (fp8, bf16, or i8).".into(),
                    );
                }
            };
            (Some(parsed), Some(drafter))
        }
        None => (None, None),
    };

    let swap = super::Qwen4ExpertSwapOptions {
        boundary: layout.expert_swap_boundary,
        ..Default::default()
    };
    if swap.boundary.is_enabled() {
        if let Err(err) = super::validate_qwen4_expert_swap(
            &catalog,
            &topology,
            None,
            native || external_drafter.is_some(),
            &swap,
        ) {
            return refusal_plan(
                format!("{err:#}"),
                "Use 1xRTX + active Sparks (1/2/4 pure-TP for on, 1/2/4/8 for static), a slot-ABI \
                 FITQ 2.0 checkpoint with at least one Spark layer, and disable drafters for \
                 EXPERT_SWAP_BOUNDARY=on (or set EXPERT_SWAP_BOUNDARY=off)."
                    .into(),
            );
        }
    }

    // Verify installed FITQ 2.0 AOT program bank (`fitq_abi == 1` + C5/C6 ABI +
    // 7 compact-core stages + optional DFlash2 `draft_bf16_*` + RTX/Spark `v41_exl3.json` manifests).
    let manifest_path = layout
        .workspace_manifest
        .clone()
        .unwrap_or_else(|| PathBuf::from(INSTALLED_MANIFEST));
    let external_bank = parsed_drafter.as_ref().map(|parsed| Fitq2ExternalDraftBank {
        parsed,
        sequences,
    });
    let ((topology, bank, mtp), why_exact) = match resolve_decode_and_swap(
        &catalog,
        &topology,
        &manifest_path,
        decode,
        request,
        spark_reply,
        &rank_sms,
        external_bank,
        swap.boundary.is_enabled(),
        |topology, bank, sms| {
            native.then(|| bind_mtp_programs(ctx.view, MtpNativeFormat::Fq6, 0, &manifest_path, topology, bank, sms)).transpose()
        },
    ) {
        Ok(resolved) => resolved,
        Err(err) if err.is::<fitq_decode::NoInt8>() => {
            return refusal_plan(
                format!("{err:#}"),
                format!("Leave {} at auto or set it to exact.", fitq_decode::KEY),
            );
        }
        Err(err) => {
            if let Some(binding) = err.downcast_ref::<MtpBinding>() {
                let how = match binding {
                    MtpBinding::Checkpoint(_) => "Use a bundled fq6 MTP checkpoint with quantized experts.".into(),
                    MtpBinding::Core => "Install PROGRAMS.json with the matching MTP core exports.".into(),
                    MtpBinding::Routed(package) => format!(
                        "Install the draft package exl3/{package}/rtx-tp1 beside --workspace-manifest."
                    ),
                };
                return refusal_plan(format!("{err:#}"), how);
            }
            return refusal_plan(
                format!("Qwen4 MoE native FITQ 2.0 program bank missing or incompatible: {err:#}"),
                format!(
                    "Install verified C5/C6 FITQ 2.0 PROGRAMS.json (fitq_abi=1) and exl3/{} \
                     beside --workspace-manifest.",
                    catalog.package_name()
                ),
            );
        }
    };

    if swap.boundary.is_enabled() {
        if let Err(err) = super::validate_qwen4_expert_swap(
            &catalog,
            &topology,
            Some(bank.tile_order),
            native || external_drafter.is_some(),
            &swap,
        ) {
            return refusal_plan(
                format!("{err:#}"),
                "Install an InputMajor FITQ 2.0 slot-ABI program bank or set EXPERT_SWAP_BOUNDARY=off.".into(),
            );
        }
    }

    // Build exact memory table + `#1061` staging plan and assert byte-for-byte parity.
    let table = Qwen4Fitq2MemoryTable::build(
        &catalog,
        &topology,
        None,
        request,
        Some(&manifest_path),
        spark_reply,
    )?;
    let staging = Qwen4Fitq2StagingPlan::build(
        ctx.view,
        &catalog,
        &topology,
        None,
        bank.resolved_prefill,
        bank.tile_order,
    )?;
    staging.verify_memory_table_parity(&catalog, &table)?;

    let vision = ctx.options.vision;
    let (homes, text_only) = match tower_homes(ctx.view, catalog.geometry.hidden, vision, layout, &table) {
        Ok(homes) => homes,
        Err(error) => return refusal_plan(
            format!("VISION={vision}: {error:#}"),
            "Set VISION=auto or off, or select an active RTX or Spark expert worker.".into(),
        ),
    };

    let mut resolved_layout = layout.clone();
    resolved_layout.host_memory = Some(planner_host_memory(
        layout.host_memory,
        HostMemorySample::Raw,
    )?);

    let draft_admission = if let Some((plan, workspace)) = &mtp {
        let programs = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let prefill_scratch = qwen4_moe_step_scratch_from_manifest(
            &programs, false, topology.decode_rows, topology.prefill_rows, layout.qwen_kv, None, true, false,
        )?;
        Some(Fitq2DraftAdmission::NativeMtp(Fitq2DraftMemory {
            plan, workspace: *workspace, prefill_scratch,
        }))
    } else {
        external_drafter.as_ref().map(Fitq2DraftAdmission::ExternalDflash)
    };
    let admitted_caches = std::cell::RefCell::new(Vec::<(
        EncoderKind,
        Option<cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    )>::new());
    let (encoder, (mut memory_layout, fits, hints)) = place_tower(homes, text_only, vision, |encoder| {
        let admitted = super::solve_fitq2_memory_layout_with_swap(
            ctx.view,
            &catalog,
            &topology,
            &bank,
            &table,
            &staging,
            &resolved_layout,
            &manifest_path,
            ctx.options.spark_budget_bytes,
            Fitq2LiveSamples::default(),
            draft_admission,
            Some(encoder),
            &swap,
        )?;
        admitted_caches
            .borrow_mut()
            .push((encoder.kind.clone(), admitted.partial_expert_cache));
        Ok((admitted.memory_layout, admitted.fits, admitted.hints))
    })?;
    let partial_expert_cache = admitted_caches
        .into_inner()
        .into_iter()
        .rev()
        .find(|(kind, _)| *kind == encoder.kind)
        .and_then(|(_, cache)| cache);
    memory_layout.notes.push(format!("vision {:?}: {}; {} bytes admitted", encoder.kind, encoder.reason, encoder.admitted_bytes()));

    // Preserve target-only staging parity. The draft owns two independent
    // arenas, and opens its readers only after the target readers retire.
    let base_accounting = if let Some(cache) = &partial_expert_cache {
        super::partial_cache_resident_accounting(&staging, &catalog, cache)?
    } else {
        staging.accounting
    };
    let accounting = if let Some((draft, _)) = &mtp {
        base_accounting.with_sequential_load(&draft.accounting()?)?
    } else {
        base_accounting
    };
    let speculator = if native { Some("mtp") } else { external_drafter.as_ref().map(|_| "dflash2") };
    let active_sparks = if topology.has_spark_layers() { sparks } else { 0 };
    let mut unqualified_work_warnings = if layout.inventory {
        Vec::new()
    } else {
        (crate::plan::families::qwen4_moe::measured::ServingCell {
            config: &ctx.input.checkpoint().config,
            core: ctx.view.mode(),
            rtx,
            sparks: active_sparks,
            speculator: speculator.unwrap_or("off"),
            kv: layout.qwen_kv,
            fitq_prefill: bank.resolved_prefill.core,
            fitq_decode: topology.decode,
            vision: encoder.vision_on(),
        })
        .unmeasured()
    };
    if swap.boundary.is_enabled() {
        unqualified_work_warnings.push(super::expert_swap_unqualified_warning(
            swap.boundary,
            active_sparks,
        ));
    }

    Ok(Some(ExecutablePlan {
        runtime: RuntimeStatus::Serving,
        accounting,
        expert_tile_order: staging.tile_order,
        host_ledger: None,
        unqualified_work_warnings,
        memory_layout: Some(memory_layout),
        placement_supported: true,
        fits,
        hints,
        deployment: ExecutableDeployment {
            exl3_decode: Some(fitq_decode::Decision { decode: topology.decode, why_exact }),
            encoder: Some(encoder),
            ..qwen4_fitq2_deployment(
                &catalog,
                ctx.input.checkpoint(),
                resolved_prefill_shape.unit_rows,
                resolved_prefill_shape.waves,
                resolved_prefill_shape.span_rows,
                prefill_reserve_rows,
                onboard_layers,
                sparks,
                speculator,
            )
        },
    }))
}

/// Live post-program-load, pre-weight memory sample for one RTX coordinator rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2LiveRtxSample {
    /// Live allocatable free VRAM sampled after CUDA context creation and coordinator
    /// program module load, before any weight arena or KV allocation (`free_bytes <= total_bytes`).
    pub free_bytes: u64,
    /// Total physical allocatable VRAM on this rank (must match `layout.rtx_bytes[rank]`).
    pub total_bytes: u64,
    /// Already-tracked device allocations owned by this process at sample time
    /// (`memory_ledger::Space::Device`), excluded from untracked startup residency.
    pub tracked_bytes: u64,
    /// Measured bytes consumed by this process's `PreWeight` program module loads
    /// (`RuntimeInventory::measure`'s `module_bytes`). Pending unloaded native code is
    /// computed strictly from this process measurement (`code_allowance` minus
    /// `loaded_module_bytes.saturating_sub(tracked_bytes).min(occupied)`), never inferred
    /// from global VRAM occupancy so unrelated CUDA processes cannot mask unloaded code.
    pub loaded_module_bytes: u64,
}

impl Fitq2LiveRtxSample {
    /// Construct a live RTX sample carrying measured pre-weight loaded module bytes and
    /// already-tracked device allocations.
    pub const fn with_startup_measurements(
        free_bytes: u64,
        total_bytes: u64,
        tracked_bytes: u64,
        loaded_module_bytes: u64,
    ) -> Self {
        Self {
            free_bytes,
            total_bytes,
            tracked_bytes,
            loaded_module_bytes,
        }
    }
}

/// Live pre-weight memory sample for one Spark worker rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2LiveSparkSample {
    /// Live allocatable free memory sampled after worker startup / CUDA context bind,
    /// before expert weights load, reconciled to before the vision tower (`free_bytes <= total_bytes`).
    pub free_bytes: u64,
    /// Physical memory reported by this Spark rank.
    pub total_bytes: u64,
}

/// Optional live per-rank pre-weight memory samples supplied by live runtime admission to
/// [`solve_fitq2_memory_layout_with_live`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Fitq2LiveSamples<'a> {
    pub rtx: Option<&'a [Fitq2LiveRtxSample]>,
    pub spark: Option<&'a [Fitq2LiveSparkSample]>,
}

/// Modeled `(cuda_context_bytes, loaded_code_bytes)` for an SM120 Qwen4 MoE FITQ 2.0
/// coordinator rank before live sampling.
pub fn fitq2_rtx_modeled_startup_bytes(
    physical_bytes: u64,
    rtx_ranks: usize,
    rank: usize,
) -> (u64, u64) {
    let arch = ArchContext::coordinator(physical_bytes, None);
    let code = loaded_code_allowance("qwen4moe", "fp8", rtx_ranks == 2, rank as u8, &arch, None);
    (arch.context_bytes, code.bytes)
}

/// The combined cache geometry includes MTP KV payload. Add only its rounding
/// and the separate MTP-prefill record and pool page maps.
fn draft_pool_overhead(units: u64, unit_bytes: u64) -> Result<u64> {
    use cuteafd_loader_placement::placement::planner::sm120_request_backing;
    if units == 0 { return Ok(0); }
    let payload = units.checked_mul(unit_bytes).context("MTP KV size overflow")?;
    let mut extra = sm120_request_backing(payload)? - payload;
    for pages in [QWEN_UNIT_PAGES as u64, 1] {
        let bytes = units.checked_mul(pages * 4).context("MTP page map overflow")?;
        extra = extra.checked_add(sm120_request_backing(bytes.max(STEP_BUFFER_MINIMUM))?)
            .context("MTP KV backing overflow")?;
    }
    Ok(extra)
}

/// Construct the exact coordinator [`QwenHost`] owner geometry shared identically between
/// GPU solver portable driver-PTE pricing (`solve_fitq2_memory_layout_with_draft`) and live
/// coordinator host admission (`admit_fitq2_host_memory_with_sample`).
#[allow(clippy::too_many_arguments)]
pub fn build_fitq2_qwen_host(
    cfg: &Qwen4Config,
    topology: &Qwen4Fitq2Topology,
    memory: HostMemory,
    ple_row_bytes: Option<u64>,
    kv_format: cuteafd_core::GqaRowServingLayout,
    host_cache_bytes: Option<u64>,
    prefix_entries: u64,
    context_tokens: u64,
    concurrency: u64,
    native_mtp: bool,
) -> Result<QwenHost> {
    let waves = topology.prefill_waves.max(1);
    let unit_rows = u64::try_from(topology.bound_rows())?;
    let span_rows = u64::try_from(topology.prefill_rows)?
        .checked_mul(waves as u64)
        .context("Qwen4 MoE FITQ 2.0 prefill span rows overflow")?;
    let remote = topology.has_spark_layers();

    let (ple, table_reactor, ple_ids) = match ple_row_bytes.filter(|&b| b > 0 && !cfg.ple_layers.is_empty()) {
        Some(row_bytes) => (
            Some(
                PleHost::new_for_placement(
                    cfg,
                    unit_rows,
                    waves as u64,
                    row_bytes,
                    topology.decode_rows,
                    QWEN4_ENGRAM_DECODE_LANES,
                    false,
                )
                .map_err(|e| anyhow::anyhow!("FITQ 2.0 PLE host staging: {e}"))?,
            ),
            table_reactor_workspace_bytes(1) as u64,
            false,
        ),
        None => (None, 0, true),
    };

    let (bounds, mtp_upload) = UploadInputs {
        prefill_rows: topology.prefill_rows,
        waves,
        spark: remote,
        mtp: native_mtp,
        ple_ids,
        packed_decode_tables: packs_prefill(cfg.architecture, topology.rtx_ranks, remote, native_mtp),
    }
    .bounds_for_unit_prefill(cfg, topology.decode_rows, true)
    .map_err(|e| anyhow::anyhow!("FITQ 2.0 upload bounds: {e}"))?;

    let vocab = u64::try_from(cfg.vocab_size)?;
    let pinned_logits = pinned_logits_bytes_rows(topology.rtx_ranks, vocab, topology.decode_rows)
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 pinned logits: {e}"))?;
    let mtp_pinned_logits = mtp_pinned_logits_bytes(true, native_mtp, vocab)
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 MTP pinned logits: {e}"))?;
    let scoring_logits = scoring_logits_bytes_rows(span_rows, vocab, topology.decode_rows)
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 scoring logits: {e}"))?;

    let (prefix_quota_bytes, prefix_chunk_bytes) =
        if prefix_entries == 0 || host_cache_bytes == Some(0) {
            (0, 0)
        } else {
            if host_cache_bytes.is_none() {
                ensure!(
                    memory.total > 0,
                    "Qwen4 MoE FITQ 2.0 requires explicit host_memory for automatic host prefix sizing"
                );
            }
            let allow_rotated_i4mr =
                is_public_rht128_i4mr(topology.rtx_ranks, topology.spark_ranks, kv_format);
            let geometry = prefix_geometry_for_moe_rht128(
                cfg,
                cfg.layers,
                native_mtp,
                kv_format,
                allow_rotated_i4mr,
            )
            .map_err(|e| anyhow::anyhow!("FITQ 2.0 host prefix geometry: {e}"))?;
            prefix_quota(
                geometry,
                host_cache_bytes,
                context_tokens,
                concurrency,
                memory.total,
            )
            .map_err(|e| anyhow::anyhow!("FITQ 2.0 host prefix quota: {e}"))?
        };

    let spark = if remote {
        let decode_cap = decode_capacity(topology.decode_rows) as u64;
        let intake_rows = if waves == 1 {
            unit_rows
        } else {
            span_rows.max(decode_cap)
        };
        spark_host_transport(
            ExpertGeometry::QWEN4_MOE,
            1,
            topology.spark_ranks,
            false,
            true,
            true,
            unit_rows,
            intake_rows,
            waves as u64,
            None,
        )
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 Spark host transport: {e}"))?
    } else {
        [0; 3]
    };

    Ok(QwenHost {
        memory,
        ple,
        uploads: vec![bounds; topology.rtx_ranks],
        mtp_upload,
        pinned_logits,
        mtp_pinned_logits,
        scoring_logits,
        prefix_quota: prefix_quota_bytes,
        prefix_chunk: prefix_chunk_bytes,
        loaded_media_cache: 0,
        host_embedding: 0,
        table_reactor,
        preloaded_tables: 0,
        spark,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    solve_fitq2_memory_layout_with_live(
        catalog,
        topology,
        bank,
        table,
        staging,
        layout,
        manifest_path,
        spark_budget_fallback,
        Fitq2LiveSamples::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout_with_live(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
    live: Fitq2LiveSamples<'_>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    solve_fitq2_memory_layout_with_draft(
        catalog, topology, bank, table, staging, layout, manifest_path, spark_budget_fallback, live, None, None,
    )
}

/// Physical draft inputs from the mounted package and entry rank's selected programs.
#[derive(Clone, Copy)]
pub struct Fitq2DraftMemory<'a> {
    pub plan: &'a super::MtpNative,
    pub workspace: cuteafd_loader_placement::formats::fitq2::RtxWorkspace,
    pub prefill_scratch: (u64, u64),
}

/// Mutually exclusive drafter admission for Qwen4 MoE native FITQ 2.0:
/// - `ExternalDflash`: public external DFlash2 drafter on rank 0 (`MoeDrafter`, reusing the
///   exact shared `moe_plan.rs` + `CoreCharges::draft_requests` sizing without duplicate formulas).
/// - `NativeMtp`: private device-qualification bundled FITQ MTP draft (`Fitq2DraftMemory`).
#[derive(Clone, Copy)]
pub enum Fitq2DraftAdmission<'a> {
    ExternalDflash(&'a MoeDrafter),
    NativeMtp(Fitq2DraftMemory<'a>),
}

/// Solve Qwen4 MoE native FITQ 2.0 memory admission with an optional external DFlash2 drafter
/// or private native FITQ MTP draft, and with the vision tower on its card.
#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout_with_draft(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
    live: Fitq2LiveSamples<'_>,
    draft: Option<Fitq2DraftAdmission<'_>>,
    encoder: Option<&EncoderPlacement>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    let (memory_layout, fits, hints, _) = solve_fitq2_memory_layout_inner(
        catalog,
        topology,
        bank,
        table,
        staging,
        layout,
        manifest_path,
        spark_budget_fallback,
        live,
        draft,
        encoder,
        None,
    )?;
    Ok((memory_layout, fits, hints))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_fitq2_memory_layout_inner(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
    live: Fitq2LiveSamples<'_>,
    draft: Option<Fitq2DraftAdmission<'_>>,
    encoder: Option<&EncoderPlacement>,
    partial_cache: Option<&super::Fitq2PartialCacheContract>,
) -> Result<(
    MemoryLayout,
    bool,
    Vec<Hint>,
    Option<super::Qwen4PartialCacheFallback>,
)> {
    let native_mtp = match draft {
        Some(Fitq2DraftAdmission::NativeMtp(mtp)) => Some(mtp),
        _ => None,
    };
    let external_dflash = match draft {
        Some(Fitq2DraftAdmission::ExternalDflash(dflash)) => Some(dflash),
        _ => None,
    };
    let policy = MemoryPolicy::current();
    let cfg = &catalog.geometry;
    let rtx = topology.rtx_ranks;
    let tower = encoder.filter(|encoder| encoder.vision_on());
    if let Some(tower) = tower {
        validate_tower_home(tower, rtx, table.spark_ranks.len())?;
    }
    let sparks = topology.spark_ranks;
    let remote = topology.has_spark_layers();
    let split_cut = (rtx == 2).then_some(cfg.layers / 2);
    let owners = topology.layer_owners(None)?;
    let decode_cap = decode_capacity(topology.decode_rows);
    let bound_rows = topology.bound_rows();
    let waves = topology.prefill_waves.max(1);

    ensure!(
        layout.rtx_bytes.len() == rtx,
        "FITQ 2.0 layout RTX budget count ({}) != topology.rtx_ranks ({rtx})",
        layout.rtx_bytes.len()
    );
    if let Some(rtx_samples) = live.rtx {
        ensure!(
            rtx_samples.len() == rtx,
            "FITQ 2.0 live RTX sample count ({}) != topology.rtx_ranks ({rtx})",
            rtx_samples.len()
        );
    }
    if let Some(spark_samples) = live.spark {
        ensure!(
            spark_samples.len() == table.spark_ranks.len(),
            "FITQ 2.0 live Spark sample count ({}) != active Spark rank count ({})",
            spark_samples.len(),
            table.spark_ranks.len()
        );
    }

    let manifest_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(manifest_path)
            .with_context(|| format!("read {}", manifest_path.display()))?,
    )
    .with_context(|| format!("parse {}", manifest_path.display()))?;

    let geometry = |native: bool| if rtx == 1 {
        qwen_cache_geometry_rows_for_moe_rht128(
            cfg,
            cfg.layers,
            native,
            layout.qwen_kv,
            decode_cap,
            rtx,
            sparks,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 cache geometry: {e}"))
    } else if is_public_rht128_i4mr(rtx, sparks, layout.qwen_kv) {
        qwen_cache_geometry_placed_rows_bms_candidate(
            cfg,
            &owners,
            native,
            layout.qwen_kv,
            decode_cap,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 dual cache geometry: {e}"))
    } else {
        qwen_cache_geometry_placed_rows(
            cfg,
            &owners,
            native,
            layout.qwen_kv,
            decode_cap,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 dual cache geometry: {e}"))
    };

    let target = geometry(false)?;
    let combined = native_mtp.map(|_| geometry(true)).transpose()?;
    let cache_geom = combined.as_ref().unwrap_or(&target);
    let draft_unit = cache_geom.ranks[0].persistent_unit_bytes
        .checked_sub(target.ranks[0].persistent_unit_bytes)
        .context("FITQ 2.0 combined KV unit smaller than target unit")?;

    let sequences = layout.resolved_state_slots(cfg.family_id());
    if let Some(drafter) = external_dflash {
        ensure!(
            !drafter.has_warm_marks(),
            "Qwen4 MoE native FITQ 2.0 does not enable warm DFlash2 prefix rings"
        );
        let seq_usize = usize::try_from(sequences)
            .context("Qwen4 MoE FITQ 2.0 sequence count overflow")?;
        ensure!(
            drafter.context_slots >= seq_usize && drafter.sequences >= 1,
            "Qwen4 MoE FITQ 2.0 DFlash2 context slots ({}) below admitted sequences ({seq_usize})",
            drafter.context_slots
        );
        let expected_head_rows = draft_head_rows(
            drafter.block,
            u32::try_from(sequences).context("Qwen4 MoE FITQ 2.0 sequences overflow")?,
        )?;
        ensure!(
            bank.core_charges
                .draft_head
                .as_ref()
                .is_some_and(|head| head.rows == expected_head_rows)
                && !bank.draft_programs.is_empty(),
            "Qwen4 MoE FITQ 2.0 program bank was not verified for external DFlash2 \
             ({expected_head_rows} draft head rows)"
        );
    } else {
        ensure!(
            bank.core_charges.draft_head.is_none() && bank.draft_programs.is_empty(),
            "Qwen4 MoE FITQ 2.0 program bank carries external DFlash2 charges without an external drafter admission"
        );
    }
    let concurrency = layout.resolved_concurrency(cfg.family_id());
    let entries = layout.prefix_entries(cfg.family_id());
    let mark_stride: u64 = cache_geom
        .ranks
        .iter()
        .try_fold(0u64, |acc, rank| {
            acc.checked_add(rank.retained_mark_bytes)
                .context("FITQ 2.0 retained mark stride overflow")
        })?;
    // Derive portable pinned host backings directly from `QwenHost::components()` using the
    // exact same `Location::PINNED` (and non-view) predicate as `contract.rs::add_driver_page_tables`.
    // Never silently read live host RAM inside the solver; callers supply explicit `layout.host_memory`.
    let host_memory = match layout.host_memory {
        Some((total, available)) => HostMemory { total, available },
        None => HostMemory { total: 0, available: 0 },
    };
    let host_context = if layout.context_tokens > 0 {
        layout.context_tokens
    } else {
        catalog.max_position_embeddings
    };
    let qwen_host = build_fitq2_qwen_host(
        cfg,
        topology,
        host_memory,
        (catalog.ple_row_bytes > 0).then_some(catalog.ple_row_bytes),
        layout.qwen_kv,
        layout.host_cache_bytes,
        entries,
        host_context,
        concurrency,
        native_mtp.is_some(),
    )?;
    let host_cache_active = qwen_host.prefix_quota > 0;
    let retained_marks = if entries == 0 {
        0u64
    } else {
        layout.prefix_slots.unwrap_or_else(|| {
            cuteafd_core::prefix::mark_slots_with_host(
                concurrency,
                entries,
                mark_stride,
                layout.mimo_prefix_mark_bytes,
                host_cache_active,
            )
        })
    };
    let host_components = qwen_host
        .components(u64::MAX)
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 host components: {e}"))?;
    let host_pinned_curves: Vec<ByteCurve> = host_components
        .into_iter()
        .filter_map(|component| {
            let is_portable_pinned = match &component.kind {
                ComponentKind::Allocation { template, .. } => {
                    template.location == Location::PINNED && template.view.is_none()
                }
                ComponentKind::Sequential(group) => group
                    .members
                    .first()
                    .is_some_and(|member| member.location == Location::PINNED),
                ComponentKind::Allowance(allowance) => allowance.location == Location::PINNED,
                _ => false,
            };
            is_portable_pinned.then_some(component.bytes)
        })
        .collect();

    let mut extra_fixed_pinned_logical_pte = 0u64;
    let add_pinned_pte = |acc: &mut u64, bytes: u64| -> Result<()> {
        if bytes > 0 {
            *acc = acc
                .checked_add(driver_page_table_bytes(bytes))
                .context("FITQ 2.0 portable driver page table overflow")?;
        }
        Ok(())
    };
    // Shared `SelectorOwners` (device output on rank 0 + pinned landing + optional sampler).
    let selector_allocs = qwen4_moe_selector_allocations(topology.decode_rows, cfg.vocab_size)?;
    for alloc in &selector_allocs {
        if alloc.location == Location::PINNED && alloc.view.is_none() {
            add_pinned_pte(&mut extra_fixed_pinned_logical_pte, alloc.bytes)?;
        }
    }
    // `GdnBank` pinned commit staging (per coordinator rank, shared formula from `moe_plan.rs`).
    let gdn_commit_bytes = qwen4_moe_gdn_commit_bytes(topology.decode_rows)?;
    for _ in 0..rtx {
        add_pinned_pte(&mut extra_fixed_pinned_logical_pte, gdn_commit_bytes)?;
    }
    // External DFlash2 pinned landing and metadata upload staging (`GlmDflashPhysicalLayout`).
    if let Some(drafter) = external_dflash {
        for &pinned_bytes in drafter.pinned_requests() {
            add_pinned_pte(&mut extra_fixed_pinned_logical_pte, pinned_bytes)?;
        }
    }
    let mut partial_masked_delta = 0u64;
    if let Some(pc) = partial_cache {
        ensure!(
            rtx == 1 && remote,
            "Qwen4 MoE FITQ 2.0 partial expert cache requires 1 RTX coordinator GPU and active Sparks"
        );
        ensure!(
            pc.pinned_layers == topology.onboard_layers,
            "Qwen4 MoE FITQ 2.0 partial expert cache pinned_layers ({}) != topology.onboard_layers ({})",
            pc.pinned_layers,
            topology.onboard_layers
        );
        let masked_delta = super::masked_spark_route_staging_delta(
            bound_rows,
            cfg.topk,
            cfg.hidden,
            waves,
        )?;
        partial_masked_delta = masked_delta;
        add_pinned_pte(&mut extra_fixed_pinned_logical_pte, masked_delta)?;
        if let Some(online) = &pc.online {
            add_pinned_pte(&mut extra_fixed_pinned_logical_pte, online.lane_meta_stage_bytes)?;
            add_pinned_pte(&mut extra_fixed_pinned_logical_pte, online.pull_words_bytes)?;
        }
    }

    // Shared 2-RTX residual hop layout, TP2/terminal peer exchange, and Spark intake owners.
    let hop_layout = if rtx == 2 {
        Some(qwen4_moe_hop_layout(cfg, &owners, bound_rows as u64)?)
    } else {
        None
    };
    let tp2_owners = if rtx == 2 {
        Some(qwen4_moe_tp2_owners(
            cfg,
            topology.onboard_layers > 0,
            bound_rows as u64,
            4,
        )?)
    } else {
        None
    };
    let spark_intake = if remote {
        Some(qwen4_moe_spark_intake_owner(
            waves as u64,
            bound_rows as u64,
            sparks as u64,
            cfg.hidden as u64,
        )?)
    } else {
        None
    };

    let bms_prefill_shape = if layout.qwen_kv.bms_layout().is_some() {
        Some(
            UnitPrefillShape {
                unit_rows: topology.prefill_rows as u64,
                waves: waves as u64,
            }
            .validate()
            .context("FITQ 2.0 BMS prefill shape")?,
        )
    } else {
        None
    };

    let core_format = catalog.core_format_label();
    let graph_key = QwenGraphShapeKey::resolve(rtx, remote);
    let gpu_reserve_items = reserve::gpu_item(cfg.family_id());

    struct RankSolveData {
        fixed_items: Vec<MemoryItem>,
        fixed_total: u64,
        cap: u64,
        fixed_device_requests: Vec<u64>,
        full_layers: u64,
        target_kv_unit_bytes: u64,
        target_pool_meta_unit_bytes: u64,
        live_sample: Option<Fitq2LiveRtxSample>,
    }

    let mut rtx_data: Vec<RankSolveData> = Vec::with_capacity(rtx);
    let mut hints = Vec::new();
    let mut fits = true;
    let mut rtx_shortfall: Option<String> = None;
    let mut spark_shortfall: Option<String> = None;
    let mut host_shortfall: Option<String> = None;

    for rank in 0..rtx {
        let physical = layout.rtx_bytes[rank];
        let effective_cap = policy.gpu_cap_bytes(physical);
        let arch = ArchContext::coordinator(physical, None);
        let code_allowance =
            loaded_code_allowance("qwen4moe", "fp8", rtx == 2, rank as u8, &arch, None);
        let rtx_mem = &table.rtx_ranks[rank];
        let rank_geom = &cache_geom.ranks[rank];
        let target_rank = &target.ranks[rank];
        let live_sample = live.rtx.map(|samples| samples[rank]);

        let full_layers = owners
            .iter()
            .zip(&cfg.attention)
            .filter(|(&r, &a)| r == rank && a == Qwen4Attention::Full)
            .count() as u64;
        let has_ple = cfg.ple_layers.iter().any(|&layer| owners[layer] == rank);
        let mapped_ple_row_bytes =
            (has_ple && catalog.ple_row_bytes > 0).then_some(catalog.ple_row_bytes);
        let ple_fp8 = mapped_ple_row_bytes.map(|row_bytes| row_bytes == (cfg.ple_dim / cfg.ple_rows()) as u64);

        let mut items = Vec::new();
        let mut device_requests: Vec<u64> = Vec::new();
        let push_req = |reqs: &mut Vec<u64>, bytes: u64| {
            if bytes > 0 {
                reqs.push(bytes);
            }
        };

        if let Some(sample) = live_sample {
            ensure!(
                sample.total_bytes == physical,
                "FITQ 2.0 RTX rank {rank} live sample total ({}) != layout physical ({physical})",
                sample.total_bytes
            );
            ensure!(
                sample.free_bytes <= sample.total_bytes,
                "FITQ 2.0 RTX rank {rank} live sample free ({}) exceeds total ({})",
                sample.free_bytes,
                sample.total_bytes
            );
            let occupied = sample.total_bytes - sample.free_bytes;
            // `occupied` already includes our CUDA context, any loaded program modules,
            // already-tracked startup allocations, and any external CUDA processes on this
            // rank. Charge `occupied` once (avoiding double-charging resident startup bytes)
            // plus only the remaining pending native code measured against this process's
            // `loaded_module_bytes` (never inferred from global `occupied`).
            let module_only = sample
                .loaded_module_bytes
                .saturating_sub(sample.tracked_bytes)
                .min(occupied);
            let pending_code = code_allowance.pending(
                arch.context_bytes.saturating_add(module_only),
                arch.context_bytes,
            );
            items.push(MemoryItem::new(
                Category::Runtime,
                // Reconciliation moves pre-primary static sidecars out of this
                // shared owner before charging their named weights, KV and workspace.
                "sampled baseline",
                "post-program-load sample",
                occupied,
                Basis::Exact,
            ));
            if pending_code > 0 {
                items.push(MemoryItem::new(
                    Category::Runtime,
                    "pending native code",
                    "qwen4moe-fitq2",
                    pending_code,
                    Basis::Calibrated,
                ));
            }
            items.extend(gpu_reserve_items.iter().cloned());
        } else {
            items.push(MemoryItem::new(
                Category::Runtime,
                "CUDA context",
                "sm_120",
                arch.context_bytes,
                Basis::Calibrated,
            ));
            items.extend(gpu_reserve_items.iter().cloned());
            items.push(MemoryItem::new(
                Category::Runtime,
                "loaded native code",
                "qwen4moe-fitq2",
                code_allowance.bytes,
                Basis::Calibrated,
            ));
        }

        let dense_bytes = rtx_mem.core.weight_arena.bytes() as u64;
        items.push(MemoryItem::new(
            Category::Weights,
            "FITQ2 dense core weight arena",
            core_format.clone(),
            dense_bytes,
            Basis::Exact,
        ));
        push_req(&mut device_requests, dense_bytes);

        if rtx_mem.exact_weight_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Weights,
                "FITQ2 exact checkpoint tensors",
                "exact",
                rtx_mem.exact_weight_bytes,
                Basis::Exact,
            ));
            push_req(&mut device_requests, rtx_mem.exact_weight_bytes);
        }

        if let Some(pc) = partial_cache.filter(|_| rank == 0) {
            if let Some(arena) = &pc.arena_layout {
                let bytes = arena.bytes() as u64;
                items.push(MemoryItem::new(
                    Category::Experts,
                    cuteafd_core::expert_cache::OWNER_CACHE_ARENA,
                    format!("fitq2-{}", rtx_mem.partition.layout_name),
                    bytes,
                    Basis::Exact,
                ));
                push_req(&mut device_requests, bytes);
            }
            if pc.card_workspace[0] > 0 {
                items.push(MemoryItem::new(
                    Category::Experts,
                    "FITQ2 RTX routed scratch",
                    pc.rtx_routed_policy.label(),
                    pc.card_workspace[0],
                    Basis::Exact,
                ));
            }
            for &bytes in &pc.card_scratch {
                push_req(&mut device_requests, bytes);
            }
            if pc.card_workspace[1] > 0 {
                items.push(MemoryItem::new(
                    Category::Experts,
                    "FITQ2 RTX routed output",
                    "fp32",
                    pc.card_workspace[1],
                    Basis::Exact,
                ));
                push_req(&mut device_requests, pc.card_workspace[1]);
            }
            if pc.split.bitset_bytes > 0 {
                items.push(MemoryItem::new(
                    Category::Workspace,
                    cuteafd_core::expert_cache::OWNER_LANE_META,
                    "residency-bitsets",
                    pc.split.bitset_bytes,
                    Basis::Exact,
                ));
                push_req(&mut device_requests, pc.split.bitset_bytes);
            }
            let split_work_total = pc
                .split
                .split_rtx_ids_bytes
                .checked_add(pc.split.split_cold_masks_bytes)
                .and_then(|v| v.checked_add(pc.split.split_hot_shared_bytes))
                .context("FITQ 2.0 partial split work overflow")?;
            if split_work_total > 0 {
                items.push(MemoryItem::new(
                    Category::Workspace,
                    cuteafd_core::expert_cache::OWNER_SPLIT_WORK,
                    format!("m{}", topology.decode_rows),
                    split_work_total,
                    Basis::Exact,
                ));
                push_req(&mut device_requests, pc.split.split_rtx_ids_bytes);
                push_req(&mut device_requests, pc.split.split_cold_masks_bytes);
                push_req(&mut device_requests, pc.split.split_hot_shared_bytes);
            }
            if let Some(online) = &pc.online {
                if online.pull_area_raw_bytes > 0 {
                    items.push(MemoryItem::new(
                        Category::Experts,
                        cuteafd_core::expert_cache::OWNER_PULL_AREA,
                        format!("k_stage={}", online.k_stage),
                        online.pull_area_raw_bytes,
                        Basis::Exact,
                    ));
                    push_req(&mut device_requests, online.pull_area_raw_bytes);
                }
            }
        } else {
            rtx_mem.append_routed_items(&mut items);
            if let Some(arena) = &rtx_mem.routed_arena {
                push_req(&mut device_requests, arena.bytes() as u64);
            }
            for &bytes in &rtx_mem.routed_workspace_requests {
                push_req(&mut device_requests, bytes);
            }
            if let Some(ws) = rtx_mem.routed_workspace {
                push_req(&mut device_requests, ws.requests[1] as u64);
            }
        }

        items.push(MemoryItem::new(
            Category::Workspace,
            "FITQ2 compact-core decode stages",
            "bf16",
            rtx_mem.core.decode_stage_bytes,
            Basis::Exact,
        ));
        items.push(MemoryItem::new(
            Category::Workspace,
            "FITQ2 compact-core prefill stages",
            "bf16",
            rtx_mem.core.prefill_stage_bytes,
            Basis::Exact,
        ));

        // Add exact dense trellis projection & LM-head scratch from `CoreCharges` (excluding
        // `*.stage.*` which are already charged above), while recording ALL physical requests
        // (decode stages, prefill stages, projection scratch, and head scratch) for SM120
        // granularity.
        let core_requests = bank.core_charges.ranks[rank].requests()?;
        let mut proj_scratch_bytes = 0u64;
        for (name, bytes) in core_requests {
            push_req(&mut device_requests, bytes);
            if !name.contains(".stage.") {
                proj_scratch_bytes = proj_scratch_bytes
                    .checked_add(bytes)
                    .context("FITQ 2.0 trellis projection scratch overflow")?;
            }
        }
        if proj_scratch_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Workspace,
                "FITQ2 dense trellis projection scratch",
                core_format.clone(),
                proj_scratch_bytes,
                Basis::Exact,
            ));
        }

        // Fail-closed step workspace scratch over the single shared runtime program list
        // (`workspace_scratch_programs` + `workspace_index_topk_program`).
        let (dec_scratch, dec_topk) = qwen4_moe_step_scratch_from_manifest(
            &manifest_json,
            true,
            decode_cap,
            decode_cap,
            layout.qwen_kv,
            ple_fp8,
            false,
            true,
        )?;
        let (pre_scratch, pre_topk) = qwen4_moe_step_scratch_from_manifest(
            &manifest_json,
            false,
            decode_cap,
            topology.prefill_rows,
            layout.qwen_kv,
            ple_fp8,
            false,
            true,
        )?;
        let decode_step_reqs = qwen_step_workspace_requests(
            cfg,
            decode_cap as u64,
            1,
            true,
            0,
            mapped_ple_row_bytes,
            dec_scratch,
            dec_topk,
        );
        let prefill_step_reqs = qwen_step_workspace_requests(
            cfg,
            topology.prefill_rows as u64,
            waves as u64,
            false,
            0,
            mapped_ple_row_bytes,
            pre_scratch,
            pre_topk,
        );
        items.push(MemoryItem::new(
            Category::Workspace,
            "decode step workspace",
            "gdn-gqa",
            decode_step_reqs.non_table_bytes(),
            Basis::Exact,
        ));
        for bytes in decode_step_reqs.non_table_requests() {
            push_req(&mut device_requests, bytes);
        }
        items.push(MemoryItem::new(
            Category::Workspace,
            "prefill step workspace",
            format!("{waves}x{}", topology.prefill_rows),
            prefill_step_reqs.non_table_bytes(),
            Basis::Exact,
        ));
        for bytes in prefill_step_reqs.non_table_requests() {
            push_req(&mut device_requests, bytes);
        }

        // Shared `SelectorOwners` device allocations on this rank (`shared/token-out` on rank 0).
        for alloc in &selector_allocs {
            if matches!(
                alloc.location,
                Location {
                    device: Device::Coordinator(gpu),
                    domain: Domain::Device,
                } if usize::from(gpu) == rank
            ) && alloc.bytes > 0
            {
                items.push(MemoryItem::new(
                    alloc.category,
                    alloc.group.clone(),
                    format!("m{decode_cap}"),
                    alloc.bytes,
                    Basis::Exact,
                ));
                push_req(&mut device_requests, alloc.bytes);
            }
        }

        // Coordinator RTX 0 Spark intake return planes (shared helper from `moe_plan.rs`).
        if rank == 0 {
            if let Some(intake) = &spark_intake {
                if intake.bytes > 0 {
                    items.push(MemoryItem::new(
                        intake.category,
                        intake.group,
                        format!("{sparks} ranks"),
                        intake.bytes,
                        Basis::Exact,
                    ));
                    for &bytes in &intake.requests {
                        push_req(&mut device_requests, bytes);
                    }
                }
            }
        }

        // Dual RTX residual hops and local routed TP2 / terminal peer exchange (shared helpers).
        if let Some(hops) = &hop_layout {
            let recv_total: u64 = hops.receive[rank].iter().copied().sum();
            if recv_total > 0 {
                items.push(MemoryItem::new(
                    Category::Transport,
                    "residual hops",
                    "tp2",
                    recv_total,
                    Basis::Exact,
                ));
                for &bytes in &hops.receive[rank] {
                    push_req(&mut device_requests, bytes);
                }
            }
            if hops.control_bytes > 0 {
                items.push(MemoryItem::new(
                    Category::Transport,
                    "residual hop control",
                    "tp2",
                    hops.control_bytes,
                    Basis::Exact,
                ));
                push_req(&mut device_requests, hops.control_bytes);
            }
        }
        if let Some(tp2) = &tp2_owners {
            match tp2 {
                Qwen4MoeTp2Owners::Local(demands) => {
                    for demand in demands.iter().filter(|d| usize::from(d.gpu) == rank) {
                        let each = demand.bytes / demand.copies;
                        if demand.bytes > 0 {
                            items.push(MemoryItem::new(
                                demand.category,
                                demand.group.clone(),
                                "tp2",
                                demand.bytes,
                                Basis::Exact,
                            ));
                            for _ in 0..demand.copies {
                                push_req(&mut device_requests, each);
                            }
                        }
                    }
                }
                Qwen4MoeTp2Owners::Terminal(owners) => {
                    for alloc in owners {
                        if matches!(
                            alloc.location,
                            Location {
                                device: Device::Coordinator(gpu),
                                domain: Domain::Device,
                            } if usize::from(gpu) == rank
                        ) && alloc.bytes > 0
                        {
                            items.push(MemoryItem::new(
                                alloc.category,
                                alloc.group.clone(),
                                "tp2",
                                alloc.bytes,
                                Basis::Exact,
                            ));
                            push_req(&mut device_requests, alloc.bytes);
                        }
                    }
                }
            }
        }

        // Optional BMS KV owners (shared helper from `moe_plan.rs`).
        if let Some(prefill_shape) = bms_prefill_shape {
            if let Some(bms) = qwen4_moe_bms_rank_owners(
                cfg,
                &owners,
                rank,
                sequences as usize,
                topology.prefill_rows,
                prefill_shape,
                topology.decode_rows,
                layout.qwen_kv,
            )? {
                for (_, group, cat, bytes) in bms.device {
                    if bytes > 0 {
                        items.push(MemoryItem::new(cat, group, "bms", bytes, Basis::Exact));
                        push_req(&mut device_requests, bytes);
                    }
                }
                if bms.rht128_bytes > 0 {
                    items.push(MemoryItem::new(
                        Category::Tables,
                        cuteafd_core::RHT128_SIGN_TABLES_OWNER,
                        "rht128",
                        bms.rht128_bytes,
                        Basis::Exact,
                    ));
                    push_req(&mut device_requests, bms.rht128_bytes);
                }
                for (_, _, bytes) in bms.pinned_uploads {
                    add_pinned_pte(&mut extra_fixed_pinned_logical_pte, bytes)?;
                }
            }
        }

        if let Some(tower) = tower.filter(|tower| tower.kind == EncoderKind::Rtx { gpu: rank }) {
            let (buffers, blas) = rtx_planned_vision(tower, rank, rtx)?;
            for buffer in buffers {
                push_req(&mut device_requests, buffer.bytes);
                items.push(MemoryItem::new(buffer.category, buffer.group, "vision", buffer.bytes, Basis::Exact));
            }
            items.extend(blas.into_iter().map(|owner|
                MemoryItem::new(Category::Runtime, owner.source, "vision", owner.bytes, Basis::Calibrated)));
        }

        let active_state = sequences
            .checked_mul(target_rank.active_state_per_sequence_bytes)
            .and_then(|v| v.checked_add(target_rank.fixed_state_bytes))
            .context("FITQ 2.0 active sequence state overflow")?;
        if active_state > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GDN/PLE active sequence state",
                format!("{sequences} slots"),
                active_state,
                Basis::Exact,
            ));
        }
        if rank_geom.speculative_replay_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GDN/PLE replay workspace",
                format!("m{decode_cap}"),
                rank_geom.speculative_replay_bytes,
                Basis::Exact,
            ));
        }
        // Individual physical state/replay/commit allocations via shared `moe_plan.rs` helper.
        let state_reqs =
            qwen4_moe_rank_state_requests(cfg, &owners, rank, sequences, topology.decode_rows)?;
        for bytes in state_reqs
            .sequence_state
            .into_iter()
            .chain(state_reqs.state_replay)
            .chain([target_rank.fixed_state_bytes])
        {
            push_req(&mut device_requests, bytes);
        }

        if retained_marks > 0 && rank_geom.retained_mark_bytes > 0 {
            let mark_bytes = retained_marks
                .checked_mul(rank_geom.retained_mark_bytes)
                .context("FITQ 2.0 prefix mark arena overflow")?;
            items.push(MemoryItem::new(
                Category::Prefix,
                "prefix mark arena",
                format!("{retained_marks} marks"),
                mark_bytes,
                Basis::Exact,
            ));
            push_req(&mut device_requests, mark_bytes);
        }

        // SM120 driver stream slabs for this rank's peak live CUDA streams.
        let stream_peak = rank_stream_peak_with_prefix_and_draft(
            topology.mount_mode,
            has_ple,
            entries > 0,
            host_cache_active,
            rank == 0 && external_dflash.is_some_and(MoeDrafter::push_mount),
        ) + u64::from(rank == 0 && partial_cache.is_some_and(|pc| pc.online.is_some()));
        let stream_slab_bytes = cuda_stream_slab_bytes(stream_peak)
            .map_err(|e| anyhow::anyhow!("FITQ 2.0 driver stream slabs: {e}"))?;
        if stream_slab_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Runtime,
                "driver stream slabs",
                format!("{stream_peak} peak live streams, sm_120"),
                stream_slab_bytes,
                Basis::Calibrated,
            ));
        }

        if layout.decode_graphs {
            let reserve_graph = qwen4_moe_resolve_reserve_for_cut(graph_key, rank, split_cut)
                .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 graph reserve: {e}"))?;
            items.push(
                MemoryItem::new(
                    Category::Runtime,
                    cuteafd_loader_placement::placement::graph_reserve::source(&format!(
                        "qwen4moe.graphs.rtx{rank}"
                    )),
                    reserve_graph.source,
                    reserve_graph.bytes,
                    Basis::Calibrated,
                )
                .with_lifetime(ItemLifetime::PostReadyReserve),
            );
        }

        if let Some(drafter) = external_dflash.filter(|_| rank == 0) {
            let draft_head_reqs = bank.core_charges.draft_requests()?;
            ensure!(
                !draft_head_reqs.is_empty(),
                "Qwen4 MoE FITQ 2.0 external DFlash2 requires admitted compact-core draft head scratch \
                 (verify program bank with Fitq2ExternalDraftBank)"
            );
            let mut draft_head_total = 0u64;
            for (_, bytes) in &draft_head_reqs {
                draft_head_total = draft_head_total
                    .checked_add(*bytes)
                    .context("FITQ 2.0 compact core draft head bytes overflow")?;
                push_req(&mut device_requests, *bytes);
            }
            if draft_head_total > 0 {
                items.push(MemoryItem::new(
                    Category::Drafter,
                    "compact core draft head",
                    core_format.clone(),
                    draft_head_total,
                    Basis::Exact,
                ));
            }
            for (suffix, group, requests) in drafter.owners() {
                let total = requests.iter().try_fold(0u64, |sum, &bytes| {
                    sum.checked_add(bytes)
                        .context("FITQ 2.0 DFlash2 owner bytes overflow")
                })?;
                if total > 0 {
                    let format = if suffix == "state" {
                        layout.draft_kv_cache.label().to_owned()
                    } else {
                        "bf16".to_owned()
                    };
                    items.push(MemoryItem::new(
                        Category::Drafter,
                        group,
                        format,
                        total,
                        Basis::Exact,
                    ));
                }
                for bytes in requests {
                    push_req(&mut device_requests, bytes);
                }
            }
        }

        if let Some(Fitq2DraftMemory { plan, workspace, prefill_scratch }) = native_mtp.filter(|_| rank == 0) {
            use crate::serving_capacity::QWEN_MTP_INDEX_TAIL_BYTES;
            use cuteafd_loader_placement::placement::planner::independent_backing_slack;
            let draft_programs = topology.routed_programs(plan.programs, Policy::Exact);
            ensure!(
                plan.geometry() == cfg && workspace.rows == bound_rows
                    && workspace.policy == draft_programs && workspace.requests.iter().all(|&n| n > 0),
                "FITQ 2.0 MTP admission differs from the target or TP1 workspace"
            );
            let rows = topology.prefill_rows as u64;
            let step = qwen_step_workspace_requests(
                cfg, rows, 1, false, 0, None, prefill_scratch.0, prefill_scratch.1,
            );
            // The target workspace already owns all planes except the retained terminal rows.
            let terminal = rows.checked_mul(waves as u64)
                .and_then(|n| n.checked_mul(cfg.hc_width() as u64 * 2))
                .context("MTP terminal streams overflow")?;
            let mut requests = step.non_table_requests();
            let [first, second] = workspace.requests.map(|n| n as u64);
            items.push(MemoryItem::new(Category::Workspace, "MTP prefill workspace",
                "unit", step.non_table_bytes(), Basis::Exact));
            let state = rank_geom.active_state_per_sequence_bytes
                .checked_sub(target_rank.active_state_per_sequence_bytes)
                .context("FITQ 2.0 combined per-sequence state smaller than target state")?
                .checked_mul(sequences)
                .context("MTP sequence state overflow")?;
            let tails = QWEN_MTP_INDEX_TAIL_BYTES.checked_mul(sequences).context("MTP index overflow")?;
            let stash = state.checked_sub(tails).context("MTP index tails exceed state")?;
            let drafts = rank_geom.fixed_state_bytes
                .checked_sub(target_rank.fixed_state_bytes)
                .context("FITQ 2.0 combined fixed state smaller than target state")?;
            for (category, group, bytes) in [
                (Category::Weights, "MTP core arena", plan.arena().bytes() as u64),
                (Category::Weights, "MTP routed arena", plan.expert_arena().bytes() as u64),
                (Category::Workspace, "MTP routed workspace 0", first),
                (Category::Workspace, "MTP routed workspace 1", second),
                (Category::Workspace, "MTP terminal streams", terminal),
                (Category::Kv, "MTP stash", stash),
                (Category::Kv, "MTP index tails", tails),
                (Category::Workspace, "MTP deferred draft IDs", drafts),
            ] {
                items.push(MemoryItem::new(category, group, "rank zero", bytes, Basis::Exact));
                requests.push(bytes);
            }
            items.push(MemoryItem::new(Category::Runtime, "MTP independent backing tails",
                "sm_120", independent_backing_slack(requests)?, Basis::Calibrated));
        }

        let fixed_total = items
            .iter()
            .try_fold(0u64, |sum, i| sum.checked_add(i.bytes))
            .context("FITQ 2.0 fixed memory overflow")?;
        if full_layers > 0 {
            ensure!(
                target_rank.persistent_unit_bytes % full_layers == 0,
                "FITQ 2.0 RTX rank {rank} persistent KV unit ({}) not divisible by {full_layers} full layers",
                target_rank.persistent_unit_bytes
            );
        }

        rtx_data.push(RankSolveData {
            fixed_items: items,
            fixed_total,
            cap: effective_cap,
            fixed_device_requests: device_requests,
            full_layers,
            target_kv_unit_bytes: target_rank.persistent_unit_bytes,
            target_pool_meta_unit_bytes: target_rank.pool_metadata_unit_bytes,
            live_sample,
        });
    }

    // Shared `StepTableBytes` page maps + `QwenHost::components()` portable PTEs + shared
    // `allocation_granularity_forecast` used identically inside binary search AND final ledger.
    let page_map_requests = |units: u64| -> Result<[u64; 4]> {
        qwen4_moe_step_page_map_requests(topology.decode_rows, units)
    };

    let portable_page_tables_at = |units: u64| -> Result<u64> {
        let mut logical = extra_fixed_pinned_logical_pte;
        let u = units.max(1);
        for curve in &host_pinned_curves {
            let bytes = curve
                .at(u)
                .map_err(|e| anyhow::anyhow!("FITQ 2.0 pinned host curve: {e}"))?;
            if bytes > 0 {
                logical = logical
                    .checked_add(driver_page_table_bytes(bytes))
                    .context("FITQ 2.0 portable driver page table overflow")?;
            }
        }
        portable_table_bytes(logical)
            .map_err(|e| anyhow::anyhow!("FITQ 2.0 portable driver page tables: {e}"))
    };

    let rank_device_requests_at = |rd: &RankSolveData, units: u64| -> Result<Vec<u64>> {
        let maps = page_map_requests(units)?;
        let mut requests = Vec::with_capacity(
            rd.fixed_device_requests.len() + maps.len() + rd.full_layers as usize + 1,
        );
        requests.extend_from_slice(&rd.fixed_device_requests);
        requests.extend(maps);
        if units > 0 {
            if rd.full_layers > 0 {
                let per_layer = units
                    .checked_mul(rd.target_kv_unit_bytes / rd.full_layers)
                    .context("FITQ 2.0 per-layer KV arena overflow")?;
                if per_layer > 0 {
                    for _ in 0..rd.full_layers {
                        requests.push(per_layer);
                    }
                }
            }
            if rd.target_pool_meta_unit_bytes > 0 {
                let meta = units
                    .checked_mul(rd.target_pool_meta_unit_bytes)
                    .context("FITQ 2.0 pool metadata overflow")?;
                if meta > 0 {
                    requests.push(meta);
                }
            }
        }
        Ok(requests)
    };

    // Total charged bytes on `rank` at `units` pool units; monotonically non-decreasing in `units`.
    let total_rtx_bytes_at = |rank: usize, units: u64| -> Result<u64> {
        let rd = &rtx_data[rank];
        let maps: u64 = page_map_requests(units)?.into_iter().sum();
        let target_kv = units
            .checked_mul(
                rd.target_kv_unit_bytes
                    .checked_add(rd.target_pool_meta_unit_bytes)
                    .context("FITQ 2.0 target KV unit overflow")?,
            )
            .context("FITQ 2.0 target KV pool overflow")?;
        let draft_kv = if rank == 0 && native_mtp.is_some() {
            let payload = units
                .checked_mul(draft_unit)
                .context("FITQ 2.0 draft KV pool overflow")?;
            let overhead = draft_pool_overhead(units, draft_unit)?;
            payload
                .checked_add(overhead)
                .context("FITQ 2.0 draft KV total overflow")?
        } else {
            0
        };
        let all_requests = rank_device_requests_at(rd, units)?;
        let gran = if all_requests.is_empty() {
            0
        } else {
            allocation_granularity_forecast(&all_requests)
                .map_err(|e| anyhow::anyhow!("FITQ 2.0 SM120 allocation granularity: {e}"))?
        };
        let pte = portable_page_tables_at(units)?;
        rd.fixed_total
            .checked_add(maps)
            .and_then(|v| v.checked_add(target_kv))
            .and_then(|v| v.checked_add(draft_kv))
            .and_then(|v| v.checked_add(gran))
            .and_then(|v| v.checked_add(pte))
            .context("FITQ 2.0 total RTX memory overflow")
    };

    for (rank, rd) in rtx_data.iter().enumerate() {
        let zero_used = total_rtx_bytes_at(rank, 0)?;
        if zero_used > rd.cap {
            fits = false;
            let what = match rd.live_sample {
                Some(s) => format!(
                    "Qwen4 MoE FITQ 2.0 RTX rank {rank} requires {zero_used} bytes \
                     (including {} bytes pre-weight occupied VRAM; live free {} / {} bytes) \
                     > capacity {} bytes",
                    s.total_bytes - s.free_bytes,
                    s.free_bytes,
                    s.total_bytes,
                    rd.cap,
                ),
                None => format!(
                    "Qwen4 MoE FITQ 2.0 RTX rank {rank} fixed weights/workspaces require {zero_used} \
                     bytes > capacity {} bytes",
                    rd.cap,
                ),
            };
            rtx_shortfall.get_or_insert_with(|| what.clone());
            hints.push(Hint {
                what,
                how: "Free VRAM from other CUDA processes, use larger RTX memory, add a second \
                      RTX GPU, or offload routed experts to 1/2/4/8 Sparks."
                    .into(),
            });
        }
    }

    // Solve GQA KV record pool across all RTX coordinator ranks via exact monotonic binary search.
    let unit_rows = QWEN_UNIT_ROWS as u64;
    let map_slope = qwen4_moe_step_page_map_slope(topology.decode_rows)?;
    let rank_linear_floor = |rank: usize, rd: &RankSolveData| -> u64 {
        rd.target_kv_unit_bytes
            .saturating_add(rd.target_pool_meta_unit_bytes)
            .saturating_add(if rank == 0 && native_mtp.is_some() { draft_unit } else { 0 })
            .saturating_add(map_slope)
    };
    let mut max_units = u64::MAX;
    for (rank, rd) in rtx_data.iter().enumerate() {
        let zero_used = total_rtx_bytes_at(rank, 0)?;
        if zero_used > rd.cap {
            max_units = 0;
            break;
        }
        let linear_floor = rank_linear_floor(rank, rd);
        let mut hi = if linear_floor > 0 {
            rd.cap.saturating_sub(rd.fixed_total) / linear_floor
        } else {
            0
        };
        let mut lo = 0u64;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if total_rtx_bytes_at(rank, mid)? <= rd.cap {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        max_units = max_units.min(lo);
    }
    if max_units == u64::MAX {
        max_units = 0;
    }

    // Resolve shared KV pool bounds via `cuteafd_loader_placement::placement::prepare_pool`
    // (`DEFAULT_GPU_KV_TOKENS = 2 << 20` layout target, `KV_MIN_TOKENS` default
    // `min(max_context, AGENTIC_FLOOR_TOKENS, target)`, unbounded growth into remaining free
    // RTX memory unless `KV_MAX_TOKENS` is set, and strict rounded pinning for explicit
    // `POOL_TOKENS`).
    let context = PlanContext::resolve(
        catalog.max_position_embeddings,
        (layout.context_tokens > 0).then_some(layout.context_tokens),
    );
    let mut pool_facts = PoolFacts::new(context, layout.pool_tokens, unit_rows);
    pool_facts.target = layout.target_pool_tokens.filter(|&t| t > 0);
    for (rank, rd) in rtx_data.iter().enumerate() {
        let linear_floor = rank_linear_floor(rank, rd);
        if linear_floor > 0 {
            pool_facts.memory.push(PoolMemory {
                available_bytes: rd.cap,
                bytes_per_unit: linear_floor,
            });
        }
    }
    let pool_policy = prepare_pool(pool_facts)
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 KV pool policy: {e}"))?;

    let chosen_units = if let Some(requested_tokens) = pool_policy.requested() {
        if let Err(err) = pool_policy.validate_explicit() {
            fits = false;
            hints.push(Hint {
                what: format!(
                    "Qwen4 MoE FITQ 2.0 pinned KV pool ({requested_tokens} tokens) cannot hold \
                     requested context ({} tokens): {err}",
                    context.required()
                ),
                how: "Raise --pool-tokens to at least --context-tokens or lower --context-tokens."
                    .into(),
            });
            requested_tokens.div_ceil(unit_rows).min(max_units)
        } else {
            let req_units = pool_policy.wanted_units();
            if req_units > max_units {
                fits = false;
                let raw = pool_policy.raw_requested().unwrap_or(requested_tokens);
                let what = format!(
                    "Qwen4 MoE FITQ 2.0 pinned KV pool ({raw} tokens / {req_units} units) \
                     exceeds available RTX capacity ({max_units} units)"
                );
                rtx_shortfall.get_or_insert_with(|| what.clone());
                hints.push(Hint {
                    what,
                    how: "Lower --pool-tokens or offload routed experts to Sparks.".into(),
                });
                max_units
            } else {
                req_units
            }
        }
    } else {
        max_units.min(pool_policy.max_units())
    };

    let pool_tokens = chosen_units
        .checked_mul(unit_rows)
        .context("FITQ 2.0 KV pool token count overflow")?;
    if pool_policy.requested().is_none() && fits {
        let floor_tokens = pool_policy.floor();
        let minimum_units = floor_tokens.div_ceil(unit_rows);
        if chosen_units < minimum_units {
            fits = false;
            let what = if context.required() > 0 && pool_tokens < context.required() {
                format!(
                    "Qwen4 MoE FITQ 2.0 available KV pool ({pool_tokens} tokens) cannot hold \
                     requested context ({} tokens)",
                    context.required()
                )
            } else {
                format!(
                    "Qwen4 MoE FITQ 2.0 available KV pool ({pool_tokens} tokens) is below \
                     KV_MIN_TOKENS ({floor_tokens} tokens)"
                )
            };
            rtx_shortfall.get_or_insert_with(|| what.clone());
            hints.push(Hint {
                what,
                how: "Lower KV_MIN_TOKENS / --context-tokens, free RTX VRAM, or offload routed \
                      experts to Sparks."
                    .into(),
            });
        }
    }
    if chosen_units == 0 && fits {
        fits = false;
        let what = "Qwen4 MoE FITQ 2.0 leaves zero room for GQA KV pool on RTX".to_owned();
        rtx_shortfall.get_or_insert_with(|| what.clone());
        hints.push(Hint {
            what,
            how: "Add RTX memory or offload routed experts to 1/2/4/8 Sparks.".into(),
        });
    }

    let chosen_page_maps = page_map_requests(chosen_units)?;
    let chosen_page_map_total: u64 = chosen_page_maps.iter().copied().sum();
    let chosen_pte_bytes = portable_page_tables_at(chosen_units)?;

    let mut devices = Vec::with_capacity(rtx + sparks);
    for (rank, mut rd) in rtx_data.into_iter().enumerate() {
        let mut items = std::mem::take(&mut rd.fixed_items);
        items.push(MemoryItem::new(
            Category::Workspace,
            "step workspace page maps",
            format!("m{decode_cap}+prefill"),
            chosen_page_map_total,
            Basis::Exact,
        ));
        let target_kv_bytes = chosen_units
            .checked_mul(
                rd.target_kv_unit_bytes
                    .checked_add(rd.target_pool_meta_unit_bytes)
                    .context("FITQ 2.0 target KV unit overflow")?,
            )
            .context("FITQ 2.0 KV pool byte overflow")?;
        let draft_bytes = if rank == 0 && native_mtp.is_some() {
            chosen_units
                .checked_mul(draft_unit)
                .context("FITQ 2.0 draft KV pool overflow")?
        } else {
            0
        };
        if draft_bytes > 0 {
            items.push(MemoryItem::new(Category::Kv, "MTP KV record pool",
                layout.qwen_kv.to_string(), draft_bytes, Basis::Exact));
            items.push(MemoryItem::new(Category::Kv, "MTP prefill maps and KV backing tail",
                "sm_120", draft_pool_overhead(chosen_units, draft_unit)?, Basis::Calibrated));
        }
        if target_kv_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GQA KV record pool",
                layout.qwen_kv.to_string(),
                target_kv_bytes,
                Basis::Exact,
            ));
        }
        let all_requests = rank_device_requests_at(&rd, chosen_units)?;
        if !all_requests.is_empty() {
            let gran_bytes = allocation_granularity_forecast(&all_requests)
                .map_err(|e| anyhow::anyhow!("FITQ 2.0 SM120 allocation granularity: {e}"))?;
            if gran_bytes > 0 {
                items.push(MemoryItem::new(
                    Category::Runtime,
                    ALLOCATION_GRANULARITY_GROUP,
                    "sm_120",
                    gran_bytes,
                    Basis::Estimated,
                ));
            }
        }
        if chosen_pte_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Runtime,
                DRIVER_PAGE_TABLES_GROUP,
                "SM120 portable pinned host mappings",
                chosen_pte_bytes,
                Basis::Calibrated,
            ));
        }

        let dev = DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: rd.cap,
            worker_budget_bytes: 0,
            items,
            kv_tokens: pool_tokens,
        };
        ensure!(
            dev.items
                .iter()
                .all(|i| !i.group.eq_ignore_ascii_case("other")),
            "FITQ 2.0 RTX rank {rank} emitted forbidden 'other' item"
        );
        devices.push(dev);
    }

    // Price Spark ranks with exact `#1061` arenas, execution owners, RDMA, process resident, and reserve.
    let spark_reserve = reserve::spark();
    for (rank, spark_mem) in table.spark_ranks.iter().enumerate() {
        let raw_cap = layout.spark_capacity(rank);
        let physical = if raw_cap > 0 {
            raw_cap
        } else {
            spark_budget_fallback.unwrap_or(0)
        };
        let effective_cap = match policy.spark_cap {
            Some(cap) if cap == 0 || cap > physical => {
                fits = false;
                let what = format!(
                    "SPARK_MEMORY_CAP ({cap}) exceeds Spark rank {rank} physical capacity ({physical})"
                );
                spark_shortfall.get_or_insert_with(|| what.clone());
                hints.push(Hint {
                    what,
                    how: "Set SPARK_MEMORY_CAP within physical Spark memory.".into(),
                });
                physical
            }
            Some(cap) => cap,
            None => physical,
        };
        let mut items = spark_mem.memory_items();
        let online_spark_extra = if let Some(online) = partial_cache.and_then(|pc| pc.online.as_ref()) {
            if online.spark_export_arena_bytes > 0 {
                items.push(MemoryItem::new(
                    Category::Experts,
                    cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT,
                    "fitq2-online-export",
                    online.spark_export_arena_bytes,
                    Basis::Exact,
                ));
            }
            if online.spark_export_reg_bytes > 0 {
                items.push(MemoryItem::new(
                    Category::Transport,
                    cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
                    "fitq2-online-export-mr",
                    online.spark_export_reg_bytes,
                    Basis::Exact,
                ));
            }
            online
                .spark_export_arena_bytes
                .checked_add(online.spark_export_reg_bytes)
                .context("FITQ 2.0 online Spark export byte overflow")?
        } else {
            0
        };
        // The worker loads its tower before the experts. The live baseline is
        // reconciled to before media, so price it once at every peak.
        let vision_bytes = if let Some(tower) = tower.filter(|tower| tower.spark_ranks().contains(&rank)) {
            let (buffers, blas) = spark_vision_owners(tower, rank)?;
            let start = items.len();
            items.extend(buffers.into_iter().map(|buffer|
                MemoryItem::new(buffer.category, buffer.group, "vision", buffer.bytes, Basis::Exact)));
            items.extend(blas.into_iter().map(|owner|
                MemoryItem::new(Category::Runtime, owner.source, "vision", owner.bytes, Basis::Calibrated)));
            items[start..].iter().map(|item| item.bytes).sum::<u64>()
        } else { 0 };
        let live_spark_sample = live.spark.map(|samples| samples[rank]);
        let resident_baseline_bytes = if let Some(sample) = live_spark_sample {
            ensure!(
                sample.total_bytes == physical,
                "FITQ 2.0 Spark rank {rank} live sample total ({}) != layout physical ({physical})",
                sample.total_bytes
            );
            ensure!(
                sample.free_bytes <= sample.total_bytes,
                "FITQ 2.0 Spark rank {rank} live sample free ({}) exceeds total ({})",
                sample.free_bytes,
                sample.total_bytes
            );
            let occupied = sample.total_bytes - sample.free_bytes;
            // Replace the modeled worker-resident estimate with the live pre-weight occupied
            // sample so already-resident worker/context bytes are not double-charged while
            // external processes on the Spark reduce the effective budget honestly.
            items.retain(|item| item.group != SPARK_WORKER_PROCESS_RESIDENT_GROUP);
            items.push(MemoryItem {
                category: Category::Runtime,
                group: "pre-weight occupied Spark memory".into(),
                format: "post-context sample".into(),
                bytes: occupied,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            });
            occupied
        } else {
            spark_mem.process_resident_bytes
        };
        if spark_reserve > 0 {
            items.push(
                MemoryItem::new(
                    Category::Reserved,
                    "SPARK_RESERVE",
                    "",
                    spark_reserve,
                    Basis::Formula,
                )
                .with_lifetime(ItemLifetime::PostReadyReserve),
            );
        }
        let serving_total: u64 = items.iter().map(|i| i.bytes).sum();
        let load_peak_total = (spark_mem.weight_arena.bytes() as u64)
            .checked_add(spark_mem.driver_page_table_bytes)
            .and_then(|v| v.checked_add(spark_mem.load_staging_bytes))
            .and_then(|v| v.checked_add(resident_baseline_bytes))
            .and_then(|v| v.checked_add(vision_bytes))
            .and_then(|v| v.checked_add(online_spark_extra))
            .and_then(|v| v.checked_add(spark_reserve))
            .context("FITQ 2.0 Spark load peak overflow")?;
        let spark_staging_transient = staging
            .spark_accounting
            .get(rank)
            .with_context(|| format!("missing FITQ 2.0 Spark rank {rank} staging accounting"))?
            .peak_transient_staging_bytes;
        let staging_peak_total = (spark_mem.weight_arena.bytes() as u64)
            .checked_add(spark_mem.driver_page_table_bytes)
            .and_then(|v| v.checked_add(spark_staging_transient))
            .and_then(|v| v.checked_add(resident_baseline_bytes))
            .and_then(|v| v.checked_add(vision_bytes))
            .and_then(|v| v.checked_add(online_spark_extra))
            .and_then(|v| v.checked_add(spark_reserve))
            .context("FITQ 2.0 Spark staging peak overflow")?;
        let peak_need = serving_total.max(load_peak_total).max(staging_peak_total);
        if peak_need > effective_cap {
            fits = false;
            let what = format!(
                "Qwen4 MoE FITQ 2.0 Spark rank {rank} ({}) requires {peak_need} bytes \
                 (serving {serving_total}, load peak {load_peak_total}, #1061 transient peak {spark_staging_transient}) \
                 > budget {effective_cap} bytes",
                spark_mem.partition.layout_name
            );
            spark_shortfall.get_or_insert_with(|| what.clone());
            hints.push(Hint {
                what,
                how: "Use more Spark ranks (1, 2, 4, or 8) or increase Spark memory budget.".into(),
            });
        }
        let dev = DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: effective_cap,
            worker_budget_bytes: effective_cap,
            items,
            kv_tokens: 0,
        };
        ensure!(
            dev.items
                .iter()
                .all(|i| !i.group.eq_ignore_ascii_case("other")),
            "FITQ 2.0 Spark rank {rank} emitted forbidden 'other' item"
        );
        devices.push(dev);
    }

    if let Some(pc) = partial_cache {
        if let Some(what) = check_fitq2_partial_cache_host_budget(
            &qwen_host,
            host_memory,
            staging,
            pc,
            partial_masked_delta,
            chosen_units.max(1),
            native_mtp,
            external_dflash,
        )? {
            fits = false;
            host_shortfall.get_or_insert_with(|| what.clone());
            hints.push(Hint {
                what,
                how: "Free coordinator host RAM or keep whole-layer placement (EXPERT_SWAP_BOUNDARY=off)."
                    .into(),
            });
        }
    }

    let mut staging_peak = staging.accounting.peak_transient_staging_bytes;
    let draft_note = match draft {
        Some(Fitq2DraftAdmission::ExternalDflash(drafter)) => format!(
            "; dflash2 {} bytes (draft kv {})",
            drafter.bytes(),
            layout.draft_kv_cache
        ),
        Some(Fitq2DraftAdmission::NativeMtp(mtp)) => {
            for (_, bytes) in mtp.plan.staging_bytes()? {
                staging_peak = staging_peak.max(bytes);
            }
            format!("; native FITQ MTP ({}, rtx-tp1)", super::package_name(mtp.plan.programs.bits()))
        }
        None => String::new(),
    };
    let routed_note = match catalog.routed {
        Fitq2RoutedPrograms::Paired(pair) => format!("pair {pair:?}"),
        Fitq2RoutedPrograms::Slots(slots) => format!("slot class {}", slots.class.name()),
    };
    let notes = vec![format!(
        "Qwen4 MoE native FITQ 2.0 ({}, {}, {}): pool {} tokens; {} of {} routed layers on RTX; \
         prefill {} x {} rows; kv {}{}; #1061 transient peak {} bytes",
        catalog.package_name(),
        routed_note,
        core_format,
        pool_tokens,
        topology.onboard_layers,
        topology.total_layers,
        topology.prefill_waves,
        topology.prefill_rows,
        layout.qwen_kv,
        draft_note,
        staging_peak
    )];

    let shortfall = if !fits {
        if let Some(detail) = host_shortfall {
            Some(super::Qwen4PartialCacheFallback::HostOrOtherShortfall { detail })
        } else if let Some(detail) = spark_shortfall {
            Some(super::Qwen4PartialCacheFallback::SparkCapacityShortfall { detail })
        } else if let Some(detail) = rtx_shortfall {
            Some(super::Qwen4PartialCacheFallback::CardVramShortfall { detail })
        } else {
            Some(super::Qwen4PartialCacheFallback::HostOrOtherShortfall {
                detail: hints
                    .iter()
                    .map(|h| h.what.as_str())
                    .collect::<Vec<_>>()
                    .join("; "),
            })
        }
    } else {
        None
    };

    Ok((
        MemoryLayout {
            devices,
            pool_tokens,
            waste: Vec::new(),
            notes,
        },
        fits,
        hints,
        shortfall,
    ))
}

/// Phase-aware coordinator host-memory check for `#1576` partial/online expert cache selection:
/// charges the full `QwenHost` components, transient load staging (including partial layers),
/// pinned `spark/masked-route-staging`, optional online pinned `experts/lane-meta-stage` and
/// `experts/pull-words`, and active drafter host allocations against `qwen_host.budget("qwen4_moe")`
/// so tight host RAM falls back cleanly to whole-layer `pass1` during cache selection instead of
/// aborting later at startup.
#[allow(clippy::too_many_arguments)]
fn check_fitq2_partial_cache_host_budget(
    qwen_host: &QwenHost,
    host_memory: HostMemory,
    staging: &Qwen4Fitq2StagingPlan,
    partial_cache: &super::Fitq2PartialCacheContract,
    masked_delta: u64,
    pool_units: u64,
    native_mtp: Option<Fitq2DraftMemory<'_>>,
    external_dflash: Option<&MoeDrafter>,
) -> Result<Option<String>> {
    use cuteafd_loader_placement::placement::planner::{
        assess, Allocation, Facts, Lifetime, Phase, PhaseOrder, Sequential,
    };
    if host_memory.total == 0 {
        return Ok(None);
    }
    let host_budget = qwen_host
        .budget("qwen4_moe")
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 partial cache host budget: {e}"))?;
    if let Err(err) = host_budget.available() {
        return Ok(Some(format!(
            "Qwen4 MoE native FITQ 2.0 coordinator host memory below reserve (available {} / total {}, reserve {}): {err}",
            host_memory.available, host_memory.total, host_budget.headroom
        )));
    }
    let mut facts = Facts {
        phase_order: PhaseOrder::TARGET_THEN_DRAFT,
        resident_weights: Vec::new(),
        allocations: Vec::new(),
        deferred: Vec::new(),
        sequential: Vec::new(),
        reservations: Vec::new(),
        allowances: Vec::new(),
        driver_page_tables: Vec::new(),
        allocation_granularity: Vec::new(),
    };
    for component in qwen_host
        .components(pool_units)
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 partial cache host components: {e}"))?
    {
        let bytes = component
            .bytes
            .at(pool_units)
            .map_err(|e| anyhow::anyhow!("FITQ 2.0 partial cache host component bytes: {e}"))?;
        match component.kind {
            ComponentKind::Allocation {
                mut template,
                deferred,
                ..
            } => {
                template.bytes = bytes;
                if deferred {
                    facts.deferred.push(template);
                } else {
                    facts.allocations.push(template);
                }
            }
            ComponentKind::Allowance(mut allowance)
            | ComponentKind::PhysicalAllowance(mut allowance) => {
                allowance.bytes = bytes;
                facts.allowances.push(allowance);
            }
            ComponentKind::Reservation(mut reservation) => {
                reservation.bytes = bytes;
                facts.reservations.push(reservation);
            }
            other => bail!(
                "unexpected QwenHost component kind during FITQ 2.0 partial cache host check: {other:?}"
            ),
        }
    }
    let load_staging_peak_bytes = staging
        .rtx_accounting
        .iter()
        .map(|a| a.peak_transient_staging_bytes)
        .max()
        .unwrap_or(0)
        .max(partial_cache.partial_transient_peak_bytes);
    if load_staging_peak_bytes > 0 {
        facts.allocations.push(Allocation::buffer(
            "qwen.host.fitq2.load_staging",
            Location::HOST,
            load_staging_peak_bytes,
            Lifetime {
                first: Phase::Load,
                last: Phase::Load,
            },
            Category::Staging,
            "staging/fitq2-load",
        ));
    }
    if masked_delta > 0 {
        facts.allocations.push(Allocation::buffer(
            "qwen.host.fitq2.spark_masked_staging",
            Location::PINNED,
            masked_delta,
            Lifetime {
                first: Phase::Load,
                last: Phase::Growth,
            },
            Category::Transport,
            "spark/masked-route-staging",
        ));
    }
    if let Some(online) = &partial_cache.online {
        if online.lane_meta_stage_bytes > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.expert_cache.lane_meta_stage",
                Location::PINNED,
                online.lane_meta_stage_bytes,
                Lifetime {
                    first: Phase::Load,
                    last: Phase::Growth,
                },
                Category::Staging,
                cuteafd_core::expert_cache::OWNER_LANE_META_STAGE,
            ));
        }
        if online.pull_words_bytes > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.expert_cache.pull_words",
                Location::PINNED,
                online.pull_words_bytes,
                Lifetime {
                    first: Phase::Load,
                    last: Phase::Growth,
                },
                Category::Transport,
                cuteafd_core::expert_cache::OWNER_PULL_WORDS,
            ));
        }
    }
    if let Some(mtp) = native_mtp {
        let members: Vec<Allocation> = mtp
            .plan
            .staging_bytes()?
            .into_iter()
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(name, bytes)| {
                Allocation::buffer(
                    format!("qwen.host.fitq2.mtp.{name}"),
                    Location::HOST,
                    bytes,
                    Lifetime {
                        first: Phase::DraftLoad,
                        last: Phase::DraftLoad,
                    },
                    Category::Staging,
                    "staging/fitq2-draft",
                )
            })
            .collect();
        if !members.is_empty() {
            facts.sequential.push(Sequential {
                id: "qwen.host.fitq2.mtp".into(),
                members,
            });
        }
    }
    if let Some(drafter) = external_dflash {
        let draft_life = Lifetime {
            first: Phase::DraftLoad,
            last: Phase::Growth,
        };
        let prefetch_bytes = u64::try_from(drafter.arena.bytes())?;
        if prefetch_bytes > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.dflash2.prefetch",
                Location::HOST,
                prefetch_bytes,
                Lifetime {
                    first: Phase::DraftLoad,
                    last: Phase::DraftLoad,
                },
                Category::Staging,
                "staging/fitq2-dflash2-load",
            ));
        }
        if drafter.host_bytes() > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.dflash2.host",
                Location::HOST,
                drafter.host_bytes(),
                draft_life,
                Category::Drafter,
                "dflash2/host",
            ));
        }
        let pinned_bytes = drafter.pinned_requests().iter().try_fold(0u64, |sum, &b| {
            sum.checked_add(b)
                .context("Qwen4 MoE FITQ 2.0 DFlash2 pinned host bytes overflow")
        })?;
        if pinned_bytes > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.dflash2.pinned",
                Location::PINNED,
                pinned_bytes,
                draft_life,
                Category::Drafter,
                "dflash2/pinned",
            ));
        }
    }
    let assessment = assess(&facts, &[host_budget])
        .map_err(|e| anyhow::anyhow!("FITQ 2.0 partial cache host assessment: {e}"))?;
    if !assessment.over_budget.is_empty() {
        let details: Vec<String> = assessment
            .over_budget
            .iter()
            .map(ToString::to_string)
            .collect();
        return Ok(Some(format!(
            "Qwen4 MoE native FITQ 2.0 coordinator host budget refused partial/online expert cache: {}",
            details.join("; ")
        )));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::fitq2::{
        test_fixture::{
            install_fitq2_program_bank, install_fitq2_program_bank_for_core,
            write_compact_qwen4_fitq2_patterned_snapshot, write_qwen4_fitq2_snapshot,
            write_qwen4_fitq2_snapshot_with_mtp, MtpFixtureCore, Qwen4Fitq2FixtureSpec,
        },
        verify_program_bank, verify_program_bank_with_draft, QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_4BPW_PAIR,
        QWEN4_FITQ2_FLAT_3P5_PAIR,
    };
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q4K6};
    use cuteafd_loader_placement::plan::checkpoint::CoreView;
    use cuteafd_loader_plan::plan::{
        family::Family,
        testing::SimulatedHost,
        ExpertPlacement, PlanInput, PlanOptions, PlanReport,
    };

    fn make_layout_options(
        rtx_bytes: Vec<u64>,
        spark_bytes: u64,
        manifest: Option<PathBuf>,
    ) -> LayoutOptions {
        let mut layout = SimulatedHost::raptor().layout();
        layout.rtx_bytes = rtx_bytes;
        layout.spark_bytes = spark_bytes;
        layout.spark_rank_bytes = vec![spark_bytes; 8];
        layout.workspace_manifest = manifest;
        layout.fitq_prefill = Request::Auto;
        layout.native_mtp_layers = 0;
        layout
    }

    fn mtp_layout(manifest: &std::path::Path, ranks: usize) -> LayoutOptions {
        let mut layout = make_layout_options(vec![SimulatedHost::raptor().gpu_bytes; ranks], 0, Some(manifest.into()));
        layout.native_mtp_layers = 2;
        layout.fitq_prefill = Request::Exact;
        layout.fitq_decode = fitq_decode::Request::EXACT;
        layout.context_tokens = 32768;
        layout.pool_tokens = Some(32768);
        layout.decode_graphs = false;
        layout.concurrency = 1;
        layout.state_slots = Some(1);
        layout.mimo_prefix_entries = 0;
        layout.host_cache_bytes = Some(0);
        layout
    }

    fn mtp_report(input: &PlanInput, layout: &LayoutOptions) -> Result<PlanReport> {
        let options = PlanOptions {
            layout: Some(layout.clone()),
            fitq_decode: layout.fitq_decode,
            inventory_host_memory: Some(SimulatedHost::raptor().host_ram),
            ..Default::default()
        };
        Ok(input.plan_spark_count(&options, 0, Some(0))?)
    }

    fn check_mtp_memory(input: &PlanInput, layout: &LayoutOptions) -> Result<MtpNative> {
        let target = mtp_report(input, &LayoutOptions { native_mtp_layers: 0, ..layout.clone() })?;
        assert!(target.executable(), "{:?}", target.hints);
        let report = mtp_report(input, layout)?;
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(!report.executable() && !report.wip_launchable() && !report.fits);
        assert!(!report.placement_supported);
        assert_eq!(report.speculator, Some("mtp"), "{:?}", report.hints);
        assert!(report.hints.iter().any(|h| h.what.contains("memory plan only")), "{:?}", report.hints);
        let memory = report.memory_layout.context("missing FITQ MTP memory plan")?;
        assert_eq!(memory.pool_tokens, 32768);
        assert_eq!(memory.devices.len(), layout.rtx_bytes.len());
        for other in &memory.devices[1..] {
            assert!(!other.items.iter().any(|item| item.group.starts_with("MTP ")));
        }
        let entry = &memory.devices[0];
        assert_eq!(entry.index, 0);
        assert!(entry.used_bytes() <= entry.capacity_bytes);
        let bytes = |group: &str| -> u64 {
            let rows = entry.items.iter().filter(|i| i.group == group).collect::<Vec<_>>();
            assert_eq!(rows.len(), 1, "{group}");
            assert!(rows[0].bytes > 0, "{group}");
            rows[0].bytes
        };
        let inventory = report.fitq2.context("missing FITQ inventory")?;
        let order = inventory.expert_tile_order.context("missing tile order")?;
        let view = input.checkpoint().view.as_ref().context("missing FITQ view")?;
        let draft = MtpNative::plan(view, MtpNativeFormat::Fq6, order, 0)?;
        let core = bytes("MTP core arena");
        let routed = bytes("MTP routed arena");
        assert_eq!(core, draft.arena().bytes() as u64);
        assert_eq!(routed, draft.expert_arena().bytes() as u64);
        let weights = core + routed;
        let workspace = [bytes("MTP routed workspace 0"), bytes("MTP routed workspace 1")];
        let kv = bytes("MTP KV record pool");
        let acc = inventory.resident_accounting.unwrap();
        let base = target.fitq2.unwrap().resident_accounting.unwrap();
        let mtp = draft.accounting()?;
        mtp.validate()?;
        assert_eq!((mtp.total_resident_bytes, mtp.other_bytes), (weights, 0));
        let peak = draft.staging_bytes()?.into_iter().map(|(_, bytes)| bytes).max().unwrap();
        assert_eq!(mtp.peak_transient_staging_bytes, peak);
        acc.validate()?;
        assert_eq!(acc.other_bytes, 0);
        assert_eq!(acc.peak_transient_staging_bytes, base.peak_transient_staging_bytes.max(peak));
        assert_eq!(acc.total_resident_bytes, base.total_resident_bytes + weights);
        assert!(acc.exact_bytes > base.exact_bytes);
        assert!(acc.dense_matrix_bytes.total()? > base.dense_matrix_bytes.total()?);
        assert!(acc.routed_matrix_bytes.total()? > base.routed_matrix_bytes.total()?);
        eprintln!("MTP weights {weights}, routed workspace {workspace:?}, KV {kv}");
        Ok(draft)
    }

    #[test]
    #[ignore = "requires CUTEAFD_QWEN4_FITQ_MTP_SNAPSHOT and CUTEAFD_QWEN4_FITQ_MTP_MANIFEST"]
    fn fitq2_mtp_plans_real_snapshot_without_authorizing_launch() -> Result<()> {
        let root = PathBuf::from(std::env::var("CUTEAFD_QWEN4_FITQ_MTP_SNAPSHOT")?);
        let manifest = PathBuf::from(std::env::var("CUTEAFD_QWEN4_FITQ_MTP_MANIFEST")?);
        let input = PlanInput::open_with_families(&root, crate::FAMILIES)?;
        check_mtp_memory(&input, &mtp_layout(&manifest, 1))?;
        Ok(())
    }

    #[test]
    fn fitq2_mtp_plans_whole_draft_on_rank_zero_without_authorizing_launch() -> Result<()> {
        use crate::families::qwen4::fitq2::test_fixture::install_fitq2_slot_program_bank;
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75},
            fitq2::slots::SlotClass,
        };
        let order = ExpertTileOrder::InputMajor;
        let slots = [FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        let kit = tempfile::tempdir()?;
        install_fitq2_slot_program_bank(kit.path(), SlotClass::L, order)?;
        let manifest = install_fitq2_program_bank(kit.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?;
        let spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        for core in [MtpFixtureCore::Fq6WithBf16Feedback, MtpFixtureCore::Fq6] {
            for codes in [QWEN4_FITQ2_3BPW_PAIR.as_slice(), slots.as_slice()] {
                let snap = tempfile::tempdir()?;
                write_qwen4_fitq2_snapshot_with_mtp(snap.path(), &spec, Some((core, codes)))?;
                let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;
                for ranks in [1, 2] {
                    let mut draft = check_mtp_memory(&input, &mtp_layout(&manifest, ranks))?;
                    assert_eq!(draft.split_feedback(), core == MtpFixtureCore::Fq6);
                    assert_eq!(draft.programs.pair(), (codes.len() == 2).then_some(QWEN4_FITQ2_3BPW_PAIR));
                    assert_eq!(draft.routed.tiers.len(), codes.len());
                    draft.routed.arena_bytes += 1;
                    assert!(draft.accounting().is_err());
                }
            }
        }
        Ok(())
    }

    fn mtp_refusal<'a>(report: &'a PlanReport, reason: &str) -> &'a Hint {
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(!report.executable() && !report.wip_launchable() && !report.fits);
        assert!(!report.placement_supported && report.memory_layout.is_none());
        report.hints.iter().find(|h| h.what.contains(reason))
            .unwrap_or_else(|| panic!("missing {reason} in {:?}", report.hints))
    }

    #[test]
    fn fitq2_mtp_refuses_complete_legacy_bf16_core() -> Result<()> {
        let snap = tempfile::tempdir()?;
        let spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        write_qwen4_fitq2_snapshot_with_mtp(snap.path(), &spec, Some((MtpFixtureCore::Bf16, &spec.routed_codes)))?;
        let kit = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(kit.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?;
        let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;
        let view = input.checkpoint().view.as_ref().context("missing FITQ view")?;
        let legacy = MtpNative::plan(view, MtpNativeFormat::Bf16, ExpertTileOrder::InputMajor, 0)?;
        assert!(legacy.accounting().is_err());
        let layout = mtp_layout(&manifest, 1);
        let report = mtp_report(&input, &layout)?;
        let hint = mtp_refusal(&report, "missing fq6 MTP projection");
        assert!(hint.how.contains("fq6 MTP checkpoint") && !hint.how.contains("exl3/"));
        Ok(())
    }

    #[test]
    fn fitq2_mtp_tp2_requires_tp1_and_jointly_resolves_int8_decode() -> Result<()> {
        use crate::families::qwen4::fitq2::{
            package_name, test_fixture::{add_int8_decode_experts, add_int8_decode_programs},
        };
        let snap = tempfile::tempdir()?;
        let (target_pair, draft_pair) = (QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_4BPW_PAIR);
        let spec = Qwen4Fitq2FixtureSpec::for_pair(target_pair);
        let draft = (MtpFixtureCore::Fq6WithBf16Feedback, draft_pair.as_slice());
        write_qwen4_fitq2_snapshot_with_mtp(snap.path(), &spec, Some(draft))?;
        let kit = tempfile::tempdir()?;
        install_fitq2_program_bank(kit.path(), draft_pair, true, false, 1, true)?;
        let manifest = install_fitq2_program_bank(kit.path(), target_pair, true, false, 1, true)?;
        add_int8_decode_programs(&manifest, target_pair)?;
        add_int8_decode_experts(&manifest, draft_pair)?;
        let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;
        let mut layout = mtp_layout(&manifest, 2);
        let mut bad = layout.clone();
        bad.qwen_kv = cuteafd_core::GqaRowServingLayout::I4m;
        mtp_refusal(&mtp_report(&input, &bad)?, "requires non-BMS KV");
        bad = layout.clone();
        bad.native_mtp_layers = FITQ2_DECODE_ROWS;
        mtp_refusal(&mtp_report(&input, &bad)?, "depth below decode capacity");

        layout.fitq_decode = fitq_decode::Request::INT8;
        let both = mtp_report(&input, &layout)?;
        assert!(both.memory_layout.is_some(), "{:?}", both.hints);
        assert!(both.exl3_decode.unwrap().decode.int8());

        // Remove a single TP1 export. The complete TP2 target still permits int8.
        let draft_path = format!("exl3/{}/rtx-tp1", package_name(&draft_pair));
        let tp1 = kit.path().join(&draft_path);
        std::fs::remove_file(tp1.join("m1-a8-decode/v41_exl3.json"))?;
        let reason = "missing FITQ MTP routed int8 decode program";
        let explicit = mtp_report(&input, &layout)?;
        let hint = mtp_refusal(&explicit, reason);
        assert!(hint.what.contains("rtx-tp1/m1-a8-decode") && hint.what.contains("EXL3_DECODE"));
        layout.fitq_decode = fitq_decode::Request::AUTO;
        let auto = mtp_report(&input, &layout)?;
        assert!(mtp_refusal(&auto, reason).what.contains("only some of the INT8 decode programs"));
        layout.fitq_decode = fitq_decode::Request::EXACT;
        assert!(mtp_report(&input, &layout)?.memory_layout.is_some());

        std::fs::remove_dir_all(tp1)?;
        let target = mtp_report(&input, &LayoutOptions { native_mtp_layers: 0, ..layout.clone() })?;
        assert!(target.executable(), "{:?}", target.hints);
        let missing = mtp_report(&input, &layout)?;
        assert!(mtp_refusal(&missing, &draft_path).how.contains(&draft_path));
        Ok(())
    }

    #[test]
    fn indexed_routed_staging_equals_shared_1061_plan_routed_layer_staging() -> Result<()> {
        for (label, spec) in [
            ("split fq2p5+fq3p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR)),
            ("split fq3p5+fq4p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR)),
            ("flat fq3p5", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5)),
            ("fq2p5+fq3p5 beside a flat fq3p5 layer", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
                s.layer_routed_codes.insert(1, vec![FITQ_Q2K3P5]);
                s
            }),
            ("fused fq4+fq6", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
                s.fused_gate_up = true;
                s
            }),
        ] {
            let dir = tempfile::tempdir()?;
            let (cfg, _) =
                write_compact_qwen4_fitq2_patterned_snapshot(dir.path(), 2, 4, 2, &spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open_with_config(&view, cfg)?;
            let manifest = view.fitq2().unwrap();
            let index = index_routed_records(manifest, catalog.geometry.layers)?;
            // 1. RTX ranks (`spark = false`): 1x Whole and 2x TP2 match `plan_routed_layer_staging_ep`.
            for (rtx, tile_order) in [
                (1usize, ExpertTileOrder::InputMajor),
                (2, ExpertTileOrder::N64Major),
            ] {
                let topo = Qwen4Fitq2Topology::new(
                    rtx,
                    0,
                    catalog.geometry.layers,
                    catalog.geometry.layers,
                    2048,
                    1,
                    64,
                    MountMode::DirectMount,
                )?;
                for rank in 0..rtx {
                    let part = topo.rtx_partition(&catalog.geometry, rank)?;
                    for layer in 0..catalog.geometry.layers {
                        let via_indexed = build_routed_layer_staging_from_indexed(
                            manifest,
                            &catalog,
                            &index[&layer],
                            &part,
                            false,
                            false,
                            tile_order,
                        )?;
                        let via_shared = plan_routed_layer_staging_ep(
                            &view,
                            &index[&layer].prefix,
                            part.tp_world,
                            part.tp_rank,
                            part.ep_world,
                            part.ep_rank,
                            false,
                            false,
                            tile_order,
                        )?;
                        let via_qwen4 = plan_qwen4_routed_layer_staging(
                            &view, &catalog, layer, &part, false, false, tile_order,
                        )?;
                        assert!(!via_indexed.spark, "RTX routed staging must set spark=false");
                        assert_eq!(
                            via_indexed, via_shared,
                            "{label} rtx={rtx} rank={rank} layer={layer} {tile_order:?}"
                        );
                        assert_eq!(
                            via_qwen4, via_shared,
                            "{label} rtx={rtx} rank={rank} layer={layer} {tile_order:?}"
                        );
                    }
                }
            }

            // 2. Spark ranks (`spark = true`): pure-TP (1, 2, 4) AND EP2 x TP4 (8) match
            //    `plan_routed_layer_staging_ep` byte-for-byte.
            for (sparks, tile_order) in [
                (1usize, ExpertTileOrder::InputMajor),
                (2, ExpertTileOrder::N64Major),
                (4, ExpertTileOrder::N64Major),
                (8, ExpertTileOrder::InputMajor),
                (8, ExpertTileOrder::N64Major),
            ] {
                let topo = Qwen4Fitq2Topology::new(
                    1,
                    sparks,
                    0,
                    catalog.geometry.layers,
                    2048,
                    1,
                    64,
                    MountMode::DirectMount,
                )?;
                for rank in 0..sparks {
                    let part = topo.spark_partition(&catalog.geometry, rank)?;
                    for layer in 0..catalog.geometry.layers {
                        let via_indexed = build_routed_layer_staging_from_indexed(
                            manifest,
                            &catalog,
                            &index[&layer],
                            &part,
                            true,
                            false,
                            tile_order,
                        )?;
                        let via_shared = plan_routed_layer_staging_ep(
                            &view,
                            &index[&layer].prefix,
                            part.tp_world,
                            part.tp_rank,
                            part.ep_world,
                            part.ep_rank,
                            true,
                            false,
                            tile_order,
                        )?;
                        let via_public = plan_qwen4_routed_layer_staging(
                            &view,
                            &catalog,
                            layer,
                            &part,
                            true,
                            false,
                            tile_order,
                        )?;
                        assert!(via_indexed.spark, "Spark routed staging must set spark=true");
                        assert!(via_public.spark, "public Spark routed staging must set spark=true");
                        assert_eq!(
                            via_indexed, via_shared,
                            "{label} sparks={sparks} rank={rank} layer={layer} {tile_order:?}"
                        );
                        assert_eq!(
                            via_public, via_shared,
                            "{label} public spark sparks={sparks} rank={rank} layer={layer} {tile_order:?}"
                        );
                    }
                }
                let rtx_part = topo.rtx_partition(&catalog.geometry, 0)?;
                let rtx_plan = plan_qwen4_routed_layer_staging(
                    &view,
                    &catalog,
                    0,
                    &rtx_part,
                    false,
                    false,
                    tile_order,
                )?;
                assert!(!rtx_plan.spark, "{label} rtx plan must carry spark=false");
            }
        }
        Ok(())
    }

    #[test]
    fn plan_input_end_to_end_rtx_and_sparks_all_pairs_and_plain8_core() -> Result<()> {
        // 1. Full 40-layer Qwen4 MoE FITQ 2.0 through `PlanInput::plan_spark_count`:
        //    - 1x RTX & 2x RTX local across fq2p5+fq3p5, fq3p5+fq4p5, flat fq3p5, fq4+fq6, and plain8 core.
        let rtx_cases: &[(&str, Qwen4Fitq2FixtureSpec, [usize; 2])] = &[
            ("3bpw fq2p5+fq3p5 (fq6 core)", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR), QWEN4_FITQ2_3BPW_PAIR),
            ("4bpw fq3p5+fq4p5 (fq6 core)", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR), QWEN4_FITQ2_4BPW_PAIR),
            ("flat fq3p5 (fq6 core)", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5), QWEN4_FITQ2_FLAT_3P5_PAIR),
            ("fq4+fq6 (plain8 core)", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
                s.core_code = "plain8";
                s
            }, [4, FITQ_Q4K6]),
        ];

        for (label, spec, pair) in rtx_cases {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank_for_core(
                bank_dir.path(),
                *pair,
                spec.core_code,
                true,
                *pair == [4, FITQ_Q4K6],
                1,
                true,
            )?;

            let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
            for rtx in [1usize, 2] {
                let options = PlanOptions {
                    layout: Some(make_layout_options(
                        vec![96 << 30; rtx],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let report = input.plan_spark_count(&options, 0, Some(0))?;
                assert_eq!(report.family.as_deref(), Some("qwen4_moe"), "{label} {rtx}rtx");
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{label} {rtx}rtx");
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label} {rtx}rtx: expected executable plan, hints={:?}",
                    report.hints
                );
                let inv = report.fitq2.as_ref().unwrap();
                let acc = inv.resident_accounting.as_ref().unwrap();
                assert_eq!(acc.other_bytes, 0, "{label} {rtx}rtx");
                assert!(acc.total_resident_bytes > 0 && acc.peak_transient_staging_bytes > 0);
                let mem = report.memory_layout.as_ref().unwrap();
                assert_eq!(mem.devices.len(), rtx);
                assert!(mem.pool_tokens > 0, "{label} {rtx}rtx must admit positive KV pool");
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes);
                    assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                    assert!(dev.items.iter().any(|i| i.category == Category::Kv && i.group == "GQA KV record pool" && i.bytes > 0));
                    assert!(dev.items.iter().any(|i| i.group == "FITQ2 dense core weight arena"));
                    assert!(dev.items.iter().any(|i| i.group == "FITQ2 exact checkpoint tensors"));
                    assert!(dev.items.iter().any(|i| i.group == "FITQ2 RTX routed weight arena"));
                    assert!(dev.items.iter().any(|i| i.group == "decode step workspace"));
                    assert!(dev.items.iter().any(|i| i.group == "prefill step workspace"));
                }
                assert!(cuteafd_loader_plan::plan::render(&report).contains("native FITQ executable"));

                // Tight RTX budget that covers weights only (omitting KV + coordinator workspaces)
                // MUST set `fits = false` and refuse launch!
                let weights_only_budgets: Vec<u64> = mem
                    .devices
                    .iter()
                    .map(|dev| {
                        dev.items
                            .iter()
                            .filter(|item| item.category == Category::Weights)
                            .map(|item| item.bytes)
                            .sum::<u64>()
                            .saturating_add(1 << 20)
                    })
                    .collect();
                let tight_opts = PlanOptions {
                    layout: Some(make_layout_options(
                        weights_only_budgets,
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let tight = input.plan_spark_count(&tight_opts, 0, Some(0))?;
                assert!(!tight.fits && !tight.executable(), "{label} {rtx}rtx tight weights-only budget must fail");
                assert!(tight.memory_layout.is_some());

                // Explicit `Heads` and the fixture's incomplete MTP must both fail closed.
                let bad_attn = PlanOptions {
                    attention_placement: Some(AttentionPlacement::Heads),
                    layout: Some(make_layout_options(
                        vec![96 << 30; rtx],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let bad_attn_report = input.plan_spark_count(&bad_attn, 0, Some(0))?;
                assert!(
                    !bad_attn_report.fits && !bad_attn_report.executable(),
                    "{label} {rtx}rtx explicit Heads must fail closed"
                );
                let mut mtp_layout = make_layout_options(
                    vec![96 << 30; rtx],
                    128 << 30,
                    Some(manifest.clone()),
                );
                mtp_layout.native_mtp_layers = 1;
                let bad_mtp = PlanOptions {
                    layout: Some(mtp_layout),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let bad_mtp_report = input.plan_spark_count(&bad_mtp, 0, Some(0))?;
                assert!(
                    !bad_mtp_report.fits && !bad_mtp_report.executable()
                        && bad_mtp_report.memory_layout.is_none()
                        && bad_mtp_report.hints.iter().any(|h| h.what.contains("complete fq6 core")),
                    "{label} {rtx}rtx incomplete MTP must fail closed: {:?}", bad_mtp_report.hints
                );
            }

            for sparks in [1usize, 2, 4] {
                let options = PlanOptions {
                    layout: Some(make_layout_options(
                        vec![96 << 30],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let report = input.plan_spark_count(&options, sparks, Some(sparks))?;
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label} {sparks}sparks: hints={:?}",
                    report.hints
                );
                let mem = report.memory_layout.as_ref().unwrap();
                assert_eq!(mem.devices.len(), 1 + sparks);
                assert!(mem.pool_tokens > 0);
                assert_eq!(report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0);
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes);
                    assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_executable_plan_direct_covers_1_2_rtx_and_1_2_4_8_sparks_with_exact_parity_and_abi_guards(
    ) -> Result<()> {
        let pairs: &[(&str, Qwen4Fitq2FixtureSpec, [usize; 2], bool)] = &[
            ("3bpw fq2p5+fq3p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR), QWEN4_FITQ2_3BPW_PAIR, false),
            ("4bpw fq3p5+fq4p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR), QWEN4_FITQ2_4BPW_PAIR, false),
            ("flat fq3p5", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5), QWEN4_FITQ2_FLAT_3P5_PAIR, false),
            ("legacy fq2+fq3", Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]), [FITQ_FQ2, FITQ_FQ3], true),
        ];

        for (label, spec, pair, spark_a8) in pairs {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                *pair,
                true,
                *spark_a8,
                1,
                true,
            )?;

            let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;

            // Build a lightweight synthetic `Inventory` (since `fitq2::inspect` currently restricts
            // non-[4,1046] Spark pairs & EP2xTP4 8-Spark `routed_tp` before calling `fitq2_executable_plan`).
            let inv = cuteafd_loader_plan::plan::fitq2::Inventory {
                exact_bytes: catalog.stored_exact_bytes,
                dense_bytes: catalog.stored_dense_bytes,
                routed_bytes: catalog.stored_routed_bytes,
                input_sign_bytes: catalog.stored_sign_bytes,
                inactive_bytes: catalog.stored_inactive_bytes,
                stored_bytes: catalog.stored_exact_bytes
                    + catalog.stored_dense_bytes
                    + catalog.stored_routed_bytes
                    + catalog.stored_sign_bytes
                    + catalog.stored_inactive_bytes,
                routed_tp: 1,
                ..Default::default()
            };

            // Exercise 1/2 RTX (0 Sparks) AND 1/2/4/8 Sparks (1 RTX coordinator).
            for (rtx, sparks) in [(1usize, 0usize), (2, 0), (1, 1), (1, 2), (1, 4), (1, 8)] {
                let options = PlanOptions {
                    placement: ExpertPlacement::from_spark_ranks(sparks),
                    layout: Some(make_layout_options(
                        vec![96 << 30; rtx],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    spark_budget_bytes: Some(128 << 30),
                    ..Default::default()
                };
                let ctx = Fitq2PlanContext {
                    input: &input,
                    view: &view,
                    options: &options,
                    inventory: &inv,
                    rtx_gpus: rtx,
                    attention_placement: AttentionPlacement::Layers,
                };
                let exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                    .fitq2_executable_plan(&ctx)?
                    .with_context(|| format!("{label} rtx={rtx} sparks={sparks}: expected Some"))?;
                assert_eq!(exec.runtime, RuntimeStatus::Serving, "{label} rtx={rtx} sparks={sparks}");
                assert!(
                    exec.fits && exec.placement_supported,
                    "{label} rtx={rtx} sparks={sparks}: hints={:?}",
                    exec.hints
                );
                exec.accounting.validate()?;
                assert_eq!(exec.accounting.other_bytes, 0);
                let mem = exec.memory_layout.as_ref().unwrap();
                assert_eq!(mem.devices.len(), rtx + sparks);
                assert!(mem.pool_tokens > 0);
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes);
                }

                // Verify exact byte parity between `Qwen4Fitq2MemoryTable`, `#1061` GPU-resident
                // `exec.accounting`, and `ExecutablePlan.memory_layout`.
                let onboard = if sparks == 0 { 40 } else { 0 };
                let prefill_rows = if sparks == 0 { 4096 } else { 2752 };
                let prefill_waves = if sparks == 0 { 1 } else { 3 };
                let topo = Qwen4Fitq2Topology::new(
                    rtx,
                    sparks,
                    onboard,
                    40,
                    prefill_rows,
                    prefill_waves,
                    64,
                    MountMode::DirectMount,
                )?;
                let table = Qwen4Fitq2MemoryTable::build(
                    &catalog,
                    &topo,
                    None,
                    Request::Auto,
                    Some(&manifest),
                    SparkReplyFormat::Bf16,
                )?;
                let expected_gpu_exact: u64 =
                    table.rtx_ranks.iter().map(|r| r.exact_weight_bytes).sum();
                assert_eq!(exec.accounting.exact_bytes, expected_gpu_exact);
                if rtx == 1 {
                    assert_eq!(exec.accounting.exact_bytes, 1_799_231_232);
                }
                for r in 0..rtx {
                    let dev = &mem.devices[r];
                    let dense_item = dev
                        .items
                        .iter()
                        .find(|i| i.group == "FITQ2 dense core weight arena")
                        .unwrap();
                    assert_eq!(dense_item.bytes, table.rtx_ranks[r].core.weight_arena.bytes() as u64);
                    let exact_item = dev
                        .items
                        .iter()
                        .find(|i| i.group == "FITQ2 exact checkpoint tensors")
                        .unwrap();
                    assert_eq!(exact_item.bytes, table.rtx_ranks[r].exact_weight_bytes);
                    if let Some(routed_arena) = &table.rtx_ranks[r].routed_arena {
                        let routed_item = dev
                            .items
                            .iter()
                            .find(|i| i.group == "FITQ2 RTX routed weight arena")
                            .unwrap();
                        assert_eq!(routed_item.bytes, routed_arena.bytes() as u64);
                        let [scratch, output] = table.rtx_ranks[r].routed_workspace.unwrap().requests;
                        for (name, expected) in [
                            ("FITQ2 RTX routed scratch", scratch),
                            ("FITQ2 RTX routed output", output),
                        ] {
                            let owners: Vec<_> = dev.items.iter().filter(|i| i.group == name).collect();
                            assert_eq!(owners.len(), 1);
                            assert_eq!(owners[0].bytes, expected as u64);
                        }
                    }
                }
                for s in 0..sparks {
                    let dev = &mem.devices[rtx + s];
                    let spark_arena = dev
                        .items
                        .iter()
                        .find(|i| i.group == "weight arena")
                        .unwrap();
                    assert_eq!(spark_arena.bytes, table.spark_ranks[s].weight_arena.bytes() as u64);
                }

                // Tight Spark budget must fail closed (`fits = false`).
                if sparks > 0 {
                    let tight_opts = PlanOptions {
                        placement: ExpertPlacement::from_spark_ranks(sparks),
                        layout: Some(make_layout_options(
                            vec![96 << 30; rtx],
                            1 << 30,
                            Some(manifest.clone()),
                        )),
                        spark_budget_bytes: Some(1 << 30),
                        ..Default::default()
                    };
                    let tight_ctx = Fitq2PlanContext {
                        input: &input,
                        view: &view,
                        options: &tight_opts,
                        inventory: &inv,
                        rtx_gpus: rtx,
                        attention_placement: AttentionPlacement::Layers,
                    };
                    let tight_exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                        .fitq2_executable_plan(&tight_ctx)?
                        .unwrap();
                    assert!(!tight_exec.fits, "{label} sparks={sparks} 1GiB budget must fail");
                }
            }

            // Pre-C5/C6 MC-FITQ program bank (`fitq_abi = 2`) MUST fail closed
            // (`fits = false`, `placement_supported = false`, `runtime = Planned`).
            let old_bank = tempfile::tempdir()?;
            let old_manifest = install_fitq2_program_bank(
                old_bank.path(),
                *pair,
                true,
                *spark_a8,
                2, // unsupported FITQ ABI
                true,
            )?;
            let old_opts = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(2),
                layout: Some(make_layout_options(
                    vec![96 << 30],
                    128 << 30,
                    Some(old_manifest),
                )),
                spark_budget_bytes: Some(128 << 30),
                ..Default::default()
            };
            let old_ctx = Fitq2PlanContext {
                input: &input,
                view: &view,
                options: &old_opts,
                inventory: &inv,
                rtx_gpus: 1,
                attention_placement: AttentionPlacement::Layers,
            };
            let old_exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                .fitq2_executable_plan(&old_ctx)?
                .unwrap();
            assert_eq!(old_exec.runtime, RuntimeStatus::Planned, "{label} pre-C5/C6 bank must not authorize");
            assert!(!old_exec.fits && !old_exec.placement_supported);
            assert!(old_exec.memory_layout.is_none());
            assert!(
                old_exec
                    .hints
                    .iter()
                    .any(|h| h.what.contains("program bank") && h.how.contains("fitq_abi=1")),
                "expected clear FITQ 2.0 bank refusal hint, got {:?}",
                old_exec.hints
            );
        }
        Ok(())
    }

    /// Review #3758 Finding 2: `verify_memory_table_parity` must check every view's exact
    /// unpadded size (`view.bytes() == table_bytes`), not only offsets and 2 MiB rounded totals.
    #[test]
    fn verify_memory_table_parity_rejects_unequal_view_size_with_same_aligned_offsets() -> Result<()>
    {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topo = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let table = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo,
            None,
            Request::Exact,
            None,
            SparkReplyFormat::Bf16,
        )?;
        let mut staging = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            table.resolved_prefill,
            ExpertTileOrder::InputMajor,
        )?;
        staging.verify_memory_table_parity(&catalog, &table)?;

        // Grow `dummy_scales` from 4 -> 8 bytes (+4 bytes) while reducing `arena_alignment_bytes`
        // by 4 bytes so `staged.verify_accounting()`, every 256-byte-aligned subsequent view
        // offset, and the 2 MiB rounded arena total all remain identical!
        let (_, layer0) = &mut staging.rtx_routed[0][0];
        let dummy = layer0
            .arena_regions
            .iter_mut()
            .find(|(name, _)| name == "dummy_scales")
            .context("missing dummy_scales region")?;
        assert_eq!(dummy.1, 4);
        dummy.1 = 8;
        layer0.descriptor_bytes += 4;
        layer0.arena_alignment_bytes -= 4;
        layer0.verify_accounting()?;

        let err = staging
            .verify_memory_table_parity(&catalog, &table)
            .expect_err("unequal view size with identical aligned offsets must fail parity");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("dummy_scales") && msg.contains("size 8 != table size 4"),
            "expected explicit view size mismatch diagnostic, got: {msg}"
        );
        Ok(())
    }

    /// Review #3758 Finding 4: a pinned KV pool smaller than `layout.context_tokens` (even when
    /// it fits in RTX VRAM, and even when rounding up to `QWEN_UNIT_ROWS` would reach context)
    /// must fail closed (`!fits` / `!executable`).
    #[test]
    fn pinned_kv_pool_smaller_than_context_tokens_fails_closed() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;

        // 1. Pinned pool (4096 tokens) fits comfortably in 96 GiB VRAM but < context (32768).
        let mut small_pin_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest.clone()));
        small_pin_layout.context_tokens = 32_768;
        small_pin_layout.pool_tokens = Some(4_096);
        let small_pin_opts = PlanOptions {
            layout: Some(small_pin_layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let small_pin_report = input.plan_spark_count(&small_pin_opts, 0, Some(0))?;
        assert!(
            !small_pin_report.fits && !small_pin_report.executable(),
            "pinned KV pool < context_tokens must fail closed: hints={:?}",
            small_pin_report.hints
        );
        assert!(
            small_pin_report
                .hints
                .iter()
                .any(|h| h.what.contains("pinned KV pool") && h.what.contains("requested context")),
            "expected clear pinned-pool-vs-context hint, got: {:?}",
            small_pin_report.hints
        );

        // 2. Raw pin (200 tokens) < context (250 tokens) must NOT round up to 256 into validity.
        let mut sub_unit_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest.clone()));
        sub_unit_layout.context_tokens = 250;
        sub_unit_layout.pool_tokens = Some(200);
        let sub_unit_opts = PlanOptions {
            layout: Some(sub_unit_layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let sub_unit_report = input.plan_spark_count(&sub_unit_opts, 0, Some(0))?;
        assert!(
            !sub_unit_report.fits && !sub_unit_report.executable(),
            "raw pinned KV pool < context_tokens must not round into validity: hints={:?}",
            sub_unit_report.hints
        );

        // 3. Matching pinned pool (32768 tokens) == context (32768 tokens) admits cleanly.
        let mut ok_pin_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest));
        ok_pin_layout.context_tokens = 32_768;
        ok_pin_layout.pool_tokens = Some(32_768);
        let ok_pin_opts = PlanOptions {
            layout: Some(ok_pin_layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let ok_pin_report = input.plan_spark_count(&ok_pin_opts, 0, Some(0))?;
        assert!(
            ok_pin_report.fits && ok_pin_report.executable(),
            "pinned KV pool == context_tokens must succeed: hints={:?}",
            ok_pin_report.hints
        );
        assert_eq!(
            ok_pin_report.memory_layout.as_ref().unwrap().pool_tokens,
            32_768
        );
        Ok(())
    }

    /// Review #3762 Findings #1, #3, #4, and #5: canonical whole-plan `verify_binding`
    /// must reject stale transient accounting bounds, exact source-tensor swaps/ownership
    /// tampering, dense source-part/slice tampering, swapped same-layout routed layer
    /// descriptors (RTX and Spark), and same-`weights_sha256` metadata/shard-header drift.
    #[test]
    fn verify_binding_enforces_canonical_structural_equality_across_all_descriptors_and_accounting(
    ) -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest_path = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        // 2 RTX + 2 Sparks with 2 onboarded routed layers so BOTH `rtx_routed` (layers 0..2)
        // and `spark_routed` (layers 2..40) carry multiple identical-layout layers!
        let topo = Qwen4Fitq2Topology::new(2, 2, 2, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let bank = verify_program_bank(
            &catalog,
            &topo,
            &manifest_path,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let valid_plan = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            bank.resolved_prefill,
            ExpertTileOrder::InputMajor,
        )?;
        valid_plan.verify_binding(&view, &catalog, &topo, &bank)?;

        // Finding #1: stale transient staging bound in `rtx_accounting`, `spark_accounting`,
        // and cluster `accounting` must fail `verify_binding` even though `validate()` passes.
        {
            let mut stale_rtx = valid_plan.clone();
            stale_rtx.rtx_accounting[0].peak_transient_staging_bytes -= 1;
            stale_rtx.rtx_accounting[0].validate()?;
            let err = stale_rtx
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("stale RTX peak_transient_staging_bytes must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 resident/transient accounting"),
                "unexpected stale RTX accounting error: {err:#}"
            );

            let mut stale_spark = valid_plan.clone();
            stale_spark.spark_accounting[1].peak_transient_staging_bytes += 4096;
            stale_spark.spark_accounting[1].validate()?;
            let err = stale_spark
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("stale Spark peak_transient_staging_bytes must fail verify_binding");
            assert!(
                format!("{err:#}").contains("Spark rank 1 resident/transient accounting"),
                "unexpected stale Spark accounting error: {err:#}"
            );

            let mut stale_cluster = valid_plan.clone();
            stale_cluster.accounting.peak_transient_staging_bytes -= 1;
            stale_cluster.accounting.validate()?;
            let err = stale_cluster
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("stale cluster peak_transient_staging_bytes must fail verify_binding");
            assert!(
                format!("{err:#}").contains("cluster resident/transient accounting"),
                "unexpected stale cluster accounting error: {err:#}"
            );
        }

        // Finding #3: swapping an exact entry's source `PhysicalPart` to a same-sized tensor
        // (keeping destination `record_name` and total `exact_bytes` unchanged), or moving
        // ownership across ranks while keeping cluster total identical, must fail `verify_binding`.
        {
            let mut swapped_exact_source = valid_plan.clone();
            let i0 = swapped_exact_source.rtx_exact[1]
                .iter()
                .position(|t| t.record_name == "model.language_model.layers.20.attn_hyper_connection.hc_norm.weight")
                .context("missing layer 20 hc_norm exact staging entry")?;
            let i1 = swapped_exact_source.rtx_exact[1]
                .iter()
                .position(|t| t.record_name == "model.language_model.layers.21.attn_hyper_connection.hc_norm.weight")
                .context("missing layer 21 hc_norm exact staging entry")?;
            assert_eq!(
                swapped_exact_source.rtx_exact[1][i0].part.byte_length,
                swapped_exact_source.rtx_exact[1][i1].part.byte_length
            );
            swapped_exact_source.rtx_exact[1][i0].part =
                swapped_exact_source.rtx_exact[1][i1].part.clone();
            let err = swapped_exact_source
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("same-sized exact source tensor swap must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 1 exact staging entry"),
                "unexpected exact swap error: {err:#}"
            );

            let mut moved_exact_owner = valid_plan.clone();
            let moved = moved_exact_owner.rtx_exact[1].pop().unwrap();
            moved_exact_owner.rtx_exact[0].push(moved);
            let err = moved_exact_owner
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("exact tensor rank ownership swap must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 exact staging entry count"),
                "unexpected exact ownership error: {err:#}"
            );
        }

        // Finding #4 (dense): swapping a dense descriptor's source `weights_part` with a
        // same-shaped projection's part, or tampering its `output_bands`/`input_range`, must
        // fail `verify_binding`.
        {
            let mut swapped_dense_part = valid_plan.clone();
            let same_shape_pair = (0..swapped_dense_part.rtx_dense[1].len())
                .find_map(|i| {
                    let s = swapped_dense_part.rtx_dense[1][i].global_shape;
                    let m = swapped_dense_part.rtx_dense[1][i].marker;
                    ((i + 1)..swapped_dense_part.rtx_dense[1].len())
                        .find(|&j| {
                            swapped_dense_part.rtx_dense[1][j].global_shape == s
                                && swapped_dense_part.rtx_dense[1][j].marker == m
                        })
                        .map(|j| (i, j))
                })
                .context("expected two same-shaped dense projections on RTX rank 1")?;
            let (i, j) = same_shape_pair;
            swapped_dense_part.rtx_dense[1][i].weights_part =
                swapped_dense_part.rtx_dense[1][j].weights_part.clone();
            let err = swapped_dense_part
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("same-sized dense weights_part swap must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 1 dense staging descriptor"),
                "unexpected dense weights_part swap error: {err:#}"
            );

            let mut tampered_dense_slice = valid_plan.clone();
            let band = tampered_dense_slice.rtx_dense[1][0].output_bands[0].clone();
            tampered_dense_slice.rtx_dense[1][0].output_bands[0] =
                band.start + 128..band.end + 128;
            let err = tampered_dense_slice
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("tampered dense output_bands slice must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 1 dense staging descriptor"),
                "unexpected dense slice tamper error: {err:#}"
            );
        }

        // Finding #4 (routed): swapping two same-layout routed layer descriptors while keeping
        // outer layer keys intact (on RTX and Spark), or tampering a single routed projection's
        // source `weights_part`, must fail `verify_binding`.
        {
            let mut swapped_rtx_routed = valid_plan.clone();
            assert_eq!(swapped_rtx_routed.rtx_routed[0].len(), 2);
            let l0_desc = swapped_rtx_routed.rtx_routed[0][0].1.clone();
            let l1_desc = swapped_rtx_routed.rtx_routed[0][1].1.clone();
            swapped_rtx_routed.rtx_routed[0][0].1 = l1_desc;
            swapped_rtx_routed.rtx_routed[0][1].1 = l0_desc;
            let err = swapped_rtx_routed
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("swapping two same-layout RTX routed descriptors must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 routed layer 0 staging descriptor"),
                "unexpected RTX routed layer swap error: {err:#}"
            );

            let mut tampered_routed_part = valid_plan.clone();
            let alt_part = tampered_routed_part.rtx_routed[0][1].1.projections[0]
                .weights_part
                .clone();
            tampered_routed_part.rtx_routed[0][0].1.projections[0].weights_part = alt_part;
            let err = tampered_routed_part
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("tampered routed projection weights_part must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 routed layer 0 staging descriptor"),
                "unexpected routed projection part error: {err:#}"
            );

            let mut swapped_spark_routed = valid_plan.clone();
            assert!(swapped_spark_routed.spark_routed[0].len() >= 2);
            let s0_desc = swapped_spark_routed.spark_routed[0][0].1.clone();
            let s1_desc = swapped_spark_routed.spark_routed[0][1].1.clone();
            swapped_spark_routed.spark_routed[0][0].1 = s1_desc;
            swapped_spark_routed.spark_routed[0][1].1 = s0_desc;
            let err = swapped_spark_routed
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("swapping two same-layout Spark routed descriptors must fail verify_binding");
            assert!(
                format!("{err:#}").contains("Spark rank 0 routed layer 2 staging descriptor"),
                "unexpected Spark routed layer swap error: {err:#}"
            );
        }

        // Finding #5: even when `weights_sha256` AND all JSON metadata files (`config.json`,
        // `fitq_manifest.json`, `model.safetensors.index.json`) are byte-for-byte identical,
        // swapping two same-sized tensors' `data_offsets` inside a safetensors shard header
        // must fail `verify_binding` on shard-header inventory verification.
        {
            let drifted_dir = tempfile::tempdir()?;
            for entry in std::fs::read_dir(snap_dir.path())? {
                let entry = entry?;
                let dst = drifted_dir.path().join(entry.file_name());
                let src_meta = entry.metadata()?;
                if src_meta.is_file() {
                    if entry.file_name().to_string_lossy().ends_with(".safetensors") {
                        // Sparse copy: copy header bytes and set exact file length.
                        use std::io::{Read, Write};
                        let mut src = std::fs::File::open(entry.path())?;
                        let mut len_buf = [0u8; 8];
                        src.read_exact(&mut len_buf)?;
                        let header_len = u64::from_le_bytes(len_buf) as usize;
                        let mut hdr = vec![0u8; header_len];
                        src.read_exact(&mut hdr)?;
                        let mut out = std::fs::File::create(&dst)?;
                        out.write_all(&len_buf)?;
                        out.write_all(&hdr)?;
                        out.flush()?;
                        out.set_len(src_meta.len())?;
                    } else {
                        std::fs::copy(entry.path(), &dst)?;
                    }
                }
            }
            // Swap `data_offsets` of layer 0 and layer 1 `attn_hyper_connection.hc_norm.weight` in shard 0.
            let orig_manifest = view.fitq2().unwrap();
            let l0_rec = &orig_manifest.records["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"];
            let l1_rec = &orig_manifest.records["model.language_model.layers.1.attn_hyper_connection.hc_norm.weight"];
            assert_eq!(l0_rec.shard, l1_rec.shard);
            let k0 = &l0_rec.parts["data"].name;
            let k1 = &l1_rec.parts["data"].name;
            let shard_path = drifted_dir.path().join(&l0_rec.shard);
            {
                use std::io::{Read, Seek, SeekFrom, Write};
                let mut f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&shard_path)?;
                let mut len_buf = [0u8; 8];
                f.read_exact(&mut len_buf)?;
                let header_len = u64::from_le_bytes(len_buf) as usize;
                let mut hdr = vec![0u8; header_len];
                f.read_exact(&mut hdr)?;
                let hdr_str = String::from_utf8(hdr)?;
                let find_offsets_span = |key: &str| -> Result<std::ops::Range<usize>> {
                    let needle = format!("\"{key}\":{{");
                    let entry_start = hdr_str
                        .find(&needle)
                        .with_context(|| format!("missing shard header key {key}"))?;
                    let off_marker = "\"data_offsets\":[";
                    let rel = hdr_str[entry_start..]
                        .find(off_marker)
                        .with_context(|| format!("missing data_offsets for {key}"))?;
                    let start = entry_start + rel;
                    let close = hdr_str[start..]
                        .find(']')
                        .with_context(|| format!("unterminated data_offsets for {key}"))?;
                    Ok(start..start + close + 1)
                };
                let r0 = find_offsets_span(k0)?;
                let r1 = find_offsets_span(k1)?;
                let (first, second) = if r0.start < r1.start { (r0, r1) } else { (r1, r0) };
                assert_ne!(&hdr_str[first.clone()], &hdr_str[second.clone()]);
                let mut swapped = String::with_capacity(hdr_str.len());
                swapped.push_str(&hdr_str[..first.start]);
                swapped.push_str(&hdr_str[second.clone()]);
                swapped.push_str(&hdr_str[first.end..second.start]);
                swapped.push_str(&hdr_str[first.clone()]);
                swapped.push_str(&hdr_str[second.end..]);
                assert_eq!(swapped.len(), header_len);
                f.seek(SeekFrom::Start(8))?;
                f.write_all(swapped.as_bytes())?;
                f.flush()?;
            }
            let drifted_view = CheckpointView::select(drifted_dir.path(), CoreView::Original)?;
            assert_eq!(
                drifted_view.fitq2().unwrap().weights_sha256,
                catalog.weights_sha256
            );
            assert_eq!(drifted_view.fingerprint(), catalog.view_fingerprint);
            let err = valid_plan
                .verify_binding(&drifted_view, &catalog, &topo, &bank)
                .expect_err("swapped shard-header data_offsets with identical manifest must fail");
            assert!(
                format!("{err:#}").contains("safetensors shard-header inventory"),
                "unexpected shard-header inventory error: {err:#}"
            );

            // Also verify `view_fingerprint` rejects modified metadata files even with the same
            // `weights_sha256` string.
            let mut manifest_bytes =
                std::fs::read(drifted_dir.path().join("fitq_manifest.json"))?;
            manifest_bytes.push(b'\n');
            std::fs::write(
                drifted_dir.path().join("fitq_manifest.json"),
                &manifest_bytes,
            )?;
            let meta_drifted_view =
                CheckpointView::select(drifted_dir.path(), CoreView::Original)?;
            assert_eq!(
                meta_drifted_view.fitq2().unwrap().weights_sha256,
                catalog.weights_sha256
            );
            assert_ne!(meta_drifted_view.fingerprint(), catalog.view_fingerprint);
            let err = valid_plan
                .verify_binding(&meta_drifted_view, &catalog, &topo, &bank)
                .expect_err("modified fitq_manifest.json with same weights_sha256 must fail");
            assert!(
                format!("{err:#}").contains("snapshot metadata fingerprint"),
                "unexpected metadata fingerprint error: {err:#}"
            );
        }

        Ok(())
    }

    /// Deliverable 1 / Review #3783 NIT #34828 regression test:
    /// `Qwen4Moe::fitq2_routed_tp` returns `4` on 8 Sparks (EP2 x TP4, `width = 512 / 4 = 128`),
    /// unblocking `PlanInput::plan_spark_count(..., 8, ...)` end-to-end on full 40-layer
    /// Qwen4-35B-A3B (`moe_intermediate = 512`, `experts = 256`), AND verifying that each Spark
    /// rank in 8-Spark EP2 x TP4 is charged ONLY its EP group's 128 experts (~half of a 4-Spark
    /// TP4 rank, NOT equal / 2x overcharged!), with `fits == true`, `executable() == true`,
    /// `other_bytes == 0`, and fail-closed rejection on missing Option-C `fitq2_routed_layout`.
    #[test]
    fn plan_input_end_to_end_8_spark_ep2_tp4_charges_half_experts_per_rank() -> Result<()> {
        let fam = &crate::plan::families::qwen4_moe::QWEN4_MOE;
        assert_eq!(fam.fitq2_routed_tp(0, 1), 1);
        assert_eq!(fam.fitq2_routed_tp(0, 2), 2);
        assert_eq!(fam.fitq2_routed_tp(1, 1), 1);
        assert_eq!(fam.fitq2_routed_tp(2, 1), 2);
        assert_eq!(fam.fitq2_routed_tp(4, 2), 4);
        assert_eq!(fam.fitq2_routed_tp(8, 1), 4);
        assert_eq!(fam.fitq2_routed_tp(8, 2), 4);

        let snap_dir = tempfile::tempdir()?;
        let spec = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
        write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            [4, FITQ_Q4K6],
            true,
            true,
            1,
            true,
        )?;

        let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        for rtx in [1usize, 2] {
            let options = PlanOptions {
                layout: Some(make_layout_options(
                    vec![96 << 30; rtx],
                    128 << 30,
                    Some(manifest.clone()),
                )),
                spark_budget_bytes: Some(128 << 30),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };

            let report4 = input.plan_spark_count(&options, 4, Some(4))?;
            assert_eq!(report4.runtime, Some(RuntimeStatus::Serving), "{rtx}rtx+4sparks");
            assert!(
                report4.fits && report4.placement_supported && report4.executable(),
                "{rtx}rtx+4sparks: hints={:?}",
                report4.hints
            );
            let inv4 = report4.fitq2.as_ref().unwrap();
            let acc4 = inv4.resident_accounting.as_ref().unwrap();
            assert_eq!(inv4.routed_tp, 4);
            assert_eq!(inv4.routed_ep, 1);
            assert_eq!(acc4.other_bytes, 0);
            let mem4 = report4.memory_layout.as_ref().unwrap();
            let spark4_arenas: Vec<u64> = mem4
                .devices
                .iter()
                .filter(|d| d.kind == DeviceKind::Spark)
                .map(|d| {
                    d.items
                        .iter()
                        .find(|i| i.group == "weight arena")
                        .expect("4-Spark weight arena")
                        .bytes
                })
                .collect();
            assert_eq!(spark4_arenas.len(), 4);

            // End-to-end 8-Spark EP2 x TP4 through `PlanInput::plan_spark_count(..., 8, ...)`:
            let report8 = input.plan_spark_count(&options, 8, Some(8))?;
            assert_eq!(report8.family.as_deref(), Some("qwen4_moe"));
            assert_eq!(report8.runtime, Some(RuntimeStatus::Serving), "{rtx}rtx+8sparks");
            assert!(
                report8.fits && report8.placement_supported && report8.executable(),
                "{rtx}rtx+8sparks: expected Serving/executable EP2xTP4 plan, hints={:?}",
                report8.hints
            );
            let inv8 = report8.fitq2.as_ref().unwrap();
            let acc8 = inv8.resident_accounting.as_ref().unwrap();
            assert_eq!(inv8.routed_tp, 4, "8-Spark EP2xTP4 must inspect at routed_tp=4 (width=128)");
            assert_eq!(inv8.routed_ep, 2, "8-Spark EP2xTP4 must report routed_ep=2");
            assert_eq!(
                inv8.per_rank_routed_bytes()? * 2,
                inv4.per_rank_routed_bytes()?,
                "8-Spark EP2xTP4 Inventory::per_rank_routed_bytes must be exact half of 4-Spark TP4"
            );
            assert_eq!(acc8.other_bytes, 0, "8-Spark EP2xTP4 must have zero other_bytes");
            assert_eq!(
                acc8.routed_matrix_bytes, acc4.routed_matrix_bytes,
                "cluster-wide routed matrix bytes across 8 EP2xTP4 ranks (128 experts/rank) must \
                 equal 4 TP4 ranks (256 experts/rank), NOT 2x overcharged"
            );

            let mem8 = report8.memory_layout.as_ref().unwrap();
            assert_eq!(mem8.devices.len(), rtx + 8);
            assert!(mem8.pool_tokens > 0);
            let mut spark8_arenas = Vec::new();
            for dev in &mem8.devices {
                assert!(dev.used_bytes() <= dev.capacity_bytes);
                assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                if dev.kind == DeviceKind::Spark {
                    let arena_bytes = dev
                        .items
                        .iter()
                        .find(|i| i.group == "weight arena")
                        .expect("8-Spark weight arena")
                        .bytes;
                    spark8_arenas.push(arena_bytes);
                }
            }
            assert_eq!(spark8_arenas.len(), 8);

            // Each 8-Spark EP2xTP4 rank owns 128 experts vs 256 on 4-Spark TP4: arena must be
            // ~half of a 4-Spark rank (never equal / 2x overcharged).
            let ref4 = spark4_arenas[0];
            for (rank, &arena8) in spark8_arenas.iter().enumerate() {
                assert!(
                    arena8 < ref4 * 55 / 100 && arena8 > ref4 * 45 / 100,
                    "{rtx}rtx 8-Spark rank {rank} weight arena ({arena8} B) must be ~half of \
                     4-Spark TP4 rank ({ref4} B), not equal/2x overcharged"
                );
            }

            // Confirm exact per-rank half-expert matrix byte parity directly in `Qwen4Fitq2StagingPlan`.
            let topo4 = Qwen4Fitq2Topology::new(rtx, 4, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let topo8 = Qwen4Fitq2Topology::new(rtx, 8, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let bank4 = verify_program_bank(&catalog, &topo4, &manifest, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx])?;
            let bank8 = verify_program_bank(&catalog, &topo8, &manifest, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx])?;
            let st4 = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo4, None, bank4.resolved_prefill, bank4.tile_order)?;
            let st8 = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo8, None, bank8.resolved_prefill, bank8.tile_order)?;
            let rank4_mat = st4.spark_accounting[0].routed_matrix_bytes.total()?;
            for rank in 0..8 {
                assert_eq!(
                    st8.spark_accounting[rank].routed_matrix_bytes.total()? * 2,
                    rank4_mat,
                    "{rtx}rtx 8-Spark rank {rank} routed matrix bytes must be exact half of 4-Spark rank"
                );
                assert_eq!(
                    st8.spark_accounting[rank].routed_matrix_bytes.total()?,
                    inv8.per_rank_routed_bytes()?,
                    "{rtx}rtx 8-Spark rank {rank} staging matrix bytes must match Wave 43 Inventory::per_rank_routed_bytes"
                );
                for (_, staged) in &st8.spark_routed[rank] {
                    assert!(staged.spark, "8-Spark routed staging must carry spark=true");
                    assert_eq!(
                        staged.matrix_bytes,
                        inv8.routed_per_rank[&staged.layer_prefix],
                        "8-Spark per-layer matrix_bytes must agree with Inventory::routed_per_rank"
                    );
                }
            }

            // Verify spark provenance tampering fails `verify_binding` fail-closed.
            let mut bad_spark_flag = st8.clone();
            bad_spark_flag.spark_routed[0][0].1.spark = false;
            assert!(
                bad_spark_flag
                    .verify_binding(&view, &catalog, &topo8, &bank8)
                    .is_err(),
                "tampering spark=false on Spark routed staging must fail verify_binding"
            );
            let topo_rtx = Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
            let bank_rtx = verify_program_bank(&catalog, &topo_rtx, &manifest, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx])?;
            let st_rtx = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo_rtx, None, bank_rtx.resolved_prefill, bank_rtx.tile_order)?;
            assert!(st_rtx.rtx_routed.iter().flatten().all(|(_, p)| !p.spark));
            let mut bad_rtx_flag = st_rtx.clone();
            bad_rtx_flag.rtx_routed[0][0].1.spark = true;
            assert!(
                bad_rtx_flag
                    .verify_binding(&view, &catalog, &topo_rtx, &bank_rtx)
                    .is_err(),
                "tampering spark=true on RTX routed staging must fail verify_binding"
            );
        }

        // Missing Option-C `fitq2_routed_layout` in a Spark manifest MUST fail closed!
        let bad_bank = tempfile::tempdir()?;
        let bad_manifest = install_fitq2_program_bank(
            bad_bank.path(),
            [4, FITQ_Q4K6],
            true,
            true,
            1,
            true,
        )?;
        let pkg = crate::families::qwen4::fitq2::package_name(&[4, FITQ_Q4K6]);
        let target_manifest = bad_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp8-rank7/m2752/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&target_manifest)?)?;
        doc.as_object_mut().unwrap().remove("fitq2_routed_layout");
        std::fs::write(&target_manifest, serde_json::to_vec(&doc)?)?;
        let bad_opts = PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 8 },
            layout: Some(make_layout_options(vec![96 << 30], 128 << 30, Some(bad_manifest))),
            spark_budget_bytes: Some(128 << 30),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let bad_report = input.plan(&bad_opts)?;
        assert!(
            !bad_report.fits && !bad_report.executable(),
            "missing fitq2_routed_layout must fail closed"
        );
        assert!(
            bad_report.hints.iter().any(|h| h.what.contains("fitq2_routed_layout")),
            "expected explicit fitq2_routed_layout hint, got {:?}",
            bad_report.hints
        );
        Ok(())
    }

    /// Review `#3796` NIT B + `#1076` R2 agreement regression test:
    /// Explicitly proves that Qwen4's `Qwen4Fitq2Topology::spark_partition` contiguous EP
    /// expert assignment (`group = expert / (E / routed_ep)`: EP0 owns `0..128`, EP1 owns
    /// `128..256`) agrees identically with:
    /// 1. `#1076` R2's `plan_routed_layer_staging_ep(..., world=4, rank=rank%4, ep_groups=2, ep_rank=rank/4, spark=true)`
    /// 2. Wave 43's `cuteafd-loader-plan` `ep_routed_per_rank` (`Inventory.routed_ep == 2`,
    ///    `Inventory.routed_per_rank[layer]`) — including on ASYMMETRIC mixed-code layers
    ///    where EP0 (`0..128`) is all `fq6` and EP1 (`128..256`) is all `fq4` (and vice versa),
    ///    where an interleaved `expert % 2` partition would strictly disagree with `ep_routed_per_rank`!
    #[test]
    fn ep2_tp4_contiguous_expert_assignment_agrees_across_spark_partition_loader_plan_and_1076_ep_staging(
    ) -> Result<()> {
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            [4, FITQ_Q4K6],
            true,
            true,
            1,
            true,
        )?;

        for (label, ep0_code, ep1_code, widest_ep) in [
            ("EP0=fq6 (widest), EP1=fq4", FITQ_Q4K6, 4usize, 0usize),
            ("EP0=fq4, EP1=fq6 (widest)", 4usize, FITQ_Q4K6, 1usize),
        ] {
            let snap_dir = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_pair([ep0_code, ep1_code]);
            spec.routed_codes_by_contiguous_ep_half = true;
            write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;

            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            let topo8 = Qwen4Fitq2Topology::new(1, 8, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let bank8 = verify_program_bank(
                &catalog,
                &topo8,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188],
            )?;
            let st8 = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo8,
                None,
                bank8.resolved_prefill,
                bank8.tile_order,
            )?;

            // 1. Verify `spark_partition` == `group = expert / (E / routed_ep)` and exact
            //    byte-for-byte agreement with `#1076` R2 `plan_routed_layer_staging_ep` on layer 0.
            let layer0_prefix = "model.language_model.layers.0.mlp";
            for rank in 0..8usize {
                let part = topo8.spark_partition(&catalog.geometry, rank)?;
                let expected_ep = rank / 4;
                let expected_tp = rank % 4;
                let experts_per_ep = catalog.geometry.experts / 2;
                assert_eq!((part.ep_world, part.tp_world), (2, 4), "{label} rank {rank}");
                assert_eq!((part.ep_rank, part.tp_rank), (expected_ep, expected_tp), "{label} rank {rank}");
                assert_eq!(part.expert_count, experts_per_ep, "{label} rank {rank}");
                assert_eq!(part.expert_start, expected_ep * experts_per_ep, "{label} rank {rank}");
                for global_expert in 0..catalog.geometry.experts {
                    let belongs = (part.expert_start..part.expert_start + part.expert_count)
                        .contains(&global_expert);
                    assert_eq!(
                        belongs,
                        global_expert / experts_per_ep == expected_ep,
                        "{label} rank {rank} expert {global_expert}"
                    );
                }

                let via_1076_ep = plan_routed_layer_staging_ep(
                    &view,
                    layer0_prefix,
                    4,
                    expected_tp,
                    2,
                    expected_ep,
                    true,
                    false,
                    bank8.tile_order,
                )?;
                let via_qwen4 = &st8.spark_routed[rank][0].1;
                assert!(via_qwen4.spark && via_1076_ep.spark);
                assert_eq!(
                    via_qwen4, &via_1076_ep,
                    "{label}: Qwen4Fitq2StagingPlan rank {rank} must equal #1076 plan_routed_layer_staging_ep"
                );
                // Confirm exact global expert IDs referenced by projections match `group = e / 128`.
                let expected_range = expected_ep * experts_per_ep..(expected_ep + 1) * experts_per_ep;
                let mut seen_globals = BTreeSet::new();
                for proj in &via_qwen4.projections {
                    let tail = proj
                        .record_name
                        .strip_prefix(&format!("{layer0_prefix}.experts."))
                        .expect("layer0 expert prefix");
                    let g: usize = tail.split_once('.').unwrap().0.parse().unwrap();
                    assert!(
                        expected_range.contains(&g),
                        "{label}: rank {rank} referenced global expert {g} outside {expected_range:?}"
                    );
                    seen_globals.insert(g);
                }
                assert_eq!(seen_globals.len(), experts_per_ep);
            }

            // Confirm EP0 and EP1 genuinely have distinct tile sizes (proving asymmetry is live).
            let ep0_l0_mat = &st8.spark_routed[0][0].1.matrix_bytes;
            let ep1_l0_mat = &st8.spark_routed[4][0].1.matrix_bytes;
            assert_ne!(
                ep0_l0_mat.tiles, ep1_l0_mat.tiles,
                "{label}: asymmetric EP0 vs EP1 fixture must have distinct tile bytes"
            );

            // 2. Confirm Wave 43 `cuteafd-loader-plan` `Inventory` (`ep_routed_per_rank`) prices
            //    the EXACT widest contiguous EP group (matching `spark_partition` + `plan_routed_layer_staging_ep`)!
            let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
            let options = PlanOptions {
                layout: Some(make_layout_options(
                    vec![96 << 30],
                    128 << 30,
                    Some(manifest.clone()),
                )),
                spark_budget_bytes: Some(128 << 30),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };
            let report8 = input.plan_spark_count(&options, 8, Some(8))?;
            assert!(report8.fits && report8.executable(), "{label}: hints={:?}", report8.hints);
            let inv8 = report8.fitq2.as_ref().unwrap();
            assert_eq!((inv8.routed_ep, inv8.routed_tp), (2, 4), "{label}");
            let expected_widest = &st8.spark_routed[widest_ep * 4][0].1.matrix_bytes;
            assert_eq!(
                &inv8.routed_per_rank[layer0_prefix], expected_widest,
                "{label}: loader-plan ep_routed_per_rank must match widest contiguous EP group \
                 from spark_partition + plan_routed_layer_staging_ep (never interleaved expert % 2)"
            );
            assert_eq!(
                inv8.per_rank_routed_bytes()?,
                st8.spark_accounting[widest_ep * 4].routed_matrix_bytes.total()?,
                "{label}: Inventory::per_rank_routed_bytes must match widest EP rank total"
            );
        }
        Ok(())
    }

    /// Review #3813 Finding 2: live post-program-load free VRAM samples must cap/refuse busy
    /// RTX (and Spark) ranks honestly WITHOUT double-charging already-resident startup bytes
    /// on an idle GPU, across both 1x RTX and 2x RTX topologies (and under GPU_MEMORY_CAP).
    #[test]
    fn solve_fitq2_memory_layout_with_live_samples_enforces_free_vram_without_double_charging()
    -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        let total = 96u64 << 30;
        let (ctx_bytes, code_bytes) = fitq2_rtx_modeled_startup_bytes(total, 1, 0);
        let startup_resident = ctx_bytes + code_bytes;
        assert!(ctx_bytes > 0 && code_bytes > 0);

        // --- 1. Single RTX (all 40 layers local) ---
        let topo1 = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank1 = verify_program_bank(
            &catalog,
            &topo1,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table1 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo1,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging1 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo1,
            None,
            bank1.resolved_prefill,
            bank1.tile_order,
        )?;
        let mut layout1 = make_layout_options(vec![total], 128 << 30, Some(manifest.clone()));
        layout1.context_tokens = 32_768;

        // Baseline clean offline layout.
        let (offline_mem, offline_fits, offline_hints) = solve_fitq2_memory_layout(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
        )?;
        assert!(offline_fits, "baseline 96 GiB 1x RTX must fit: {offline_hints:?}");
        let offline_used = offline_mem.devices[0].used_bytes();
        let offline_kv = offline_mem.pool_tokens;
        let offline_non_kv = offline_used
            - offline_mem.devices[0]
                .items
                .iter()
                .find(|i| i.group == "GQA KV record pool")
                .unwrap()
                .bytes;

        // (b) Idle GPU (`free == total - startup_resident`): startup bytes are NOT double-charged!
        for sample in [
            Fitq2LiveRtxSample::with_startup_measurements(
                total - startup_resident,
                total,
                0,
                code_bytes,
            ),
            // Partially loaded modules (`code_bytes / 2` resident + `code_bytes / 2` pending):
            // total startup charge still equals `startup_resident` without double-charging.
            Fitq2LiveRtxSample::with_startup_measurements(
                total - ctx_bytes - (code_bytes / 2),
                total,
                0,
                code_bytes / 2,
            ),
            // Zero modules loaded yet (`loaded_module_bytes == 0`): full `code_bytes` charged as pending.
            Fitq2LiveRtxSample::with_startup_measurements(
                total - ctx_bytes,
                total,
                0,
                0,
            ),
        ] {
            let (idle_mem, idle_fits, idle_hints) = solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo1,
                &bank1,
                &table1,
                &staging1,
                &layout1,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[sample]),
                    spark: None,
                },
            )?;
            assert!(idle_fits, "idle live GPU must fit: {idle_hints:?}");
            assert_eq!(
                idle_mem.pool_tokens, offline_kv,
                "idle live GPU must not shrink KV pool by double-charging startup bytes"
            );
            assert_eq!(
                idle_mem.devices[0].used_bytes(),
                offline_used,
                "idle live GPU total used bytes must match clean offline budget"
            );
            assert!(
                idle_mem.devices[0]
                    .items
                    .iter()
                    .all(|i| !i.group.eq_ignore_ascii_case("other")),
                "live layout must emit zero 'other' bytes"
            );
        }

        // (a) Busy GPU: another CUDA process consumes VRAM so live free < needed fixed + KV.
        // Case a1: external process leaves just enough room for weights/workspaces minus 2 GiB -> refused!
        let external_too_big = total.saturating_sub(offline_non_kv).saturating_add(2 << 30);
        let busy_free = total - startup_resident - external_too_big;
        let (_busy_mem, busy_fits, busy_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    busy_free,
                    total,
                    0,
                    code_bytes,
                )]),
                spark: None,
            },
        )?;
        assert!(
            !busy_fits,
            "busy RTX with another CUDA process occupying VRAM must be refused before mount"
        );
        assert!(
            busy_hints
                .iter()
                .any(|h| h.what.contains("RTX rank 0") && h.what.contains("pre-weight occupied VRAM")),
            "expected explicit occupied-VRAM refusal hint, got: {busy_hints:?}"
        );

        // Case a2: moderately busy GPU where weights fit and context fits, but external process
        // leaves only half of the idle KV pool's bytes so KV pool shrinks strictly below the
        // idle KV pool; and with `loaded_module_bytes = 0` on a busy GPU, unloaded
        // `code_bytes` is STILL reserved (never masked by unrelated external occupancy).
        let offline_kv_bytes = offline_used - offline_non_kv;
        let external_mod = total - offline_non_kv - (offline_kv_bytes / 2);
        let mod_busy_free = total - ctx_bytes - external_mod;
        let (mod_mem, mod_fits, mod_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    mod_busy_free,
                    total,
                    0,
                    0,
                )]),
                spark: None,
            },
        )?;
        assert!(mod_fits, "moderately busy RTX should still fit reduced KV: {mod_hints:?}");
        assert!(
            mod_mem.pool_tokens < offline_kv,
            "moderately busy RTX must shrink KV pool ({}) below idle ({offline_kv})",
            mod_mem.pool_tokens
        );
        assert!(
            mod_mem.devices[0]
                .items
                .iter()
                .any(|i| i.group == "pending native code" && i.bytes == code_bytes),
            "external CUDA allocations must not mask unloaded pending native code"
        );
        assert!(mod_mem.devices[0].used_bytes() <= total);

        // Case a2b: stale earlier module-load measurement (`loaded_module_bytes - tracked_bytes`)
        // exceeds current `occupied` VRAM while `occupied < code_bytes` (e.g. another process freed
        // VRAM between inventory delta and the live sample). Clamping `module_only` to `occupied`
        // MUST keep `pending native code == code_bytes - occupied` rather than underreserving to 0.
        assert!(code_bytes >= 8, "expected positive Qwen4 code allowance");
        let stale_occupied = code_bytes / 4;
        let stale_tracked = code_bytes / 8;
        let stale_loaded_mod = code_bytes + stale_tracked;
        assert!(stale_loaded_mod - stale_tracked > stale_occupied && stale_occupied < code_bytes);
        let (stale_mem, stale_fits, stale_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    total - stale_occupied,
                    total,
                    stale_tracked,
                    stale_loaded_mod,
                )]),
                spark: None,
            },
        )?;
        assert!(stale_fits, "stale-delta regression fixture must fit: {stale_hints:?}");
        let expected_pending = code_bytes - stale_occupied;
        let stale_pending = stale_mem.devices[0]
            .items
            .iter()
            .find(|i| i.group == "pending native code")
            .map(|i| i.bytes)
            .unwrap_or(0);
        assert_eq!(
            stale_pending, expected_pending,
            "clamping module_only to occupied must reserve exact remaining pending native code"
        );
        // Check the owner as consumed by sidecar reconciliation, including its exact size.
        let breakdown = cuteafd_loader_placement::placement::reserve::breakdown_allocating_layout(
            &stale_mem.devices[0],
            false,
        );
        let baseline = breakdown.reserve.iter()
            .filter(|owner| owner.name == "sampled baseline")
            .map(|owner| owner.bytes)
            .collect::<Vec<_>>();
        assert_eq!(baseline, [stale_occupied]);

        // (a3) GPU_MEMORY_CAP combines cleanly with live occupied VRAM (`logical_cap - occupied`).
        let cap_bytes = offline_non_kv + (10 << 30);
        let cap_policy = MemoryPolicy {
            gpu_cap: Some(cap_bytes),
            ..Default::default()
        };
        let (_, cap_busy_fits, _) = cap_policy.scoped(|| {
            solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo1,
                &bank1,
                &table1,
                &staging1,
                &layout1,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                        total - startup_resident - (12 << 30),
                        total,
                        0,
                        code_bytes,
                    )]),
                    spark: None,
                },
            )
        })?;
        assert!(
            !cap_busy_fits,
            "GPU_MEMORY_CAP minus 12 GiB external process must refuse 1x RTX local layout"
        );

        // --- 2. Multi-GPU (`2x RTX`) respects per-rank live free samples ---
        let topo2 = Qwen4Fitq2Topology::new(2, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank2 = verify_program_bank(
            &catalog,
            &topo2,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let table2 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo2,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging2 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo2,
            None,
            bank2.resolved_prefill,
            bank2.tile_order,
        )?;
        let mut layout2 = make_layout_options(vec![total, total], 128 << 30, Some(manifest.clone()));
        layout2.context_tokens = 32_768;

        let (ctx2_0, code2_0) = fitq2_rtx_modeled_startup_bytes(total, 2, 0);
        let (ctx2_1, code2_1) = fitq2_rtx_modeled_startup_bytes(total, 2, 1);
        let idle_r0 = Fitq2LiveRtxSample::with_startup_measurements(
            total - ctx2_0 - code2_0,
            total,
            0,
            code2_0,
        );
        let idle_r1 = Fitq2LiveRtxSample::with_startup_measurements(
            total - ctx2_1 - code2_1,
            total,
            0,
            code2_1,
        );

        let (off2_mem, off2_fits, _) = solve_fitq2_memory_layout(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
        )?;
        assert!(off2_fits);

        let (idle2_mem, idle2_fits, _) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[idle_r0, idle_r1]),
                spark: None,
            },
        )?;
        assert!(idle2_fits);
        assert_eq!(idle2_mem.pool_tokens, off2_mem.pool_tokens);

        // GPU 0 idle, GPU 1 heavily busy (only 4 GiB free) -> MUST refuse naming RTX rank 1!
        let busy_r1 = Fitq2LiveRtxSample::with_startup_measurements(4 << 30, total, 0, code2_1);
        let (_, gpu1_busy_fits, gpu1_busy_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[idle_r0, busy_r1]),
                spark: None,
            },
        )?;
        assert!(!gpu1_busy_fits, "2x RTX with GPU 1 busy must refuse launch");
        assert!(
            gpu1_busy_hints.iter().any(|h| h.what.contains("RTX rank 1")),
            "expected RTX rank 1 refusal hint, got: {gpu1_busy_hints:?}"
        );

        // GPU 0 idle, GPU 1 moderately busy (leaves half of rank 1's idle KV bytes) -> KV pool capped by GPU 1!
        let off2_r1_kv = off2_mem.devices[1]
            .items
            .iter()
            .find(|i| i.group == "GQA KV record pool")
            .unwrap()
            .bytes;
        let off2_r1_non_kv = off2_mem.devices[1].used_bytes() - off2_r1_kv;
        let r1_external = total - off2_r1_non_kv - (off2_r1_kv / 2);
        let tight_r1 = Fitq2LiveRtxSample::with_startup_measurements(
            total - ctx2_1 - code2_1 - r1_external,
            total,
            0,
            code2_1,
        );
        let (tight2_mem, tight2_fits, tight2_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[idle_r0, tight_r1]),
                spark: None,
            },
        )?;
        assert!(tight2_fits, "moderately busy GPU 1 should fit with smaller KV pool: {tight2_hints:?}");
        assert!(tight2_mem.pool_tokens < off2_mem.pool_tokens);
        assert!(tight2_mem.devices[1].used_bytes() <= total);

        // --- 3. Live Spark samples (1x RTX + 2 Sparks): idle has zero double-charge, busy refuses ---
        let topo_sp = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let bank_sp = verify_program_bank(
            &catalog,
            &topo_sp,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table_sp = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo_sp,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging_sp = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo_sp,
            None,
            bank_sp.resolved_prefill,
            bank_sp.tile_order,
        )?;
        let spark_total = 128u64 << 30;
        let layout_sp = make_layout_options(vec![total], spark_total, Some(manifest.clone()));
        let (off_sp, off_sp_fits, _) = solve_fitq2_memory_layout(
            &catalog,
            &topo_sp,
            &bank_sp,
            &table_sp,
            &staging_sp,
            &layout_sp,
            &manifest,
            Some(spark_total),
        )?;
        assert!(off_sp_fits);
        let sp_proc = table_sp.spark_ranks[0].process_resident_bytes;
        let idle_sp = [
            Fitq2LiveSparkSample {
                free_bytes: spark_total - sp_proc,
                total_bytes: spark_total,
            },
            Fitq2LiveSparkSample {
                free_bytes: spark_total - sp_proc,
                total_bytes: spark_total,
            },
        ];
        let (live_sp, live_sp_fits, _) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo_sp,
            &bank_sp,
            &table_sp,
            &staging_sp,
            &layout_sp,
            &manifest,
            Some(spark_total),
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    total - startup_resident,
                    total,
                    0,
                    code_bytes,
                )]),
                spark: Some(&idle_sp),
            },
        )?;
        assert!(live_sp_fits);
        assert_eq!(live_sp.devices[1].used_bytes(), off_sp.devices[1].used_bytes());
        assert_eq!(live_sp.devices[2].used_bytes(), off_sp.devices[2].used_bytes());

        // Spark rank 1 busy (only 4 GiB free) -> MUST refuse!
        let busy_sp = [
            idle_sp[0],
            Fitq2LiveSparkSample {
                free_bytes: 4 << 30,
                total_bytes: spark_total,
            },
        ];
        let (_, busy_sp_fits, busy_sp_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo_sp,
            &bank_sp,
            &table_sp,
            &staging_sp,
            &layout_sp,
            &manifest,
            Some(spark_total),
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    total - startup_resident,
                    total,
                    0,
                    code_bytes,
                )]),
                spark: Some(&busy_sp),
            },
        )?;
        assert!(!busy_sp_fits, "busy Spark rank 1 must refuse launch");
        assert!(
            busy_sp_hints.iter().any(|h| h.what.contains("Spark rank 1")),
            "expected Spark rank 1 refusal hint, got: {busy_sp_hints:?}"
        );

        // --- 4. Invalid live samples fail closed with Err ---
        assert!(
            solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo1,
                &bank1,
                &table1,
                &staging1,
                &layout1,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                        total + 1,
                        total,
                        0,
                        0,
                    )]),
                    spark: None,
                },
            )
            .is_err(),
            "free_bytes > total_bytes must fail closed"
        );
        assert!(
            solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo2,
                &bank2,
                &table2,
                &staging2,
                &layout2,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[idle_r0]),
                    spark: None,
                },
            )
            .is_err(),
            "mismatched RTX live sample count must fail closed"
        );
        Ok(())
    }

    #[test]
    fn fitq2_deployment_spec_coordinator_only_bank_and_auto_spark_fallback() -> Result<()> {
        use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;

        // Build a separated SM120-only coordinator bank (only rtx-tp1/rtx-tp2; zero tp*-rank*).
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let pkg = super::super::package_name(&QWEN4_FITQ2_3BPW_PAIR);
        let pkg_root = bank_dir.path().join("exl3").join(&pkg);
        for entry in std::fs::read_dir(&pkg_root)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("tp") {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
        for world in [1usize, 2, 4, 8] {
            assert!(!super::super::pkg_root_has_spark_layouts(&pkg_root, world)?);
        }

        static FAMILIES: [&dyn Family; 1] = [&crate::plan::families::qwen4_moe::QWEN4_MOE];
        let input = PlanInput::open_with_families(snap_dir.path(), &FAMILIES)?;
        let base_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest.clone()));
        let base_opts = PlanOptions {
            spark_budget_bytes: Some(128 << 30),
            inventory_host_memory: Some((256 << 30, 192 << 30)),
            layout: Some(base_layout),
            ..Default::default()
        };

        // 1. 1x RTX (0 Sparks) + 1x RTX + 2 Sparks + 1x RTX + 4 Sparks all build valid DeploymentSpecs.
        for (sparks, expected_unit, expected_waves, expected_span) in [
            (0usize, 4096u64, 1u64, 4096u64),
            (2, 2752, 3, 8256),
            (4, 2752, 3, 8256),
        ] {
            let report = input.plan_spark_count(&base_opts, 6, Some(sparks))?;
            assert!(report.fits && report.placement_supported && report.executable(), "sparks={sparks}: {:?}", report.hints);
            assert_eq!(report.max_image_tokens, Some(1024));
            assert_eq!(report.encoder_plan_hash.len(), 64);
            assert!(report.encoder_plan_hash.bytes().all(|b| b.is_ascii_hexdigit()));
            let deploy_opts = DeploymentOptions {
                rtx_gpus: 1,
                speculator: "off".into(),
                ..Default::default()
            };
            let deploy = DeploymentSpec::from_report(&report, &deploy_opts)?;
            assert_eq!(deploy.family, "qwen4_moe");
            assert_eq!(deploy.prefill_unit_rows, expected_unit);
            assert_eq!(deploy.prefill_waves, expected_waves);
            assert_eq!(deploy.prefill_span_rows, expected_span);
            assert_eq!(deploy.prefill_reserve_rows, RESERVE_ROWS);
            assert!(deploy.prefill_reserve_rows <= RESERVE_ROWS);
            // Round-trip: feeding `deploy.prefill_reserve_rows` back into both `prefill_shape`
            // and the planner must validate and yield the identical prefill shape.
            let roundtrip_shape = prefill_shape(
                sparks,
                crate::plan::families::qwen4_moe::prefill_limits(sparks == 0),
                PrefillOverrides {
                    reserve_rows: Some(deploy.prefill_reserve_rows),
                    ..Default::default()
                },
            )?;
            assert_eq!(
                (
                    roundtrip_shape.unit_rows,
                    roundtrip_shape.waves,
                    roundtrip_shape.span_rows,
                ),
                (expected_unit, expected_waves, expected_span),
                "sparks={sparks} prefill_shape round-trip mismatch"
            );
            let mut roundtrip_opts = base_opts.clone();
            roundtrip_opts.layout.as_mut().unwrap().prefill_reserve_rows =
                Some(deploy.prefill_reserve_rows);
            let roundtrip_report = input.plan_spark_count(&roundtrip_opts, 6, Some(sparks))?;
            assert!(
                roundtrip_report.fits
                    && roundtrip_report.placement_supported
                    && roundtrip_report.executable(),
                "sparks={sparks} planner round-trip failed: {:?}",
                roundtrip_report.hints
            );
            let roundtrip_deploy = DeploymentSpec::from_report(&roundtrip_report, &deploy_opts)?;
            assert_eq!(
                (
                    roundtrip_deploy.prefill_unit_rows,
                    roundtrip_deploy.prefill_waves,
                    roundtrip_deploy.prefill_span_rows,
                    roundtrip_deploy.prefill_reserve_rows,
                ),
                (expected_unit, expected_waves, expected_span, RESERVE_ROWS)
            );
            assert_eq!(deploy.spark_expert_world, sparks);
            assert_eq!(deploy.spark_roles.len(), sparks);
            if sparks == 0 {
                assert!(deploy.artifact_requirements.spark_packages.is_empty());
            } else {
                assert_eq!(deploy.spark_roles[0].layers.len(), 40);
                let expected_layouts: Vec<String> =
                    (0..sparks).map(|r| format!("tp{sparks}-rank{r}/m1")).collect();
                assert_eq!(
                    deploy.artifact_requirements.spark_packages.get(&format!("exl3/{pkg}")),
                    Some(&expected_layouts)
                );
            }
        }

        // A Spark reserved for a sidecar leaves all 40 expert layers on the RTX.
        let mut local = base_opts.clone();
        local.layout.as_mut().unwrap().onboard =
            Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(40));
        let report = input.plan_spark_count(&local, 6, Some(1))?;
        assert!(report.fits && report.executable(), "{:?}", report.hints);
        let deploy_opts = DeploymentOptions {
            rtx_gpus: 1,
            speculator: "off".into(),
            ..Default::default()
        };
        let deploy = DeploymentSpec::from_report(&report, &deploy_opts)?;
        assert_eq!(deploy.spark_expert_world, 0);
        assert_eq!((deploy.prefill_unit_rows, deploy.prefill_waves), (4096, 1));
        local.layout.as_mut().unwrap().prefill_lanes = 3;
        let error = input.plan_spark_count(&local, 6, Some(1)).unwrap_err();
        assert!(error.to_string().contains("unsupported prefill shape"), "{error}");

        // 1b. Explicit fitted reserves stay distinct from `prefill_span_rows` and round-trip cleanly:
        //     - 2 Sparks with reserve=6080 -> 3 x 2048 = 6144 span, reserve=6080 (<= 8192).
        //     - 0 Sparks with reserve=4096 -> 1 x 2048 = 2048 span, reserve=4096 (<= 8192).
        for (sparks, explicit_reserve, want_unit, want_waves, want_span) in [
            (2usize, 6080u64, 2048u64, 3u64, 6144u64),
            (0usize, 4096u64, 2048u64, 1u64, 2048u64),
        ] {
            let mut explicit_opts = base_opts.clone();
            explicit_opts.layout.as_mut().unwrap().prefill_reserve_rows = Some(explicit_reserve);
            let report = input.plan_spark_count(&explicit_opts, 6, Some(sparks))?;
            assert!(
                report.fits && report.placement_supported && report.executable(),
                "sparks={sparks} reserve={explicit_reserve}: {:?}",
                report.hints
            );
            let deploy_opts = DeploymentOptions {
                rtx_gpus: 1,
                speculator: "off".into(),
                ..Default::default()
            };
            let deploy = DeploymentSpec::from_report(&report, &deploy_opts)?;
            assert_eq!(
                (
                    deploy.prefill_unit_rows,
                    deploy.prefill_waves,
                    deploy.prefill_span_rows,
                    deploy.prefill_reserve_rows,
                ),
                (want_unit, want_waves, want_span, explicit_reserve)
            );
            let rt_shape = prefill_shape(
                sparks,
                crate::plan::families::qwen4_moe::prefill_limits(sparks == 0),
                PrefillOverrides {
                    reserve_rows: Some(deploy.prefill_reserve_rows),
                    ..Default::default()
                },
            )?;
            assert_eq!(
                (rt_shape.unit_rows, rt_shape.waves, rt_shape.span_rows),
                (want_unit, want_waves, want_span)
            );
        }

        // 1c. Layout-omitted staging plan also reports `RESERVE_ROWS` (8192) separately from 8256 span.
        let mut no_layout_opts = base_opts.clone();
        no_layout_opts.layout = None;
        let no_layout_report = input.plan_spark_count(&no_layout_opts, 6, Some(2))?;
        assert_eq!(no_layout_report.prefill_span_rows, Some(8256));
        assert_eq!(no_layout_report.prefill_reserve_rows, Some(RESERVE_ROWS));

        // 2. Auto Spark selection with --available-sparks 6 skips non-dividing 6 & 5 and lands on 4 Sparks!
        let auto = input.plan_spark_count(&base_opts, 6, None)?;
        assert_eq!(auto.spark_ranks, 4);
        assert!(auto.fits && auto.placement_supported && auto.executable(), "{:?}", auto.hints);
        assert!(auto.spark_count_warning.is_some());

        // 3. Explicit non-dividing Spark counts (3 and 6) fail closed.
        for bad in [3usize, 6] {
            assert!(
                input.plan_spark_count(&base_opts, 6, Some(bad)).is_err(),
                "explicit --sparks {bad} must fail closed"
            );
        }

        // 4. World-scoped Spark layout scan: leftover broken `tp2-rank0` (without `tp2-rank1`)
        //    alongside valid `rtx-tp1` does NOT block a 4-Spark remote deployment, while
        //    a 2-Spark plan still fails closed on the incomplete local TP2 bank.
        std::fs::create_dir_all(pkg_root.join("tp2-rank0"))?;
        assert!(super::super::pkg_root_has_spark_layouts(&pkg_root, 2)?);
        assert!(!super::super::pkg_root_has_spark_layouts(&pkg_root, 4)?);
        assert!(!super::super::pkg_root_has_spark_layouts(&pkg_root, 8)?);
        let remote_4 = input.plan_spark_count(&base_opts, 6, Some(4))?;
        assert!(
            remote_4.fits && remote_4.placement_supported && remote_4.executable(),
            "leftover tp2-rank0 must not block 4-Spark remote plan: {:?}",
            remote_4.hints
        );
        let broken_2 = input.plan_spark_count(&base_opts, 6, Some(2))?;
        assert!(
            !broken_2.fits && !broken_2.placement_supported,
            "incomplete local tp2-rank0 must fail closed for 2-Spark plan"
        );
        std::fs::remove_dir_all(pkg_root.join("tp2-rank0"))?;

        // 5. `pkg_root_has_spark_layouts` propagates I/O errors (missing dir, non-dir, and
        //    non-listable chmod 0111 dir) instead of silently downgrading to census-only.
        assert!(super::super::pkg_root_has_spark_layouts(&pkg_root.join("does-not-exist"), 4).is_err());
        let file_path = bank_dir.path().join("not-a-dir");
        std::fs::write(&file_path, b"x")?;
        assert!(super::super::pkg_root_has_spark_layouts(&file_path, 4).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            struct ModeGuard {
                path: std::path::PathBuf,
                mode: u32,
            }
            impl Drop for ModeGuard {
                fn drop(&mut self) {
                    let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(self.mode));
                }
            }
            let orig_mode = std::fs::metadata(&pkg_root)?.permissions().mode();
            // Searchable (execute-only) but non-listable: `rtx-tp1` is still reachable by direct
            // path, so silently swallowing `read_dir` EACCES would bypass Spark verification!
            let _guard = ModeGuard {
                path: pkg_root.clone(),
                mode: orig_mode,
            };
            std::fs::set_permissions(&pkg_root, std::fs::Permissions::from_mode(0o111))?;
            if std::fs::read_dir(&pkg_root).is_err() {
                assert!(
                    super::super::pkg_root_has_spark_layouts(&pkg_root, 4).is_err(),
                    "non-listable pkg_root must propagate EACCES instead of returning Ok(false)"
                );
                let refused = input.plan_spark_count(&base_opts, 6, Some(4))?;
                assert!(
                    !refused.fits && !refused.placement_supported,
                    "non-listable pkg_root must fail verification closed"
                );
            }
        }

        // 6. Coordinator-only bank still fails closed if coordinator rtx-tp1 manifest is missing!
        std::fs::remove_file(pkg_root.join("rtx-tp1/m2752/v41_exl3.json"))?;
        let broken = input.plan_spark_count(&base_opts, 6, Some(2))?;
        assert!(!broken.fits && !broken.placement_supported);
        Ok(())
    }

    /// Helper: append a sparse extra shard to a `write_qwen4_fitq2_snapshot` directory carrying
    /// realistic host-mapped E4M3 PLE table shards (`128 × 160 MiB = 20,480 MiB`), unmounted
    /// `model.visual.*` weights (`893,142,496 B`), and CPU `NgramHasher` tables (`280 B`) — the
    /// exact off-GPU `Kind::Exact` payload that previously caused the `-21.37 GB` Bug 4A GPU
    /// overcharge.
    fn attach_off_gpu_exact_records_to_snapshot(dir: &std::path::Path) -> Result<u64> {
        use std::io::Write;
        let manifest_path = dir.join(cuteafd_loader_io::formats::fitq2::MANIFEST);
        let index_path = dir.join(cuteafd_loader_io::formats::fitq2::INDEX);
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;

        let prev_total = manifest["meta"]["shards"].as_array().unwrap().len();
        let new_total = prev_total + 1;
        let shard_idx = prev_total;
        let shard_file = format!("model-{:05}-of-{:05}.safetensors", new_total, new_total);

        // Rename existing `model-0000{i}-of-0000{prev_total}` shards to `of-0000{new_total}` so
        // FITQ 2.0 canonical shard-filename validation passes.
        let mut renames = std::collections::HashMap::new();
        for (idx, shard_meta) in manifest["meta"]["shards"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            let old_name = shard_meta["file"].as_str().unwrap().to_owned();
            let new_name = format!("model-{:05}-of-{:05}.safetensors", idx + 1, new_total);
            std::fs::rename(dir.join(&old_name), dir.join(&new_name))?;
            shard_meta["file"] = serde_json::json!(new_name);
            renames.insert(old_name, new_name);
        }
        for val in index["weight_map"].as_object_mut().unwrap().values_mut() {
            if let Some(old) = val.as_str() {
                if let Some(new_name) = renames.get(old) {
                    *val = serde_json::json!(new_name);
                }
            }
        }

        let mut header_entries = Vec::<(String, &'static str, Vec<usize>, u64, u64)>::new();
        let mut cursor = 0u64;
        let mut push_part = |key: &str, dtype: &'static str, shape: Vec<usize>, len: u64| {
            if len >= 256 && cursor % 256 != 0 {
                let pad = 256 - (cursor % 256);
                header_entries.push((
                    format!("__offgpu_pad_{cursor}"),
                    "U8",
                    vec![pad as usize],
                    cursor,
                    cursor + pad,
                ));
                cursor += pad;
            }
            let start = cursor;
            cursor += len;
            header_entries.push((key.to_owned(), dtype, shape, start, cursor));
            index["weight_map"]
                .as_object_mut()
                .unwrap()
                .insert(key.to_owned(), serde_json::json!(shard_file));
        };

        let tensors = manifest["tensors"].as_object_mut().unwrap();
        let mut off_gpu_total = 0u64;

        // 128 E4M3 PLE shards (`[1_250_028, 128]` ≈ 160,003,584 B each -> 20,480,458,752 B total).
        let ple_rows = 1_250_028usize;
        let ple_shard_bytes = (ple_rows * 128) as u64;
        for s in 0..128usize {
            let key = format!("offgpu_ple_{s}");
            push_part(&key, "F8_E4M3", vec![ple_rows, 128], ple_shard_bytes);
            tensors.insert(
                format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                ),
                serde_json::json!({
                    "kind": "exact",
                    "dtype": "F8_E4M3",
                    "shape": [ple_rows, 128],
                    "layer": 1,
                    "role": "native",
                    "shard": shard_idx,
                    "parts": {"data": key},
                }),
            );
            off_gpu_total += ple_shard_bytes;
        }
        // Unmounted vision weights (`893,142,496 B`).
        let vision_bytes = 893_142_496u64;
        push_part(
            "offgpu_vision",
            "BF16",
            vec![(vision_bytes / 2) as usize],
            vision_bytes,
        );
        tensors.insert(
            "model.visual.blocks.0.attn.qkv.weight".into(),
            serde_json::json!({
                "kind": "exact",
                "dtype": "BF16",
                "shape": [(vision_bytes / 2) as usize],
                "layer": -1,
                "role": "native",
                "shard": shard_idx,
                "parts": {"data": "offgpu_vision"},
            }),
        );
        off_gpu_total += vision_bytes;

        // CPU `NgramHasher` tables (`280 B` total).
        for (leaf, len) in [
            ("layer_multipliers", 3usize),
            ("ngram_heads_offsets", 16usize),
            ("ngram_heads_vocab_sizes", 16usize),
        ] {
            let key = format!("offgpu_cpu_{leaf}");
            let bytes = (len * 8) as u64;
            push_part(&key, "I64", vec![len], bytes);
            tensors.insert(
                format!("model.language_model.layers.1.ple.ple_embedding.{leaf}"),
                serde_json::json!({
                    "kind": "exact",
                    "dtype": "I64",
                    "shape": [len],
                    "layer": 1,
                    "role": "native",
                    "shard": shard_idx,
                    "parts": {"data": key},
                }),
            );
            off_gpu_total += bytes;
        }

        // Write sparse 16 KiB-aligned safetensors file for the extra shard.
        let mut body = String::from(
            r#"{"__metadata__":{"format":"fitq","version":"2.0","tile_order":"input_major","manifest":"fitq_manifest.json"}"#,
        );
        for (key, dtype, shape, start, end) in &header_entries {
            body.push(',');
            body.push_str(&serde_json::to_string(key)?);
            body.push_str(&format!(
                r#":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{start},{end}]}}"#
            ));
        }
        let probe = format!(
            r#","__fitq_shard_pad":{{"dtype":"U8","shape":[16383],"data_offsets":[{cursor},{}]}}}}"#,
            cursor + 16383
        );
        let mut data_offset = ((body.len() + probe.len() + 8) as u64).next_multiple_of(256);
        let total_bytes = loop {
            let total = (data_offset + cursor).next_multiple_of(16384);
            let pad = total - (data_offset + cursor);
            let mut json_str = body.clone();
            if pad > 0 {
                json_str.push_str(&format!(
                    r#","__fitq_shard_pad":{{"dtype":"U8","shape":[{pad}],"data_offsets":[{cursor},{}]}}"#,
                    cursor + pad
                ));
            }
            json_str.push('}');
            let raw_len = json_str.len() as u64;
            if raw_len + 8 <= data_offset && (data_offset - 8 - raw_len) < 256 {
                let header_len = (data_offset - 8) as usize;
                let file = std::fs::File::create(dir.join(&shard_file))?;
                {
                    let mut w = std::io::BufWriter::new(&file);
                    w.write_all(&(header_len as u64).to_le_bytes())?;
                    w.write_all(json_str.as_bytes())?;
                    w.write_all(&vec![b' '; header_len - json_str.len()])?;
                    w.flush()?;
                }
                file.set_len(total)?;
                break total;
            }
            data_offset = (raw_len + 8).next_multiple_of(256);
        };

        manifest["meta"]["shards"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "file": shard_file,
                "bytes": total_bytes,
                "data_offset": data_offset,
                "sha256": "0".repeat(64),
            }));
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        std::fs::write(&index_path, serde_json::to_vec(&index)?)?;
        Ok(off_gpu_total)
    }

    /// Bug 4A & Review #3983 I-4 regression (`#930` / `#1040` / live job `#30877`):
    /// Host-mapped PLE n-gram table shards (~20.48 GB), unmounted `model.visual.*` (~893 MB),
    /// and CPU `NgramHasher` tables MUST NOT be charged to RTX GPU VRAM OR reported as GPU
    /// resident in `#1061` `resident_accounting` — both admission and `resident_accounting`
    /// report the exact GPU-resident `plan_fitq2_exact_coordinator_arenas` bytes
    /// (`1,799,231,232 B` on 1-RTX, split by layer owner across `rtx0`/`rtx1` on 2-RTX),
    /// keeping the `21.37 GB` off-GPU inventory separated in `off_gpu_exact_bytes` /
    /// `host_mapped_ple_bytes`.
    #[test]
    fn fitq2_exact_gpu_arena_and_resident_accounting_exclude_off_gpu_exact_records() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        spec.include_default_ple_shard = false;
        write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;
        let off_gpu_bytes = attach_off_gpu_exact_records_to_snapshot(snap_dir.path())?;
        assert_eq!(off_gpu_bytes, 20_480_458_752 + 893_142_496 + 280);

        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        assert_eq!(catalog.ple_row_bytes, 128);
        assert_eq!(catalog.ple_table_bytes, 20_480_458_752);
        assert_eq!(
            catalog.stored_exact_bytes,
            1_797_187_842 + 20_480_458_752 + 893_142_496 + 280,
            "manifest exact inventory includes 631 mounted GPU records + 21.37 GB off-GPU records"
        );

        let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
        let inv = cuteafd_loader_plan::plan::fitq2::Inventory {
            exact_bytes: catalog.stored_exact_bytes,
            dense_bytes: catalog.stored_dense_bytes,
            routed_bytes: catalog.stored_routed_bytes,
            input_sign_bytes: catalog.stored_sign_bytes,
            inactive_bytes: catalog.stored_inactive_bytes,
            stored_bytes: catalog.stored_exact_bytes
                + catalog.stored_dense_bytes
                + catalog.stored_routed_bytes
                + catalog.stored_sign_bytes
                + catalog.stored_inactive_bytes,
            routed_tp: 1,
            ..Default::default()
        };

        for rtx in [1usize, 2] {
            let topo =
                Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
            let owners = topo.layer_owners(None)?;
            let (expected_arenas, _) =
                plan_fitq2_exact_coordinator_arenas(&view, &catalog.geometry, &owners, rtx, true)?;
            let expected_total_gpu_exact: u64 =
                expected_arenas.iter().map(|a| a.bytes() as u64).sum();
            let bank = verify_program_bank(
                &catalog,
                &topo,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &vec![188; rtx],
            )?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            let staging = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo,
                None,
                bank.resolved_prefill,
                bank.tile_order,
            )?;
            staging.verify_memory_table_parity(&catalog, &table)?;
            assert_eq!(staging.off_gpu_exact_bytes, off_gpu_bytes);
            assert_eq!(staging.host_mapped_ple_bytes, 20_480_458_752);
            assert_eq!(staging.accounting.exact_bytes, expected_total_gpu_exact);
            assert_eq!(staging.accounting.other_bytes, 0);

            let layout_opts =
                make_layout_options(vec![101_973_491_712; rtx], 128 << 30, Some(manifest.clone()));
            let (mem, fits, hints) = solve_fitq2_memory_layout(
                &catalog,
                &topo,
                &bank,
                &table,
                &staging,
                &layout_opts,
                &manifest,
                None,
            )?;
            assert!(fits, "rtx={rtx} must fit without off-GPU exact bloat: {hints:?}");
            if rtx == 1 {
                assert_eq!(table.rtx_ranks[0].exact_weight_bytes, 1_799_231_232);
                assert_eq!(staging.rtx_accounting[0].exact_bytes, 1_799_231_232);
                assert_eq!(staging.accounting.exact_bytes, 1_799_231_232);
            }
            for rank in 0..rtx {
                let expected_rank_bytes = expected_arenas[rank].bytes() as u64;
                assert_eq!(table.rtx_ranks[rank].exact_arena, expected_arenas[rank]);
                assert_eq!(table.rtx_ranks[rank].exact_weight_bytes, expected_rank_bytes);
                assert_eq!(staging.rtx_accounting[rank].exact_bytes, expected_rank_bytes);
                assert_eq!(staging.recompute_rtx_accounting(rank)?, staging.rtx_accounting[rank]);
                let exact_item = mem.devices[rank]
                    .items
                    .iter()
                    .find(|i| i.group == "FITQ2 exact checkpoint tensors")
                    .expect("FITQ2 exact checkpoint tensors item");
                assert_eq!(exact_item.bytes, expected_rank_bytes);
            }

            // Published `ExecutablePlan.accounting` (which `loader-plan` publishes as
            // `report.fitq2.resident_accounting`) must also report ONLY GPU-resident exact bytes.
            let options = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(0),
                layout: Some(layout_opts),
                ..Default::default()
            };
            let ctx = Fitq2PlanContext {
                input: &input,
                view: &view,
                options: &options,
                inventory: &inv,
                rtx_gpus: rtx,
                attention_placement: AttentionPlacement::Layers,
            };
            let exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                .fitq2_executable_plan(&ctx)?
                .context("expected ExecutablePlan")?;
            assert!(exec.fits);
            assert_eq!(exec.accounting.exact_bytes, expected_total_gpu_exact);
            if rtx == 1 {
                assert_eq!(exec.accounting.exact_bytes, 1_799_231_232);
            }
        }
        Ok(())
    }

    /// Bugs 4B & 4C regression (`#930` / `#1040` / live job `#30877`):
    /// Verifies exact byte-for-byte workspace (`1,342,730,596 B` using `qwen4moe_*` prefill
    /// `m4096` + decode `m64` scratch, mapped PLE gather ring, and workspace page maps),
    /// `token selector` (`768 B`), KV (`23,194,471,680 B`), prefix (`129,088,832 B`), SM120
    /// portable `driver page tables` (`69,206,016 B` = 66 MiB across all portable pinned backings,
    /// vs `#30877`'s `67,108,864 B` = 64 MiB for the 128 x 256 MiB host prefix chunks alone),
    /// `driver stream slabs` (`4,194,304 B` = 4 MiB), concrete SM120 `allocation granularity`,
    /// 2-RTX PLE/hop/TP2 owners, and concrete `1rtx+2sparks` / `1rtx+4sparks` `"Spark intake planes"`.
    #[test]
    fn fitq2_step_workspace_runtime_granularity_pte_and_spark_intake_match_30877() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        spec.include_default_ple_shard = false;
        write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;
        attach_off_gpu_exact_records_to_snapshot(snap_dir.path())?;

        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;

        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        // --- 1. 1x RTX matching live job `#30877` geometry (`pool=2,000,128`, `slots=16`, Auto 32 GiB host cache) ---
        // Pin `#30877`'s exact historical pool width (`2,000,128` tokens, captured prior to `#1094`
        // auto-growth) so every byte assertion stays non-tautologically tied to `#30877`.
        let topo1 = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank1 = verify_program_bank(
            &catalog,
            &topo1,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table1 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo1,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging1 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo1,
            None,
            bank1.resolved_prefill,
            bank1.tile_order,
        )?;
        let mut layout1 =
            make_layout_options(vec![101_973_491_712], 128 << 30, Some(manifest.clone()));
        layout1.context_tokens = 262_144;
        layout1.pool_tokens = Some(2_000_128);
        layout1.concurrency = 16;
        layout1.state_slots = Some(16);
        layout1.host_cache_bytes = None; // Auto -> 32 GiB (128 x 256 MiB chunks) on 256 GiB host
        layout1.host_memory = Some((256 << 30, 200 << 30));

        let (mem1, fits1, hints1) = solve_fitq2_memory_layout(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
        )?;
        assert!(fits1, "1x RTX must fit: {hints1:?}");
        assert_eq!(mem1.pool_tokens, 2_000_128);
        let d0 = &mem1.devices[0];
        let item_bytes = |group: &str| -> u64 {
            d0.items
                .iter()
                .filter(|i| i.group == group)
                .map(|i| i.bytes)
                .sum()
        };
        assert_eq!(item_bytes("FITQ2 exact checkpoint tensors"), 1_799_231_232);
        assert_eq!(item_bytes("FITQ2 RTX routed scratch"), 182_750_260);
        // Exact `#30877` `scopes["workspace"]` == `decode + prefill + step workspace page maps`!
        let step_workspace_total = item_bytes("decode step workspace")
            + item_bytes("prefill step workspace")
            + item_bytes("step workspace page maps");
        assert_eq!(step_workspace_total, 1_342_730_596);
        assert_eq!(item_bytes("step workspace page maps"), 10_156_900);
        assert_eq!(item_bytes("token selector"), 768);
        // Exact `#30877` `scopes["kv"]` and `scopes["prefix"]`!
        let kv_total = item_bytes("GQA KV record pool")
            + item_bytes("GDN/PLE active sequence state")
            + item_bytes("GDN/PLE replay workspace");
        assert_eq!(kv_total, 23_194_471_680);
        assert_eq!(item_bytes("prefix mark arena"), 129_088_832);
        // SM120 portable `driver page tables`: `#30877`'s live audit records `67,108,864 B`
        // (64 MiB) for the 128 x 256 MiB host prefix chunks alone (`unclaimed: pinned host
        // mapping: 128 chunks`); the SM120 portable PTE model sums logical PTEs across ALL
        // portable pinned backings (prefix + PLE staging + pinned logits + selector/GDN commit +
        // retained uploads) and rounds up to 2 MiB -> `69,206,016 B` (66 MiB, +2 MiB).
        assert_eq!(item_bytes(DRIVER_PAGE_TABLES_GROUP), 69_206_016);
        assert_eq!(item_bytes("driver stream slabs"), 4_194_304);
        // SM120 sizes-only granularity forecast matches `#30877`'s live `granularity.tail`
        // (`40,240,096 B` on 3bpw/4bpw) bit-for-bit.
        assert_eq!(item_bytes(ALLOCATION_GRANULARITY_GROUP), 40_240_096);
        assert_eq!(
            d0.used_bytes(),
            d0.items.iter().map(|i| i.bytes).sum::<u64>(),
            "every charged byte must belong to a named MemoryItem"
        );

        // --- 2. 2x RTX: rank 0 owns PLE (+95.5 MB decode step), both ranks carry hops & TP2 ---
        let topo2 = Qwen4Fitq2Topology::new(2, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank2 = verify_program_bank(
            &catalog,
            &topo2,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let table2 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo2,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging2 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo2,
            None,
            bank2.resolved_prefill,
            bank2.tile_order,
        )?;
        let mut layout2 = layout1.clone();
        layout2.rtx_bytes = vec![101_973_491_712; 2];
        let (mem2, fits2, hints2) = solve_fitq2_memory_layout(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
        )?;
        assert!(fits2, "2x RTX must fit: {hints2:?}");
        let r0_dec = mem2.devices[0]
            .items
            .iter()
            .find(|i| i.group == "decode step workspace")
            .unwrap()
            .bytes;
        let r1_dec = mem2.devices[1]
            .items
            .iter()
            .find(|i| i.group == "decode step workspace")
            .unwrap()
            .bytes;
        assert_eq!(
            r0_dec - r1_dec,
            (234_881_024 - 139_493_376) + 64 * 16 * (8 + 128),
            "rank 0 PLE decode scratch + gather ring delta vs rank 1"
        );
        for rank in 0..2 {
            assert_eq!(
                mem2.devices[rank]
                    .items
                    .iter()
                    .find(|i| i.group == "residual hops")
                    .expect("2x RTX residual hops")
                    .bytes,
                67_108_864,
                "2x RTX rank {rank} residual hops (1 x 4096 x 8192 x 2 B)"
            );
            assert_eq!(
                mem2.devices[rank]
                    .items
                    .iter()
                    .find(|i| i.group == "residual hop control")
                    .expect("2x RTX residual hop control")
                    .bytes,
                256,
                "2x RTX rank {rank} residual hop control"
            );
            assert_eq!(
                mem2.devices[rank]
                    .items
                    .iter()
                    .find(|i| i.group == "expert receive")
                    .expect("2x RTX TP2 expert receive")
                    .bytes,
                67_108_864,
                "2x RTX rank {rank} TP2 FP32 partial expert receive (2 x 4096 x 2048 x 4 B)"
            );
        }

        // --- 3. 1x RTX + 2 Sparks & 1x RTX + 4 Sparks: concrete `Spark intake planes` on rtx0 ---
        // Each rank owns 1 combined return plane: `3 waves x 2752 rows x 2048 hidden x 2 B =
        // 33,816,576 B`, plus `4,096 B` DMA_BUF export alignment = `33,820,672 B` per Spark rank.
        for (sparks, expected_intake) in [(2usize, 67_641_344u64), (4, 135_282_688)] {
            let topo_sp =
                Qwen4Fitq2Topology::new(1, sparks, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let bank_sp = verify_program_bank(
                &catalog,
                &topo_sp,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188],
            )?;
            let table_sp = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo_sp,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            let staging_sp = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo_sp,
                None,
                bank_sp.resolved_prefill,
                bank_sp.tile_order,
            )?;
            let (mem_sp, fits_sp, hints_sp) = solve_fitq2_memory_layout(
                &catalog,
                &topo_sp,
                &bank_sp,
                &table_sp,
                &staging_sp,
                &layout1,
                &manifest,
                Some(128 << 30),
            )?;
            assert!(fits_sp, "1rtx+{sparks}sparks must fit: {hints_sp:?}");
            let actual_intake = mem_sp.devices[0]
                .items
                .iter()
                .find(|i| i.group == "Spark intake planes")
                .expect("rtx0 must charge Spark intake planes")
                .bytes;
            assert_eq!(actual_intake, expected_intake, "1rtx+{sparks}sparks intake bytes");
            assert_eq!(mem_sp.devices.len(), 1 + sparks);
        }
        Ok(())
    }

    /// Review #3983 I-2 regression: `solve_fitq2_memory_layout` MUST fail closed (never `.unwrap_or(0)`)
    /// if any required step program from the shared runtime `workspace_scratch_programs` /
    /// `workspace_index_topk_program` list is missing or has `capacity_rows` below the step width.
    #[test]
    fn fitq2_step_scratch_fails_closed_on_missing_program_or_low_capacity() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topo = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank = verify_program_bank(
            &catalog,
            &topo,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            bank.resolved_prefill,
            bank.tile_order,
        )?;
        let layout = make_layout_options(vec![101_973_491_712], 128 << 30, Some(manifest.clone()));
        let original_doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;

        for missing in ["qwen4moe_gdn_projected_m4096", "qwen4moe_index_topk_m64", "qwen4moe_ple_fp8"] {
            let mut mutated = original_doc.clone();
            mutated["programs"]
                .as_array_mut()
                .unwrap()
                .retain(|p| p["name"] != missing);
            std::fs::write(&manifest, serde_json::to_vec(&mutated)?)?;
            let err = solve_fitq2_memory_layout(
                &catalog,
                &topo,
                &bank,
                &table,
                &staging,
                &layout,
                &manifest,
                None,
            )
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(missing),
                "missing program refusal must name {missing}, got: {msg}"
            );
        }

        // Low `capacity_rows` on a required prefill program must also fail closed.
        let mut low_cap = original_doc;
        for p in low_cap["programs"].as_array_mut().unwrap() {
            if p["name"] == "qwen4moe_gdn_projected_m4096" {
                p["capacity_rows"] = serde_json::json!(2048);
            }
        }
        std::fs::write(&manifest, serde_json::to_vec(&low_cap)?)?;
        let err = solve_fitq2_memory_layout(
            &catalog,
            &topo,
            &bank,
            &table,
            &staging,
            &layout,
            &manifest,
            None,
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("qwen4moe_gdn_projected_m4096") && msg.contains("capacity_rows"),
            "undersized capacity_rows refusal must name program and capacity_rows, got: {msg}"
        );
        Ok(())
    }

    /// Review #3983 N-3 regression: `solve_fitq2_memory_layout` must NEVER silently read live
    /// host RAM; omitting `layout.host_memory` when Auto host prefix sizing is active fails closed.
    #[test]
    fn fitq2_solver_requires_explicit_host_memory_for_auto_host_prefix() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topo = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank = verify_program_bank(
            &catalog,
            &topo,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            bank.resolved_prefill,
            bank.tile_order,
        )?;
        let mut layout = make_layout_options(vec![101_973_491_712], 128 << 30, Some(manifest.clone()));
        layout.host_cache_bytes = None;
        layout.host_memory = None;
        let err = solve_fitq2_memory_layout(
            &catalog,
            &topo,
            &bank,
            &table,
            &staging,
            &layout,
            &manifest,
            None,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("explicit host_memory"),
            "missing host_memory must fail closed instead of reading live RAM, got: {err:#}"
        );
        Ok(())
    }

    fn write_dflash2_fixture(dir: &std::path::Path) -> Result<()> {
        std::fs::write(
            dir.join("config.json"),
            include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
        )?;
        Ok(())
    }

    /// #1093: Qwen4 MoE native FITQ 2.0 external DFlash2 admission across `1rtx`, `2rtx`,
    /// `1rtx+2sparks`, and `1rtx+4sparks` (both `fp8` and `bf16` `draft_kv_cache`):
    /// - Exact rank-0 byte delta equals `MoeDrafter` owners + `CoreCharges::draft_requests`
    ///   + exact SM120 granularity delta + exact portable driver page-table delta.
    /// - `other_bytes == 0` on every RTX and Spark rank, `staging.verify_memory_table_parity` holds.
    /// - Rank 1 and every Spark rank carry ZERO `Category::Drafter` bytes and unchanged arenas.
    /// - Insufficient RTX rank-0 VRAM fails closed cleanly (`fits == false`) while target-only fits.
    #[test]
    fn fitq2_external_dflash2_exact_owner_deltas_across_topologies_and_oom_fail_closed() -> Result<()> {
        use cuteafd_core::GqaPlaneKvLayout;
        use cuteafd_loader_placement::placement::reserve;

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let draft_dir = tempfile::tempdir()?;
        write_dflash2_fixture(draft_dir.path())?;
        let parsed = ParsedDrafter::read(draft_dir.path())?;

        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        let topologies: &[(&str, usize, usize, usize, usize, usize)] = &[
            ("1rtx", 1, 0, 40, 4096, 1),
            ("2rtx", 2, 0, 40, 4096, 1),
            ("1rtx+2sparks", 1, 2, 0, 2752, 3),
            ("1rtx+4sparks", 1, 4, 0, 2752, 3),
        ];

        for &(label, rtx, sparks, onboard, prefill_rows, waves) in topologies {
            let topo = Qwen4Fitq2Topology::new(
                rtx,
                sparks,
                onboard,
                40,
                prefill_rows,
                waves,
                64,
                MountMode::DirectMount,
            )?;
            let sms = vec![188usize; rtx];
            let sequences = 8usize;
            let bank_off = verify_program_bank(
                &catalog,
                &topo,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &sms,
            )?;
            assert!(bank_off.draft_programs.is_empty(), "{label} off");
            assert!(bank_off.core_charges.draft_head.is_none(), "{label} off");

            let bank_on = verify_program_bank_with_draft(
                &catalog,
                &topo,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &sms,
                Some(Fitq2ExternalDraftBank {
                    parsed: &parsed,
                    sequences,
                }),
            )?;
            assert_eq!(
                bank_on.draft_programs,
                MoeDrafter::program_names(&parsed),
                "{label}: verified draft_bf16 programs must match MoeDrafter::program_names"
            );
            assert!(
                bank_on.core_charges.draft_head.is_some(),
                "{label}: external DFlash2 must admit trellis draft_head scratch"
            );

            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            let staging = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo,
                None,
                bank_on.resolved_prefill,
                bank_on.tile_order,
            )?;
            staging.verify_memory_table_parity(&catalog, &table)?;

            let draft_head_bytes: u64 = bank_on
                .core_charges
                .draft_requests()?
                .into_iter()
                .map(|(_, b)| b)
                .sum();
            assert!(draft_head_bytes > 0, "{label}: draft_head_bytes must be positive");

            let spark_budget = (sparks > 0).then_some(128u64 << 30);
            for draft_kv in [GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::Bf16] {
                let drafter = MoeDrafter::new(
                    &catalog.geometry,
                    &parsed,
                    sequences,
                    sequences,
                    188,
                    draft_kv,
                )?;
                let mut layout_off = make_layout_options(
                    vec![101_973_491_712; rtx],
                    128 << 30,
                    Some(manifest.clone()),
                );
                layout_off.pool_tokens = Some(131_072);
                layout_off.state_slots = Some(sequences as u64);
                layout_off.draft_kv_cache = draft_kv;

                let mut layout_on = layout_off.clone();
                layout_on.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());

                let (mem_off, fits_off, hints_off) = solve_fitq2_memory_layout_with_draft(
                    &catalog,
                    &topo,
                    &bank_off,
                    &table,
                    &staging,
                    &layout_off,
                    &manifest,
                    spark_budget,
                    Fitq2LiveSamples::default(),
                    None, None)?;
                assert!(fits_off, "{label} {draft_kv} off must fit: {hints_off:?}");

                let (mem_on, fits_on, hints_on) = solve_fitq2_memory_layout_with_draft(
                    &catalog,
                    &topo,
                    &bank_on,
                    &table,
                    &staging,
                    &layout_on,
                    &manifest,
                    spark_budget,
                    Fitq2LiveSamples::default(),
                    Some(Fitq2DraftAdmission::ExternalDflash(&drafter)), None)?;
                assert!(fits_on, "{label} {draft_kv} on must fit: {hints_on:?}");
                assert_eq!(mem_on.pool_tokens, mem_off.pool_tokens, "{label} {draft_kv} pinned pool");
                assert_eq!(mem_on.devices.len(), rtx + sparks, "{label} {draft_kv} device count");

                // Every RTX and Spark rank must maintain `other_bytes == 0`.
                for dev in &mem_on.devices {
                    assert!(
                        dev.items.iter().all(|i| i.group != "other"),
                        "{label} {draft_kv} {} has 'other' item",
                        dev.name()
                    );
                    let bd = reserve::breakdown_allocating_layout(dev, false);
                    assert_eq!(bd.other_bytes, 0, "{label} {draft_kv} {} other_bytes", dev.name());
                }

                // Rank 0 exact delta check: Drafter items + granularity delta + portable PTE delta.
                let r0_off = &mem_off.devices[0];
                let r0_on = &mem_on.devices[0];
                let item_sum = |dev: &DeviceLayout, group: &str| -> u64 {
                    dev.items.iter().filter(|i| i.group == group).map(|i| i.bytes).sum()
                };
                let drafter_sum_on: u64 = r0_on
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Drafter)
                    .map(|i| i.bytes)
                    .sum();
                let drafter_sum_off: u64 = r0_off
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Drafter)
                    .map(|i| i.bytes)
                    .sum();
                assert_eq!(drafter_sum_off, 0, "{label} {draft_kv} off drafter bytes");
                assert_eq!(
                    drafter_sum_on,
                    drafter.bytes() + draft_head_bytes,
                    "{label} {draft_kv}: rank 0 Category::Drafter must equal MoeDrafter + draft_head"
                );
                assert_eq!(
                    item_sum(r0_on, "compact core draft head"),
                    draft_head_bytes,
                    "{label} {draft_kv} draft head item"
                );
                for (_, group, reqs) in drafter.owners() {
                    let expected: u64 = reqs.iter().sum();
                    assert_eq!(item_sum(r0_on, group), expected, "{label} {draft_kv} {group}");
                }

                let off_total: u64 = r0_off.items.iter().map(|i| i.bytes).sum();
                let on_total: u64 = r0_on.items.iter().map(|i| i.bytes).sum();
                let gran_delta = item_sum(r0_on, ALLOCATION_GRANULARITY_GROUP) as i128
                    - item_sum(r0_off, ALLOCATION_GRANULARITY_GROUP) as i128;
                let pte_delta = item_sum(r0_on, DRIVER_PAGE_TABLES_GROUP) as i128
                    - item_sum(r0_off, DRIVER_PAGE_TABLES_GROUP) as i128;
                let actual_delta = on_total as i128 - off_total as i128;
                let expected_delta = (drafter.bytes() + draft_head_bytes) as i128
                    + gran_delta
                    + pte_delta;
                assert_eq!(
                    actual_delta, expected_delta,
                    "{label} {draft_kv}: rank 0 byte delta ({actual_delta}) != drafter+head+gran+pte ({expected_delta})"
                );

                // Rank 1 (2x RTX) and every Spark rank must carry ZERO Category::Drafter bytes
                // and unchanged Weights / Workspace / KV bytes.
                for idx in 1..mem_on.devices.len() {
                    let dev_off = &mem_off.devices[idx];
                    let dev_on = &mem_on.devices[idx];
                    let drafter_bytes: u64 = dev_on
                        .items
                        .iter()
                        .filter(|i| i.category == Category::Drafter)
                        .map(|i| i.bytes)
                        .sum();
                    assert_eq!(
                        drafter_bytes, 0,
                        "{label} {draft_kv} {} must not charge Category::Drafter",
                        dev_on.name()
                    );
                    for cat in [Category::Weights, Category::Workspace, Category::Kv] {
                        let cat_off: u64 = dev_off.items.iter().filter(|i| i.category == cat).map(|i| i.bytes).sum();
                        let cat_on: u64 = dev_on.items.iter().filter(|i| i.category == cat).map(|i| i.bytes).sum();
                        assert_eq!(
                            cat_on, cat_off,
                            "{label} {draft_kv} {} {:?} bytes must stay unchanged",
                            dev_on.name(),
                            cat
                        );
                    }
                }

                // OOM fail-closed check (on fp8): give rank 0 enough VRAM to fit target-only
                // with 1 MiB margin, but strictly below target + DFlash2 + draft head.
                if draft_kv == GqaPlaneKvLayout::Fp8 && sparks == 0 {
                    let off_total_r0: u64 = r0_off.items.iter().map(|i| i.bytes).sum();
                    let on_total_r0: u64 = r0_on.items.iter().map(|i| i.bytes).sum();
                    assert!(on_total_r0 > off_total_r0 + (64 << 20), "{label}: DFlash2 must add >64 MiB");
                    let tight_r0 = off_total_r0 + (8 << 20);
                    assert!(tight_r0 < on_total_r0, "{label}: tight budget must sit below on_total_r0");
                    let mut tight_off = layout_off.clone();
                    tight_off.rtx_bytes[0] = tight_r0;
                    let (_, fits_tight_off, hints_tight_off) = solve_fitq2_memory_layout_with_draft(
                        &catalog,
                        &topo,
                        &bank_off,
                        &table,
                        &staging,
                        &tight_off,
                        &manifest,
                        None,
                        Fitq2LiveSamples::default(),
                        None, None)?;
                    assert!(fits_tight_off, "{label}: tight budget must fit target-only: {hints_tight_off:?}");

                    let mut tight_on = layout_on.clone();
                    tight_on.rtx_bytes[0] = tight_r0;
                    let (_, fits_tight_on, hints_tight_on) = solve_fitq2_memory_layout_with_draft(
                        &catalog,
                        &topo,
                        &bank_on,
                        &table,
                        &staging,
                        &tight_on,
                        &manifest,
                        None,
                        Fitq2LiveSamples::default(),
                        Some(Fitq2DraftAdmission::ExternalDflash(&drafter)), None)?;
                    assert!(!fits_tight_on, "{label}: tight budget must refuse target + DFlash2");
                    assert!(!hints_tight_on.is_empty(), "{label}: OOM refusal must include hints");

                    // #1093 + #1094: Auto KV pool sizing grows past `DEFAULT_GPU_KV_TOKENS` with
                    // external DFlash2 while shrinking cleanly by the exact DFlash2 footprint.
                    let mut auto_off_opts = layout_off.clone();
                    auto_off_opts.pool_tokens = None;
                    let mut auto_on_opts = layout_on.clone();
                    auto_on_opts.pool_tokens = None;
                    let (auto_off, fits_auto_off, hints_auto_off) = MemoryPolicy::default().scoped(|| {
                        solve_fitq2_memory_layout_with_draft(
                            &catalog,
                            &topo,
                            &bank_off,
                            &table,
                            &staging,
                            &auto_off_opts,
                            &manifest,
                            None,
                            Fitq2LiveSamples::default(),
                            None, None)
                    })?;
                    let (auto_on, fits_auto_on, hints_auto_on) = MemoryPolicy::default().scoped(|| {
                        solve_fitq2_memory_layout_with_draft(
                            &catalog,
                            &topo,
                            &bank_on,
                            &table,
                            &staging,
                            &auto_on_opts,
                            &manifest,
                            None,
                            Fitq2LiveSamples::default(),
                            Some(Fitq2DraftAdmission::ExternalDflash(&drafter)), None)
                    })?;
                    assert!(fits_auto_off, "{label}: Auto target-only must fit: {hints_auto_off:?}");
                    assert!(fits_auto_on, "{label}: Auto target+DFlash2 must fit: {hints_auto_on:?}");
                    assert!(
                        auto_on.pool_tokens > cuteafd_core::serving_capacity::DEFAULT_GPU_KV_TOKENS,
                        "{label}: Auto target+DFlash2 pool ({}) must grow past DEFAULT_GPU_KV_TOKENS",
                        auto_on.pool_tokens
                    );
                    assert!(
                        auto_on.pool_tokens < auto_off.pool_tokens,
                        "{label}: Auto target+DFlash2 pool ({}) must shrink below target-only ({})",
                        auto_on.pool_tokens,
                        auto_off.pool_tokens
                    );
                    assert!(
                        auto_on.devices[0].used_bytes() <= auto_on.devices[0].capacity_bytes,
                        "{label}: Auto target+DFlash2 rank 0 must not exceed capacity"
                    );
                    auto_on_opts.pool_tokens = Some(auto_on.pool_tokens + QWEN_UNIT_ROWS as u64);
                    let (_, fits_auto_plus_one, _) = MemoryPolicy::default().scoped(|| {
                        solve_fitq2_memory_layout_with_draft(
                            &catalog,
                            &topo,
                            &bank_on,
                            &table,
                            &staging,
                            &auto_on_opts,
                            &manifest,
                            None,
                            Fitq2LiveSamples::default(),
                            Some(Fitq2DraftAdmission::ExternalDflash(&drafter)), None)
                    })?;
                    assert!(
                        !fits_auto_plus_one,
                        "{label}: Auto target+DFlash2 pool + 256 must fail closed"
                    );
                }
            }

            // Fail-closed: calling `solve_fitq2_memory_layout_with_draft` with `ExternalDflash`
            // whose context slots < admitted state_slots OR a bank verified WITHOUT
            // `Fitq2ExternalDraftBank` (no `draft_head`) must error.
            let drafter_fp8 = MoeDrafter::new(
                &catalog.geometry,
                &parsed,
                sequences,
                sequences,
                188,
                GqaPlaneKvLayout::Fp8,
            )?;
            let mut bad_layout = make_layout_options(
                vec![101_973_491_712; rtx],
                128 << 30,
                Some(manifest.clone()),
            );
            bad_layout.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
            bad_layout.state_slots = Some((sequences + 1) as u64);
            let slot_err = solve_fitq2_memory_layout_with_draft(
                &catalog,
                &topo,
                &bank_on,
                &table,
                &staging,
                &bad_layout,
                &manifest,
                spark_budget,
                Fitq2LiveSamples::default(),
                Some(Fitq2DraftAdmission::ExternalDflash(&drafter_fp8)), None)
            .unwrap_err();
            assert!(
                format!("{slot_err:#}").contains("context slots"),
                "{label}: undersized DFlash2 slots must fail closed, got: {slot_err:#}"
            );

            bad_layout.state_slots = Some(sequences as u64);
            let err = solve_fitq2_memory_layout_with_draft(
                &catalog,
                &topo,
                &bank_off,
                &table,
                &staging,
                &bad_layout,
                &manifest,
                spark_budget,
                Fitq2LiveSamples::default(),
                Some(Fitq2DraftAdmission::ExternalDflash(&drafter_fp8)), None)
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("draft head"),
                "{label}: missing draft_head must fail closed, got: {err:#}"
            );
        }
        Ok(())
    }

    /// #1093: `PlanInput::plan` (`executable_plan`) with `qwen4_moe_drafter_snapshot` across
    /// `1rtx`, `2rtx`, `1rtx+2sparks`, `1rtx+4sparks`, plus fail-closed checks for native MTP,
    /// warm DFlash2 prefix rings, missing `draft_bf16_*` programs, and incompatible drafters.
    #[test]
    fn fitq2_executable_plan_external_dflash2_and_fail_closed_contracts() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let draft_dir = tempfile::tempdir()?;
        write_dflash2_fixture(draft_dir.path())?;

        let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;

        for (label, rtx, sparks, spark_budget) in [
            ("1rtx", 1usize, 0usize, None),
            ("2rtx", 2, 0, None),
            ("1rtx+2sparks", 1, 2, Some(128u64 << 30)),
            ("1rtx+4sparks", 1, 4, Some(128u64 << 30)),
        ] {
            let mut layout = make_layout_options(
                vec![101_973_491_712; rtx],
                128 << 30,
                Some(manifest.clone()),
            );
            layout.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
            let opts = PlanOptions {
                spark_budget_bytes: spark_budget,
                layout: Some(layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };

            let report = input.plan_spark_count(&opts, sparks, Some(sparks))?;
            assert!(report.fits, "{label} executable_plan must fit: {:?}", report.hints);
            assert_eq!(report.runtime, Some(cuteafd_loader_plan::plan::RuntimeStatus::Serving), "{label}");
            assert_eq!(report.speculator, Some("dflash2"), "{label} speculator");
            let mem = report.memory_layout.as_ref().expect("memory_layout");
            let r0_drafter: u64 = mem.devices[0]
                .items
                .iter()
                .filter(|i| i.category == Category::Drafter)
                .map(|i| i.bytes)
                .sum();
            assert!(r0_drafter > 0, "{label}: rank 0 must charge DFlash2 Category::Drafter");
            for dev in &mem.devices[1..] {
                let extra: u64 = dev
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Drafter)
                    .map(|i| i.bytes)
                    .sum();
                assert_eq!(extra, 0, "{label} {} must not carry Category::Drafter", dev.name());
            }
            assert!(
                report.unqualified_work_warnings.iter().any(|w| w.area == "lossless_speculation"),
                "{label}: unmeasured FITQ2+DFlash2 cell should emit lossless_speculation warning"
            );
        }

        // 1. Combining external DFlash2 with native_mtp_layers > 0 refuses cleanly.
        {
            let mut layout = make_layout_options(vec![101_973_491_712], 128 << 30, Some(manifest.clone()));
            layout.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
            layout.native_mtp_layers = 1;
            let opts = PlanOptions {
                layout: Some(layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };
            let report = input.plan_spark_count(&opts, 0, Some(0))?;
            assert!(!report.fits);
            assert!(report.hints.iter().any(|h| h.what.contains("MTP")));
        }

        // 2. Warm DFlash2 prefix rings (`qwen4_moe_warm_hf_home`) refuses cleanly.
        {
            let mut layout = make_layout_options(vec![101_973_491_712], 128 << 30, Some(manifest.clone()));
            layout.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
            layout.qwen4_moe_warm_hf_home = Some(draft_dir.path().to_path_buf());
            let opts = PlanOptions {
                layout: Some(layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };
            let report = input.plan_spark_count(&opts, 0, Some(0))?;
            assert!(!report.fits);
            assert!(report.hints.iter().any(|h| h.what.contains("prefix-draft")));
        }

        // 3. Incompatible drafter config (wrong hidden_size and out-of-range tap) refuses cleanly.
        for (bad_label, mutate) in [
            ("wrong_hidden", Box::new(|v: &mut serde_json::Value| {
                v["hidden_size"] = serde_json::json!(4096);
            }) as Box<dyn Fn(&mut serde_json::Value)>),
            ("out_of_range_tap_successor", Box::new(|v: &mut serde_json::Value| {
                v["dflash_config"]["target_layer_ids"] = serde_json::json!([39]);
            })),
        ] {
            let bad_draft = tempfile::tempdir()?;
            let mut doc: serde_json::Value = serde_json::from_str(include_str!(
                "../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"
            ))?;
            mutate(&mut doc);
            std::fs::write(bad_draft.path().join("config.json"), serde_json::to_vec(&doc)?)?;
            let mut layout = make_layout_options(vec![101_973_491_712], 128 << 30, Some(manifest.clone()));
            layout.qwen4_moe_drafter_snapshot = Some(bad_draft.path().to_path_buf());
            let opts = PlanOptions {
                layout: Some(layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };
            let report = input.plan_spark_count(&opts, 0, Some(0))?;
            assert!(!report.fits, "{bad_label} must fail closed");
        }

        // 4. Missing required `draft_bf16_*` program in PROGRAMS.json fails closed.
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
        let missing_name = "draft_bf16_k10240_n2048";
        let before_len = doc["programs"].as_array().unwrap().len();
        doc["programs"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["name"] != missing_name);
        assert_eq!(
            doc["programs"].as_array().unwrap().len(),
            before_len - 1,
            "fixture manifest must contain {missing_name}"
        );
        let bad_manifest = bank_dir.path().join("PROGRAMS_missing_draft.json");
        std::fs::write(&bad_manifest, serde_json::to_vec(&doc)?)?;
        let mut layout = make_layout_options(vec![101_973_491_712], 128 << 30, Some(bad_manifest));
        layout.qwen4_moe_drafter_snapshot = Some(draft_dir.path().to_path_buf());
        let opts = PlanOptions {
            layout: Some(layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let report = input.plan_spark_count(&opts, 0, Some(0))?;
        assert!(!report.fits, "missing {missing_name} must fail closed");
        assert!(
            report.hints.iter().any(|h| h.what.contains(missing_name) || h.what.contains("program")),
            "refusal should explain missing draft program: {:?}",
            report.hints
        );
        Ok(())
    }

    /// Issue `#1094` regression & parity test:
    /// 1. Native Qwen4 MoE FITQ 2.0 (`POOL_TOKENS=auto`) grows into remaining free RTX memory on
    ///    1× RTX PRO 6000 (`101,973,491,712` B) far past `DEFAULT_GPU_KV_TOKENS` (`2 << 20`) to
    ///    the exact last fitting 256-token unit, preserving `other_bytes == 0`, exact
    ///    `QwenHost::components` portable PTEs, and exact `allocation_granularity_forecast`.
    /// 2. Given identical free RTX memory, `solve_fitq2_memory_layout` (`fitq2_plan.rs`) and the
    ///    shared Qwen4 planner (`QwenMoe::forecast` in `moe_plan.rs`) resolve the **exact same KV
    ///    pool tokens** across Auto above `2 << 20` (`~5.6M` tokens), `KV_MAX_TOKENS` caps,
    ///    constrained Auto below `2 << 20`, explicit `Fixed(n)` (aligned & unaligned), and
    ///    fail-closed below minimum (`AGENTIC_FLOOR_TOKENS`, explicit `KV_MIN_TOKENS`,
    ///    `context_tokens`, oversized `Fixed(n)`, and invalid `MemoryPolicy` bounds).
    #[test]
    fn fitq2_auto_kv_pool_grows_into_free_rtx_memory_and_matches_shared_qwen4_planner()
    -> Result<()> {
        use crate::placement::families::qwen4::moe_plan::{
            fixture::{build_union_program_kit, synthetic_qwen4_moe_checkpoint},
            Model as MoeModel, ProgramKit as MoeProgramKit, QwenMoe, Shape as MoeShape,
            DECODE_ROWS as MOE_DECODE_ROWS,
        };
        use cuteafd_core::{
            memory_policy::AGENTIC_FLOOR_TOKENS, serving_capacity::DEFAULT_GPU_KV_TOKENS,
        };
        use cuteafd_loader_placement::placement::{
            planner::{
                serving::BlasHead, Baseline as PlanBaseline, Budget as PlanBudget, EmbeddingHome,
                Phase,
            },
            reserve,
        };

        // --- Part 1: Native FITQ 2.0 on 1× RTX PRO 6000 grows Auto past 2M across 3bpw / K3.5 / 4bpw ---
        let pro_total = 101_973_491_712u64;
        let host_mem = (256u64 << 30, 200u64 << 30);
        let mut auto_pools = Vec::new();
        for (label, spec, bank_pair) in [
            (
                "3bpw",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                QWEN4_FITQ2_3BPW_PAIR,
            ),
            (
                "K3.5",
                Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5),
                QWEN4_FITQ2_FLAT_3P5_PAIR,
            ),
            (
                "4bpw",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR),
                QWEN4_FITQ2_4BPW_PAIR,
            ),
        ] {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                bank_pair,
                true,
                false,
                1,
                true,
            )?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            let topo =
                Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
            let bank = verify_program_bank(
                &catalog,
                &topo,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188],
            )?;
            let table = Qwen4Fitq2MemoryTable::build(
                &catalog,
                &topo,
                None,
                Request::Auto,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            let staging = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo,
                None,
                bank.resolved_prefill,
                bank.tile_order,
            )?;

            let mut auto_layout =
                make_layout_options(vec![pro_total], 128 << 30, Some(manifest.clone()));
            auto_layout.context_tokens = 262_144;
            auto_layout.pool_tokens = None;
            auto_layout.concurrency = 16;
            auto_layout.state_slots = Some(16);
            auto_layout.host_cache_bytes = None;
            auto_layout.host_memory = Some(host_mem);

            let (mem_none, fits_none, hints_none) = MemoryPolicy::default().scoped(|| {
                solve_fitq2_memory_layout(
                    &catalog,
                    &topo,
                    &bank,
                    &table,
                    &staging,
                    &auto_layout,
                    &manifest,
                    None,
                )
            })?;
            assert!(fits_none, "{label}: Auto must fit: {hints_none:?}");
            assert!(
                mem_none.pool_tokens > DEFAULT_GPU_KV_TOKENS,
                "{label}: Auto KV pool ({}) must grow past DEFAULT_GPU_KV_TOKENS ({DEFAULT_GPU_KV_TOKENS})",
                mem_none.pool_tokens
            );
            assert!(
                mem_none.pool_tokens > 5_500_000,
                "{label}: 1× RTX PRO 6000 Auto KV pool ({}) must grow into remaining free VRAM (> 5.5M)",
                mem_none.pool_tokens
            );
            let d0 = &mem_none.devices[0];
            assert!(d0.used_bytes() <= d0.capacity_bytes, "{label}: used exceeds capacity");
            assert!(
                d0.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")),
                "{label}: forbidden 'other' item"
            );
            assert!(
                d0.items
                    .iter()
                    .any(|i| i.group == DRIVER_PAGE_TABLES_GROUP && i.bytes > 0),
                "{label}: missing portable driver page tables"
            );
            assert!(
                d0.items
                    .iter()
                    .any(|i| i.group == ALLOCATION_GRANULARITY_GROUP && i.bytes > 0),
                "{label}: missing allocation granularity forecast"
            );

            // `pool_tokens: Some(0)` is synonymous with `None` (Auto).
            let mut zero_layout = auto_layout.clone();
            zero_layout.pool_tokens = Some(0);
            let (mem_zero, fits_zero, _) = MemoryPolicy::default().scoped(|| {
                solve_fitq2_memory_layout(
                    &catalog,
                    &topo,
                    &bank,
                    &table,
                    &staging,
                    &zero_layout,
                    &manifest,
                    None,
                )
            })?;
            assert!(fits_zero);
            assert_eq!(mem_zero.pool_tokens, mem_none.pool_tokens, "{label}: Some(0) == None");

            // Exact-fit tightness: requesting one more 256-token unit MUST fail closed.
            let mut plus_one = auto_layout.clone();
            plus_one.pool_tokens = Some(mem_none.pool_tokens + QWEN_UNIT_ROWS as u64);
            let (_, fits_plus_one, _) = MemoryPolicy::default().scoped(|| {
                solve_fitq2_memory_layout(
                    &catalog,
                    &topo,
                    &bank,
                    &table,
                    &staging,
                    &plus_one,
                    &manifest,
                    None,
                )
            })?;
            assert!(
                !fits_plus_one,
                "{label}: pool_tokens + 256 ({}) must exceed RTX capacity (proving no hidden cap)",
                mem_none.pool_tokens + QWEN_UNIT_ROWS as u64
            );
            auto_pools.push((label, mem_none.pool_tokens));
        }
        assert!(
            auto_pools[0].1 > auto_pools[1].1 && auto_pools[1].1 > auto_pools[2].1,
            "smaller quantized weights must admit strictly larger Auto KV pools: {auto_pools:?}"
        );

        // --- Part 2: Exact token-for-token parity vs shared Qwen4 planner (`QwenMoe::forecast`) ---
        let fitq_snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            fitq_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let fitq_bank_dir = tempfile::tempdir()?;
        let fitq_manifest = install_fitq2_program_bank(
            fitq_bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let fitq_view = CheckpointView::select(fitq_snap.path(), CoreView::Original)?;
        let fitq_catalog = Qwen4Fitq2Catalog::open(&fitq_view)?;

        // 2× RTX PRO 6000 Auto also grows across both whole-layer ranks to the last fitting unit.
        let topo2 =
            Qwen4Fitq2Topology::new(2, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank2 = verify_program_bank(
            &fitq_catalog,
            &topo2,
            &fitq_manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let table2 = Qwen4Fitq2MemoryTable::build(
            &fitq_catalog,
            &topo2,
            None,
            Request::Auto,
            Some(&fitq_manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging2 = Qwen4Fitq2StagingPlan::build(
            &fitq_view,
            &fitq_catalog,
            &topo2,
            None,
            bank2.resolved_prefill,
            bank2.tile_order,
        )?;
        let mut layout2 =
            make_layout_options(vec![pro_total, pro_total], 128 << 30, Some(fitq_manifest.clone()));
        layout2.context_tokens = 262_144;
        layout2.pool_tokens = None;
        layout2.concurrency = 16;
        layout2.state_slots = Some(16);
        layout2.host_cache_bytes = None;
        layout2.host_memory = Some(host_mem);
        let (mem2, fits2, hints2) = MemoryPolicy::default().scoped(|| {
            solve_fitq2_memory_layout(
                &fitq_catalog,
                &topo2,
                &bank2,
                &table2,
                &staging2,
                &layout2,
                &fitq_manifest,
                None,
            )
        })?;
        assert!(fits2, "2× RTX Auto must fit: {hints2:?}");
        assert!(
            mem2.pool_tokens > auto_pools[0].1,
            "2× RTX whole-layer split ({}) must grow strictly beyond 1× RTX ({})",
            mem2.pool_tokens,
            auto_pools[0].1
        );
        for dev in &mem2.devices {
            assert!(dev.used_bytes() <= dev.capacity_bytes);
            assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
        }
        layout2.pool_tokens = Some(mem2.pool_tokens + QWEN_UNIT_ROWS as u64);
        let (_, fits2_plus_one, _) = MemoryPolicy::default().scoped(|| {
            solve_fitq2_memory_layout(
                &fitq_catalog,
                &topo2,
                &bank2,
                &table2,
                &staging2,
                &layout2,
                &fitq_manifest,
                None,
            )
        })?;
        assert!(!fits2_plus_one, "2× RTX pool_tokens + 256 must fail closed");

        let fitq_topo =
            Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let fitq_bank = verify_program_bank(
            &fitq_catalog,
            &fitq_topo,
            &fitq_manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let fitq_table = Qwen4Fitq2MemoryTable::build(
            &fitq_catalog,
            &fitq_topo,
            None,
            Request::Auto,
            Some(&fitq_manifest),
            SparkReplyFormat::Bf16,
        )?;
        let fitq_staging = Qwen4Fitq2StagingPlan::build(
            &fitq_view,
            &fitq_catalog,
            &fitq_topo,
            None,
            fitq_bank.resolved_prefill,
            fitq_bank.tile_order,
        )?;

        let moe_dir = tempfile::tempdir()?;
        let (moe_manifest, moe_lib) = build_union_program_kit(moe_dir.path(), false)?;
        let (moe_expert, moe_core) = MoeProgramKit::beside(&moe_manifest)
            .unwrap()
            .open_with_native_lib(false, Some(&moe_lib))?;
        let moe_model = MoeModel::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        let moe_cfg = moe_model.geometry();

        // Keep physical_bytes constant (128 GiB PRO class) and drive exact per-case free RTX
        // memory via `MemoryPolicy.gpu_cap` so ArchContext & code allowances stay identical.
        let physical_card = 128u64 << 30;
        let baseline_pool = 262_144u64;

        let run_fitq2 = |policy: MemoryPolicy,
                         context_tokens: u64,
                         pool_tokens: Option<u64>|
         -> Result<(MemoryLayout, bool, Vec<Hint>)> {
            let mut opts =
                make_layout_options(vec![physical_card], 128 << 30, Some(fitq_manifest.clone()));
            opts.context_tokens = context_tokens;
            opts.pool_tokens = pool_tokens;
            opts.concurrency = 16;
            opts.state_slots = Some(16);
            opts.host_cache_bytes = Some(0);
            opts.host_memory = Some(host_mem);
            policy.scoped(|| {
                solve_fitq2_memory_layout(
                    &fitq_catalog,
                    &fitq_topo,
                    &fitq_bank,
                    &fitq_table,
                    &fitq_staging,
                    &opts,
                    &fitq_manifest,
                    None,
                )
            })
        };

        let run_moe = |policy: MemoryPolicy,
                       context_tokens: u64,
                       pool_tokens: Option<u64>|
         -> Result<cuteafd_loader_placement::placement::planner::ResolvedPlan> {
            policy.scoped(|| {
                let shape = MoeShape {
                    embedding_home: EmbeddingHome::Device(0),
                    rtx: 1,
                    sparks: 0,
                    onboard: Some(moe_cfg.layers),
                    mtp: false,
                    mtp_on_sparks: false,
                    graphs: true,
                    live_core: false,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    decode_rows: MOE_DECODE_ROWS,
                    separate_prefill_slot: true,
                    context_pin: (context_tokens > 0).then_some(context_tokens),
                    sequences: 16,
                    retained_marks: 1,
                    pool_pin: pool_tokens.filter(|&t| t > 0),
                    resident_weight_limit: None,
                    host_cache_bytes: Some(0),
                    mount_mode: MountMode::DirectMount,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8,
                };
                let arch = ArchContext::coordinator(physical_card, None);
                let budgets = vec![
                    PlanBudget {
                        id: "host".into(),
                        locations: vec![Location::HOST, Location::PINNED],
                        physical_bytes: host_mem.0,
                        logical_bytes: host_mem.0,
                        headroom: reserve::host(host_mem.0, reserve::DEFAULT_HOST_FLOOR),
                        baseline: PlanBaseline::Forecast {
                            occupied: host_mem.0 - host_mem.1,
                            source: "parity host".into(),
                            assumed: true,
                        },
                    },
                    PlanBudget {
                        id: "rtx0".into(),
                        locations: vec![Location::coordinator(0)],
                        physical_bytes: physical_card,
                        logical_bytes: policy.gpu_cap_bytes(physical_card),
                        headroom: reserve::gpu(moe_cfg.family_id()),
                        baseline: PlanBaseline::Forecast {
                            occupied: arch.context_bytes,
                            source: "SM120 context forecast".into(),
                            assumed: true,
                        },
                    },
                ];
                let code = vec![
                    loaded_code_allowance("qwen4moe", "fp8", false, 0, &arch, None).bytes,
                ];
                let recipe = QwenMoe::new(
                    &moe_model,
                    &shape,
                    budgets,
                    &moe_expert,
                    &moe_core,
                    code,
                    BlasHead::TensorLt,
                )?;
                recipe.forecast()
            })
        };

        // Calibrate exact total RTX bytes consumed at the shared 262,144-token baseline on both
        // planners so adding `extra_free` bytes gives BOTH planners identical free RTX memory
        // above 262,144 tokens (adjusting only for their fixed non-KV weight+workspace totals).
        let (fitq_base_mem, fitq_base_fits, _) =
            run_fitq2(MemoryPolicy::default(), 262_144, Some(baseline_pool))?;
        assert!(fitq_base_fits);
        assert_eq!(fitq_base_mem.pool_tokens, baseline_pool);
        let fitq_base_used = fitq_base_mem.devices[0].used_bytes();

        let moe_base_solved = run_moe(MemoryPolicy::default(), 262_144, Some(baseline_pool))?;
        assert_eq!(moe_base_solved.pool_tokens, baseline_pool);
        let moe_growth = moe_base_solved
            .phases
            .iter()
            .find(|p| p.budget == "rtx0" && p.phase == Phase::Growth)
            .context("missing rtx0 Growth phase in QwenMoe baseline")?;
        let moe_base_free = moe_growth.available - (moe_growth.owned + moe_growth.opaque);
        let moe_base_used = physical_card - moe_base_free;

        let policy_with_free = |base_used: u64, delta_bytes: i64, mut base: MemoryPolicy| {
            let cap = if delta_bytes >= 0 {
                base_used.checked_add(delta_bytes as u64).unwrap()
            } else {
                base_used.checked_sub(delta_bytes.unsigned_abs()).unwrap()
            };
            assert!(cap <= physical_card, "parity test cap {cap} exceeds {physical_card}");
            base.gpu_cap = Some(cap);
            base
        };

        // 2a. Auto above `2 << 20` floor (+55 GiB above 256K -> ~5.6M tokens, matching FITQp K4 / MUL1):
        let extra_5p6m = 55i64 << 30;
        let (f_5p6m, f_5p6m_fits, f_5p6m_hints) = run_fitq2(
            policy_with_free(fitq_base_used, extra_5p6m, MemoryPolicy::default()),
            262_144,
            None,
        )?;
        let m_5p6m = run_moe(
            policy_with_free(moe_base_used, extra_5p6m, MemoryPolicy::default()),
            262_144,
            None,
        )?;
        assert!(f_5p6m_fits, "FITQ2 ~5.6M auto must fit: {f_5p6m_hints:?}");
        assert!(
            f_5p6m.pool_tokens > 5_500_000 && f_5p6m.pool_tokens < 5_750_000,
            "expected ~5.6M KV pool at +55 GiB free above 256K, got {}",
            f_5p6m.pool_tokens
        );
        assert_eq!(
            f_5p6m.pool_tokens, m_5p6m.pool_tokens,
            "FITQ2 and shared QwenMoe planner must resolve identical Auto KV pool above 2<<20"
        );

        // 2b. Auto with explicit `KV_MAX_TOKENS` caps (`2 << 20` and `4 << 20`):
        for kv_max in [DEFAULT_GPU_KV_TOKENS, 4 << 20] {
            let base = MemoryPolicy {
                kv_max: Some(kv_max),
                ..Default::default()
            };
            let (f_cap, f_cap_fits, _) =
                run_fitq2(policy_with_free(fitq_base_used, extra_5p6m, base), 262_144, None)?;
            let m_cap =
                run_moe(policy_with_free(moe_base_used, extra_5p6m, base), 262_144, None)?;
            assert!(f_cap_fits);
            assert_eq!(f_cap.pool_tokens, kv_max);
            assert_eq!(f_cap.pool_tokens, m_cap.pool_tokens);
        }

        // 2c. Auto constrained BELOW `2 << 20` floor (+12 GiB above 256K -> ~1.3M tokens, >= 262,144):
        let extra_constrained = 12i64 << 30;
        let (f_low, f_low_fits, f_low_hints) = run_fitq2(
            policy_with_free(fitq_base_used, extra_constrained, MemoryPolicy::default()),
            262_144,
            None,
        )?;
        let m_low = run_moe(
            policy_with_free(moe_base_used, extra_constrained, MemoryPolicy::default()),
            262_144,
            None,
        )?;
        assert!(f_low_fits, "constrained Auto >= 262K must fit: {f_low_hints:?}");
        assert!(
            f_low.pool_tokens >= AGENTIC_FLOOR_TOKENS && f_low.pool_tokens < DEFAULT_GPU_KV_TOKENS,
            "expected constrained pool in [262K, 2M), got {}",
            f_low.pool_tokens
        );
        assert_eq!(
            f_low.pool_tokens, m_low.pool_tokens,
            "FITQ2 and shared QwenMoe planner must resolve identical Auto KV pool below 2<<20"
        );

        // 2d. Explicit `Fixed(n)` (both aligned and unaligned) pins strictly without growing:
        for (pin, expected) in [
            (2_000_128u64, 2_000_128u64),
            (1_048_576, 1_048_576),
            (3_145_728, 3_145_728),
            (500_000, 500_224),
        ] {
            let (f_pin, f_pin_fits, _) = run_fitq2(
                policy_with_free(fitq_base_used, extra_5p6m, MemoryPolicy::default()),
                262_144,
                Some(pin),
            )?;
            let m_pin = run_moe(
                policy_with_free(moe_base_used, extra_5p6m, MemoryPolicy::default()),
                262_144,
                Some(pin),
            )?;
            assert!(f_pin_fits);
            assert_eq!(f_pin.pool_tokens, expected);
            assert_eq!(f_pin.pool_tokens, m_pin.pool_tokens);
        }

        // 2e. Fail-closed below minimum:
        // (i) Auto below default `AGENTIC_FLOOR_TOKENS = 262_144` (even with `context_tokens = 0` Auto):
        let minus_1gib = -(1i64 << 30);
        let (_, f_below_agentic_fits, f_below_agentic_hints) = run_fitq2(
            policy_with_free(fitq_base_used, minus_1gib, MemoryPolicy::default()),
            0,
            None,
        )?;
        let m_below_agentic = run_moe(
            policy_with_free(moe_base_used, minus_1gib, MemoryPolicy::default()),
            0,
            None,
        );
        assert!(
            !f_below_agentic_fits
                && f_below_agentic_hints
                    .iter()
                    .any(|h| h.what.contains("KV_MIN_TOKENS")),
            "FITQ2 Auto below default 262,144 floor must fail closed: {f_below_agentic_hints:?}"
        );
        assert!(
            m_below_agentic.is_err(),
            "shared QwenMoe Auto below default 262,144 floor must also fail closed"
        );

        // (ii) Auto below explicit `KV_MIN_TOKENS = 2_097_152` when only ~1.3M fits:
        let high_min = MemoryPolicy {
            kv_min: Some(DEFAULT_GPU_KV_TOKENS),
            ..Default::default()
        };
        let (_, f_below_min_fits, _) = run_fitq2(
            policy_with_free(fitq_base_used, extra_constrained, high_min),
            0,
            None,
        )?;
        let m_below_min = run_moe(
            policy_with_free(moe_base_used, extra_constrained, high_min),
            0,
            None,
        );
        assert!(!f_below_min_fits, "FITQ2 Auto below explicit KV_MIN_TOKENS must fail closed");
        assert!(m_below_min.is_err(), "shared QwenMoe Auto below explicit KV_MIN_TOKENS must fail closed");

        // (iii) Explicit `Fixed(n)` exceeding free RTX memory fails closed on both:
        let (_, f_over_fits, _) = run_fitq2(
            policy_with_free(fitq_base_used, extra_constrained, MemoryPolicy::default()),
            262_144,
            Some(3 << 20),
        )?;
        let m_over = run_moe(
            policy_with_free(moe_base_used, extra_constrained, MemoryPolicy::default()),
            262_144,
            Some(3 << 20),
        );
        assert!(!f_over_fits, "FITQ2 oversized Fixed(3M) must fail closed");
        assert!(m_over.is_err(), "shared QwenMoe oversized Fixed(3M) must fail closed");

        // (iv) Invalid `MemoryPolicy` KV bounds (`kv_min > kv_target` or `kv_target > kv_max`) fail closed:
        for bad_policy in [
            MemoryPolicy {
                kv_min: Some(4 << 20),
                kv_target: Some(2 << 20),
                ..Default::default()
            },
            MemoryPolicy {
                kv_target: Some(4 << 20),
                kv_max: Some(2 << 20),
                ..Default::default()
            },
        ] {
            assert!(run_fitq2(bad_policy, 262_144, None).is_err());
            assert!(run_moe(bad_policy, 262_144, None).is_err());
        }

        Ok(())
    }

    /// The released Qwen4 FITQ 2.0 routed packages (3 bpw `fq2p5+fq3p5`, flat K3.5 `fq3p5`, 4 bpw
    /// `fq3p5+fq4p5`) plan, price and verify exactly as before #1053 (a4): staging descriptors,
    /// resident accounting, per-layer arena layouts and the RTX/Spark memory items on 1-2 RTX with
    /// 0, 1, 2, 4 and 8 Sparks. The digest was taken from origin/dev faa0ea71cc's planner; any
    /// change to a paired plan but its host staging bytes changes it.
    fn released_paired_plan_digest() -> Result<String> {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        for pair in [QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_FLAT_3P5_PAIR, QWEN4_FITQ2_4BPW_PAIR] {
            let dir = tempfile::tempdir()?;
            let spec = if pair == QWEN4_FITQ2_FLAT_3P5_PAIR {
                Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5)
            } else {
                Qwen4Fitq2FixtureSpec::for_pair(pair)
            };
            write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(bank_dir.path(), pair, true, false, 1, true)?;
            digest.update(catalog.package_name().as_bytes());
            for (rtx, sparks, onboard) in [(1, 0, 40), (2, 0, 40), (1, 1, 20), (2, 2, 0), (1, 4, 0), (2, 8, 10)] {
                let (rows, waves) = if sparks == 0 { (4096, 1) } else { (2752, 3) };
                let topology =
                    Qwen4Fitq2Topology::new(rtx, sparks, onboard, 40, rows, waves, 64, MountMode::DirectMount)?;
                let bank = verify_program_bank(&catalog, &topology, &manifest, Request::Auto,
                    SparkReplyFormat::Bf16, &vec![188; rtx])?;
                digest.update(format!("{:?}{:?}{:?}", bank.package_name, bank.tile_order, bank.resolved_prefill));
                let mut staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill,
                    bank.tile_order)?;
                // The arenas are compared, not the host bytes of the loader.
                staging.rtx_routed.iter_mut().chain(&mut staging.spark_routed).flatten()
                    .for_each(|(_, layer)| layer.transient_expert_staging_bytes = 0);
                staging.rtx_accounting.iter_mut().chain(&mut staging.spark_accounting).chain([&mut staging.accounting])
                    .for_each(|accounting| accounting.peak_transient_staging_bytes = 0);
                for layers in staging.rtx_routed.iter().chain(&staging.spark_routed) {
                    digest.update(serde_json::to_vec(layers)?);
                }
                digest.update(serde_json::to_vec(&staging.accounting)?);
                digest.update(serde_json::to_vec(&staging.rtx_accounting)?);
                digest.update(serde_json::to_vec(&staging.spark_accounting)?);
                for rank in 0..sparks {
                    let part = topology.spark_partition(&catalog.geometry, rank)?;
                    for layer in onboard..40 {
                        digest.update(format!("{:?}", layer_routed_arena_layout(&catalog, layer, &part)?));
                    }
                }
                let table = Qwen4Fitq2MemoryTable::build(&catalog, &topology, None, Request::Auto, Some(&manifest),
                    SparkReplyFormat::Bf16)?;
                digest.update(format!("{:?}{:?}", table.package_name, table.resolved_prefill));
                for rank in &table.rtx_ranks {
                    digest.update(serde_json::to_vec(&rank.memory_items())?);
                    digest.update(format!("{:?}{:?}", rank.routed_arena, rank.routed_workspace_requests));
                }
                for rank in &table.spark_ranks {
                    digest.update(serde_json::to_vec(&rank.memory_items())?);
                    digest.update(format!("{:?}", rank.weight_arena));
                }
            }
        }
        Ok(format!("{:x}", digest.finalize()))
    }

    #[test]
    fn released_paired_plans_stay_byte_identical() -> Result<()> {
        assert_eq!(released_paired_plan_digest()?, "7a9f4a8eecb15e0ebdd6eb136de6a857891a3183741da23b91ee11266000dfdd");
        Ok(())
    }

    /// #1053 (a4): Qwen4 FITQ 2.0 packages no exported pair decodes plan, price and verify on the
    /// slot ABI on 1-2 RTX with and without Sparks (pure TP and EP2 x TP4):
    /// - a 3-code class L package (run 2's `fq1p25 + fq1p75 + fq2`, FC2 one code after FC1);
    /// - a class H package whose layers use 3, 2, 1 and 4 codes and a flat `fq6` layer.
    /// Every staged layer holds exactly the partition's own codes over one expert stride, its
    /// arena equals the memory table's per-layer layout, the bank check accepts the complete slot
    /// bank of the package's class.
    #[test]
    fn slot_packages_plan_price_and_verify_on_rtx_and_sparks() -> Result<()> {
        use crate::families::qwen4::fitq2::test_fixture::install_fitq2_slot_program_bank;
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P75, FITQ_Q3K2P5, FITQ_Q3K4P5},
            fitq2::slots::{SlotClass, SlotPrograms},
        };
        let mut low = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        low.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        low.down_code_shift = 1;
        let mut mixed = Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q3K2P5);
        mixed.routed_codes = vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5];
        mixed.layer_routed_codes = BTreeMap::from([
            (1, vec![FITQ_FQ2, FITQ_FQ3]),
            (2, vec![4]),
            (3, vec![FITQ_FQ1, FITQ_FQ2, FITQ_FQ3, 4]),
            (5, vec![FITQ_Q4K6]),
        ]);
        // C6 decodes the low codes; fq2p5, fq3p5 and fq4p5 need the generic kernel.
        for (spec, class, c6_decode) in [(low, SlotClass::L, true), (mixed, SlotClass::H, false)] {
            let dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            assert_eq!(catalog.routed, Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode }));
            assert_eq!(catalog.package_name(), crate::families::qwen4::fitq2::package_name(class.menu()));
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_slot_program_bank(bank_dir.path(), class, ExpertTileOrder::InputMajor)?;
            for (rtx, sparks, onboard) in [(1, 0, 40), (2, 0, 40), (1, 2, 0), (2, 4, 20), (1, 8, 10)] {
                let (rows, waves) = if sparks == 0 { (4096, 1) } else { (2752, 3) };
                let topology =
                    Qwen4Fitq2Topology::new(rtx, sparks, onboard, 40, rows, waves, 64, MountMode::DirectMount)?;
                let label = format!("{class:?} {rtx} RTX + {sparks} Sparks");
                let bank = verify_program_bank(&catalog, &topology, &manifest, Request::Auto,
                    SparkReplyFormat::Bf16, &vec![188; rtx]).with_context(|| label.clone())?;
                assert_eq!(bank.package_name, catalog.package_name());
                // #1194: FITQ 2.0 slot packages default to INT8 prefill on both RTX and Sparks under `auto`.
                let rtx_prefill = if onboard > 0 { Policy::Int8 } else { Policy::Exact };
                assert_eq!(bank.resolved_prefill.rtx_routed, rtx_prefill, "{label}");
                assert_eq!(bank.resolved_prefill.spark_routed, (sparks > 0).then_some(Policy::Int8), "{label}");
                let staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill,
                    bank.tile_order)?;
                staging.verify_binding(&view, &catalog, &topology, &bank)?;
                assert_eq!(staging.accounting.other_bytes, 0);
                let ranks = (0..rtx).map(|rank| (topology.rtx_partition(&catalog.geometry, rank), &staging.rtx_routed[rank]))
                    .chain((0..sparks).map(|rank| (topology.spark_partition(&catalog.geometry, rank),
                        &staging.spark_routed[rank])));
                for (part, layers) in ranks {
                    let part = part?;
                    for (layer, plan) in layers {
                        let tiers = plan.tiers.iter().map(|t| t.marker as usize).collect::<Vec<_>>();
                        assert_eq!(plan.abi, Fitq2RoutedAbi::Slots, "{label} layer {layer}");
                        assert_eq!(tiers, catalog.layer_tiers(*layer, &part)?, "{label} layer {layer}");
                        assert!(plan.tiers.iter().all(|t| t.gate_count + t.up_count + t.down_count > 0));
                        assert_eq!((plan.descriptor_map.len(), plan.replicated_rotation_bytes),
                            (3 * part.expert_count, 0), "{label} layer {layer}");
                        let (table, _) = layer_routed_arena_layout(&catalog, *layer, &part)?;
                        assert_eq!(table.into_iter().map(|(name, _, bytes)| (name, bytes)).collect::<Vec<_>>(),
                            plan.arena_regions, "{label} layer {layer}: memory table and staging disagree");
                    }
                }
                let table = Qwen4Fitq2MemoryTable::build(&catalog, &topology, None, Request::Auto, Some(&manifest),
                    SparkReplyFormat::Bf16)?;
                assert_eq!(table.routed, catalog.routed);
                assert!(table.rtx_ranks.iter().all(|rank| rank.other_bytes() == 0));
                assert!(table.spark_ranks.iter().all(|rank| rank.other_bytes() == 0));
                for rank in table.rtx_ranks.iter().filter_map(|rank| rank.routed_workspace) {
                    assert_eq!((rank.policy.prefill, rank.policy.c6_decode), (rtx_prefill, c6_decode), "{label}");
                }
                // Without an installed package every rank is priced too (`slot_programs_price_offline_as_exported`
                // checks the sizes).
                let offline = Qwen4Fitq2MemoryTable::build(&catalog, &topology, None, Request::Auto, None,
                    SparkReplyFormat::Bf16)?;
                assert_eq!(offline.resolved_prefill, table.resolved_prefill, "{label}");
                assert!(offline.rtx_ranks.iter().all(|rank| rank.other_bytes() == 0));
                assert!(offline.spark_ranks.iter().all(|rank| rank.other_bytes() == 0));
            }
            // The per-layer code sets the fixtures wrote.
            if class == SlotClass::H {
                let part = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?
                    .rtx_partition(&catalog.geometry, 0)?;
                for (layer, codes) in [(0, vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5]), (1, vec![FITQ_FQ2, FITQ_FQ3]),
                    (2, vec![4]), (3, vec![FITQ_FQ1, FITQ_FQ2, FITQ_FQ3, 4]), (5, vec![FITQ_Q4K6])] {
                    assert_eq!(catalog.layer_tiers(layer, &part)?, codes, "layer {layer}");
                }
            }

            // Forced INT8 prefill runs on both chips. A bank of another class or of a pair, or one that lacks
            // a program the launch binds, is refused.
            let topology = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let int8 = verify_program_bank(&catalog, &topology, &manifest, Request::Int8, SparkReplyFormat::Bf16, &[188])?;
            assert_eq!(int8.resolved_prefill.spark_routed, Some(Policy::Int8));
            let refused = crate::families::qwen4::fitq2::resolve_prefill_policy(&catalog, &topology, Request::Int8, true,
                false, SparkReplyFormat::Bf16).unwrap_err().to_string();
            assert!(refused.contains("the FITQ 2.0 slot package this layout runs has none"), "{refused}");
            let onboard = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
            for (program, needed) in [("m16-c6", c6_decode), ("m16", !c6_decode), ("m2048-a8", true), ("m16-a8-decode", false)] {
                let holey_dir = tempfile::tempdir()?;
                let holey = install_fitq2_slot_program_bank(holey_dir.path(), class, ExpertTileOrder::InputMajor)?;
                let bank = |request| verify_program_bank(&catalog, &onboard, &holey, request, SparkReplyFormat::Bf16, &[188]);
                bank(Request::Int8)?;
                let gone = holey_dir.path().join("exl3").join(catalog.package_name()).join("rtx-tp1").join(program);
                std::fs::remove_dir_all(gone)?;
                // Every package holds the generic decode, whichever decode runs.
                assert_eq!(bank(Request::Int8).is_err(), needed || program == "m16", "{class:?} without {program}");
            }
            // A record of the other phase is refused at every capacity, on both chips.
            for (layout, topology) in [("tp2-rank1", &topology), ("rtx-tp1", &onboard)] {
                for (program, donor) in [("m256", "m16"), ("m16", "m256")] {
                    let swapped_dir = tempfile::tempdir()?;
                    let swapped = install_fitq2_slot_program_bank(swapped_dir.path(), class, ExpertTileOrder::InputMajor)?;
                    let layout_dir = swapped_dir.path().join("exl3").join(catalog.package_name()).join(layout);
                    let read = |name: &str| -> Result<serde_json::Value> {
                        Ok(serde_json::from_slice(&std::fs::read(layout_dir.join(name).join("v41_exl3.json"))?)?)
                    };
                    let mut value = read(program)?;
                    value["fitq2_slots"] = read(donor)?["fitq2_slots"].clone();
                    std::fs::write(layout_dir.join(program).join("v41_exl3.json"), serde_json::to_vec(&value)?)?;
                    let error = verify_program_bank(&catalog, topology, &swapped, Request::Auto, SparkReplyFormat::Bf16, &[188])
                        .err().with_context(|| format!("{class:?}: {layout}/{program} with {donor}'s record passed"))?;
                    let error = format!("{error:#}");
                    assert!(error.contains(program) && error.contains("slot kernel"), "{error}");
                }
            }
            // INT8 decode, opt-in: its own programs up to 64 rows, whatever the 16-bit decode would run.
            let routed = fitq_decode::Decode { routed: Policy::Int8, ..fitq_decode::Decode::EXACT };
            let int8_decode = onboard.clone().with_decode(&catalog, routed)?;
            let table = Qwen4Fitq2MemoryTable::build(&catalog, &int8_decode, None, Request::Auto, Some(&manifest),
                SparkReplyFormat::Bf16)?;
            let policy = table.rtx_ranks[0].routed_workspace.context("RTX workspace")?.policy;
            assert_eq!((policy.decode, policy.export(16)), (Policy::Int8, "m16-a8-decode".into()));
            verify_program_bank(&catalog, &int8_decode, &manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])?;
            let other = if class == SlotClass::L { SlotClass::H } else { SlotClass::L };
            let other_dir = tempfile::tempdir()?;
            let other_manifest =
                install_fitq2_slot_program_bank(other_dir.path(), other, ExpertTileOrder::InputMajor)?;
            assert!(verify_program_bank(&catalog, &topology, &other_manifest, Request::Auto, SparkReplyFormat::Bf16,
                &[188]).is_err());
            let pair_dir = tempfile::tempdir()?;
            let pair_manifest = install_fitq2_program_bank(pair_dir.path(), QWEN4_FITQ2_3BPW_PAIR, false, false, 1,
                true)?;
            assert!(verify_program_bank(&catalog, &topology, &pair_manifest, Request::Auto, SparkReplyFormat::Bf16,
                &[188]).is_err());
        }
        Ok(())
    }

    /// `EXL3_DECODE` over every kind of launch (#1128): what decodes, why it's 16 bits where `auto` can't run int8, and
    /// that partial builds are refused. A setting by name starts or is refused.
    #[test]
    fn exl3_decode_runs_int8_by_default_and_refuses_partial_builds() -> Result<()> {
        use crate::families::qwen4::fitq2::test_fixture::{add_int8_decode_cores, add_int8_decode_experts,
            add_int8_decode_programs, install_fitq2_slot_program_bank};
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_Q3K2P5, FITQ_Q3K5},
            fitq2::slots::SlotClass};
        #[derive(Clone, Copy, Debug)]
        enum Programs { All, None, CoreOnly, ExpertsOnly, NoStacks }
        let pair = Qwen4Fitq2FixtureSpec::for_pair;
        let blocks = |size| Qwen4Fitq2FixtureSpec { a8_block_size: Some(size), ..pair(QWEN4_FITQ2_3BPW_PAIR) };
        let slots = |codes: &[usize]| Qwen4Fitq2FixtureSpec { routed_codes: codes.to_vec(),
            ..Qwen4Fitq2FixtureSpec::for_flat(codes[0]) };
        let cases: [(&str, Qwen4Fitq2FixtureSpec, Option<SlotClass>, Programs, &[(usize, usize)], Option<&str>); 13] = [
            ("3 bpw", pair(QWEN4_FITQ2_3BPW_PAIR), None, Programs::All, &[(1, 0), (2, 0)], None),
            ("4 bpw", pair(QWEN4_FITQ2_4BPW_PAIR), None, Programs::All, &[(1, 0), (2, 0)], None),
            ("flat 3.5", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5), None, Programs::All, &[(1, 0), (2, 0)], None),
            ("Sparks", pair(QWEN4_FITQ2_3BPW_PAIR), None, Programs::All, &[(1, 2), (2, 8)], None),
            ("an older package", pair(QWEN4_FITQ2_3BPW_PAIR), None, Programs::None, &[(1, 0), (2, 0)],
                Some("no int8 decode program for")),
            ("no expert programs", pair(QWEN4_FITQ2_3BPW_PAIR), None, Programs::CoreOnly, &[(1, 0), (2, 0)],
                Some("m1-a8-decode")),
            ("no core programs", pair(QWEN4_FITQ2_3BPW_PAIR), None, Programs::ExpertsOnly, &[(1, 0), (2, 0)],
                Some("no int8 decode program for")),
            ("no stacked programs", pair(QWEN4_FITQ2_3BPW_PAIR), None, Programs::NoStacks, &[(1, 0), (2, 0)],
                Some("no stacked int8 decode program")),
            ("two sign records", Qwen4Fitq2FixtureSpec { own_sign: Some("model.language_model.layers.5.mlp.shared_expert.up_proj"),
                ..pair(QWEN4_FITQ2_3BPW_PAIR) }, None, Programs::All, &[(1, 0), (2, 0)], Some("different sign_in records")),
            ("fq5 experts", pair([4, FITQ_Q3K5]), None, Programs::CoreOnly, &[(1, 0), (2, 0), (1, 2)], Some("fq5")),
            ("blocks of 64", blocks(Some(64)), None, Programs::All, &[(1, 0), (2, 0)], Some("activation blocks")),
            ("whole-token blocks", blocks(None), None, Programs::All, &[(1, 0), (2, 0)], Some("activation blocks")),
            ("a slot package", slots(&[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_Q3K2P5]), Some(SlotClass::L), Programs::CoreOnly,
                &[(1, 0), (2, 0), (1, 2)], None),
        ];
        for (label, spec, slot_class, programs, layouts, why) in &cases {
            let snap = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap.path(), spec)?;
            let kit = tempfile::tempdir()?;
            let codes = [spec.routed_codes[0], *spec.routed_codes.last().unwrap()];
            let manifest = match slot_class {
                Some(class) => install_fitq2_slot_program_bank(kit.path(), *class, ExpertTileOrder::InputMajor)?,
                None => install_fitq2_program_bank(kit.path(),
                    if codes[0] == codes[1] { QWEN4_FITQ2_FLAT_3P5_PAIR } else { codes }, true, false, 1, true)?,
            };
            let experts = if codes[0] == codes[1] { QWEN4_FITQ2_FLAT_3P5_PAIR } else { codes };
            match programs {
                Programs::All => add_int8_decode_programs(&manifest, experts)?,
                Programs::CoreOnly => add_int8_decode_cores(&manifest)?,
                Programs::ExpertsOnly => add_int8_decode_experts(&manifest, experts)?,
                Programs::NoStacks => {
                    add_int8_decode_programs(&manifest, experts)?;
                    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
                    doc["families"]["dense_trellis_k6"]["a8_decode_stacks"] = serde_json::json!([]);
                    std::fs::write(&manifest, serde_json::to_vec(&doc)?)?;
                }
                Programs::None => {}
            }
            let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;
            for &(rtx, sparks) in *layouts {
                let plan = |request: &str| {
                    let mut layout = make_layout_options(vec![96 << 30; rtx], 128 << 30, Some(manifest.clone()));
                    layout.fitq_decode = request.parse().map_err(anyhow::Error::msg)?;
                    input.plan_spark_count(&PlanOptions {
                        placement: ExpertPlacement::from_spark_ranks(sparks),
                        fitq_decode: layout.fitq_decode,
                        layout: Some(layout),
                        spark_budget_bytes: Some(128 << 30),
                        inventory_host_memory: Some((256 << 30, 128 << 30)),
                        ..Default::default()
                    }, sparks, Some(sparks)).map_err(anyhow::Error::from)
                };
                let at = format!("{label}, {rtx} RTX, {sparks} Sparks");
                let exact = plan("exact")?;
                assert!(exact.fits && exact.executable(), "{at}: {:?}", exact.hints);
                let exact_decision = exact.exl3_decode.clone().context("exact reports its decode")?;
                assert_eq!((exact_decision.decode, exact_decision.why_exact), (fitq_decode::Decode::EXACT, None), "{at}");
                let auto = plan("auto")?;
                if matches!(*label, "no expert programs" | "no core programs" | "no stacked programs") {
                    for report in [auto, plan("int8")?] {
                        assert!(!report.fits && !report.placement_supported, "{at}");
                        assert!(report.hints.iter().any(|hint| hint.what.contains(why.unwrap())
                            && hint.what.contains("only some of the INT8 decode programs")), "{at}: {:?}", report.hints);
                    }
                } else {
                    assert!(auto.fits && auto.executable(), "{at}: {:?}", auto.hints);
                    let decision = auto.exl3_decode.clone().context("auto reports its decode")?;
                    let runs = match *label {
                        // Only the experts can't run INT8.
                        "fq5 experts" => "core:int8,rtx:exact",
                        // Only the core can't.
                        "two sign records" => "core:exact,rtx:int8",
                        _ if why.is_none() => "int8",
                        _ => "exact",
                    };
                    assert_eq!(decision.decode.to_string(), runs, "{at}: {decision:?}");
                    match (why, &decision.why_exact) {
                        (None, None) => {}
                        (Some(why), Some(said)) => assert!(said.contains(why) && !said.contains("EXL3_DECODE"), "{at}: {said}"),
                        other => panic!("{at}: {other:?}"),
                    }
                    let int8 = plan("int8")?;
                    match why {
                        // By name or by default, the same plan.
                        None => assert_eq!(int8.memory_layout, auto.memory_layout, "{at}"),
                        Some(why) => {
                            assert!(!int8.fits && !int8.placement_supported, "{at}: int8 by name is refused");
                            assert!(int8.hints.iter().any(|hint| hint.what.contains(why)
                                && hint.what.contains("EXL3_DECODE asks for int8")), "{at}: {:?}", int8.hints);
                            assert_eq!(auto.memory_layout, plan(runs)?.memory_layout, "{at}: the launch of {runs} by name");
                        }
                    }
                }
                // One part by name: the other stays at 16 bits.
                for (request, starts) in [
                    ("core:int8", why.is_none() || matches!(*label, "no expert programs" | "fq5 experts")),
                    ("rtx:int8", why.is_none() || matches!(*label, "no core programs" | "no stacked programs" | "two sign records")),
                ] {
                    let part = plan(request)?;
                    assert_eq!(part.fits && part.placement_supported, starts, "{at}: {request}: {:?}", part.hints);
                    if starts {
                        let runs = request.parse::<fitq_decode::Request>().unwrap().to_string();
                        assert_eq!(part.exl3_decode.context(at.clone())?.decode.to_string(), runs);
                    }
                }
            }
        }
        Ok(())
    }

    /// What a launch with every expert on the cards plans by default depends on nothing of the Sparks (#1377): not on
    /// their programs, whole, partial or absent, and it never says why anything runs at 16 bits.
    #[test]
    fn auto_decode_on_cards_alone_ignores_the_sparks_programs() -> Result<()> {
        use crate::families::qwen4::fitq2::{package_name, package_root_beside, test_fixture::add_int8_decode_programs};
        let snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(snap.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let kit = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(kit.path(), QWEN4_FITQ2_3BPW_PAIR, true, true, 1, true)?;
        add_int8_decode_programs(&manifest, QWEN4_FITQ2_3BPW_PAIR)?;
        let package = package_root_beside(&manifest, &package_name(&QWEN4_FITQ2_3BPW_PAIR))?;
        let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;
        let plan = |rtx: usize| -> Result<_> {
            let report = input.plan_spark_count(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(0),
                layout: Some(make_layout_options(vec![96 << 30; rtx], 128 << 30, Some(manifest.clone()))),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            }, 0, Some(0))?;
            assert!(report.fits && report.executable(), "{:?}", report.hints);
            let decision = report.exl3_decode.context("decision")?;
            assert_eq!((decision.decode, decision.why_exact), (fitq_decode::Decode::INT8, None));
            Ok(report.memory_layout)
        };
        let whole = [plan(1)?, plan(2)?];
        std::fs::remove_dir_all(package.join("tp2-rank1/m16-a8-decode"))?;
        assert_eq!([plan(1)?, plan(2)?], whole, "a partial Spark layout");
        for entry in std::fs::read_dir(&package)? {
            let path = entry?.path();
            if path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("tp")) { std::fs::remove_dir_all(path)?; }
        }
        assert_eq!([plan(1)?, plan(2)?], whole, "no Spark layout");
        Ok(())
    }

    /// The INT8 programs' few MiB of scratch never cost a launch: on the smallest card that 16-bit decode fits, `auto`
    /// decodes at 16 bits and says why, and one step up it runs int8.
    #[test]
    fn auto_decode_gives_way_where_only_16_bits_fits() -> Result<()> {
        let snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(snap.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let kit = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(kit.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?;
        crate::families::qwen4::fitq2::test_fixture::add_int8_decode_programs(&manifest, QWEN4_FITQ2_3BPW_PAIR)?;
        let input = PlanInput::open_with_families(snap.path(), crate::FAMILIES)?;
        let plan = |mib: u64, request: &str| {
            let mut layout = make_layout_options(vec![mib << 20], 128 << 30, Some(manifest.clone()));
            layout.fitq_decode = request.parse().map_err(anyhow::Error::msg)?;
            input.plan_spark_count(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(0),
                layout: Some(layout),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            }, 0, Some(0)).map_err(anyhow::Error::from)
        };
        // The smallest card in MiB that `request` fits.
        let smallest = |request: &str| -> Result<u64> {
            let (mut no, mut yes) = (8 << 10, 96 << 10);
            while yes - no > 1 {
                let middle = (no + yes) / 2;
                if plan(middle, request)?.fits { yes = middle } else { no = middle }
            }
            Ok(yes)
        };
        let (exact, int8) = (smallest("exact")?, smallest("int8")?);
        assert!(exact < int8, "int8 needs its scratch: {exact} against {int8} MiB");
        assert!(!plan(exact - 1, "auto")?.fits);
        for (mib, runs) in [(exact, "exact"), (int8 - 1, "exact"), (int8, "int8")] {
            let auto = plan(mib, "auto")?;
            assert!(auto.fits, "{mib} MiB: {:?}", auto.hints);
            let decision = auto.exl3_decode.clone().context("decision")?;
            assert_eq!(decision.decode.to_string(), runs, "{mib} MiB");
            assert_eq!(decision.why_exact.is_some_and(|why| why.contains("does not fit")), runs == "exact", "{mib} MiB");
            assert_eq!(auto.memory_layout, plan(mib, runs)?.memory_layout, "{mib} MiB");
        }
        // A package that can't be read is an error, not a reason for 16 bits, and no concern of a 16-bit launch.
        let broken = crate::families::qwen4::fitq2::package_root_beside(&manifest,
            &crate::families::qwen4::fitq2::package_name(&QWEN4_FITQ2_3BPW_PAIR))?.join("rtx-tp1/m16-a8-decode/v41_exl3.json");
        std::fs::write(&broken, "{")?;
        for request in ["auto", "int8"] {
            let refused = plan(96 << 10, request)?;
            assert!(!refused.fits && refused.exl3_decode.is_none(), "{request}");
            assert!(refused.hints.iter().any(|hint| hint.what.contains("m16-a8-decode/v41_exl3.json")), "{request}: {:?}", refused.hints);
        }
        assert!(plan(96 << 10, "exact")?.fits);
        Ok(())
    }

    /// #1053 (a4) review #4051: on 8 Sparks (EP2 x TP4) with each EP half holding its own code set
    /// (experts 0..128 on fq1p25 + fq1p75, 128..256 on fq2 + fq2p5, class L overall), every Spark
    /// rank stages only its EP half's two codes, its arena equals the memory table's layout, and
    /// the halves' rank charges differ; the bank check and binding agree.
    #[test]
    fn slot_package_ep_halves_stage_their_own_code_sets_on_8_sparks() -> Result<()> {
        use crate::families::qwen4::fitq2::test_fixture::install_fitq2_slot_program_bank;
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_Q3K2P5}, fitq2::slots::{SlotClass, SlotPrograms}};
        let dir = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5];
        spec.routed_codes_by_contiguous_ep_half = true;
        write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        assert_eq!(catalog.routed, Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::L, c6_decode: false }));
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_slot_program_bank(bank_dir.path(), SlotClass::L, ExpertTileOrder::InputMajor)?;
        let topology = Qwen4Fitq2Topology::new(1, 8, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let bank = verify_program_bank(&catalog, &topology, &manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])?;
        let staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill,
            bank.tile_order)?;
        staging.verify_binding(&view, &catalog, &topology, &bank)?;
        let halves = [BTreeSet::from([FITQ_FQ1P25, FITQ_FQ1P75]), BTreeSet::from([FITQ_FQ2, FITQ_Q3K2P5])];
        let mut groups = BTreeSet::new();
        for rank in 0..8 {
            let part = topology.spark_partition(&catalog.geometry, rank)?;
            let half = usize::from(part.expert_start >= 128);
            groups.insert((half, part.expert_count));
            for (layer, plan) in &staging.spark_routed[rank] {
                let tiers = plan.tiers.iter().map(|t| t.marker as usize).collect::<BTreeSet<_>>();
                assert_eq!(tiers, halves[half], "Spark rank {rank} layer {layer}");
                assert_eq!(plan.descriptor_map.len(), 3 * part.expert_count);
                let (table, _) = layer_routed_arena_layout(&catalog, *layer, &part)?;
                assert_eq!(table.into_iter().map(|(name, _, bytes)| (name, bytes)).collect::<Vec<_>>(),
                    plan.arena_regions, "Spark rank {rank} layer {layer}");
            }
        }
        assert_eq!(groups, BTreeSet::from([(0, 128), (1, 128)]));
        let table = Qwen4Fitq2MemoryTable::build(&catalog, &topology, None, Request::Auto, Some(&manifest),
            SparkReplyFormat::Bf16)?;
        assert!(table.spark_ranks.iter().all(|rank| rank.other_bytes() == 0));
        let weights = |rank: usize| staging.spark_routed[rank].iter().map(|(_, plan)| plan.arena_bytes).sum::<u64>();
        assert_ne!(weights(0), weights(7), "the EP halves hold different codes");
        Ok(())
    }

    /// #1053 (g) & #1194: EXL3_PREFILL=auto resolves both FITQ 2.0 slot packages and gated
    /// two-code Q-pair packages to INT8 on RTX and Sparks (from both the manifest-free estimate
    /// and an installed SM121 bank). Explicit `exact` / `sparks:exact` / `core:int8,sparks:exact`
    /// keep 16 bits, a partial A8 bank fails closed, and an installed Spark bank with zero A8
    /// programs falls back to A16 under `auto`.
    #[test]
    fn slot_packages_resolve_auto_prefill_like_pairs() -> Result<()> {
        use crate::families::qwen4::fitq2::{resolve_bank_prefill_policy, test_fixture::install_fitq2_slot_program_bank};
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75}, fitq2::slots::SlotClass};
        let dir = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let pair_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(pair_dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let pair_view = CheckpointView::select(pair_dir.path(), CoreView::Original)?;
        let pair_catalog = Qwen4Fitq2Catalog::open(&pair_view)?;
        let caps = [80, 128, 256, 1024, 2048, 2752];
        let bank_dir = tempfile::tempdir()?;
        install_fitq2_slot_program_bank(bank_dir.path(), SlotClass::L, ExpertTileOrder::InputMajor)?;
        let pkg = bank_dir.path().join("exl3").join(catalog.package_name());
        for (rtx, sparks, onboard) in [(1, 0, 40), (1, 2, 20)] {
            let (rows, waves) = if sparks == 0 { (4096, 1) } else { (2752, 3) };
            let topology = Qwen4Fitq2Topology::new(rtx, sparks, onboard, 40, rows, waves, 64, MountMode::DirectMount)?;
            for root in [None, Some(pkg.as_path())] {
                let resolved = resolve_bank_prefill_policy(&catalog, &topology, root, &caps, Request::Auto,
                    SparkReplyFormat::Bf16)?;
                assert_eq!((resolved.rtx_routed, resolved.spark_routed),
                    (Policy::Int8, (sparks > 0).then_some(Policy::Int8)), "{sparks} Sparks, root {root:?}");
                for (raw, core_exp, routed_exp) in [
                    ("int8", Policy::Int8, Policy::Int8),
                    ("sparks:int8", Policy::Int8, Policy::Int8),
                    ("exact", Policy::Exact, Policy::Exact),
                    ("sparks:exact", Policy::Int8, Policy::Exact),
                    ("core:int8,sparks:exact", Policy::Int8, Policy::Exact),
                    ("core:exact,sparks:auto", Policy::Exact, Policy::Int8),
                ] {
                    let req: Request = raw.parse().unwrap();
                    let pol = resolve_bank_prefill_policy(&catalog, &topology, root, &caps, req,
                        SparkReplyFormat::Bf16)?;
                    assert_eq!(
                        (pol.core, pol.rtx_routed, pol.spark_routed),
                        (core_exp, routed_exp, (sparks > 0).then_some(routed_exp)),
                        "{sparks} Sparks, root {root:?}, {raw}"
                    );
                }
            }
            let paired = resolve_bank_prefill_policy(&pair_catalog, &topology, None, &caps, Request::Auto,
                SparkReplyFormat::Bf16)?;
            assert_eq!(
                (paired.rtx_routed, paired.spark_routed),
                (Policy::Int8, (sparks > 0).then_some(Policy::Int8)),
                "{sparks} Sparks: gated two-code Q pair resolves RTX and Spark INT8 under auto"
            );
        }
        // Partial Spark A8 in a slot bank fails closed under auto/int8 and passes under exact/sparks:exact.
        let spark_topo = Qwen4Fitq2Topology::new(1, 2, 20, 40, 2752, 3, 64, MountMode::DirectMount)?;
        std::fs::remove_dir_all(pkg.join("tp2-rank1/m1024-a8"))?;
        for request in [Request::Auto, Request::Int8, "sparks:int8".parse().unwrap()] {
            let error = resolve_bank_prefill_policy(&catalog, &spark_topo, Some(&pkg), &caps, request,
                SparkReplyFormat::Bf16).unwrap_err().to_string();
            assert!(error.contains("tp2-rank1/m1024-a8/v41_exl3.json")
                && error.contains("EXL3_PREFILL=exact"), "{request}: {error}");
        }
        for raw in ["exact", "sparks:exact", "core:int8,sparks:exact"] {
            let pol = resolve_bank_prefill_policy(&catalog, &spark_topo, Some(&pkg), &caps,
                raw.parse().unwrap(), SparkReplyFormat::Bf16)?;
            assert_eq!(pol.spark_routed, Some(Policy::Exact), "{raw}");
        }
        // Removing all Spark A8 falls back to Spark A16 under auto while keeping RTX INT8, and refuses forced int8.
        for rank in 0..2 {
            for cap in [256, 1024, 2048, 2752, 4096] {
                let path = pkg.join(format!("tp2-rank{rank}/m{cap}-a8"));
                if path.exists() { std::fs::remove_dir_all(path)?; }
            }
        }
        let no_spark_a8 = resolve_bank_prefill_policy(&catalog, &spark_topo, Some(&pkg), &caps,
            Request::Auto, SparkReplyFormat::Bf16)?;
        assert_eq!((no_spark_a8.rtx_routed, no_spark_a8.spark_routed), (Policy::Int8, Some(Policy::Exact)));
        assert!(resolve_bank_prefill_policy(&catalog, &spark_topo, Some(&pkg), &caps,
            Request::Int8, SparkReplyFormat::Bf16).is_err());
        assert!(resolve_bank_prefill_policy(&catalog, &spark_topo, Some(&pkg), &caps,
            "sparks:int8".parse().unwrap(), SparkReplyFormat::Bf16).is_err());

        std::fs::remove_dir_all(pkg.join("rtx-tp1/m1024-a8"))?;
        let topology = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let resolve = |request| resolve_bank_prefill_policy(&catalog, &topology, Some(&pkg), &caps,
            request, SparkReplyFormat::Bf16);
        for request in [Request::Auto, Request::Int8] {
            let error = resolve(request).unwrap_err().to_string();
            assert!(error.contains("rtx-tp1/m1024-a8/v41_exl3.json")
                && error.contains("EXL3_PREFILL=exact"), "{error}");
        }
        assert_eq!(resolve("rtx:exact".parse().unwrap())?.rtx_routed, Policy::Exact);
        for cap in [256, 2048, 2752] {
            std::fs::remove_dir_all(pkg.join(format!("rtx-tp1/m{cap}-a8")))?;
        }
        assert_eq!(resolve(Request::Auto)?.rtx_routed, Policy::Exact);
        assert!(resolve(Request::Int8).is_err());
        Ok(())
    }

    /// #1053 (a4): the bank check applies the runtime's slot-record rules to every capacity: a
    /// slot package export without its record, with another class's record or with a record whose
    /// tile order differs from its routed layout is refused by name.
    #[test]
    fn slot_bank_check_refuses_exports_the_runtime_would_refuse() -> Result<()> {
        use crate::families::qwen4::fitq2::test_fixture::install_fitq2_slot_program_bank;
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75}, fitq2::slots::SlotClass};
        let dir = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topology = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let edits: [(&str, fn(&mut serde_json::Value)); 3] = [
            ("lacks its fitq2_slots record", |doc| {
                doc.as_object_mut().unwrap().remove("fitq2_slots");
            }),
            ("differs from this engine's class menu", |doc| doc["fitq2_slots"]["slot_class"] = "M".into()),
            ("differs from its routed layout", |doc| doc["fitq2_slots"]["tile_order"] = "n64_major".into()),
        ];
        for (expected, edit) in edits {
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_slot_program_bank(bank_dir.path(), SlotClass::L, ExpertTileOrder::InputMajor)?;
            let path = bank_dir.path().join("exl3").join(catalog.package_name()).join("rtx-tp1/m80/v41_exl3.json");
            let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            edit(&mut doc);
            std::fs::write(&path, serde_json::to_vec(&doc)?)?;
            let error = format!("{:#}", verify_program_bank(&catalog, &topology, &manifest, Request::Auto,
                SparkReplyFormat::Bf16, &[188]).unwrap_err());
            assert!(error.contains(expected) && error.contains("m80"), "{expected}: {error}");
        }
        Ok(())
    }

    #[test]
    fn fitq2_plan_spark_tower_prices_selected_workers_and_falls_back_only_for_auto() -> Result<()> {
        use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};
        let (dir, bank) = (tempfile::tempdir()?, tempfile::tempdir()?);
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
            vision_tensors: 333, ..Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR) })?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let manifest = install_fitq2_program_bank(bank.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?;
        let plan = |vision, copies, caps: [u64; 2], local| -> Result<PlanReport> {
            let mut layout = make_layout_options(vec![96 << 30], 0, Some(manifest.clone()));
            layout.spark_rank_bytes = caps.to_vec();
            layout.vision_replicas = copies;
            if local { layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::All); }
            Ok(input.plan_spark_count(&PlanOptions {
                vision, layout: Some(layout), inventory_host_memory: Some((256 << 30, 128 << 30)), ..Default::default()
            }, 2, Some(2))?)
        };
        let caps = [128 << 30; 2];
        let off = plan(MediaMode::Off, 1, caps, false)?;
        let text = off.memory_layout.as_ref().unwrap();
        let owners = [893_960_264u64, 438_340_864, 67_508_224, 158_674_944];
        let pin = |rank| MediaMode::Spark(Some(rank));
        for (vision, copies, ranks) in [(MediaMode::Auto, 1, vec![0]), (MediaMode::Spark(None), 1, vec![0]),
            (pin(1), 1, vec![1]), (pin(1), 2, vec![1, 0])] {
            let report = plan(vision, copies, caps, false)?;
            assert!(report.fits && report.executable(), "{vision}: {:?}", report.hints);
            let options = DeploymentOptions { rtx_gpus: 1, speculator: "off".into(), ..Default::default() };
            let deploy = DeploymentSpec::from_report(&report, &options)?;
            assert_eq!(deploy.encoder.unwrap().spark_ranks(), ranks);
            assert_eq!(deploy.spark_roles.len(), 2);
            for role in deploy.spark_roles {
                assert!(role.experts && role.encoder.is_some() == ranks.contains(&role.rank));
            }
            let memory = report.memory_layout.as_ref().unwrap();
            assert_eq!(memory.pool_tokens, text.pool_tokens);
            for (index, device) in memory.devices.iter().enumerate() {
                let selected = index > 0 && ranks.contains(&(index - 1));
                let charged = device.items.iter().filter(|item| item.format == "vision").map(|item| item.bytes).collect::<Vec<_>>();
                assert_eq!(charged, if selected { &owners[..] } else { &[] });
                assert_eq!(device.used_bytes(), text.devices[index].used_bytes() + charged.iter().sum::<u64>());
            }
        }
        let exact = text.devices[1].used_bytes() + owners.iter().sum::<u64>();
        let boundary = plan(pin(0), 1, [exact; 2], false)?;
        assert!(boundary.fits, "{:?}", boundary.hints);
        let tight = exact - 1;
        let auto = plan(MediaMode::Auto, 1, [tight; 2], false)?;
        assert!(auto.fits && auto.encoder.unwrap().kind == EncoderKind::Rtx { gpu: 0 }, "{:?}", auto.hints);
        let auto = plan(MediaMode::Auto, 1, [tight, caps[1]], false)?;
        assert!(auto.fits && auto.encoder.unwrap().spark_ranks() == [1], "{:?}", auto.hints);
        for (vision, copies, local) in [(pin(0), 1, false), (pin(2), 1, false), (pin(1), 2, false),
            (MediaMode::Spark(None), 3, false), (pin(0), 1, true)] {
            let refused = plan(vision, copies, [tight, caps[1]], local)?;
            assert!(!refused.fits && refused.hints.iter().any(|hint| hint.what.contains(&format!("VISION={vision}"))),
                "{vision}: {:?}", refused.hints);
        }
        Ok(())
    }

    /// `VISION` over a package without a tower, with one missing a tensor and with a whole one, on cards with and
    /// without room for it: where the plan puts the tower, what it charges, and what it says otherwise.
    #[test]
    fn fitq2_plan_places_and_charges_the_tower() -> Result<()> {
        let bank = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(bank.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?;
        let package = |tensors| -> Result<_> {
            let dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
                vision_tensors: tensors, ..Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR) })?;
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            Ok((dir, input))
        };
        let plan = |input: &PlanInput, vision, cards: &[u64], pool: Option<u64>| -> Result<PlanReport> {
            let mut layout = make_layout_options(cards.to_vec(), 0, Some(manifest.clone()));
            layout.pool_tokens = pool;
            Ok(input.plan_spark_count(&PlanOptions {
                vision, layout: Some(layout), inventory_host_memory: Some((256 << 30, 128 << 30)), ..Default::default()
            }, 0, Some(0))?)
        };
        let kind = |report: &PlanReport| report.encoder.as_ref().map(|encoder| encoder.kind.clone());
        let hints = |report: &PlanReport| report.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; ");
        // The arena, the scratch and the cuBLAS handle with its first use.
        let tower_bytes = |report: &PlanReport, card: usize| report.memory_layout.as_ref().unwrap().devices[card].items.iter()
            .filter(|item| item.format == "vision").map(|item| item.bytes).collect::<Vec<_>>();
        let (weights, scratch) = (893_960_264, 438_340_864);
        let charged = vec![weights, scratch, 64 << 20, 2 << 20];
        let (rtx, card) = (|gpu| MediaMode::Rtx(Some(gpu)), 101_973_491_712u64);

        let (_dir, whole) = package(333)?;
        let text = plan(&whole, MediaMode::Off, &[card], None)?;
        assert!(text.fits && kind(&text) == Some(EncoderKind::Off) && tower_bytes(&text, 0).is_empty());
        let text_pool = text.memory_layout.as_ref().unwrap().pool_tokens;
        for vision in [MediaMode::Auto, MediaMode::Rtx(None), rtx(0)] {
            let report = plan(&whole, vision, &[card], None)?;
            assert!(report.fits && report.placement_supported, "{vision}: {}", hints(&report));
            let encoder = report.encoder.as_ref().unwrap();
            assert_eq!((&encoder.kind, encoder.weights, encoder.scratch), (&EncoderKind::Rtx { gpu: 0 }, weights, scratch));
            assert_eq!(tower_bytes(&report, 0), charged, "{vision}");
            let memory = report.memory_layout.as_ref().unwrap();
            assert!(memory.devices[0].free_bytes() >= 0 && memory.pool_tokens < text_pool, "{vision}");
        }

        // Each card of a pair, and the emptier one when the request leaves the choice.
        for (vision, cards, home) in [(rtx(0), [card; 2], 0), (rtx(1), [card; 2], 1),
            (MediaMode::Auto, [card, card - (4 << 30)], 0), (MediaMode::Auto, [card - (4 << 30), card], 1)] {
            let report = plan(&whole, vision, &cards, Some(1 << 20))?;
            assert_eq!(kind(&report), Some(EncoderKind::Rtx { gpu: home }), "{vision} {cards:?}: {}", hints(&report));
            assert_eq!(tower_bytes(&report, home), charged);
            assert!(tower_bytes(&report, 1 - home).is_empty());
        }

        // A card with room for the pinned pool, but not for the tower beside it.
        let pinned = plan(&whole, MediaMode::Off, &[card], Some(1 << 20))?;
        let tight = pinned.memory_layout.as_ref().unwrap().devices[0].used_bytes() + (512 << 20);
        let dropped = plan(&whole, MediaMode::Auto, &[tight], Some(1 << 20))?;
        assert!(dropped.fits && kind(&dropped) == Some(EncoderKind::Off), "{}", hints(&dropped));
        assert!(dropped.encoder.as_ref().unwrap().reason.contains("does not fit beside this launch"), "{:?}", dropped.encoder);
        assert!(tower_bytes(&dropped, 0).is_empty());
        let refused = plan(&whole, rtx(0), &[tight], Some(1 << 20))?;
        assert!(!refused.fits && hints(&refused).contains("VISION=rtx:0: the vision tower (1332301128 bytes) does not fit"),
            "{}", hints(&refused));

        for (vision, expected) in [(rtx(1), "VISION=rtx:1: the launch has 1 RTX"),
            (MediaMode::Spark(None), "VISION=spark: vision requires a Spark holding experts")] {
            let report = plan(&whole, vision, &[card], None)?;
            assert!(!report.fits && !report.placement_supported && hints(&report).contains(expected), "{}", hints(&report));
        }
        for (tensors, reason) in [(0, "the package has no vision tower"),
            (332, "incomplete vision tower: model.visual.blocks.26.norm2.weight is missing")] {
            let (_dir, input) = package(tensors)?;
            let auto = plan(&input, MediaMode::Auto, &[card], None)?;
            assert!(auto.fits && kind(&auto) == Some(EncoderKind::Off), "{}", hints(&auto));
            assert_eq!(auto.encoder.as_ref().unwrap().reason, reason);
            assert_eq!(auto.memory_layout.as_ref().unwrap().pool_tokens, text_pool);
            let explicit = plan(&input, rtx(0), &[card], None)?;
            assert!(!explicit.fits && !explicit.placement_supported
                && hints(&explicit).contains(&format!("VISION=rtx:0: {reason}")), "{}", hints(&explicit));
            assert!(plan(&input, MediaMode::Off, &[card], None)?.fits);
        }

        // Catalog geometry gates both starts before tower selection, even with all 333 tensors.
        let (dir, _) = package(333)?;
        let config = dir.path().join("config.json");
        let mut json: serde_json::Value = cuteafd_loader_io::read_json_file(&config)?;
        json.as_object_mut().unwrap().remove("vision_config");
        std::fs::write(&config, serde_json::to_vec(&json)?)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let err = Qwen4Fitq2Catalog::open(&view).err().context("missing vision geometry")?;
        assert!(format!("{err:#}").contains("bundled vision tower geometry"), "{err:#}");

        // The start also needs the image processor of a whole tower.
        let (dir, input) = package(333)?;
        let processor = dir.path().join("preprocessor_config.json");
        for (broken, detail) in [(None, "No such file"), (Some("{"), "EOF"), (Some(r#"{"patch_size": 0}"#), "invalid processor geometry")] {
            match broken { None => std::fs::remove_file(&processor)?, Some(text) => std::fs::write(&processor, text)? }
            let auto = plan(&input, MediaMode::Auto, &[card], None)?;
            let reason = &auto.encoder.as_ref().unwrap().reason;
            assert!(auto.fits && kind(&auto) == Some(EncoderKind::Off), "{}", hints(&auto));
            assert!(reason.starts_with("the vision tower's preprocessor_config.json: ") && reason.contains(detail), "{reason}");
            let explicit = plan(&input, rtx(0), &[card], None)?;
            assert!(!explicit.fits && hints(&explicit).contains(&format!("VISION=rtx:0: {reason}")), "{}", hints(&explicit));
            assert!(plan(&input, MediaMode::Off, &[card], None)?.fits);
        }
        Ok(())
    }
}
