//! Quantized operands of the optional, whole-rank-zero Qwen4 FITQ drafter.
//! The backbone plan must never include these records. The draft uses its own
//! expert codes, so its own pair or slot programs, independent of the target's.
use super::{Qwen4Config, Qwen4Fitq2Topology, resolve_routed_pair};
use crate::families::qwen4::core::mtp_expected;
use anyhow::{Context, Result, ensure};
use cuteafd_core::{DType, ExpertGeometry, Exl3RowPolicy};
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide, exl3_contract::routed as is_routed, exl3_storage::FITQ_Q4K6,
    fitq2::Kind,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        DenseProjectionStaging, ExpertTileOrder, Fitq2RoutedPrograms, RoutedLayerStaging, ResidentAccounting, RtxWorkspace,
        plan_dense_projection, plan_routed_layer_staging_abi, resident_accounting,
    },
    plan::checkpoint::CheckpointView,
    shared::dense_read::MountLoad,
    serving_capacity::{Exl3Epilogue, Exl3WorkspaceAlign, exl3_rtx_output_bytes, exl3_workspace_bytes_with_align},
};
use cuteafd_loader_placement::{plan::{checkpoint::Checkpoint, fitq_prefill::{CorePrecision, Policy}},
    serving_capacity::WeightArenaLayout};
use cuteafd_loader_plan::plan::fitq_bank::{RoutedLayout, TileOrder, package_root_beside};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, path::Path};

/// Source descriptors for the native trellis and expert stagers. Exact norms,
/// routers and hyper-connections are separate operands.
#[derive(Debug)]
pub struct MtpQuantized {
    pub dense: Vec<DenseProjectionStaging>,
    pub routed: RoutedLayerStaging,
    pub programs: Fitq2RoutedPrograms,
}

impl MtpQuantized {
    pub fn plan(view: &CheckpointView, cfg: &Qwen4Config, order: ExpertTileOrder) -> Result<Self> {
        ensure!(cfg.mtp_layers == 1, "Qwen4 FITQ requires one MTP layer");
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        let mut expected = mtp_expected(cfg);
        let mut dense = Vec::with_capacity(expected.len());
        let mut exact_feedback = 0;
        for (name, record) in &manifest.records {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            if record.kind == Kind::Exact && matches!(stem, "mtp.fc_hidden" | "mtp.fc_embedding") {
                let shape = expected.remove(&format!("{stem}.weight"))
                    .with_context(|| format!("{name}: duplicate MTP feedback projection"))?;
                let data = record.parts.get("data").context("missing FITQ feedback data")?;
                ensure!(record.shape == shape && data.shape == shape && data.dtype == DType::Bf16,
                    "{name}: expected exact BF16 {shape:?}");
                exact_feedback += 1;
                continue;
            }
            if !name.starts_with("mtp.") || !matches!(record.kind, Kind::Linear { .. }) {
                continue;
            }
            if is_routed(name) {
                ensure!(
                    name.starts_with("mtp.layers.0.mlp.experts."),
                    "{name}: unexpected MTP expert"
                );
                continue;
            }
            let shape = expected
                .remove(&format!("{stem}.weight"))
                .with_context(|| format!("{name}: unexpected or duplicate MTP projection"))?;
            let plan = plan_dense_projection(manifest, name, TrellisSide::Output, 0, 1, None)?;
            ensure!(
                plan.marker != 8,
                "{name}: core_code=plain8 is unsupported for native Qwen4 FITQ MTP, which requires fq6"
            );
            ensure!(
                plan.marker as usize == FITQ_Q4K6 && plan.global_shape == shape.as_slice(),
                "{name}: Qwen4 FITQ MTP requires fq6 {shape:?}"
            );
            dense.push(plan);
        }
        ensure!(exact_feedback != 1, "mtp.fc_hidden.weight and mtp.fc_embedding.weight must both be BF16 or both fq6");
        if let Some(name) = expected.keys().next() {
            anyhow::bail!(
                "{name}: missing fq6 MTP projection (BF16 requires a complete native core)"
            );
        }
        let (routed, programs) = draft_experts(view, cfg, order)?;
        Ok(Self {
            dense,
            routed,
            programs,
        })
    }
}

/// The draft's expert layer and the programs that run it: the exported pair of its codes or, when no
/// pair decodes them, the slot programs (#1053).
fn draft_experts(
    view: &CheckpointView,
    cfg: &Qwen4Config,
    order: ExpertTileOrder,
) -> Result<(RoutedLayerStaging, Fitq2RoutedPrograms)> {
    const PREFIX: &str = "mtp.layers.0.mlp";
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let codes = manifest
        .records
        .iter()
        .filter(|(name, _)| name.starts_with("mtp.layers.0.mlp.experts."))
        .filter_map(|(_, record)| match record.kind {
            Kind::Linear { marker, .. } => Some(marker as usize),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    let programs = Fitq2RoutedPrograms::resolve(
        resolve_routed_pair(&codes),
        [(PREFIX.to_owned(), &codes)],
        true,
    )
    .and_then(|programs| programs.for_family("qwen4_moe"))
    .context("Qwen4 FITQ MTP draft experts")?;
    let routed =
        plan_routed_layer_staging_abi(view, PREFIX, 1, 0, 1, 0, false, false, order, programs.abi())?;
    ensure!(
        routed.gated
            && routed.experts == cfg.experts
            && routed.hidden == cfg.hidden
            && routed.global_intermediate == cfg.moe_intermediate,
        "Qwen4 FITQ MTP routed geometry differs from the configured gated expert bank"
    );
    routed.verify_accounting()?;
    Ok((routed, programs))
}

/// Resident representation of a bundled FITQ drafter core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpNativeFormat {
    Bf16,
    BlockFp8,
    Fq6,
}

/// A whole-rank-zero native draft. No target records or model-wide conversion settings
/// participate in the selection. Only the ten core matrices can be downscaled.
#[derive(Debug)]
pub struct MtpNative {
    geometry: Qwen4Config,
    checkpoint: Checkpoint,
    arena: WeightArenaLayout,
    expert_arena: WeightArenaLayout,
    dense: Vec<DenseProjectionStaging>,
    fp8: BTreeMap<String, [usize; 2]>,
    pub routed: RoutedLayerStaging,
    pub programs: Fitq2RoutedPrograms,
}

impl MtpNative {
    pub fn plan(
        view: &CheckpointView,
        format: MtpNativeFormat,
        order: ExpertTileOrder,
        entry_device: i32,
    ) -> Result<Self> {
        use crate::{
            families::qwen4::{moe_fp8::Qwen4MoeFp8, weight_layout::native_mtp_arena},
            plan::families::qwen4_moe::mtp_dense_shape,
        };
        let cfg = Qwen4MoeFp8::geometry(&view.config()?)?;
        ensure!(cfg.mtp_layers == 1, "Qwen4 FITQ requires one MTP layer");
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        let (dense, routed, programs) = if format == MtpNativeFormat::Fq6 {
            let draft = MtpQuantized::plan(view, &cfg, order)?;
            (draft.dense, draft.routed, draft.programs)
        } else {
            let (routed, programs) = draft_experts(view, &cfg, order)?;
            (Vec::new(), routed, programs)
        };
        let projections = mtp_expected(&cfg);
        let mut parts = HashMap::new();
        for (name, record) in &manifest.records {
            if !name.starts_with("mtp.") || record.kind == Kind::Signs {
                continue;
            }
            if is_routed(name) {
                ensure!(
                    name.starts_with("mtp.layers.0.mlp.experts.")
                        && matches!(record.kind, Kind::Linear { .. }),
                    "{name}: expected FITQ routed MTP expert"
                );
                continue;
            }
            if matches!(record.kind, Kind::Linear { .. }) {
                ensure!(
                    format == MtpNativeFormat::Fq6,
                    "{name}: cannot mix quantized projections with a BF16 MTP core"
                );
                continue;
            }
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            ensure!(
                format != MtpNativeFormat::Fq6
                    || !dense.iter().any(|p| p.stem == stem),
                "{name}: duplicate exact and fq6 MTP projection"
            );
            let shape = mtp_dense_shape(&cfg, stem)
                .with_context(|| format!("{name}: unexpected exact MTP operand"))?;
            let meta = record
                .parts
                .get("data")
                .context("missing FITQ exact data")?;
            let bytes = shape
                .iter()
                .try_fold(2usize, |n, &d| n.checked_mul(d))
                .context("MTP operand size overflow")?;
            ensure!(
                meta.dtype == DType::Bf16
                    && record.shape == shape
                    && meta.shape == shape
                    && meta.byte_length == bytes as u64,
                "{name}: expected exact BF16 {shape:?}"
            );
            ensure!(
                parts
                    .insert(meta.name.as_str(), format!("{stem}.weight"))
                    .is_none(),
                "{name}: duplicate MTP data"
            );
        }
        // As in fitq2_exact_checkpoint, map logical names onto the original
        // shard ranges. This scoped index contains only the draft's exact records.
        let mut checkpoint =
            Checkpoint::open_view_for_role(view, "mtp", |name| parts.contains_key(name))?;
        checkpoint.weight_map.clear();
        for t in &mut checkpoint.tensors {
            let logical = parts
                .get(t.meta.name.as_str())
                .context("unexpected FITQ header")?;
            ensure!(
                checkpoint
                    .weight_map
                    .insert(logical.clone(), t.shard.clone())
                    .is_none(),
                "duplicate MTP operand {logical}"
            );
            t.meta.name.clone_from(logical);
        }
        checkpoint
            .tensors
            .sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        let by_name: HashMap<_, _> = checkpoint
            .tensors
            .iter()
            .map(|t| (t.meta.name.as_str(), t))
            .collect();
        let mut fp8 = BTreeMap::new();
        for (name, shape) in projections {
            if dense.iter().any(|p| p.stem == name.trim_end_matches(".weight")) {
                continue;
            }
            ensure!(
                by_name.contains_key(name.as_str()),
                "{name}: missing BF16 MTP core projection"
            );
            if format == MtpNativeFormat::BlockFp8 {
                fp8.insert(
                    name.trim_end_matches(".weight").to_owned(),
                    [shape[0], shape[1]],
                );
            }
        }
        let arena = native_mtp_arena(&cfg, &by_name, &fp8, &dense)?;
        let expert_arena = cuteafd_loader_placement::formats::fitq2::rank_arena_layout(
            entry_device, "fitq2", &[&routed],
        )?;
        Ok(Self {
            geometry: cfg,
            checkpoint,
            arena,
            dense,
            expert_arena,
            fp8,
            routed,
            programs,
        })
    }

    /// The mount uses mapped host input windows and a reusable FP8 quantization
    /// table. Block conversion writes into final arena views with no device copy
    /// of the BF16 source. Each operation drains before its window is reused.
    pub fn mount_load(&self) -> Result<MountLoad> {
        use cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES as TRANSFORM_BYTES;
        use cuteafd_loader_placement::shared::dense_read::{ReadBatch, STEP_BYTES};
        let mut load = MountLoad::default();
        for t in &self.checkpoint().tensors {
            let m = &t.meta;
            let rows = if m.shape.len() == 2 { m.shape[0] } else { 1 };
            let width = usize::try_from(m.byte_length)? / rows;
            let stem = m.name.strip_suffix(".weight").context("MTP operand name")?;
            let rows = if self.fp8().contains_key(stem) {
                let n = rows.min((TRANSFORM_BYTES / width / 128).max(1) * 128);
                ensure!(
                    n * width <= STEP_BYTES,
                    "MTP transform exceeds the pinned staging window"
                );
                let table = cuteafd_ffi::programs::fp8_load_table_bytes(n, 128)?;
                load.pinned_tables = load.pinned_tables.max(table as u64);
                n
            } else {
                rows
            };
            load.merge(MountLoad::read(ReadBatch::new(
                rows, width, width, STEP_BYTES,
            )?));
        }
        Ok(load)
    }

    /// The dense stager, exact reader and routed stager run one after another.
    pub fn staging_bytes(&self) -> Result<[(&'static str, u64); 3]> {
        use cuteafd_loader_placement::formats::fitq2::dense_batch_peak_transient_bytes;
        Ok([
            ("dense", dense_batch_peak_transient_bytes(self.dense())?),
            ("reader", self.reader_bytes()?),
            ("routed", self.routed.transient_expert_staging_bytes),
        ])
    }

    fn reader_bytes(&self) -> Result<u64> {
        let reader = self.mount_load()?;
        reader.pinned_source.checked_add(reader.full_row_cache)
            .and_then(|n| n.checked_add(reader.pinned_tables))
            .context("MTP dense reader size overflow")
    }

    /// The core arena packs exact and trellis operands together. Charge each
    /// matrix once, attributing the remaining views to the exact records.
    pub(super) fn accounting(&self) -> Result<ResidentAccounting> {
        ensure!(!self.dense.is_empty(), "expected an fq6 MTP core");
        let mut acc = resident_accounting(&[], &self.dense, &[&self.routed])?;
        let dense = acc.dense_matrix_bytes.total()?.checked_add(acc.dense_arena_alignment_bytes)
            .context("MTP dense arena overflow")?;
        acc.set_resident_exact_bytes((self.arena.bytes() as u64).checked_sub(dense)
            .context("MTP dense operands exceed the core arena")?)?;
        ensure!(acc.total_resident_bytes.checked_sub(self.arena.bytes() as u64)
            == Some(self.expert_arena.bytes() as u64), "MTP arena accounting differs from the mount");
        acc.peak_transient_staging_bytes = acc.peak_transient_staging_bytes.max(self.reader_bytes()?);
        Ok(acc)
    }

    /// The draft is a whole, independent TP1 package even for a sharded
    /// target. Check the programs selected for each capacity before pricing it.
    pub fn installed_workspace(&self, manifest: &Path, topology: &Qwen4Fitq2Topology) -> Result<RtxWorkspace> {
        let geometry = ExpertGeometry::QWEN4_MOE;
        let package = package_root_beside(manifest, &super::package_name(self.programs.bits()))?.join("rtx-tp1");
        let layout = RoutedLayout {
            geometry, width: self.geometry.moe_intermediate, experts: self.geometry.experts,
            routed: self.programs, spark: false,
        };
        let rows = topology.bound_rows();
        let policy = topology.routed_programs(self.programs, Policy::Exact);
        topology.decode.check_tiers(&self.routed.tiers.iter().map(|t| t.marker as usize).collect::<Vec<_>>())?;
        let mut order = TileOrder::default();
        order.record(self.routed.tile_order, manifest)?;
        layout.check_bank(&package, &topology.bound_capacities()?, Policy::Exact, &mut order)?;
        let mut manifests = Vec::new();
        // The target has already passed verification, so missing draft
        // exports alongside its INT8 experts make the build partial.
        let mut int8 = cuteafd_loader_placement::plan::fitq_programs::Int8Programs::default();
        if topology.decode.routed == Policy::Int8 && topology.onboard_layers > 0 { int8.found(); }
        for cap in policy.capacities(Exl3RowPolicy::for_geometry(geometry), rows)? {
            let export = policy.export(cap);
            let path = package.join(&export).join("v41_exl3.json");
            if policy.a8_decode(cap) && !path.try_exists()? {
                int8.missing(format!("missing FITQ MTP routed int8 decode program {}", path.display()));
                continue;
            }
            let value = layout.check_installed(&package, &export, cap, policy.slot_kernel(cap), &mut order)?;
            policy.check_export(cap, &value).with_context(|| path.display().to_string())?;
            if policy.a8_decode(cap) { int8.found(); }
            manifests.push(value);
        }
        int8.decode("qwen4moe")?;
        let scratch = exl3_workspace_bytes_with_align(&manifests, false, Exl3Epilogue::Sum,
            Exl3WorkspaceAlign::for_rtx_geometry(geometry))?;
        let output = exl3_rtx_output_bytes(rows as u64, self.geometry.hidden as u64)?;
        Ok(RtxWorkspace { rows, policy, requests: [usize::try_from(scratch)?, usize::try_from(output)?] })
    }

    pub fn split_feedback(&self) -> bool {
        self.fp8.contains_key("mtp.fc_hidden") || self.dense.iter().any(|p| p.stem == "mtp.fc_hidden")
    }

    /// Bind only programs that the target does not already load. The resulting
    /// charge is consumed by both live admission and the compact executor.
    pub fn admit_programs(
        &self,
        bank: &mut super::ProgramBankVerification,
        topology: &super::Qwen4Fitq2Topology,
        sms: &[usize],
        manifest: &std::path::Path,
    ) -> Result<Vec<String>> {
        if self.dense.is_empty() && self.fp8.is_empty() {
            return Ok(Vec::new());
        }
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
        if self.split_feedback() {
            ensure!(manifest["programs"].as_array().is_some_and(|rows| rows.iter()
                .any(|row| row["name"] == "qwen4moe_mtp_norm")), "missing qwen4moe_mtp_norm for split MTP feedback");
        }
        let (decode, prefill) = (topology.decode_rows, topology.prefill_rows);
        if !self.fp8.is_empty() {
            return self.fp8_programs(&manifest, decode, prefill);
        }
        let charges = bank.core_charges.with_fitq_mtp(self, decode, prefill, CorePrecision {
            fitq: bank.resolved_prefill.core, mul1: Policy::Exact, fitq_decode: topology.decode.core }, sms, &manifest)?;
        let extra = charges.programs.iter().filter(|name| !bank.dense_core_programs.contains(name))
            .cloned().collect();
        bank.core_charges = charges;
        Ok(extra)
    }

    /// Only the entry owner needs these native W8A16 programs. Decode and
    /// verification use the same capacity stage for every live row count.
    fn fp8_programs(
        &self,
        bank: &serde_json::Value,
        decode: usize,
        prefill: usize,
    ) -> Result<Vec<String>> {
        use cuteafd_ffi::{
            draft_projection::ProjectionOutput,
            native_attention::{validate_decode_package_geometry, validate_package_geometry},
        };
        use crate::families::qwen4::core_admission::FP8_SCRATCH_BYTES;
        let mut programs = std::collections::BTreeSet::new();
        for &[n, k] in self.fp8().values() {
            for (name, scratch) in [
                validate_decode_package_geometry(bank, k, n, decode, ProjectionOutput::Bf16)?,
                validate_package_geometry(bank, k, n, prefill, ProjectionOutput::Bf16)?,
            ] {
                ensure!(
                    scratch == FP8_SCRATCH_BYTES,
                    "{name}: MTP FP8 scratch differs from the borrowed z plane"
                );
                programs.insert(name);
            }
        }
        Ok(programs.into_iter().collect())
    }

    pub fn dense(&self) -> &[DenseProjectionStaging] {
        &self.dense
    }
    pub fn expert_arena(&self) -> &WeightArenaLayout {
        &self.expert_arena
    }

    /// Separate immutable backings, including independent SM120 allocation tails.
    pub fn weight_components(
        &self,
        maximum_pages: u64,
    ) -> Result<Vec<cuteafd_loader_placement::placement::planner::Component>> {
        use cuteafd_loader_placement::placement::planner::{
            Lifetime, Location, Phase, weight_arena_components,
        };
        let mut components = Vec::new();
        for layout in [&self.arena, &self.expert_arena] {
            components.extend(weight_arena_components(
                layout,
                Location::coordinator(0),
                Lifetime {
                    first: Phase::DraftLoad,
                    last: Phase::Growth,
                },
                maximum_pages,
                cuteafd_core::memory_layout::MemoryKind::DrafterWeights,
            )?);
        }
        Ok(components)
    }

    pub fn geometry(&self) -> &Qwen4Config {
        &self.geometry
    }
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }
    pub fn arena(&self) -> &WeightArenaLayout {
        &self.arena
    }
    pub fn fp8(&self) -> &BTreeMap<String, [usize; 2]> {
        &self.fp8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::fitq2::{
        QWEN4_FITQ2_3BPW_PAIR, test_fixture::qwen4_moe_fitq2_config,
    };
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_sparse_checkpoint,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{plan_dense_staging, plan_routed_staging},
        plan::checkpoint::CoreView,
    };

    #[test]
    fn fitq2_bundled_mtp_stages_fq6_and_mixed_experts_only_when_selected() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&qwen4_moe_fitq2_config())?;
        let layer = cfg.layers as i64;
        let mut linears = Vec::new();
        let mut add = |record_name: String, shape: [usize; 2], code: &str| {
            linears.push(FixtureLinearSpec {
                record_name,
                layer,
                shape,
                code: code.into(),
                shard: 0,
                role: "linear".into(),
                sign_in: format!("signs.{}", shape[1]),
            });
        };
        for (name, shape) in mtp_expected(&cfg) {
            add(name, [shape[0], shape[1]], "fq6");
        }
        for expert in 0..cfg.experts {
            let code = ["fq2p5", "fq3p5"][expert % 2];
            for proj in ["gate", "up", "down"] {
                let mut shape = [cfg.moe_intermediate, cfg.hidden];
                if proj == "down" {
                    shape.reverse();
                }
                add(
                    format!("mtp.layers.0.mlp.experts.{expert}.{proj}_proj.weight"),
                    shape,
                    code,
                );
            }
        }
        let signs = [
            ("signs.2048", 2048, layer, 0),
            ("signs.4096", 4096, layer, 0),
            ("signs.512", 512, layer, 0),
        ];
        let dir = tempfile::tempdir()?;
        let order = ExpertTileOrder::InputMajor;
        for code in ["fq6", "plain8", "BF16"] {
            let fc = "mtp.fc_hidden.weight";
            let mut exact = Vec::new();
            if code == "plain8" {
                linears
                    .iter_mut()
                    .find(|p| p.record_name == fc)
                    .unwrap()
                    .code = code.into();
            } else if code == "BF16" {
                linears.retain(|p| p.record_name != fc);
                exact.push((
                    fc,
                    "BF16",
                    vec![cfg.hidden, cfg.hidden],
                    layer,
                    "fc_hidden",
                    0,
                ));
            }
            generate_sparse_checkpoint(dir.path(), 1, cfg.layers, None, &signs, &linears, &exact);
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            assert!(plan_dense_staging(&view, &Default::default(), &[6, 8], 0, 1, |_| None)?.is_empty());
            assert!(plan_routed_staging(&view, 1, 0, false, false, order)?.is_empty());
            let plan = MtpQuantized::plan(&view, &cfg, order);
            if code != "fq6" {
                let message = plan.unwrap_err().to_string();
                assert!(message.contains(fc) && message.contains(code), "{message}");
            } else {
                let plan = plan?;
                assert_eq!(plan.dense.len(), 10);
                assert_eq!(plan.programs.pair(), Some(QWEN4_FITQ2_3BPW_PAIR));
                assert_eq!(plan.routed.projections.len(), 3 * cfg.experts);
            }
        }
        Ok(())
    }
}
