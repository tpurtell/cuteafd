//! Rank-zero loading of BF16, converted FP8 and native fq6 MTP cores.
//! The draft has its own mixed-tier routed bank, independent of target onboarding.
use super::super::engine::{HybridExperts, MtpExperts};
use super::*;
use crate::shared::experts::rtx::dense::{DenseLoad, TRANSFORM_BYTES};
use crate::shared::experts::rtx::{
    exl3::{Exl3Tp2Weights, fitq2::fitq2_rtx_workspace_requests},
    pair::Whole,
};
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_placement::shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES};
use cuteafd_loader_placement::{
    formats::fitq2::{RtxWorkspace, rank_arena_layout},
    plan::{checkpoint::CheckpointView, fitq_decode::{Decode, RoutedPrograms}, fitq_prefill::Policy},
};
use cuteafd_loader_qwen4::families::qwen4::fitq2::MtpNative;
use cuteafd_loader_plan::plan::fitq_bank::package_root_beside;
use cuteafd_loader_qwen4::families::qwen4::fitq2::package_name;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// The mount uses mapped host input windows and a reusable FP8 quantization
/// table. Block conversion writes into final arena views with no device copy
/// of the BF16 source. Each operation drains before its window is reused.
pub fn mount_load(plan: &MtpNative) -> Result<MountLoad> {
    let mut load = MountLoad::default();
    for t in &plan.checkpoint().tensors {
        let m = &t.meta;
        let rows = if m.shape.len() == 2 { m.shape[0] } else { 1 };
        let width = usize::try_from(m.byte_length)? / rows;
        let stem = m.name.strip_suffix(".weight").context("MTP operand name")?;
        let rows = if plan.fp8().contains_key(stem) {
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

/// The draft's pair can differ from the backbone's, even when the target
/// routes exclusively to Sparks. Always bind the independent TP1 export.
pub struct DraftExecution<'a> {
    view: &'a CheckpointView,
    plan: &'a MtpNative,
    package: PathBuf,
    workspace: RtxWorkspace,
}

impl<'a> DraftExecution<'a> {
    pub fn plan(
        view: &'a CheckpointView,
        plan: &'a MtpNative,
        manifest: &Path,
        rows: usize,
        decode: Decode,
    ) -> Result<Self> {
        ensure!(
            view.snapshot() == plan.checkpoint().snapshot,
            "MTP checkpoint binding changed"
        );
        let package =
            package_root_beside(manifest, &package_name(plan.programs.bits()))?.join("rtx-tp1");
        decode.check_tiers(&plan.routed.tiers.iter().map(|tier| tier.marker as usize).collect::<Vec<_>>())?;
        let policy = plan.programs.rtx(Policy::Exact, decode.routed);
        let requests = fitq2_rtx_workspace_requests(
            ExpertGeometry::QWEN4_MOE,
            &package,
            1,
            rows,
            policy,
            plan.routed.tile_order,
        )?;
        Ok(Self {
            view,
            plan,
            package,
            workspace: RtxWorkspace {
                rows,
                policy,
                requests,
            },
        })
    }

    pub fn native(&self) -> &MtpNative {
        self.plan
    }

    pub fn workspace(&self) -> RtxWorkspace {
        self.workspace
    }

    /// Preload this MTP stage's whole-rank EXL3 modules on `device` inside `PreWeight`
    /// so their CUDA driver code residency is captured in the pre-weight memory sample.
    pub fn preload_modules<'b>(
        &self,
        device: Device<'b>,
    ) -> Result<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'b>>> {
        crate::shared::experts::rtx::exl3::fitq2::preload_fitq2_modules(
            device,
            ExpertGeometry::QWEN4_MOE,
            &self.package,
            1,
            self.workspace.rows,
            self.workspace.policy,
            self.plan.routed.tile_order,
        )
    }

    pub fn placement(
        &self,
        cfg: &Qwen4Config,
        view: &CheckpointView,
        rows: usize,
    ) -> Result<cuteafd_loader_placement::placement::DraftExpertPlacement> {
        use cuteafd_loader_placement::placement::{
            DraftExpertPlacement, ExpertHome, FfnMode, LayerMode,
        };
        ensure!(
            self.plan.geometry() == cfg
                && self.view.snapshot() == view.snapshot()
                && self.workspace.rows == rows,
            "MTP draft does not match target geometry, snapshot or row capacity"
        );
        Ok(DraftExpertPlacement {
            mode: LayerMode::Whole {
                gpu: 0,
                ffn: FfnMode::Owner,
            },
            experts: ExpertHome::RtxWhole { gpu: 0 },
            layers: vec![cfg.layers],
            arena_bytes: self.plan.expert_arena().bytes() as u64,
            unit_map_fingerprints: Vec::new(),
        })
    }

    pub fn mount(&self, device: Device<'a>, stream: *mut c_void) -> Result<MountedDraft<'a>> {
        let plan = self.plan;
        // Native RTX validates absolute IDs against the process inventory.
        // A validated one-stage draft owns the first ID beyond the backbone.
        crate::shared::experts::rtx::native::register_stage_inventory(
            &["qwen4moe"],
            plan.geometry().mtp_layers,
        )?;
        let layout = rank_arena_layout(device.id, "fitq2", &[&plan.routed])?;
        ensure!(
            &layout == plan.expert_arena(),
            "MTP expert owner differs from admission"
        );
        let budget = self
            .workspace
            .requests
            .iter()
            .try_fold(layout.bytes(), |n, &bytes| {
                n.checked_add(bytes).context("MTP expert budget overflow")
            })?;
        device.run(|| {
            let info = device.library.cuda_device_info(device.id)?;
            let sm120 = info.compute_capability_major == 12
                && info.compute_capability_minor == 0
                && info.integrated == 0;
            arena::admit_backings(
                [plan.arena().bytes(), layout.bytes()]
                    .into_iter()
                    .chain(self.workspace.requests)
                    .map(|bytes| (0, bytes)),
                &[sm120],
                &[device.library.cuda_memory_info()?.0],
            )?;
            let weights = mount(plan, device, stream)?;
            let experts = Exl3Tp2Weights::load_fitq2_draft(
                device,
                ExpertGeometry::QWEN4_MOE,
                self.view,
                &self.package,
                0,
                plan.routed.clone(),
                self.workspace,
                budget,
            )?;
            ensure!(
                experts.layers() == [plan.geometry().layers],
                "MTP expert stage differs from target depth"
            );
            Ok(MountedDraft { weights, experts })
        })
    }
}

pub struct MountedDraft<'a> {
    weights: MtpWeights<'a>,
    experts: Exl3Tp2Weights<'a>,
}

impl<'a> MountedDraft<'a> {
    /// Attach both owners before constructing Qwen4Engine, which sizes draft KV
    /// from model.mtp and sends the MTP step through HybridExperts::mtp.
    pub fn install(
        self,
        model: &mut Qwen4Weights<'a>,
        hybrid: &mut HybridExperts<'a>,
        entry: Device<'a>,
        rows: usize,
    ) -> Result<()> {
        self.install_with_modules(model, hybrid, entry, rows, None)
    }

    /// [`Self::install`] consuming EXL3 modules preloaded during `PreWeight`.
    pub fn install_with_modules(
        self,
        model: &mut Qwen4Weights<'a>,
        hybrid: &mut HybridExperts<'a>,
        entry: Device<'a>,
        rows: usize,
        modules: Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>>,
    ) -> Result<()> {
        use cuteafd_loader_plan::plan::family::Family;
        use cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE;
        ensure!(
            model.mtp.is_none() && hybrid.mtp.is_none(),
            "Qwen4 MTP already installed"
        );
        ensure!(
            self.experts.device().id == entry.id
                && std::ptr::eq(self.experts.device().library, entry.library)
                && self.experts.layers() == [model.layers.len()]
                && self.experts.max_rows() == rows,
            "MTP rank, depth or row capacity differs from target"
        );
        let hidden = ExpertGeometry::QWEN4_MOE.hidden as usize;
        let residency = self.weights.residency(hidden)?;
        let whole = entry.run(|| {
            Whole::with_combine(
                entry.library,
                entry.id,
                Box::new(self.experts.execution_with_modules(modules)?),
                hidden,
                rows,
                QWEN4_MOE.whole_expert_combine(),
            )
        })?;
        hybrid.mtp = Some(MtpExperts::Whole(whole));
        let feedback_format = self.weights.feedback.format();
        model.mtp = Some(self.weights);
        tracing::info!(
            residency,
            feedback_format,
            rows,
            device = entry.id,
            "Qwen4 FITQ native MTP resident"
        );
        Ok(())
    }
}

/// Mount the dense part of a planned draft on the entry device only. No target
/// representation or global FP8 policy is changed by the draft's selection.
pub fn mount<'a>(
    plan: &'a MtpNative,
    device: Device<'a>,
    stream: *mut c_void,
) -> Result<MtpWeights<'a>> {
    let cfg = plan.geometry();
    let dense = Rc::new(DenseLoad::mount(device.library));
    dense.admit_mount(mount_load(plan)?)?;
    let loader = Qwen4Loader {
        library: device.library,
        checkpoint: plan.checkpoint(),
        fp8_decode: false,
        fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax,
        stream,
        dense,
        arenas: None,
        half: None,
    };
    device.run(|| {
        let loader = loader.open_arenas(vec![(0, plan.arena().clone())], &[(device, stream)])?;
        let weights = if plan.fp8().is_empty() && plan.dense().is_empty() {
            let weights = loader.mtp(cfg)?;
            weights.layer.check_single_residency(false)?;
            weights
        } else {
            let core = SplitKeep {
                trellis: BTreeMap::new(),
                fp8: plan.fp8().clone(),
            };
            let mut trellis = BTreeMap::new();
            if !plan.dense().is_empty() {
                let arena = loader.arenas.as_ref().and_then(|a| a.draft.as_ref()).context("missing MTP core arena")?;
                let (staged, stats) = crate::shared::fitq2_staging::stage_dense_in_combined_arena(
                    device, &plan.checkpoint().snapshot, arena, plan.dense())?;
                ensure!(stats.peak_transient_bytes as u64 <= cuteafd_loader_placement::formats::fitq2::dense_batch_peak_transient_bytes(plan.dense())?,
                    "MTP dense staging exceeded admission");
                trellis = staged;
            }
            let mut projection = |stem: &str| if plan.dense().is_empty() {
                loader.split(&core, stem)
            } else {
                trellis.remove(stem).map(SplitWeights::Trellis)
                    .with_context(|| format!("missing MTP projection {stem}"))
            };
            let layer = loader.compact_layer_with("mtp.layers.0", Qwen4Attention::Full, false, &mut projection)?;
            let feedback = if plan.split_feedback() {
                MtpFeedback::Split([projection("mtp.fc_hidden")?, projection("mtp.fc_embedding")?])
            } else {
                MtpFeedback::Fused([loader.one("mtp.fc_hidden.weight")?, loader.one("mtp.fc_embedding.weight")?])
            };
            ensure!(trellis.is_empty(), "unused MTP trellis projections");
            MtpWeights {
                layer,
                norm_hidden: loader.one("mtp.pre_fc_norm_hidden.weight")?,
                norm_embed: loader.one("mtp.pre_fc_norm_embedding.weight")?,
                feedback,
                mixer: loader.hc("mtp.hyper_connection_mixer", false)?,
            }
        };
        loader.dense.release();
        weights.residency(cfg.hidden)?;
        ensure!(
            weights.bytes() == plan.arena().payload_bytes(),
            "MTP mounted payload differs from admission"
        );
        Ok(weights)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_sparse_checkpoint, patterned_bytes,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi, Fitq2RoutedPrograms},
        plan::checkpoint::{CheckpointView, CoreView},
    };
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotPrograms};
    use cuteafd_loader_qwen4::families::qwen4::fitq2::{
        MtpNativeFormat, QWEN4_FITQ2_3BPW_PAIR,
        test_fixture::{install_fitq2_slot_program_bank, qwen4_moe_fitq2_config},
    };
    use std::{fs, os::unix::fs::FileExt};

    /// Exercise the writer's real shard ranges and sign sharing without a device or program kit.
    #[test]
    #[ignore = "set CUTEAFD_QWEN4_FITQ_MTP_SNAPSHOT to a Qwen4 FITQ2 snapshot with fq6 MTP"]
    fn fitq2_mtp_stages_real_snapshot() -> Result<()> {
        use crate::shared::fitq2_staging::{HostArenaSink, stage_dense_projections, stage_routed_layer};
        use cuteafd_loader_placement::formats::fitq2::dense_staging_arena_layout;

        let root = PathBuf::from(std::env::var("CUTEAFD_QWEN4_FITQ_MTP_SNAPSHOT")?);
        let view = CheckpointView::select(&root, CoreView::Original)?;
        let plan = MtpNative::plan(&view, MtpNativeFormat::Fq6, ExpertTileOrder::InputMajor, 0)?;
        assert!(plan.fp8().is_empty());
        assert_eq!(plan.dense().len(), if plan.split_feedback() { 10 } else { 8 });
        assert_eq!(plan.routed.projections.len(), 3 * plan.geometry().experts);

        let mut dense = HostArenaSink::new(dense_staging_arena_layout("mtp", plan.dense())?);
        stage_dense_projections(&root, plan.dense(), &mut dense)?;
        dense.verify_complete()?;
        for (name, region) in dense.layout().views() {
            assert_eq!(plan.arena().view(name).unwrap().bytes(), region.bytes(), "{name}");
        }
        let mut feedback = 0;
        for tensor in &plan.checkpoint().tensors {
            let meta = &tensor.meta;
            assert!(meta.name.starts_with("mtp."));
            let mut data = vec![0; usize::try_from(meta.byte_length)?];
            fs::File::open(root.join(&tensor.shard))?.read_exact_at(&mut data, meta.byte_offset)?;
            if matches!(meta.name.as_str(), "mtp.fc_hidden.weight" | "mtp.fc_embedding.weight") {
                feedback += 1;
                assert_eq!(plan.arena().view(&meta.name).unwrap().bytes(), data.len());
            }
        }
        assert_eq!(feedback, if plan.split_feedback() { 0 } else { 2 });
        drop(dense);

        let mut routed = HostArenaSink::new(plan.routed.arena_layout("mtp")?);
        stage_routed_layer(&root, &plan.routed, &mut routed)?;
        routed.verify_complete()?;
        assert_eq!(routed.layout().payload_bytes(), plan.expert_arena().payload_bytes());
        for (name, region) in routed.layout().views() {
            let key = format!("{}.{name}", plan.routed.layer_prefix);
            let admitted = plan.expert_arena().view(&key).context("missing MTP expert view")?;
            assert_eq!(admitted.offset(), region.offset(), "{key}");
            assert_eq!(admitted.bytes(), region.bytes(), "{key}");
        }
        eprintln!("MTP staged {} fq6 projections, {} exact tensors, {} routed projections ({:?})",
            plan.dense().len(), plan.checkpoint().tensors.len(), plan.routed.projections.len(),
            plan.routed.projections.iter().map(|p| p.marker).collect::<std::collections::BTreeSet<_>>());
        Ok(())
    }

    #[test]
    fn fitq2_bundled_mtp_mounts_exact_block_fp8_and_fq6_with_mixed_experts() -> Result<()> {
        const CHILD: &str = "CUTEAFD_QWEN4_MTP_EXEC_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "families::qwen4::weights::fitq2_mtp::tests::fitq2_bundled_mtp_mounts_exact_block_fp8_and_fq6_with_mixed_experts",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .status()?;
            ensure!(status.success(), "MTP fixture child failed");
            return Ok(());
        }
        cuteafd_core::set_expert_geometry(ExpertGeometry::QWEN4_MOE)
            .map_err(|g| anyhow::anyhow!("geometry already {g:?}"))?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let mc = tempfile::tempdir_in(fixture.directory())?;
        cuteafd_loader_qwen4::plan::testing::write_qwen4_moe_mc_snapshot(mc.path(), "mcg", 4);
        let original = Checkpoint::open_view_for_role(
            &CheckpointView::select(mc.path(), CoreView::Original)?,
            "mtp",
            |name| name.starts_with("mtp.") && !name.contains(".experts."),
        )?;
        let cfg = Qwen4Config::from_moe_hf(&original.config)?;
        let layer = cfg.layers as i64;
        let mut exact = original
            .tensors
            .iter()
            .map(|t| {
                (
                    t.meta.name.as_str(),
                    "BF16",
                    t.meta.shape.clone(),
                    layer,
                    "mtp",
                    0,
                )
            })
            .collect::<Vec<_>>();
        let mut linears = Vec::new();
        for expert in 0..cfg.experts {
            for part in ["gate", "up", "down"] {
                let mut shape = [cfg.moe_intermediate, cfg.hidden];
                if part == "down" {
                    shape.reverse();
                }
                linears.push(FixtureLinearSpec {
                    record_name: format!("mtp.layers.0.mlp.experts.{expert}.{part}_proj.weight"),
                    layer,
                    role: part.into(),
                    shape,
                    code: ["fq2p5", "fq3p5"][expert % 2].into(),
                    sign_in: format!("signs.{}", shape[1]),
                    shard: 1,
                });
            }
        }
        let build = |exact: &[(&str, &str, Vec<usize>, i64, &str, usize)]| -> Result<_> {
            generate_sparse_checkpoint(
                dir.path(),
                2,
                cfg.layers,
                None,
                &[("signs.2048", 2048, layer, 1), ("signs.512", 512, layer, 1)],
                &linears,
                exact,
            );
            fs::write(
                dir.path().join("config.json"),
                serde_json::to_vec(&qwen4_moe_fitq2_config())?,
            )?;
            CheckpointView::select(dir.path(), CoreView::Original)
        };
        let view = build(&exact)?;
        let order = ExpertTileOrder::InputMajor;
        let bank = tempfile::tempdir_in(fixture.directory())?;
        let manifest =
            cuteafd_loader_qwen4::families::qwen4::fitq2::test_fixture::install_fitq2_program_bank(
                bank.path(),
                QWEN4_FITQ2_3BPW_PAIR,
                false,
                false,
                1,
                false,
            )?;
        let bf16 = MtpNative::plan(&view, MtpNativeFormat::Bf16, order, device.id)?;
        let fp8 = MtpNative::plan(&view, MtpNativeFormat::BlockFp8, order, device.id)?;
        crate::families::qwen4::fitq2_startup::tests::check_draft_admission(&view, &bf16)?;
        assert_eq!(fp8.programs.pair(), Some(QWEN4_FITQ2_3BPW_PAIR));
        assert_eq!(fp8.routed, bf16.routed);
        assert_eq!(fp8.fp8().len(), 10);
        assert!(fp8.arena().bytes() < bf16.arena().bytes());
        assert_eq!(mount_load(&bf16)?.pinned_tables, 0);
        assert!(mount_load(&fp8)?.pinned_tables > 0);
        let fc = "mtp.fc_hidden.weight";
        let mut source = Vec::new();
        for (i, t) in bf16.checkpoint().tensors.iter().enumerate() {
            let bytes = patterned_bytes(i as u64, "BF16", t.meta.byte_length as usize);
            fs::OpenOptions::new()
                .write(true)
                .open(dir.path().join(&t.shard))?
                .write_all_at(&bytes, t.meta.byte_offset)?;
            if t.meta.name == fc {
                source = bytes;
            }
        }
        let read = |a: &Allocation<'_>| -> Result<Vec<u8>> {
            let mut bytes = vec![0; a.buffer.bytes];
            device.run(|| library.copy_d2h_quiescent(&mut bytes, a.buffer))?;
            Ok(bytes)
        };
        let draft = DraftExecution::plan(&view, &bf16, &manifest, 2048, Decode::EXACT)?
            .mount(device, std::ptr::null_mut())?;
        assert_eq!(draft.experts.layers(), &[cfg.layers]);
        let w = draft.weights;
        drop(draft.experts);
        assert_eq!(w.residency(cfg.hidden)?, "bf16");
        assert_eq!(w.feedback.format(), "bf16");
        let MtpFeedback::Fused([hidden_fc, _]) = &w.feedback else {
            panic!()
        };
        assert_eq!(read(hidden_fc)?, source);
        let norm = read(&w.norm_hidden)?;
        drop(w);
        let execution = DraftExecution::plan(&view, &fp8, &manifest, 2048, Decode::EXACT)?;
        crate::families::qwen4::fitq2_startup::tests::check_draft_admission(&view, &fp8)?;
        let draft = execution.mount(device, std::ptr::null_mut())?;
        assert_eq!(draft.experts.layers(), &[cfg.layers]);
        let w = draft.weights;
        drop(draft.experts);
        assert_eq!(w.residency(cfg.hidden)?, "block-fp8");
        assert_eq!(w.feedback.format(), "block-fp8");
        assert_eq!(read(&w.norm_hidden)?, norm);
        assert!(w.layer.fp8_split() && !w.layer.has("w_in"));
        let MtpFeedback::Split([hidden_fc, _]) = &w.feedback else {
            panic!()
        };
        let SplitWeights::Fp8 {
            values,
            scales,
            shape,
        } = hidden_fc
        else {
            panic!()
        };
        assert_eq!(*shape, [cfg.hidden, cfg.hidden]);
        assert_eq!(values.buffer.bytes * 2, source.len());
        assert_eq!(
            scales.buffer.bytes,
            cfg.hidden * cfg.hidden / (128 * 128) * 4
        );
        let scales = read(scales)?;
        let q = read(values)?;
        for i in [0, cfg.hidden * 128, q.len() - 1] {
            let raw = f32::from_bits(
                (u16::from_le_bytes([source[2 * i], source[2 * i + 1]]) as u32) << 16,
            );
            let scale = (i / cfg.hidden / 128 * (cfg.hidden / 128) + i % cfg.hidden / 128) * 4;
            let scale = f32::from_le_bytes(scales[scale..scale + 4].try_into()?);
            let decoded =
                (1. + f32::from(q[i] & 7) / 8.) * 2f32.powi(i32::from(q[i] >> 3) - 7) * scale;
            assert!(
                (decoded - raw).abs() <= raw / 16.,
                "FP8 readback {i}: {decoded} vs {raw}"
            );
        }
        drop(w);
        exact.retain(|t| t.0 != fc);
        let missing = build(&exact)?;
        assert!(
            MtpNative::plan(&missing, MtpNativeFormat::BlockFp8, order, device.id)
                .unwrap_err()
                .to_string()
                .contains(fc)
        );

        let projections = cuteafd_loader_qwen4::families::qwen4::core::mtp_expected(&cfg);
        exact.retain(|t| !projections.contains_key(t.0));
        for (name, shape) in projections {
            linears.push(FixtureLinearSpec {
                record_name: name,
                layer,
                role: "linear".into(),
                shape: [shape[0], shape[1]],
                code: "fq6".into(),
                sign_in: format!("signs.{}", shape[1]),
                shard: 0,
            });
        }
        generate_sparse_checkpoint(
            dir.path(),
            2,
            cfg.layers,
            None,
            &[
                ("signs.2048", 2048, layer, 1),
                ("signs.512", 512, layer, 1),
                ("signs.4096", 4096, layer, 0),
            ],
            &linears,
            &exact,
        );
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&qwen4_moe_fitq2_config())?,
        )?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let plan = MtpNative::plan(&view, MtpNativeFormat::Fq6, order, device.id)?;
        crate::families::qwen4::fitq2_startup::tests::check_draft_admission(&view, &plan)?;
        assert_eq!(plan.dense().len(), 10);
        assert_eq!(plan.programs.pair(), Some(QWEN4_FITQ2_3BPW_PAIR));
        use cuteafd_loader_placement::placement::planner::{
            ComponentKind, Lifetime, Location, Phase,
        };
        let components = plan.weight_components(32)?;
        let owners = components
            .iter()
            .filter_map(|c| match &c.kind {
                ComponentKind::Allocation { template, .. } => Some(template),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(owners.len(), 2);
        for (owner, layout) in owners.into_iter().zip([plan.arena(), plan.expert_arena()]) {
            assert_eq!(owner.location, Location::coordinator(0));
            assert_eq!(
                owner.lifetime,
                Lifetime {
                    first: Phase::DraftLoad,
                    last: Phase::Growth
                }
            );
            assert_eq!(owner.id, layout.id());
            assert_eq!(owner.bytes, layout.bytes() as u64);
        }
        let execution = DraftExecution::plan(&view, &plan, &manifest, 2048, Decode::EXACT)?;
        let placement = execution.placement(&cfg, &view, 2048)?;
        assert_eq!(placement.layers, [cfg.layers]);
        assert_eq!(placement.arena_bytes, plan.expert_arena().bytes() as u64);
        assert!(execution.placement(&cfg, &view, 4096).is_err());
        assert_eq!(execution.workspace().policy, Policy::Exact.into());
        assert!(execution.workspace().requests.iter().all(|&n| n > 0));
        // The core fits alone, but the separately rounded expert owner does not.
        fixture.configure_memory(&library, 0, plan.arena().bytes() + (2 << 20))?;
        assert!(
            execution
                .mount(device, std::ptr::null_mut())
                .err()
                .context("joint MTP admission should fail")?
                .to_string()
                .contains("startup arenas")
        );
        fixture.configure_memory(&library, 0, 1 << 30)?;
        assert!(plan.arena().bytes() < fp8.arena().bytes());
        assert_eq!(plan.expert_arena(), fp8.expert_arena());
        let fc = plan
            .dense()
            .iter()
            .find(|p| p.stem == "mtp.fc_hidden")
            .unwrap();
        let scales = patterned_bytes(53, "F32", fc.s_row_part.byte_length as usize);
        fs::OpenOptions::new()
            .write(true)
            .open(dir.path().join(&fc.s_row_part.shard))?
            .write_all_at(&scales, fc.s_row_part.byte_offset)?;
        let draft = execution.mount(device, std::ptr::null_mut())?;
        assert_eq!(draft.weights.residency(cfg.hidden)?, "fq6");
        assert_eq!(draft.weights.feedback.format(), "fq6");
        assert_eq!(draft.weights.layer.split_projections().count(), 8);
        let MtpFeedback::Split([SplitWeights::Trellis(hidden), _]) = &draft.weights.feedback else {
            panic!()
        };
        assert_eq!(&read(&hidden.payload)?[fc.tiles_bytes..], scales);
        assert_eq!(draft.experts.layers(), &[cfg.layers]);
        assert_eq!(draft.experts.max_rows(), 2048);
        assert_eq!(draft.experts.device().id, device.id);
        drop(draft);

        // New encodes keep the residual feedback pair exact. The body still
        // needs trellis scratch even when no split feedback programs exist.
        linears.retain(|p| !p.record_name.starts_with("mtp.fc_"));
        let names = ["mtp.fc_hidden.weight", "mtp.fc_embedding.weight"];
        for name in names {
            exact.push((name, "BF16", vec![cfg.hidden, cfg.hidden], layer, "mtp", 0));
        }
        generate_sparse_checkpoint(
            dir.path(), 2, cfg.layers, None,
            &[("signs.2048", 2048, layer, 1), ("signs.512", 512, layer, 1),
              ("signs.4096", 4096, layer, 0)],
            &linears, &exact,
        );
        fs::write(dir.path().join("config.json"), serde_json::to_vec(&qwen4_moe_fitq2_config())?)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let mixed = MtpNative::plan(&view, MtpNativeFormat::Fq6, order, device.id)?;
        assert!(!mixed.split_feedback());
        assert_eq!(mixed.dense().len(), 8);
        assert!(mixed.arena().payload_bytes() > plan.arena().payload_bytes());
        crate::families::qwen4::fitq2_startup::tests::check_draft_admission(&view, &mixed)?;
        let mut sources = Vec::new();
        for (index, name) in names.into_iter().enumerate() {
            let t = mixed.checkpoint().tensors.iter().find(|t| t.meta.name == name).unwrap();
            let bytes = patterned_bytes(index as u64 + 41, "BF16", t.meta.byte_length as usize);
            fs::OpenOptions::new().write(true).open(dir.path().join(&t.shard))?
                .write_all_at(&bytes, t.meta.byte_offset)?;
            sources.push(bytes);
        }
        let w = mount(&mixed, device, std::ptr::null_mut())?;
        assert_eq!(w.residency(cfg.hidden)?, "fq6");
        assert_eq!(w.feedback.format(), "bf16");
        assert_eq!(w.split_projections().count(), 8);
        let MtpFeedback::Fused(pair) = &w.feedback else { panic!() };
        for (a, bytes) in pair.iter().zip(sources) {
            assert_eq!(read(a)?, bytes);
        }
        drop(w);

        // Three expert codes run the slot programs (#1053), whatever the target's experts use.
        for (index, linear) in linears.iter_mut().filter(|p| p.record_name.contains(".experts.")).enumerate() {
            linear.code = ["fq1p25", "fq1p75", "fq2"][index / 3 % 3].into();
        }
        generate_sparse_checkpoint(
            dir.path(), 2, cfg.layers, None,
            &[("signs.2048", 2048, layer, 1), ("signs.512", 512, layer, 1),
              ("signs.4096", 4096, layer, 0)],
            &linears, &exact,
        );
        fs::write(dir.path().join("config.json"), serde_json::to_vec(&qwen4_moe_fitq2_config())?)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let slots = MtpNative::plan(&view, MtpNativeFormat::Fq6, order, device.id)?;
        assert_eq!(slots.programs, Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::L, c6_decode: true }));
        assert_eq!(slots.routed.abi, Fitq2RoutedAbi::Slots);
        assert_eq!(slots.routed.tiers.len(), 3);
        let error = DraftExecution::plan(&view, &slots, &manifest, 2048, Decode::EXACT)
            .err().context("a pair bank has no slot package")?;
        assert!(format!("{error:#}").contains(&package_name(SlotClass::L.menu())), "{error:#}");
        let bank = tempfile::tempdir_in(fixture.directory())?;
        let manifest = install_fitq2_slot_program_bank(bank.path(), SlotClass::L, order)?;
        let execution = DraftExecution::plan(&view, &slots, &manifest, 2048, Decode::EXACT)?;
        assert!(execution.workspace().policy.c6_decode);
        crate::families::qwen4::fitq2_startup::tests::check_draft_admission(&view, &slots)?;
        let draft = execution.mount(device, std::ptr::null_mut())?;
        assert_eq!(draft.experts.layers(), &[cfg.layers]);
        assert_eq!(draft.experts.max_rows(), 2048);
        Ok(())
    }
}
