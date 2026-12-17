use cuteafd_loader_plan::plan::deployment::*;
#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::plan::PlanReport;
    use crate::{plan::plan_spark_count, plan::testing};
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};

    fn fixture(gpus: usize, ranks: usize) -> (tempfile::TempDir, PlanReport) { fixture_with(gpus, ranks, false) }

    fn fixture_with(gpus: usize, ranks: usize, tp2_dspark_experts: bool) -> (tempfile::TempDir, PlanReport) {
        let dir = tempfile::tempdir().unwrap();
        testing::write_v41_snapshot(dir.path());
        let manifest = testing::write_v41_workspaces(dir.path());
        let report = plan_spark_count(dir.path(), &PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(ranks),
            vision: cuteafd_loader_plan::plan::MediaMode::Off, audio: cuteafd_loader_plan::plan::MediaMode::Off,
            layout: Some(LayoutOptions { spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes().into_iter().chain([cuteafd_loader_placement::serving_capacity::spark_memory::measured_bytes("ostrich").unwrap(); 2]).collect(), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                workspace_manifest: Some(manifest), pool_tokens: Some(0), tp2_dspark_experts,
                prefill_rows: 256, context_tokens: 262_144, ..Default::default() }),
            ..Default::default()
        }, ranks, Some(ranks)).unwrap();
        (dir, report)
    }

    /// #2094: nsys node-level graph tracing faults on a graph whose kernels run
    /// on a second GPU. The launcher keys on this declared fact, not a family name.
    #[test]
    fn deployment_declares_graphs_with_kernels_on_both_coordinator_gpus() {
        for (gpus, tp2, expected) in [(1, false, false), (2, false, false), (2, true, true)] {
            let (_dir, report) = fixture_with(gpus, 4, tp2);
            assert_eq!(report.cross_device_graph_kernels, expected, "gpus={gpus} tp2={tp2}: {}", cuteafd_loader_plan::plan::render(&report));
            let options = DeploymentOptions { rtx_gpus: gpus, speculator: "dspark".into(),
                peers: (0..4).map(|rank| format!("worker-{rank}:9200")).collect(),
                admission: AdmissionArgs { pool_tokens: Some(0), ..Default::default() }, ..Default::default() };
            let spec = DeploymentSpec::from_report(&report, &options).unwrap();
            assert_eq!(serde_json::to_value(&spec).unwrap()["cross_device_graph_kernels"], expected);
        }
    }

    #[test]
    fn all_onboarded_experts_keep_only_sparse_media_roles() {
        use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
        let (_dir, mut report) = fixture(2, 4);
        for layer in &mut report.solver_placement.as_mut().unwrap().layers {
            if layer.experts == cuteafd_loader_placement::placement::ExpertHome::Spark {
                layer.experts = cuteafd_loader_placement::placement::ExpertHome::RtxTp2;
            }
        }
        let options = DeploymentOptions { rtx_gpus: 2, peers: vec!["worker:9200".into(); 4], ..Default::default() };
        // While Spark Engram remains resolved, all-onboarded experts keep those 4 table-only Engram
        // Spark ranks active (`spark_expert_world == 0`, `role.engram == true`, empty expert `peers`).
        let engram_only = DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!((engram_only.spark_ranks, engram_only.spark_expert_world), (4, 0));
        assert_eq!(engram_only.spark_roles.len(), 4);
        assert!(engram_only.spark_roles.iter().all(|r| !r.experts && r.engram && r.layers.is_empty()));
        assert!(engram_only.peers.is_empty() && engram_only.roles.is_empty());

        // With local Engram (no Spark Engram), all-onboarded experts keep only sparse media roles.
        report.engram_placement = None;
        report.spark_remote_arena_plan = None;
        let local = DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!((local.spark_ranks, local.spark_expert_world), (0, 0));
        assert!(local.spark_roles.is_empty() && local.peers.is_empty() && local.roles.is_empty());
        report.encoder = Some(EncoderPlacement { kind: EncoderKind::Spark { rank: 2 },
            weights: 128, scratch: 256, replicas: vec![], reason: "tower only".into(), shortfall: 0 });
        report.audio_encoder = Some(EncoderPlacement { kind: EncoderKind::Spark { rank: 2 },
            weights: 64, scratch: 512, replicas: vec![], reason: "audio only".into(), shortfall: 0 });
        let media = DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!((media.spark_ranks, media.spark_expert_world), (1, 0));
        assert_eq!(media.spark_roles.len(), 1);
        assert_eq!(media.spark_roles[0].rank, 2);
        assert!(!media.spark_roles[0].experts && media.spark_roles[0].layers.is_empty());
        assert_eq!(media.spark_roles[0].encoder, report.encoder);
        assert_eq!(media.spark_roles[0].audio_encoder, report.audio_encoder);
        assert!(media.peers.is_empty() && media.roles.is_empty());
    }

    #[test]
    fn deployment_preserves_solver_and_marks_live_boundary_unresolved() {
        for (gpus, ranks) in [(1, 3), (2, 4)] {
            let (_dir, report) = fixture(gpus, ranks);
            assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
            let options = DeploymentOptions { rtx_gpus: gpus, speculator: "dspark".into(),
                peers: (0..ranks).map(|rank| format!("worker-{rank}:9200")).collect(),
                admission: AdmissionArgs { pool_tokens: Some(0), ..Default::default() },
                ..Default::default() };
            let deployment = DeploymentSpec::from_report(&report, &options).unwrap();
            assert_eq!(deployment.roles.len(), ranks);
            for device in deployment.memory_layout.devices.iter()
                .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark) {
                assert_eq!(device.worker_budget_bytes, cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes()[device.index as usize]);
                assert_eq!(device.capacity_bytes, device.worker_budget_bytes);
            }
            assert_eq!(deployment.topology, Topology { tp: ranks });
            assert_eq!(deployment.artifact_requirements.spark_tp_role.as_deref(),
                (ranks != 4).then(|| format!("tp{ranks}")).as_deref());
            assert_eq!(deployment.spark_admission, SparkAdmission::CoordinatorAuthoritative);
            assert!(deployment.estimated_placement.is_some());
            assert_eq!(serde_json::to_value(deployment.estimated_placement).unwrap(),
                serde_json::to_value(&report.solver_placement).unwrap());
            let value = serde_json::to_value(deployment).unwrap();
            assert_eq!(value["topology"], serde_json::json!({"tp": ranks}));
            assert_eq!(value["spark_admission"], "coordinator_authoritative");
            assert!(value.get("placement_handoff").is_none());
            assert!(value.get("placement_handshake").is_none());
            assert_eq!(value["admission"]["pool_tokens"], 0);
            assert_eq!(value["artifact_requirements"]["verify_live_identity"], true);
            assert!(value.get("native_library_sha256").is_none());
            assert!(value.get("resolved_config_fingerprint").is_none());
        }
    }

    #[test]
    fn deployment_preserves_independent_unit_wave_span_and_transport_geometry() {
        for (gpus, ranks) in [(1, 4), (2, 6)] {
            let (_dir, mut report) = fixture(gpus, ranks);
            for family in ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4", "kimi_k3", "step5"] {
                report.family = Some(family.into());
                for (unit, waves, span, transports) in [(2048, 2, 16384, 1), (4096, 2, 8192, 3), (4096, 1, 16384, 2)] {
                    report.prefill_unit_rows = Some(unit);
                    report.prefill_waves = Some(waves);
                    report.prefill_span_rows = Some(span);
                    report.prefill_transports = Some(transports);
                    let options = DeploymentOptions { rtx_gpus: gpus, ..Default::default() };
                    let deployment = DeploymentSpec::from_report(&report, &options).unwrap();
                    assert_eq!((deployment.prefill_unit_rows, deployment.prefill_waves, deployment.prefill_span_rows),
                        (unit, waves, span), "{family} {gpus}+{ranks}");
                    let value = serde_json::to_value(deployment).unwrap();
                    assert_eq!(value["report"]["prefill_transports"], transports);
                    for legacy in ["prefill_rows", "prefill_lanes", "prefill_slots"] {
                        assert!(value.get(legacy).is_none());
                        assert!(value["report"].get(legacy).is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn native_deployment_preserves_selection_and_live_worker_boundary() {
        use cuteafd_loader_plan::plan::exlr8_native_plan::NativePlan;
        use cuteafd_loader_placement::{plan::exlr8::NativeSelection, plan::exlr8::SparkRequirements};
        use cuteafd_loader_plan::{plan::RuntimeStatus, plan::Status};
        let (_dir, mut report) = fixture(2, 4);
        report.family = Some("glm5".into());
        report.experts.as_mut().unwrap().package = "glm:exlr8".into();
        report.runtime = Some(RuntimeStatus::Planned);
        report.native_serving_admitted = true;
        for component in &mut report.components {
            if component.status == Status::Ready { component.status = Status::Planned; }
        }
        report.exlr8_prefill_activations = Some(cuteafd_loader_placement::plan::exlr8::PrefillActivations::A8);
        let native = NativePlan { report, selection: NativeSelection {
            manifest: "up1".into(), set_id: "checkpoint-set".into() },
            sparks: SparkRequirements { resident_bytes_per_rank: vec![100; 4],
                k1_workspace: "checked_by_worker_live_admission" } };
        let mut options = DeploymentOptions { rtx_gpus: 2, speculator: "off".into(), ..Default::default() };
        for gpus in 0..=3 {
            options.rtx_gpus = gpus;
            if !(1..=2).contains(&gpus) {
                assert!(DeploymentSpec::from_exlr8(&native, &options).is_err());
                continue;
            }
            let deployment = DeploymentSpec::from_exlr8(&native, &options).unwrap();
            assert!(!deployment.executable && deployment.wip_launchable);
            let value = serde_json::to_value(deployment).unwrap();
            assert_eq!(value["version"], 1);
            assert_eq!(value["exlr8"]["manifest"], "up1");
            assert_eq!(value["exlr8"]["set_id"], "checkpoint-set");
            assert_eq!(value["report"]["exlr8_prefill_activations"], "a8");
            assert_eq!(value["spark_requirements"]["resident_bytes_per_rank"], serde_json::json!([100, 100, 100, 100]));
            assert_eq!(value["spark_requirements"]["k1_workspace"], "checked_by_worker_live_admission");
            assert_eq!(value["rtx_gpus"], gpus);
        }
        options.rtx_gpus = 1;
        options.speculator = "dflash2".into();
        assert!(DeploymentSpec::from_exlr8(&native, &options).is_ok());
        options.speculator = "auto".into();
        assert!(DeploymentSpec::from_exlr8(&native, &options).is_err());
    }

    #[test]
    fn native_flash_deployment_admits_only_declared_coordinator_worlds() {
        use cuteafd_loader_plan::plan::exlr8_native_plan::NativePlan;
        use cuteafd_loader_placement::{plan::exlr8::NativeSelection, plan::exlr8::SparkRequirements};
        for gpus in [1, 2] {
            let (_dir, mut report) = fixture(gpus, 4);
            report.family = Some("glm5_flash".into());
            report.experts.as_mut().unwrap().package = "glmf:exlr8".into();
            let execution = cuteafd_loader_plan::plan::family::Exlr8Execution { dense_worlds: &[1, 2], onboard_worlds: &[1, 2] }.check(gpus, true);
            let admitted = execution.is_ok();
            report.runtime = Some(if admitted { cuteafd_loader_plan::plan::RuntimeStatus::Serving }
                else { cuteafd_loader_plan::plan::RuntimeStatus::Planned });
            report.native_serving_admitted = admitted;
            report.placement_supported = admitted;
            if let Err(error) = execution { report.hints.push(error.hint()); }
            let mut native = NativePlan { report,
                selection: NativeSelection { manifest: "k4".into(), set_id: "flash-set".into() },
                sparks: SparkRequirements { resident_bytes_per_rank: vec![100; 4],
                    k1_workspace: "checked_by_worker_live_admission" } };
            let options = DeploymentOptions { rtx_gpus: gpus, speculator: "off".into(), ..Default::default() };
            let deployment = DeploymentSpec::from_exlr8(&native, &options).unwrap();
            assert!(deployment.wip_launchable);
            assert_eq!(deployment.exlr8.unwrap().manifest, "k4");
            assert_eq!(deployment.memory_layout, native.report.memory_layout.as_ref().unwrap());
            native.report.experts.as_mut().unwrap().package = "glm:exlr8".into();
            assert!(DeploymentSpec::from_exlr8(&native, &options).is_err());
        }
    }

    #[test]
    fn pmul_module_and_push_admission_require_an_otherwise_accepted_candidate() -> anyhow::Result<()> {
        use cuteafd_loader_plan::{plan::render, plan::StartupAdmission};
        let (_dir, accepted) = fixture(1, 3);
        assert!(accepted.executable() && accepted.solver_placement.is_some());
        let ordinary = serde_json::to_value(&accepted)?;
        assert!(ordinary.get("startup_admission").is_none() && ordinary.get("pmul_artifact_bytes").is_none());
        let mut direct = accepted.clone();
        let roles = cuteafd_loader_placement::family_options::DeploymentRoles {
            // The package seals reported by the measured four-worker K8 deployment.
            coordinator_seal: "a1790990dd99357b254531edaab66006e403dfd46a00fab32cc2a9047d664496".into(),
            spark_seal: "cd9f2ee89a987b08fc8d02c31aa0837454c94c3d920041d0355506d23e78494e".into(),
            spark_manifest_sha256: "b8090b63f476acfbebac45d53bb3e934039a410849e65d1ad6d51aa7695a0bce".into(),
        };
        direct.finish_pmul_candidate(|| Ok(false))?;
        assert!(!direct.executable() && !direct.wip_launchable());
        direct.pmul_roles = Some(roles.clone());
        assert!(!direct.fits && direct.executable() && direct.wip_launchable());
        assert_eq!(direct.startup_admission, Some(StartupAdmission::PmulRoleModules));
        assert_eq!(serde_json::to_value(&direct)?["startup_admission"], "pmul_role_modules");
        assert!(render(&direct).contains("startup requires physical role module admission"));
        let deployment_options = DeploymentOptions { rtx_gpus: 1, speculator: "off".into(), ..Default::default() };
        assert!(DeploymentSpec::from_report(&direct, &deployment_options).unwrap_err().to_string()
            .contains("incomplete Kimi PMUL role"));

        let mut push = accepted.clone();
        push.pmul_roles = Some(roles);
        push.finish_pmul_candidate(|| Ok(true))?;
        assert!(!push.fits && push.executable() && push.wip_launchable());
        assert_eq!(push.startup_admission, Some(StartupAdmission::PmulRoleModulesAndCoordinatorPushHost));
        let json = serde_json::to_value(&push)?;
        assert_eq!(json["fits"], false);
        assert_eq!(json["startup_admission"], "pmul_role_modules_and_coordinator_push_host");
        assert!(render(&push).contains("startup requires physical role module and coordinator push host admission"));

        let mut refused = accepted.clone();
        refused.fits = false;
        let mut missing = accepted;
        missing.missing_shards.push("missing expert header".into());
        for mut candidate in [refused, missing] {
            candidate.finish_pmul_candidate(|| panic!("a prior refusal cannot enter the startup gate"))?;
            assert!(candidate.startup_admission.is_none() && !candidate.wip_launchable());
        }
        push.refuse_placement("native role unavailable".into(), "Install the source-matched role.");
        assert!(push.startup_admission.is_none() && !push.executable());
        let mut unsolved = direct;
        unsolved.solver_placement = None;
        unsolved.finish_pmul_candidate(|| panic!("an inventory cannot enter the startup gate"))?;
        assert!(!unsolved.fits && !unsolved.placement_supported && !unsolved.executable());
        Ok(())
    }

    #[test]
    fn wip_readiness_preserves_release_and_hard_admission_guards() {
        use cuteafd_loader_plan::{plan::ComponentPlan, plan::Rejection, plan::RoleReadiness, plan::RuntimeStatus, plan::Status, plan::spec::Component};
        let (_dir, mut report) = fixture(1, 3);
        assert!(report.executable() && report.wip_launchable());
        report.runtime = Some(RuntimeStatus::Planned);
        for component in &mut report.components {
            if component.status == Status::Ready { component.status = Status::Planned; }
        }
        assert!(!report.executable() && !report.wip_launchable());
        report.native_serving_admitted = true;
        assert!(!report.executable() && report.wip_launchable());
        let planned = report.clone();
        let index = report.components.iter().position(|c| c.status == Status::Planned).unwrap();
        report.components[index].rejected = 1;
        assert!(!report.wip_launchable());
        report = planned.clone();
        report.components[index].status = Status::MissingKernel;
        assert!(!report.wip_launchable());
        for change in 0..8 {
            report = planned.clone();
            match change {
                0 => report.family = None,
                1 => report.config_error = Some("invalid".into()),
                2 => report.missing_shards.push("missing".into()),
                3 => report.unclassified.push("unknown".into()),
                4 => report.role_readiness.push(RoleReadiness { role: "target".into(), required_shards: vec![],
                    unavailable: vec![Rejection { tensor: "missing".into(), reason: "unavailable".into() }] }),
                5 => report.fits = false,
                6 => report.placement_supported = false,
                _ => report.runtime = Some(RuntimeStatus::Serving),
            }
            assert!(!report.wip_launchable(), "hard guard {change}");
        }
        for status in [Status::Unused, Status::Disabled] {
            report = planned.clone();
            report.components[index].status = status;
            report.components[index].rejected = 1;
            assert!(report.wip_launchable());
        }
        report = planned;
        report.components.clear();
        assert!(!report.executable() && report.wip_launchable());
        report.components.push(ComponentPlan { component: Component::Vision, owner: cuteafd_loader_plan::plan::Owner::Rtx,
            tensors: 0, bytes: 0, formats: Default::default(), status: Status::Disabled, rejected: 0, rejections: vec![] });
        assert!(!report.executable() && report.wip_launchable());
        let value = serde_json::to_value(&report).unwrap();
        assert!(value.get("native_serving_admitted").is_none());
    }

    #[test]
    fn generic_deployment_retains_family_ranges_and_runtime_proof_limits() {
        let (_dir, mut report) = fixture(1, 4);
        for family in ["deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4"] {
            report.family = Some(family.into());
            report.launch = Some(super::super::launch::LaunchDescription {
                family, model_type: family.into(), first_expert_layer: 3,
                last_expert_layer: Some(45),
            });
            let options = DeploymentOptions { rtx_gpus: 1,
                speculator: "off".into(),
                admission: AdmissionArgs { kv_pool_size: Some("1.50GiB".into()), pool_tokens: Some(0),
                    memory_policy: cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(1 << 30), ..Default::default() } },
                ..Default::default() };
            let deployment = DeploymentSpec::from_report(&report, &options).unwrap();
            assert_eq!(deployment.launch.unwrap(), report.launch.as_ref().unwrap());
            assert_eq!(deployment.spark_admission, SparkAdmission::CoordinatorAuthoritative);
            assert!(deployment.artifact_requirements.verify_live_identity);
            assert!(!deployment.artifact_requirements.verify_resolved_config_fingerprint);
            assert!(deployment.artifact_requirements.spark_tp_manifest.is_none());
            assert!(deployment.estimated_placement.is_some());
            assert_eq!(deployment.admission.kv_pool_size.as_deref(), Some("1.50GiB"));
            assert_eq!(deployment.admission.memory_policy.gpu_reserve, Some(1 << 30));
        }
    }

    #[test]
    fn canonical_deployment_retains_only_exported_package_worlds() {
        let (_dir, mut report) = fixture(1, 4);
        let options = DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        for (family, package, intermediate, ranks) in [
            ("deepseek_v41", "v41:mxfp4", 2304, 4),
            ("deepseek_v41", "v41:nvfp4", 2304, 4),
            ("qwen4", "qwen4:exl3-k45", 640, 1),
            ("qwen4", "qwen4:exl3-k45", 640, 3),
            ("glm5_flash", "glmf:nvfp4", 2048, 5),
            ("glm5", "glm:nvfp4", 2048, 3),
        ] {
            report.family = Some(family.into());
            report.experts.as_mut().unwrap().package = package.into();
            report.spec.as_mut().unwrap().moe.as_mut().unwrap().intermediate = intermediate;
            report.spark_ranks = ranks;
            let deployment = DeploymentSpec::from_report(&report, &options).unwrap();
            assert_eq!(deployment.roles.len(), ranks);
            assert_eq!(deployment.topology.tp, ranks);
            for unqualified in [7, 8] {
                report.spark_ranks = unqualified;
                let result = DeploymentSpec::from_report(&report, &options);
                if package == "v41:mxfp4" {
                    assert!(result.is_ok());
                } else {
                    assert!(result.is_err());
                    if package.ends_with(":nvfp4") {
                        assert!(format!("{:#}", result.unwrap_err()).contains("missing Spark package recipe"));
                    }
                }
            }
        }
        for package in ["qwen4:nvfp4", "qwen4:fp8", "qwen4:exl3-k45"] {
            report.family = Some("qwen4".into());
            report.experts.as_mut().unwrap().package = package.into();
            report.spec.as_mut().unwrap().moe.as_mut().unwrap().intermediate = 640;
            report.spark_ranks = 5;
            let result = DeploymentSpec::from_report(&report, &options);
            if package == "qwen4:fp8" {
                assert!(result.is_ok());
            } else {
                assert!(result.is_err());
            }
        }
        report.family = Some("deepseek_v41".into());
        report.experts.as_mut().unwrap().package = "v41:exl3-k23".into();
        report.spark_ranks = 6;
        assert!(DeploymentSpec::from_report(&report, &options).is_err());
    }

    /// V4.1 plans and deploys on the canonical wire at every world its MXFP4
    /// package range names (2..=8, 7 and 8 CPU-gated only) from its planner
    /// minimum up, and refuses below it. The full checkpoint's routed experts
    /// now fit two measured-capacity Sparks. TP4 keeps the
    /// legacy shard; every other world names its native Spark TP role.
    #[test]
    fn v41_plans_and_deploys_every_registry_world_on_the_canonical_wire() {
        let worlds = cuteafd_core::tp_units::spark_package_worlds("v41", "mxfp4");
        assert_eq!(worlds, [2, 3, 4, 5, 6, 7, 8]);
        let (_dir, below) = fixture(2, 2);
        assert!(below.executable(), "{}", cuteafd_loader_plan::plan::render(&below));
        let devices = below.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark).collect::<Vec<_>>();
        assert_eq!(devices.len(), 2);
        for device in devices {
            assert_eq!(device.capacity_bytes, cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes()[device.index as usize]);
            assert!(device.used_bytes() <= device.capacity_bytes, "{} full ledger exceeds capacity", device.name());
        }
        for ranks in 3..=cuteafd_core::MAX_SPARK_WORLD {
            let (_dir, report) = fixture(2, ranks);
            assert!(report.executable(), "TP{ranks}: {}", cuteafd_loader_plan::plan::render(&report));
            assert_eq!(report.spark_expert_world(), ranks, "TP{ranks}");
            let options = DeploymentOptions { rtx_gpus: 2, speculator: "off".into(),
                peers: (0..ranks).map(|rank| format!("worker-{rank}:9200")).collect(),
                ..Default::default() };
            let deployment = DeploymentSpec::from_report(&report, &options).unwrap();
            assert!(deployment.executable, "TP{ranks}");
            assert_eq!(deployment.topology, Topology { tp: ranks });
            assert_eq!(deployment.roles.iter().map(|role| role.rank).collect::<Vec<_>>(),
                (0..ranks).collect::<Vec<_>>());
            assert_eq!(deployment.artifact_requirements.spark_tp_role.as_deref(),
                (ranks != 4).then(|| format!("tp{ranks}")).as_deref(), "TP{ranks}");
            // Native V4.1 slices are attested by the TP role manifest, not a
            // generic package root, so the package preflight names none.
            assert!(deployment.artifact_requirements.spark_packages.is_empty(), "TP{ranks}");
            assert_eq!(serde_json::to_value(&deployment).unwrap()["artifact_requirements"]["spark_tp_role"],
                serde_json::json!((ranks != 4).then(|| format!("tp{ranks}"))), "TP{ranks}");
        }
        let (_dir, mut report) = fixture(1, 4);
        report.spark_ranks = 1;
        let options = DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        let error = DeploymentSpec::from_report(&report, &options).unwrap_err().to_string();
        assert!(error.contains("TP1"), "{error}");
    }

    #[test]
    fn ml4_deployment_names_every_compact_or_balanced_rank_package() {
        let (_dir, mut report) = fixture(1, 4);
        report.family = Some("mistral_large4".into());
        report.experts.as_mut().unwrap().package = "ml4:exl3-k45".into();
        report.spec.as_mut().unwrap().moe.as_mut().unwrap().intermediate = 6144;
        let options = DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        for ranks in [5, 6] {
            report.spark_ranks = ranks;
            let spec = DeploymentSpec::from_report(&report, &options).unwrap();
            let compact = if ranks == 5 { "-compact" } else { "" };
            assert_eq!(spec.artifact_requirements.spark_packages["exl3/exl3-ml4-k45"],
                (0..ranks).map(|rank| format!("tp{ranks}{compact}-rank{rank}/m1")).collect::<Vec<_>>());
        }
    }

    #[test]
    fn decorated_packages_keep_canonical_artifact_roots() {
        let (_dir, mut report) = fixture(1, 4);
        report.family = Some("mimo_v2".into());
        report.spark_ranks = 6;
        report.experts.as_mut().unwrap().package = "mimop:fp8 (MXFP4)".into();
        report.spec.as_mut().unwrap().moe.as_mut().unwrap().intermediate = 2048;
        let options = DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        let spec = DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!(spec.artifact_requirements.spark_packages.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["fp8/fp8-mimop"]);
    }

    #[test]
    fn deployment_refuses_an_unpackaged_world() {
        let (_dir, mut report) = fixture(1, 4);
        report.spark_ranks = 1;
        let options = DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        let error = DeploymentSpec::from_report(&report, &options).unwrap_err().to_string();
        assert!(error.contains("missing Spark package recipe"), "{error}");
        assert!(error.contains("TP1"), "{error}");
    }

    #[test]
    fn deployment_validates_roles_endpoints_and_admission() {
        let (_dir, mut report) = fixture(1, 4);
        let mut options = DeploymentOptions { rtx_gpus: 1,
            peers: (0..4).map(|rank| format!("worker-{rank}:9200")).collect(),
            ..Default::default() };
        let deployment = DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!(deployment.roles.iter().map(|r| r.rank).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(deployment.spark_admission, SparkAdmission::CoordinatorAuthoritative);
        assert!(deployment.artifact_requirements.spark_tp_role.is_none());
        options.peers.pop();
        assert!(DeploymentSpec::from_report(&report, &options).is_err());
        options.peers.clear();
        options.peers.push("worker:0".into());
        assert!(DeploymentSpec::from_report(&report, &options).is_err());
        options.peers.clear();
        report.experts.as_mut().unwrap().package = "dsv4p:exl3-k23 (expertd-native)".into();
        report.family = Some("deepseek_v4".into());
        report.spec.as_mut().unwrap().moe.as_mut().unwrap().intermediate = 3072;
        let pro = DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!(pro.topology.tp, 4);
        // The shipped k23 tier-pair package a WIP or release image carries.
        assert_eq!(pro.artifact_requirements.spark_packages.keys().collect::<Vec<_>>(), ["exl3/exl3-dsv4p-k23"]);
        report.memory_layout = None;
        assert!(DeploymentSpec::from_report(&report, &options).is_err());
    }
}
