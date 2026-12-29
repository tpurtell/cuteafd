//! Worker sessions and memory measured after any remote towers start,
//! before choosing how many expert layers to keep on the cards.
use super::{EngineArgs, Glm54Inputs, SparkPreweight};
use crate::shared::placement::preweight::{MediaOwner, PostMedia, PreweightRankWitness};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::placement::spark_vision_blas_bytes;
use cuteafd_loader_placement::placement::reserve;
use cuteafd_loader_plan::plan::{encoder::EncoderKind, MediaMode};

pub(super) struct Measured {
    pub sessions: Vec<u64>,
    pub witnesses: Vec<PreweightRankWitness>,
    pub expert_budgets: Vec<usize>,
}

impl Measured {
    pub(super) fn record(&self, planned: &super::Planned, data: &mut serde_json::Value) {
        data["bound_spark_sessions"] = serde_json::json!(self.sessions);
        data["spark_preweight"] = serde_json::json!(self.witnesses);
        data["serving_encoder"] = planned.inputs.vision.as_ref().and_then(|tower| tower.admitted(&planned.admitted.solved))
            .map(|encoder| serde_json::json!({
                "kind": encoder.kind, "spark_ranks": encoder.spark_ranks(), "weights": encoder.weights, "scratch": encoder.scratch,
            })).unwrap_or_default();
    }


    pub fn install(args: &EngineArgs, inputs: &mut Glm54Inputs, samples: &SparkPreweight, cap: Option<u64>) -> Result<Self> {
        // The launcher has already started these replicas. A fresh solve may
        // change onboarding, but cannot move a tower to another worker.
        let ranks = match (args.vision_peer_ranks.as_slice(), args.media.vision, args.media.vision_peers.len()) {
            ([], MediaMode::Spark(Some(rank)), 1) => vec![rank],
            (ranks, _, count) if ranks.len() == count => ranks.to_vec(),
            _ => anyhow::bail!("GLM-5.4 vision peers need their physical Spark ranks"),
        };
        if let MediaMode::Spark(Some(pinned)) = args.media.vision {
            ensure!(ranks.first() == Some(&pinned), "GLM-5.4 vision primary must match pinned Spark rank {pinned}");
        }
        let mut owners = Vec::new();
        if let Some(tower) = &mut inputs.vision {
            // The planner enumerates each replica set once. Probing can
            // change the order, including the lead when it was unpinned.
            // Keep the deployed primary and endpoint order for that set.
            tower.candidates.retain_mut(|home| {
                let candidate = home.spark_ranks();
                if candidate.len() != ranks.len() || !candidate.iter().all(|rank| ranks.contains(rank)) { return false; }
                if let Some((&rank, replicas)) = ranks.split_first() {
                    home.kind = EncoderKind::Spark { rank };
                    home.replicas = replicas.to_vec();
                }
                true
            });
            let home = tower.candidates.first().context("GLM-5.4 vision peers differ from the admitted topology")?;
            let dpt = cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(home.weights)
                .checked_add(cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(home.scratch))
                .context("GLM-5.4 vision driver page tables overflow")?;
            for rank in ranks {
                let native = home.admitted_bytes();
                let blas = spark_vision_blas_bytes(rank)?;
                let total = native.checked_add(blas).and_then(|sum| sum.checked_add(dpt))
                    .context("GLM-5.4 vision reservation overflow")?;
                let reconcile = move |sample: PostMedia| {
                    ensure!((native..=total).contains(&sample.media_reserved_bytes),
                        "spark{rank} vision reservation {} outside {native}..={total}", sample.media_reserved_bytes);
                    // Add back only what the joint solve will charge again.
                    Ok(sample.pre_media_free.min(sample.post_media_free.saturating_add(total)))
                };
                owners.push((rank, native, blas, dpt, total, reconcile));
            }
        } else {
            ensure!(ranks.is_empty(), "GLM-5.4 has remote vision peers without a tower");
        }
        let media = owners.iter().map(|(rank, native, blas, dpt, total, reconcile)| MediaOwner {
            rank: *rank, planned_vision_bytes: Some(*total), planned_native_ledger_bytes: Some(*native),
            planned_blas_bytes: Some(*blas), planned_vision_driver_page_tables_bytes: Some(*dpt), reconcile,
        }).collect::<Vec<_>>();
        let (budgets, witnesses) = samples.budgets_with_witness(inputs.sparks, &media, cap, reserve::spark())?;
        let mut expert_budgets = Vec::with_capacity(inputs.sparks);
        for (budget, witness) in budgets.into_iter().zip(&witnesses) {
            // The expert check gets only the remaining post-media bytes.
            let available = budget.available()?.checked_sub(witness.planned_vision_bytes.unwrap_or(0))
                .with_context(|| format!("{} cannot fit its vision owners", budget.id))?;
            expert_budgets.push(usize::try_from(available)?);
            let slot = &mut inputs.budgets[inputs.shape.gpus + witness.rank];
            ensure!(slot.id == budget.id && slot.locations == budget.locations, "GLM-5.4 Spark budget rank mismatch");
            *slot = budget;
        }
        Ok(Self { sessions: samples.sessions(), witnesses, expert_budgets })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::glm54::fixture_tests::Deployment;
    use crate::shared::memory_report::reconcile::expectation_from_provenance;
    use cuteafd_loader_placement::placement::planner::{Baseline, Phase};
    use cuteafd_transport::worker_selection::{PreweightMemorySample, PreweightSamplePhase};

    #[test]
    fn bf16_dflash_uses_the_lead_card_even_for_a_remote_drafter() -> Result<()> {
        use crate::families::glm54::fixture_tests::DRAFT;
        use cuteafd_loader_placement::placement::planner::Location;
        for gpus in [1, 2] {
            let mut deployment = Deployment::stock_fitq2(gpus, MediaMode::Off, &DRAFT, true)?;
            let workers = Measured::install(&deployment.args, &mut deployment.planned.inputs,
                &SparkPreweight::empty_for_zero_expert_ranks(), None)?;
            assert!(workers.witnesses.is_empty() && workers.sessions.is_empty() && workers.expert_budgets.is_empty());
            let facts = &deployment.planned.admitted.solved.facts;
            let handles = facts.allowances.iter().filter(|a| a.source.starts_with("cuBLAS handles:")
                && a.lifetime.contains(Phase::Ready, facts.phase_order)).collect::<Vec<_>>();
            assert_eq!(handles.len(), 1);
            assert_eq!(handles[0].location, Location::coordinator(0));
            assert!(handles[0].source.contains("shared/blas/vocabulary"));
        }
        Ok(())
    }

    #[test]
    fn bf16_dflash_and_local_vision_share_initialization_per_card() -> Result<()> {
        use crate::families::glm54::fixture_tests::DRAFT;
        use cuteafd_loader_placement::placement::planner::{serving, Location};
        for (gpus, vision, expected_mib) in [(1, "rtx:0", &[130u64][..]), (2, "rtx:1", &[66u64, 66][..])] {
            let options = [&DRAFT[..], &["--vision", vision]].concat();
            let deployment = Deployment::stock_fitq2(gpus, MediaMode::Auto, &options, true)?;
            let facts = &deployment.planned.admitted.solved.facts;
            for (gpu, &mib) in expected_mib.iter().enumerate() {
                let bytes: u64 = facts.allowances.iter().filter(|a| a.location == Location::coordinator(gpu as u8)
                    && a.lifetime.contains(Phase::Ready, facts.phase_order)
                    && (a.source.starts_with(serving::CUBLAS_HANDLE_OWNER) || a.source.starts_with(serving::BLAS_INITIALIZATION_OWNER)))
                    .map(|a| a.bytes).sum();
                assert_eq!(bytes, mib << 20, "TP{gpus} rtx{gpu}");
            }
        }
        Ok(())
    }

    const FREE: u64 = 115 << 30;

    fn samples(reservations: [u64; 2]) -> Result<SparkPreweight> {
        SparkPreweight::from_samples(reservations.into_iter().enumerate().map(|(rank, reserved)| {
            PreweightMemorySample {
                rank, world: 2, session_id: 37 + rank as u64, device_id: 0, device_name: "NVIDIA GB10".into(),
                arch: "sm_121".into(), sm_major: 12, sm_minor: 1, physical_bytes: 121 << 30,
                phase: if reserved > 0 { PreweightSamplePhase::PostMediaPreweight } else { PreweightSamplePhase::PreMediaPreweight },
                pre_media_free_bytes: (reserved > 0).then_some(FREE), free_bytes: FREE - reserved,
                media_reserved_bytes: reserved, source: format!("spark{rank} fixture"),
            }
        }).collect())
    }

    #[test]
    fn unpinned_replicas_follow_the_deployed_primary_and_endpoint_order() -> Result<()> {
        for mode in ["auto", "spark", "spark:0"] {
            let mut deployment = Deployment::stock_fitq2(1, MediaMode::Auto, &[
                "--vision", mode, "--peers", "127.0.0.1:19441,127.0.0.1:19442", "--vision-replicas", "2",
                "--vision-peers", "127.0.0.1:19443,127.0.0.1:19444", "--vision-peer-ranks", "1,0", "--rtx-expert-layers", "1",
            ], true)?;
            let args = &mut deployment.args;
            let planned = &mut deployment.planned;
            let tower = planned.inputs.vision.as_ref().unwrap().candidates.iter()
                .find(|home| home.spark_ranks() == [0, 1]).context("missing initial 0,1 replica set")?;
            let probe = samples([tower.admitted_bytes(); 2])?;
            let result = Measured::install(args, &mut planned.inputs, &probe, None);
            if mode == "spark:0" {
                assert!(result.err().context("accepted a different pinned primary")?.to_string().contains("pinned Spark rank 0"));
                continue;
            }
            result?;
            let measured = planned.inputs.admit(planned.admitted.solved.request.clone())?;
            let placed = planned.inputs.vision.as_ref().unwrap().admitted(&measured.solved).unwrap();
            assert_eq!(placed.spark_ranks(), [1, 0], "{mode}");
            args.vision_peer_ranks = vec![1, 1];
            assert!(Measured::install(args, &mut planned.inputs, &probe, None).is_err());
        }
        Ok(())
    }

    #[test]
    fn measured_workers_bind_the_solver_expert_check_and_qualification_to_one_tower() -> Result<()> {
        let mut deployment = Deployment::stock_fitq2(2, MediaMode::Auto, &[
            "--vision", "spark:1", "--peers", "127.0.0.1:19441,127.0.0.1:19442",
            "--vision-peers", "127.0.0.1:19443", "--vision-peer-ranks", "1", "--rtx-expert-layers", "1",
        ], true)?;
        let args = &mut deployment.args;
        let planned = &mut deployment.planned;
        let tower = planned.inputs.vision.as_ref().unwrap().admitted(&planned.admitted.solved).unwrap();
        let native = tower.admitted_bytes();
        let dpt = cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(tower.weights)
            + cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(tower.scratch);
        let total = native + spark_vision_blas_bytes(1)? + dpt;
        assert!(Measured::install(args, &mut planned.inputs.clone(), &samples([0, 0])?, None).is_err());
        for reserved in [native - 1, total + 1] {
            let err = Measured::install(args, &mut planned.inputs.clone(), &samples([0, reserved])?, None)
                .err().context("accepted an out-of-envelope vision reservation")?;
            assert!(err.to_string().contains("vision reservation"), "{err:#}");
        }
        let probe = samples([0, native])?;
        args.vision_peer_ranks = vec![0];
        assert!(Measured::install(args, &mut planned.inputs.clone(), &probe, None).is_err());
        args.vision_peer_ranks = vec![1];
        let workers = Measured::install(args, &mut planned.inputs, &probe, None)?;
        assert_eq!(workers.sessions, [37, 38]);
        assert_eq!(workers.witnesses[0].planned_vision_bytes, None);
        assert_eq!(workers.witnesses[0].planned_vision_driver_page_tables_bytes, None);
        assert_eq!(workers.witnesses[1].planned_vision_bytes, Some(total));
        assert_eq!(workers.witnesses[1].planned_vision_driver_page_tables_bytes, Some(dpt));
        assert_eq!(workers.expert_budgets[1] as u64, FREE - total - reserve::spark());
        let measured = planned.inputs.admit(planned.admitted.solved.request.clone())?;
        assert_eq!(measured.solved.decisions, planned.admitted.solved.decisions);
        assert_eq!(measured.solved.pool_tokens, planned.admitted.solved.pool_tokens);
        assert!(matches!(measured.solved.budgets[3].baseline, Baseline::Sampled { free: f, phase: Phase::Load, .. } if f == FREE));
        planned.admitted = measured;
        // #40164 pre-weight TP2 coordinator inventory.
        let inventory = super::super::RuntimeInventory { gpus: [
            (0, 101_973_491_712, 101_290_606_592), (1, 101_970_345_984, 101_279_072_256),
        ].into_iter().map(|(device, total_bytes, free_bytes)| cuteafd_core::RuntimeSample {
            device, total_bytes, free_bytes, context_bytes: total_bytes - free_bytes, module_bytes: 96_468_992,
            sms: 188, arch: "sm_120".into(), driver: "13.2".into(),
        }).collect() };
        let mut provenance = serde_json::json!({
            "family": super::super::ID, "devices": inventory.gpus, "spark_world": planned.launch.bank.sparks,
        });
        workers.record(planned, &mut provenance);
        let expectation = expectation_from_provenance(&provenance, true).context("GLM-5.4 qualification did not opt in")?;
        assert_eq!((expectation.rtx_ranks, expectation.spark_ranks), (2, 2));
        assert_eq!(expectation.expected_spark_sessions, Some(workers.sessions));
        assert_eq!(expectation.media_spark_ranks, [1].into_iter().collect());
        assert_eq!(provenance["serving_encoder"]["spark_ranks"], serde_json::json!([1]));
        Ok(())
    }
}
