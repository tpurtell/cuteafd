//! ERNIE target's single BF16 latent Spark endpoint and shared owner facts.
use cuteafd_loader_placement::{placement::PreparedSparkLink, placement::SparkEndpointOwners, placement::SparkIntakeCandidates, placement::planner::Lifetime, placement::planner::Refusal};
use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings};
use cuteafd_core::spark_reply::SparkReplyFormat;

/// The target uses BF16 ingress at every row count (E2's native EXL3 input).
/// Admission must use the largest decode or unit capacity, not the span.
pub fn link(ranks: usize, capacity: u32, waves: usize) -> Result<PreparedSparkLink, Refusal> {
    link_with_formats(ranks, capacity, waves, cuteafd_core::spark_reply::requested())
}

fn link_with_formats(ranks: usize, capacity: u32, waves: usize, formats: cuteafd_core::spark_reply::SparkReplyFormats)
    -> Result<PreparedSparkLink, Refusal> {
    if formats.prefill.is_some() || formats.decode.is_some() {
        return Err(Refusal::InvalidFact("ERNIE native FP32 Spark replies require both reply selections to be omitted".into()));
    }
    let rings = cuteafd_loader_plan::plan::layout::spark_ring_geometry(1);
    PreparedSparkLink::endpoint("ernie55_flash.spark", 0,
        SparkEndpointOwners {
            ranks, geometry: ExpertGeometry::ERNIE55_FLASH,
            endpoint: SparkEndpoint { capacity, ingress: SparkIngress::Bf16,
                ring_depth: None, partial_reply_bytes: None },
            rings: SparkRings { max_frame_bytes: rings.max_frame_bytes, depth: rings.depth,
                slot_bytes: rings.slot_bytes, alignment: rings.alignment },
        },
        waves, true, true, SparkIntakeCandidates::Probed, SparkReplyFormat::Bf16, Lifetime::TARGET)
}

pub(super) fn admit_executions(decode: u32, unit: u64, waves: u64) -> anyhow::Result<cuteafd_core::SparkExecutions> {
    // A narrow multi-row EXL3 worker retains m80 alongside m1 and m16.
    let extents: Vec<_> = cuteafd_core::EXL3_CAPACITIES.into_iter()
        .filter(|&rows| rows == 1 || rows >= 80).collect();
    Ok(cuteafd_loader_plan::plan::spark_executions::admit_family("ernie55_flash", &extents, Some(decode), unit, waves)?)
}

/// Spark owner bytes come from the separate SM121 census, including every
/// retained capacity for the rank's ordinary or compact package.
pub(super) fn charge_worker(device: &mut cuteafd_core::memory_layout::DeviceLayout,
    executions: &cuteafd_core::SparkExecutions, ranks: usize) -> anyhow::Result<()> {
    use anyhow::Context;
    use cuteafd_loader_plan::plan::layout::spark_slots;
    let geometry = ExpertGeometry::ERNIE55_FLASH;
    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe("ernie55f:exl3-k45-mul1", geometry.intermediate as usize, ranks)?;
    let width = *recipe.stored_widths.get(device.index as usize).context("ERNIE Spark rank outside recipe")?;
    let compact = recipe.rule == cuteafd_core::tp_units::UnitRule::Rotated;
    spark_slots::charge_owners(device, executions, |extent| spark_slots::recorded_exl3_owner_bytes(
        spark_slots::exl3_census(), "ernie55_flash", geometry, width.try_into()?, ranks, compact, extent))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn billed_worker_owners_cover_every_rank_of_ordinary_and_compact_worlds() -> anyhow::Result<()> {
        use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
        use cuteafd_loader_plan::plan::layout::spark_slots;
        let executions = admit_executions(16, 4096, 2)?;
        for ranks in 1..=8 {
            for rank in 0..ranks {
                let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                    capacity_bytes: 120 << 30, worker_budget_bytes: 100 << 30, kv_tokens: 0, items: vec![] };
                charge_worker(&mut device, &executions, ranks)?;
                assert_eq!(device.items.len(), 2);
                assert!(device.items[0].bytes > u64::from(executions.capacity()) * 2048 * 2);
                // Independently summed from the SM121 census: each owner keeps
                // shared maxima, private capacity state and LUTs, then live BF16 input and routes.
                let arenas = match ranks {
                    1 => Some((23_371_436, 735_397_180)), // ordinary 2048
                    3 => Some((17_227_436, 420_824_380)), // compact 768
                    _ => None,
                };
                if let Some((decode, prefill)) = arenas {
                    let io = (16 + 4096) * (2048 * 2 + 10 * 8);
                    assert_eq!(device.items[0].bytes, decode + prefill + io);
                }
                // Only the qualified TP2 prefill owner merges FP32-reply waves: its
                // arena, staged BF16 rows and tables, plus row-address descriptors per unit.
                let waves = executions.owners().map(|extent| if ranks == 2 {
                    spark_slots::exl3_wave_bytes(ExpertGeometry::ERNIE55_FLASH, 1024, extent).unwrap()
                } else { (0, 0) }).collect::<Vec<_>>();
                assert_eq!(waves.iter().filter(|(device, _)| *device > 0).count(), usize::from(ranks == 2));
                let pinned: u64 = executions.owners().zip(&waves).map(|(extent, waves)|
                    (u64::from(extent.staging_rows) * 10 * 8 + waves.1) * u64::from(extent.buffered_units)).sum();
                assert_eq!(device.items[1].bytes, pinned);
                if ranks == 2 {
                    let mut singleton = device.clone();
                    spark_slots::charge_owners(&mut singleton, &executions, |extent| {
                        spark_slots::recorded_exl3_owner_bytes(spark_slots::exl3_census(),
                            "ernie55_flash", ExpertGeometry::ERNIE55_FLASH, 1024, 2, false,
                            cuteafd_core::OwnerExtent { buffered_units: 1, ..extent })
                    })?;
                    let prefill = executions.owners().last().unwrap();
                    let unshared = waves.iter().map(|w| w.0).sum::<u64>();
                    let actual_delta = device.items[0].bytes - singleton.items[0].bytes;
                    let tables = u64::from(prefill.segment_rows().unwrap()) * (16 + 10 * 8);
                    let extra_staged = u64::from(prefill.staged_rows().unwrap() - prefill.capacity) * (2048 * 2);
                    assert!(actual_delta > extra_staged + tables && actual_delta < unshared,
                        "TP2 merged waves share backing slab and staged plane with singleton (delta={actual_delta}, unshared={unshared})");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_explicit_formats_and_sizes_every_candidate_independently() {
        use cuteafd_core::spark_reply::{SparkReplyFormat::*, SparkReplyFormats};
        for format in [Bf16, Fp8, Nvfp4] {
            for (prefill, decode) in [(Some(format), None), (None, Some(format)), (Some(format), Some(format))] {
                assert!(link_with_formats(1, 1, 1, SparkReplyFormats { prefill, decode }).is_err());
            }
        }
        for ranks in 1..=8 {
            for rows in [1, 1023, 1024, 2048, 2752, 4096] {
                let link = link_with_formats(ranks, rows, 1, SparkReplyFormats::default()).unwrap();
                let spec = link.geometry();
                let geometry = spec.endpoints.geometry;
                assert_eq!(spec.intake.row_bytes, 8192);
                assert_eq!(spec.endpoints.endpoint.wire_bytes(geometry).unwrap().1, 96 + rows as usize * 8196);
                for candidate in link.candidates() {
                    assert!(candidate.owners.iter().any(|o| o.location == cuteafd_loader_placement::placement::planner::Location::PINNED));
                    link.check_owners(candidate.mode, candidate.pinned, &candidate.owners).unwrap();
                    let mut wrong = candidate.owners.clone();
                    wrong.iter_mut().find(|owner| owner.view.is_none() && owner.bytes > 0).unwrap().bytes -= 1;
                    assert!(link.check_owners(candidate.mode, candidate.pinned, &wrong).is_err());
                }
            }
        }
    }
    #[test]
    fn target_transport_uses_the_latent_not_the_residual() {
        let shape = link(2, 4096, 2).unwrap().geometry();
        assert_eq!(shape.endpoints.geometry, ExpertGeometry::ERNIE55_FLASH);
        assert_eq!(shape.endpoints.endpoint.ingress, SparkIngress::Bf16);
        assert_eq!(shape.intake.row_bytes, 8192);
        assert_eq!(shape.intake.rows, 4096);
        assert_eq!(shape.intake.waves, 2);
        for world in 1..=8 {
            let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe("ernie55f:exl3-k45-mul1", 2048, world).unwrap();
            assert!(recipe.stored_widths.iter().all(|w| w % 128 == 0));
        }
    }
}
