//! Full physical ranges of real NemoChonk layers. Use the CPU device fixture to
//! replay a single mixed Spark + two-card plan from the SparkNest namespace.
use super::*;
use crate::shared::{
    experts::rtx::push::{CoordinatorExperts, CoordinatorPush},
    memory::push_fitq2::RtxSet,
};
use cuteafd_loader_placement::{
    V41Exl3Layer,
    formats::fitq2::{plan_routed_layer_staging, resident_accounting},
    push_load::builder::test_helpers::land,
};

#[test]
#[ignore = "dev-tier: FITQ_NEMOCHONK_SNAPSHOT on SparkNest and CPU lifetime fixture"]
fn real_nemochonk_ragged_one_spark_rtx_tp2_mount_push() -> Result<()> {
    compare_mixed_group("FITQ_NEMOCHONK_SNAPSHOT", true)
}

#[test]
#[ignore = "dev-tier: FITQ_NEMOCHONK_DENSE_SNAPSHOT on SparkNest and CPU lifetime fixture"]
fn real_nemochonk_dense_one_spark_rtx_tp2_mount_push() -> Result<()> {
    compare_mixed_group("FITQ_NEMOCHONK_DENSE_SNAPSHOT", false)
}

fn compare_mixed_group(snapshot_key: &str, ragged: bool) -> Result<()> {
    // The 3.4bpw revisions cover compact and filled layers. Dense 2.75bpw
    // uses the same Spark and RTX push paths with uniform programs.
    let package = PushedPackage::open(snapshot_key, "nemochonk", ExpertTileOrder::InputMajor)?;
    let view = &package.view;
    let snapshot = view.snapshot();
    let (_, host) = namespace(snapshot)?;
    let selected = [12, 42];
    let programs = RoutedPrograms { prefill: Policy::Int8, ..int8_decode() };
    let config = package.config(1, 0, &selected, programs)?;
    let entries = package.source.packages(&config)?;
    assert_eq!(cuteafd_core::ExpertPackage::of(&entries, selected[0])?.ragged, ragged);
    assert!(!cuteafd_core::ExpertPackage::of(&entries, selected[1])?.ragged);
    let (mut offers, assignments) = package.check_group(1, &selected, programs)?;
    let (staged, _) = package
        .source
        .plan_rank_staging(&config, package.tile_order)?;
    let mut ranks = vec![staged];
    let mut sets = Vec::new();
    for gpu in 0..2 {
        let staged = [16, 40]
            .into_iter()
            .map(|layer| {
                let p = plan_routed_layer_staging(
                    view,
                    &format!("layers.{layer}"),
                    2,
                    gpu,
                    false,
                    true,
                    package.tile_order,
                )?;
                fitq2::verify_fitq2_layer_identity(V41Exl3Layer::Backbone(layer), &p, Some(view))?;
                Ok((layer, p))
            })
            .collect::<Result<Vec<_>>>()?;
        let refs = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        let push = RoutedPush::new(&refs, (gpu + 1) as u32)?;
        sets.push(RtxSet::new(
            snapshot,
            refs.iter().map(|p| (*p).clone()).collect(),
            push.device_bytes(),
            push.tail_bytes(),
            push.pinned_bytes(),
        )?);
        offers.push(Offer {
            rank: gpu + 1,
            host: host.clone(),
            placement: Vec::new(),
            arena_bytes: (push.device_bytes() + push.tail_bytes()) as u64,
        });
        ranks.push(staged);
    }
    assert_eq!(offers[1].arena_bytes != offers[2].arena_bytes, ragged);
    let experts = CoordinatorExperts::Fitq2(sets.into_boxed_slice());
    let (_owner, _streams, coordinator) =
        CoordinatorPush::prepare_view(view, None, 2, Some(experts))?;
    let group = package.group(&selected, &assignments, programs);
    let checked = group.checked(&offers, Some(&coordinator))?;
    for (rank, (staged, image)) in ranks.iter().zip(land(&checked, &package.root)).enumerate() {
        let refs = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        assert_eq!(refs[0].is_ragged(), ragged);
        assert!(!refs[1].is_ragged());
        assert_eq!(refs[1].projections.iter().any(|p| p.has_trailing_zero_fill()), ragged);
        assert_eq!(resident_accounting(&[], &[], &refs)?.other_bytes, 0);
        let push = RoutedPush::new(&refs, rank as u32)?;
        let (bytes, tail) = (push.device_bytes(), push.tail_bytes());
        let layout = ArenaLayout::new([bytes], bytes)?
            .with_validation(tail, tail)?
            .with_weights(fitq2::rank_arena_layout(0, "fitq2", &refs)?)?;
        let coverage = ExpectedCoverage::from_plan(&checked, rank as u32)?;
        let residencies = staged
            .iter()
            .map(|(layer, p)| fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(*layer), p))
            .collect::<Result<Vec<_>>>()?;
        package.check_received(
            rank,
            Delivery {
                routed: push,
                layout,
                expected: coverage,
            },
            &checked,
            image,
            &refs,
            residencies,
        )?;
    }
    Ok(())
}
