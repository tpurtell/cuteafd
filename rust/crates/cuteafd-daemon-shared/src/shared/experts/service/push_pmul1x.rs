//! Namespace-required Kimi Spark transaction. A rank publishes only after every rank commits.
use super::{NativeExpertServiceConfig, push};
use crate::shared::{experts::pmul1x::weights::{arena_tag, PmulWeights}, memory::push_pmul1x::RankPlan};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    NativeLibrary,
    pmul1x::{Role, RolePrograms},
};
use cuteafd_loader::{
    plan::exlr8::pmul1x::Pmul1xCatalog,
    push_load::{PushClient, is_push_shard},
};
use cuteafd_transport::worker_selection::push::Offer;
use std::{net::TcpStream, rc::Rc};

pub(super) fn load<'a>(
    library: &'a NativeLibrary,
    config: &NativeExpertServiceConfig,
    catalog: &Pmul1xCatalog,
    programs: &RolePrograms,
    layers: &[usize],
    resident: usize,
    admitted: &super::SparkAdmissionBudget,
    stream: &mut TcpStream,
) -> Result<Option<Vec<Rc<PmulWeights<'a>>>>> {
    ensure!(
        programs.role() == Role::Spark,
        "PMUL push requires the Spark program role"
    );
    programs
        .role()
        .require_device(library, library.cuda_get_device()?)?;
    let Some(((tables, layout, expected), credentials)) =
        push::plan_offer(&config.snapshot, stream, |root, host| {
            let plan = RankPlan::one(catalog, layers, config.world, config.rank, resident)?;
            let checked = plan.checked(&root, config.world, config.rank)?;
            ensure!(
                checked
                    .plan
                    .files
                    .iter()
                    .all(|p| is_push_shard(&root.join(p))),
                "PMUL push source outside SparkNest"
            );
            let expected = crate::shared::memory::weight_arena::ExpectedCoverage::from_plan(
                &checked,
                u32::try_from(config.rank)?,
            )?;
            ensure!(
                expected.heap_bytes()
                    == cuteafd_loader::push_load::builder::pmul_coverage_bytes(layers.len())?,
                "PMUL push receiver coverage differs from admission"
            );
            drop(checked);
            let offer = Offer {
                rank: config.rank,
                host: host.into(),
                arena_bytes: plan.layout.logical_bytes() as u64,
                placement: plan.placement(catalog.identity(), programs.seal())?,
            };
            let relocation = plan.relocation_bytes()?;
            let (tables, layout) = plan.into_receiver();
            let layout = layout.with_spark_carveout(resident)?;
            let runtime = super::spark_runtime_headroom(
                config,
                cuteafd_core::expert_geometry(),
                layout.backing_bytes(),
            )?;
            // Cleared source plans and the live coverage/tables are reflected in available memory.
            // consume drops its ring before descriptor relocation.
            let ring =
                cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES;
            let extra = runtime
                .checked_add(relocation.saturating_sub(ring))
                .context("PMUL relocation overflow")?;
            let peak = push::load_peak(layout.backing_bytes(), 0, 0, extra)?;
            push::admit(library, config.rank, admitted, layout.backing_bytes(), runtime, peak)?;
            Ok(((tables, layout, expected), offer))
        })?
    else {
        return Ok(None);
    };
    push::required_receive(push::receive_covered_arena(
        library,
        layout,
        expected,
        config.rank,
        &PushClient::default(),
        stream,
        credentials,
        arena_tag(programs.role()),
        |delivered| {
            let ready = Rc::new(crate::shared::memory::push_pmul1x::initialize(
                &tables, delivered,
            )?);
            tables
                .into_iter()
                .enumerate()
                .map(|(idx, t)| PmulWeights::from_push(ready.clone(), idx, t, programs))
                .collect::<Result<Vec<_>>>()
        },
    ))
}
