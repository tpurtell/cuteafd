//! Target-only worker admission over the existing SparkLink, EXL3 package
//! selection and shared execution-owner ladder. No separate worker protocol.
use anyhow::{ensure, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::{OfficialV41Catalog, placement::{PreparedSparkLink, SparkWorkingSet},
    plan::{checkpoint::CheckpointView, spark_executions::admit_family}};
use cuteafd_transport::{TcpTransportConfig, ExpertV2Dtype, SparkSessionShape,
    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission};
use crate::shared::{placement::SparkAdmission, spark_intake::SparkLink};
use std::{net::SocketAddr, sync::Arc};

/// Resolve the owner ladder against installed export capacities supplied by
/// the package inventory. This does not establish network connections.
pub(crate) fn admit(view: &CheckpointView, catalog: &OfficialV41Catalog,
    working: &SparkWorkingSet, exports: &[u32], decode_rows: u32, unit_rows: u64,
    waves: u64) -> Result<(SparkAdmission, PreparedSparkLink)> {
    let geometry = ExpertGeometry::ERNIE55_FLASH;
    ensure!(catalog.routed_experts().geometry()? == geometry, "ERNIE expert catalog geometry");
    let executions = admit_family("ernie55_flash", exports, Some(decode_rows), unit_rows, waves)?;
    let capacity = executions.capacity();
    let link = cuteafd_loader::families::ernie55_flash::spark::link(
        working.spark_ranks, capacity, usize::try_from(waves)?)?;
    let endpoints = link.geometry().endpoints;
    let model = ModelAdmission::for_clients(geometry, endpoints.endpoint, endpoints.rings, 1, executions)?;
    let admission = SparkAdmission::plan_view(view, geometry, Some(catalog), working,
        working.spark_ranks, model, None)?;
    Ok((admission, link))
}

/// Open and bootstrap a link after worker selection and device admission.
pub(crate) fn open<'a>(library: &'a Arc<NativeLibrary>, peers: &[SocketAddr],
    geometry: PreparedSparkLink) -> Result<SparkLink<'a>> {
    let capacity = geometry.geometry().endpoints.endpoint.capacity;
    let mut link = SparkLink::prepared(library, SparkWorld::canonical(peers.len())?,
        peers, TcpTransportConfig::default(), geometry)?;
    link.enable_terminal_ownership(Arc::clone(library))?;
    let mut shape = SparkSessionShape::new(capacity, 2048, 10, ExpertV2Dtype::Bf16)?;
    shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    link.bootstrap(&shape)?;
    Ok(link)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::exl3::{execution::Exl3InputFormat, worker::Exl3Worker};

    #[test]
    fn ordinary_target_worker_admits_bf16_latent_without_wire_requantization() -> Result<()> {
        let exports = [1, 16, 80, 256, 1024, 2048, 2752, 4096];
        let executions = admit_family("ernie55_flash", &exports, Some(64), 4096, 2)?;
        let link = cuteafd_loader::families::ernie55_flash::spark::link(2, 4096, 2)?;
        let endpoint = link.geometry().endpoints;
        let model = ModelAdmission::for_clients(ExpertGeometry::ERNIE55_FLASH, endpoint.endpoint,
            endpoint.rings, 1, executions)?;
        assert!(Exl3Worker::input_format(Some(&model))? == Exl3InputFormat::Bf16);
        let mut previous = model;
        previous.endpoints[0].ingress = cuteafd_core::SparkIngress::Fp8K32;
        assert!(Exl3Worker::input_format(Some(&previous))? == Exl3InputFormat::Fp8K32);
        Ok(())
    }
}
