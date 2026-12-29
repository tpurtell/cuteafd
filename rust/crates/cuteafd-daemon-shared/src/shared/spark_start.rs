//! What a coordinator asks of its Sparks at start, and the link to them once they are admitted. The same for every family
//! whose cards send FP8 rows with routes and take compact BF16 sums back.
use super::{memory::device::Device, placement::spark_rings, spark_intake::SparkLink};
use anyhow::Result;
use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkExecutions, SparkIngress};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::placement::PreparedSparkLink;
use cuteafd_transport::{
    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission, ExpertV2Dtype, SparkSessionShape, TcpTransportConfig,
};
use std::{net::SocketAddr, sync::Arc};

/// The admission of one client per Spark with calls of up to `rows` rows, run by `executions`.
pub fn model(geometry: ExpertGeometry, rows: usize, executions: SparkExecutions) -> Result<ModelAdmission> {
    ModelAdmission::for_clients(geometry, SparkEndpoint { ring_depth: None, capacity: rows.try_into()?, ingress: SparkIngress::Fp8K32,
        partial_reply_bytes: None }, spark_rings(TcpTransportConfig::default().max_frame_bytes)?, 1, executions)
}

/// The link that the plan `prepared` on `device`, to `peers` whose experts are loaded, with its session open.
pub fn link<'a>(library: &'a Arc<NativeLibrary>, device: Device<'a>, peers: &[SocketAddr], prepared: PreparedSparkLink, rows: usize,
    hidden: usize, topk: usize) -> Result<SparkLink<'a>> {
    link_with_cache(library, device, peers, prepared, rows, hidden, topk, false, None)
}

/// Like [`link`], enabling `#1520` masked decode route staging and optional `#1520` Step 3
/// lock-free [`WaveRouteObserver`] attachment before session bootstrap.
#[allow(clippy::too_many_arguments)]
pub fn link_with_cache<'a>(
    library: &'a Arc<NativeLibrary>,
    device: Device<'a>,
    peers: &[SocketAddr],
    prepared: PreparedSparkLink,
    rows: usize,
    hidden: usize,
    topk: usize,
    masked_routes: bool,
    route_observer: Option<Arc<super::experts::cache::WaveRouteObserver>>,
) -> Result<SparkLink<'a>> {
    let mut link = device.run(|| SparkLink::prepared(library, SparkWorld::canonical(peers.len())?, peers, TcpTransportConfig::default(), prepared))?;
    link.enable_terminal_ownership(library.clone())?;
    if masked_routes {
        link.enable_masked_routes()?;
    }
    if let Some(observer) = route_observer {
        link.set_route_observer(observer)?;
    }
    let mut session = SparkSessionShape::new(rows.try_into()?, hidden.try_into()?, topk.try_into()?, ExpertV2Dtype::Fp8E4m3Ue8m0K32)?;
    session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    device.run(|| link.bootstrap(&session))?;
    Ok(link)
}
