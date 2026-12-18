//! Ordinary Spark exchange in latent space. Shared staging, transport,
//! intake and ordered FP32 plane reduction are reused without a device proxy.
use super::device::LocalLane;
use crate::shared::{
    experts::staging::RouteStaging,
    memory::device::Stream,
    spark_intake::SparkLink,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::KimiExpertInput;
use cuteafd_loader_placement::{placement::Demand, placement::Placement};
use cuteafd_transport::{expert::SparkWorld, ExpertProtocolV2Request,
    ExpertV2Dtype, ExpertV2SourceKind, TcpTransportConfig};
use std::{net::SocketAddr, rc::Rc, sync::Arc};

const LATENT: usize = 3584;
const TOPK: usize = 16;
const KIMI_LATENT: crate::shared::latent_moe::LatentMoeGeometry = crate::shared::latent_moe::LatentMoeGeometry {
    hidden: 7168,
    latent: LATENT,
    experts: 896,
    topk: TOPK,
    norm: crate::shared::latent_moe::LatentNormMode::FusedInUp,
    ingress: cuteafd_core::SparkIngress::Fp8K32,
};

/// The admitted intake: `waves` return slots of `unit` rows per rank.
pub fn admitted_demand(waves: usize, unit: usize, lane: usize, ranks: usize,
    format: cuteafd_core::SparkReplyFormat) -> Result<Demand> {
    admitted_demand_on(waves, unit, lane, ranks, 1, format)
}

pub fn admitted_demand_on(waves: usize, unit: usize, lane: usize, ranks: usize,
    owner: usize, format: cuteafd_core::SparkReplyFormat) -> Result<Demand> {
    ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&ranks) && owner < 2,
        "Kimi Spark intake requires 1..8 ranks and an actual owner");
    let shape = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: unit as u64, waves: waves as u64 }.validate()?;
    cuteafd_loader_kimi_k3::families::kimi_k3::allocation::spark_demand_on(shape, lane, ranks, owner as u8, format)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket { layer: usize, first: usize, rows: usize, sequence: u64 }

/// A sent wave and the latent output rows its reduce writes.
struct Outstanding { ticket: Ticket, wave: crate::shared::spark_waves::WaveTicket, output: cuteafd_ffi::CuteafdDeviceBuffer }

/// Engine-retained wave owner; tickets never own the transport or copy sources.
/// The main engine thread owns the transport. Drop completes copies before
/// releasing pinned storage; terminal QP ownership retains unproved sources.
pub struct RoutedLane<'a> {
    stream: Rc<Stream<'a>>,
    link: Option<SparkLink<'a>>,
    library_owner: Arc<cuteafd_ffi::NativeLibrary>,
    terminal: bool,
    aborted: bool,
    capacity: usize,
    /// Most outstanding waves; each holds one intake return slot of `unit` rows.
    waves: usize,
    unit: usize,
    decode_handoff: usize,
    sequence: std::cell::Cell<u64>,
    /// Dispatched waves in dispatch order, received oldest first.
    outstanding: std::collections::VecDeque<Outstanding>,
}

impl Drop for RoutedLane<'_> {
    fn drop(&mut self) {
        self.stream.drain_or_abort("Kimi routed lane copies and consumers");
        let link = self.link.take();
        crate::shared::decode_graph::fatal_drain(
            self.stream.device.run(|| { drop(link); Ok(()) }), "Kimi routed lane device-scoped release");
    }
}

impl<'a> RoutedLane<'a> {
    pub(super) fn skipped_golden(library: &'a Arc<cuteafd_ffi::NativeLibrary>,
        local: &LocalLane<'a>, waves: usize, unit: usize) -> Result<Self> {
        ensure!(std::ptr::eq(library.as_ref(), local.stream().device.library) && waves > 0 && unit > 0,
            "Kimi skipped-routed lane binding differs");
        Ok(Self { stream: local.stream().clone(), link: None, library_owner: Arc::clone(library),
            terminal: false, aborted: false, capacity: unit, waves, unit, decode_handoff: unit, sequence: std::cell::Cell::new(0),
            outstanding: std::collections::VecDeque::new() })
    }

    pub(super) fn connect(library_owner: &'a Arc<cuteafd_ffi::NativeLibrary>,
        local: &LocalLane<'a>, placement: &Placement, world: SparkWorld,
        peers: Vec<SocketAddr>, config: TcpTransportConfig, waves: usize, unit: usize, decode_handoff: usize,
        admitted: cuteafd_loader_placement::placement::PreparedSparkLink) -> Result<Self> {
        ensure!(std::ptr::eq(library_owner.as_ref(), local.stream().device.library),
            "Kimi Spark library owner differs from admitted device");
        ensure!(cuteafd_core::expert_geometry() == ExpertGeometry::KIMI_K3,
            "Kimi Spark helpers require the process latent expert geometry before native loading");
        let ranks = peers.len();
        ensure!((1..=8).contains(&ranks), "Kimi routed exchange requires 1..8 real Spark ranks");
        let owner = placement.items.len().checked_sub(1).context("Kimi Spark intake has no physical owner")?;
        let charge = admitted_demand_on(waves, unit, local.lane_index(), ranks, owner,
            cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false))?;
        let charges = placement.items[owner].iter().filter(|item| item.group == charge.group).collect::<Vec<_>>();
        ensure!(charges.len() == 1 && charges[0].category == charge.category
            && charges[0].basis == charge.basis && charges[0].bytes == charge.bytes,
            "Kimi Spark intake differs from accepted admission");
        let stream = local.stream().clone();
        // Each wave is one unit's rows: every exchange slot stages a unit.
        let library = library_owner.as_ref();
        let mut link = stream.device.run(|| {
            library.v41_compact_reducer()?.require_plane_reduction(ranks as u32)?;
            // `waves` return slots of `unit` rows per rank.
            let mut link = SparkLink::prepared(library, world, &peers, config, admitted)?;
            link.enable_terminal_ownership(Arc::clone(library_owner))?;
            Ok(link)
        })?;
        ensure!((1..=128).contains(&decode_handoff), "Kimi Spark decode handoff outside 1..=128");
        ensure!(link.world_size() == ranks, "Kimi Spark transport world differs from admission");
        if placement.layers.iter().any(|assignment|
            assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark) {
            stream.device.run(|| link.bootstrap(&bootstrap_shape(unit)?))?;
            ensure!(link.installed_grouping()?.len() == ranks,
                "Kimi bootstrap requires installed grouping from all admitted ranks");
        }
        Ok(Self { stream, link: Some(link), library_owner: Arc::clone(library_owner),
            terminal: false, aborted: false, capacity: unit, waves, unit, decode_handoff, sequence: std::cell::Cell::new(0),
            outstanding: std::collections::VecDeque::new() })
    }

    pub fn world_size(&self) -> Result<usize> {
        Ok(self.link.as_ref().context("Kimi Spark link retired")?.world_size())
    }

    pub fn installed_grouping(&self)
        -> Result<Vec<cuteafd_transport::worker_selection::InstalledExpertGrouping>> {
        self.link.as_ref().context("Kimi Spark link retired")?.installed_grouping()
    }

    /// Checked QP quiescence precedes copy drainage and owner release.
    pub fn quiesce_links(&mut self) -> Result<()> {
        self.stream.device.run(|| {
            if let Some(link) = &mut self.link { link.terminal_quiesce()?; }
            Ok(())
        })?;
        self.terminal = true;
        Ok(())
    }

    pub fn drain_copies(&self) -> Result<()> {
        self.stream.device.run(|| match &self.link {
            Some(link) => link.terminal_drain_copies(),
            None => Ok(()),
        })
    }

    pub fn release_payloads(&mut self) -> Result<()> {
        ensure!(self.terminal, "Kimi Spark sources are not terminal");
        self.drain_copies()?;
        self.stream.device.run(|| {
            if let Some(link) = &mut self.link { link.terminal_release()?; }
            drop(self.link.take());
            Ok(())
        })?;
        self.outstanding.clear();
        Ok(())
    }

    fn check(&self, local: &LocalLane<'_>, rows: usize) -> Result<()> {
        ensure!(!self.aborted, "Kimi Spark lane was aborted and requires terminal teardown");
        ensure!(self.link.is_some() && !self.terminal && Rc::ptr_eq(&self.stream, local.stream())
            && std::ptr::eq(self.library_owner.as_ref(), self.stream.device.library)
            && (1..=self.capacity).contains(&rows),
            "Kimi Spark wave differs from retained lane stream or capacity");
        Ok(())
    }

    /// Route copies queue into the exchange slot's staging ahead of the
    /// shared FFN on this stream; the link's worker builds and posts the
    /// request once they complete. This thread never waits for the GPU.
    /// The caller owns the shared FFN launches, one per local rank.
    pub fn begin(&mut self, local: &LocalLane<'a>, layer: usize, rows: usize,
        kind: ExpertV2SourceKind, routes: cuteafd_ffi::KimiRoutes,
        wire: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<Ticket> {
        ensure!(rows <= local.rows(), "Kimi Spark request exceeds live lane storage");
        let chunks = handoff_chunks(kind, rows, local.decode_rows(), self.decode_handoff, self.unit)?;
        for range in chunks {
            if range.end < rows {
                ensure!(self.outstanding.is_empty(), "Kimi chunked decode overlaps an outstanding wave");
            }
            let ticket = self.begin_chunk(local, layer, range.start, range.len(), kind, routes, wire)?;
            if range.end == rows { return Ok(ticket); }
            // The lane stream consumes each returned slice before reusing its
            // return slot, including when the link has a single wave.
            self.finish(local, ticket)?;
        }
        unreachable!("handoff_chunks requires a nonempty input")
    }

    fn begin_chunk(&mut self, local: &LocalLane<'a>, layer: usize, first: usize, rows: usize,
        kind: ExpertV2SourceKind, routes: cuteafd_ffi::KimiRoutes,
        wire: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<Ticket> {
        self.check(local, rows)?;
        ensure!(self.outstanding.len() < self.waves, "Kimi main link already has {} outstanding waves", self.waves);
        ensure!(rows <= self.unit, "Kimi wave of {rows} rows exceeds its {}-row return slot", self.unit);
        ensure!((1..93).contains(&layer), "Kimi Spark request geometry");
        let sequence = self.sequence.get().checked_add(1).context("Kimi Spark request sequence overflow")?;
        let layout = RouteStaging::new(rows, TOPK, KimiExpertInput::ROW_BYTES)?;
        let row_view = |buffer, stride| row_view(buffer, first, rows, stride);
        let routes = cuteafd_ffi::KimiRoutes {
            ids: row_view(routes.ids, TOPK * 4)?,
            weights: row_view(routes.weights, TOPK * 4)?,
        };
        let wire = row_view(wire, KimiExpertInput::ROW_BYTES)?;
        let output = row_view(local.buffer("expert combined")?, LATENT * 2)?;
        let stream = self.stream.raw;
        let link = self.link.as_mut().context("Kimi Spark lane retired")?;
        let wave = self.stream.device.run(|| {
            // SAFETY: LocalLane retains these operands through whole-submission
            // teardown; the copies read them in stream order.
            let exchange = link.exchange()?;
            unsafe { exchange.send(rows, exchange.compact_payload(rows), layout, [routes.ids, routes.weights, wire], stream, crate::shared::spark_waves::single_reply_eligible(rows, kind),
                Box::new(move |routes, wire| request_parts(layer, first, rows, sequence, kind, routes, wire))) }
        })?;
        self.sequence.set(sequence);
        let ticket = Ticket { layer, first, rows, sequence };
        self.outstanding.push_back(Outstanding { ticket, wave, output });
        Ok(ticket)
    }

    pub fn has_link(&self) -> bool { self.link.is_some() }

    /// Abort an unlanded Spark wave, release queued exchange device waits, and
    /// poison this lane against any further wave dispatch or completion until
    /// terminal teardown (`quiesce_links` / `release_payloads`).
    ///
    /// Idempotent: safe to call repeatedly (e.g. when both a lane-level landing
    /// guard and an outer coordinator guard unwind on the same error or panic).
    pub fn abort_wave(&mut self, _ticket: Ticket) {
        self.aborted = true;
        if let Some(link) = self.link.as_mut() {
            link.release_waits();
        }
        self.outstanding.clear();
    }

    /// All admitted latent partials are reduced once with FP32 accumulation and one
    /// BF16 rounding. No hidden-space shared FFN participates in this reduction.
    /// The lane stream waits (on the device) for the wave's planes.
    ///
    /// Unwind-safe: any returned error or panic unwind before `land` and
    /// `reduce` complete aborts the wave, releases queued exchange waits,
    /// clears outstanding state, and poisons this lane until terminal teardown.
    pub fn finish(&mut self, local: &LocalLane<'a>, ticket: Ticket) -> Result<()> {
        struct AbortOnDrop<'b, 'a> {
            lane: &'b mut RoutedLane<'a>,
            ticket: Ticket,
            armed: bool,
        }
        impl Drop for AbortOnDrop<'_, '_> {
            fn drop(&mut self) {
                if self.armed {
                    self.lane.abort_wave(self.ticket);
                }
            }
        }
        let mut guard = AbortOnDrop { lane: self, ticket, armed: true };
        guard.lane.check(local, ticket.rows)?;
        ensure!(guard.lane.outstanding.front().is_some_and(|front| front.ticket == ticket),
            "Kimi Spark completion differs from the oldest dispatched wave");
        let landing = row_view(local.buffer("expert combined")?, ticket.first, ticket.rows, LATENT * 2)?;
        {
            let front = guard.lane.outstanding.front().expect("front wave present");
            ensure!(front.output.ptr == landing.ptr && front.output.bytes == landing.bytes,
                "Kimi Spark wave lands into other rows than it was sent for");
        }
        let Outstanding { wave, output, .. } = guard.lane.outstanding.pop_front().expect("front wave present");
        let (slot, rows, stream) = (wave.slot(), wave.rows(), guard.lane.stream.raw);
        let lane = &mut *guard.lane;
        let link = lane.link.as_mut().context("Kimi Spark lane retired")?;
        lane.stream.device.run(|| {
            let exchange = link.exchange()?;
            exchange.land(wave, stream)?;
            // SAFETY: `land` orders all live rank planes before this exact lane
            // stream; the output is a disjoint admitted latent allocation.
            unsafe { exchange.reduce(slot, std::ptr::null(), output.ptr.cast(), rows, stream) }
        })?;
        guard.armed = false;
        Ok(())
    }
}

use crate::shared::latent_moe::{handoff_chunks, row_view};

/// Control bootstrap sizes rings for the widest real request; these rows
/// are never dispatched to the expert kernels.
fn bootstrap_shape(rows: usize) -> Result<cuteafd_transport::SparkSessionShape> {
    KIMI_LATENT.bootstrap_shape(rows, 4096, ExpertV2Dtype::Fp8E4m3Ue8m0K32, true)
}

fn request(layer: usize, rows: usize, sequence: u64, kind: ExpertV2SourceKind,
    layout: &RouteStaging, bytes: &[u8]) -> Result<ExpertProtocolV2Request> {
    request_parts(layer, 0, rows, sequence, kind, layout.routes(bytes)?, bytes::Bytes::copy_from_slice(layout.wire(bytes)?))
}

fn request_parts(layer: usize, first: usize, rows: usize, sequence: u64, kind: ExpertV2SourceKind,
    routes: Vec<cuteafd_transport::ExpertProtocolV2RouteEntry>, wire: bytes::Bytes) -> Result<ExpertProtocolV2Request> {
    KIMI_LATENT.build_request_with_dtype(
        cuteafd_core::expert_geometry::KIMI_K3_PLACEMENT_VERSION,
        layer,
        1..93,
        first,
        rows,
        4096,
        sequence,
        kind,
        ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        routes,
        wire,
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_transport::protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;

    #[test]
    fn routed_owner_keeps_main_link_and_exact_library_until_terminal_release() {
        let source = include_str!("spark.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("link: Option<SparkLink<'a>>"));
        assert!(source.contains("library_owner: Arc<cuteafd_ffi::NativeLibrary>"));
        assert!(source.contains("std::ptr::eq(library_owner.as_ref(), local.stream().device.library)"));
        assert!(source.contains("Arc::clone(library_owner)"));
        assert!(!source.contains("SparkLane"));
        assert!(!source.contains("submit_lane"));
        assert!(source.contains("let exchange = link.exchange()?;"));
        assert!(source.contains("exchange.send(rows, exchange.compact_payload(rows),"));
        assert!(source.contains("exchange.land(wave, stream)"));
        assert!(!source.contains("block_on"));
        assert!(source.find("link.enable_terminal_ownership").unwrap() < source.find("link.bootstrap").unwrap());
        assert!(source.find("link.bootstrap").unwrap() < source.find("link.installed_grouping()").unwrap());
        let release = source.split("pub fn release_payloads").nth(1).unwrap()
            .split("fn check").next().unwrap();
        assert!(release.find("self.drain_copies()?").unwrap() < release.find("link.terminal_release()?").unwrap());
        assert!(release.find("link.terminal_release()?").unwrap() < release.find("self.link.take()").unwrap());
        assert!(release.contains("self.stream.device.run(||"));
        assert!(source.contains("link.terminal_quiesce()?"));
        assert!(!source.contains("not failure-safe"));
        let engine = include_str!("engine.rs").split("#[cfg(test)]").next().unwrap();
        let lanes = engine.split("struct Lanes").nth(1).unwrap().split('}').next().unwrap();
        assert!(lanes.find("routed:").unwrap() < lanes.find("local:").unwrap(),
            "Kimi Lanes must drop RoutedLane before LocalLane");
    }

    #[test]
    fn decode_and_verify_cover_live_rows_and_disjoint_return_ranges() -> Result<()> {
        for kind in [ExpertV2SourceKind::Decode, ExpertV2SourceKind::MtpVerify] {
            for rows in [1, 7, 8, 15, 16, 63, 64, 65, 127, 128] {
                let chunks = handoff_chunks(kind, rows, 128, 64, 4096)?.collect::<Vec<_>>();
                assert_eq!(chunks.len(), rows.div_ceil(64));
                assert!(chunks.iter().all(|chunk| (1..=64).contains(&chunk.len())));
                assert_eq!(chunks.into_iter().flatten().collect::<Vec<_>>(), (0..rows).collect::<Vec<_>>());
                for stride in [TOPK * 4, KimiExpertInput::ROW_BYTES, LATENT * 2] {
                    let buffer = cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows * stride, ..Default::default() };
                    for range in handoff_chunks(kind, rows, 128, 64, 4096)? {
                        let view = row_view(buffer, range.start, range.len(), stride)?;
                        assert_eq!(view.ptr as usize, range.start * stride);
                        assert_eq!(view.bytes, range.len() * stride);
                    }
                    assert!(row_view(buffer, rows, 1, stride).is_err());
                }
            }
            assert!(handoff_chunks(kind, 129, 128, 64, 4096).is_err());
        }
        assert_eq!(handoff_chunks(ExpertV2SourceKind::Prefill, 4096, 128, 64, 4096)?.count(), 1);
        assert!(handoff_chunks(ExpertV2SourceKind::Prefill, 4097, 128, 64, 4096).is_err());
        Ok(())
    }

    #[test]
    fn widest_bootstrap_matches_real_request_storage_without_consuming_a_wave() -> Result<()> {
        for rows in [1, 64, 4096] {
            let shape = bootstrap_shape(rows)?;
            assert_eq!(shape.row_count as usize, rows);
            assert_eq!(shape.route_count as usize, rows * TOPK);
            assert_eq!(shape.hidden_payload_bytes as usize, rows * KimiExpertInput::ROW_BYTES);
            let layout = RouteStaging::new(rows, TOPK, KimiExpertInput::ROW_BYTES)?;
            for kind in [ExpertV2SourceKind::Decode, ExpertV2SourceKind::Prefill] {
                let real = request(92, rows, 1, kind, &layout, &vec![0; layout.bytes])?;
                let real = cuteafd_transport::SparkSessionShape::from_request(&real)?;
                assert_eq!(shape.request_wire_bytes, real.request_wire_bytes);
                assert!(shape.response_wire_bytes >= real.response_wire_bytes);
            }
        }
        assert!(bootstrap_shape(0).is_err());
        assert!(bootstrap_shape(4097).is_err());
        Ok(())
    }

    #[test]
    fn request_is_latent_fp8_k16_with_compact_rank_returns() -> Result<()> {
        for rows in [1, 16, 4096] {
            let layout = RouteStaging::new(rows, TOPK, KimiExpertInput::ROW_BYTES)?;
            let mut bytes = vec![0; layout.bytes];
            for route in 0..rows * TOPK {
                bytes[route * 4..][..4].copy_from_slice(&((route % 896) as u32).to_le_bytes());
                bytes[layout.route_bytes + route * 4..][..4].copy_from_slice(&0.0625f32.to_le_bytes());
            }
            bytes[2 * layout.route_bytes..].fill(0x71);
            let request = request(92, rows, 7, ExpertV2SourceKind::MtpVerify, &layout, &bytes)?;
            assert_eq!(request.header.hidden_dim, 3584);
            assert_eq!(request.header.hidden_row_stride_bytes as usize, KimiExpertInput::ROW_BYTES);
            assert_eq!(request.header.hidden_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32);
            assert_eq!(request.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
                EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16);
            assert_eq!(request.routes.len(), rows * TOPK);
            assert!(request.routes.iter().all(|route| route.gate_weight.to_bits() == 0.0625f32.to_bits()));
            assert_eq!(request.hidden_payload.len(), rows * KimiExpertInput::ROW_BYTES);
            assert!(request.hidden_payload.iter().all(|byte| *byte == 0x71));
            assert_eq!(request.rows.last().unwrap().route_offset, ((rows - 1) * TOPK) as u32);
            if rows <= 64 {
                let tail = request_parts(92, 64, rows, 8, ExpertV2SourceKind::MtpVerify,
                    request.routes.clone(), request.hidden_payload.clone())?;
                for (row, descriptor) in tail.rows.iter().enumerate() {
                    assert_eq!(descriptor.token_position, (64 + row) as u64);
                    assert_eq!(descriptor.row_id, row as u64);
                    assert_eq!(descriptor.route_offset, (row * TOPK) as u32);
                }
            }
            for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
                if rows % 2 == 0 && rows >= 128 {
                    let charge = admitted_demand(2, rows / 2, 1, ranks, cuteafd_core::SparkReplyFormat::Bf16)?;
                    assert_eq!(charge.gpu, 1);
                    assert_eq!(charge.bytes, ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes((rows * LATENT * 2) as u64)?);
                }
                let unit = rows.max(64).next_multiple_of(64);
                assert_eq!(admitted_demand(1, unit, 1, ranks, cuteafd_core::SparkReplyFormat::Bf16)?.bytes,
                    ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes((unit * LATENT * 2) as u64)?);
            }
        }
        Ok(())
    }

    #[test]
    fn admitted_intake_charges_every_actual_rank() -> Result<()> {
        for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            for format in [cuteafd_core::SparkReplyFormat::Bf16, cuteafd_core::SparkReplyFormat::Fp8,
                    cuteafd_core::SparkReplyFormat::Nvfp4] {
                for lane in [0, 1] {
                    let charge = admitted_demand(3, 2752, lane, ranks, format)?;
                    assert_eq!(charge.gpu, 1);
                    assert_eq!(charge.bytes, ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
                        (3 * 2752 * LATENT * 2) as u64)?);
                    assert_eq!(charge, cuteafd_loader_kimi_k3::families::kimi_k3::allocation::spark_demand(
                        cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2752, waves: 3 },
                        lane, ranks, format)?);
                    let local = admitted_demand_on(3, 2752, lane, ranks, 0, format)?;
                    assert_eq!(local.gpu, 0);
                    assert_eq!((local.bytes, local.category, local.group, local.basis),
                        (charge.bytes, charge.category, charge.group, charge.basis));
                }
            }
        }
        assert!(admitted_demand_on(3, 2752, 0, 6, 2, cuteafd_core::SparkReplyFormat::Bf16).is_err());
        Ok(())
    }

    #[test]
    fn malformed_routes_and_dense_layer_refuse_before_transport() -> Result<()> {
        let layout = RouteStaging::new(1, TOPK, KimiExpertInput::ROW_BYTES)?;
        let mut bytes = vec![0; layout.bytes];
        assert!(request(0, 1, 1, ExpertV2SourceKind::Decode, &layout, &bytes).is_err());
        assert!(request(93, 1, 1, ExpertV2SourceKind::Decode, &layout, &bytes).is_err());
        for weight in [f32::NAN, f32::INFINITY, -0.5] {
            bytes[layout.route_bytes..][..4].copy_from_slice(&weight.to_le_bytes());
            assert!(request(1, 1, 1, ExpertV2SourceKind::Decode, &layout, &bytes).is_err());
        }
        bytes[layout.route_bytes..][..4].fill(0);
        bytes[..4].copy_from_slice(&896u32.to_le_bytes());
        assert!(request(1, 1, 1, ExpertV2SourceKind::Decode, &layout, &bytes).is_err());
        assert!(admitted_demand(1, 0, 0, 1, cuteafd_core::SparkReplyFormat::Bf16).is_err());
        assert!(admitted_demand(0, 64, 0, 1, cuteafd_core::SparkReplyFormat::Bf16).is_err());
        assert!(admitted_demand(1, 64, 0, 0, cuteafd_core::SparkReplyFormat::Bf16).is_err());
        assert!(admitted_demand(1, 64, 0, cuteafd_core::MAX_SPARK_WORLD + 1, cuteafd_core::SparkReplyFormat::Bf16).is_err());
        for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            for (rows, waves, unit) in [(8192, 2, 4096), (8256, 3, 2752), (8192, 4, 2048)] {
                let charge = admitted_demand(waves, unit, 0, ranks, cuteafd_core::SparkReplyFormat::Bf16)?;
                assert_eq!(charge.bytes, ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes((rows * LATENT * 2) as u64)?);
                assert_eq!(charge, cuteafd_loader_kimi_k3::families::kimi_k3::allocation::spark_demand(
                    cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: unit as u64, waves: waves as u64 }, 0, ranks, cuteafd_core::SparkReplyFormat::Bf16)?);
            }
        }
        Ok(())
    }
}
