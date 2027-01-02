//! The Muse Spark expert path ([`SparkExperts`]) over the shared Spark link:
//! one persistent endpoint per Spark (decode, verify and prefill share its QP;
//! `placement::families::muse_spark::spark_endpoint`), the shared exchange
//! (`SparkLink` / `spark_waves`) and its intake, which lands each rank's
//! partial reply in that rank's own plane of the wave's return slot.
//!
//! - `send`: the lane's routes and FP8 K32 wire rows (`RankDevice::expert_wire`)
//!   copy into the slot's staging on the lane stream; the exchange worker builds
//!   the request (`wave_request`, with the step's explicit per-row regions) and
//!   posts it once they land. The host never waits on the GPU.
//! - `land`: the lane stream waits for the slot's planes; the wave's
//!   `rank_regions` tables and row maps are uploaded into the fixed device
//!   tables on the same stream (addresses fixed, contents per wave), so the
//!   combine reads every rank's regions in place: no gather.
//! - `consumed`: after `RankDevice::combine`, the slot's planes are released.
use super::experts::{wave_request, wire_plan, CombineTables, LandedWave, ReplyPlanView, SparkExperts, Wave, WaveStep,
    MAX_RANKS, TOPK, WIDTH, WIRE_ROW_BYTES};
use crate::shared::{experts::staging::RouteStaging, memory::{device::{Allocation, Stream}, Tag}, spark_intake::SparkLink,
    spark_waves::WaveTicket};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_muse_spark::{families::muse_spark::replies::Cutoff, families::muse_spark::replies::ReplyPlan};
use cuteafd_transport::{expert::SparkWorld, ExpertV2SourceKind, TcpTransportConfig};
use std::{collections::VecDeque, net::SocketAddr, rc::Rc, sync::Arc};

/// A sent wave and its regions (the plan the request carried).
struct InFlight { wave: Wave, ticket: Option<WaveTicket>, slot: usize, plan: ReplyPlan }


pub struct MuseSparkPath<'a> {
    stream: Rc<Stream<'a>>,
    link: Option<SparkLink<'a>>,
    library_owner: Arc<cuteafd_ffi::NativeLibrary>,
    cutoff: Cutoff,
    /// The fixed combine tables (one per return slot, so a slot's image is
    /// never rewritten while an earlier wave's combine may still read it).
    tables: Allocation<'a>,
    /// Per prefill wave slot: `expert_wire` request plane over rank 0's lane span
    /// (1 registered MR per Spark rank across all slots).
    request_planes: Vec<crate::shared::spark_waves::RequestPlane>,
    layout: CombineTables,
    unit: usize,
    waves: usize,
    sequence: u64,
    in_flight: VecDeque<InFlight>,
    terminal: bool,
}

impl MuseSparkPath<'_> {
    /// Every Spark rank's installed expert grouping (the draft policy prices verify rows with it).
    pub fn installed_grouping(&self) -> Result<Vec<cuteafd_transport::worker_selection::InstalledExpertGrouping>> {
        self.link.as_ref().context("Muse Spark link released")?.installed_grouping()
    }

    pub fn world_size(&self) -> Result<usize> {
        Ok(self.link.as_ref().context("Muse Spark link released")?.world_size())
    }
}

impl Drop for MuseSparkPath<'_> {
    fn drop(&mut self) {
        // The engine publishes peer aborts before this fallback can run. During
        // connect there are no peer consumers yet, but bootstrap can own QPs.
        crate::shared::decode_graph::fatal_drain((|| {
            self.quiesce_links()?;
            self.stream.drain()?;
            self.release_payloads()
        })(), "Muse Spark path terminal teardown");
    }
}

/// The widest wave the path dispatches: `rows` rows of one request with every
/// row in the wide region (it sizes the slot staging; the response rings come
/// from the sealed endpoint). Its routes and payload are zero; it is never sent.
pub fn bootstrap_shape(rows: usize, cutoff: Cutoff)
    -> Result<cuteafd_transport::SparkSessionShape> {
    ensure!((1..=4096).contains(&rows), "Muse session row capacity");
    let mut shape = cuteafd_transport::SparkSessionShape::new(rows as u32, WIDTH as u32, TOPK as u32,
        cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32)?;
    let partial = wire_plan(&ReplyPlan::for_phase(cutoff, &[rows], true))?;
    shape.response_wire_bytes = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN
        .checked_add(partial.payload(TOPK, WIDTH)?.3).context("Muse reply capacity overflow")?;
    Ok(shape)
}

impl<'a> MuseSparkPath<'a> {
    /// Connects the Spark link (`waves` return slots of `unit` rows, each rank's
    /// plane `intake_row_bytes` per row, the worst admitted reply mix) and
    /// bootstraps it at the widest wave. `intake_row_bytes` is the planner's
    /// (`replies::intake_row_bytes`): the same charge admission accepted.
    #[allow(clippy::too_many_arguments)]
    pub fn connect(library_owner: &'a Arc<cuteafd_ffi::NativeLibrary>, stream: Rc<Stream<'a>>,
        world: SparkWorld, peers: Vec<SocketAddr>, config: TcpTransportConfig,
        cutoff: Cutoff, unit: usize, waves: usize, intake_row_bytes: usize,
        request_planes: Vec<crate::shared::spark_waves::RequestPlane>) -> Result<Self> {
        ensure!(std::ptr::eq(library_owner.as_ref(), stream.device.library),
            "Muse Spark library owner differs from the lane device");
        ensure!(cuteafd_core::expert_geometry() == cuteafd_core::ExpertGeometry::MUSE_SPARK,
            "Muse Spark path requires the process expert geometry before native loading");
        ensure!((2..=MAX_RANKS).contains(&peers.len()), "Muse Spark serves 2..={MAX_RANKS} Spark ranks");
        ensure!(intake_row_bytes % 16 == 0 && unit > 0, "Muse partial planes must keep 16-byte record bases");
        ensure!(request_planes.len() == waves && request_planes.iter().all(|plane|
            plane.region().device_id == stream.device.id && plane.slice().bytes == unit * WIRE_ROW_BYTES),
            "Muse Spark request planes differ from admitted lane geometry");
        let library = library_owner.as_ref();
        let layout = CombineTables { capacity: unit };
        let tables = {
            Allocation::new(stream.device, layout.bytes() * waves, Tag::workspace("muse/combine-tables"))?
        };
        let mut link = stream.device.run(|| SparkLink::new_waves(library, world, &peers, u32::try_from(unit)?, config,
            intake_row_bytes, waves, u32::try_from(unit)?))?;
        // Ownership setup cannot queue work; failure here uses the ordinary empty-link drop.
        stream.device.run(|| link.enable_terminal_ownership(Arc::clone(library_owner)))?;
        let mut path = Self { stream, link: Some(link), library_owner: Arc::clone(library_owner), cutoff, tables,
            request_planes, layout, unit, waves, sequence: 0, in_flight: VecDeque::new(), terminal: false };
        // Install the owner before any fallible bootstrap so errors use the
        // same checked quiesce/drain/release path as normal shutdown.
        path.stream.device.run(|| {
            let link = path.link.as_mut().context("Muse Spark link absent")?;
            ensure!(link.world_size() == peers.len(), "Muse Spark transport world differs from its peers");
            link.bootstrap(&bootstrap_shape(unit, cutoff)?)?;
            ensure!(link.installed_grouping()?.len() == peers.len(), "Muse bootstrap requires every rank's grouping");
            for slot in 0..waves {
                let table = Self::slot_tables(&path.tables, layout, slot);
                // SAFETY: a live admitted allocation on the lane's device and stream.
                unsafe { library.reserve_h2d_ordered(table, path.stream.raw) }?;
            }
            Ok(())
        })?;
        Ok(path)
    }

    fn slot_tables(tables: &Allocation<'_>, layout: CombineTables, slot: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        cuteafd_ffi::CuteafdDeviceBuffer { ptr: tables.buffer.ptr.cast::<u8>().wrapping_add(slot * layout.bytes()).cast(),
            bytes: layout.bytes(), ..tables.buffer }
    }

    fn link(&mut self) -> Result<&mut SparkLink<'a>> {
        ensure!(!self.terminal, "Muse Spark path is terminal");
        self.link.as_mut().context("Muse Spark link retired")
    }

    /// Checked QP quiescence precedes copy drainage and owner release.
    pub fn quiesce_links(&mut self) -> Result<()> {
        if self.terminal { return Ok(()); }
        self.stream.device.run(|| {
            if let Some(link) = &mut self.link { link.terminal_quiesce()?; }
            Ok(())
        })?;
        self.terminal = true;
        Ok(())
    }

    pub fn release_payloads(&mut self) -> Result<()> {
        ensure!(self.terminal, "Muse Spark sources are not terminal");
        self.stream.device.run(|| {
            if let Some(link) = &self.link { link.terminal_drain_copies()?; }
            if let Some(link) = &mut self.link { link.terminal_release()?; }
            drop(self.link.take());
            Ok(())
        })?;
        self.in_flight.clear();
        Ok(())
    }
}

impl SparkExperts for MuseSparkPath<'_> {
    fn require_live(&self) -> Result<()> { ensure!(!self.terminal, "Muse Spark path is terminal"); Ok(()) }
    fn quiesce_links(&mut self) -> Result<()> { MuseSparkPath::quiesce_links(self) }
    fn release_payloads(&mut self) -> Result<()> { MuseSparkPath::release_payloads(self) }
    fn send(&mut self, layer: usize, step: &WaveStep, sources: [cuteafd_ffi::CuteafdDeviceBuffer; 3]) -> Result<Wave> {
        let rows = step.rows();
        ensure!(!step.segments.is_empty() && step.segments.iter().all(|s| s.rows > 0) && (1..=self.unit).contains(&rows),
            "Muse Spark wave of {rows} rows outside its {}-row unit", self.unit);
        ensure!(self.in_flight.len() < self.waves, "Muse Spark path has {} waves in flight", self.waves);
        let sequence = self.sequence.checked_add(1).context("Muse Spark request sequence overflow")?;
        let (segments, kind, cutoff) = (step.segments.clone(), step.kind, self.cutoff);
        let plan = ReplyPlan::for_phase(cutoff, &segments.iter().map(|s| s.rows).collect::<Vec<_>>(),
            kind == ExpertV2SourceKind::Prefill);
        let payload = wire_plan(&plan)?.payload(TOPK, WIDTH)?.3;
        let layout = RouteStaging::new(rows, TOPK, WIRE_ROW_BYTES)?;
        let stream = self.stream.raw;
        let device = self.stream.device;
        // Decode and verify stay host-staged (preserving strict spec == decode
        // bitwise invariance); prefill sends straight from its slot's RequestPlane.
        let request_plane = if kind == ExpertV2SourceKind::Prefill {
            Some(self.request_planes.iter()
                .find(|plane| plane.slice().ptr == sources[2].ptr)
                .context("Muse Spark prefill wire differs from its admitted lane request planes")?)
        } else {
            None
        };
        ensure!(!self.terminal, "Muse Spark path is terminal");
        let link = self.link.as_mut().context("Muse Spark link retired")?;
        let build: crate::shared::spark_waves::BuildRequest = Box::new(move |routes, wire|
            wave_request(layer, sequence, kind, &segments, cutoff, routes, wire));
        let ticket = device.run(|| {
            // SAFETY: the lane retains these planes through teardown (`MuseEngine<'r, 'a>`
            // borrows `ranks: &'r [RankResources<'a>]` and drops its link via `fatal_drain`
            // before `ranks` can free); routes and wire were written on this stream before
            // this call (`RankDevice::layer_front`), and prefill units never rewrite a
            // slot's `expert_wire` before its `land` (on failure or cancellation, queue
            // pairs quiesce before waits release).
            let exchange = link.exchange()?;
            match request_plane {
                Some(plane) => unsafe {
                    exchange.send_from(rows, payload, layout, [sources[0], sources[1]], plane, stream, false, build)
                },
                None => unsafe {
                    exchange.send(rows, payload, layout, sources, stream, false, build)
                },
            }
        })?;
        self.sequence = sequence;
        let wave = Wave { layer, rows, sequence };
        let slot = ticket.slot();
        self.in_flight.push_back(InFlight { wave, ticket: Some(ticket), slot, plan });
        Ok(wave)
    }

    fn land(&mut self, wave: Wave) -> Result<LandedWave> {
        let front = self.in_flight.front_mut().context("Muse Spark land without a wave in flight")?;
        ensure!(front.wave == wave, "Muse Spark lands {wave:?}, oldest is {:?}", front.wave);
        let ticket = front.ticket.take().context("Muse Spark wave already landed")?;
        let (slot, plan) = (front.slot, front.plan.clone());
        let (layout, stream, device) = (self.layout, self.stream.raw, self.stream.device);
        let tables = Self::slot_tables(&self.tables, layout, slot);
        let library = self.library_owner.clone();
        let link = self.link()?;
        let ranks = device.run(|| {
            let exchange = link.exchange()?;
            exchange.land(ticket, stream)?;
            let ranks = exchange.ranks();
            let planes = exchange.partial_reply_addresses(slot)?;
            // The wire layout (`PartialReplyPlan::payload`): the BF16 region, then the
            // wide region at the next region-aligned offset.
            let payload = wire_plan(&plan)?.layout(TOPK, WIDTH)?;
            let image = layout.image(&planes, &ReplyPlanView { bf16_rows: &plan.bf16_rows,
                wide_rows: &plan.wide_rows, wide_at: payload.offsets[1],
                other_rows: &plan.other_rows, other_at: payload.offsets[2] })?;
            // SAFETY: the slot's fixed tables on this stream's device; the ordered
            // upload waits for its own previous copy (not compute) and the combine
            // that reads it follows on this stream.
            unsafe { library.copy_h2d_ordered(tables, &image, stream)?; }
            Ok(ranks)
        })?;
        Ok(LandedWave { tables, layout, ranks, plan })
    }

    fn consumed(&mut self, wave: Wave) -> Result<()> {
        let front = self.in_flight.front().context("Muse Spark consume without a landed wave")?;
        ensure!(front.wave == wave && front.ticket.is_none(), "Muse Spark consumes {wave:?} out of order");
        let slot = front.slot;
        let (stream, device) = (self.stream.raw, self.stream.device);
        let link = self.link()?;
        device.run(|| link.exchange()?.consumed(slot, stream))?;
        self.in_flight.pop_front();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::experts::WaveSegment;

    /// The bootstrap request is the widest wave: one wide segment of the unit,
    /// zero routes and payload, the explicit region of every row set.
    #[test]
    fn bootstrap_is_the_widest_all_wide_wave() -> Result<()> {
        let cutoff = Cutoff::new(64, 8)?;
        for rows in [65, 2752, 4096] {
            let shape = bootstrap_shape(rows, cutoff)?;
            assert_eq!(shape.row_count as usize, rows);
            assert_eq!(shape.hidden_payload_bytes as usize, rows * WIRE_ROW_BYTES);
            let layout = RouteStaging::new(rows, TOPK, WIRE_ROW_BYTES)?;
            let bytes = vec![0; layout.bytes];
            let real = wave_request(3, 1, ExpertV2SourceKind::Prefill,
                &[WaveSegment { request: 1, rows }], cutoff, layout.routes(&bytes)?,
                bytes::Bytes::copy_from_slice(layout.wire(&bytes)?))?;
            let real = cuteafd_transport::SparkSessionShape::from_request(&real)?;
            assert!(shape.request_wire_bytes >= real.request_wire_bytes);
            assert!(shape.response_wire_bytes >= real.response_wire_bytes);
            let partial = wire_plan(&ReplyPlan::for_phase(cutoff, &[rows], true))?;
            assert_eq!(shape.response_wire_bytes,
                cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN + partial.payload(TOPK, WIDTH)?.3);
        }
        assert!(bootstrap_shape(0, cutoff).is_err());
        Ok(())
    }

    #[test]
    fn wave_payload_matches_the_declared_partial_plan_not_padded_intake_rows() -> Result<()> {
        use cuteafd_loader_muse_spark::{families::muse_spark::replies::intake_row_bytes, families::muse_spark::replies::WideFormat};
        let cutoff = Cutoff::new(64, 8)?;
        let stride = intake_row_bytes(cutoff, 2752, 16, TOPK, WIDTH);
        assert_eq!(stride, 34_864);
        for (cutoff, lengths) in [(cutoff, vec![1]), (cutoff, vec![16]), (cutoff, vec![1700]),
            (cutoff, [vec![64; 15], vec![740]].concat()),
            (Cutoff::new(4096, 8)?, vec![1700]),
            (Cutoff::with_wide(64, 8, WideFormat::Fp8)?, vec![1, 1699])] {
            let rows = lengths.iter().sum::<usize>();
            let segments = lengths.iter().enumerate().map(|(i, &rows)| WaveSegment { request: i as u64 + 1, rows })
                .collect::<Vec<_>>();
            let plan = ReplyPlan::new(cutoff, &lengths);
            let expected = wire_plan(&plan)?.payload(TOPK, WIDTH)?;
            let layout = RouteStaging::new(rows, TOPK, WIRE_ROW_BYTES)?;
            let bytes = vec![0; layout.bytes];
            let request = wave_request(3, 1, ExpertV2SourceKind::Prefill, &segments, cutoff,
                layout.routes(&bytes)?, bytes::Bytes::copy_from_slice(layout.wire(&bytes)?))?;
            assert_eq!(request.partial.as_ref().unwrap().payload(TOPK, WIDTH)?, expected);
            if lengths == [1700] && cutoff.rows() == 64 {
                assert_eq!(expected.3, 31_334_400);
                assert_eq!(rows * stride, 59_268_800);
                assert_ne!(expected.3, rows * stride);
            }
            assert!(expected.3 <= 2752 * intake_row_bytes(cutoff, 2752, 16, TOPK, WIDTH));
        }
        Ok(())
    }

    /// Prefill waves route through `Waves::send_from` while decode/verify stay
    /// host-staged; engine and path teardowns quiesce QPs, drain streams, and
    /// release/drop the link under `fatal_drain` before borrowed `ranks` can free.
    #[test]
    fn prefill_uses_send_from_decode_stays_staged_and_drop_retires_link_before_lane() {
        let spark = include_str!("spark.rs").split("#[cfg(test)]").next().unwrap();
        let send = spark.split("fn send(&mut self,").nth(1).unwrap().split("fn land(&mut self,").next().unwrap();
        assert!(send.contains("kind == ExpertV2SourceKind::Prefill"));
        assert!(send.contains("exchange.send_from("));
        assert!(send.contains("exchange.send("));
        let path_drop = spark.split("impl Drop for MuseSparkPath").nth(1).unwrap().split("\n}\n").next().unwrap();
        assert!(path_drop.contains("fatal_drain"));
        assert!(path_drop.find("self.quiesce_links()?").unwrap() < path_drop.find("self.stream.drain()?").unwrap());
        assert!(path_drop.find("self.stream.drain()?").unwrap() < path_drop.find("self.release_payloads()").unwrap());
        let release = spark.split("pub fn release_payloads").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(release.find("link.terminal_drain_copies()?").unwrap() < release.find("link.terminal_release()?").unwrap());
        assert!(release.find("link.terminal_release()?").unwrap() < release.find("drop(self.link.take())").unwrap());
        let engine = include_str!("engine.rs").split("#[cfg(test)]").next().unwrap();
        assert!(engine.contains("pub ranks: &'r [RankResources<'a>]"),
            "MuseEngine borrows ranks so its link must drop before RankResources::lane");
        let engine_drop = engine.split("impl Drop for MuseEngine").nth(1).unwrap().split("\n}\n").next().unwrap();
        assert!(engine_drop.contains("fatal_drain"));
        assert!(engine_drop.contains("shutdown(&mut self.link,"));
    }

}
