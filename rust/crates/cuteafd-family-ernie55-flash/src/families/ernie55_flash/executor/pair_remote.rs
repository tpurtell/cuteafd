//! One rank-zero Spark endpoint for the ordinary coordinator pair. Routed
//! experts produce a complete rank-ordered FP32 sum; broadcast its bytes to
//! rank one rather than applying another reduction.
use super::*;
use crate::shared::{
    experts::staging::RouteStaging,
    spark_intake::SparkLink,
    spark_waves::{self, WaveTicket},
};
use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
    ExpertV2SourceKind, expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16};

pub(super) struct PairRemote<'a> {
    link: DeviceOwner<'a, SparkLink<'a>>,
    add: cuteafd_ffi::F32Add<'a>,
    cancellation: super::spark::SparkCancellation,
    layers: Vec<usize>,
    sequence: u64,
    released: bool,
}

impl<'a> PairRemote<'a> {
    pub(super) fn new(mut link: DeviceOwner<'a, SparkLink<'a>>, layers: Vec<usize>) -> Result<Self> {
        ensure!(!layers.is_empty(), "ERNIE empty pair Spark placement");
        let device = link.device;
        let add = device.run(|| device.library.f32_add())?;
        let cancellation = device.run(|| Ok(super::spark::SparkCancellation::new(link.exchange()?.cancellation()?)))?;
        Ok(Self { link, add, cancellation, layers, sequence: 0, released: false })
    }

    pub(super) fn selected_admission(&self) -> Option<(cuteafd_loader::placement::SparkIntakeMode, bool)> {
        self.link.selected_admission()
    }

    pub(super) fn cancellation(&self) -> super::spark::SparkCancellation { self.cancellation.clone() }
    pub(super) fn contains(&self, layer: usize) -> bool { self.layers.contains(&layer) }
    pub(super) fn device(&self) -> i32 { self.link.device.id }
    pub(super) fn healthy(&self) -> Result<()> { self.cancellation.check() }

    pub(super) fn quiesce(&mut self) -> Result<()> {
        if self.released { return Ok(()); }
        self.cancellation.cancel();
        let device = self.link.device;
        device.run(|| self.link.terminal_quiesce())
    }

    /// Caller already drained both target streams, after quiescing waits.
    pub(super) fn release(&mut self) -> Result<()> {
        if self.released { return Ok(()); }
        let device = self.link.device;
        device.run(|| {
            self.link.terminal_drain_copies()?;
            self.link.terminal_release()
        })?;
        self.released = true;
        Ok(())
    }

    /// # Safety
    /// The pair owns the rank-zero route buffers and both unit slots until
    /// this request is landed or terminal cancellation quiesces the link.
    pub(super) unsafe fn send(&mut self, layer: usize, input: &UnitInput,
        route: RouteViews, stream: &Stream<'a>, kind: ExpertV2SourceKind) -> Result<WaveTicket> {
        self.healthy()?;
        ensure!(self.contains(layer) && stream.device.id == self.device(), "ERNIE pair Spark route ownership");
        let rows = input.tokens.len();
        let sequence = self.sequence.checked_add(1).context("ERNIE Spark request id overflow")?;
        self.sequence = sequence;
        let descriptors = input.batch.positions.iter().zip(&input.batch.sequence_ids).enumerate()
            .map(|(row, (&position, &sequence))| Ok(ExpertProtocolV2RowDescriptor {
                row_id: row as u64, source_kind: kind, source_request_id: u64::try_from(sequence)? + 1,
                token_position: u64::try_from(position)?, route_offset: u32::try_from(row * 10)?,
                route_count: 10,
            })).collect::<Result<Vec<_>>>()?;
        let eligible = spark_waves::combined_reply_eligible(descriptors.iter().map(|r|
            (r.source_request_id, kind == ExpertV2SourceKind::Prefill)));
        stream.device.run(|| {
            let exchange = self.link.exchange()?;
            let layout = RouteStaging::new(rows, 10, 4096)?;
            // SAFETY: pair owns the route buffers and terminates both
            // transport wait owners before any device teardown on error.
            unsafe { exchange.send(rows, exchange.compact_payload(rows), layout,
                [route.ids, route.weights, route.latent], stream.raw, eligible, Box::new(move |routes, bytes| {
                    let mut request = ExpertProtocolV2Request::new_bytes(sequence, 1, layer as u32,
                        2048, ExpertV2Dtype::Bf16, descriptors, routes, bytes)?;
                    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                    Ok(request)
                })) }
        })
    }

    /// # Safety
    /// Both named disjoint rank-zero planes remain live until the link's
    /// consumption and the peer broadcast finish on the pair streams.
    pub(super) unsafe fn land(&mut self, ticket: WaveTicket, sum: Buffer, scratch: Buffer,
        stream: &Stream<'a>) -> Result<()> {
        ensure!(stream.device.id == self.device(), "ERNIE pair Spark landing rank");
        stream.device.run(|| unsafe {
            self.link.exchange()?.land_sum_f32(ticket, sum, scratch, &self.add, stream.raw)
        })
    }
}

impl Drop for PairRemote<'_> {
    fn drop(&mut self) {
        // Constructor failure before a Spark submission still has to retire
        // the endpoint. Live pair paths quiesce and drain first.
        if !self.released {
            let result = self.quiesce().and_then(|_| self.release());
            crate::shared::decode_graph::fatal_drain(result, "ERNIE pair Spark teardown");
        }
    }
}
