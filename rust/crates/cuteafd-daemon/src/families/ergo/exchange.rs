//! Ergo partial-wire dispatch over the admitted shared depth-three Waves link.
//! No row-count or request-length policy: the entire phase occupies one region.
//! The engine consumes each landed plane only after its rank-ordered combine.
use super::operators::Reply;
use crate::shared::{
    experts::staging::RouteStaging,
    memory::{
        Tag,
        device::{Allocation, Device},
    },
    prefix::view,
    spark_waves::{WaveTicket, Waves},
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::{
    families::ergo::replies::ErgoPartialPolicy,
    placement::families::ergo::{
        MAX_COMBINE_RANKS, combine_ordered_upload_bytes, combine_tables_bytes,
    },
};
use cuteafd_transport::{
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind,
};
use std::ffi::c_void;
const H: usize = cuteafd_ffi::ergo::HIDDEN;
const K: usize = cuteafd_ffi::ergo::TOPK;
const E: u32 = cuteafd_ffi::ergo::EXPERTS as u32;
const WIRE: usize = H + H / 32;

/// Request row identities, not inferred from the number of packed rows. The
/// worker validates phase and quantization and receives the real token positions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Origin {
    pub request: u64,
    pub position: u64,
}

fn request(
    sequence: u64,
    placement_version: u64,
    layer: usize,
    kind: ExpertV2SourceKind,
    origins: &[Origin],
    reply: Reply,
    routes: Vec<ExpertProtocolV2RouteEntry>,
    hidden: bytes::Bytes,
) -> Result<ExpertProtocolV2Request> {
    let rows = origins.len();
    ensure!(
        (1..64).contains(&layer) && sequence > 0 && rows > 0,
        "Ergo routed layer/sequence/row metadata invalid"
    );
    ensure!(
        routes.len() == rows * K
            && routes
                .iter()
                .all(|r| r.expert_id < E && r.gate_weight.is_finite() && r.gate_weight >= 0.0),
        "Ergo route entries exceed exact top-k geometry"
    );
    ensure!(
        hidden.len() == rows * WIRE,
        "Ergo FP8 K32 wire extent differs"
    );
    let descriptors = origins
        .iter()
        .enumerate()
        .map(|(i, o)| ExpertProtocolV2RowDescriptor {
            row_id: i as u64,
            source_request_id: o.request,
            token_position: o.position,
            source_kind: kind,
            route_offset: (i * K) as u32,
            route_count: K as u32,
        })
        .collect();
    ExpertProtocolV2Request::new_bytes(
        sequence,
        placement_version,
        layer as u32,
        H as u32,
        ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        descriptors,
        routes,
        hidden,
    )?
    .with_partial_replies(reply.wire(rows)?)
}

/// The caller holds the shared link and admitted rank resources. Fixed table
/// storage is indexed by the transport's return slot, not by dispatch order.
pub(crate) struct Exchange<'a> {
    tables: Allocation<'a>,
    unit: usize,
    decode_rows: usize,
    waves: usize,
    policy: ErgoPartialPolicy,
    sequence: u64,
    placement_version: u64,
    stream: *mut c_void,
    local_ranks: Option<usize>,
    local_slots: usize,
}
pub(crate) struct Sent {
    ticket: WaveTicket,
    reply: Reply,
}
pub(crate) struct Landed {
    slot: usize,
    pub reply: Reply,
    pub rows: usize,
    pub ranks: usize,
    pub rank_regions: Buffer,
    pub row_map: Buffer,
}
impl<'a> Exchange<'a> {
    pub(crate) fn allocate(
        device: Device<'a>,
        unit: usize,
        decode_rows: usize,
        waves: usize,
        policy: ErgoPartialPolicy,
        placement_version: u64,
        stream: *mut c_void,
    ) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&unit)
                && (1..=unit).contains(&decode_rows)
                && (1..=3).contains(&waves),
            "Ergo wave admission geometry invalid"
        );
        // Preserve E1's admitted full table allocation. A phase-static reply
        // uses exactly one row map and rank table from this three-region owner.
        ensure!(
            combine_tables_bytes(unit) % 8 == 0,
            "Ergo combine slot alignment"
        );
        let size = combine_tables_bytes(unit)
            .checked_mul(waves)
            .context("Ergo combine table extent overflow")?;
        ensure!(
            !stream.is_null(),
            "Ergo exchange requires its consuming stream"
        );
        let out = Self {
            tables: Allocation::new(device, size, Tag::workspace("ergo/combine-tables"))?,
            unit,
            decode_rows,
            waves,
            policy,
            sequence: 0,
            placement_version,
            stream,
            local_ranks: None,
            local_slots: 0,
        };
        device.run(|| {
            let mut bytes = 0;
            for slot in 0..waves {
                let (rank, map) = out.table_views(slot)?;
                // SAFETY: checked persistent slot owners and bound stream, before any dispatch.
                unsafe {
                    device.library.reserve_h2d_ordered(rank, stream)?;
                    device.library.reserve_h2d_ordered(map, stream)?;
                }
                bytes += rank.bytes + map.bytes;
            }
            ensure!(
                bytes == waves * combine_ordered_upload_bytes(unit),
                "Ergo combine staging differs from planner"
            );
            Ok(())
        })?;
        Ok(out)
    }
    fn table_views(&self, slot: usize) -> Result<(Buffer, Buffer)> {
        ensure!(slot < self.waves, "Ergo slot outside combine storage");
        let base = slot * combine_tables_bytes(self.unit);
        Ok((
            view(self.tables.buffer, base, MAX_COMBINE_RANKS * 8)?,
            view(
                self.tables.buffer,
                base + 3 * MAX_COMBINE_RANKS * 8,
                self.unit * 4,
            )?,
        ))
    }
    fn local_views(&self, slot: usize) -> Result<(Buffer, Buffer)> {
        ensure!(slot < 2, "Ergo local combine slot outside 0..2");
        // Region 0 of wave slot 0 is remote. Reserve E1's remaining two
        // regions (`1 + slot`) as immutable local rank tables and row maps.
        Ok((
            view(
                self.tables.buffer,
                (1 + slot) * MAX_COMBINE_RANKS * 8,
                MAX_COMBINE_RANKS * 8,
            )?,
            view(
                self.tables.buffer,
                3 * MAX_COMBINE_RANKS * 8 + (1 + slot) * self.unit * 4,
                self.unit * 4,
            )?,
        ))
    }

    /// Bind exact physical rank addresses and identity map once at startup,
    /// before the shared synchronous upload owner is sealed. Local replies
    /// never upload pointer tables or read route metadata back to the CPU.
    pub(crate) fn bind_local(&mut self, slot_addresses: &[Vec<u64>]) -> Result<()> {
        ensure!(
            self.local_ranks.is_none() && (1..=2).contains(&slot_addresses.len()),
            "Ergo local combine slot count invalid"
        );
        let ranks = slot_addresses[0].len();
        ensure!(
            (1..=MAX_COMBINE_RANKS).contains(&ranks)
                && slot_addresses
                    .iter()
                    .all(|a| a.len() == ranks && a.iter().all(|&p| p != 0)),
            "Ergo local combine addresses"
        );
        let device = self.tables.device;
        let map_bytes = (0..self.unit as u32)
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>();
        for (slot, addresses) in slot_addresses.iter().enumerate() {
            let (rank, map) = self.local_views(slot)?;
            let rank_bytes = addresses
                .iter()
                .flat_map(|a| a.to_ne_bytes())
                .collect::<Vec<_>>();
            device.run(|| {
                device.library.copy_h2d(rank, &rank_bytes)?;
                device.library.copy_h2d(map, &map_bytes)
            })?;
        }
        self.local_ranks = Some(ranks);
        self.local_slots = slot_addresses.len();
        Ok(())
    }
    pub(crate) fn local_tables(
        &self,
        rows: usize,
        ranks: usize,
        slot: usize,
    ) -> Result<(Buffer, Buffer)> {
        ensure!(
            (1..=self.unit).contains(&rows)
                && self.local_ranks == Some(ranks)
                && slot < self.local_slots,
            "Ergo immutable local combine table geometry"
        );
        self.local_views(slot)
    }

    /// # Safety
    /// All sources are admitted slot planes, are produced on `stream`, and
    /// remain alive until the shared wave link is drained.
    pub(crate) unsafe fn send(
        &mut self,
        waves: &mut Waves<'a>,
        layer: usize,
        kind: ExpertV2SourceKind,
        origins: Vec<Origin>,
        sources: [Buffer; 3],
        stream: *mut c_void,
    ) -> Result<Sent> {
        let prefill = kind == ExpertV2SourceKind::Prefill;
        let rows = origins.len();
        ensure!(
            stream == self.stream
                && waves.waves() == self.waves
                && (1..=if prefill { self.unit } else { self.decode_rows }).contains(&rows),
            "Ergo wave outside admitted capacity"
        );
        let reply = Reply::spark(self.policy, prefill);
        let payload = reply.wire(rows)?.payload(K, H)?.3;
        let layout = RouteStaging::new(rows, K, WIRE)?;
        let sequence = self
            .sequence
            .checked_add(1)
            .context("Ergo request sequence overflow")?;
        let placement_version = self.placement_version;
        let ticket = self.tables.device.run(|| {
            // SAFETY: caller retains sources and stream, the shared path
            // stages all three planes and owns their slot lifetime.
            unsafe {
                waves.send(
                    rows,
                    payload,
                    layout,
                    sources,
                    stream,
                    false,
                    Box::new(move |routes, wire| {
                        request(
                            sequence,
                            placement_version,
                            layer,
                            kind,
                            &origins,
                            reply,
                            routes,
                            wire,
                        )
                    }),
                )
            }
        })?;
        self.sequence = sequence;
        Ok(Sent { ticket, reply })
    }
    pub(crate) fn land(
        &self,
        waves: &mut Waves<'a>,
        sent: Sent,
        stream: *mut c_void,
    ) -> Result<Landed> {
        let (slot, rows, reply) = (sent.ticket.slot(), sent.ticket.rows(), sent.reply);
        ensure!(
            slot < self.waves,
            "Ergo landed slot outside combine storage"
        );
        let ranks = waves.ranks();
        ensure!(
            (1..=MAX_COMBINE_RANKS).contains(&ranks),
            "Ergo partial rank count invalid"
        );
        ensure!(
            stream == self.stream,
            "Ergo exchange stream differs from reserved staging"
        );
        let (rank_regions, row_map) = self.table_views(slot)?;
        let device = self.tables.device;
        device.run(|| {
            waves.land(sent.ticket, stream)?;
            let addresses = waves.partial_reply_addresses(slot)?;
            ensure!(
                addresses.len() == ranks,
                "Ergo partial rank address count differs"
            );
            // Exactly one nonempty partial region; the protocol places it at
            // offset zero. Identity map is required by the E2 combine contract.
            let rank_bytes = addresses
                .iter()
                .flat_map(|a| a.to_ne_bytes())
                .collect::<Vec<_>>();
            let row_bytes = (0..rows as u32)
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>();
            // SAFETY: slot-owned disjoint tables, checked extents and ordered
            // upload. The shared link cannot recycle the slot before consumed.
            unsafe {
                device
                    .library
                    .copy_h2d_reserved(rank_regions, &rank_bytes, stream)?;
                device
                    .library
                    .copy_h2d_reserved(row_map, &row_bytes, stream)?;
            }
            Ok(())
        })?;
        Ok(Landed {
            slot,
            reply,
            rows,
            ranks,
            rank_regions,
            row_map,
        })
    }
    /// Must follow the last combine that reads this slot on `stream`.
    pub(crate) fn consumed(
        &self,
        waves: &mut Waves<'a>,
        landed: Landed,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            stream == self.stream,
            "Ergo exchange consume stream differs"
        );
        self.tables
            .device
            .run(|| waves.consumed(landed.slot, stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{SparkReplyFormat, spark_reply::SparkReplyFormats};
    #[test]
    fn phase_static_protocol_preserves_real_origins_and_rank_extent() -> Result<()> {
        // Protocol-only fixture, not a numerical/reference row oracle: same
        // generated routes and payload encoding used in shared Wave tests.
        let rows = 9usize;
        let origins = (0..rows)
            .map(|i| Origin {
                request: if i == 0 { 11 } else { 12 },
                position: 777 + i as u64,
            })
            .collect::<Vec<_>>();
        let routes = (0..rows * K)
            .map(|i| ExpertProtocolV2RouteEntry {
                row_index: (i / K) as u32,
                expert_id: (i % K) as u32,
                gate_weight: 0.125,
            })
            .collect::<Vec<_>>();
        let wire = bytes::Bytes::from(vec![0; rows * WIRE]);
        for prefill in [
            SparkReplyFormat::Bf16,
            SparkReplyFormat::Nvfp4,
            SparkReplyFormat::I8,
            SparkReplyFormat::Fp8,
        ] {
            for decode in [
                SparkReplyFormat::Bf16,
                SparkReplyFormat::Nvfp4,
                SparkReplyFormat::I8,
                SparkReplyFormat::Fp8,
            ] {
                let policy = ErgoPartialPolicy::from_formats(SparkReplyFormats {
                    prefill: Some(prefill),
                    decode: Some(decode),
                }, cuteafd_loader::families::ergo::NativeSparkFormat::Exl3);
                for (kind, selected) in [
                    (ExpertV2SourceKind::Prefill, prefill),
                    (ExpertV2SourceKind::Decode, decode),
                    (ExpertV2SourceKind::MtpVerify, decode),
                ] {
                    let reply = Reply::spark(policy, kind == ExpertV2SourceKind::Prefill);
                    let req = request(
                        1,
                        17,
                        1,
                        kind,
                        &origins,
                        reply,
                        routes.clone(),
                        wire.clone(),
                    )?;
                    for (r, o) in req.rows.iter().zip(&origins) {
                        assert_eq!(r.source_request_id, o.request);
                        assert_eq!(r.token_position, o.position);
                        assert_eq!(r.source_kind, kind);
                    }
                    let partial = req.partial.as_ref().unwrap();
                    reply.validate_wire(partial, rows)?;
                    assert_eq!(
                        partial.layout(K, H)?.total,
                        rows * K * cuteafd_loader::families::ergo::replies::PartialFormat::from(selected).row_bytes(H)
                    );
                    assert_eq!(ExpertProtocolV2Request::decode(&req.encode()?)?, req);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wave_slot_and_two_local_combine_slots_remain_disjoint_inside_admitted_tables() {
        let unit = 2752usize;
        let total = combine_tables_bytes(unit);
        let span = |(off, len): (usize, usize)| off..(off + len);
        let overlaps = |a: std::ops::Range<usize>, b: std::ops::Range<usize>| {
            a.start < b.end && b.start < a.end
        };
        let remote = [
            span((0, MAX_COMBINE_RANKS * 8)),
            span((3 * MAX_COMBINE_RANKS * 8, unit * 4)),
        ];
        let local0 = [
            span((MAX_COMBINE_RANKS * 8, MAX_COMBINE_RANKS * 8)),
            span((3 * MAX_COMBINE_RANKS * 8 + unit * 4, unit * 4)),
        ];
        let local1 = [
            span((2 * MAX_COMBINE_RANKS * 8, MAX_COMBINE_RANKS * 8)),
            span((3 * MAX_COMBINE_RANKS * 8 + 2 * unit * 4, unit * 4)),
        ];
        for r in remote.iter().chain(&local0).chain(&local1) {
            assert!(r.end <= total, "{r:?} > {total}");
        }
        for a in &remote {
            for b in local0.iter().chain(&local1) {
                assert!(!overlaps(a.clone(), b.clone()), "{a:?} vs {b:?}");
            }
        }
        for a in &local0 {
            for b in &local1 {
                assert!(!overlaps(a.clone(), b.clone()), "{a:?} vs {b:?}");
            }
        }
    }
}
