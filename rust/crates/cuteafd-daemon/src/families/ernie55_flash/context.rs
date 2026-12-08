//! TP2 context attention over parity-owned 256-row physical pages.
use super::{
    StepPhase,
    cache::MlaBatch,
    forward::OrdinaryRank,
    graphs::{Key, Section},
};
use crate::shared::peer_split::PeerExchange;
use anyhow::{Context, Result, ensure};
use crate::shared::bms_seal::PrefillSealer;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, peer_exchange::PeerPlane};
use cuteafd_loader::families::ernie55_flash::execution::PairTransportAdmission;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

type Rank<'r, 'w, 'a> = OrdinaryRank<'r, 'w, 'a>;

/// All payloads have dedicated context addresses. Only the monotonically
/// sequenced signal is shared with other sections on these same two streams.
const FLAG: usize = PairTransportAdmission::VHA;

fn plane(source: Buffer, destination: Buffer, bytes: usize) -> Result<PeerPlane> {
    ensure!(
        bytes <= source.bytes
            && bytes <= destination.bytes
            && source.device_id != destination.device_id,
        "ERNIE context transfer bounds"
    );
    Ok(PeerPlane {
        destination: destination.ptr,
        source: source.ptr,
        rows: 1,
        row_bytes: bytes as u64,
        source_pitch: bytes as u64,
        destination_pitch: bytes as u64,
    })
}

/// On BMS pages the owner also writes each row's record into its page's parity bank and stages
/// its open-page rows (`CacheRank::bms_open_write_split`, after the release handshake, like the
/// scatter), and a prefill unit seals the pages it completes on the owner (`seals`): before the
/// gather, and the call's final page after attention. The owner is the only rank whose prefill
/// attention reads the layer, on this same stream; the peer reads its bank only in decode
/// partials, after this layer's exchange.
///
/// # Safety
/// Owner projections and each rank's preceding graph are queued. All banks,
/// dedicated peer destinations and streams must survive through delta handoff.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn attend(
    layer: usize,
    ordinal: usize,
    owner: usize,
    ranks: &[Rank<'_, '_, '_>; 2],
    peer: &PeerExchange<'_>,
    rows: usize,
    width: usize,
    stride: usize,
    prefill: Option<&MlaBatch>,
    seals: &PrefillSealer,
    capture: bool,
) -> Result<Buffer> {
    let other = 1 - owner;
    let o = &ranks[owner];
    let s = |n| o.section.buffer(n);
    let banks = [
        ranks[0].cache.mla_banks(ordinal)?,
        ranks[1].cache.mla_banks(ordinal)?,
    ];
    let native = o.forward.mla_native();
    let bms = o.cache.mla_format().is_bms();
    ensure!(!bms || prefill.is_some() || seals.is_empty(), "ERNIE context decode never seals in the forward");
    // A BMS record is written by the open-page writer below: the scatter moves the index keys
    // alone (it copies `mla_record_bytes` bytes per row, none at 0).
    let record_bytes = if bms { 0 } else { i32::try_from(o.cache.mla_format().record_bytes())? };
    let n = i32::try_from(rows)?;
    // Release remote addresses after previous readers, before the owner
    // scatters new rows or publishes a query into the peer's context window.
    peer.signal(other, FLAG)?;
    peer.wait(owner, FLAG)?;
    unsafe {
        native.launch_context(
            "ernie55_context_scatter",
            [
                s("packed_mla")?,
                s("packed_index")?,
                s("slots")?,
                banks[0].0,
                banks[1].0,
                banks[0].1,
                banks[1].1,
            ],
            &[n, record_bytes],
            o.section.stream(),
        )?;
        if bms {
            o.cache.bms_open_write_split(ordinal, [s("bms_latent")?, s("bms_rope")?, s("bms_slots")?, s("staging_slots")?],
                rows, o.section.stream())?;
        }
    }
    let latent = if let Some(batch) = prefill {
        let sealer = || o.cache.bms_sealer().context("ERNIE BMS context seal without a bound sealer");
        if !seals.is_empty() { seals.before_attention(sealer()?, ordinal)?; }
        let latent = unsafe { staged_prefill(layer, o, banks, batch)? };
        if !seals.is_empty() { seals.after_attention(sealer()?, ordinal)?; }
        latent
    } else {
        ensure!(rows <= native.decode_rows(), "ERNIE context decode exceeds native wave");
        unsafe {
            decode(owner, ranks, peer, banks, rows, width, stride)?;
        }
        s("merged")?
    };
    let delta = o.b("delta")?;
    let phase = StepPhase::from_prefill(prefill.is_some());
    let finish = || unsafe {
        if prefill.is_none() {
            let local = (s("latent")?, s("lse")?);
            let remote = (s("peer_latent")?, s("peer_lse")?);
            let (a, b) = if owner == 0 {
                (local, remote)
            } else {
                (remote, local)
            };
            let sink = o.forward.weights.tensor(&format!(
                "model.layers.{layer}.self_attn.core_attention.softmax_offset.f32"
            ))?;
            let combine = native.context_decode_name("ernie55_context_combine");
            native.launch_context(
                &combine,
                [a.0, a.1, b.0, b.1, sink, s("merged")?],
                &[n],
                o.section.stream(),
            )?;
        }
        o.forward
            .mla_finish(layer, rows, phase, latent, delta, o.section, o.scratch)
    };
    if capture {
        unsafe {
            o.graphs
                .run(Key::new(layer, rows, Section::MlaPost, false), finish)?;
        }
    } else {
        finish()?;
    }
    Ok(delta)
}

unsafe fn decode(
    owner: usize,
    ranks: &[Rank<'_, '_, '_>; 2],
    peer: &PeerExchange<'_>,
    banks: [(Buffer, Buffer); 2],
    rows: usize,
    width: usize,
    stride: usize,
) -> Result<()> {
    let other = 1 - owner;
    let o = &ranks[owner];
    let source = |n| o.section.buffer(n);
    let remote = |n| ranks[other].section.buffer(n);
    let width = i32::try_from(width)?;
    let stride = i32::try_from(stride)?;
    let n = i32::try_from(rows)?;
    peer.push_planes(
        owner,
        FLAG,
        &[
            plane(source("query")?, remote("peer_query")?, rows * 64 * 576 * 2)?,
            plane(
                source("index_query")?,
                remote("peer_index_query")?,
                rows * 64 * 128 * 2,
            )?,
            plane(
                source("index_weights")?,
                remote("peer_index_weights")?,
                rows * 64 * 4,
            )?,
        ],
    )?;
    peer.wait(other, FLAG)?;
    let score_name = o.forward.mla_native().context_decode_name("ernie55_context_score");
    let fold_name = o.forward.mla_native().context_decode_name("ernie55_context_fold");
    let partition_name = o.forward.mla_native().context_decode_name("ernie55_context_partition");
    for offset in (0..width).step_by(8192) {
        if offset != 0 {
            // Release the four score planes after the previous carry/refinement.
            peer.signal(owner, FLAG)?;
            peer.wait(other, FLAG)?;
        }
        for (rank, r) in ranks.iter().enumerate() {
            let b = |n| r.section.buffer(n);
            let (query, weights) = if rank == owner {
                (source("index_query")?, source("index_weights")?)
            } else {
                (b("peer_index_query")?, b("peer_index_weights")?)
            };
            unsafe {
                r.forward.mla_native().launch_context(
                    &score_name,
                    [
                        query,
                        weights,
                        banks[rank].1,
                        b("positions")?,
                        b("sequence_ids")?,
                        b("pages")?,
                        source("logits")?,
                        source("tile_bounds")?,
                        source("values_alt")?,
                        source("indices_alt")?,
                        source("selected")?,
                        source("prefix")?,
                    ],
                    &[n, width, stride, offset, rank as i32],
                    r.section.stream(),
                )?;
            }
        }
        peer.signal(other, FLAG)?;
        peer.wait(owner, FLAG)?;
        unsafe {
            o.forward.mla_native().launch_context(
                &fold_name,
                [
                    source("index_query")?,
                    source("index_weights")?,
                    banks[0].1,
                    banks[1].1,
                    source("positions")?,
                    source("sequence_ids")?,
                    source("pages")?,
                    source("logits")?,
                    source("tile_bounds")?,
                    source("prefix")?,
                    source("values")?,
                    source("indices")?,
                    source("values_alt")?,
                    source("indices_alt")?,
                    source("selected")?,
                    source("lengths")?,
                ],
                &[n, width, stride, offset],
                o.section.stream(),
            )?;
        }
    }
    let lists = [
        ranks[0].section.buffer("local_selected")?,
        ranks[1].section.buffer("local_selected")?,
    ];
    let lengths = [
        ranks[0].section.buffer("local_lengths")?,
        ranks[1].section.buffer("local_lengths")?,
    ];
    unsafe {
        o.forward.mla_native().launch_context(
            &partition_name,
            [
                source("selected")?,
                source("lengths")?,
                lists[0],
                lengths[0],
                lists[1],
                lengths[1],
            ],
            &[n],
            o.section.stream(),
        )?;
    }
    peer.signal(owner, FLAG)?;
    peer.wait(other, FLAG)?;
    for (rank, r) in ranks.iter().enumerate() {
        let query = if rank == owner {
            source("query")?
        } else {
            remote("peer_query")?
        };
        let b = |n| r.section.buffer(n);
        // Native partial is one kernel at short lengths. Capture the merge and
        // owner projections together after the real rank join.
        unsafe {
            r.forward.mla_native().launch_context(
                r.forward.mla_native().partial_decode_name(),
                [
                    query,
                    banks[rank].0,
                    lists[rank],
                    lengths[rank],
                    b("latent")?,
                    b("lse")?,
                    b("attn_scratch")?,
                ],
                &[n],
                r.section.stream(),
            )?;
        }
    }
    peer.push_planes(
        other,
        FLAG,
        &[
            plane(
                remote("latent")?,
                source("peer_latent")?,
                rows * 64 * 512 * 2,
            )?,
            plane(remote("lse")?, source("peer_lse")?, rows * 64 * 4)?,
        ],
    )?;
    peer.wait(owner, FLAG)
}

#[derive(Debug)]
struct Gather {
    pages: Vec<i32>,
    table: Vec<i32>,
    rows: Range<usize>,
}

/// A single sequence fits the staging extent. Several continued members
/// can jointly exceed it. Keep their original native launch shape and join
/// only their active output rows. Inactive rows see valid initialized page 0.
fn gathers(batch: &MlaBatch, capacity: usize) -> Result<Vec<Gather>> {
    let stride = batch.table_stride;
    ensure!(
        capacity > 0 && stride > 0 && batch.pages.len().is_multiple_of(stride),
        "ERNIE context gather geometry"
    );
    let members = batch.pages.len() / stride;
    let mut out = Vec::new();
    let mut first = 0;
    let mut row_start = 0;
    while first < members {
        let mut ids = HashMap::new();
        let mut pages = Vec::new();
        let mut table = vec![0; batch.pages.len()];
        let mut end = first;
        while end < members {
            let index = end * stride;
            let member = &batch.pages[index..index + stride];
            let extra: HashSet<_> = member
                .iter()
                .copied()
                .filter(|p| *p >= 0 && !ids.contains_key(p))
                .collect();
            if ids.len() + extra.len() > capacity {
                break;
            }
            for (offset, &page) in member.iter().enumerate().filter(|(_, p)| **p >= 0) {
                let local = *ids.entry(page).or_insert_with(|| {
                    pages.push(page);
                    (pages.len() - 1) as i32
                });
                table[index + offset] = local;
            }
            end += 1;
        }
        ensure!(
            end > first && !pages.is_empty(),
            "ERNIE member exceeds context staging extent"
        );
        let row_end = batch.sequence_ids.partition_point(|&seq| seq < end as i32);
        ensure!(
            row_end > row_start,
            "ERNIE context staging has empty member rows"
        );
        out.push(Gather {
            pages,
            table,
            rows: row_start..row_end,
        });
        first = end;
        row_start = row_end;
    }
    ensure!(
        row_start == batch.positions.len(),
        "ERNIE context staging row coverage"
    );
    Ok(out)
}

unsafe fn staged_prefill(
    layer: usize,
    o: &Rank<'_, '_, '_>,
    banks: [(Buffer, Buffer); 2],
    batch: &MlaBatch,
) -> Result<Buffer> {
    use crate::families::hy4_common::weights::slice_buf;
    let rows = batch.positions.len();
    let stream = o.section.stream();
    let b = |name| o.section.buffer(name);
    let native = o.forward.mla_native();
    let stride = o.cache.mla_format().record_bytes();
    let groups = gathers(batch, o.section.context().div_ceil(256))?;
    let single = groups.len() == 1;
    for gather in groups {
        o.section
            .upload_context_table("gather_pages", &gather.pages)?;
        o.section.upload_context_table("pages", &gather.table)?;
        unsafe {
            let operands = [banks[0].0, banks[1].0, banks[0].1, banks[1].1, b("gather_pages")?, b("staged_mla")?,
                b("staged_index")?];
            let pages = i32::try_from(gather.pages.len())?;
            if o.cache.mla_format().is_bms() {
                // Whole 256-row units: four BMS pages with their headers, and 256 index keys.
                native.launch_context(&native.gather_name, operands, &[pages], stream)?;
            } else {
                native.launch_context(&native.gather_name, operands, &[pages, i32::try_from(stride)?], stream)?;
            }
            o.forward.mla_select_from(
                b("staged_index")?,
                rows,
                StepPhase::Prefill,
                batch.width,
                batch.table_stride,
                o.section,
            )?;
            o.forward
                .mla_attend_from(layer, b("staged_mla")?, rows, StepPhase::Prefill, o.section)?;
            if single {
                return b("latent");
            }
            let pitch = 64 * 512 * 2;
            let offset = gather.rows.start * pitch;
            let bytes = gather.rows.len() * pitch;
            stream.device.library.copy_d2d_async(
                slice_buf(b("merged")?, offset, bytes)?,
                slice_buf(b("latent")?, offset, bytes)?,
                bytes,
                stream.raw,
            )?;
        }
    }
    b("merged")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ernie55_flash::cache::{HcaBatch, Span};

    #[test]
    fn staging_reindexes_recycled_pages_and_splits_only_between_members() -> Result<()> {
        let batch = HcaBatch::new(
            &[
                Span {
                    slot: 0,
                    start: 510,
                    rows: 3,
                    pages: &[16, 9, 12],
                },
                Span {
                    slot: 1,
                    start: 255,
                    rows: 2,
                    pages: &[16, 7],
                },
                Span {
                    slot: 2,
                    start: 511,
                    rows: 2,
                    pages: &[20, 15, 30],
                },
            ],
            3,
            4,
        )?;
        let mla = MlaBatch::from_hca(&batch, 32, 1024)?;
        let plan = gathers(&mla, 4)?;
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].pages, [16, 9, 12, 7]);
        assert_eq!(plan[0].rows, 0..5);
        assert_eq!(plan[0].table, [0, 1, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0]);
        assert_eq!(plan[1].pages, [20, 15, 30]);
        assert_eq!(plan[1].rows, 5..7);
        assert_eq!(plan[1].table, [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0]);
        assert!(gathers(&mla, 2).is_err());
        Ok(())
    }
}
