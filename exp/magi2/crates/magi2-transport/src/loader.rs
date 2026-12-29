//! Mount and SparkNest consume the same validated physical half-part ranges.
use crate::driver::Allocation;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{
    memory_ledger::Tag,
    push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES},
    NativeLibrary as Native,
};
use cuteafd_loader_io::expert_reader::{ExpertReader, ReadExtent};
use cuteafd_loader_placement::push_load::{
    self as push,
    builder::{Builder, Destination, Source},
    proto::{Event, RankSpec},
    slot,
};
use magi2_core::{
    config::{shard_filename, DOWN_SCALES_HEAD_BYTES, GATE_UP_SCALES_HEAD_BYTES},
    extent_plan::{plan_routed_and_router_extents, OffsetSource},
    parse_header_from_path, validate_checkpoint_dir, ArenaKind, DeviceRank, HeadAssignment,
    MagiMoeV1Descriptor as Descriptor, MagiMoeV1HeadRecord as Head, MagiMoeV1RowSpan,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
};

#[derive(Copy, Clone, Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Load {
    Mount,
    Push,
    Auto,
}

#[derive(Default)]
struct Coverage(BTreeMap<u64, u64>);
impl Coverage {
    fn insert(&mut self, mut start: u64, len: u64, total: u64) -> Result<()> {
        let mut end = start.checked_add(len).context("range overflow")?;
        ensure!(start < end && end <= total, "out of arena");
        if let Some((&a, &b)) = self.0.range(..=start).next_back() {
            ensure!(b <= start, "overlapping delivery");
            if b == start {
                self.0.remove(&a);
                start = a;
            }
        }
        if let Some((&a, &b)) = self.0.range(start..).next() {
            ensure!(end <= a, "overlapping delivery");
            if a == end {
                self.0.remove(&a);
                end = b;
            }
        }
        self.0.insert(start, end);
        Ok(())
    }
    fn complete(&self, total: u64) -> Result<()> {
        ensure!(
            self.0.len() == 1 && self.0.get(&0) == Some(&total),
            "incomplete arena coverage"
        );
        Ok(())
    }
}

struct Range {
    src: Source,
    dst: u64,
    layer: u16,
}
struct Image {
    ranges: Vec<Range>,
    bytes: u64,
    scales: BTreeMap<u64, u64>,
}
impl Image {
    fn upload(
        &self,
        arena: &Allocation<'_>,
        coverage: &mut Coverage,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        coverage.insert(offset, data.len() as u64, self.bytes)?;
        let end = offset + data.len() as u64;
        for (&start, &stop) in self.scales.range(..end).rev() {
            if stop <= offset {
                break;
            }
            let bytes =
                &data[(start.saturating_sub(offset)) as usize..(stop.min(end) - offset) as usize];
            ensure!(
                bytes.iter().all(|&v| v < 127),
                "invalid E4M3 scale at {start}"
            );
        }
        arena
            .0
            .copy_h2d(arena.view(offset.try_into()?, data.len())?, data)
    }

    fn mount(&self, arena: &Allocation<'_>, owner: usize) -> Result<()> {
        let reader = ExpertReader::default();
        let mut seen = Coverage::default();
        let mut buf = vec![0u8; 128 << 20];
        for layer in push::rank_load_order(36, owner) {
            for r in self.ranges.iter().filter(|r| r.layer == layer as u16 + 2) {
                let file = reader.open(&r.src.path)?;
                let mut cursor = 0;
                while cursor < r.src.bytes {
                    let n = buf.len().min((r.src.bytes - cursor).try_into()?);
                    reader
                        .read_extents(vec![ReadExtent {
                            file: &file,
                            offset: r.src.offset + cursor,
                            destination: &mut buf[..n],
                        }])
                        .map_err(|e| e.error)?;
                    self.upload(arena, &mut seen, r.dst + cursor, &buf[..n])?;
                    cursor += n as u64;
                }
            }
        }
        seen.complete(self.bytes)
    }

    fn push(&self, arena: &Allocation<'_>, path: &Path, client: &push::PushClient) -> Result<()> {
        // A worker is the coordinator and sole recipient for its disjoint rank image.
        // Socket credentials and mappings never cross the control plane.
        let (root, host) = push::namespace(path)?;
        let mut builder = Builder::new(&root, vec![self.bytes]);
        for r in &self.ranges {
            builder.contiguous(
                &r.src,
                0,
                r.src.bytes,
                Destination {
                    rank: 0,
                    offset: r.dst,
                    bytes: r.src.bytes,
                },
            )?;
        }
        let checked = builder.finish()?;
        let mut group = client.create_owned(
            vec![RankSpec {
                rank: 0,
                host,
                arena_bytes: self.bytes,
            }],
            checked.plan,
        )?;
        let creds = group.credentials(0).context("missing rank")?;
        let ring = RegisteredRing::new(
            arena.0,
            DEFAULT_SLOTS,
            DEFAULT_SLOT_BYTES,
            Tag::staging("magi2/weight-ring"),
        )?;
        let rank = client.join(push::JoinArgs {
            group: creds.group,
            token: creds.token,
            rank: creds.rank,
            ring_fd: ring.fd().as_raw_fd(),
            slots: ring.slots().try_into()?,
            slot_bytes: ring.slot_bytes().try_into()?,
        })?;
        group.start()?;
        let mut seen = Coverage::default();
        loop {
            match rank.next()? {
                Event::Done => break,
                Event::Progress { .. } => {}
                Event::Filled { slot: index, len } => {
                    // SAFETY: Filled grants exclusive ownership through synchronous upload.
                    let data = unsafe { ring.slot(index, len)? };
                    let parsed = slot::parse(data, self.bytes)?;
                    let mut pos = 0usize;
                    for (offset, n) in slot::Fragments::new(data, parsed) {
                        let end = pos.checked_add(n as usize).context("fragment overflow")?;
                        self.upload(
                            arena,
                            &mut seen,
                            offset,
                            data.get(pos..end).context("bad fragment")?,
                        )?;
                        pos = end;
                    }
                    rank.release(index)?;
                }
                _ => bail!("invalid push event"),
            }
        }
        while !matches!(group.next()?, Event::Done) {}
        seen.complete(self.bytes)
    }
}

pub struct Weights<'a> {
    arena: Allocation<'a>,
    heads: BTreeMap<u16, Vec<Head>>,
    pub mask: u16,
    pub header_digest: String,
    pub loaded_by: Load,
}
impl<'a> Weights<'a> {
    pub fn load(
        lib: &'a Native,
        path: &Path,
        assignment: &HeadAssignment,
        owner: u8,
        mode: Load,
    ) -> Result<Self> {
        let path: PathBuf = path.canonicalize()?;
        let checkpoint = validate_checkpoint_dir(&path, false)?;
        ensure!(
            checkpoint.missing_shards.is_empty() && checkpoint.validated_shards.len() == 37,
            "incomplete checkpoint"
        );
        let header_digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&checkpoint.validated_shards)?)
        );
        let mut headers = BTreeMap::new();
        for idx in 1..=37 {
            headers.insert(
                idx,
                parse_header_from_path(&path.join(shard_filename(idx)))?,
            );
        }
        let plan = plan_routed_and_router_extents(assignment, OffsetSource::Headers(&headers))?;
        let rank = DeviceRank::Spark(owner);
        let summary = plan.rank_summaries.get(&rank).context("missing owner")?;
        ensure!(summary.head_mask != 0, "empty owner");
        let router = summary.expert_arena_bytes;
        let bytes = router
            .checked_add(summary.router_arena_bytes)
            .context("arena overflow")?;
        let mut image = Image {
            ranges: Vec::new(),
            bytes,
            scales: BTreeMap::new(),
        };
        let mut planned = Coverage::default();
        for e in plan.extents.iter().filter(|e| e.rank == rank) {
            let base = match e.arena_kind {
                ArenaKind::SparkExperts => 0,
                ArenaKind::SparkRouters => router,
                _ => bail!("wrong arena"),
            };
            let dst = base.checked_add(e.arena_offset).context("overflow")?;
            planned.insert(dst, e.byte_len, bytes)?;
            let src = Source {
                path: path.join(&e.shard_name),
                offset: e.file_offset,
                bytes: e.byte_len,
            };
            ensure!(
                src.offset
                    .checked_add(src.bytes)
                    .context("file range overflow")?
                    <= src.path.metadata()?.len(),
                "truncated shard"
            );
            image.ranges.push(Range {
                src,
                dst,
                layer: e.layer_idx,
            });
        }
        planned.complete(bytes)?;
        let arena = Allocation::new(
            lib,
            bytes.try_into()?,
            Tag::experts("magi2/experts-and-routers"),
        )?;
        let start = arena.1.ptr as u64;
        let mut heads = BTreeMap::<u16, Vec<Head>>::new();
        for h in plan.head_layouts.iter().filter(|h| h.rank == rank) {
            image.scales.insert(
                h.w_gate_up_scales_offset,
                h.w_gate_up_scales_offset + GATE_UP_SCALES_HEAD_BYTES,
            );
            image.scales.insert(
                h.w_down_scales_offset,
                h.w_down_scales_offset + DOWN_SCALES_HEAD_BYTES,
            );
            heads
                .entry(h.layer_idx)
                .or_default()
                .push(Head::with_fixed_strides(
                    h.global_head_id.into(),
                    start + h.w_gate_up_qweight_offset,
                    start + h.w_gate_up_scales_offset,
                    start + h.w_down_qweight_offset,
                    start + h.w_down_scales_offset,
                    start + router + h.router_weight_offset,
                    start + router + h.router_bias_offset,
                ));
        }
        let mount = || image.mount(&arena, owner as usize).map(|_| Load::Mount);
        let loaded_by = match mode {
            Load::Mount => mount()?,
            Load::Push => {
                image.push(&arena, &path, &push::PushClient::default())?;
                Load::Push
            }
            Load::Auto => {
                let files: Vec<_> = image.ranges.iter().map(|r| &r.src.path).collect();
                push::load_group(
                    &files,
                    |c| {
                        image
                            .push(&arena, &path, c)
                            .map(|_| Load::Push)
                            .map_err(std::io::Error::other)
                    },
                    mount,
                )?
                .value
            }
        };
        Ok(Self {
            arena,
            heads,
            mask: summary.head_mask,
            header_digest,
            loaded_by,
        })
    }
    /// Diagnostic readback before any work is issued. Compare full physical
    /// images between mount and push, including both router planes.
    pub fn digest(&self) -> Result<String> {
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 16 << 20];
        for offset in (0..self.arena.1.bytes).step_by(buf.len()) {
            let n = buf.len().min(self.arena.1.bytes - offset);
            self.arena
                .0
                .copy_d2h_quiescent(&mut buf[..n], self.arena.view(offset, n)?)?;
            hash.update(&buf[..n]);
        }
        Ok(format!("{:x}", hash.finalize()))
    }
    pub(crate) fn descriptor(&self, layer: u16, spans: &[MagiMoeV1RowSpan]) -> Result<Descriptor> {
        let heads = self.heads.get(&layer).context("missing layer")?;
        ensure!(
            (1..=2).contains(&spans.len()) && heads.len() <= 16,
            "bad geometry"
        );
        let mut desc = Descriptor {
            layer_idx: layer,
            active_head_count: heads.len() as u8,
            span_count: spans.len() as u8,
            head_mask: self.mask,
            ..Default::default()
        };
        desc.spans[..spans.len()].copy_from_slice(spans);
        desc.heads[..heads.len()].copy_from_slice(heads);
        Ok(desc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_reordered_and_duplicate_fragments() {
        let mut c = Coverage::default();
        c.insert(4, 4, 12).unwrap();
        c.insert(0, 4, 12).unwrap();
        assert!(c.complete(12).is_err());
        assert!(c.insert(2, 5, 12).is_err());
        assert!(c.insert(8, 5, 12).is_err());
        assert!(c.insert(u64::MAX, 2, 12).is_err());
        c.insert(8, 4, 12).unwrap();
        c.complete(12).unwrap();
    }
}
