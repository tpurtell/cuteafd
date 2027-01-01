//! The Sparks' side of expert swaps for the V4.1 paging tests (#1580): a checkpoint whose watched experts hold bytes of
//! their own, the Sparks' shares of them behind the real ring protocol, and what the card holds of an expert.
use super::expert_paging_tests::SPARKS;
use crate::shared::{
    experts::{
        cache::{build_fitq2_spark_export_spec, Fitq2LayerDeviceTarget, PullTransportClient},
        exl3::fitq2::residency_for_fitq2_layer,
        pull::{Link, Op, Stamps},
        pull_ring::{Catalog, Copier, Producer, ARENA, BATCH, EPOCH, HEAD_WORDS, ORDERS, PIECE, RING, STATUS},
        pull_transport::{AreaMemory, PullTransport},
    },
    fitq2_staging::{stage_routed_layer, Fitq2ArenaSink},
    memory::{device::{Allocation, Device}, TEST},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_io::formats::{exl3_storage::fitq_srow_header_bytes, fitq2::fitq2_marker_tile_bytes};
use cuteafd_loader_placement::{
    families::deepseek_v41::v41_catalog::fitq2::routed_view,
    formats::fitq2::{plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder, RoutedLayerStaging},
    plan::checkpoint::CheckpointView,
    V41Exl3Layer,
};
use std::{
    collections::BTreeMap,
    hash::Hasher,
    os::unix::fs::FileExt,
    path::Path,
    sync::atomic::{AtomicU64, Ordering::{Acquire, Release}},
};

/// Per partial layer, the experts whose bytes the tests look at: residents that stay, residents `on` starts without, and
/// experts that only the Sparks hold, among them those that the whole passes of `expert_paging_pass_tests` ask for. The passes of two
/// cards split layer 30 in place of layer 2, for they need one of GPU 1.
pub(super) const WATCHED: [(usize, [usize; 14]); 3] =
    [(1, [0, 1, 2, 3, 8, 9, 10, 11, 100, 101, 102, 103, 300, 301]), (2, LATER), (30, LATER)];
const LATER: [usize; 14] = [0, 1, 10, 11, 12, 13, 18, 19, 200, 201, 202, 203, 300, 301];

fn prefix(layer: usize) -> String { format!("layers.{layer}.ffn") }

/// Gives every watched expert tiles, scales and signs of its own; the rest of the checkpoint stays zero.
pub(super) fn write_watched(snap: &Path) -> Result<()> {
    let view = routed_view(snap)?;
    for (layer, experts) in WATCHED {
        let plan = plan_partial_routed_layer_staging(&view, &prefix(layer), 1, 0, false, false, ExpertTileOrder::InputMajor, &experts)?;
        for projection in &plan.projections {
            for (at, part) in [&projection.weights_part, &projection.s_row_part, &projection.out_signs_part, &projection.in_signs_part].into_iter().enumerate() {
                // The input signs of gate and up belong to the layer: every expert writes the same ones.
                let owner = if at == 3 { part.byte_offset } else { (layer << 32 | projection.expert << 8 | at) as u64 ^ part.byte_offset << 20 };
                let mut state = owner | 1;
                let mut bytes = Vec::with_capacity(part.byte_length as usize);
                while bytes.len() < part.byte_length as usize {
                    state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0x2545_f491_4f6c_dd1d);
                    // Scales are positive finite floats.
                    let word = if at == 1 { 0x3f00_0000_3f00_0000 | (state >> 9 & 0x003f_ffff_003f_ffff) } else { state };
                    bytes.extend_from_slice(&word.to_le_bytes());
                }
                bytes.truncate(part.byte_length as usize);
                std::fs::OpenOptions::new().write(true).open(snap.join(&part.shard))?.write_all_at(&bytes, part.byte_offset)?;
            }
        }
    }
    Ok(())
}

/// What a staging pass wrote, by view.
#[derive(Default)]
struct Staged(BTreeMap<String, Vec<(usize, Vec<u8>)>>);
impl Fitq2ArenaSink for Staged {
    fn write_view(&mut self, view: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        self.0.entry(view.to_owned()).or_default().push((offset, bytes.to_vec()));
        Ok(())
    }
    fn zero_view(&mut self, _: &str, _: usize, _: usize) -> Result<()> { Ok(()) }
}
impl Staged {
    fn of(view: &CheckpointView, mut plan: RoutedLayerStaging, experts: &[usize]) -> Result<Self> {
        plan.projections.retain(|projection| experts.contains(&projection.expert));
        let mut staged = Self::default();
        stage_routed_layer(view.snapshot(), &plan, &mut staged)?;
        Ok(staged)
    }
    fn bytes(&self, view: &str, offset: usize, len: usize) -> Result<Vec<u8>> {
        let (mut out, mut written) = (vec![0; len], 0);
        for (at, bytes) in self.0.get(view).with_context(|| format!("nothing staged in {view}"))? {
            let (from, to) = (offset.max(*at), (offset + len).min(at + bytes.len()));
            if from < to {
                out[from - offset..to - offset].copy_from_slice(&bytes[from - at..to - at]);
                written += to - from;
            }
        }
        ensure!(written == len, "{view}: {written} of {len} B staged at {offset}");
        Ok(out)
    }
}

/// Where a layer's tables on the card say that an expert lies.
struct Tables<'t> { map: &'t [i32], tiers: &'t [usize], counts: &'t [[usize; 3]], hidden: usize, intermediate: usize }
impl Tables<'_> {
    /// A digest of everything the card's kernel reads for `expert`; `None` when the tables do not hold it.
    fn digest(&self, expert: usize, read: &dyn Fn(&str, usize, usize) -> Result<Vec<u8>>) -> Result<Option<u64>> {
        let experts = self.map.len() / 3;
        let [gate, up, down] = [0, 1, 2].map(|row| self.map[row * experts + expert]);
        if down < 0 { return Ok(None); }
        ensure!(gate == up && up >= 0, "expert {expert}: gate {gate}, up {up}, down {down}");
        let slot = |word: i32| ((word >> 9) as usize, (word & 511) as usize);
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        for (word, first, view, columns) in [(gate, 0, "w13", self.intermediate), (up, 1, "w13", self.intermediate), (down, 0, "w2", self.hidden)] {
            let (tier, local) = slot(word);
            let at = first * self.counts[tier][0] + local;
            let tiles = self.hidden / 16 * (self.intermediate / 16) * fitq2_marker_tile_bytes(self.tiers[tier] as u32).context("tier")?;
            digest.write(&read(&format!("tier{tier}_{view}"), at * tiles, tiles)?);
            digest.write(&read(&format!("tier{tier}_{view}_srow"), fitq_srow_header_bytes(self.tiers[tier]) + at * columns * 4, columns * 4)?);
        }
        for view in ["gate_suh", "up_suh", "down_svh"] { digest.write(&read(view, expert * self.hidden * 2, self.hidden * 2)?); }
        digest.write(&read("intermediate_rotations", expert * self.intermediate * 6, self.intermediate * 6)?);
        Ok(Some(digest.finish()))
    }
}

/// The digest of every watched expert as a card that loads it at the start holds it, by (layer, digest).
pub(super) fn loaded_from_disk(view: &CheckpointView) -> Result<BTreeMap<(usize, u64), u32>> { half_from_disk(view, 1, 0) }

/// [`loaded_from_disk`] on card `rank` of `world`, which holds its part of every expert.
pub(super) fn half_from_disk(view: &CheckpointView, world: usize, rank: usize) -> Result<BTreeMap<(usize, u64), u32>> {
    let mut found = BTreeMap::new();
    for (layer, experts) in WATCHED {
        let plan = plan_partial_routed_layer_staging(view, &prefix(layer), world, rank, false, false, ExpertTileOrder::InputMajor, &experts)?;
        let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), &plan)?;
        let (map, hidden, intermediate) = (plan.descriptor_map.clone(), plan.hidden, plan.local_intermediate);
        let staged = Staged::of(view, plan, &experts)?;
        let tables = Tables { map: &map, tiers: &layout.tiers, counts: &layout.projection_counts, hidden, intermediate };
        for expert in experts {
            let digest = tables.digest(expert, &|view, offset, len| staged.bytes(view, offset, len))?.context("a watched expert is not resident")?;
            ensure!(found.insert((layer, digest), expert as u32).is_none(), "two experts of layer {layer} hold the same bytes");
        }
    }
    Ok(found)
}

/// The digest of what the card holds of `expert` now; `None` when its tables do not name it.
pub(super) fn on_the_card(library: &NativeLibrary, target: &Fitq2LayerDeviceTarget, expert: usize) -> Result<Option<u64>> {
    let read = |buffer: CuteafdDeviceBuffer, offset: usize, len: usize| -> Result<Vec<u8>> {
        ensure!(offset + len <= buffer.bytes, "{len} B at {offset} of {}", buffer.bytes);
        let mut bytes = vec![0; len];
        library.copy_d2h_quiescent(&mut bytes, CuteafdDeviceBuffer { ptr: buffer.ptr.wrapping_byte_add(offset), bytes: len, ..buffer })?;
        Ok(bytes)
    };
    let map = read(target.descriptor_map, 0, target.experts * 12)?.chunks_exact(4).map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>();
    let tables = Tables { map: &map, tiers: &target.tiers, counts: &target.projection_counts, hidden: target.hidden, intermediate: target.local_intermediate };
    tables.digest(expert, &|view, offset, len| {
        let tier = |views: &[CuteafdDeviceBuffer]| views[view[4..5].parse::<usize>().unwrap()];
        let buffer = match view {
            "gate_suh" => target.gate_suh.context("no gate signs")?,
            "up_suh" => target.up_suh,
            "down_svh" => target.down_svh,
            "intermediate_rotations" => target.intermediate_rotations,
            view if view.ends_with("_w13") => tier(&target.tier_w13),
            view if view.ends_with("_w2") => tier(&target.tier_w2),
            view if view.ends_with("_w13_srow") => tier(&target.tier_w13_srow),
            _ => tier(&target.tier_w2_srow),
        };
        read(buffer, offset, len)
    })
}

/// The export arena of one Spark.
struct Ring(Vec<AtomicU64>);
impl Ring {
    fn base(&self) -> *mut u8 { self.0.as_ptr() as *mut u8 }
    fn word(&self, page: usize, index: usize) -> &AtomicU64 { &self.0[page / 8 + index] }
}
/// Copies a Spark's shares into its ring.
struct Shares { ring: *mut u8, shares: BTreeMap<(u32, u32), Vec<u8>> }
// SAFETY: `ring` points into the `Ring` beside it in `Sparks`.
unsafe impl Send for Shares {}
impl Copier for Shares {
    fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()> {
        ensure!(to + bytes <= RING, "copy past the ring");
        let share = self.shares.get(&(layer, expert)).with_context(|| format!("expert {expert} of layer {layer} is not watched"))?;
        // SAFETY: inside the ring, which nothing reads before `done`.
        unsafe { std::ptr::copy_nonoverlapping(share[from..from + bytes].as_ptr(), self.ring.add(to), bytes); }
        Ok(())
    }
    fn mark(&mut self) -> Result<()> { Ok(()) }
    fn done(&mut self) -> Result<bool> { Ok(true) }
}
/// The Sparks as the card's pull thread reaches them.
struct Sparks { ranks: Vec<(Producer<Shares>, Ring)>, heads: Vec<Vec<u64>>, areas: Vec<(*mut u8, usize)> }
// SAFETY: the producers point into the rings beside them, and the `areas` stay allocated until the transport has joined its thread.
unsafe impl Send for Sparks {}
impl Link for Sparks {
    fn ranks(&self) -> usize { self.ranks.len() }
    fn start(&mut self, rank: usize, op: Op, _: u8) -> Result<bool> {
        let (producer, ring) = &mut self.ranks[rank];
        if let Op::Write { index, words, count } = op {
            for i in 0..count { ring.word(ORDERS, index + i).store(words[i], Release); }
        }
        match op {
            Op::Data { slot, bytes, offset, card } => {
                let (offset, area) = (usize::try_from(offset)?, self.areas[usize::from(card)]);
                ensure!(offset + bytes <= area.1, "a pull past the card's area");
                // SAFETY: both ranges are in bounds; the ring's slot is complete once the card asks for it.
                unsafe { std::ptr::copy_nonoverlapping(ring.base().add(slot * PIECE), area.0.add(offset), bytes); }
            }
            Op::Write { .. } | Op::Head => {
                producer.step(BATCH)?;
                producer.step(0)?;
                self.heads[rank] = (0..HEAD_WORDS).map(|word| ring.word(STATUS, word).load(Acquire)).collect();
            }
        }
        Ok(true)
    }
    fn done(&mut self, _: usize) -> Result<bool> { Ok(true) }
    fn head(&self, rank: usize, index: usize) -> u64 { self.heads[rank][index] }
    fn fail(&mut self, _: &str) -> bool { true }
}

struct Area<'a>(Allocation<'a>);
impl AreaMemory for Area<'_> {
    fn buffer(&self) -> CuteafdDeviceBuffer { self.0.buffer }
}

/// The real pull transport over Sparks that hold the checkpoint's layers in `SPARKS` parts.
pub(super) fn sparks<'a>(library: &'a NativeLibrary, view: &CheckpointView, area: usize) -> Result<PullTransportClient<'a>> {
    sparks_for(library, view, &[area])
}

/// [`sparks`] for cards with `areas` bytes to pull into.
pub(super) fn sparks_for<'a>(library: &'a NativeLibrary, view: &CheckpointView, areas: &[usize]) -> Result<PullTransportClient<'a>> {
    let areas = (0..).zip(areas).map(|(id, &bytes)| Allocation::new(Device { library, id }, bytes, TEST)).collect::<Result<Vec<_>>>()?;
    let (mut ranks, mut catalogs) = (Vec::new(), Vec::new());
    for rank in 0..SPARKS {
        let (mut sizes, mut shares) = (Vec::new(), BTreeMap::new());
        for (layer, experts) in WATCHED {
            let plan = plan_routed_layer_staging_ep(view, &prefix(layer), SPARKS, rank, 1, 0, true, false, ExpertTileOrder::InputMajor)?;
            let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), &plan)?;
            let spec = build_fitq2_spark_export_spec(&layout, ExpertTileOrder::InputMajor)?;
            let staged = Staged::of(view, plan, &experts)?;
            for expert in experts {
                let mut share = Vec::new();
                for extent in &spec.experts[expert].extents { share.extend(staged.bytes(&extent.buffer_name, extent.offset, extent.bytes)?); }
                shares.insert((layer as u32, expert as u32), share);
            }
            sizes.push((layer as u32, spec.experts.iter().map(|expert| expert.total_bytes as u32).collect()));
        }
        let catalog = Catalog::new(sizes);
        let ring = Ring((0..ARENA / 8).map(|_| AtomicU64::new(0)).collect());
        ring.word(ORDERS, EPOCH).store(1, Release);
        // SAFETY: the ring's words stay where they are for as long as the producer beside it lives.
        let mut producer = unsafe { Producer::new(ring.base(), Shares { ring: ring.base(), shares }, catalog.clone()) }?;
        producer.step(0)?;
        ranks.push((producer, ring));
        catalogs.push(catalog);
    }
    let link = Sparks { ranks, heads: vec![vec![0; HEAD_WORDS]; SPARKS], areas: areas.iter().map(|area| (area.buffer.ptr.cast(), area.buffer.bytes)).collect() };
    let stamps: &'static Stamps = Box::leak(Box::default());
    stamps.restart(0);
    let cards = areas.len();
    let areas = areas.into_iter().map(|area| Box::new(Area(area)) as Box<dyn AreaMemory + 'a>).collect();
    PullTransportClient::new_multi(PullTransport::start(link, areas, &catalogs, stamps, |_, _| {})?, cards, SPARKS)
}
