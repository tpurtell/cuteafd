//! Post-Done initialization for a dedicated routed FITQ rank in a shared group.
use super::{
    HostAllocation, Tag,
    device::Stream,
    load_timing::step,
    push_finish::{self, Piece},
    weight_arena::{Coverage, DeliveredArena, ExpectedCoverage, ReadyArena},
};
use crate::shared::fitq2_staging::{fill_routed_scales, routed_tiles};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_io::formats::fitq2::{
    TileWordTransform, fitq2_marker_tile_bytes, stage_tile_words_into, tile_word_transform,
};
use cuteafd_loader_placement::{
    formats::fitq2::{RoutedLayerStaging, RoutedProjectionSource, RoutedPushSource, RoutedMount, rank_arena_layout},
    push_load::builder::{Builder, Destination, Fitq2RoutedSigns, SignWrite},
    serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_placement::push_load::Fitq2SparkLoad;
use std::path::Path;

/// Bytes of tiles that one thread reorders at a time, whole tiles only.
const BLOCK: usize = 256 << 10;
/// The most pinned bytes of signs at a time. They are small, and each takes an entry in the list of its window.
const SIGNS: usize = 16 << 20;

/// A separately retired RTX set. The coordinator and driver share the
/// selected checkpoint metadata, never a device allocation.
#[derive(Clone, Debug)]
pub struct RtxSet {
    snapshot: std::path::PathBuf,
    layers: std::sync::Arc<[RoutedLayerStaging]>,
    layout: super::weight_arena::ArenaLayout,
    pinned: usize,
}

impl RtxSet {
    pub fn new(
        snapshot: &Path,
        layers: std::sync::Arc<[RoutedLayerStaging]>,
        device_bytes: usize,
        tail_bytes: usize,
        pinned_bytes: usize,
    ) -> Result<Self> {
        let first = layers.first().context("empty RTX FITQ set")?;
        ensure!(
            matches!(first.world, 1 | 2) && first.rank < first.world
                && layers.iter().all(|p| !p.spark && p.world == first.world && p.rank == first.rank),
            "expected an RTX FITQ set"
        );
        let refs = layers.iter().collect::<Vec<_>>();
        let plan = RoutedPush::new(&refs, 0)?;
        plan.check_pinned(pinned_bytes)?;
        let layout = super::weight_arena::ArenaLayout::new([plan.device_bytes()], device_bytes)?
            .with_validation(plan.tail_bytes(), tail_bytes)?;
        let pinned = plan.pinned_bytes();
        Ok(Self {
            snapshot: snapshot.to_owned(),
            layers,
            layout,
            pinned,
        })
    }

    pub(crate) fn check_whole(&self) -> Result<()> {
        self.check_rank(0)?;
        ensure!(self.layers.iter().all(|p| p.world == 1 && p.intermediate_start == 0
            && p.local_intermediate == p.global_intermediate), "FITQ whole rank requires full layers");
        Ok(())
    }

    /// Validate that two TP2 RTX sets cover the same layers in order with matching geometry and
    /// ragged mode. Per-rank arena byte sizes may legitimately differ on ragged layers (`#1537`).
    pub(crate) fn check_pair(&self, right: &Self) -> Result<()> {
        self.check_rank(0)?;
        right.check(&self.snapshot, 1)?;
        ensure!(
            self.layers.len() == right.layers.len()
                && self
                    .layers
                    .iter()
                    .zip(right.layers.iter())
                    .all(|(a, b)| a.world == 2 && b.world == 2
                        && a.layer_prefix == b.layer_prefix
                        && a.tile_order == b.tile_order
                        && a.experts == b.experts
                        && a.hidden == b.hidden
                        && a.global_intermediate == b.global_intermediate
                        && a.is_ragged() == b.is_ragged()
                        && a.intermediate_start == 0
                        && b.intermediate_start == a.local_intermediate
                        && b.intermediate_start.checked_add(b.local_intermediate)
                            == Some(a.global_intermediate)),
            "FITQ TP2 sets must cover matching layers in order"
        );
        // Full-width rank windows alone cannot prove coverage of a pruned
        // expert. Require the two real source slices to be complementary.
        for (left, right) in self.layers.iter().zip(right.layers.iter()) {
            if !left.is_ragged() && !left.projections.iter().chain(&right.projections)
                .any(RoutedProjectionSource::has_trailing_zero_fill) {
                continue;
            }
            ensure!(left.projections.len() == right.projections.len(), "FITQ TP2 projection count differs");
            for (a, b) in left.projections.iter().zip(&right.projections) {
                let (first, second, width) = if a.kind.is_down() {
                    (&a.in_sign_range, &b.in_sign_range, a.global_shape[1])
                } else {
                    (&a.out_sign_range, &b.out_sign_range, a.global_shape[0])
                };
                ensure!(
                    a.record_name == b.record_name && a.kind == b.kind && a.global_shape == b.global_shape
                        && first.start == 0 && first.end == second.start && second.end == width,
                    "{}: incomplete or overlapping FITQ TP2 slices", a.record_name
                );
            }
        }
        Ok(())
    }

    pub(super) fn check_rank(&self, gpu: usize) -> Result<()> {
        ensure!(gpu < 2, "FITQ GPU {gpu} outside coordinator ranks");
        let first = self.layers.first().context("empty RTX FITQ set")?;
        ensure!(
            first.rank == gpu,
            "FITQ set rank {} differs from coordinator GPU {gpu}",
            first.rank
        );
        Ok(())
    }

    pub(crate) fn check(&self, snapshot: &Path, gpu: usize) -> Result<()> {
        self.check_rank(gpu)?;
        ensure!(
            snapshot == self.snapshot,
            "FITQ set differs from coordinator snapshot"
        );
        Ok(())
    }

    pub(super) fn layout(&self) -> super::weight_arena::ArenaLayout {
        self.layout.clone()
    }

    pub(super) fn host_bytes(&self) -> Result<usize> {
        (self.layout.logical_bytes() - self.layout.bytes())
            .checked_add(self.pinned)
            .context("FITQ host staging overflow")
    }

    pub(super) fn append(
        &self,
        builder: &mut Builder,
        rank: u32,
        base: u64,
        host: u64,
    ) -> Result<()> {
        let refs = self.layers.iter().collect::<Vec<_>>();
        let destination = Destination {
            rank,
            offset: base,
            bytes: self.layout.bytes() as u64,
        };
        let signs = Fitq2RoutedSigns::plan(&refs, destination)?;
        builder.fitq2_routed_matrices(&self.snapshot, &refs, destination)?;
        builder.fitq2_routed_signs(&self.snapshot, &signs, host)
    }

    pub(crate) fn named_layout(&self, device: i32) -> Result<super::weight_arena::ArenaLayout> {
        let refs = self.layers.iter().collect::<Vec<_>>();
        self.layout
            .clone()
            .with_weights(rank_arena_layout(device, "fitq2", &refs)?)
    }

    pub(crate) fn initialize<'d>(&self, owner: DeliveredArena<'d>) -> Result<ReadyArena<'d>> {
        let refs = self.layers.iter().collect::<Vec<_>>();
        RoutedPush::new(&refs, 0)?.initialize(owner, self.pinned)
    }
}

/// Lets every plan count what a Spark takes to receive FITQ 2.0 layers: [`RoutedPush::spark_load`].
pub fn register_spark_receiver() {
    cuteafd_loader_placement::push_load::register_fitq2_spark_receiver(|snapshot, source|
        RoutedPush::from_source(source, 0)?.spark_load(snapshot));
}

/// The projections whose tiles do not land in their final word order.
fn moved(layer: RoutedMount<'_>) -> impl Iterator<Item = &RoutedProjectionSource> {
    layer.projections().iter().filter(|p| !p.has_trailing_zero_fill() && p.word_transform.to_io() != TileWordTransform::Planar)
}

pub struct RoutedPush<'a> {
    source: RoutedPushSource<'a>,
    layout: WeightArenaLayout,
    destination: Destination,
    signs: Fitq2RoutedSigns<'a>,
    pinned: usize,
}

impl<'a> RoutedPush<'a> {
    /// Caller supplies the validated, admitted layer selection in rank arena order.
    pub fn new(layers: &'a [&'a RoutedLayerStaging], group_rank: u32) -> Result<Self> {
        Self::from_source(RoutedPushSource::new(layers), group_rank)
    }

    pub(crate) fn from_source(source: RoutedPushSource<'a>, group_rank: u32) -> Result<Self> {
        let layout = source.layout()?;
        let destination = Destination {
            rank: group_rank,
            offset: 0,
            bytes: layout.bytes() as u64,
        };
        let mut pinned = 0usize;
        for layer in source.layers() {
            layer.initial_words(|name, words| {
                let bytes = words.len().checked_mul(4).context("descriptor overflow")?;
                let view = layout
                    .view(&format!("{}.{name}", layer.prefix()))
                    .context("missing descriptor")?;
                ensure!(bytes <= view.bytes(), "FITQ descriptor exceeds {name}");
                pinned = pinned.max(bytes);
                Ok(())
            })?;
            for p in layer.projections() {
                ensure!(
                    p.tile_bytes > 0
                        && p.tile_bytes <= BLOCK
                        && (p.tiles_bytes > 0 || layer.is_ragged())
                        && p.tiles_bytes % p.tile_bytes == 0
                        && fitq2_marker_tile_bytes(p.marker) == Some(p.tile_bytes)
                        && tile_word_transform(p.marker) == Some(p.word_transform.to_io()),
                    "invalid FITQ tile transform for {}",
                    p.record_name
                );
            }
        }
        let signs = source.signs(destination)?;
        let mut push = Self {
            source,
            layout,
            destination,
            signs,
            pinned,
        };
        push.pinned = pinned.max(push_finish::window(SIGNS, push.signs().map(|piece| Ok(piece?.0)))?)
            .max(push_finish::window(push_finish::WINDOW, push.reordered().map(|piece| Ok(piece?.0)))?)
            .max(push_finish::window(push_finish::WINDOW, push.filled().map(|piece| Ok(piece?.0)))?);
        Ok(push)
    }

    /// The signs in the order of the arena, a record that several matrices share once for each place. They come from the
    /// host tail, so nothing is read back.
    fn signs(&self) -> impl Iterator<Item = Result<(Piece, &SignWrite)>> {
        self.signs.writes().iter().map(|write| Ok((Piece { at: write.at, read: 0, write: write.bytes() }, write)))
    }

    /// The tiles that need another word order than the package's, with their marker and their size, in the order of the
    /// arena: the layers follow each other there, so only one layer's projections are sorted at a time. Both tile orders
    /// land at their final positions, only the words within a tile move.
    fn reordered(&self) -> impl Iterator<Item = Result<(Piece, (u32, usize))>> + use<'_, 'a> {
        self.source.layers().flat_map(move |layer| {
            let places = moved(layer).map(|p| Ok((self.offset(layer, &p.tiles_buffer, p.tiles_offset, p.tiles_bytes)?, p)))
                .collect::<Result<Vec<_>>>();
            let (mut places, error) = match places {
                Ok(places) => (places, None),
                Err(error) => (Vec::new(), Some(Err(error))),
            };
            places.sort_unstable_by_key(|(at, _)| *at);
            error.into_iter().chain(places.into_iter().flat_map(|(at, p)| {
                let width = BLOCK / p.tile_bytes * p.tile_bytes;
                (0..p.tiles_bytes).step_by(width).map(move |pos| {
                    let bytes = width.min(p.tiles_bytes - pos);
                    Ok((Piece { at: at + pos, read: bytes, write: bytes }, (p.marker, p.tile_bytes)))
                })
            }))
        })
    }

    /// The real part of each filled projection landed at the front of its own
    /// destination. Expand once in the existing pinned rewrite window, including
    /// the tile permutation. Unchanged scales (the down projection) stay in place.
    fn filled(&self) -> impl Iterator<Item = Result<(Piece, (&RoutedProjectionSource, bool))>> + use<'_, 'a> {
        self.source.layers().flat_map(move |layer| {
            layer.projections().iter().filter(|p| p.has_trailing_zero_fill()).flat_map(move |p| {
                [false, true].into_iter().filter(move |&scales| !scales || p.s_row_range.len() < p.local_shape[0])
                    .map(move |scales| {
                        let (tiles, rows) = p.routed_payload_bytes()?;
                        let (name, offset, read, write) = if scales {
                            (&p.srow_buffer, p.srow_offset, rows, p.row_scales_bytes)
                        } else {
                            (&p.tiles_buffer, p.tiles_offset, tiles, p.tiles_bytes)
                        };
                        let at = self.offset(layer, name, offset, write)?;
                        Ok((Piece { at, read, write }, (p, scales)))
                    })
            })
        })
    }

    pub fn device_bytes(&self) -> usize {
        self.layout.bytes()
    }
    pub fn tail_bytes(&self) -> usize {
        self.signs.packed_bytes()
    }
    pub fn pinned_bytes(&self) -> usize {
        self.pinned
    }

    /// Spark releases its receive ring before allocating initialization scratch.
    pub fn spark_pinned_peak(&self) -> Result<usize> {
        use cuteafd_ffi::push_ring::{DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
        let ring = DEFAULT_SLOTS.checked_mul(DEFAULT_SLOT_BYTES).context("Spark ring overflow")?;
        Ok(ring.max(self.pinned_bytes()))
    }

    /// What a Spark holds besides its arena while it receives and initializes these layers, planned at rank zero.
    pub fn spark_load(&self, snapshot: &Path) -> Result<Fitq2SparkLoad> {
        let held = self.tail_bytes().checked_add(self.coverage_bytes(snapshot)?).context("FITQ Spark receiver overflow")?;
        Ok(Fitq2SparkLoad { scratch: self.spark_pinned_peak()?.try_into()?, held: held.try_into()? })
    }

    /// Each coordinator set retains its own checked destination footprint,
    /// constructed independently at rank and offset zero before group rebasing.
    pub fn coverage_bytes(&self, snapshot: &Path) -> Result<usize> {
        ensure!(self.destination.rank == 0, "price a standalone FITQ set at rank zero");
        let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
        let extent = self.device_bytes().checked_add(self.tail_bytes())
            .context("FITQ routed extent overflow")?;
        let mut builder = Builder::new(&root, vec![u64::try_from(extent)?]);
        self.append(&mut builder, snapshot)?;
        Ok(ExpectedCoverage::from_plan(&builder.finish()?, 0)?.heap_bytes())
    }

    pub fn append(&self, builder: &mut Builder, snapshot: &Path) -> Result<()> {
        self.source.append_matrices(builder, snapshot, self.destination)?;
        builder.fitq2_routed_signs(snapshot, &self.signs, self.destination.bytes)
    }

    fn offset(
        &self,
        layer: RoutedMount<'_>,
        name: &str,
        at: usize,
        bytes: usize,
    ) -> Result<usize> {
        let view = self
            .layout
            .view(&format!("{}.{name}", layer.prefix()))
            .context("missing FITQ view")?;
        ensure!(
            at.checked_add(bytes).is_some_and(|end| end <= view.bytes()),
            "FITQ range exceeds {name}"
        );
        Ok(view.offset() + at)
    }

    fn check_pinned(&self, admitted_pinned: usize) -> Result<()> {
        ensure!(
            self.pinned <= admitted_pinned,
            "FITQ pinned scratch exceeds admission"
        );
        Ok(())
    }

    /// Check the actual completed footprint independently from the transport
    /// plan. No header, guard, descriptor, rotation or padding may arrive.
    pub(crate) fn verify_delivery(
        &self,
        expected: &ExpectedCoverage,
        device_bytes: usize,
        tail_bytes: usize,
    ) -> Result<()> {
        ensure!(
            device_bytes == self.device_bytes() && tail_bytes == self.tail_bytes(),
            "FITQ rank extent mismatch"
        );
        let mut covered = Coverage::default();
        for layer in self.source.layers() {
            // Filled projection tails and unread compact slot gaps are local.
            // Exclude them from the wire footprint without trusting the builder's
            // offsets for the rest of each tier.
            let mut tails = std::collections::HashMap::<&str, Vec<(usize, usize)>>::new();
            let compact = layer.compact_blocks();
            for p in layer.projections().iter().filter(|p| compact.is_some() || p.has_trailing_zero_fill()) {
                let (tiles, rows) = p.routed_payload_bytes()?;
                let (tile_gap, row_gap) = if let Some(blocks) = compact {
                    p.compact_slot_slack(blocks)?
                } else {
                    (0, 0)
                };
                for (name, offset, read, payload, gap) in [
                    (&p.tiles_buffer, p.tiles_offset, tiles, p.tiles_bytes, tile_gap),
                    (&p.srow_buffer, p.srow_offset, rows, p.row_scales_bytes, row_gap),
                ] {
                    let write = payload.checked_add(gap).context("FITQ slot extent overflow")?;
                    if read < write {
                        self.offset(layer, name, offset, write)?;
                        tails.entry(name).or_default().push((offset + read, offset + write));
                    }
                }
            }
            // Tier extents are independent of projection offsets in Builder.
            for tier in layer.tiers() {
                for (plane, tiles, scales) in [
                    ("w13", tier.w13_logical_bytes, tier.w13_srow_logical_bytes),
                    ("w2", tier.w2_logical_bytes, tier.w2_srow_logical_bytes),
                ] {
                    let name = format!("tier{}_{plane}", tier.tier_index);
                    for (view, start, end) in [
                        (name.clone(), 0, tiles),
                        (format!("{name}_srow"), tier.srow_header_bytes, scales),
                    ] {
                        let mut padding = tails.remove(view.as_str()).unwrap_or_default();
                        padding.sort_unstable();
                        let mut cursor = start;
                        for (stop, next) in padding.into_iter().chain([(end, end)]) {
                            let len = stop.checked_sub(cursor).context("invalid FITQ tier extent")?;
                            if len > 0 {
                                let at = self.offset(layer, &view, cursor, len)?;
                                expected.record_disjoint(&mut covered, at as u64, len as u64)?;
                            }
                            cursor = next;
                        }
                    }
                }
            }
            ensure!(tails.is_empty(), "unexpected FITQ filled plane");
        }
        if self.tail_bytes() != 0 {
            expected.record_disjoint(&mut covered, self.destination.bytes, self.tail_bytes() as u64)?;
        }
        ensure!(
            expected.complete(&covered),
            "unexpected FITQ delivered bytes"
        );
        Ok(())
    }

    /// Consumes the provisional owner. The caller retains the ready arena
    /// privately until group Commit. No checkpoint reads or device scratch.
    pub fn initialize<'d>(
        &self,
        owner: DeliveredArena<'d>,
        admitted_pinned: usize,
    ) -> Result<ReadyArena<'d>> {
        self.check_pinned(admitted_pinned)?;
        let id = Some(owner.device().id);
        step(id, "experts: check the delivery", 0, || {
            self.verify_delivery(
                owner.footprint(),
                owner.region(0)?.bytes,
                owner.validation().len(),
            )
        })?;
        owner.initialize(|arena| {
            let device = arena.device();
            let stream = Stream::new(device)?;
            let mut scratch = device.run(|| {
                HostAllocation::new(
                    device.library,
                    self.pinned,
                    Tag::staging("shared/fitq2-push"),
                )
            })?;
            let window = scratch.buffer;
            let upload = |at: usize, data: &[u8]| -> Result<()> {
                ensure!(
                    data.as_ptr() == window.ptr.cast::<u8>() && data.len() <= window.bytes,
                    "FITQ upload outside pinned scratch"
                );
                let dst = arena.buffer(at..at + data.len())?;
                device.run(|| device.library.copy_host_buffer_h2d(dst, window, data.len()))
            };
            // zero_padding drains before returning. This includes empty-tier
            // weights and scale guards, even the portion after a Q header.
            step(id, "experts: zero the padding", 0, || arena.zero_padding())?;
            let tail = arena.validation();
            step(id, "experts: signs", self.signs.writes().iter().map(SignWrite::bytes).sum(), || {
                push_finish::rewrite(arena, &stream, &mut scratch, SIGNS, self.signs(), |write, _, out| write.unpack(tail, out))
            })?;
            step(id, "experts: tables", 0, || -> Result<()> {
                let scratch = scratch.bytes_mut();
                for layer in self.source.layers() {
                    layer.initial_words(|name, words| {
                        let data = &mut scratch[..words.len() * 4];
                        for (out, word) in data.chunks_exact_mut(4).zip(words) {
                            out.copy_from_slice(&word.to_le_bytes());
                        }
                        upload(self.offset(layer, name, 0, data.len())?, data)
                    })?;
                }
                Ok(())
            })?;
            let filled = self.filled().map(|piece| Ok(piece?.0.write)).sum::<Result<usize>>()?;
            step(id, "experts: fill split projections", filled, || {
                push_finish::rewrite(arena, &stream, &mut scratch, push_finish::WINDOW, self.filled(), |&(p, scales), raw, out| {
                    if scales { fill_routed_scales(p, raw, out) }
                    else { routed_tiles(p, p.n_tile_range.len() * p.tile_bytes, raw, out) }
                })
            })?;
            let tiles = self.source.layers().flat_map(moved).map(|p| p.tiles_bytes).sum();
            step(id, "experts: word order of the tiles", tiles, || {
                push_finish::rewrite(arena, &stream, &mut scratch, push_finish::WINDOW, self.reordered(), |&(marker, tile), raw, out| {
                    raw.chunks_exact(tile).zip(out.chunks_exact_mut(tile))
                        .try_for_each(|(raw, out)| Ok(stage_tile_words_into(marker, raw, out)?))
                })
            })?;
            stream.destroy()
        })
    }
}

#[test]
#[ignore = "requires a real SparkNest Qwen4 FITQ snapshot and the CPU lifetime fixture"]
fn real_fitq2_push_initialize() -> Result<()> {
    use super::{
        device::Device,
        weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena},
    };
    use crate::shared::fitq2_staging::{HostArenaSink, stage_routed_layer};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::{
        formats::fitq2::{ExpertTileOrder, plan_routed_layer_staging_ep},
        plan::checkpoint::{CheckpointView, CoreView},
        push_load::{
            builder::{CheckedPlan, test_helpers::land},
            namespace,
        },
    };
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let hy4 = std::env::var_os("FITQ_HY4_SNAPSHOT");
    let (snapshot, prefix, groups) = match hy4 {
        Some(path) => (path, "model.layers.7.mlp", 8),
        None => (
            std::env::var_os("FITQ_QWEN4_SNAPSHOT").unwrap(),
            "model.language_model.layers.0.mlp",
            1,
        ),
    };
    let snapshot = std::path::PathBuf::from(snapshot);
    let (mount, _) = namespace(&snapshot)?;
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    for (rank, spark, order) in [
        (0, false, ExpertTileOrder::InputMajor),
        (1, false, ExpertTileOrder::InputMajor),
        (1, true, ExpertTileOrder::N64Major),
    ] {
        let layer = plan_routed_layer_staging_ep(
            &view,
            prefix,
            2,
            rank,
            groups,
            0,
            spark,
            false,
            order,
        )?;
        if groups > 1 {
            assert!(
                layer
                    .projections
                    .iter()
                    .any(|p| p.word_transform.to_io() != TileWordTransform::Planar)
            );
        }
        let layers = [&layer];
        let plan = RoutedPush::new(&layers, 0)?;
        let bytes = plan.device_bytes();
        let mut builder = Builder::new(&mount, vec![(bytes + plan.tail_bytes()) as u64]);
        plan.append(&mut builder, &snapshot)?;
        let checked = builder.finish()?;
        if !spark {
            use super::push_consumer::PushDestination;
            use super::push_coordinator::CoordinatorExpertPlan;
            let set = RtxSet::new(
                &snapshot,
                vec![layer.clone()].into(),
                bytes,
                plan.tail_bytes(),
                plan.pinned_bytes(),
            )?;
            let coordinator = CoordinatorExpertPlan::fitq2(set.clone(), rank)?;
            let local = coordinator.checked(None, &mount, 3, 2)?;
            let base = 512;
            let host = base + bytes as u64 + 1024;
            let mut shifted = Builder::new(&mount, vec![0, 0, host + plan.tail_bytes() as u64]);
            coordinator.append_split(&mut shifted, None, 2, base, host)?;
            let group = shifted.finish()?;
            let mut image = land(&group, &mount).pop().unwrap();
            use crate::shared::experts::{exl3::fitq2, rtx::exl3::fitq2::target_tag};
            let mut loading = coordinator.scales.destination_tagged(
                device,
                set.named_layout(device.id)?,
                ExpectedCoverage::from_plan(&local, 2)?,
                target_tag(),
            )?;
            for entry in group.plan.entries.iter().rev() {
                let pattern = &group.plan.patterns[entry.pattern as usize];
                for (_, dst) in pattern.runs() {
                    let at = entry.dst_base + dst;
                    let data = &image[at as usize..at as usize + pattern.run as usize];
                    if at >= host {
                        loading.copy_validation(at - host + bytes as u64, data)?;
                    } else {
                        let offset = at
                            .checked_sub(base)
                            .context("FITQ overwrote dense prefix")?;
                        let dst = loading.destination(offset as usize, data.len())?;
                        device.run(|| library.copy_h2d(dst, data))?;
                        loading.copied(offset, data.len() as u64)?;
                    }
                }
            }
            let ready = set.initialize(loading.done()?)?;
            let base = ready.region(0)?.buffer().ptr;
            let id = fitq2::parse_fitq2_layer_prefix(prefix)?;
            let residency = fitq2::residency_for_fitq2_layer(id, &layer)?;
            let weights = fitq2::load_fitq2_layers(
                device,
                &view,
                "fitq2",
                target_tag(),
                vec![(layer.clone(), residency)],
                0,
                bytes,
                Some(ready),
            )?;
            assert_eq!(weights[0].resident_bytes(), bytes);
            assert_eq!(weights[0].layout.rank, rank);
            let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
            stage_routed_layer(&snapshot, &layer, &mut oracle)?;
            oracle.verify_complete()?;
            for (name, _) in &layer.arena_regions {
                let expected = oracle.view_bytes(name)?;
                let offset = plan.offset(layer.mount(), name, 0, expected.len())?;
                let bound = weights[0].buffer(name)?;
                assert_eq!(bound.ptr, base.wrapping_byte_add(offset));
                let actual = &mut image[offset..offset + expected.len()];
                library.copy_d2h_quiescent(actual, bound)?;
                ensure!(actual == expected, "coordinator {name} differs from mount");
            }
        }
        let mut image = land(&checked, &mount).pop().unwrap();
        let deliver = |checked: &CheckedPlan| -> Result<DeliveredArena<'_>> {
            let layout = ArenaLayout::new([bytes], bytes)?
                .with_validation(plan.tail_bytes(), plan.tail_bytes())?;
            let mut loading = LoadingArena::new(
                device,
                layout,
                ExpectedCoverage::from_plan(checked, 0)?,
                super::TEST_ARENA,
            )?;
            device.run(|| library.copy_h2d(loading.destination(0, bytes)?, &image[..bytes]))?;
            for entry in checked.plan.entries.iter().rev() {
                let pattern = &checked.plan.patterns[entry.pattern as usize];
                for (_, dst) in pattern.runs() {
                    let at = entry.dst_base + dst;
                    if at < bytes as u64 {
                        loading.copied(at, pattern.run as u64)?;
                    } else {
                        loading.copy_validation(
                            at,
                            &image[at as usize..at as usize + pattern.run as usize],
                        )?;
                    }
                }
            }
            loading.done()
        };
        let Err(err) = plan.initialize(deliver(&checked)?, plan.pinned_bytes() - 1) else {
            anyhow::bail!("initialized without admitted pinned staging")
        };
        assert_eq!(err.to_string(), "FITQ pinned scratch exceeds admission");

        // A matrix-only builder can complete its entire transport footprint,
        // but its empty sign tail must never pass semantic initialization.
        let mut incomplete = Builder::new(&mount, vec![(bytes + plan.tail_bytes()) as u64]);
        incomplete.fitq2_routed_matrices(&snapshot, &layers, plan.destination)?;
        let Err(err) = plan.initialize(deliver(&incomplete.finish()?)?, plan.pinned_bytes()) else {
            anyhow::bail!("initialized a rank with no delivered signs")
        };
        assert!(
            err.to_string()
                .contains("fragment outside checked footprint")
        );

        let ready = plan.initialize(deliver(&checked)?, plan.pinned_bytes())?;
        library.copy_d2h_quiescent(&mut image[..bytes], ready.region(0)?.buffer())?;
        let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
        stage_routed_layer(&snapshot, &layer, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, _) in &layer.arena_regions {
            let expected = oracle.view_bytes(name)?;
            let offset = plan.offset(layer.mount(), name, 0, expected.len())?;
            ensure!(
                &image[offset..offset + expected.len()] == expected,
                "{name} differs from mount"
            );
        }
        eprintln!(
            "FITQ rank={rank} bytes={bytes} tail={} pinned={} transformed_projections={} guards={} headers={}",
            plan.tail_bytes(),
            plan.pinned_bytes(),
            layer
                .projections
                .iter()
                .filter(|p| p.word_transform.to_io() != TileWordTransform::Planar)
                .count(),
            layer.empty_tier_guard_bytes,
            layer.srow_header_bytes
        );
    }
    Ok(())
}

/// Push `layers` as one rank and compare every region with mounted staging. Also for a Spark's rank, whose arena is laid
/// out like a card's. One byte less pinned memory has to be refused.
#[cfg(feature = "test-support")]
pub fn check_landing(snapshot: &Path, layers: &[RoutedLayerStaging]) -> Result<()> {
    let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    check_landing_at(&root, snapshot, layers, &fixture.load()?)
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn check_landing_at(
    root: &Path, snapshot: &Path, layers: &[RoutedLayerStaging], library: &cuteafd_ffi::NativeLibrary,
) -> Result<()> {
    use crate::shared::fitq2_staging::{HostArenaSink, stage_routed_layer};
    let refs = layers.iter().collect::<Vec<_>>();
    let plan = RoutedPush::new(&refs, 0)?;
    let image = landed_image(root, snapshot, &plan, library)?;
    for layer in layers {
        let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
        stage_routed_layer(snapshot, layer, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, _) in &layer.arena_regions {
            let expected = oracle.view_bytes(name)?;
            let at = plan.offset(layer.mount(), name, 0, expected.len())?;
            ensure!(&image[at..at + expected.len()] == expected, "{} {name} differs from mount", layer.layer_prefix);
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn landed_image(
    root: &Path, snapshot: &Path, plan: &RoutedPush<'_>, library: &cuteafd_ffi::NativeLibrary,
) -> Result<Vec<u8>> {
    use super::{TEST_ARENA, device::Device, weight_arena::{ArenaLayout, LoadingArena}};
    let device = Device { library, id: 0 };
    let (bytes, tail) = (plan.device_bytes(), plan.tail_bytes());
    let mut builder = Builder::new(root, vec![(bytes + tail) as u64]);
    plan.append(&mut builder, snapshot)?;
    let checked = builder.finish()?;
    let mut image = cuteafd_loader_placement::push_load::builder::test_helpers::land(&checked, root)
        .pop()
        .context("no rank")?;
    let deliver = || -> Result<DeliveredArena<'_>> {
        let layout = ArenaLayout::new([bytes], bytes)?.with_validation(tail, tail)?;
        let mut loading = LoadingArena::new(device, layout, ExpectedCoverage::from_plan(&checked, 0)?, TEST_ARENA)?;
        device.run(|| library.copy_h2d(loading.destination(0, bytes)?, &image[..bytes]))?;
        for entry in &checked.plan.entries {
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            for (_, dst) in pattern.runs() {
                let at = entry.dst_base + dst;
                if at < bytes as u64 {
                    loading.copied(at, pattern.run as u64)?;
                } else {
                    loading.copy_validation(at, &image[at as usize..at as usize + pattern.run as usize])?;
                }
            }
        }
        loading.done()
    };
    ensure!(plan.initialize(deliver()?, plan.pinned_bytes() - 1).is_err(), "initialized without admitted staging");
    let ready = plan.initialize(deliver()?, plan.pinned_bytes())?;
    library.copy_d2h_quiescent(&mut image[..bytes], ready.region(0)?.buffer())?;
    image.truncate(bytes);
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{
        formats::{
            fitq2::{ExpertTileOrder, plan_routed_layer_staging_ep},
            fitq2_writer_fixture::materialize_fitq2_writer_3code,
        },
        plan::checkpoint::{CheckpointView, CoreView},
    };

    fn writer_layer() -> Result<RoutedLayerStaging> {
        writer_rank(true, 1)
    }

    fn writer_rank(spark: bool, rank: usize) -> Result<RoutedLayerStaging> {
        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        plan_routed_layer_staging_ep(
            &view,
            "model.layers.0.mlp",
            2,
            rank,
            1,
            0,
            spark,
            false,
            ExpertTileOrder::InputMajor,
        )
    }

    #[test]
    fn uneven_tp4_fused_push_and_mount_reconstruct_unsplit() -> Result<()> {
        use crate::shared::{
            experts::exl3::fitq2::{parse_fitq2_layer_prefix, residency_for_fitq2_layer},
            fitq2_staging::{HostArenaSink, stage_routed_layer},
        };
        use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_custom_checkpoint};
        use cuteafd_loader_placement::formats::fitq2::{
            RoutedProjectionKind, routed_rank_slices, routed_slices,
        };

        // Keep V4.1's 18 H128 blocks, with a small hidden axis and one fused expert.
        let dir = tempfile::tempdir()?;
        let path = dir.path().canonicalize()?;
        let prefix = "model.layers.0.mlp";
        let linear = |role: &str, shape, code: &str, sign: &str| FixtureLinearSpec {
            record_name: format!("{prefix}.experts.0.{role}.weight"),
            layer: 0, role: role.into(), shape, code: code.into(), sign_in: sign.into(), shard: 0,
        };
        generate_custom_checkpoint(&path, 1, 1, Some(Some(128)),
            &[("L0.in.mlp", 256, 0, 0), ("L0.in.e0.down", 2304, 0, 0)],
            &[linear("gate_up", [4608, 256], "fq3", "L0.in.mlp"),
              linear("down", [256, 2304], "fq4", "L0.in.e0.down")],
            &[("model.norm.weight", "BF16", vec![256], -1, "norm", 0)]);
        crate::shared::placement::fitq2_fixture::mark_namespace(&path)?;
        let view = CheckpointView::select(&path, CoreView::Original)?;
        let plan = |world, rank| plan_routed_layer_staging_ep(
            &view, prefix, world, rank, 1, 0, true, false, ExpertTileOrder::InputMajor,
        );
        let mount = |layer: &RoutedLayerStaging| -> Result<HostArenaSink> {
            let mut sink = HostArenaSink::new(layer.arena_layout("mounted")?);
            stage_routed_layer(&path, layer, &mut sink)?;
            sink.verify_complete()?;
            Ok(sink)
        };
        let whole = plan(1, 0)?;
        let reference = mount(&whole)?;
        assert!(routed_slices(&view, 4, true, false).is_err());
        assert!(routed_rank_slices(&view, 4, 4, true, false).is_err());
        assert_eq!(routed_slices(&view, 2, true, false)?.1,
            routed_rank_slices(&view, 2, 1, true, false)?.1);
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let id = parse_fitq2_layer_prefix(prefix)?;
        for (rank, (start, width)) in [(0, 640), (640, 640), (1280, 512), (1792, 512)].into_iter().enumerate() {
            let mut layer = plan(4, rank)?;
            assert_eq!((layer.intermediate_start, layer.local_intermediate), (start, width));
            assert_eq!(routed_rank_slices(&view, 4, rank, true, false)?.1[prefix], layer.matrix_bytes);
            residency_for_fitq2_layer(id, &layer)?;
            check_landing_at(&path, &path, std::slice::from_ref(&layer), &library)?;
            let local = mount(&layer)?;
            for name in ["gate_suh", "up_suh", "down_svh"] {
                assert_eq!(local.view_bytes(name)?, reference.view_bytes(name)?);
            }
            assert_eq!(layer.projections.len(), 3);
            for (p, full) in layer.projections.iter().zip(&whole.projections) {
                assert_eq!(p.kind, full.kind);
                let down = p.kind.is_down();
                let row = match p.kind {
                    RoutedProjectionKind::Gate => start,
                    RoutedProjectionKind::Up => 2304 + start,
                    RoutedProjectionKind::Down => 0,
                };
                assert_eq!(p.s_row_range, row..row + if down { 256 } else { width });
                assert_eq!(p.out_sign_range, p.s_row_range);
                assert_eq!(p.in_sign_range, if down { start..start + width } else { 0..256 });
                // Compare actual transformed tiles row by row in input-major order.
                let tiles = &local.view_bytes(&p.tiles_buffer)?[p.tiles_offset..][..p.tiles_bytes];
                let all = &reference.view_bytes(&full.tiles_buffer)?[full.tiles_offset..][..full.tiles_bytes];
                let pitch = full.local_shape[0] / 16 * p.tile_bytes;
                let first = start / 16 * if down { pitch } else { p.tile_bytes };
                for (k, bytes) in tiles.chunks_exact(p.local_shape[0] / 16 * p.tile_bytes).enumerate() {
                    let at = first + k * pitch;
                    assert_eq!(bytes, &all[at..at + bytes.len()]);
                }
                let at = full.srow_offset + if down { 0 } else { start * 4 };
                assert_eq!(&local.view_bytes(&p.srow_buffer)?[p.srow_offset..][..p.row_scales_bytes],
                    &reference.view_bytes(&full.srow_buffer)?[at..][..p.row_scales_bytes]);
                // Gate/up output signs and down input signs share the expert's rotation table.
                let at = p.kind.slot() * width * 2;
                let offset = (p.kind.slot() * 2304 + start) * 2;
                assert_eq!(&local.view_bytes("intermediate_rotations")?[at..][..width * 2],
                    &reference.view_bytes("intermediate_rotations")?[offset..][..width * 2]);
            }
            layer.intermediate_start += 128;
            assert!(residency_for_fitq2_layer(id, &layer).is_err());
        }
        Ok(())
    }

    #[test]
    fn coordinator_requires_matching_rank_snapshot_and_each_admission() -> Result<()> {
        let layer = writer_rank(false, 1)?;
        let layers = [&layer];
        let plan = RoutedPush::new(&layers, 3)?;
        let (d, t, p) = (plan.device_bytes(), plan.tail_bytes(), plan.pinned_bytes());
        let snapshot = Path::new("writer");
        let build = |d, t, p| RtxSet::new(snapshot, vec![layer.clone()].into(), d, t, p);
        let set = build(d, t, p)?;
        let left = RtxSet::new(snapshot, vec![writer_rank(false, 0)?].into(), d, t, p)?;
        use super::super::push_coordinator::CoordinatorExpertPlan;
        assert!(RtxSet::new(snapshot, Vec::new().into(), d, t, p).is_err());
        left.check_pair(&set)?;
        for (gpu, half) in [(0, &left), (1, &set)] {
            assert_eq!(CoordinatorExpertPlan::fitq2(half.clone(), gpu)?.gpu, gpu);
            assert!(CoordinatorExpertPlan::fitq2(half.clone(), 1 - gpu).is_err());
            assert!(CoordinatorExpertPlan::fitq2(half.clone(), 2).is_err());
        }
        assert!(set.check_pair(&left).is_err());
        let mut other = set.clone();
        std::sync::Arc::make_mut(&mut other.layers)[0]
            .layer_prefix
            .push_str(".other");
        assert!(left.check_pair(&other).is_err());
        set.check(snapshot, 1)?;
        assert!(set.check(snapshot, 0).is_err());
        assert!(set.check(Path::new("other"), 1).is_err());
        for (device, tail, pinned) in [(d - 1, t, p), (d, t - 1, p), (d, t, p - 1)] {
            assert!(build(device, tail, pinned).is_err());
        }
        assert!(RtxSet::new(snapshot, vec![writer_layer()?].into(), d, t, p).is_err());
        let coordinator = CoordinatorExpertPlan::fitq2(set, 1)?;
        assert_eq!(coordinator.transient_host_bytes()?, t + p);
        assert_eq!(coordinator.logical_bytes(), (d + t) as u64);
        assert_eq!(coordinator.retained_host_bytes()?, 0);
        Ok(())
    }

    #[test]
    fn rejects_invalid_tile_transform() -> Result<()> {
        let mut layer = writer_layer()?;
        RoutedPush::new(&[&layer], 0)?;
        layer.projections[0].tile_bytes += 1;
        let Err(err) = RoutedPush::new(&[&layer], 0) else {
            anyhow::bail!("accepted invalid tile width")
        };
        assert!(err.to_string().contains("invalid FITQ tile transform"));
        Ok(())
    }

    #[test]
    fn rejects_incomplete_or_extra_delivery_and_underadmission() -> Result<()> {
        let layer = writer_layer()?;
        let layers = [&layer];
        let plan = RoutedPush::new(&layers, 0)?;
        // Reconstruct the builder's per-projection destinations independently
        // of the initializer's per-tier checks. No mounted shard reads.
        let mut spans = vec![];
        for p in &layer.projections {
            for (name, offset, len) in [
                (&p.tiles_buffer, p.tiles_offset, p.tiles_bytes),
                (&p.srow_buffer, p.srow_offset, p.row_scales_bytes),
            ] {
                if len == 0 {
                    continue;
                }
                spans.push((plan.offset(layer.mount(), name, offset, len)? as u64, len as u64));
            }
        }
        let (device, tail, pinned) = (plan.device_bytes(), plan.tail_bytes(), plan.pinned_bytes());
        spans.push((device as u64, tail as u64));
        spans.sort_unstable();
        let expected = ExpectedCoverage::spans(&spans);
        plan.check_pinned(pinned)?;
        assert_eq!(
            plan.check_pinned(pinned - 1).unwrap_err().to_string(),
            "FITQ pinned scratch exceeds admission"
        );
        plan.verify_delivery(&expected, device, tail)?;
        for (d, t) in [(device - 1, tail), (device, tail - 1)] {
            let err = plan.verify_delivery(&expected, d, t).unwrap_err();
            assert_eq!(err.to_string(), "FITQ rank extent mismatch");
        }

        for index in [0, spans.len() - 1] {
            let mut missing = spans.clone();
            missing[index].1 = missing[index]
                .1
                .checked_sub(1)
                .context("cannot truncate an empty FITQ span")?;
            let err = plan
                .verify_delivery(&ExpectedCoverage::spans(&missing), device, tail)
                .unwrap_err();
            assert!(
                err.to_string()
                    .contains("fragment outside checked footprint")
            );
        }
        // Descriptors must be generated locally, never delivered.
        spans.push((plan.offset(layer.mount(), "descriptor_map", 0, 1)? as u64, 1));
        spans.sort_unstable();
        let err = plan
            .verify_delivery(&ExpectedCoverage::spans(&spans), device, tail)
            .unwrap_err();
        assert_eq!(err.to_string(), "unexpected FITQ delivered bytes");
        Ok(())
    }

    /// Only one layer at a time is sorted, yet the tiles of a rank come in the order of its arena, each block once.
    #[test]
    fn tiles_of_two_layers_come_in_the_order_of_the_arena() -> Result<()> {
        use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;
        let dir = tempfile::tempdir()?;
        write_routed_code_fixture(dir.path(), 256, 256,
            &[&[("fq4", "fq3"), ("fq6", "fq4"), ("fq3", "fq6")], &[("fq6", "fq4"), ("fq4", "fq4"), ("fq3", "fq3")]])?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let layer = |index: usize| plan_routed_layer_staging_ep(&view, &format!("model.layers.{index}.mlp"), 2, 0, 1, 0, false,
            false, ExpertTileOrder::InputMajor);
        let (first, second) = (layer(0)?, layer(1)?);
        let layers = [&first, &second];
        let push = RoutedPush::new(&layers, 0)?;
        let pieces = push.reordered().map(|piece| Ok(piece?.0)).collect::<Result<Vec<_>>>()?;
        let bytes = layers.iter().flat_map(|layer| moved(layer.mount())).map(|p| p.tiles_bytes).sum::<usize>();
        ensure!(layers.iter().all(|layer| moved(layer.mount()).count() == 6), "the fixture has other codes");
        let planned = layers.iter().flat_map(|layer| moved(layer.mount()).map(|p| push.offset(layer.mount(), &p.tiles_buffer, p.tiles_offset, 1)));
        ensure!(!planned.collect::<Result<Vec<_>>>()?.is_sorted(), "the projections are in the order of the arena already");
        ensure!(pieces.windows(2).all(|two| two[0].at + two[0].read <= two[1].at), "out of order");
        assert_eq!(pieces.iter().map(|piece| piece.read).sum::<usize>(), bytes);
        // The signs of a layer fill four regions without a gap, so each is one copy, however many matrices write to it.
        let signs = push.signs().map(|piece| Ok(piece?.0)).collect::<Result<Vec<_>>>()?;
        ensure!(signs.windows(2).all(|two| two[0].at + two[0].write <= two[1].at), "signs out of order");
        let copies = 1 + signs.windows(2).filter(|two| two[0].at + two[0].write != two[1].at).count();
        ensure!(copies <= 8 && signs.len() >= 3 * copies, "{copies} copies for {} places", signs.len());
        Ok(())
    }

    /// The smallest window and the full one finish a rank alike, and no rank is ready after a failed copy: what the group
    /// commits on is the return of `initialize`, so every batch must have arrived by then.
    #[test]
    fn a_rank_is_ready_only_with_every_batch_of_its_finish_on_the_device() -> Result<()> {
        use super::super::{TEST_ARENA, device::Device, weight_arena::{ArenaLayout, LoadingArena}};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        for layer in [writer_layer()?, writer_rank(false, 0)?] {
            let layers = [&layer];
            let mut plan = RoutedPush::new(&layers, 0)?;
            let (bytes, tail) = (plan.device_bytes(), plan.tail_bytes());
            let mut spans = vec![(bytes as u64, tail as u64)];
            for p in &layer.projections {
                for (name, offset, len) in [(&p.tiles_buffer, p.tiles_offset, p.tiles_bytes), (&p.srow_buffer, p.srow_offset, p.row_scales_bytes)] {
                    if len > 0 { spans.push((plan.offset(layer.mount(), name, offset, len)? as u64, len as u64)); }
                }
            }
            spans.sort_unstable();
            let source = (0..bytes + tail).map(|i| (i * 31 % 253) as u8).collect::<Vec<_>>();
            let deliver = || -> Result<DeliveredArena<'_>> {
                let layout = ArenaLayout::new([bytes], bytes)?.with_validation(tail, tail)?;
                let mut loading = LoadingArena::new(device, layout, ExpectedCoverage::spans(&spans), TEST_ARENA)?;
                for &(at, len) in &spans {
                    let part = &source[at as usize..(at + len) as usize];
                    if at < bytes as u64 {
                        library.copy_h2d(loading.destination(at as usize, part.len())?, part)?;
                        loading.copied(at, len)?;
                    } else {
                        loading.copy_validation(at, part)?;
                    }
                }
                loading.done()
            };
            let image = |ready: ReadyArena<'_>| -> Result<Vec<u8>> {
                let mut image = vec![0; bytes];
                library.copy_d2h_quiescent(&mut image, ready.region(0)?.buffer())?;
                Ok(image)
            };
            let full = plan.pinned;
            let want = image(plan.initialize(deliver()?, full)?)?;
            // The packed records lie in the tail in the order in which the projections first name them.
            let (mut records, mut end) = (std::collections::HashMap::new(), bytes);
            for p in &layer.projections {
                for (range, total, part, places) in [
                    (&p.in_sign_range, p.global_shape[1], &p.in_signs_part, &p.in_signs_destinations),
                    (&p.out_sign_range, p.global_shape[0], &p.out_signs_part, &p.out_signs_destinations),
                ] {
                    ensure!(range.end <= total && part.byte_length > 0 && !places.is_empty(), "bad fixture");
                    let start = *records.entry((&part.shard, part.byte_offset)).or_insert_with(|| {
                        end += part.byte_length as usize;
                        end - part.byte_length as usize
                    });
                    let signs = range.clone().flat_map(|i| [0, if source[start + i / 8] >> (i % 8) & 1 == 1 { 0xbc } else { 0x3c }])
                        .collect::<Vec<u8>>();
                    for (name, offset) in places {
                        let at = plan.offset(layer.mount(), name, *offset, signs.len())?;
                        ensure!(want[at..at + signs.len()] == signs, "wrong signs of {} in {name}", p.record_name);
                    }
                }
            }
            // One record of signs, one block of tiles or one table at a time.
            let mut words = 0;
            layer.mount().initial_words(|_, w| { words = words.max(w.len() * 4); Ok(()) })?;
            let blocks = plan.reordered().map(|piece| piece.map(|(piece, _)| piece.read + piece.write))
                .try_fold(0, |most, bytes| anyhow::Ok(most.max(bytes?)))?;
            plan.pinned = plan.signs.scratch_bytes().max(words).max(blocks);
            ensure!(plan.pinned < full, "the fixture has one record only");
            let small = image(plan.initialize(deliver()?, plan.pinned)?)?;
            ensure!(small == want, "the window size changes the weights");
            fixture.fail_h2d_after(&library, i32::try_from(spans.len() - 1)?)?;
            ensure!(plan.initialize(deliver()?, plan.pinned).is_err(), "a failed copy left a ready rank");
            fixture.fail_h2d_after(&library, -1)?;
        }
        Ok(())
    }

    /// #1520 Step 2: one-card `static` partial-residency FITQ 2.0 layer loads byte-for-byte
    /// identically through SparkNest push (`RoutedPush` + `Fitq2RoutedSigns` + `RtxSet`) and
    /// direct mount (`HostArenaSink`), with `-1` cold descriptors, zeroed cold rotation rows,
    /// `other_bytes == 0`, and passes `validate_slot_layer(partial_residency = true)`.
    #[test]
    fn partial_residency_fitq2_push_matches_mount_byte_for_byte_and_validates() -> Result<()> {
        use super::super::{
            TEST_ARENA,
            device::Device,
            weight_arena::{ArenaLayout, LoadingArena},
        };
        use crate::shared::experts::exl3::{
            execution::validate_slot_layer,
            fitq2::residency_for_fitq2_layer,
        };
        use crate::shared::fitq2_staging::{HostArenaSink, stage_routed_layer};
        use cuteafd_core::expert_cache::{
            ExpertSwapBoundary, PRIORITY_TIER_STANDARD, StartupFillBudget,
            V1_MAX_LOCAL_SLOTS_PER_LAYER, plan_deterministic_startup_fill,
        };
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_placement::{
            V41Exl3Layer,
            formats::fitq2::{
                plan_fitq2_static_startup_fill, plan_partial_routed_layer_staging,
                resident_accounting,
            },
            placement::expert_cache::fitq2_startup_layer_specs,
        };
        use std::{collections::BTreeMap, fs::File, os::unix::fs::FileExt};

        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        // Fill the fixture shard payloads past the safetensors header with non-zero deterministic
        // pattern bytes so any offset/row/rotation mismatch shows up immediately!
        for entry in std::fs::read_dir(dir.path())? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                let mut bytes = std::fs::read(&path)?;
                let hdr_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
                let data_start = 8 + hdr_len;
                for (i, b) in bytes[data_start..].iter_mut().enumerate() {
                    *b = ((i * 37 + 13) % 251 + 1) as u8;
                }
                std::fs::write(&path, bytes)?;
            }
        }
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;

        // 1) Drive deterministic startup fill planner -> materialize partial & full layers.
        let spec_inputs = vec![
            (0usize, "model.layers.0.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
            (1usize, "model.layers.1.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
            (2usize, "model.layers.2.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
        ];
        let specs = fitq2_startup_layer_specs(&view, &spec_inputs, 1, 0)?;
        let l0_two_experts = specs[0].rotation_bytes
            + specs[0].per_layer_fixed_bytes
            + specs[0].experts[0].projections.iter().map(|p| p.slot_bytes).sum::<u64>()
            + specs[0].experts[1].projections.iter().map(|p| p.slot_bytes).sum::<u64>();
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: l0_two_experts + (64 << 10),
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 4096,
            exec_workspace_bytes: 32 << 10,
            decode_lanes: 1,
            split_work_bytes: 4096,
        };
        let fill_plan = plan_deterministic_startup_fill(&specs, &budget)?;
        assert!(fill_plan.layer(0).unwrap().is_partial());
        assert!(!fill_plan.layer(0).unwrap().skip_spark_wave);
        assert_eq!(fill_plan.ledger.other_bytes, 0);
        let prefixes: BTreeMap<usize, String> = spec_inputs
            .iter()
            .map(|(id, p, _, _)| (*id, p.clone()))
            .collect();
        let filled_layers = plan_fitq2_static_startup_fill(
            &view,
            &fill_plan,
            &prefixes,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(filled_layers.len(), 1);
        assert!(filled_layers[0].1.is_partial_residency());

        // 2) Also test non-contiguous partial subset `[0, 3]` on 3-code layer 0 (expert 3 mixes
        //    FC1=`fq2` and FC2=`fq1p75`, leaving tier 1 w13 and tier 2 w2 as empty 16-byte guards!).
        let layer = plan_partial_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
            &[0, 3],
        )?;
        layer.verify_accounting()?;
        let accounting = resident_accounting(&[], &[], &[&layer])?;
        assert_eq!(accounting.other_bytes, 0);
        assert!(accounting.routed_cold_rotation_bytes > 0);

        let refs = [&layer];
        let push_plan = RoutedPush::new(&refs, 0)?;
        let (device_bytes, tail_bytes, pinned_bytes) = (
            push_plan.device_bytes(),
            push_plan.tail_bytes(),
            push_plan.pinned_bytes(),
        );
        // RtxSet validates whole one-card static partial residency cleanly!
        let rtx_set = RtxSet::new(
            dir.path(),
            vec![layer.clone()].into(),
            device_bytes,
            tail_bytes,
            pinned_bytes,
        )?;
        rtx_set.check_whole()?;

        // Simulate SparkNest push delivery of tiles, s_row, and packed sign tail from checkpoint shards.
        let mut device_image = vec![0xa5u8; device_bytes];
        let mut tail_image = Vec::<u8>::new();
        let mut spans = Vec::<(u64, u64)>::new();
        for p in &layer.projections {
            let file = File::open(dir.path().join(&p.weights_part.shard))?;
            let dst = push_plan.offset(layer.mount(), &p.tiles_buffer, p.tiles_offset, p.tiles_bytes)?;
            let pitch = p.global_shape[0] / 16;
            let stride = pitch * p.tile_bytes;
            let row_len = p.n_tile_range.len() * p.tile_bytes;
            for k in 0..p.k_tile_range.len() {
                let src_off = p.weights_part.byte_offset
                    + ((p.k_tile_range.start + k) * stride + p.n_tile_range.start * p.tile_bytes) as u64;
                file.read_exact_at(
                    &mut device_image[dst + k * row_len..dst + (k + 1) * row_len],
                    src_off,
                )?;
            }
            spans.push((dst as u64, p.tiles_bytes as u64));

            let sfile = File::open(dir.path().join(&p.s_row_part.shard))?;
            let sdst = push_plan.offset(layer.mount(), &p.srow_buffer, p.srow_offset, p.row_scales_bytes)?;
            sfile.read_exact_at(
                &mut device_image[sdst..sdst + p.row_scales_bytes],
                p.s_row_part.byte_offset + (p.s_row_range.start * 4) as u64,
            )?;
            spans.push((sdst as u64, p.row_scales_bytes as u64));
        }
        // Build the exact packed sign tail in `Fitq2RoutedSigns` deduplicated order.
        let mut seen_parts = std::collections::HashSet::new();
        for p in &layer.projections {
            for part in [&p.in_signs_part, &p.out_signs_part] {
                if seen_parts.insert((part.shard.clone(), part.byte_offset, part.byte_length)) {
                    let f = File::open(dir.path().join(&part.shard))?;
                    let start = tail_image.len();
                    tail_image.resize(start + part.byte_length as usize, 0);
                    f.read_exact_at(&mut tail_image[start..], part.byte_offset)?;
                }
            }
        }
        assert_eq!(tail_image.len(), tail_bytes);
        spans.push((device_bytes as u64, tail_bytes as u64));
        spans.sort_unstable();
        let expected_cov = ExpectedCoverage::spans(&spans);
        push_plan.verify_delivery(&expected_cov, device_bytes, tail_bytes)?;

        // Run `RoutedPush::initialize` on the CPU lifetime fixture and compare byte-for-byte
        // against mounted `HostArenaSink` + `stage_routed_layer`!
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let arena_layout = ArenaLayout::new([device_bytes], device_bytes)?
            .with_validation(tail_bytes, tail_bytes)?;
        let mut loading = LoadingArena::new(device, arena_layout, expected_cov, TEST_ARENA)?;
        device.run(|| library.copy_h2d(loading.destination(0, device_bytes)?, &device_image))?;
        for &(at, len) in &spans {
            if at < device_bytes as u64 {
                loading.copied(at, len)?;
            } else {
                loading.copy_validation(at, &tail_image)?;
            }
        }
        let ready = push_plan.initialize(loading.done()?, pinned_bytes)?;
        let mut pushed = vec![0u8; device_bytes];
        library.copy_d2h_quiescent(&mut pushed, ready.region(0)?.buffer())?;

        let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
        stage_routed_layer(dir.path(), &layer, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, _) in &layer.arena_regions {
            let expected = oracle.view_bytes(name)?;
            let at = push_plan.offset(layer.mount(), name, 0, expected.len())?;
            assert_eq!(
                &pushed[at..at + expected.len()],
                expected,
                "partial FITQ 2.0 push region {name} differs from mounted oracle"
            );
        }

        // Verify cold experts' rotation rows are all-zero while resident experts' rows are F16 +-1.0!
        let up_suh = oracle.view_bytes("up_suh")?;
        let row_bytes = layer.hidden * 2;
        for expert in 0..layer.experts {
            let slice = &up_suh[expert * row_bytes..(expert + 1) * row_bytes];
            if expert == 0 || expert == 3 {
                assert!(
                    slice.chunks_exact(2).all(|b| {
                        let w = u16::from_le_bytes([b[0], b[1]]);
                        w == 0x3c00 || w == 0xbc00
                    }),
                    "resident expert {expert} up_suh must be F16 +-1.0"
                );
            } else {
                assert!(
                    slice.iter().all(|&b| b == 0),
                    "cold expert {expert} up_suh must be deterministically zeroed"
                );
            }
        }

        // Verify residency + partial slot-layer validator accept the pushed layer!
        let residency = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &layer)?;
        assert!(residency.partial_residency);
        let desc = residency
            .buffers
            .iter()
            .find(|b| b.name == "descriptor_map")
            .unwrap();
        validate_slot_layer(
            &residency,
            true,
            &desc.initial_words,
            residency.partial_residency,
            residency.resident_bitset.as_deref(),
        )?;
        Ok(())
    }
}
