//! Which experts of a partially cached layer the card computes in prefill (#1645).
//!
//! `prefill_on_card = resident & wanted`, a second bitset per layer next to the one of decode (`decode_on_card`), and
//! independent of it. An expert that no Spark holds is always in both. The wanted set may change at the same boundary as
//! the resident map: the new table reaches the device in the `begin_step` that also publishes the map.

use super::*;
use crate::shared::{
    memory::{
        device::{Allocation, Device},
        Tag,
    },
    prefix::view,
};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging,
    placement::expert_cache::{Fitq2SplitWorkSizing, PrefillSplitSizing},
};
use cuteafd_core::expert_balance::Placement;
use std::collections::BTreeSet;

/// Test means of #1723, no option: a coordinator process environment variable that gives the card a fixed part of its experts
/// in prefill, `PART` or `PART:RANKING.json` (the format of `--expert-static-ranking-json`). Only for `static` with
/// `EXPERT_PREFILL_ON_CARD=all`.
const PART_ENV: &str = "CUTEAFD_PREFILL_SHARE_TEST";

/// The first `part` of each layer's residents, by the ranking of the layer if there is one and by expert id otherwise.
#[derive(Debug, PartialEq)]
pub(super) struct Part { part: f64, ranking: Option<BTreeMap<usize, Vec<usize>>> }

impl Part {
    fn from_env() -> Result<Option<Self>> {
        std::env::var_os(PART_ENV).map(|text| Self::parse(text.to_str().context(PART_ENV)?)).transpose()
    }

    pub(super) fn parse(text: &str) -> Result<Self> {
        let (part, path) = text.split_once(':').map_or((text, None), |(part, path)| (part, Some(path)));
        let part: f64 = part.parse().with_context(|| format!("{PART_ENV}={text}"))?;
        ensure!((0.0..=1.0).contains(&part), "{PART_ENV}={text}: not a part of 1");
        let ranking = path.map(|path| cuteafd_loader_placement::placement::expert_cache::load_expert_static_ranking(path.as_ref()));
        Ok(Self { part, ranking: ranking.transpose()? })
    }

    pub(super) fn of(&self, layer: usize, resident: &[u64]) -> Result<Vec<u64>> {
        let held = |expert: &usize| resident.get(expert / 64).is_some_and(|word| word >> (expert % 64) & 1 != 0);
        let count = |words: &[u64]| words.iter().map(|word| word.count_ones() as usize).sum::<usize>();
        let keep = (self.part * count(resident) as f64).round() as usize;
        let mut set = vec![0u64; resident.len()];
        let mut add = |expert: usize| set[expert / 64] |= 1 << (expert % 64);
        match &self.ranking {
            None => (0..resident.len() * 64).filter(held).take(keep).for_each(&mut add),
            Some(ranking) => ranking.get(&layer).with_context(|| format!("{PART_ENV}: no ranking of layer {layer}"))?
                .iter().copied().filter(held).take(keep).for_each(&mut add),
        }
        ensure!(count(&set) == keep, "{PART_ENV}: the ranking of layer {layer} lacks or repeats experts of the card");
        Ok(set)
    }
}

/// What prefill waves need to be split between the card(s) and the Sparks.
pub struct PrefillSplit<'a> {
    pub share: PrefillShare,
    sizing: PrefillSplitSizing,
    experts: usize,
    /// By card. Written and read in stream order within one dispatch, so all unit slots share them.
    rtx_ids: Vec<Allocation<'a>>,
    cold_masks: Vec<Allocation<'a>>,
    /// By card, one `[rows, width]` result per unit slot, which lives until the slot's Spark wave lands: BF16 on one
    /// card, the FP32 half on each of two.
    hot: Vec<Allocation<'a>>,
    /// On two cards, the BF16 sum of the halves on the first one, right before a wave lands.
    hot_reduced: Option<Allocation<'a>>,
}

/// The routes of one prefill wave on one card after the split, and the place of the card's result.
#[derive(Debug, Clone, Copy)]
pub struct SplitWave {
    /// Route ids with -1 for every expert the card leaves to the Sparks.
    pub rtx_ids: CuteafdDeviceBuffer,
    /// By row, the routes the Sparks compute.
    pub cold_masks: CuteafdDeviceBuffer,
    pub hot: CuteafdDeviceBuffer,
}

impl<'a> PrefillSplit<'a> {
    /// Refuses a layer whose programs were mounted for another prefill than `split` admits.
    pub fn check_layer(family: &str, layer: usize, staging: &RoutedLayerStaging, split: &Fitq2SplitWorkSizing) -> Result<()> {
        ensure!(
            !staging.is_partial_residency() || staging.runs_ws_a8_prefill() == split.prefill.is_some(),
            "{family} partial layer {layer} and the admitted split disagree about prefill on the card"
        );
        Ok(())
    }

    /// The split a start has admitted, if any, after `online` has settled the resident map it starts from. `layers` gives
    /// each layer's offset in `host_bitsets`, which gets the second table.
    pub fn admitted(
        devices: &[Device<'a>],
        split: &Fitq2SplitWorkSizing,
        experts: usize,
        host_bitsets: &mut [u8],
        layers: &BTreeMap<usize, (usize, bool)>,
        online: Option<&mut OnlineStepDriver<'a>>,
    ) -> Result<Option<Self>> {
        let part = Part::from_env()?;
        let Some(sizing) = split.prefill else {
            ensure!(part.is_none(), "{PART_ENV} needs EXPERT_PREFILL_ON_CARD=all");
            return Ok(None);
        };
        ensure!(
            matches!(devices.len(), 1 | 2) && (devices.len() == 2) == (sizing.hot_reduced_bytes > 0),
            "split prefill was admitted for another number of cards than {}",
            devices.len()
        );
        let swapped: BTreeSet<usize> = online
            .as_ref()
            .map_or_else(Default::default, |driver| driver.observer().layer_ids().iter().copied().collect());
        let mut share = PrefillShare::all(
            host_bitsets,
            sizing.bitset_table_offset,
            cuteafd_core::expert_cache::resident_bitset_words(experts),
            layers.iter().map(|(&layer, &(offset, _))| (layer, offset, swapped.contains(&layer))),
        )?;
        if let Some(part) = part {
            ensure!(online.is_none(), "{PART_ENV} needs EXPERT_SWAP_BOUNDARY=static: a swap brings experts that are in no set");
            let (kept, held) = share.keep(&part, host_bitsets)?;
            tracing::warn!(kept, held, part = part.part, ranked = part.ranking.is_some(), "{PART_ENV}: the card computes a part of its experts in prefill");
        }
        if let Some(driver) = online {
            driver.enable_prefill_share()?;
        }
        let plane = |device: Device<'a>, bytes: u64| -> Result<Allocation<'a>> {
            Ok(Allocation::new(
                device,
                usize::try_from(bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?)
        };
        let planes = |bytes: u64| devices.iter().map(|&device| plane(device, bytes)).collect::<Result<Vec<_>>>();
        let hot_bytes = sizing.hot_slot_bytes.checked_mul(sizing.slots as u64).context("prefill hot plane overflow")?;
        Ok(Some(Self {
            share,
            sizing,
            experts,
            rtx_ids: planes(sizing.rtx_ids_bytes)?,
            cold_masks: planes(sizing.cold_masks_bytes)?,
            hot: planes(hot_bytes)?,
            hot_reduced: (sizing.hot_reduced_bytes > 0).then(|| plane(devices[0], sizing.hot_reduced_bytes)).transpose()?,
        }))
    }

    /// Splits `route_ids` of a prefill wave of `layer` in unit slot `slot` on `card` by the experts that card computes.
    /// `None` if it computes none, so that the wave goes to the Sparks as it is.
    ///
    /// # Safety
    /// `route_ids` holds `rows` rows on `stream` of `card`, whose device is current, and `bitsets` is that card's bitset
    /// buffer. Whatever reads the ids and masks is queued on `stream` before the next split there.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split(
        &self,
        library: &NativeLibrary,
        card: usize,
        layer: usize,
        slot: usize,
        rows: usize,
        route_ids: CuteafdDeviceBuffer,
        bitsets: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<Option<SplitWave>> {
        let Some(table) = self.share.device_offset(layer) else { return Ok(None) };
        let (ids, masks) = (self.rtx_ids.get(card), self.cold_masks.get(card));
        let (ids, masks) = ids.zip(masks).with_context(|| format!("split prefill has no card {card}"))?;
        let out = SplitWave {
            hot: self.hot(card, slot, rows)?,
            rtx_ids: view(ids.buffer, 0, rows * self.sizing.topk * 4)?,
            cold_masks: view(masks.buffer, 0, rows * 4)?,
        };
        // SAFETY: `hot` has checked `rows`, for which the planes were admitted; the caller guarantees the rest.
        unsafe {
            library.split_routes_by_bitset(
                route_ids.ptr,
                bitsets.ptr.wrapping_byte_add(table),
                out.rtx_ids.ptr,
                out.cold_masks.ptr,
                rows,
                self.sizing.topk,
                self.experts,
                stream,
            )?;
        }
        Ok(Some(out))
    }

    /// The card's result of the wave in `slot`.
    pub fn hot(&self, card: usize, slot: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let hot = self.hot.get(card).with_context(|| format!("split prefill has no card {card}"))?;
        ensure!(slot < self.sizing.slots, "split prefill in slot {slot}, admitted for {} slots", self.sizing.slots);
        self.check_rows(rows)?;
        let value = if self.hot.len() == 2 { 4 } else { 2 };
        view(hot.buffer, slot * usize::try_from(self.sizing.hot_slot_bytes)?, rows * self.sizing.width * value)
    }

    /// Of two cards, the place for the BF16 sum of both halves of a wave.
    pub fn hot_reduced(&self, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let sum = self.hot_reduced.as_ref().context("split prefill on one card has no halves to add")?;
        self.check_rows(rows)?;
        view(sum.buffer, 0, rows * self.sizing.width * 2)
    }

    /// Before any extent is computed from `rows`: the admission has shown that those of up to its own rows do not overflow.
    fn check_rows(&self, rows: usize) -> Result<()> {
        ensure!((1..=self.sizing.rows).contains(&rows), "split prefill of {rows} rows, admitted for {}", self.sizing.rows);
        Ok(())
    }

    /// Everything allocated on `card`, under the names of the plan.
    pub fn planes(&self, card: usize) -> impl Iterator<Item = (&'static str, &Allocation<'a>)> {
        [
            ("prefill_rtx_ids", self.rtx_ids.get(card)),
            ("prefill_cold_masks", self.cold_masks.get(card)),
            ("prefill_hot", self.hot.get(card)),
            ("prefill_hot_reduced", self.hot_reduced.as_ref().filter(|_| card == 0)),
        ]
        .into_iter()
        .filter_map(|(name, plane)| Some((name, plane?)))
    }
}

/// Runs `run` as one step of the online expert map between `begin` and `end`. The step ends also when `run` fails, so the
/// map can move again once the stream has passed it.
pub fn in_online_step<T, S>(
    owner: &mut T,
    begin: impl FnOnce(&mut T) -> Result<S>,
    run: impl FnOnce(&mut T) -> Result<()>,
    end: impl FnOnce(&mut T, S) -> Result<()>,
) -> Result<()> {
    let step = begin(owner)?;
    let result = run(owner);
    result.and(end(owner, step))
}

pub struct PrefillShare {
    /// Byte offset of this table in the bitset buffer; a layer keeps its offset from the decode table.
    table_offset: usize,
    layers: BTreeMap<usize, Layer>,
}

struct Layer {
    bitset_offset: usize,
    /// The online driver publishes this layer; the table of any other layer stays as it was at startup.
    online: bool,
    wanted: Vec<u64>,
    /// The table as last published on the device.
    published: Vec<u64>,
    dirty: bool,
}

impl PrefillShare {
    /// Startup table for `layers` (layer, decode bitset offset, swapped online), with every expert wanted. Reads the decode
    /// table, which at startup is every resident, from `host_bitsets` and writes this one behind it.
    pub fn all(
        host_bitsets: &mut [u8],
        table_offset: usize,
        words: usize,
        layers: impl IntoIterator<Item = (usize, usize, bool)>,
    ) -> Result<Self> {
        ensure!(words > 0 && table_offset % 8 == 0, "invalid prefill bitset table");
        let mut out = BTreeMap::new();
        for (layer, bitset_offset, online) in layers {
            let end = words
                .checked_mul(8)
                .and_then(|bytes| bytes.checked_add(bitset_offset))
                .filter(|&end| end <= table_offset)
                .filter(|&end| table_offset.checked_add(end).is_some_and(|end| end <= host_bitsets.len()))
                .with_context(|| format!("prefill bitset of layer {layer} outside the admitted table"))?;
            let (resident, prefill) = host_bitsets.split_at_mut(table_offset);
            let resident = &resident[bitset_offset..end];
            prefill[bitset_offset..end].copy_from_slice(resident);
            let published = resident
                .chunks_exact(8)
                .map(|word| u64::from_le_bytes(word.try_into().expect("eight bytes")))
                .collect();
            let layer_share = Layer { bitset_offset, online, wanted: vec![u64::MAX; words], published, dirty: false };
            ensure!(out.insert(layer, layer_share).is_none(), "duplicate prefill bitset layer {layer}");
        }
        Ok(Self { table_offset, layers: out })
    }

    /// Leaves all but `part` of the experts to the Sparks, in this table and in `host_bitsets`, before either is on the device. The
    /// Sparks hold all of them, and no swap is to come. How many experts the card computes, of how many it holds.
    pub(super) fn keep(&mut self, part: &Part, host_bitsets: &mut [u8]) -> Result<(u32, u32)> {
        let count = |words: &[u64]| words.iter().map(|word| word.count_ones()).sum::<u32>();
        let (mut kept, mut held) = (0, 0);
        for (&layer, share) in &mut self.layers {
            let set = part.of(layer, &share.published)?;
            (kept, held) = (kept + count(&set), held + count(&share.published));
            for (bytes, word) in host_bitsets[self.table_offset + share.bitset_offset..].chunks_exact_mut(8).zip(&set) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            share.published.copy_from_slice(&set);
            share.wanted = set;
        }
        Ok((kept, held))
    }

    /// Device offset of `layer`'s bitset if the card computes any of its experts in the next prefill wave.
    pub fn device_offset(&self, layer: usize) -> Option<usize> {
        self.layers
            .get(&layer)
            .filter(|share| share.published.iter().any(|&word| word != 0))
            .map(|share| self.table_offset + share.bitset_offset)
    }

    /// Experts of `layer` the card shall compute in prefill while it holds them. Takes effect at the next
    /// `begin_step`, like a new resident map. Residents that no Spark holds are always added.
    pub fn set_wanted(&mut self, layer: usize, wanted: &[u64]) -> Result<()> {
        let share = self.layers.get_mut(&layer).with_context(|| format!("layer {layer} has no prefill share"))?;
        ensure!(share.online, "layer {layer}: its prefill share is fixed at startup");
        ensure!(
            wanted.len() == share.wanted.len(),
            "layer {layer}: wanted prefill set has {} words, expected {}",
            wanted.len(),
            share.wanted.len()
        );
        if share.wanted != wanted {
            share.wanted.copy_from_slice(wanted);
            share.dirty = true;
        }
        Ok(())
    }

    /// Layers whose table the next step boundary must publish: `changed` resident maps and new wanted sets.
    pub(super) fn due(&self, changed: &[usize]) -> BTreeSet<usize> {
        let dirty = self.layers.iter().filter(|(_, share)| share.dirty).map(|(&layer, _)| layer);
        changed.iter().copied().chain(dirty).collect()
    }

    /// Device offset and little-endian content of `layer`'s table for the map `placement`.
    pub(super) fn table(&self, layer: usize, placement: &Placement) -> Option<(usize, Vec<u8>)> {
        let share = self.layers.get(&layer)?;
        let words = placement.on_card(&share.wanted).into_iter().flat_map(u64::to_le_bytes);
        Some((self.table_offset + share.bitset_offset, words.collect()))
    }

    /// Writes `layer`'s new table for `placement` into `staged` and returns its device offset.
    pub(super) fn publish(&mut self, layer: usize, placement: &Placement, staged: &mut [u8]) -> Result<usize> {
        let share = self.layers.get_mut(&layer).with_context(|| format!("layer {layer} has no prefill share"))?;
        ensure!(
            placement.resident.len() == share.wanted.len() && staged.len() == share.wanted.len() * 8,
            "layer {layer}: prefill bitset extent"
        );
        share.published = placement.on_card(&share.wanted);
        for (bytes, word) in staged.chunks_exact_mut(8).zip(&share.published) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        share.dirty = false;
        Ok(self.table_offset + share.bitset_offset)
    }
}
