//! Which experts of a partially cached layer the card computes in prefill (#1645).
//!
//! `prefill_on_card = resident & wanted`, a second bitset per layer next to the resident one. Decode always uses
//! the resident bitset. The wanted set may change at the same boundary as the resident map: the new table reaches
//! the device in the `begin_step` that also publishes the map.

use super::*;
use std::collections::BTreeSet;

pub struct PrefillShare {
    /// Byte offset of this table in the bitset buffer; a layer keeps its offset from the resident table.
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
    /// Startup table for `layers` (layer, resident bitset offset, swapped online), with every expert wanted. Reads the resident
    /// table from `host_bitsets` and writes this one behind it.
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

    /// Device offset of `layer`'s bitset if the card computes any of its experts in the next prefill wave.
    pub fn device_offset(&self, layer: usize) -> Option<usize> {
        self.layers
            .get(&layer)
            .filter(|share| share.published.iter().any(|&word| word != 0))
            .map(|share| self.table_offset + share.bitset_offset)
    }

    /// Experts of `layer` the card shall compute in prefill while it holds them. Takes effect at the next
    /// `begin_step`, like a new resident map. Experts that no Spark holds must always be in it.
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

    /// Device offset and little-endian content of `layer`'s table for the map `resident`.
    pub(super) fn table(&self, layer: usize, resident: &[u64]) -> Option<(usize, Vec<u8>)> {
        let share = self.layers.get(&layer)?;
        let words = resident.iter().zip(&share.wanted).flat_map(|(&resident, &wanted)| (resident & wanted).to_le_bytes());
        Some((self.table_offset + share.bitset_offset, words.collect()))
    }

    /// Writes `layer`'s new table for `resident` into `staged` and returns its device offset.
    pub(super) fn publish(&mut self, layer: usize, resident: &[u64], staged: &mut [u8]) -> Result<usize> {
        let share = self.layers.get_mut(&layer).with_context(|| format!("layer {layer} has no prefill share"))?;
        ensure!(
            resident.len() == share.wanted.len() && staged.len() == resident.len() * 8,
            "layer {layer}: prefill bitset extent"
        );
        for (word, (&resident, &wanted)) in resident.iter().zip(&share.wanted).enumerate() {
            share.published[word] = resident & wanted;
            staged[word * 8..][..8].copy_from_slice(&share.published[word].to_le_bytes());
        }
        share.dirty = false;
        Ok(self.table_offset + share.bitset_offset)
    }
}
