//! Expert pull (#1518), for the hardware test only: checksums that bind delivered bytes to
//! the Spark rank, layer, expert, plane, offset and length they were asked for.
//!
//! A Spark builds its [`Table`] when it opens its ring, from plain synchronous copies of each
//! expert's part of each resident plane into ordinary memory, and publishes it as words its
//! CPU writes. The coordinator's test driver reads the table and checks every delivered
//! share against it by the expert it asked for. Neither side uses the pull's own descriptors,
//! so a selection that is wrong but consistent in itself fails too.
use super::pull_ring::{pieces, ARENA, CATALOG, PIECE};
use anyhow::{ensure, Context, Result};

/// Where a Spark's table lies in its arena, and the status word that holds its length in words.
pub const TABLE: usize = CATALOG + PIECE;
pub const TABLE_WORDS: usize = 4;
pub const CAPACITY: usize = (ARENA - TABLE) / 8;
/// Bytes of experts a Spark checksums when it opens its ring.
pub const COVERED: u64 = 256 << 20;

fn mix(value: u64) -> u64 {
    let mut x = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
fn hash(bytes: &[u8]) -> u64 {
    let mut words = bytes.chunks_exact(8);
    let mut h = bytes.len() as u64;
    for word in &mut words { h = (h ^ u64::from_le_bytes(word.try_into().expect("eight bytes"))).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29); }
    for &byte in words.remainder() { h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3); }
    h
}

/// The sum of one piece of an expert. `read(plane, offset, bytes)` gives bytes of the
/// expert's part of a plane.
fn piece_sum<'a>(rank: u8, layer: u32, expert: u32, strides: [usize; 4], piece: u64, read: impl Fn(usize, usize, usize) -> &'a [u8]) -> u64 {
    let total: usize = strides.iter().sum();
    let (from, mut left) = (piece as usize * PIECE, (total - piece as usize * PIECE).min(PIECE));
    let (mut sum, mut start, mut at) = (mix(u64::from(rank) << 56 | u64::from(layer) << 28 | u64::from(expert)), 0, from);
    for (plane, &stride) in strides.iter().enumerate() {
        if left > 0 && at < start + stride {
            let take = left.min(start + stride - at);
            sum = mix(sum ^ mix((plane as u64) << 60 | ((at - start) as u64) << 24 | take as u64) ^ hash(read(plane, at - start, take)));
            (at, left) = (at + take, left - take);
        }
        start += stride;
    }
    sum
}

/// A table in the making, one expert per step, so a worker can build it between its other work.
pub struct Build { table: Table, layout: Vec<(u32, usize, [usize; 4])>, covered: u64, layer: usize, bytes: u64, words: usize }
impl Build {
    pub fn new(rank: u8, layout: Vec<(u32, usize, [usize; 4])>, covered: u64) -> Self {
        Self { table: Table { rank, layers: Vec::new() }, layout, covered, layer: 0, bytes: 0, words: 2 }
    }
    /// Reads and sums the next expert; `true` once the table is complete.
    pub fn step(&mut self, mut read: impl FnMut(u32, u32, usize) -> Result<Vec<u8>>) -> Result<bool> {
        while let Some(&(id, experts, strides)) = self.layout.get(self.layer) {
            if self.table.layers.len() == self.layer {
                self.table.layers.push(LayerSums { id, strides, experts: Vec::new() });
                self.words += 6;
            }
            let total = strides.iter().sum::<usize>() as u64;
            let count = pieces(total) as usize;
            let expert = self.table.layers[self.layer].experts.len() as u32;
            if expert as usize == experts || total == 0 || self.bytes + total > self.covered || self.words + count > CAPACITY {
                self.layer += 1;
                continue;
            }
            let planes = [read(id, expert, 0)?, read(id, expert, 1)?, read(id, expert, 2)?, read(id, expert, 3)?];
            ensure!(planes.iter().map(Vec::len).eq(strides), "layer {id} expert {expert}: the planes read are not the layout's sizes");
            let rank = self.table.rank;
            self.table.layers[self.layer].experts.push((0..count as u64).map(|piece| piece_sum(rank, id, expert, strides, piece, |plane, at, len| &planes[plane][at..at + len])).collect());
            (self.bytes, self.words) = (self.bytes + total, self.words + count);
            return Ok(false);
        }
        Ok(true)
    }
    pub fn table(&self) -> &Table { &self.table }
}

#[derive(Debug, Clone, PartialEq)]
struct LayerSums { id: u32, strides: [usize; 4], experts: Vec<Vec<u64>> }
/// One Spark's sums: its launch rank, and per layer the plane strides and, for the experts it
/// covers, a sum per piece.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Table { rank: u8, layers: Vec<LayerSums> }
impl Table {
    /// Covers experts in layer order until `covered` bytes or the arena's room are used.
    /// `read(layer, expert, plane)` gives the expert's part of that plane.
    pub fn build(rank: u8, layers: &[(u32, usize, [usize; 4])], covered: u64, mut read: impl FnMut(u32, u32, usize) -> Result<Vec<u8>>) -> Result<Self> {
        let mut build = Build::new(rank, layers.to_vec(), covered);
        while !build.step(&mut read)? {}
        Ok(build.table)
    }

    /// The rank the Spark's worker was launched with.
    pub fn rank(&self) -> u8 { self.rank }

    pub fn covered(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.layers.iter().flat_map(|layer| (0..layer.experts.len() as u32).map(move |expert| (layer.id, expert)))
    }

    pub fn words(&self) -> Vec<u64> {
        let mut words = vec![u64::from(self.rank), self.layers.len() as u64];
        for layer in &self.layers {
            words.extend([u64::from(layer.id), layer.experts.len() as u64]);
            words.extend(layer.strides.map(|stride| stride as u64));
        }
        words.extend(self.layers.iter().flat_map(|layer| layer.experts.iter().flatten()));
        words
    }

    pub fn parse(words: &[u64]) -> Result<Self> {
        let (&[rank, layers], rest) = words.split_first_chunk::<2>().context("empty checksum table")?;
        ensure!(rank < 8, "checksum table of rank {rank}");
        // Nothing is allocated for a count before the words it stands for are known to be there.
        ensure!(layers <= rest.len() as u64 / 6, "checksum table of {layers} layers in {} words", words.len());
        let (headers, mut rest) = rest.split_at(layers as usize * 6);
        let mut table = Vec::with_capacity(layers as usize);
        for header in headers.chunks_exact(6) {
            let (id, experts, strides) = (header[0], header[1], [header[2], header[3], header[4], header[5]]);
            let total = strides.iter().try_fold(0u64, |sum, &stride| sum.checked_add(stride)).filter(|&total| total <= u64::from(u32::MAX));
            let count = pieces(total.with_context(|| format!("checksum table: layer {id} has experts of more than 4 GiB"))?);
            ensure!(id <= u64::from(u32::MAX) && (experts == 0 || count > 0) && experts.checked_mul(count).is_some_and(|sums| sums <= rest.len() as u64),
                "checksum table: layer {id} has {experts} experts of {count} pieces, {} words are left", rest.len());
            let (sums, tail) = rest.split_at((experts * count) as usize);
            table.push(LayerSums { id: id as u32, strides: strides.map(|stride| stride as usize),
                experts: if count == 0 { Vec::new() } else { sums.chunks_exact(count as usize).map(<[u64]>::to_vec).collect() } });
            rest = tail;
        }
        ensure!(rest.is_empty(), "checksum table has {} words too many", rest.len());
        Ok(Self { rank: rank as u8, layers: table })
    }

    /// Checks what Spark `rank` delivered for (`layer`, `expert`): `share` must be the
    /// expert's parts of the four planes, back to back. Returns the pieces compared.
    pub fn verify(&self, rank: u8, layer: u32, expert: u32, share: &[u8]) -> Result<usize> {
        let sums = self.layers.iter().find(|candidate| candidate.id == layer).context("the table does not hold the layer")?;
        let expected = sums.experts.get(expert as usize).context("the table does not cover the expert")?;
        ensure!(share.len() == sums.strides.iter().sum::<usize>(), "{} B delivered, the Spark's layout says {}", share.len(), sums.strides.iter().sum::<usize>());
        let starts = [0, sums.strides[0], sums.strides[0] + sums.strides[1], sums.strides[0] + sums.strides[1] + sums.strides[2]];
        for (piece, &sum) in expected.iter().enumerate() {
            let got = piece_sum(rank, layer, expert, sums.strides, piece as u64, |plane, at, len| &share[starts[plane] + at..][..len]);
            ensure!(got == sum, "rank {rank} layer {layer} expert {expert} piece {piece}: delivered bytes sum to {got:#x}, the Spark's resident bytes to {sum:#x}");
        }
        Ok(expected.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRIDES: [usize; 4] = [700_000, 64, 300_000, 4096];
    fn byte(layer: u32, expert: u32, plane: usize, at: usize) -> u8 { (layer as usize * 131 + expert as usize * 31 + plane * 7 + at * 3 + at / 251) as u8 }
    fn plane(layer: u32, expert: u32, plane: usize) -> Vec<u8> { (0..STRIDES[plane]).map(|at| byte(layer, expert, plane, at)).collect() }
    fn share(layer: u32, expert: u32) -> Vec<u8> { (0..4).flat_map(|p| plane(layer, expert, p)).collect() }
    fn table(rank: u8) -> Table {
        Table::build(rank, &[(3, 4, STRIDES), (7, 2, STRIDES)], u64::MAX, |layer, expert, p| Ok(plane(layer, expert, p))).unwrap()
    }

    #[test]
    fn a_delivered_share_is_bound_to_rank_layer_expert_plane_offset_and_length() {
        let sums = table(2);
        assert_eq!(Table::parse(&sums.words()).unwrap(), sums);
        assert_eq!((sums.rank(), sums.covered().count()), (2, 6));
        assert_eq!(sums.verify(2, 3, 1, &share(3, 1)).unwrap(), 2, "two pieces of 512 KiB");
        // A selection that is consistent in itself but not what was asked for.
        assert!(sums.verify(2, 3, 1, &share(3, 2)).is_err(), "another expert's bytes");
        assert!(sums.verify(2, 3, 1, &share(7, 1)).is_err(), "the same expert of another layer");
        assert!(sums.verify(1, 3, 1, &share(3, 1)).is_err(), "another Spark's rank");
        let mut swapped = plane(3, 1, 2);
        swapped.extend(plane(3, 1, 1));
        swapped.extend(plane(3, 1, 0));
        swapped.extend(plane(3, 1, 3));
        assert_eq!(swapped.len(), share(3, 1).len());
        assert!(sums.verify(2, 3, 1, &swapped).is_err(), "the right planes in the wrong order");
        let mut shifted = share(3, 1);
        shifted.rotate_left(8);
        assert!(sums.verify(2, 3, 1, &shifted).is_err(), "the right bytes at the wrong offset");
        let mut flipped = share(3, 1);
        flipped[900_000] ^= 1;
        assert!(sums.verify(2, 3, 1, &flipped).is_err(), "one bit");
        assert!(sums.verify(2, 3, 1, &share(3, 1)[..1000]).is_err(), "too short");
        assert!(sums.verify(2, 3, 9, &share(3, 1)).is_err() && sums.verify(2, 5, 0, &share(3, 1)).is_err(), "not covered");
    }

    #[test]
    fn coverage_stops_at_the_byte_bound() {
        let total: u64 = STRIDES.iter().sum::<usize>() as u64;
        let sums = Table::build(0, &[(3, 4, STRIDES), (7, 2, STRIDES)], 3 * total, |layer, expert, p| Ok(plane(layer, expert, p))).unwrap();
        assert_eq!(sums.covered().collect::<Vec<_>>(), [(3, 0), (3, 1), (3, 2)]);
        assert_eq!(Table::parse(&sums.words()).unwrap(), sums);
    }

    #[test]
    fn a_malformed_table_is_refused_before_anything_is_allocated_for_it() {
        let stride = PIECE as u64;
        // An expert count the words cannot hold, an expert count without pieces, sizes that overflow.
        assert!(Table::parse(&[0, 1, 3, u64::MAX, stride, 0, 0, 0]).is_err());
        assert!(Table::parse(&[0, 1, 3, 1 << 40, stride, 0, 0, 0, 1, 2]).is_err());
        assert!(Table::parse(&[0, 1, 3, 5, 0, 0, 0, 0]).is_err());
        assert!(Table::parse(&[0, 1, 3, 1, u64::MAX, u64::MAX, 0, 0, 1]).is_err());
        assert!(Table::parse(&[0, 1, 3, 1, u64::MAX, 1, 0, 0, 1]).is_err());
        assert!(Table::parse(&[0, u64::MAX]).is_err());
        assert!(Table::parse(&[0, 1, 3, 2, stride, 0, 0, 0, 1, 2]).is_ok());
    }

    #[test]
    fn a_table_built_an_expert_per_step_is_the_same_table() {
        let layout = vec![(3, 4, STRIDES), (5, 0, STRIDES), (7, 2, STRIDES)];
        let whole = Table::build(1, &layout, u64::MAX, |layer, expert, p| Ok(plane(layer, expert, p))).unwrap();
        let (mut build, mut reads, mut steps) = (Build::new(1, layout, u64::MAX), 0, 0);
        loop {
            let before = reads;
            let done = build.step(|layer, expert, p| { reads += 1; Ok(plane(layer, expert, p)) }).unwrap();
            assert_eq!(reads - before, if done { 0 } else { 4 }, "one expert's four planes per step");
            if done { break; }
            steps += 1;
        }
        assert_eq!((steps, build.table() == &whole, whole.covered().count()), (6, true, 6));
        assert!(Build::new(0, Vec::new(), u64::MAX).step(|_, _, _| unreachable!()).unwrap());
    }
}
