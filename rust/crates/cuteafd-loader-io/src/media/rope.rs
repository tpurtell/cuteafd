//! Interleaved M-RoPE positions (T,H,W) for still images, shared by Qwen4 and
//! GLM-5.4: both references place an image at `[s, s+row, s+column]` and resume
//! text at `s + max(rows, columns)`. Logical row ids remain authoritative for
//! paging and causality; these coordinates are read only at rotary sites.
use thiserror::Error;

/// An expanded image's first placeholder row and unmerged patch grid (T,H,W).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    pub start: usize,
    pub grid: [usize; 3],
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RopeError {
    #[error("M-RoPE requires a positive spatial merge size")]
    MergeSize,
    #[error("image {0} needs a nonempty, merge-aligned still-image grid (T=1)")]
    Grid(usize),
    #[error("image {0} spans overlap, are out of order, or exceed the native prompt")]
    Span(usize),
    #[error("image placeholders and span grids disagree at native row {0}")]
    Placeholder(usize),
    #[error("rotary position exceeds the i32 table range")]
    PositionOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Span {
    start: usize,
    end: usize,
    base: i64,
    width: usize,
    delta_after: i64,
}

/// Immutable request metadata, recomputed from native ids and image grids on
/// restore, not stored in a prefix mark. Empty metadata is the text-only path.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RopePositions {
    spans: Vec<Span>,
}

impl RopePositions {
    pub fn new(native_ids: &[u32], images: &[ImageSpan], image_token: u32, merge: usize)
        -> Result<Self, RopeError> {
        if merge == 0 {
            return Err(RopeError::MergeSize);
        }
        let mut spans = Vec::with_capacity(images.len());
        let (mut end, mut delta) = (0, 0i64);
        for (i, image) in images.iter().enumerate() {
            let [t, h, w] = image.grid;
            if t != 1 || h == 0 || w == 0 || h % merge != 0 || w % merge != 0 {
                return Err(RopeError::Grid(i));
            }
            let (height, width) = (h / merge, w / merge);
            let len = height.checked_mul(width).ok_or(RopeError::PositionOverflow)?;
            let next = image.start.checked_add(len).ok_or(RopeError::PositionOverflow)?;
            if image.start < end || next > native_ids.len() {
                return Err(RopeError::Span(i));
            }
            if let Some(row) = native_ids[end..image.start].iter().position(|&id| id == image_token) {
                return Err(RopeError::Placeholder(end + row));
            }
            if let Some(row) = native_ids[image.start..next].iter().position(|&id| id != image_token) {
                return Err(RopeError::Placeholder(image.start + row));
            }
            let base = i64::try_from(image.start).map_err(|_| RopeError::PositionOverflow)? + delta;
            let extent = i64::try_from(height.max(width)).map_err(|_| RopeError::PositionOverflow)?;
            i32::try_from(base + extent - 1).map_err(|_| RopeError::PositionOverflow)?;
            delta += extent - i64::try_from(len).map_err(|_| RopeError::PositionOverflow)?;
            spans.push(Span { start: image.start, end: next, base, width, delta_after: delta });
            end = next;
        }
        if let Some(row) = native_ids[end..].iter().position(|&id| id == image_token) {
            return Err(RopeError::Placeholder(end + row));
        }
        let positions = Self { spans };
        if !native_ids.is_empty() {
            positions.at(native_ids.len() - 1)?;
        }
        Ok(positions)
    }

    /// Coordinates of a prompt, decode, verify or MTP row. A block key must
    /// call this at the logical block-start row, even across a chunk boundary.
    pub fn at(&self, row: usize) -> Result<[i32; 3], RopeError> {
        let n = self.spans.partition_point(|span| span.start <= row);
        if let Some(span) = n.checked_sub(1).map(|i| &self.spans[i]) {
            if row < span.end {
                let offset = row - span.start;
                let base = span.base;
                let r = i64::try_from(offset / span.width).map_err(|_| RopeError::PositionOverflow)?;
                let c = i64::try_from(offset % span.width).map_err(|_| RopeError::PositionOverflow)?;
                return Ok([to_i32(base)?, to_i32(base + r)?, to_i32(base + c)?]);
            }
        }
        let delta = n.checked_sub(1).map_or(0, |i| self.spans[i].delta_after);
        let position = i64::try_from(row).map_err(|_| RopeError::PositionOverflow)?
            .checked_add(delta).ok_or(RopeError::PositionOverflow)?;
        Ok([to_i32(position)?; 3])
    }

    pub fn delta(&self) -> i64 {
        self.spans.last().map_or(0, |s| s.delta_after)
    }
}

/// Which of T (0), H (1) and W (2) each frequency pair reads, for an interleaved
/// `mrope_section` (pairs per axis): the axes take turns, and one whose pairs are
/// used up passes its turn to the next. The angle of pair `j` is
/// `positions[axes[j]] as f32 * inv_freq[j]`.
pub fn mrope_axes(section: [usize; 3]) -> Vec<u8> {
    let mut left = section;
    (0..section.iter().sum()).map(|pair| {
        let axis = (0..3).map(|step| (pair + step) % 3).find(|&axis| left[axis] > 0)
            .expect("one axis still has pairs");
        left[axis] -= 1;
        axis as u8
    }).collect()
}

fn to_i32(position: i64) -> Result<i32, RopeError> {
    i32::try_from(position).map_err(|_| RopeError::PositionOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    const IMAGE: u32 = 248056;

    #[test]
    fn reference_get_rope_index_fifty_layouts() {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../scripts/fixtures/qwen4-rope-positions.json")).unwrap();
        let cases = fixtures["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 50);
        for case in cases {
            let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let images: Vec<ImageSpan> = case["images"].as_array().unwrap().iter().map(|v| ImageSpan {
                start: v["start"].as_u64().unwrap() as usize,
                grid: std::array::from_fn(|i| v["grid"][i].as_u64().unwrap() as usize),
            }).collect();
            let positions = RopePositions::new(&ids, &images, IMAGE, 2).unwrap();
            assert_eq!(positions.delta(), case["delta"].as_i64().unwrap());
            // Restore rebuilds metadata from this request's native spans, not
            // the cached mark. Both row and block-start lookups survive it.
            let restored = RopePositions::new(&ids, &images, IMAGE, 2).unwrap();
            assert_eq!(positions, restored);
            for (row, expected) in case["positions"].as_array().unwrap().iter().enumerate() {
                let expected: [i32; 3] = std::array::from_fn(|i| expected[i].as_i64().unwrap() as i32);
                assert_eq!(positions.at(row).unwrap(), expected, "case {} row {row}", case["name"]);
                // Same lookup after arbitrary chunk/prefix boundaries; pooled keys
                // rotate at the group start, not end coordinates minus three.
                assert_eq!(restored.at(row).unwrap(), expected);
                assert_eq!(restored.at(row - row % 4).unwrap(), positions.at(row - row % 4).unwrap());
            }
            let next = (ids.len() as i64 + positions.delta()) as i32;
            assert_eq!(positions.at(ids.len()).unwrap(), [next; 3]);
            assert_eq!(positions.at(ids.len() + 63).unwrap(), [next + 63; 3]);
        }
    }

    /// GLM-5.4: prompts up to two 8000-token images, generated rows, and lookups
    /// by prefill unit against the reference's own functions
    /// (`scripts/qualify/media/glm54-rope-goldens.py`).
    #[test]
    fn glm54_reference_positions_and_generation() {
        use sha2::{Digest, Sha256};
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../scripts/fixtures/glm54-rope-positions.json")).unwrap();
        let id = |name: &str| fixture[name].as_u64().unwrap() as u32;
        let (image, begin, end) = (id("image_token"), id("begin"), id("end"));
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 18);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let mut ids = vec![id("text_token"); case["length"].as_u64().unwrap() as usize];
            let mut images = Vec::new();
            for v in case["images"].as_array().unwrap() {
                let span = ImageSpan { start: v["start"].as_u64().unwrap() as usize,
                    grid: std::array::from_fn(|i| v["grid"][i].as_u64().unwrap() as usize) };
                let len = span.grid[1] * span.grid[2] / 4;
                ids[span.start - 1] = begin;
                ids[span.start..span.start + len].fill(image);
                ids[span.start + len] = end;
                images.push(span);
            }
            let positions = RopePositions::new(&ids, &images, image, 2).unwrap();
            assert_eq!(positions.delta(), case["delta"].as_i64().unwrap(), "{name}");
            assert!(positions.delta() <= 0, "{name}");
            // Gather the way prefill does, unit by unit: an image may span several.
            for unit in [1, 512, 4096, ids.len()] {
                let mut hash = Sha256::new();
                for start in (0..ids.len()).step_by(unit) {
                    for row in start..(start + unit).min(ids.len()) {
                        let at = positions.at(row).unwrap();
                        assert!(at.iter().all(|&p| p >= 0 && p as usize <= row), "{name} row {row}");
                        at.iter().for_each(|p| hash.update(p.to_le_bytes()));
                        if let Some(expected) = case.get("positions") {
                            assert_eq!(at, triple(&expected[row]), "{name} row {row}");
                        }
                        if images.is_empty() { assert_eq!(at, [row as i32; 3]); }
                    }
                }
                assert_eq!(format!("{:x}", hash.finalize()), case["sha256"].as_str().unwrap(), "{name} unit {unit}");
            }
            for (i, expected) in case["generated"].as_array().unwrap().iter().enumerate() {
                assert_eq!(positions.at(ids.len() + i).unwrap(), triple(expected), "{name} generated row {i}");
            }
        }
    }

    fn triple(v: &serde_json::Value) -> [i32; 3] {
        std::array::from_fn(|i| v[i].as_i64().unwrap() as i32)
    }

    /// The axis of each pair shows in its angle only where T, H and W differ.
    #[test]
    fn glm54_axes_give_the_reference_angles_for_unequal_positions() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../scripts/fixtures/glm54-rope-positions.json")).unwrap();
        let bits = |v: &serde_json::Value| -> Vec<u32> {
            v.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
        let axes = mrope_axes([8, 12, 12]);
        assert_eq!(axes, bits(&fixture["axes"]).iter().map(|&a| a as u8).collect::<Vec<_>>());
        assert_eq!(axes[24..], [1, 1, 2, 1, 1, 2, 2, 2]);
        let inv_freq = bits(&fixture["inv_freq_bits"]);
        for (point, expected) in fixture["points"].as_array().unwrap().iter().zip(fixture["angle_bits"].as_array().unwrap()) {
            let at = triple(point);
            let angles: Vec<u32> = axes.iter().zip(&inv_freq)
                .map(|(&axis, &f)| (at[axis as usize] as f32 * f32::from_bits(f)).to_bits()).collect();
            assert_eq!(angles, bits(expected), "{at:?}");
        }
        assert_eq!(mrope_axes([2, 0, 1]), [0, 2, 0]);
        assert!(mrope_axes([0, 0, 0]).is_empty());
    }

    #[test]
    fn text_rows_and_i32_boundary() {
        let positions = RopePositions::default();
        for row in [0, 1, 3, 64, 4096, 1_048_575, i32::MAX as usize] {
            assert_eq!(positions.at(row).unwrap(), [row as i32; 3]);
        }
        assert_eq!(positions.at(i32::MAX as usize + 1), Err(RopeError::PositionOverflow));
        assert_eq!(positions.at(usize::MAX), Err(RopeError::PositionOverflow));
    }

    #[test]
    fn block_start_may_cross_text_image_or_chunk_boundary() {
        let ids = [10, 248053, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, 248054];
        let positions = RopePositions::new(&ids, &[ImageSpan { start: 2, grid: [1, 4, 6] }], IMAGE, 2).unwrap();
        assert_eq!(positions.at(3).unwrap(), [2, 2, 3]);
        assert_eq!(positions.at(0).unwrap(), [0; 3]);
        assert_eq!(positions.at(7).unwrap(), [2, 3, 4]);
        assert_eq!(positions.at(4).unwrap(), [2, 2, 4]);
        assert_eq!(positions.at(8).unwrap(), [5; 3]);
    }

    #[test]
    fn reject_bad_grids_spans_and_non_native_ids() {
        let span = ImageSpan { start: 1, grid: [1, 2, 2] };
        assert_eq!(RopePositions::new(&[10, IMAGE], &[span], IMAGE, 0), Err(RopeError::MergeSize));
        for grid in [[0, 2, 2], [2, 2, 2], [1, 0, 2], [1, 3, 2]] {
            assert_eq!(RopePositions::new(&[10, IMAGE], &[ImageSpan { grid, ..span }], IMAGE, 2), Err(RopeError::Grid(0)));
        }
        assert_eq!(RopePositions::new(&[10], &[span], IMAGE, 2), Err(RopeError::Span(0)));
        assert_eq!(RopePositions::new(&[10, IMAGE], &[span, span], IMAGE, 2), Err(RopeError::Span(1)));
        assert_eq!(RopePositions::new(&[10, 0x8000_1234], &[span], IMAGE, 2), Err(RopeError::Placeholder(1)));
        assert_eq!(RopePositions::new(&[IMAGE], &[], IMAGE, 2), Err(RopeError::Placeholder(0)));
    }
}
