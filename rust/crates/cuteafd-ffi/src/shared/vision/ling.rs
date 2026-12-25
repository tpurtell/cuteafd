use super::{NativeVision, VisionError};

/// Native profile ID shared with LING_STILL in vision_qwen.cuh.
pub const LING_STILL: u32 = 8;

impl NativeVision {
    /// Private qualification on consecutive resized RGB8 HWC frames. Each
    /// call drains one temporal pair (or singleton). Discard all
    /// output on error, as earlier pairs may have completed.
    pub fn encode_ling_video_grid_into(
        &mut self,
        rgb: &[u8],
        frames_hw: [usize; 3],
        lut: &[f32; 768],
        output: &mut [u16],
        grid: usize,
    ) -> Result<(), VisionError> {
        let pair = self.ling_pair.ok_or(VisionError::InvalidInput(
            "expected a Ling vision owner with cuteafd_vision_encode_ling_pair",
        ))?;
        let [frames, h, w] = frames_hw;
        let (frame_bytes, grid_elements) = clip_layout(
            frames_hw,
            self.max_tokens,
            self.output_width,
            rgb.len(),
            output.len(),
        )?;
        let ((range, encode), dst) = temporal_groups(frames, frame_bytes, pair, self.encode)
            .zip(output.chunks_exact_mut(grid_elements))
            .nth(grid)
            .ok_or(VisionError::InvalidInput("Ling video grid out of range"))?;
        let src = &rgb[range];
        // SAFETY: layout checked for every frame and projected grid before
        // dispatch. The synchronous owner drains before releasing borrows.
        super::check(unsafe {
            encode(
                self.owner,
                src.as_ptr(),
                src.len() as u64,
                lut.as_ptr(),
                h as i32,
                w as i32,
                dst.as_mut_ptr(),
                std::mem::size_of_val(dst) as u64,
                None,
                std::ptr::null_mut(),
            )
        })?;
        Ok(())
    }
}

// The still kernel reads the same canvas for both temporal slots, so
// dispatching a final singleton to it duplicates that frame without a copy.
fn temporal_groups<T: Copy>(
    frames: usize,
    bytes: usize,
    pair: T,
    still: T,
) -> impl Iterator<Item = (std::ops::Range<usize>, T)> {
    (0..frames).step_by(2).map(move |i| {
        let end = (i + 2).min(frames);
        (
            i * bytes..end * bytes,
            if end - i == 2 { pair } else { still },
        )
    })
}

fn clip_layout(
    [frames, h, w]: [usize; 3],
    max_tokens: usize,
    output_width: usize,
    rgb_bytes: usize,
    output_elements: usize,
) -> Result<(usize, usize), VisionError> {
    let invalid = || VisionError::InvalidInput("Ling video RGB/grid/output extent mismatch");
    let patches = h.checked_mul(w).ok_or_else(invalid)?;
    // Native valid_qwen bounds each Ling grid to at most 4096 merged rows.
    if frames == 0 || h < 2 || w < 2 || h % 2 != 0 || w % 2 != 0 || patches / 4 > max_tokens {
        return Err(invalid());
    }
    let frame_bytes = patches * 16 * 16 * 3;
    let grid_elements = (patches / 4)
        .checked_mul(output_width)
        .filter(|&n| n > 0)
        .ok_or_else(invalid)?;
    if frame_bytes.checked_mul(frames) != Some(rgb_bytes)
        || grid_elements.checked_mul(frames.div_ceil(2)) != Some(output_elements)
    {
        return Err(invalid());
    }
    Ok((frame_bytes, grid_elements))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ling_video_groups_keep_an_odd_tail_for_the_repeating_still_kernel() {
        let ranges = |n| temporal_groups(n, 10, "pair", "still").collect::<Vec<_>>();
        assert_eq!(ranges(1), [(0..10, "still")]);
        assert_eq!(ranges(4), [(0..20, "pair"), (20..40, "pair")]);
        assert_eq!(
            ranges(5),
            [(0..20, "pair"), (20..40, "pair"), (40..50, "still")]
        );
    }

    #[test]
    fn ling_video_validates_full_clip_before_dispatch() {
        let bytes = 4 * 6 * 16 * 16 * 3;
        let elements = 6 * 4096;
        let layout = |grid, input, output| clip_layout(grid, 6, 4096, input, output);
        assert_eq!(
            layout([3, 4, 6], bytes * 3, elements * 2).unwrap(),
            (bytes, elements)
        );
        assert!(layout([0, 4, 6], 0, 0).is_err());
        assert!(layout([3, 4, 6], bytes * 3 - 1, elements * 2).is_err());
        assert!(layout([3, 4, 6], bytes * 3, elements).is_err());
        assert!(layout([2, 3, 8], bytes * 2, elements).is_err());
        assert!(layout([1, 8, 6], bytes * 2, elements * 2).is_err());
        assert!(layout([usize::MAX, 4, 6], 0, 0).is_err());
        assert!(layout([2, usize::MAX, 6], 0, 0).is_err());
    }
}
