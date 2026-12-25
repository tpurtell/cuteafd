//! Ling V1 video uses cv2.INTER_CUBIC on RGB8. Match the OpenCV 5.1 IPP
//! 2026.1 CPU path. The non-IPP fixed-point implementation rounds differently.
use super::{Result, RgbImage, invalid};

struct Taps {
    index: [usize; 4],
    weight: [f32; 4],
}

fn taps(at: usize, input: usize, output: usize) -> Taps {
    let pos = (at as f64 + 0.5) * input as f64 / output as f64 - 0.5;
    let base = pos.floor() as isize;
    // Preserve both single-precision roundings of the distance from tap 0
    // before evaluating the cubic (a = -0.75) in double precision.
    let x = f64::from(1.0f32 + (pos - pos.floor()) as f32) - 1.0;
    let side = |t: f64| -0.75 * t * (1.0 - t) * (1.0 - t);
    let center = |t: f64| 1.0 + (1.25 * t - 2.25) * t * t;
    Taps {
        index: [-1, 0, 1, 2].map(|i| (base + i).clamp(0, input as isize - 1) as usize),
        weight: [side(x), center(x), center(1.0 - x), side(1.0 - x)].map(|v| v as f32),
    }
}

/// Resize one tightly packed RGB8 video frame with replicated borders.
/// There is no antialias widening on shrink or intermediate u8 clipping.
pub fn resize_video_cubic(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage> {
    for (w, h) in [(image.width, image.height), (width, height)] {
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 64 << 20 {
            return Err(invalid(
                "video frame dimensions must be positive and at most 64 megapixels",
            ));
        }
    }
    let (iw, ih, w, h) = (
        image.width as usize,
        image.height as usize,
        width as usize,
        height as usize,
    );
    if image.data.len() != iw * ih * 3 {
        return Err(invalid("video RGB extent differs from dimensions"));
    }
    if (iw, ih) == (w, h) {
        return Ok(image.clone());
    }
    let mut data = vec![0; w * h * 3];
    // Bound coefficient storage even for extreme aspect ratios.
    for start in (0..w).step_by(1024) {
        let columns: Vec<_> = (start..w.min(start + 1024))
            .map(|i| taps(i, iw, w))
            .collect();
        for (y, row) in data.chunks_exact_mut(w * 3).enumerate() {
            let vertical = taps(y, ih, h);
            for (x, horizontal) in columns.iter().enumerate() {
                for channel in 0..3 {
                    // The IPP RGB8 horizontal pass accumulates left to right.
                    // Vertical reduction rounds two pairs before the final sum.
                    let values = vertical.index.map(|j| {
                        let p = horizontal
                            .index
                            .map(|i| image.data[(j * iw + i) * 3 + channel] as f32);
                        let [a, b, c, d] = horizontal.weight;
                        d.mul_add(p[3], c.mul_add(p[2], b.mul_add(p[1], a * p[0])))
                    });
                    let [a, b, c, d] = vertical.weight;
                    let v =
                        a.mul_add(values[0], b * values[1]) + c.mul_add(values[2], d * values[3]);
                    row[3 * (start + x) + channel] = v.round_ties_even() as u8;
                }
            }
        }
    }
    Ok(RgbImage {
        width,
        height,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    #[ignore = "dev-tier: requires pinned Transformers COCO photos"]
    fn video_cubic_matches_opencv_ipp() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../third_party/transformers/tests/fixtures/tests_samples/COCO");
        // SHA256 of cv2.resize(rgb, (w,h), interpolation=cv2.INTER_CUBIC)
        // over the entire HWC array, including the four borders.
        for (name, w, h, digest) in [
            (
                "000000004016.png",
                640,
                448,
                "87d9e4ff02f0511df7b376fc9eb3533b665fe78cbe28789c6662cc609f94d5e8",
            ),
            (
                "000000004016.png",
                704,
                480,
                "bae794dbef6c4b9eeb4fbcddf59f20222052e2192b770da00f86ce1e12d808ff",
            ),
            (
                "000000039769.png",
                608,
                416,
                "bb1017782300896269bdad2adc193bdec01bd2fe0da136bb42a4f249803cb56f",
            ),
        ] {
            let source =
                super::super::decode(&std::fs::read(root.join(name)).unwrap(), Default::default())
                    .unwrap();
            let resized = resize_video_cubic(&source, w, h).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(resized.data)),
                digest,
                "{name} {w}x{h}"
            );
        }
    }
}
