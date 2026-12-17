//! Physical layouts for independently retired V4.1 workspace sets.
use anyhow::{ensure, Result};
use cuteafd_core::aligned_device::DEVICE_ALIGN_64K;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

const ALIGN_256: usize = WeightArenaLayout::ALIGNMENT;

fn layout(
    component: &str,
    planes: impl IntoIterator<Item = (String, usize, usize)>,
) -> Result<WeightArenaLayout> {
    WeightArenaLayout::new_aligned_64k(
        format!("v41/{component}"),
        planes.into_iter().map(|(name, bytes, align)| (name, bytes.max(1), align)),
    )
}

pub fn hc(rows: usize) -> Result<WeightArenaLayout> {
    ensure!((1..=8256).contains(&rows), "invalid mHC workspace rows");
    // Place `normalized` (the activation feeding every downstream decode GEMM/trellis/EXL3 op)
    // first at offset 0 (64 KiB aligned). Placing the 5 large row planes before the small
    // mHC scalars keeps internal padding identical to 256-byte packing while also landing
    // `collapsed`, `sublayer`, `residual`, and `output` on 64 KiB boundaries at 64/8256 rows.
    layout(
        "hc",
        [
            ("normalized", 10240, DEVICE_ALIGN_64K),
            ("collapsed", 10240, ALIGN_256),
            ("sublayer", 10240, ALIGN_256),
            ("residual", 40960, ALIGN_256),
            ("output", 40960, ALIGN_256),
            ("incoming_pre", 16, ALIGN_256),
            ("next_pre", 16, ALIGN_256),
            ("post", 16, ALIGN_256),
            ("comb", 64, ALIGN_256),
        ]
        .map(|(name, stride, align)| (name.into(), rows * stride, align)),
    )
}

/// `fp8_scratch` is the FP8 kernel's; an EXL3 matrix runs over its owner's scratch (`v41_routes`), outside this arena.
pub fn window(rows: usize, unit: usize, layers: &[usize], fp8_scratch: Option<usize>) -> Result<WeightArenaLayout> {
    ensure!(unit > 0 && unit <= rows && rows <= 8256 && !layers.is_empty(), "invalid window workspace geometry");
    // `input` (unit * 10240 is an exact multiple of 64 KiB for 64/2752 rows) precedes `scratch`
    // (whose rotated-first ProjectionScratch puts `rotated` at offset 0), giving both 64 KiB
    // alignment with zero internal padding at decode/prefill row counts.
    let mut planes = vec![("input".into(), unit * 10240, DEVICE_ALIGN_64K)];
    planes.extend(fp8_scratch.map(|bytes| ("scratch".into(), bytes, DEVICE_ALIGN_64K)));
    planes.extend([
        ("projected".into(), unit * 1024, ALIGN_256),
        ("normalized".into(), unit * 1024, ALIGN_256),
        ("positions".into(), unit * 8, ALIGN_256),
        ("frequencies".into(), unit * 256, ALIGN_256),
    ]);
    planes.extend(fp8_scratch.map(|_| ("alpha".into(), 4, ALIGN_256)));
    for layer in layers {
        planes.extend(
            [("values", 512), ("scales", 16), ("destinations", 8)]
                .map(|(name, stride)| (format!("layer{layer}.{name}"), rows * stride, ALIGN_256)),
        );
    }
    layout("window-proposal", planes)
}

pub fn engram(unit: usize, scratch: usize) -> Result<WeightArenaLayout> {
    ensure!((1..=4096).contains(&unit), "invalid Engram workspace unit");
    layout(
        "engram-layer",
        [
            ("embeddings", unit * 24 * 512, DEVICE_ALIGN_64K),
            ("output", unit * 40960, DEVICE_ALIGN_64K),
            ("residual", unit * 40960, DEVICE_ALIGN_64K),
            ("projected", unit * 51200, DEVICE_ALIGN_64K),
            ("scratch", scratch, DEVICE_ALIGN_64K),
            ("text_mask", unit, ALIGN_256),
            ("alpha", 4, ALIGN_256),
        ]
        .map(|(name, bytes, align)| (name.into(), bytes, align)),
    )
}

/// `fp8_scratch` as in [`window`].
pub fn projection(rows: usize, k: usize, n: usize, fp8_scratch: Option<usize>, owned_input: bool) -> Result<WeightArenaLayout> {
    ensure!((1..=4096).contains(&rows) && k > 0 && n > 0, "invalid draft projection geometry");
    let mut planes = Vec::with_capacity(4);
    if owned_input {
        planes.push(("input".into(), rows * k * 2, DEVICE_ALIGN_64K));
    }
    planes.extend(fp8_scratch.map(|bytes| ("scratch".into(), bytes, DEVICE_ALIGN_64K)));
    planes.push(("output".into(), rows * n * 2, ALIGN_256));
    planes.extend(fp8_scratch.map(|_| ("alpha".into(), 4, ALIGN_256)));
    layout("draft-projection", planes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::aligned_device::aligned_64k_raw_bytes;

    #[test]
    fn census9_components_match_payloads_and_independent_backing_tails() -> Result<()> {
        use cuteafd_loader_placement::placement::planner::independent_backing_slack;
        // #1714 census9: V4.1 Flash, one RTX + three Sparks, decode 64,
        // prefill 2752 x 3. Each entry is an independently retired storage set.
        let hc_sets = [64; 4].into_iter().chain([40; 12]).chain([8256; 2])
            .map(hc).collect::<Result<Vec<_>>>()?;
        let layers = (0..40).collect::<Vec<_>>();
        let window_sets = vec![window(64, 64, &layers, Some(629760))?,
            window(64, 64, &layers, Some(629760))?, window(8256, 2752, &layers, Some(22912000))?];
        let engram_sets = [64; 4].into_iter().map(|rows| engram(rows, 587776))
            .chain([2752; 2].into_iter().map(|rows| engram(rows, 27326464)))
            .collect::<Result<Vec<_>>>()?;
        let mut projection_sets = Vec::new();
        for _ in 0..6 {
            for (k, n, scratch) in [(5120, 1280, 146432), (1280, 32768, 918528),
                (5120, 512, 714752), (8192, 5120, 923648)] {
                projection_sets.push(projection(40, k, n, Some(scratch), true)?);
            }
        }
        for (rows, scratch) in [(64, 1509376), (2752, 68356096)] {
            projection_sets.push(projection(rows, 15360, 5120, Some(scratch), true)?);
        }
        for _ in 0..3 {
            for (rows, scratch) in [(64, 629760), (2752, 22912000)] {
                projection_sets.push(projection(rows, 5120, 512, Some(scratch), false)?);
            }
        }
        for (sets, old_count, old_payload, new_payload, old_tail, new_tail) in [
            (hc_sets, 162, 1_944_746_496, 1_945_930_752, 38_535_168, 25_392_128),
            (window_sets, 381, 240_074_252, 240_271_616, 86_664_192, 2_998_016),
            (engram_sets, 42, 894_559_896, 894_954_008, 29_495_296, 2_627_048),
            (projection_sets, 122, 309_213_312, 312_072_320, 18_226_176, 15_713_188),
        ] {
            let old_requests = sets.iter().flat_map(|set| set.views().values()
                .map(|view| view.bytes() as u64)).collect::<Vec<_>>();
            let new_requests = sets.iter().map(|set| set.bytes() as u64).collect::<Vec<_>>();
            assert_eq!(old_requests.len(), old_count);
            assert_eq!(old_requests.iter().sum::<u64>(), old_payload);
            assert_eq!(new_requests.iter().sum::<u64>(), new_payload);
            assert_eq!(independent_backing_slack(old_requests)?, old_tail);
            assert_eq!(independent_backing_slack(new_requests)?, new_tail);
        }
        Ok(())
    }

    #[test]
    fn packed_components_preserve_planes_and_one_physical_extent() -> Result<()> {
        for rows in [1, 16, 64, 256, 4096] {
            let hc_layout = hc(rows)?;
            assert_eq!(hc_layout.view("normalized").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            let win_layout = window(rows, rows, &(0..40).collect::<Vec<_>>(), Some(12345))?;
            assert_eq!(win_layout.view("input").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            assert_eq!(win_layout.view("scratch").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            let eng_layout = engram(rows, 12345)?;
            for name in ["embeddings", "output", "residual", "projected", "scratch"] {
                assert_eq!(eng_layout.view(name).unwrap().offset() % DEVICE_ALIGN_64K, 0);
            }
            let proj_owned = projection(rows, 5120, 512, Some(12345), true)?;
            assert_eq!(proj_owned.view("input").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            assert_eq!(proj_owned.view("scratch").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            let proj_borrowed = projection(rows, 5120, 512, Some(12345), false)?;
            assert_eq!(proj_borrowed.view("scratch").unwrap().offset() % DEVICE_ALIGN_64K, 0);

            // Without FP8 kernels the arenas hold neither their scratch nor their scalar.
            let exl3 = [window(rows, rows, &[0], None)?, projection(rows, 5120, 512, None, true)?];
            assert!(exl3.iter().all(|layout| layout.view("scratch").is_none() && layout.view("alpha").is_none()));

            for layout in [hc_layout, win_layout, eng_layout, proj_owned, proj_borrowed].into_iter().chain(exl3) {
                assert_eq!(layout.base_align(), DEVICE_ALIGN_64K);
                let mut planes = layout.views().values().collect::<Vec<_>>();
                planes.sort_by_key(|view| view.offset());
                assert!(planes.iter().all(|view| view.offset() % 256 == 0 && view.bytes() > 0));
                assert!(planes.windows(2).all(|pair| pair[0].offset() + pair[0].bytes() <= pair[1].offset()));
                assert_eq!(planes.last().unwrap().offset() + planes.last().unwrap().bytes(), layout.view_bytes());
                assert_eq!(layout.bytes(), aligned_64k_raw_bytes(layout.view_bytes())?);
            }
        }
        Ok(())
    }
}
