//! Physical layouts for independently retired V4.1 workspace sets.
use cuteafd_loader_placement::{formats::trellis_core::{CoreWeightLayout, ProjectionScratchLayout}, serving_capacity::WeightArenaLayout};
use anyhow::{ensure, Result};
use cuteafd_core::aligned_device::{aligned_64k_raw_bytes, DEVICE_ALIGN_64K};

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

pub fn window(rows: usize, unit: usize, layers: &[usize], scratch: usize) -> Result<WeightArenaLayout> {
    ensure!(unit > 0 && unit <= rows && rows <= 8256 && !layers.is_empty(), "invalid window workspace geometry");
    // `input` (unit * 10240 is an exact multiple of 64 KiB for 64/2752 rows) precedes `scratch`
    // (whose rotated-first ProjectionScratch puts `rotated` at offset 0), giving both 64 KiB
    // alignment with zero internal padding at decode/prefill row counts.
    let mut planes = vec![
        ("input".into(), unit * 10240, DEVICE_ALIGN_64K),
        ("scratch".into(), scratch, DEVICE_ALIGN_64K),
        ("projected".into(), unit * 1024, ALIGN_256),
        ("normalized".into(), unit * 1024, ALIGN_256),
        ("positions".into(), unit * 8, ALIGN_256),
        ("frequencies".into(), unit * 256, ALIGN_256),
        ("alpha".into(), 4, ALIGN_256),
    ];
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

pub fn projection(rows: usize, k: usize, n: usize, scratch: usize, owned_input: bool) -> Result<WeightArenaLayout> {
    ensure!((1..=4096).contains(&rows) && k > 0 && n > 0, "invalid draft projection geometry");
    let mut planes = Vec::with_capacity(4);
    if owned_input {
        planes.push(("input".into(), rows * k * 2, DEVICE_ALIGN_64K));
    }
    planes.push(("scratch".into(), scratch, DEVICE_ALIGN_64K));
    planes.push(("output".into(), rows * n * 2, ALIGN_256));
    planes.push(("alpha".into(), 4, ALIGN_256));
    layout("draft-projection", planes)
}

/// One device buffer of `v41_trellis_core::GroupedWoA`: the bytes its programs see, and whether they start on a 64 KiB
/// page. The plan and the runtime both read it, so neither counts a pad on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WoABuffer { pub bytes: usize, pub aligned_64k: bool }

impl WoABuffer {
    /// Device bytes of its own allocation.
    pub fn allocated(self) -> Result<usize> {
        if self.aligned_64k { Ok(aligned_64k_raw_bytes(self.bytes)?) } else { Ok(self.bytes) }
    }
}

/// Planes of the owner that runs the eight EXL3 slices of `attn.wo_a` (`v41_trellis_core::GroupedWoA`) on units of
/// `rows`, BF16: the rows after the inverse RoPE, one slice's gathered input and its output.
pub fn grouped_wo_a_planes(rows: usize) -> [WoABuffer; 3] {
    [(32768, false), (4096, true), (1024, false)].map(|(width, aligned_64k)| WoABuffer { bytes: rows * width * 2, aligned_64k })
}

/// Every device allocation of that owner: the packed scratch of `slice`'s program, then the planes.
pub fn grouped_wo_a(slice: &CoreWeightLayout, rows: usize) -> Result<[usize; 4]> {
    let [rotated, slice_in, slice_out] = grouped_wo_a_planes(rows);
    Ok([ProjectionScratchLayout::for_weight(slice, rows)?.packed_aligned_64k_bytes()?, rotated.allocated()?,
        slice_in.allocated()?, slice_out.allocated()?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::aligned_device::aligned_64k_raw_bytes;

    fn slice(bits: usize) -> Result<CoreWeightLayout> {
        use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
        use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit};
        CoreWeightLayout::new(&CoreProjection { stem: "layers.0.attn.wo_a.slice.0".into(), shape: [1024, 4096],
            stored_outputs: 1024, bits, codebook: Exl3Codebook::Mul1, rotation: 128, split: CoreSplit::Whole, source_bytes: 0 },
            TrellisSide::Output, 0, 1)
    }

    /// The plan's bytes of `wo_a` before its owner existed: the aligned scratch, then the three planes, one padded.
    #[test]
    fn the_wo_a_owner_takes_what_its_parts_took() -> Result<()> {
        for (bits, rows) in [(5, 64), (5, 2752), (4, 48), (3, 80)] {
            let scratch = 8192 * rows + 4096 * rows + 16384 * rows.min(129) + 256 + 8 + DEVICE_ALIGN_64K_PAD;
            assert_eq!(grouped_wo_a(&slice(bits)?, rows)?,
                [scratch, 65536 * rows, 8192 * rows + DEVICE_ALIGN_64K_PAD, 2048 * rows], "K{bits} {rows} rows");
        }
        Ok(())
    }

    #[test]
    fn census9_components_match_payloads_and_independent_backing_tails() -> Result<()> {
        use cuteafd_loader_placement::placement::planner::independent_backing_slack;
        // #1714 census9: V4.1 Flash, one RTX + three Sparks, decode 64,
        // prefill 2752 x 3. Each entry is an independently retired storage set.
        let hc_sets = [64; 4].into_iter().chain([40; 12]).chain([8256; 2])
            .map(hc).collect::<Result<Vec<_>>>()?;
        let layers = (0..40).collect::<Vec<_>>();
        let window_sets = vec![window(64, 64, &layers, 629760)?,
            window(64, 64, &layers, 629760)?, window(8256, 2752, &layers, 22912000)?];
        let engram_sets = [64; 4].into_iter().map(|rows| engram(rows, 587776))
            .chain([2752; 2].into_iter().map(|rows| engram(rows, 27326464)))
            .collect::<Result<Vec<_>>>()?;
        let mut projection_sets = Vec::new();
        for _ in 0..6 {
            for (k, n, scratch) in [(5120, 1280, 146432), (1280, 32768, 918528),
                (5120, 512, 714752), (8192, 5120, 923648)] {
                projection_sets.push(projection(40, k, n, scratch, true)?);
            }
        }
        for (rows, scratch) in [(64, 1509376), (2752, 68356096)] {
            projection_sets.push(projection(rows, 15360, 5120, scratch, true)?);
        }
        for _ in 0..3 {
            for (rows, scratch) in [(64, 629760), (2752, 22912000)] {
                projection_sets.push(projection(rows, 5120, 512, scratch, false)?);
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
            let win_layout = window(rows, rows, &(0..40).collect::<Vec<_>>(), 12345)?;
            assert_eq!(win_layout.view("input").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            assert_eq!(win_layout.view("scratch").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            let eng_layout = engram(rows, 12345)?;
            for name in ["embeddings", "output", "residual", "projected", "scratch"] {
                assert_eq!(eng_layout.view(name).unwrap().offset() % DEVICE_ALIGN_64K, 0);
            }
            let proj_owned = projection(rows, 5120, 512, 12345, true)?;
            assert_eq!(proj_owned.view("input").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            assert_eq!(proj_owned.view("scratch").unwrap().offset() % DEVICE_ALIGN_64K, 0);
            let proj_borrowed = projection(rows, 5120, 512, 12345, false)?;
            assert_eq!(proj_borrowed.view("scratch").unwrap().offset() % DEVICE_ALIGN_64K, 0);

            for layout in [hc_layout, win_layout, eng_layout, proj_owned, proj_borrowed] {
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
