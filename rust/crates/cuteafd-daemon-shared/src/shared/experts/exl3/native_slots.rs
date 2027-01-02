//! Physical MCG/MUL1 expert images. Unlike FITQ, gate and up can occupy
//! different tiers and every tier has its own copy of the rotations.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::formats::exl3_storage::tile_bytes;
use cuteafd_loader_placement::{V41Exl3ProjectionKind as Kind, V41Exl3Residency};

/// Physical W13/W2 row for one projection. The slot within W13 includes
/// the gate prefix of this specific tier, regardless of the gate tier of
/// the logical expert.
#[derive(Debug, PartialEq, Eq)]
struct ProjectionSlot {
    code: usize,
    slot: usize,
    payload: usize,
    bytes: usize,
    offset: usize,
}

fn projection_slot(
    layout: &V41Exl3Residency,
    planes: &[[usize; 2]],
    tiles: usize,
    kind: Kind,
    word: usize,
    bits: usize,
) -> Result<ProjectionSlot> {
    let tier = word >> bits;
    let local = word & ((1 << bits) - 1);
    let code = *layout
        .tiers
        .get(tier)
        .context("native EXL3 descriptor tier")?;
    let counts = layout
        .projection_counts
        .get(tier)
        .context("native EXL3 counts")?;
    ensure!(
        local < counts[kind.slot()],
        "native EXL3 descriptor local outside tier"
    );
    let slot = if kind == Kind::Up {
        counts[0]
            .checked_add(local)
            .context("native EXL3 up offset")?
    } else {
        local
    };
    let bytes = tiles
        .checked_mul(tile_bytes(code))
        .context("native EXL3 payload overflow")?;
    let payload = planes[tier][usize::from(kind == Kind::Down)];
    let offset = slot
        .checked_mul(bytes)
        .context("native EXL3 slot overflow")?;

    Ok(ProjectionSlot {
        code,
        slot,
        payload,
        bytes,
        offset,
    })
}

/// Cross-check the indexed view against the exact destinations used by mount
/// and push. Called after the AOT binder has checked counts and uniqueness.
/// A permutation of two equal-sized rows passes those checks.
pub(super) fn validate_image(layout: &V41Exl3Residency, hidden: usize, gated: bool) -> Result<()> {
    let e = layout.experts;
    let tiers = &layout.tiers;
    let width = layout.intermediate;
    ensure!(
        (1..=1024).contains(&e)
            && layout.codebook.accepts_native_tiers(tiers)
            && width > 0
            && width % 16 == 0
            && hidden > 0
            && hidden % 16 == 0
            && layout.unit_map.is_none()
            && !layout.ergo_unit_major
            && !layout.ergo_spark_grouped,
        "expected ordinary native EXL3 slot geometry"
    );
    let buffer = |name: &str| {
        layout
            .buffers
            .iter()
            .position(|b| b.name == name)
            .with_context(|| format!("missing native EXL3 buffer {name}"))
    };
    let words = &layout.buffers[buffer("descriptor_map")?].initial_words;
    let route = &layout.buffers[buffer("global_to_combined")?];
    ensure!(
        route.bytes == e * 4 && route.initial_words.iter().copied().eq(0..e as i32),
        "native EXL3 route map differs from resident expert order"
    );
    let stride = e * tiers.len();
    let bits = if e <= 512 { 9 } else { 10 };
    let kinds = Kind::for_gated(gated);
    ensure!(
        words.len() == 3 * stride && layout.loads.len() == e * kinds.len() * 3,
        "native EXL3 descriptor/load extent mismatch"
    );
    let intermediate = buffer("intermediate_rotations")?;
    let tiles = (hidden / 16)
        .checked_mul(width / 16)
        .context("native EXL3 tile overflow")?;
    let mut planes = Vec::with_capacity(tiers.len());
    for tier in 0..tiers.len() {
        planes.push([
            buffer(&format!("tier{tier}_w13"))?,
            buffer(&format!("tier{tier}_w2"))?,
        ]);
    }
    let signs = [
        if gated {
            Some(buffer("gate_suh")?)
        } else {
            None
        },
        Some(buffer("up_suh")?),
        Some(buffer("down_svh")?),
    ];
    let mut loads = layout.loads.chunks_exact(3);
    for expert in 0..e {
        for (index, &kind) in kinds.iter().enumerate() {
            let row = kind.slot();
            let word = usize::try_from(words[row * stride + expert])?;
            let ProjectionSlot {
                code,
                slot,
                payload,
                bytes,
                offset,
            } = projection_slot(layout, &planes, tiles, kind, word, bits)?;
            let jobs = loads.next().context("missing native EXL3 projection")?;
            ensure!(
                jobs[0].bytes == bytes
                    && jobs[0].destinations == [(payload, offset)]
                    && layout.buffers.get(payload).is_some_and(|b| offset
                        .checked_add(bytes)
                        .is_some_and(|end| end <= b.bytes)),
                "native EXL3 expert {expert} {kind:?} K{code} slot {slot} disagrees with loader"
            );
            let sign = signs[row].context("missing EXL3 hidden rotation")?;
            let (h, i) = if kind == Kind::Down {
                (&jobs[2], &jobs[1])
            } else {
                (&jobs[1], &jobs[2])
            };
            for (load, plane, n, pitch, part) in [
                (h, sign, hidden, 1, 0),
                (i, intermediate, width, kinds.len(), index),
            ] {
                let bytes = n.checked_mul(2).context("native EXL3 rotation overflow")?;
                ensure!(
                    load.bytes == bytes
                        && (stride * pitch).checked_mul(bytes) == Some(layout.buffers[plane].bytes)
                        && load.destinations.iter().copied().eq((0..tiers.len())
                            .map(|copy| { (plane, ((copy * e + expert) * pitch + part) * bytes) })),
                    "native EXL3 expert {expert} {kind:?} rotation disagrees with loader"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::V41Exl3Layer;

    #[test]
    fn native_slot_images_match_spark_and_card_loader() -> Result<()> {
        use cuteafd_loader_placement::plan::testing::{write_v41_exl3_hub, V41_EXL3_NATIVE};
        let home = tempfile::tempdir()?;
        let catalog =
            cuteafd_loader::read_expert_catalog(&write_v41_exl3_hub(home.path(), V41_EXL3_NATIVE))?;
        let model = catalog.exl3().unwrap();
        for world in [1, 2] {
            for rank in 0..world {
                let mut layout = model.residency(V41Exl3Layer::Backbone(1), world, rank)?;
                assert_eq!(layout.tiers, [2, 25, 3, 4]);
                let check = |layout: &V41Exl3Residency| {
                    validate_image(layout, catalog.routed_experts().hidden, true)
                };
                check(&layout)?;
                let d = layout
                    .buffers
                    .iter()
                    .position(|b| b.name == "descriptor_map")
                    .unwrap();
                layout.buffers[d].initial_words.swap(0, 4);
                assert!(check(&layout).is_err());
                layout.buffers[d].initial_words.swap(0, 4);
                layout.loads[1].destinations.swap(0, 3);
                assert!(check(&layout).is_err());
                layout.loads[1].destinations.swap(0, 3);
                layout.loads[3].destinations[0].1 = 0;
                assert!(check(&layout).is_err());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_EXL3_SNAPSHOT pointing at a native EXL3 checkpoint"]
    fn native_slot_images_checkpoint() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_EXL3_SNAPSHOT").context("missing checkpoint")?;
        let catalog = cuteafd_loader::read_expert_catalog(std::path::Path::new(&snapshot))?;
        let shape = catalog.routed_experts();
        let model = catalog.exl3().unwrap();
        for world in [1, 2, 3] {
            for rank in 0..world {
                let layout =
                    model.residency(V41Exl3Layer::Backbone(shape.first_layer), world, rank)?;
                validate_image(&layout, shape.hidden, shape.activation.is_gated())?;
                let mut staging = vec![0; layout.staging_bytes()];
                let mut scratch = vec![0; layout.scratch_bytes(&catalog)?];
                let jobs = layout.loads.len() / layout.experts;
                for id in [0, layout.experts - 1] {
                    for j in id * jobs..(id + 1) * jobs {
                        assert_eq!(
                            layout.read_into(&catalog, j, &mut staging, &mut scratch)?,
                            layout.loads[j].bytes
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
