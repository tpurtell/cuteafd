//! Grow a decode batch by one freshly restored request per step. At width W
//! the oldest request consumes continuation token W-1 and the newest token 0.
use super::*;

use super::super::backend::pack_rows;

fn members<'a>(
    lanes: &'a [Placement],
    frontier: usize,
    input: &'a [u32],
) -> Result<Vec<(&'a Placement, &'a [u32])>> {
    lanes
        .iter()
        .zip(input.iter().rev())
        .enumerate()
        .map(|(row, (lane, token))| {
            ensure!(
                lane.len == frontier + input.len() - 1 - row,
                "decode frontier mismatch at row {row}"
            );
            Ok((lane, std::slice::from_ref(token)))
        })
        .collect()
}

fn compare<'a>(
    kind: &str,
    width: usize,
    actual: &[u8],
    expected: impl ExactSizeIterator<Item = &'a Vec<u8>>,
) -> Result<()> {
    const ROW: usize = 128000 * 4;
    ensure!(
        actual.len() == width * ROW && expected.len() == width,
        "LFM3 {kind} extent differs at width {width}"
    );
    for (row, (got, want)) in actual.chunks_exact(ROW).zip(expected).enumerate() {
        ensure!(
            got == want.as_slice(),
            "LFM3 {kind} differs from singleton at width {width}, row {row}"
        );
    }
    Ok(())
}

fn verify_widths(lane: usize, capacity: usize) -> std::ops::Range<usize> {
    if lane == 1 {
        1..capacity
    } else {
        1..1
    }
}

pub(super) fn check(
    engine: &Engine<'_>,
    prefix: &Prefix<'_>,
    pool: &mut RefPagePool,
    source: &Placement,
    input: &[u32],
    direct: &[Vec<u8>],
) -> Result<usize> {
    let frontier = source.len - input.len();
    let rank = &engine.ranks[0];
    let cache = &rank.cache.layout;
    let mut lanes = Vec::with_capacity(input.len());
    let mut checked = 0;
    for width in 1..=input.len() {
        let fork = pool.fork(
            &source.pages,
            frontier,
            (frontier + input.len()).div_ceil(64),
        )?;
        if let Some(copy) = fork.copy {
            prefix.copy_rows(copy).map_err(anyhow::Error::from_boxed)?;
        }
        // Slots 0 and 1 hold the original singleton and restored full-width check.
        let mut lane = Placement {
            pages: fork.pages,
            slot: width + 1,
            len: 0,
        };
        prefix.bind(&mut lane).map_err(anyhow::Error::from_boxed)?;
        prefix
            .restore(Some(MarkSlot(0)), &mut lane, frontier)
            .map_err(anyhow::Error::from_boxed)?;

        let cycle = engine.graphs_enabled().then_some(Cycle::Decode);
        // Use serving's sentinel padding and pass the physical bucket to
        // the graph key, but only the real token count to the live header.
        let run = |width: usize, batch: &[(&Placement, &[u32])]| -> Result<Vec<u8>> {
            let bucket = if cycle.is_some() {
                engine.step_rows(width, rank.work.head_rows)
            } else {
                width
            };
            let (live, units, tables, tokens) = pack_rows(
                cache,
                rank.work.context,
                rank.work.context,
                batch,
                Some(pool),
                true,
                bucket,
                cycle,
            )?;
            ensure!(
                live == width,
                "LFM3 sweep packed {live} rows at width {width}"
            );
            let logits = engine.verify_and_head(
                &tables,
                &tokens,
                &units,
                0..bucket,
                bucket,
                cycle,
                "decode",
                batch.len(),
                live,
                false,
            )?;
            let rows = crate::shared::prefix::view(logits, 0, live * 128000 * 4)?;
            bytes(engine, 0, rows)
        };
        // Group the verifies on the first fork before advancing any decode
        // lanes. Consecutive steps flip TP2 reduction slots, so both passes
        // exercise both parities within every intermediate graph bucket.
        // The enclosing probe already checked the full-width verify.
        for width in verify_widths(width, input.len()) {
            let actual = run(width, &[(&lane, &input[..width])])?;
            compare("verify", width, &actual, direct[..width].iter())?;
            // Discard the speculative suffix. KV rows beyond the committed
            // frontier are invisible and overwritten as the lane advances.
            prefix
                .restore(Some(MarkSlot(0)), &mut lane, frontier)
                .map_err(anyhow::Error::from_boxed)?;
        }
        lanes.push(lane);
        let members = members(&lanes, frontier, &input[..width])?;
        compare(
            "decode",
            width,
            &run(width, &members)?,
            direct[..width].iter().rev(),
        )?;
        for lane in &mut lanes {
            lane.len += 1;
        }
        checked += width;
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_hits_both_tp2_parities_per_bucket() {
        for live in [false, true] {
            let mut seen = std::collections::BTreeMap::new();
            let mut steps = 0;
            let mut record = |width, single| {
                let bucket = super::super::super::live_rows::step_rows(width, 128, live);
                *seen.entry((bucket, single)).or_insert(0u8) |= 1 << (steps % 2);
                steps += 1;
            };
            record(128, true);
            for lane in 1..=128 {
                for width in verify_widths(lane, 128) {
                    record(width, true);
                }
                record(lane, lane == 1);
            }
            assert_eq!(steps, 256);
            for (key, mask) in seen {
                assert_eq!(mask, 3, "live={live} key={key:?}");
            }
        }
    }

    #[test]
    #[ignore = "requires the sealed LFM3 vendor own-text set"]
    fn vendor_decode_frontiers() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("LFM3_TEST_REFERENCE")?);
        let set: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("windows.json"))?)?;
        let window = set["windows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w["id"] == "a00")
            .unwrap();
        let tokens: Vec<u32> = serde_json::from_value(window["tokens"].clone())?;
        let mut lanes = Vec::new();
        for width in 1..=128 {
            lanes.push(Placement {
                len: 1359,
                ..Default::default()
            });
            let batch = members(&lanes, 1359, &tokens[1359..1359 + width])?;
            assert_eq!(batch.len(), width);
            for (lane, token) in batch {
                assert_eq!(token, &tokens[lane.len..lane.len + 1]);
            }
            for lane in &mut lanes {
                lane.len += 1;
            }
        }
        assert_eq!(lanes[0].len, 1487);
        assert_eq!(lanes[127].len, 1360);
        assert!(members(&lanes, 1359, &tokens[1359..1487]).is_err());
        Ok(())
    }
}
