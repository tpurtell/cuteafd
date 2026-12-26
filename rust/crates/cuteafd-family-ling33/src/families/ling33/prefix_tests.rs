use super::*;
use crate::families::ling33::scheduler::fixture::{on_cards, Rig, Setup, MARKS, SLOTS};
use cuteafd_core::MlaKvLayout;
use cuteafd_engine::prefix::{After, SnapshotKind};
use cuteafd_loader_ling33::families::ling33::cache::{host_cache_geometry, KdaState};

/// The settings of a server that sets none.
pub(in crate::families::ling33) fn served() -> PrefixArgs {
    #[derive(clap::Parser)]
    struct Line { #[command(flatten)] prefix: PrefixArgs }
    <Line as clap::Parser>::try_parse_from(["ling33"]).unwrap().prefix
}

#[test]
fn a_cache_is_off_unless_asked_for_and_then_refused_by_name() {
    assert_eq!(served().prefix_cache_entries, AUTO_ENTRIES);
    assert_eq!(resolve(&served()).unwrap().prefix_cache_entries, 0);
    assert_eq!(resolve(&PrefixArgs { prefix_cache_entries: 0, ..served() }).unwrap().prefix_cache_entries, 0);
    let asked = PrefixArgs { prefix_cache_entries: 8, ..served() };
    let error = resolve(&asked).unwrap_err().to_string();
    assert_eq!(error, "--prefix-cache-entries 8: Ling-3.3-flash keeps no prefix snapshots yet (#1399); leave it out or set it to 0");
    assert_eq!(family().cache(&asked).err().map(|error| error.to_string()), Some(error));
}

/// Eight units of 1 KiB and their table.
fn family() -> Recomputed { Recomputed::new(8, 1024, Rc::new(RefCell::new(IndexTable::new(8, 9).unwrap()))) }

/// The same prompt twice: the second one starts at its first row, in units that nobody else holds.
#[test]
fn a_prompt_seen_before_is_computed_in_full() {
    let family = family();
    let mut cache = family.cache(&served()).unwrap();
    assert_eq!(cache.pool().page_rows(), 256);
    let tokens = (0..400).collect::<Vec<u32>>();
    let mut first = cache.admit(&family, &tokens, 512, false, |pages| Placement { pages, ..Default::default() }).unwrap();
    assert_eq!((first.resume, first.placement.pages.len(), cache.pool().free()), (0, 2, 6));
    first.placement.len = tokens.len();
    for kind in [SnapshotKind::Prompt, SnapshotKind::Turn] {
        assert!(!cache.capture(&family, kind, &tokens, &first.placement, After::default()).unwrap());
    }
    let second = cache.admit(&family, &tokens, 512, false, |pages| Placement { pages, slot: 1, ..Default::default() }).unwrap();
    assert_eq!((second.resume, second.placement.len, second.after.is_none(), cache.pool().free()), (0, 0, true, 4));
    assert!(second.placement.pages.iter().all(|page| !first.placement.pages.contains(page) && cache.pool().refs(*page) == 1));
    cache.release(&family, &first.placement.pages).unwrap();
    assert_eq!((cache.pool().free(), cache.stats().hits), (6, 0));
}

/// Whoever calls the family past the cache gets the reason, not a state that is half there.
#[test]
fn the_family_saves_and_restores_nothing() {
    let family = family();
    let mut placement = Placement { pages: vec![0, 1], len: 100, ..Default::default() };
    let refused = |result: Result<(), BoxError>| result.unwrap_err().to_string() == NO_SNAPSHOTS;
    assert!(refused(family.capture(MarkSlot(0), &placement, 100)));
    assert!(refused(family.restore(Some(MarkSlot(0)), &mut placement, 100)));
    assert!(refused(family.restore(None, &mut placement, 64)));
    assert!(refused(family.copy_rows(TailCopy { from: 0, to: 1, rows: 36, owner: None })));
    assert_eq!(placement.len, 100);
    assert!(family.extend_pages(&mut placement, &[8]).is_err());
    family.extend_pages(&mut placement, &[7]).unwrap();
    assert_eq!(placement.pages, [0, 1, 7]);
    // The new unit is the sequence's third on the cards too.
    assert_eq!(family.table.borrow().changed().unwrap()[7], 2);
}

fn cards(gpus: usize) -> Setup { Setup { gpus, waves: 1, plan: |_, planned| planned } }

/// Test 1 of the plan: a unit and a mark have the bytes the plan charges, the marks in arenas under the plan's names, no two
/// of them overlap, and a capture writes every byte of a mark. Planted mistake: a mark without the open blocks.
#[test]
fn units_and_marks_are_what_the_plan_charges_and_none_overlap() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(cards(gpus), |rig| {
            let engine = rig.backend.engine();
            let kept = Cards::new(engine, MARKS)?;
            let planned = host_cache_geometry(&engine.cfg, gpus, MlaKvLayout::Fp8, KdaState::F32)?;
            assert_eq!((kept.marks(), kept.mark_bytes()? as u64, kept.unit_bytes()? as u64), (MARKS, planned.mark_bytes, planned.page_bytes));
            let owners = kept.owners();
            for (gpu, owner) in owners.iter().enumerate() {
                let bytes = engine.gpus[gpu].states.layout.marks_bytes()? as u64;
                assert_eq!(*owner, Owner { id: format!("ling33.r{gpu}.marks"), card: Some(gpu as i32), address: owner.address, bytes });
            }
            let mut taken = Vec::new();
            for mark in 0..MARKS {
                let segments = kept.mark_segments(MarkSlot(mark as u32))?;
                assert_eq!((segments.len(), segments.iter().map(|segment| segment.bytes).sum::<usize>()), (gpus, kept.mark_bytes()?));
                for (gpu, segment) in segments.iter().enumerate() {
                    let end = segment.addr + segment.bytes as u64;
                    assert!(owners[gpu].address <= segment.addr && end <= owners[gpu].address + owners[gpu].bytes, "mark {mark} on GPU {gpu}");
                    // What a capture copies lies in the mark piece by piece, and leaves none of it out.
                    let mut at = segment.addr;
                    for (saved, live) in kept.cards[gpu].parts(mark, 1)? {
                        assert_eq!((saved.ptr as u64, saved.bytes), (at, live.bytes), "mark {mark} on GPU {gpu}");
                        at += saved.bytes as u64;
                    }
                    assert_eq!(at, end, "mark {mark} on GPU {gpu} has bytes that no capture writes");
                    taken.push(segment.addr..end);
                }
            }
            // A unit: in each MLA layer of a GPU four record pages and an index page, the same pieces for every unit.
            let units = engine.layout.units() as u32;
            let lengths = engine.gpus.iter().flat_map(|gpu| {
                let layout = &gpu.cache.layout;
                (0..layout.banks).flat_map(|_| [UNIT_PAGES * layout.page_bytes, layout.index_page_bytes])
            }).collect::<Vec<_>>();
            assert_eq!(lengths.iter().sum::<usize>(), kept.unit_bytes()?);
            for unit in 0..units {
                let segments = kept.unit_segments(unit)?;
                assert_eq!(segments.iter().map(|segment| segment.bytes).collect::<Vec<_>>(), lengths, "unit {unit}");
                taken.extend(segments.iter().map(|segment| segment.addr..segment.addr + segment.bytes as u64));
            }
            assert!(kept.unit_segments(units).is_err());
            let caches = engine.gpus.iter().flat_map(|gpu| [gpu.cache.records(), gpu.cache.keys()]).map(range).collect::<Vec<_>>();
            assert!(taken[gpus * MARKS..].iter().all(|piece| caches.iter().any(|cache| cache.addr <= piece.start && piece.end <= cache.addr + cache.bytes as u64)));
            taken.sort_by_key(|range| range.start);
            assert!(taken.windows(2).all(|pair| pair[0].end <= pair[1].start), "{taken:?}");
            let outside = MarkSlot(MARKS as u32);
            assert!(kept.mark_segments(outside).is_err() && kept.capture(outside, 0).is_err() && kept.restore(MarkSlot(0), SLOTS).is_err());
            assert!(Cards::new(engine, MARKS + 1).is_err() && Cards::new(engine, 0).is_err());
            Ok(())
        })?;
    }
    Ok(())
}

/// Bytes that tell which GPU, which buffer and which place they come from.
fn coded(gpu: usize, which: usize, bytes: usize) -> Vec<u8> {
    let salt = (3 * gpu + which) as u64 * 0x1234_5678_9ABC_DEF1;
    (1..=bytes as u64).map(|at| (at.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(salt) >> 56) as u8).collect()
}

fn write(rig: &Rig<'_>, gpu: usize, buffer: Buffer, data: &[u8]) -> Result<()> {
    let stream = &rig.backend.engine().gpus[gpu].stream;
    // SAFETY: a live buffer of this GPU; the fixture has copied `data` when the call returns.
    stream.device.run(|| unsafe { stream.device.library.copy_h2d_async(buffer, data, stream.raw) })
}

fn read(rig: &Rig<'_>, gpu: usize, buffer: Buffer) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.bytes];
    rig.backend.read(gpu, buffer, &mut out)?;
    Ok(out)
}

/// Where slot `slot` has its recurrent states, its convolution tails and its open blocks, layer by layer.
fn places(layout: &StateLayout, slot: usize) -> [Vec<Range<usize>>; 3] {
    [(0..layout.kda.layers).map(|layer| layout.slot(layer, slot)).collect(), (0..layout.kda.layers).map(|layer| layout.conv_slot(layer, slot)).collect(),
        (0..layout.mla_layers).map(|local| layout.tail(local, slot)).collect()]
}

/// Test 2 of the plan: what slot 0 holds goes through a mark into other slots, on every GPU its own part, and nothing else
/// changes. Planted mistakes: the open blocks left out; GPU 1's MLA layers counted over both GPUs; both GPUs' parts taken
/// from GPU 0.
#[test]
fn a_mark_carries_a_sequence_into_another_slot() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(cards(gpus), |rig| {
            let kept = Cards::new(rig.backend.engine(), MARKS)?;
            let mut first = Vec::new();
            for (gpu, card) in kept.cards.iter().enumerate() {
                first.push(card.live.iter().enumerate().map(|(which, owner)| {
                    let data = coded(gpu, which, owner.buffer.bytes);
                    write(&rig, gpu, owner.buffer, &data).map(|()| data)
                }).collect::<Result<Vec<_>>>()?);
            }
            let found = || -> Result<Vec<Vec<Vec<u8>>>> {
                kept.drain()?;
                kept.cards.iter().enumerate().map(|(gpu, card)| card.live.iter().map(|owner| read(&rig, gpu, owner.buffer)).collect()).collect()
            };
            // `expected` after slot `to` has taken what slot `from` had at first.
            let carry = |expected: &mut Vec<Vec<Vec<u8>>>, from: usize, to: usize| {
                for (gpu, card) in kept.cards.iter().enumerate() {
                    let (sources, targets) = (places(&card.layout, from), places(&card.layout, to));
                    for which in 0..3 {
                        assert!(!sources[which].is_empty(), "GPU {gpu} has nothing in buffer {which}");
                        for (source, target) in sources[which].iter().zip(&targets[which]) {
                            assert_ne!(first[gpu][which][source.clone()], first[gpu][which][target.clone()], "slots {from} and {to} hold the same bytes");
                            expected[gpu][which][target.clone()].copy_from_slice(&first[gpu][which][source.clone()]);
                        }
                    }
                }
            };
            let mut expected = first.clone();
            kept.capture(MarkSlot(1), 0)?;
            assert!(found()? == expected, "a capture changes no slot");
            kept.restore(MarkSlot(1), 2)?;
            carry(&mut expected, 0, 2);
            assert!(found()? == expected, "slot 2 goes on from slot 0's states, and no other slot changes");

            // A mark is a copy: slot 0 takes slot 3's states through another mark, and mark 1 still has what slot 0 had.
            kept.capture(MarkSlot(0), 3)?;
            kept.restore(MarkSlot(0), 0)?;
            kept.restore(MarkSlot(1), 1)?;
            carry(&mut expected, 3, 0);
            carry(&mut expected, 0, 1);
            assert!(found()? == expected, "two marks");
            for (gpu, card) in kept.cards.iter().enumerate() {
                let place = card.layout.mark(1);
                let saved = read(&rig, gpu, view(card.arena.buffer, place.start, place.len())?)?;
                let mut slot = Vec::new();
                for (which, ranges) in places(&card.layout, 0).iter().enumerate() {
                    for range in ranges { slot.extend_from_slice(&first[gpu][which][range.clone()]); }
                }
                assert!(saved == slot, "mark 1 on GPU {gpu}: states, convolution tails, open blocks");
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Test 3 of the plan: the copy of a tail unit takes the rows that count and their complete blocks, in every MLA layer of
/// every GPU, and leaves the rest of the new unit and every other unit as they were. Planted mistakes: blocks rounded up;
/// the scales left out; only the first record page.
#[test]
fn a_tail_unit_is_copied_up_to_its_last_row_and_last_complete_block() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(cards(gpus), |rig| {
            let engine = rig.backend.engine();
            let kept = Cards::new(engine, MARKS)?;
            let from = 5;
            // Records and keys of each GPU, with bytes of their own everywhere.
            let mut expected = Vec::new();
            for (gpu, card) in engine.gpus.iter().enumerate() {
                for (which, buffer) in [card.cache.records(), card.cache.keys()].into_iter().enumerate() {
                    let data = coded(gpu, which, buffer.bytes);
                    write(&rig, gpu, buffer, &data)?;
                    expected.push(data);
                }
            }
            let first = expected.clone();
            for (n, len) in [1, 3, 4, 63, 64, 65, 255, 256, 257, 1000].into_iter().enumerate() {
                // The rows in the sequence's last unit, into a unit that no earlier copy has filled.
                let (to, rows) = (8 + n as u32, (len - 1) % UNIT_ROWS + 1);
                kept.copy_unit(TailCopy { from, to, rows, owner: None })?;
                kept.drain()?;
                let mut copied = 0;
                for (gpu, card) in engine.gpus.iter().enumerate() {
                    let layout = &card.cache.layout;
                    let (record, blocks) = (layout.page_bytes / 64, rows / 4);
                    for bank in 0..layout.banks {
                        let records = |unit: u32| layout.bank(bank).start + unit as usize * 4 * layout.page_bytes;
                        let page = |unit: u32| layout.index_bank(bank).start + unit as usize * 8448;
                        // Keys of 128 bytes from the start of the index page, scales of 4 bytes behind the 64 keys.
                        for (which, source, target, bytes) in [(0, records(from), records(to), rows * record), (1, page(from), page(to), blocks * 128),
                            (1, page(from) + 64 * 128, page(to) + 64 * 128, blocks * 4)] {
                            expected[2 * gpu + which][target..target + bytes].copy_from_slice(&first[2 * gpu + which][source..source + bytes]);
                            copied += bytes;
                        }
                    }
                    for (which, buffer) in [card.cache.records(), card.cache.keys()].into_iter().enumerate() {
                        assert!(read(&rig, gpu, buffer)? == expected[2 * gpu + which], "{len} tokens, GPU {gpu}, buffer {which}");
                    }
                }
                // As the plan counts a tail unit: 232 rows and 58 blocks at 1,000 tokens.
                let layers = engine.cfg.mla_layers().len();
                assert_eq!(copied, layers * (rows * engine.gpus[0].cache.layout.page_bytes / 64 + rows / 4 * 132), "{len} tokens");
                if len == 1000 { assert_eq!((rows, rows / 4), (232, 58)); }
            }
            assert!(expected != first);
            let to = 2;
            for refused in [TailCopy { from, to: from, rows: 8, owner: None }, TailCopy { from, to, rows: 8, owner: Some(0) },
                TailCopy { from, to, rows: 257, owner: None }, TailCopy { from: engine.layout.units() as u32, to, rows: 8, owner: None }] {
                assert!(kept.copy_unit(refused).is_err(), "{refused:?}");
            }
            Ok(())
        })?;
    }
    Ok(())
}
