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

/// Test 1 of the plan, for the marks: a mark has the bytes the plan charges, in the arenas under the plan's names, and all
/// of them are copied. Planted mistake: a mark without the open blocks.
#[test]
fn a_mark_is_what_the_plan_charges_and_every_byte_of_it_is_copied() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(cards(gpus), |rig| {
            let engine = rig.backend.engine();
            let marks = Marks::new(engine, MARKS)?;
            let planned = host_cache_geometry(&engine.cfg, gpus, MlaKvLayout::Fp8, KdaState::F32)?;
            assert_eq!((marks.slots(), marks.bytes()? as u64), (MARKS, planned.mark_bytes));
            let owners = marks.owners();
            for (gpu, owner) in owners.iter().enumerate() {
                let bytes = engine.gpus[gpu].states.layout.marks_bytes()? as u64;
                assert_eq!(*owner, Owner { id: format!("ling33.r{gpu}.marks"), card: Some(gpu as i32), address: owner.address, bytes });
            }
            let mut taken = Vec::new();
            for mark in 0..MARKS {
                let segments = marks.segments(MarkSlot(mark as u32))?;
                assert_eq!((segments.len(), segments.iter().map(|segment| segment.bytes).sum::<usize>()), (gpus, marks.bytes()?));
                for (gpu, segment) in segments.iter().enumerate() {
                    let end = segment.addr + segment.bytes as u64;
                    assert!(owners[gpu].address <= segment.addr && end <= owners[gpu].address + owners[gpu].bytes, "mark {mark} on GPU {gpu}");
                    // What a capture copies lies in the mark piece by piece, and leaves none of it out.
                    let mut at = segment.addr;
                    for (saved, live) in marks.cards[gpu].parts(mark, 1)? {
                        assert_eq!((saved.ptr as u64, saved.bytes), (at, live.bytes), "mark {mark} on GPU {gpu}");
                        at += saved.bytes as u64;
                    }
                    assert_eq!(at, end, "mark {mark} on GPU {gpu} has bytes that no capture writes");
                    taken.push(segment.addr..end);
                }
            }
            taken.sort_by_key(|range| range.start);
            assert!(taken.windows(2).all(|pair| pair[0].end <= pair[1].start), "{taken:?}");
            let outside = MarkSlot(MARKS as u32);
            assert!(marks.segments(outside).is_err() && marks.capture(outside, 0).is_err() && marks.restore(MarkSlot(0), SLOTS).is_err());
            assert!(Marks::new(engine, MARKS + 1).is_err() && Marks::new(engine, 0).is_err());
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
            let marks = Marks::new(rig.backend.engine(), MARKS)?;
            let mut first = Vec::new();
            for (gpu, card) in marks.cards.iter().enumerate() {
                first.push(card.live.iter().enumerate().map(|(which, owner)| {
                    let data = coded(gpu, which, owner.buffer.bytes);
                    write(&rig, gpu, owner.buffer, &data).map(|()| data)
                }).collect::<Result<Vec<_>>>()?);
            }
            let found = || -> Result<Vec<Vec<Vec<u8>>>> {
                marks.drain()?;
                marks.cards.iter().enumerate().map(|(gpu, card)| card.live.iter().map(|owner| read(&rig, gpu, owner.buffer)).collect()).collect()
            };
            // `expected` after slot `to` has taken what slot `from` had at first.
            let carry = |expected: &mut Vec<Vec<Vec<u8>>>, from: usize, to: usize| {
                for (gpu, card) in marks.cards.iter().enumerate() {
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
            marks.capture(MarkSlot(1), 0)?;
            assert!(found()? == expected, "a capture changes no slot");
            marks.restore(MarkSlot(1), 2)?;
            carry(&mut expected, 0, 2);
            assert!(found()? == expected, "slot 2 goes on from slot 0's states, and no other slot changes");

            // A mark is a copy: slot 0 takes slot 3's states through another mark, and mark 1 still has what slot 0 had.
            marks.capture(MarkSlot(0), 3)?;
            marks.restore(MarkSlot(0), 0)?;
            marks.restore(MarkSlot(1), 1)?;
            carry(&mut expected, 3, 0);
            carry(&mut expected, 0, 1);
            assert!(found()? == expected, "two marks");
            for (gpu, card) in marks.cards.iter().enumerate() {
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
