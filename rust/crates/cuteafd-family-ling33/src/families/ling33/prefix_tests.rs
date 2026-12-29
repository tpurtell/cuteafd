use super::*;
use crate::families::ling33::{engine::Gpu, layers::Buf, scheduler::{fixture::{on_cards, on_cards_drafting, Extra, Rig, Setup, MARKS, SLOTS}, RowPositions}};
use crate::shared::{prefix::budget::HostBudget, qwen::scheduler::Backend as _};
use cuteafd_core::{ImageKey, MediaKey, MediaSpan, MlaKvLayout};
use cuteafd_engine::{media::RequestMedia, prefix::{After, Admitted, SnapshotKind}};
use cuteafd_loader_ling33::families::ling33::cache::{host_cache_geometry, CacheLayout, KdaLayout, MlaOwners};

/// The settings of a server that sets none.
pub(in crate::families::ling33) fn served() -> PrefixArgs {
    #[derive(clap::Parser)]
    struct Line { #[command(flatten)] prefix: PrefixArgs }
    <Line as clap::Parser>::try_parse_from(["ling33"]).unwrap().prefix
}

fn cards(gpus: usize) -> Setup { with(gpus, MlaKvLayout::Fp8) }

pub(in crate::families::ling33) fn with(gpus: usize, kv: MlaKvLayout) -> Setup { Setup { gpus, waves: 1, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv } }

/// One GPU and two, with records of one row each and with both kinds of BMS pages.
pub(in crate::families::ling33) fn setups() -> impl Iterator<Item = (usize, MlaKvLayout)> {
    [1, 2].into_iter().flat_map(|gpus| [MlaKvLayout::Fp8, MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8].map(|kv| (gpus, kv)))
}

/// Test 1 of the plan: a unit and a mark have the bytes the plan charges, the marks in arenas under the plan's names, no two
/// of them overlap, and a capture writes every byte of a mark. Planted mistake: a mark without the open blocks.
#[test]
fn units_and_marks_are_what_the_plan_charges_and_none_overlap() -> Result<()> {
    for (gpus, kv) in setups() {
        on_cards(with(gpus, kv), |rig| {
            let engine = rig.backend.engine();
            let kept = Cards::new(engine, MARKS)?;
            let planned = host_cache_geometry(&engine.cfg, gpus, kv, KdaState::F32, 0)?;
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
                    // Behind that is the open page of BMS records, in BF16.
                    let open = engine.gpus[gpu].cache.open.as_ref().map_or(0, |open| open.segment().bytes());
                    assert_eq!(open, if kv.is_bms() { engine.gpus[gpu].cache.layout.banks * 64 * 1024 } else { 0 });
                    assert_eq!(at + open as u64, end, "mark {mark} on GPU {gpu} has bytes that no capture writes");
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
            assert!(kept.mark_segments(outside).is_err() && kept.capture(outside, 0, 1).is_err() && kept.restore(MarkSlot(0), SLOTS, 1).is_err());
            assert!(Cards::new(engine, MARKS + 1).is_err() && Cards::new(engine, 0).is_err());
            Ok(())
        })?;
    }
    Ok(())
}

/// Bytes that tell which GPU, which buffer and which place they come from.
pub(in crate::families::ling33) fn coded(gpu: usize, which: usize, bytes: usize) -> Vec<u8> {
    let salt = (3 * gpu + which) as u64 * 0x1234_5678_9ABC_DEF1;
    (1..=bytes as u64).map(|at| (at.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(salt) >> 56) as u8).collect()
}

pub(in crate::families::ling33) fn write(rig: &Rig<'_>, gpu: usize, buffer: Buffer, data: &[u8]) -> Result<()> {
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
            kept.capture(MarkSlot(1), 0, 100)?;
            assert!(found()? == expected, "a capture changes no slot");
            kept.restore(MarkSlot(1), 2, 100)?;
            carry(&mut expected, 0, 2);
            assert!(found()? == expected, "slot 2 goes on from slot 0's states, and no other slot changes");

            // A mark is a copy: slot 0 takes slot 3's states through another mark, and mark 1 still has what slot 0 had.
            kept.capture(MarkSlot(0), 3, 100)?;
            kept.restore(MarkSlot(0), 0, 100)?;
            kept.restore(MarkSlot(1), 1, 100)?;
            carry(&mut expected, 3, 0);
            carry(&mut expected, 0, 1);
            assert!(found()? == expected, "two marks");
            for (gpu, card) in kept.cards.iter().enumerate() {
                let place = card.layout.mark(1);
                let saved = read(&rig, gpu, view(card.arena.as_ref().unwrap().buffer, place.start, place.len())?)?;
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
/// the scales left out; only the first record page. With BMS records the headers lie behind the records of each page, and
/// go with every page of which a row counts.
#[test]
fn a_tail_unit_is_copied_up_to_its_last_row_and_last_complete_block() -> Result<()> {
    for (gpus, kv) in setups() {
        on_cards(with(gpus, kv), |rig| {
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
                    let (record, blocks) = (kv.record_bytes_for(512, 64), rows / 4);
                    let headers = layout.page_bytes - 64 * record;
                    assert_eq!(headers, if kv.is_bms() { 4 * 272 } else { 0 });
                    for bank in 0..layout.banks {
                        let records = |unit: u32| layout.bank(bank).start + unit as usize * 4 * layout.page_bytes;
                        let page = |unit: u32| layout.index_bank(bank).start + unit as usize * 8448;
                        // Keys of 128 bytes from the start of the index page, scales of 4 bytes behind the 64 keys.
                        let mut parts = vec![(1, page(from), page(to), blocks * 128), (1, page(from) + 64 * 128, page(to) + 64 * 128, blocks * 4)];
                        for at in 0..rows.div_ceil(64) {
                            let [source, target] = [from, to].map(|unit| records(unit) + at * layout.page_bytes);
                            parts.extend([(0, source, target, (rows - at * 64).min(64) * record), (0, source + 64 * record, target + 64 * record, headers)]);
                        }
                        for (which, source, target, bytes) in parts {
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
                assert_eq!(copied, layers * (rows * kv.record_bytes_for(512, 64) + if kv.is_bms() { rows.div_ceil(64) * 4 * 272 } else { 0 } + rows / 4 * 132), "{len} tokens");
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

type Cache<'a> = PrefixCache<HostCopyEngine<'a>, ()>;

/// The settings of a server that keeps `entries` snapshots, all of them on the cards.
pub(in crate::families::ling33) fn on_the_cards(entries: usize) -> PrefixArgs { PrefixArgs { prefix_cache_entries: entries, host_cache_bytes: HostBudget::Bytes(0), ..served() } }

fn kept<'a>(rig: &Rig<'a>) -> Result<(Kept<'a>, Cache<'a>)> {
    let (family, cache, _) = rig.snapshots(&on_the_cards(8), MARKS, 0)?;
    Ok((family, cache))
}

/// `tokens` tokens that no prompt with another `salt` begins with.
fn prompt(tokens: usize, salt: u32) -> Vec<u32> { (0..tokens as u32).map(|n| 3 + (n * 7 + salt * 31) % 200).collect() }

/// A request for `tokens` in slot `slot`, with room for 300 more, as the cache admits it.
fn admit<'a>(rig: &Rig<'a>, family: &Kept<'a>, cache: &mut Cache<'a>, tokens: &[u32], slot: usize) -> Result<Admitted<Placement>> {
    Ok(cache.admit(family, tokens, tokens.len() + 300, false, |units| rig.backend.placement(units, slot as i32))?)
}

/// A snapshot of `request` where it ends. `Ok(false)`: the cache keeps none.
fn snapshot<'a>(family: &Kept<'a>, cache: &mut Cache<'a>, tokens: &[u32], request: &Placement) -> Result<bool> {
    Ok(cache.capture(family, SnapshotKind::Prompt, &tokens[..request.len], request, After::default())?)
}

/// What a snapshot keeps of a GPU: recurrent states, convolution tails, open blocks, records, keys.
fn buffers(card: &Gpu<'_>) -> Vec<Buffer> {
    card.states.saved().iter().map(|owner| owner.buffer).chain([card.cache.records(), card.cache.keys()]).collect()
}

/// Gives all of [`buffers`] bytes of their own, as kernels that compute would have, and returns them by GPU.
pub(in crate::families::ling33) fn fill(rig: &Rig<'_>) -> Result<Vec<Vec<Vec<u8>>>> {
    rig.backend.engine().drain()?;
    rig.backend.engine().gpus.iter().enumerate().map(|(gpu, card)| buffers(card).into_iter().enumerate().map(|(which, buffer)| {
        let data = coded(gpu, which, buffer.bytes);
        write(rig, gpu, buffer, &data).map(|()| data)
    }).collect()).collect()
}

/// All of [`buffers`] as the cards have them, once the copies of `family` and the steps are done.
fn contents(rig: &Rig<'_>, family: &Kept<'_>) -> Result<Vec<Vec<Vec<u8>>>> {
    family.cards.drain()?;
    rig.backend.engine().drain()?;
    rig.backend.engine().gpus.iter().enumerate().map(|(gpu, card)| buffers(card).into_iter().map(|buffer| read(rig, gpu, buffer)).collect()).collect()
}

/// Where the first `rows` rows of unit `unit` lie on one GPU: in the records (3) or the keys (4) of [`buffers`], offset and
/// bytes. Records, then keys of 128 bytes from the start of the index page, then scales of 4 bytes behind its 64 keys.
fn unit_places(layout: &CacheLayout, unit: u32, rows: usize) -> Vec<(usize, usize, usize)> {
    (0..layout.banks).flat_map(|bank| {
        let (records, page) = (layout.bank(bank).start + unit as usize * 4 * layout.page_bytes, layout.index_bank(bank).start + unit as usize * 8448);
        [(3, records, rows * layout.page_bytes / 64), (4, page, rows / 4 * 128), (4, page + 64 * 128, rows / 4 * 4)]
    }).collect()
}

/// Main memory for copies of snapshots in the tests that keep some.
pub(in crate::families::ling33) const HOST: u64 = 1 << 30;

/// Slot `to` has all that slot `from` had in `first`: recurrent states, convolution tails and open blocks on every GPU.
fn assert_slot(rig: &Rig<'_>, first: &[Vec<Vec<u8>>], found: &[Vec<Vec<u8>>], from: usize, to: usize) {
    for (gpu, card) in rig.backend.engine().gpus.iter().enumerate() {
        let (sources, targets) = (places(&card.states.layout, from), places(&card.states.layout, to));
        for which in 0..3 {
            assert!(!sources[which].is_empty());
            for (source, target) in sources[which].iter().zip(&targets[which]) {
                assert!(found[gpu][which][target.clone()] == first[gpu][which][source.clone()], "slot {to} from slot {from}: GPU {gpu}, buffer {which}");
            }
        }
    }
}

/// Unit `to` has the first `rows` rows of unit `from` in `first` with their complete blocks, and behind them what it had.
fn assert_tail(rig: &Rig<'_>, first: &[Vec<Vec<u8>>], found: &[Vec<Vec<u8>>], from: u32, to: u32, rows: usize) {
    assert_unit(rig, first, first, found, from, to, rows)
}

/// As [`assert_tail`], for a unit `to` that had the bytes of `before` when it took the rows.
fn assert_unit(rig: &Rig<'_>, first: &[Vec<Vec<u8>>], before: &[Vec<Vec<u8>>], found: &[Vec<Vec<u8>>], from: u32, to: u32, rows: usize) {
    for (gpu, card) in rig.backend.engine().gpus.iter().enumerate() {
        let layout = &card.cache.layout;
        let mut expected = before[gpu].clone();
        for (&(which, source, bytes), &(_, target, _)) in unit_places(layout, from, rows).iter().zip(&unit_places(layout, to, rows)) {
            expected[which][target..target + bytes].copy_from_slice(&first[gpu][which][source..source + bytes]);
        }
        for (which, at, bytes) in unit_places(layout, to, UNIT_ROWS) {
            assert!(found[gpu][which][at..at + bytes] == expected[which][at..at + bytes], "{rows} rows of unit {from} in unit {to}: GPU {gpu}, buffer {which}");
        }
    }
}

/// Test 5 of the plan: the same prompt once more and 200 tokens, through the shared cache. It goes on at 1,000 with the
/// first one's states in its own slot, shares three units, has a copy of the tail unit, and its rows go into units of its
/// own. Planted mistake: the check of what a call writes counts record pages, not units.
#[test]
fn a_prompt_seen_before_goes_on_where_its_snapshot_ends() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(cards(gpus), |rig| {
            let (family, mut cache) = kept(&rig)?;
            let tokens = prompt(1200, 0);
            let mut first = admit(&rig, &family, &mut cache, &tokens[..1000], 0)?;
            assert_eq!((first.resume, first.placement.len), (0, 0));
            rig.prefill_in(cache.pool(), &mut first.placement, &tokens[..1000])?;
            let bytes = fill(&rig)?;
            assert!(snapshot(&family, &mut cache, &tokens, &first.placement)?);
            let mut second = admit(&rig, &family, &mut cache, &tokens, 1)?;
            assert_eq!((second.resume, second.placement.len, family.state_rows[1].get(), family.state_rows[0].get()), (1000, 1000, 1000, 1000));
            // The request, the snapshot and the new request read the three full units; each has a tail unit of its own.
            let (old, new) = (first.placement.pages.clone(), second.placement.pages.clone());
            assert_eq!((&new[..3], new.len()), (&old[..3], 6), "{old:?} {new:?}");
            assert!(new[..3].iter().all(|&unit| cache.pool().refs(unit) == 3) && new[3..].iter().all(|&unit| cache.pool().refs(unit) == 1 && !old.contains(&unit)));
            let found = contents(&rig, &family)?;
            assert_slot(&rig, &bytes, &found, 0, 1);
            assert_tail(&rig, &bytes, &found, old[3], new[3], 232);
            // The 200 new rows end in the copy of the tail unit and the unit behind it.
            rig.prefill_in(cache.pool(), &mut second.placement, &tokens[1000..])?;
            assert_eq!((second.placement.len, family.state_rows[1].get(), family.state_rows[0].get()), (1200, 1200, 1000));
            assert!(contents(&rig, &family)? == found, "the kernels of the fixture write nothing");
            // A row in a unit that others read is refused before anything is queued.
            let mut shared = Placement { len: 700, ..second.placement.clone() };
            let error = rig.prefill_in(cache.pool(), &mut shared, &tokens[..10]).unwrap_err().to_string();
            assert_eq!(error, format!("Ling-3.3 would write unit {}, which others read", new[2]));
            Ok(())
        })?;
    }
    Ok(())
}

fn refusal(error: cuteafd_engine::prefix::PrefixError) -> String { format!("{:#}", anyhow::Error::from(error)) }

/// Test 6 of the plan: a snapshot is taken only where the states are. Planted mistake: the count of the states' rows is not
/// compared.
#[test]
fn a_snapshot_is_refused_where_the_states_are_not() -> Result<()> {
    on_cards(cards(1), |rig| {
        let (family, mut cache) = kept(&rig)?;
        let tokens = prompt(400, 1);
        let mut request = admit(&rig, &family, &mut cache, &tokens[..300], 0)?.placement;
        rig.prefill_in(cache.pool(), &mut request, &tokens[..300])?;
        let free = cache.pool().free();
        let turn = |cache: &mut Cache<'_>, request: &Placement| cache.capture(&family, SnapshotKind::Turn, &tokens[..request.len], request, After::default());
        // A step whose row is final: the states have it at once, the sequence when the step is accepted.
        rig.step_in(cache.pool(), &[(&mut request, &tokens[300..301])], false)?;
        let error = refusal(turn(&mut cache, &request).unwrap_err());
        assert!(error.contains("a Ling-3.3 snapshot at 300 of slot 0, which ends at 300 and has its states at 301"), "{error}");
        // The units and the mark of the snapshot that was not taken are free again.
        assert_eq!(cache.pool().free(), free);
        rig.accept_all(&mut [(&mut request, &tokens[300..301], Some(1), false)], false)?;
        assert!(turn(&mut cache, &request)?);
        let free = cache.pool().free();
        // Four final rows of which the sequence keeps one, at its end.
        rig.step_in(cache.pool(), &[(&mut request, &tokens[301..305])], false)?;
        rig.accept_all(&mut [(&mut request, &tokens[301..305], Some(1), true)], false)?;
        assert_eq!((request.len, family.state_rows[0].get()), (302, 305));
        let error = refusal(turn(&mut cache, &request).unwrap_err());
        assert!(error.contains("which ends at 302 and has its states at 305"), "{error}");
        assert_eq!(cache.pool().free(), free);
        // The family itself refuses an empty sequence, another length than the sequence's, and a restore without a mark.
        let mut other = Placement { slot: 1, ..request.clone() };
        for (len, at) in [(0, 0), (301, 302)] {
            other.len = at;
            family.state_rows[1].set(at);
            assert!(family.capture(MarkSlot(0), &other, len).is_err(), "{len} of {at}");
        }
        assert!(family.restore(None, &mut other, 64).is_err() && family.restore(Some(MarkSlot(0)), &mut other, 0).is_err());
        assert!(family.restore(Some(MarkSlot(0)), &mut Placement { slot: SLOTS, ..request.clone() }, 64).is_err());
        Ok(())
    })
}

/// Test 7 of the plan: rows 251 to 262 are proposed and three are kept, so the sequence ends at 254, inside a block, a record
/// page and a unit. A snapshot there has 254 rows and 63 keys: the 64th, which a rejected row wrote, stays out. Planted
/// mistake: blocks rounded up.
#[test]
fn a_snapshot_after_rejected_rows_holds_the_complete_blocks_only() -> Result<()> {
    on_cards(cards(1), |rig| {
        let (family, mut cache) = kept(&rig)?;
        let tokens = prompt(300, 2);
        let mut request = admit(&rig, &family, &mut cache, &tokens[..251], 0)?.placement;
        rig.prefill_in(cache.pool(), &mut request, &tokens[..251])?;
        rig.step_in(cache.pool(), &[(&mut request, &tokens[251..263])], true)?;
        assert_eq!(family.state_rows[0].get(), 251, "rows that may be rejected change no state");
        rig.accept_all(&mut [(&mut request, &tokens[251..263], Some(3), false)], true)?;
        assert_eq!((request.len, family.state_rows[0].get()), (254, 254));
        // Bytes everywhere: also where the rejected rows have left records and a key.
        let bytes = fill(&rig)?;
        assert!(snapshot(&family, &mut cache, &tokens, &request)?);
        let restored = admit(&rig, &family, &mut cache, &tokens[..290], 1)?;
        assert_eq!((restored.resume, family.state_rows[1].get()), (254, 254));
        let found = contents(&rig, &family)?;
        assert_slot(&rig, &bytes, &found, 0, 1);
        assert_ne!(request.pages[0], restored.placement.pages[0]);
        assert_tail(&rig, &bytes, &found, request.pages[0], restored.placement.pages[0], 254);
        Ok(())
    })
}

/// Test 8 of the plan: a request and one restored from its snapshot into another slot go on in one step, and each keeps
/// rows of its own: a line for each slot in the commit's table, and each slot's states counted by itself. Planted mistake:
/// the kept rows counted for the first sequence's slot.
#[test]
fn a_request_and_its_restored_copy_go_on_in_one_step_each_in_its_slot() -> Result<()> {
    on_cards(cards(2), |rig| {
        let (family, mut cache) = kept(&rig)?;
        let tokens = prompt(600, 3);
        let other = [&tokens[..500], &prompt(40, 9)[..]].concat();
        let mut first = admit(&rig, &family, &mut cache, &tokens[..500], 0)?.placement;
        rig.prefill_in(cache.pool(), &mut first, &tokens[..500])?;
        let bytes = fill(&rig)?;
        assert!(snapshot(&family, &mut cache, &tokens, &first)?);
        let mut second = admit(&rig, &family, &mut cache, &other, 2)?;
        assert_eq!((second.resume, second.placement.slot), (500, 2));
        assert_slot(&rig, &bytes, &contents(&rig, &family)?, 0, 2);
        let rows = [&tokens[500..505], &other[500..508]];
        rig.step_in(cache.pool(), &[(&mut first, rows[0]), (&mut second.placement, rows[1])], true)?;
        rig.accept_all(&mut [(&mut first, rows[0], Some(2), false), (&mut second.placement, rows[1], Some(5), false)], true)?;
        assert_eq!((first.len, second.placement.len), (502, 505));
        assert_eq!(family.state_rows.iter().map(Cell::get).collect::<Vec<_>>(), [502, 0, 505, 0]);
        let engine = rig.backend.engine();
        engine.drain()?;
        for (gpu, card) in engine.gpus.iter().enumerate() {
            let table = read(&rig, gpu, view(card.wave_buffer(0, "tables")?, 0, 24)?)?;
            let table = table.chunks(4).map(|entry| i32::from_le_bytes(entry.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!(table, [0, 2, 0, 5, 2, 5], "slots, first rows and kept rows on GPU {gpu}");
        }
        Ok(())
    })
}

/// Test 9 of the plan: a slot that had a sequence starts the next one from zero in all it keeps, the open blocks too, or
/// from the mark of a snapshot, and then goes on without zeroing anything. Planted mistake: the open blocks not zeroed.
#[test]
fn a_reused_slot_starts_from_zero_or_from_its_mark() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(cards(gpus), |rig| {
            let (family, mut cache) = kept(&rig)?;
            let tokens = prompt(700, 4);
            let mut old = admit(&rig, &family, &mut cache, &tokens[..300], 0)?.placement;
            rig.prefill_in(cache.pool(), &mut old, &tokens[..300])?;
            let bytes = fill(&rig)?;
            assert!(snapshot(&family, &mut cache, &tokens, &old)?);
            cache.release(&family, &old.pages)?;

            let other = prompt(100, 5);
            let mut cold = admit(&rig, &family, &mut cache, &other, 0)?;
            assert_eq!(cold.resume, 0);
            rig.prefill_in(cache.pool(), &mut cold.placement, &other)?;
            assert_eq!(family.state_rows[0].get(), 100);
            let found = contents(&rig, &family)?;
            for (gpu, card) in rig.backend.engine().gpus.iter().enumerate() {
                for (which, ranges) in places(&card.states.layout, 0).iter().enumerate() {
                    let mut expected = bytes[gpu][which].clone();
                    for range in ranges { expected[range.clone()].fill(0); }
                    assert!(found[gpu][which] == expected, "slot 0 from zero and the others as they were: GPU {gpu}, buffer {which}");
                }
            }
            cache.release(&family, &cold.placement.pages)?;

            let mut warm = admit(&rig, &family, &mut cache, &tokens[..500], 0)?;
            assert_eq!((warm.resume, family.state_rows[0].get()), (300, 300));
            rig.prefill_in(cache.pool(), &mut warm.placement, &tokens[300..500])?;
            assert_eq!(family.state_rows[0].get(), 500);
            let found = contents(&rig, &family)?;
            assert!((0..gpus).all(|gpu| found[gpu][..3] == bytes[gpu][..3]), "slot 0 from its mark, and nothing zeroed behind it");
            Ok(())
        })?;
    }
    Ok(())
}

/// A request whose rows lie elsewhere than their numbers say, as behind an image.
struct Shifted;

impl RowPositions for Shifted {
    fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>> { Ok((start..start + rows).flat_map(|row| [row as i64 + 1000, -5, row as i64 % 7]).collect()) }
}

/// Test 10 of the plan: a snapshot has no positions, so a restored request's rows take theirs from the request, and no
/// request goes on inside an image. Planted mistake: the positions of text.
#[test]
fn a_restored_request_takes_its_positions_from_the_request() -> Result<()> {
    on_cards(cards(1), |rig| {
        let (family, mut cache) = kept(&rig)?;
        let tokens = prompt(1100, 6);
        let mut first = admit(&rig, &family, &mut cache, &tokens[..1000], 0)?.placement;
        rig.prefill_in(cache.pool(), &mut first, &tokens[..1000])?;
        assert!(snapshot(&family, &mut cache, &tokens, &first)?);
        let mut second = admit(&rig, &family, &mut cache, &tokens, 1)?;
        assert_eq!(second.resume, 1000);
        let image = || Ok::<_, anyhow::Error>(RequestMedia::new(vec![MediaSpan { start: 100, len: 50, key: MediaKey::Image(ImageKey([7; 32])) }],
            rig.backend.engine().cfg.hidden, tokens.len())?);
        for (resume, inside) in [(120, true), (100, false), (150, false)] {
            let mut placement = Placement { len: resume, ..second.placement.clone() };
            let bound = rig.backend.bind_request(&mut placement, None, image()?, &tokens, resume);
            assert_eq!(bound.err().map(|error| error.to_string()), inside.then(|| format!("a Ling-3.3 request goes on at {resume}, inside an image")));
        }
        rig.backend.bind_request(&mut second.placement, Some(Rc::new(Shifted)), image()?, &tokens, 1000)?;
        rig.prefill_in(cache.pool(), &mut second.placement, &tokens[1000..])?;
        rig.backend.engine().drain()?;
        let table = read(&rig, 0, view(rig.backend.engine().buffer(0, 1, Buf::Positions3d)?, 0, 100 * 3 * 8)?)?;
        let table = table.chunks(8).map(|entry| i64::from_le_bytes(entry.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(table, Shifted.rows(1000, 100)?);
        Ok(())
    })
}

/// Test 12 of the plan: the options that the family refuses, the arenas under the plan's names, the geometry that the plan
/// counts with, and what an evicted snapshot leaves: nothing.
#[test]
fn options_owners_and_eviction_follow_the_plan() -> Result<()> {
    on_cards(cards(2), |rig| {
        let refused = |args: PrefixArgs, marks: usize| rig.snapshots(&args, marks, 0).err().map(|error| error.to_string()).unwrap_or_default();
        assert_eq!(refused(PrefixArgs { prefix_partial: Toggle::On, ..on_the_cards(4) }, MARKS),
            "--prefix-partial on: a Ling-3.3-flash request can only go on where a snapshot has its recurrent states; set it to off");
        // Main memory that the plan has and the server's settings switch off.
        let host = rig.snapshots(&on_the_cards(4), MARKS, HOST).err().map(|error| error.to_string());
        assert_eq!(host, Some(format!("--host-cache-bytes 0, and Ling-3.3's plan has {HOST} bytes of main memory for snapshots")));
        assert_eq!(refused(served(), MARKS), "Ling-3.3's prefix cache needs the number of entries that its plan was made for");
        assert_eq!(refused(on_the_cards(4), MARKS + 1), "Ling-3.3's states are planned for 3 prefix marks on GPU 0, not 4");
        // No entries: units for the requests, and nothing kept.
        let (_, off, _) = rig.snapshots(&on_the_cards(0), MARKS, 0)?;
        assert!(!off.enabled());

        let (family, mut cache, owners) = rig.snapshots(&on_the_cards(8), MARKS, 0)?;
        let engine = rig.backend.engine();
        assert_eq!(owners.iter().map(|owner| (owner.id.clone(), owner.card, owner.bytes as usize)).collect::<Vec<_>>(),
            (0..2).map(|gpu| (format!("ling33.r{gpu}.marks"), Some(gpu as i32), engine.gpus[gpu].states.layout.marks_bytes().unwrap())).collect::<Vec<_>>());
        let layout = family.layout();
        let (counted, planned) = (layout.host_geometry(), host_cache_geometry(&engine.cfg, 2, MlaKvLayout::Fp8, KdaState::F32, 0)?);
        assert_eq!((counted.unit_rows, counted.page_bytes, counted.mark_bytes, counted.draft_bytes + counted.draft_page_bytes),
            (planned.unit_rows, planned.page_bytes, planned.mark_bytes, 0));
        assert_eq!((layout.pages, layout.rule, layout.mark_store, layout.page_owners), (engine.layout.units(), ReuseRule::EXACT, MarkStore::Arena, PageOwners::Uniform));
        assert_eq!((cache.enabled(), cache.pool().capacity(), cache.pool().page_rows(), family.capture_reach(), family.host_pages_by_tokens()),
            (true, layout.pages, UNIT_ROWS, 0, false));
        assert_eq!(family.record_format().schema, "ling33_csa_kda_f32_v1");

        // Four prompts and three marks: the fourth snapshot takes the place of the first.
        let prompts = (0..4).map(|n| prompt(300, 10 + n)).collect::<Vec<_>>();
        for (n, tokens) in prompts.iter().enumerate() {
            let mut request = admit(&rig, &family, &mut cache, tokens, n % SLOTS)?.placement;
            rig.prefill_in(cache.pool(), &mut request, tokens)?;
            assert!(snapshot(&family, &mut cache, tokens, &request)?, "prompt {n}");
            cache.release(&family, &request.pages)?;
        }
        // Each of the three keeps two units, and the units of the first are free again.
        assert_eq!(cache.pool().free(), layout.pages - 3 * 2);
        for (n, tokens) in prompts.iter().enumerate() {
            let request = admit(&rig, &family, &mut cache, &[&tokens[..], &prompt(20, 99)[..]].concat(), 0)?;
            assert_eq!(request.resume, if n == 0 { 0 } else { 300 }, "prompt {n}");
            cache.release(&family, &request.placement.pages)?;
        }
        assert_eq!(cache.pool().free(), layout.pages - 3 * 2);
        Ok(())
    })
}

/// Test 11 of the plan: a snapshot that the cards have given up comes back from main memory, into other units and another
/// slot, with every byte: three whole units, the rows of the tail unit and the mark. An engine with another precision of
/// the recurrent states does not take it. Planted mistake: the precision is no part of what a snapshot says it is.
#[test]
fn a_snapshot_comes_back_from_main_memory_and_only_into_the_same_states() -> Result<()> {
    for (gpus, owners) in [(1, MlaOwners::ByTurns), (2, MlaOwners::ByTurns), (2, MlaOwners::MostOnFirst)] {
        on_cards_drafting(cards(gpus), Extra { owners, ..Extra::default() }, |rig| {
            let args = PrefixArgs { prefix_cache_entries: 8, host_cache_bytes: HostBudget::Bytes(HOST), ..served() };
            let (mut family, mut cache, _) = rig.snapshots(&args, MARKS, HOST)?;
            let tokens = prompt(1200, 7);
            let mut first = admit(&rig, &family, &mut cache, &tokens[..1000], 0)?.placement;
            rig.prefill_in(cache.pool(), &mut first, &tokens[..1000])?;
            let bytes = fill(&rig)?;
            assert!(snapshot(&family, &mut cache, &tokens, &first)?);
            cache.release(&family, &first.pages)?;
            // The cards give the snapshot up: its units and its mark are free, and other bytes are everywhere.
            cache.clear(&family)?;
            assert_eq!((cache.pool().free(), cache.arena().free()), (cache.pool().capacity(), MARKS));
            let other = rig.backend.engine().gpus.iter().enumerate().map(|(gpu, card)| buffers(card).into_iter().enumerate().map(|(which, buffer)| {
                let data = coded(gpu + 2, which, buffer.bytes);
                write(&rig, gpu, buffer, &data).map(|()| data)
            }).collect()).collect::<Result<Vec<Vec<_>>>>()?;

            // An engine whose recurrent states are in BF16 reads none of it, and neither does one that has the MLA layers
            // on other cards.
            let (cfg, states) = (&rig.backend.engine().cfg, &rig.backend.engine().lead().states.layout);
            let same = family.identity;
            assert_eq!(same, identity(cfg, states, None));
            let mut others = vec![StateLayout { kda: KdaLayout { state: KdaState::Bf16, ..states.kda }, ..states.clone() }];
            if owners != MlaOwners::ByTurns { others.push(StateLayout { owners: MlaOwners::ByTurns, ..states.clone() }); }
            for other in others {
                family.identity = identity(cfg, &other, None);
                assert_ne!(same, family.identity);
                let cold = admit(&rig, &family, &mut cache, &tokens, 1)?;
                assert_eq!((cold.resume, cache.stats().host_promotions), (0, 0));
                cache.release(&family, &cold.placement.pages)?;
            }
            family.identity = same;

            let second = admit(&rig, &family, &mut cache, &tokens, 1)?;
            assert_eq!((second.resume, second.placement.len, family.state_rows[1].get(), cache.stats().host_promotions), (1000, 1000, 1000, 1));
            let found = contents(&rig, &family)?;
            assert_slot(&rig, &bytes, &found, 0, 1);
            for (n, (&old, &new)) in first.pages.iter().zip(&second.placement.pages).enumerate().take(4) {
                assert_unit(&rig, &bytes, &other, &found, old, new, if n < 3 { UNIT_ROWS } else { 232 });
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Snapshots of a launch without a drafter keep the name they always had. One that has the MLA layers on other cards is
/// named by the owner of each, so any later division of them is another name too.
#[test]
fn a_snapshot_names_the_owners_of_the_mla_layers_unless_they_take_turns() -> Result<()> {
    use cuteafd_loader_ling33::families::ling33::testing::official_config;
    let cfg = Ling33Config::from_hf(&official_config())?;
    let named = |gpus, owners| -> Result<PrefixIdentity> {
        Ok(identity(&cfg, &StateLayout::new(&cfg, gpus, owners, 0, MlaKvLayout::Fp8, KdaState::F32, 4, 0, 64)?, None))
    };
    let plain = "ling33_csa_kda_f32_v1/kv=mla-fp8-v1[512+64]/draft=cold/tp=";
    assert_eq!(named(1, MlaOwners::ByTurns)?.to_string(), format!("{plain}whole"));
    assert_eq!(named(2, MlaOwners::ByTurns)?.to_string(), format!("{plain}layers2"));
    assert_eq!(named(2, MlaOwners::MostOnFirst)?, named(2, MlaOwners::ByTurns)?.with_geometry(&[0, 1, 0, 0, 0, 1, 0, 0, 0]));
    assert_ne!(named(2, MlaOwners::MostOnFirst)?, named(2, MlaOwners::ByTurns)?);
    Ok(())
}

/// Clients repeat a prompt exactly. A snapshot that ends with the prompt serves it only together with the logits of its
/// last row, which the scheduler keeps with it; without them the request is computed in full, because the states are
/// nowhere but at the end.
#[test]
fn a_prompt_repeated_exactly_needs_the_logits_of_its_last_row() -> Result<()> {
    on_cards(cards(1), |rig| {
        let (family, mut cache) = kept(&rig)?;
        for (salt, logits) in [(20, false), (21, true)] {
            let tokens = prompt(1000, salt);
            let mut first = admit(&rig, &family, &mut cache, &tokens, 0)?.placement;
            rig.prefill_in(cache.pool(), &mut first, &tokens)?;
            let after = if logits { After::from_logits(&[0.0, 2.0, 1.0], true) } else { After::default() };
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &first, after)?);
            let again = admit(&rig, &family, &mut cache, &tokens, 1)?;
            let served = again.after.as_ref().and_then(|after| after.greedy);
            assert_eq!((again.resume, again.placement.len, served), if logits { (1000, 1000, Some(1)) } else { (0, 0, None) }, "logits kept: {logits}");
            // One row less than the snapshot is no place to go on from either.
            let shorter = admit(&rig, &family, &mut cache, &tokens[..999], 2)?;
            assert_eq!(shorter.resume, 0);
            for request in [&first, &again.placement, &shorter.placement] { cache.release(&family, &request.pages)?; }
        }
        Ok(())
    })
}

/// `#1521` PR 8: verifies `Cache::new_with_dmabuf`, `Kept::kv_tier_spec`, live
/// `PrefixFamilyPageMapper::from_family_with_devices` 1:1 parity with `spark_kv_components_for_caches`
/// across 1-GPU & 2-GPU (`ByTurns` + asymmetric `MostOnFirst`) and non-BMS & BMS (`I4m`), plus
/// real `KvTierRuntime` (`HostDdr5`) vaulted positional-mark round-trip (KDA recurrent + conv +
/// CSA open blocks + BMS open page) & `[UNQUALIFIED_WORK]` warning behavior.
#[test]
fn ling33_kv_tier_dmabuf_mapper_parity_and_vaulted_marks_round_trip() -> Result<()> {
    use crate::shared::kv_paging::{
        build_shared_kv_tier_runtime, BeginRestoreOutcome, EvictStepResult,
        PrefixFamilyPageMapper, RestoreCompletion,
    };
    use crate::shared::prefix::KvTierModeArg;
    use cuteafd_core::prefix::{KvTierEligibility, OpenPageRows};
    use cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES;
    use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
    use cuteafd_engine::reserve::{KvReserve, ReserveConfig};
    use cuteafd_engine::prefix::{
        validate_family_kv_tier_spec, MarkSlot, RestoreCandidate, RestoreContext, RestorePlan,
    };
    use cuteafd_loader_ling33::families::ling33::placement::spark_kv_components_for_caches;
    use cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES;
    use std::sync::{Arc, Mutex};

    // 1. Live dmabuf allocation sizes, alignment, owner split, spec validation, and 1:1 mapper parity.
    for (gpus, owners, kv) in [
        (1usize, MlaOwners::ByTurns, MlaKvLayout::Fp8),
        (1, MlaOwners::ByTurns, MlaKvLayout::I4m),
        (2, MlaOwners::ByTurns, MlaKvLayout::Fp8),
        (2, MlaOwners::MostOnFirst, MlaKvLayout::I4mRopeI8),
    ] {
        on_cards_drafting(with(gpus, kv), Extra { owners, ..Extra::default() }, |rig| {
            let engine = rig.backend.engine();
            // Verify `Cache::new_with_dmabuf(..., true)` exact raw size & 4 KiB alignment on every GPU.
            let rounded = |b: usize| b.next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize);
            for gpu in &engine.gpus {
                let dmabuf_cache = crate::families::ling33::engine::Cache::new_with_dmabuf(gpu.stream.device, gpu.cache.layout.clone(), true)?;
                let want_rec = rounded(gpu.cache.layout.bytes()? + DMABUF_AFFINE_OVERALLOC_BYTES);
                let want_idx = rounded(gpu.cache.layout.index_bytes()? + DMABUF_AFFINE_OVERALLOC_BYTES);
                let kv_owners = dmabuf_cache.owners();
                assert_eq!(kv_owners[0].raw_buffer().bytes, want_rec);
                assert_eq!(kv_owners[1].raw_buffer().bytes, want_idx);
                assert_eq!(dmabuf_cache.records().ptr as usize % 4096, 0);
                assert_eq!(dmabuf_cache.keys().ptr as usize % 4096, 0);
            }

            let (family, _cache) = kept(&rig)?;
            let spec = family.kv_tier_spec();
            let fam_layout = family.layout();
            validate_family_kv_tier_spec(&spec, fam_layout).map_err(|e| anyhow::anyhow!("{e}"))?;
            assert!(matches!(spec.eligibility, KvTierEligibility::Supported { .. }));
            assert!(spec.has_positional_marks);
            assert!(!spec.parity_pool);
            assert_eq!(
                fam_layout.open_page,
                if kv.is_bms() { OpenPageRows::CarriedByMark } else { OpenPageRows::NoBmsPages }
            );
            assert_eq!(family.kv_allocations().len(), 2 * gpus);
            assert_eq!(family.mark_allocations().len(), gpus);
            assert_eq!(family.all_allocations().len(), 3 * gpus);

            let gpu_ranges: Vec<(i32, u64, u64)> = engine
                .gpus
                .iter()
                .flat_map(|g| {
                    let dev = g.stream.device.id;
                    [
                        (dev, g.cache.records().ptr as u64, g.cache.records().bytes as u64),
                        (dev, g.cache.keys().ptr as u64, g.cache.keys().bytes as u64),
                    ]
                })
                .collect();
            let mapper = PrefixFamilyPageMapper::from_family_with_devices(&family, |r| {
                gpu_ranges
                    .iter()
                    .find(|&&(_, base, len)| r.addr >= base && r.addr + r.bytes as u64 <= base + len)
                    .map(|&(dev, _, _)| dev)
                    .ok_or_else(|| crate::shared::kv_paging::KvPagingError::Rejected("unmapped".into()))
            })?;
            let layouts: Vec<CacheLayout> = engine.gpus.iter().map(|g| g.cache.layout.clone()).collect();
            assert_eq!(
                mapper.component_specs(),
                spark_kv_components_for_caches(&layouts)?,
                "gpus={gpus} owners={owners:?} kv={kv:?}: live mapper must match spark_kv_components_for_caches 1:1"
            );
            Ok(())
        })?;
    }

    // 2. Real `KvTierRuntime` (HostDdr5) end-to-end vaulted positional-mark round-trip (non-BMS & BMS):
    //    capture -> evict/vault -> poison ALL GPU buffers -> restore -> verify bit-exact slot & units!
    for (gpus, kv) in [(1usize, MlaKvLayout::Fp8), (2, MlaKvLayout::I4m)] {
        on_cards(with(gpus, kv), |rig| {
            let mut args = PrefixArgs {
                prefix_cache_entries: 8,
                host_cache_bytes: HostBudget::Bytes(HOST),
                ..served()
            };
            args.kv_tier = KvTierModeArg::HostDdr5;
            let (family, mut cache, _) = rig.snapshots(&args, MARKS, HOST)?;

            struct Capture(Arc<Mutex<Vec<String>>>);
            impl tracing::Subscriber for Capture {
                fn enabled(&self, _: &tracing::Metadata<'_>) -> bool { true }
                fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id { tracing::span::Id::from_u64(1) }
                fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
                fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
                fn event(&self, event: &tracing::Event<'_>) {
                    if event.metadata().target() == UNQUALIFIED_WORK_TARGET {
                        self.0.lock().unwrap().push(format!("{event:?}"));
                    }
                }
                fn enter(&self, _: &tracing::span::Id) {}
                fn exit(&self, _: &tracing::span::Id) {}
            }
            let off_args = PrefixArgs { kv_tier: KvTierModeArg::Off, ..args.clone() };
            let off_events = Arc::new(Mutex::new(Vec::new()));
            let off_rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&off_events)), || {
                build_shared_kv_tier_runtime(&off_args, &family, &mut cache)
            })?;
            assert!(off_rt.is_none() && off_events.lock().unwrap().is_empty());

            let on_events = Arc::new(Mutex::new(Vec::new()));
            let mut rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&on_events)), || {
                build_shared_kv_tier_runtime(&args, &family, &mut cache)
            })?
            .expect("Ling-3.3 HostDdr5 KvTierRuntime");
            assert_eq!(on_events.lock().unwrap().len(), 1);
            assert!(on_events.lock().unwrap()[0].contains(UNQUALIFIED_WORK_MARKER));

            // Prefill 340 tokens (1 full 256-token unit + 1 sealed 64-row BMS page + 20 open BMS rows).
            let len = 340usize;
            let tokens = prompt(400, 17);
            let mut first = admit(&rig, &family, &mut cache, &tokens[..len], 0)?.placement;
            rig.prefill_in(cache.pool(), &mut first, &tokens[..len])?;
            let bytes = fill(&rig)?;
            rig.backend.engine().drain()?;
            assert!(snapshot(&family, &mut cache, &tokens[..len], &first)?);
            cache.release(&family, &first.pages)?;

            // Force eviction of ALL device units -> snapshot + mark vaulted to Host DDR5!
            let total_units = family.layout().pages;
            assert_eq!(rt.ensure_free_pages(&mut cache, &family, total_units, None)?, EvictStepResult::Sufficient);
            assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
            assert_eq!(cache.stats().entries_prompt + cache.stats().entries_turn, 0);

            // Poison ALL GPU buffers (records, keys, KDA states, conv tails, CSA tails, BMS open pages, mark arenas).
            let _other = rig.backend.engine().gpus.iter().enumerate().map(|(gpu, card)| {
                buffers(card)
                    .into_iter()
                    .enumerate()
                    .map(|(which, buffer)| {
                        let data = coded(gpu + 2, which, buffer.bytes);
                        write(&rig, gpu, buffer, &data).map(|()| data)
                    })
                    .collect()
            }).collect::<Result<Vec<Vec<_>>>>()?;
            for (gpu, card) in family.cards.cards.iter().enumerate() {
                if let Some(arena) = &card.arena {
                    write(&rig, gpu, arena.buffer, &vec![0xDDu8; arena.buffer.bytes])?;
                }
            }
            rig.backend.engine().drain()?;

            // Restore from Host DDR5 vault -> verify bit-identical KDA/conv/CSA/BMS slot + units!
            let hit = rt
                .match_vaulted_prefix(&tokens, &[], true, &family.record_format(), None)
                .expect("Ling-3.3 vaulted snapshot match");
            let mut reserve = KvReserve::new(ReserveConfig::new(UNIT_ROWS, 0, -1, 1024).unwrap(), UNIT_ROWS);
            let lease = reserve.lease(tokens.len(), 16, 1, 1024).unwrap();
            let BeginRestoreOutcome::Admitted {
                conversation_id,
                mut placement,
                ..
            } = rt.begin_vaulted_restore(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                None,
                false,
                hit.snapshot_id,
                |card_pages| rig.backend.placement(card_pages, 1),
            )?
            else {
                anyhow::bail!("expected Admitted restore");
            };
            let mut ready = None;
            for _ in 0..8 {
                let rep = rt.poll_and_step(&mut cache, &family)?;
                if let Some(c) = rep.completions.into_iter().next() {
                    ready = Some(c);
                    break;
                }
            }
            let Some(RestoreCompletion::Ready { conversation_id: done_id, resume, meta, .. }) = ready
            else {
                anyhow::bail!("expected Ready completion");
            };
            assert_eq!((done_id, resume), (conversation_id, len));
            let plan = RestorePlan::under(
                cache.layout().reuse(),
                RestoreCandidate {
                    common: resume,
                    snapshot_end: resume,
                    target_end: tokens.len(),
                    resume,
                    media: &[],
                    saved_media: &[],
                },
            );
            let ctx = RestoreContext {
                native_tokens: &tokens,
                media: &[],
                approximate_from: None,
            };
            rt.apply_ready_restore(
                conversation_id,
                &mut cache,
                &family,
                &mut placement,
                meta.as_ref(),
                &plan,
                &ctx,
            )?;
            let dst = placement;
            assert_eq!((resume, dst.len, family.state_rows[1].get()), (len, len, len));
            let found = contents(&rig, &family)?;
            assert_slot(&rig, &bytes, &found, 0, 1);
            let causal_frontier = family.write_frontier(len);
            for (n, (&old, &new)) in first.pages.iter().zip(&dst.pages).enumerate().take(2) {
                let rows = if n == 0 {
                    UNIT_ROWS
                } else {
                    causal_frontier.saturating_sub(UNIT_ROWS)
                };
                for (gpu, card) in rig.backend.engine().gpus.iter().enumerate() {
                    let layout = &card.cache.layout;
                    for (&(which, source, nbytes), &(_, target, _)) in
                        unit_places(layout, old, rows).iter().zip(&unit_places(layout, new, rows))
                    {
                        assert_eq!(
                            found[gpu][which][target..target + nbytes],
                            bytes[gpu][which][source..source + nbytes],
                            "gpus={gpus} kv={kv:?} unit {n} ({rows} causal rows) {old}->{new} GPU {gpu} buf {which}"
                        );
                    }
                }
            }
            cache.release(&family, &dst.pages)?;

            // 3. Corruption / truncation / length-mismatch / non-quiescent fault fail-closed checks.
            let segs = family.mark_segments(MarkSlot(0));
            let mark_bytes = family.layout().mark_bytes;
            let mut vault = crate::shared::kv_paging::InMemoryMarkSideVault::new(
                mark_bytes,
                (mark_bytes * 2) as u64,
                |r| Ok(vec![0x6Bu8; r.bytes]),
                |_, _| Ok(()),
            )?;
            use crate::shared::kv_paging::{KvPagingError, MarkSideVault, MarkVaultFault, TierHealth};
            let handle = vault.capture_mark(&mut cache, &segs)?;
            assert!(matches!(vault.capture_mark(&mut cache, &[]), Err(KvPagingError::Rejected(_))));
            let mut trunc = segs.clone();
            trunc[0].bytes -= 1;
            assert!(matches!(vault.capture_mark(&mut cache, &trunc), Err(KvPagingError::Rejected(_))));
            let mut over = segs.clone();
            over[0].bytes += 1;
            assert!(matches!(vault.capture_mark(&mut cache, &over), Err(KvPagingError::Rejected(_))));
            let mut bad_len = handle;
            bad_len.bytes -= 1;
            assert!(matches!(vault.restore_mark(&mut cache, bad_len, &segs), Err(KvPagingError::Rejected(_))));
            let mut stale = handle;
            stale.generation = stale.generation.wrapping_add(1);
            assert!(matches!(vault.restore_mark(&mut cache, stale, &segs), Err(KvPagingError::Rejected(_))));
            assert!(matches!(vault.restore_mark(&mut cache, handle, &trunc), Err(KvPagingError::Rejected(_))));
            *vault.fault_handle().lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
                quiescent: false,
                reason: "injected Ling-3.3 mark DMA fault".into(),
            });
            assert!(matches!(
                vault.restore_mark(&mut cache, handle, &segs),
                Err(KvPagingError::Transport { quiescent: false, .. })
            ));
            assert!(matches!(
                <crate::shared::kv_paging::InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>>>::health(&vault),
                TierHealth::Down { quiescent: false, .. }
            ));
            assert_eq!(
                <crate::shared::kv_paging::InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>>>::stats(&vault).quarantined_slots,
                1
            );
            Ok(())
        })?;
    }
    Ok(())
}
