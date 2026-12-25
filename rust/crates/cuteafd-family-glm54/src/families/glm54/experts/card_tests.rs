//! The mounted experts on real cards, with this build's real programs. Run without other tests: the geometry is one per
//! process.
use super::*;
use crate::shared::{experts::rtx::{ExpertInput, Routes, RtxExpertLayer},
    memory::{device::{Allocation, Stream}, TEST}};
use cuteafd_ffi::{expert_usage::UsagePhase, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::{live::{self, error, Mistake, Rows, LIMIT}, routed::RoutedRequest, testing, Catalog};
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill::Request};

const HIDDEN: usize = GEOMETRY.hidden as usize;

/// One card's experts with the inputs of up to 4096 rows.
pub(super) struct Card<'a> { pub experts: Exl3Tp2<'a>, stream: Stream<'a>, pub wire: Allocation<'a>, pub ids: Allocation<'a>, pub weights: Allocation<'a> }

impl Card<'_> {
    pub fn call(&mut self, library: &NativeLibrary, phase: UsagePhase, layer: usize, rows: &Rows) -> Result<Vec<f32>> {
        let bytes = |values: &[[u8; 4]]| values.concat();
        let ids = bytes(&rows.ids.iter().map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let weights = bytes(&rows.weights.iter().map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let device = self.stream.device;
        device.run(|| {
            library.copy_h2d(self.wire.buffer, &rows.wire)?;
            library.copy_h2d(self.ids.buffer, &ids)?;
            library.copy_h2d(self.weights.buffer, &weights)
        })?;
        let routes = Routes { ids: self.ids.buffer.ptr, weights: self.weights.buffer.ptr };
        // SAFETY: the inputs hold complete rows and stay until the stream drains below; no peer waits exist.
        device.run(|| unsafe { self.experts.enqueue_phase(phase, layer, rows.count(), ExpertInput::Fp8K32(self.wire.buffer.ptr),
            routes, self.stream.raw, &mut || ()) })?;
        self.stream.drain()?;
        let mut out = vec![0; rows.count() * HIDDEN * 4];
        let output = cuteafd_ffi::CuteafdDeviceBuffer { ptr: self.experts.output(), bytes: out.len(), device_id: device.id, flags: 0 };
        self.stream.copy_d2h(&mut out, output)?;
        Ok(out.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
}

/// The number of cards, the programs and the native library that the environment names.
fn setup() -> Result<(usize, std::path::PathBuf, NativeLibrary)> {
    let cards = std::env::var("CUTEAFD_CARDS").context("set CUTEAFD_CARDS")?.parse()?;
    let programs = std::env::var_os("CUTEAFD_PROGRAMS").context("set CUTEAFD_PROGRAMS")?.into();
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) {
        ensure!(set == GEOMETRY, "the process has geometry {set:?}; run these tests without others");
    }
    // SAFETY: these opt-in tests load only the operator's own native library.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB").context("set CUTEAFD_NATIVE_LIB")?)? };
    Ok((cards, programs, library))
}

/// The experts of `layers` of the package in `dir`, mounted with exactly the bytes the planner counts.
pub(super) fn mount<'a>(library: &'a NativeLibrary, programs: &std::path::Path, cards: usize, dir: &std::path::Path, layers: &[usize],
    class: &str, decode_rows: usize) -> Result<Vec<Card<'a>>> {
    let view = CheckpointView::select(dir, CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs, cards, sparks: 0, rows: 4096, decode_rows,
        prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
    ensure!(matches!(bank.routed, cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms::Slots(slots) if slots.class.name() == class), "{:?} is not class {class}", bank.routed);
    println!("class {class}: {}", bank.package.display());
    let ids: Vec<i32> = (0..cards as i32).collect();
    let devices: Vec<Device<'_>> = ids.iter().map(|&id| Device { library, id }).collect();
    let checked = check_cards(&view, &bank, layers, &ids, &vec![usize::MAX; cards])?;
    let budget: Vec<usize> = checked.iter().map(|card| card.check.required_budget_bytes).collect();
    let mounted = mount_cards(&devices, &view, &bank, check_cards(&view, &bank, layers, &ids, &budget)?)?;
    mounted.into_iter().zip(devices).map(|(experts, device)| {
        let plane = |bytes| Allocation::new(device, 4096 * bytes, TEST);
        Ok(Card { experts: experts.context("a card without experts")?, stream: Stream::new(device)?,
            wire: plane(HIDDEN * 33 / 32)?, ids: plane(32)?, weights: plane(32)? })
    }).collect()
}

fn sum(halves: &[Vec<f32>]) -> Vec<f32> {
    (0..halves[0].len()).map(|at| halves.iter().map(|half| half[at]).sum()).collect()
}

/// The records of the really built packages pass every check that comes before the first allocation, on one card and on
/// two, and the scratch in them is that of the recipe which plans without a build. Needs no card.
#[test]
#[ignore = "requires CUTEAFD_PROGRAMS of a build with GLM-5.4's expert programs for one and two cards"]
fn the_built_programs_pass_the_checks_before_a_mount() -> Result<()> {
    let programs = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PROGRAMS").context("set CUTEAFD_PROGRAMS")?);
    let dir = tempfile::tempdir()?;
    testing::write_live(dir.path(), &[], live::code);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let recipe = tempfile::tempdir()?;
    let planned = testing::write_programs(recipe.path(), catalog.routed_programs(&view)?, &[1, 2], &[]);
    for (cards, decode_rows) in [(1usize, 64usize), (1, 128), (2, 64), (2, 128)] {
        let open = |programs| RoutedBank::open(&view, &catalog, &RoutedRequest { programs, cards, sparks: 0, rows: 4096,
            decode_rows, prefill: Request::Auto, decode: fitq_decode::Request::AUTO });
        let bank = open(&programs)?;
        assert_eq!(bank.card_workspace()?, open(&planned)?.card_workspace()?, "{cards} cards");
        let devices: Vec<i32> = (0..cards as i32).collect();
        let checked = check_cards(&view, &bank, &[26, 53, 54], &devices, &vec![usize::MAX; cards])?;
        println!("{cards} cards: {:?} bytes of scratch and replies, {} with three layers", bank.card_workspace()?,
            checked[0].check.required_budget_bytes);
    }
    Ok(())
}

/// Real programs, real codes, and a reference no card had a part in:
/// - both calls of a looped layer, with another layer in between, give the same bits;
/// - a decoded row has the same bits at every row count;
/// - decode and prefill come as close to the reference as INT8 allows, on one card or as the sum of two, and are far
///   from a reference with a mistake in it.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAMS of a build with GLM-5.4's expert programs, and CUTEAFD_CARDS (1 or 2) RTX cards"]
fn cards_run_the_experts_of_a_looped_layer() -> Result<()> {
    let (cards, programs, library) = setup()?;
    let dir = tempfile::tempdir()?;
    // The first and the last looped layer, and the one after the loop.
    let layers = [26, 53, 54];
    testing::write_live(dir.path(), &layers, live::code);
    let mut mounted = mount(&library, &programs, cards, dir.path(), &layers, "H", 64)?;
    let mut call = |phase, layer, rows: &Rows| -> Result<Vec<Vec<f32>>> {
        mounted.iter_mut().map(|card| card.call(&library, phase, layer, rows)).collect()
    };

    let started = std::time::Instant::now();
    let first = Rows::new(16, 0);
    let work = tempfile::tempdir()?;
    // Everything is measured and printed before the limit judges it, so that one run is enough to set the limit.
    let (mut largest, mut smallest, mut full) = (0f64, f64::INFINITY, std::collections::BTreeMap::new());
    let mut prefill = Vec::new();
    for layer in layers {
        let want = live::reference(work.path(), layer, &first, None)?;
        let halves = call(UsagePhase::Decode, layer, &first.repeated(64))?;
        let mut errors = vec![(64usize, error(&sum(&halves), &want))];
        for rows in [65usize, 256, 1000, 4096] {
            let got = sum(&call(UsagePhase::Prefill, layer, &first.repeated(rows))?);
            errors.push((rows, error(&got, &want)));
            if layer == 26 && rows == 65 { prefill = got; }
        }
        largest = errors.iter().fold(largest, |most, &(_, error)| most.max(error));
        println!("{:4.0?} layer {layer} on {cards} cards, errors at 64 decode rows, then prefill rows: {errors:.5?}", started.elapsed());
        full.insert(layer, halves);
    }
    let decode = sum(&full[&26]);
    for mistake in Mistake::ALL {
        let wrong = live::reference(work.path(), 26, &first, Some(mistake))?;
        let errors = [error(&decode, &wrong), error(&prefill, &wrong)];
        smallest = errors.into_iter().fold(smallest, f64::min);
        println!("{:4.0?} {mistake:?} in the reference of layer 26, errors in decode and prefill: {errors:.5?}", started.elapsed());
    }
    println!("largest error {largest:.5}, smallest error with a mistake {smallest:.5}, limit {LIMIT}");
    for layer in layers {
        for rows in [1usize, 2, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63] {
            for (rank, (few, full)) in call(UsagePhase::Decode, layer, &first.repeated(rows))?.iter().zip(&full[&layer]).enumerate() {
                ensure!(few.iter().zip(full).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "layer {layer}, card {rank}: {rows} decode rows differ from the same rows among 64");
            }
        }
    }
    println!("{:4.0?} the same bits at every number of decode rows", started.elapsed());
    // The order of a step: 26, 53, 26 again with other rows, 53, 54. Then the whole step once more.
    let second = Rows::new(16, 1);
    let mut kept = std::collections::BTreeMap::new();
    for pass in 0..2 {
        for (cycle, layer, rows) in [(0, 26, &first), (0, 53, &first), (1, 26, &second), (1, 53, &second), (2, 54, &second)] {
            let got = call(UsagePhase::Decode, layer, rows)?;
            match kept.get(&(cycle, layer)) {
                None => { ensure!(pass == 0); kept.insert((cycle, layer), got); }
                Some(before) => ensure!(before == &got, "cycle {cycle}, layer {layer}: another step gives other bits"),
            }
        }
    }
    let want = live::reference(work.path(), 26, &second, None)?;
    let errors = [error(&sum(&kept[&(1, 26)]), &want), error(&sum(&kept[&(0, 26)]), &want)];
    println!("{:4.0?} second cycle of layer 26, errors with its own rows and with the first cycle's: {errors:.5?}", started.elapsed());
    ensure!(largest.max(errors[0]) <= LIMIT, "a row is {:.5} of its length away from the reference, more than {LIMIT}", largest.max(errors[0]));
    ensure!(smallest.min(errors[1]) > LIMIT, "a mistake gives an error of only {:.5}, within {LIMIT}", smallest.min(errors[1]));
    Ok(())
}

/// A row of a step of up to 128 rows has the bits it has alone, wherever the step is cut into two launches. Prefill steps
/// stay one launch.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAMS of a build with GLM-5.4's expert programs, and CUTEAFD_CARDS (1 or 2) RTX cards"]
fn a_decode_row_has_the_same_bits_alone_and_among_128() -> Result<()> {
    let (cards, programs, library) = setup()?;
    let dir = tempfile::tempdir()?;
    testing::write_live(dir.path(), &[26], live::code);
    let mut mounted = mount(&library, &programs, cards, dir.path(), &[26], "H", 128)?;
    let rows = Rows::new(128, 0);
    let mut call = |phase, rows: &Rows| -> Result<Vec<Vec<f32>>> {
        mounted.iter_mut().map(|card| card.call(&library, phase, 26, rows)).collect()
    };
    let alone = (0..128).map(|row| call(UsagePhase::Decode, &rows.part(row..row + 1))).collect::<Result<Vec<_>>>()?;
    ensure!((1..128).all(|row| alone[row] != alone[0]), "two different rows have the same sums");
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    // Every count from the front, then the same rows with the cut elsewhere.
    let steps = [1, 63, 64, 65, 127, 128].map(|count| 0..count).into_iter().chain([1..65, 1..66, 37..128, 63..128, 100..128]);
    for step in steps {
        let got = call(UsagePhase::Decode, &rows.part(step.clone()))?;
        for (at, row) in step.clone().enumerate() {
            for (card, got) in got.iter().enumerate() {
                ensure!(bits(&got[at * HIDDEN..][..HIDDEN]) == bits(&alone[row][card]), "card {card}: row {row} differs in decode rows {step:?}");
            }
        }
        println!("{cards} cards, decode rows {step:?}: every row as alone");
    }
    let work = tempfile::tempdir()?;
    let want = live::reference(work.path(), 26, &rows, None)?;
    for (phase, count) in [(UsagePhase::Decode, 128), (UsagePhase::Prefill, 65), (UsagePhase::Prefill, 128)] {
        let error = live::check("128 rows", &sum(&call(phase, &rows.part(0..count))?), &want[..count * HIDDEN])?;
        println!("{cards} cards, {count} rows in {phase:?}: largest error {error:.5}");
    }
    Ok(())
}

/// The package with 3 bits everywhere runs the programs of class M. The host can't decode it, so the same matrices in a
/// package of class H are the reference; [`cards_run_the_experts_of_a_looped_layer`] compares that class with the host.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAMS of a build with GLM-5.4's expert programs, and CUTEAFD_CARDS (1 or 2) RTX cards"]
fn the_three_bit_package_gives_what_class_h_gives() -> Result<()> {
    let (cards, programs, library) = setup()?;
    let (layers, rows) = ([26, 53], Rows::new(16, 0));
    let calls = [(UsagePhase::Decode, 64usize), (UsagePhase::Decode, 17), (UsagePhase::Prefill, 256), (UsagePhase::Prefill, 4096)];
    let run = |code, class| -> Result<Vec<Vec<f32>>> {
        let dir = tempfile::tempdir()?;
        testing::write_live(dir.path(), &layers, code);
        let mut mounted = mount(&library, &programs, cards, dir.path(), &layers, class, 64)?;
        let mut out = Vec::new();
        for layer in layers {
            for (phase, count) in calls {
                let rows = rows.repeated(count);
                out.push(sum(&mounted.iter_mut().map(|card| card.call(&library, phase, layer, &rows)).collect::<Result<Vec<_>>>()?));
            }
        }
        Ok(out)
    };
    let (got, want) = (run(live::three_bits, "M")?, run(live::three_bits_in_class_h, "H")?);
    let errors: Vec<f64> = got.iter().zip(&want).map(|(got, want)| error(got, want)).collect();
    let other = error(&got[0], &want[calls.len()]);
    println!("class M against class H, layers {layers:?} at 64 and 17 decode, 256 and 4096 prefill rows: {errors:.5?}, \
        equal bits {:?}; against the other layer {other:.5}", got.iter().zip(&want).map(|(a, b)| a == b).collect::<Vec<_>>());
    ensure!(errors.iter().all(|&error| error <= LIMIT) && other > LIMIT, "class M differs from class H, or two layers don't");
    Ok(())
}
