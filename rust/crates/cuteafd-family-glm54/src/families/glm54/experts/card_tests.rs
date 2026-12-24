//! The mounted experts on real cards, with this build's real programs. Run alone: the geometry is one per process.
use super::*;
use crate::shared::{experts::rtx::{ExpertInput, Routes, RtxExpertLayer},
    memory::{device::{Allocation, Stream}, TEST}};
use cuteafd_ffi::{expert_usage::UsagePhase, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::{live::{self, check, Rows}, routed::RoutedRequest, testing, Catalog};
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill::Request};

const HIDDEN: usize = GEOMETRY.hidden as usize;

/// One card's experts with the inputs of up to 4096 rows.
struct Card<'a> { experts: Exl3Tp2<'a>, stream: Stream<'a>, wire: Allocation<'a>, ids: Allocation<'a>, weights: Allocation<'a> }

impl Card<'_> {
    fn call(&mut self, library: &NativeLibrary, phase: UsagePhase, layer: usize, rows: &Rows) -> Result<Vec<f32>> {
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

/// The records of the really built packages pass every check that comes before the first allocation, on one card and on
/// two, and the scratch in them is that of the recipe which plans without a build. Needs no card.
#[test]
#[ignore = "requires CUTEAFD_PROGRAMS of a build with GLM-5.4's expert programs for one and two cards"]
fn the_built_programs_pass_the_checks_before_a_mount() -> Result<()> {
    let programs = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PROGRAMS").context("set CUTEAFD_PROGRAMS")?);
    let dir = tempfile::tempdir()?;
    testing::write_live(dir.path(), &[]);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let recipe = tempfile::tempdir()?;
    let planned = testing::write_programs(recipe.path(), catalog.routed_programs(&view)?, &[1, 2], &[]);
    for cards in [1usize, 2] {
        let open = |programs| RoutedBank::open(&view, &catalog, &RoutedRequest { programs, cards, sparks: 0, rows: 4096,
            decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO });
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
/// - decode and prefill come as close to the reference as INT8 allows, on one card or as the sum of two.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAMS of a build with GLM-5.4's expert programs, and CUTEAFD_CARDS (1 or 2) RTX cards"]
fn cards_run_the_experts_of_a_looped_layer() -> Result<()> {
    let cards: usize = std::env::var("CUTEAFD_CARDS").context("set CUTEAFD_CARDS")?.parse()?;
    let programs = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PROGRAMS").context("set CUTEAFD_PROGRAMS")?);
    cuteafd_core::set_expert_geometry(GEOMETRY).map_err(|set| anyhow::anyhow!("the process has geometry {set:?}; run this test alone"))?;
    let dir = tempfile::tempdir()?;
    // The first and the last looped layer, and the one after the loop.
    let layers = [26, 53, 54];
    testing::write_live(dir.path(), &layers);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs: &programs, cards, sparks: 0, rows: 4096,
        decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
    // SAFETY: this opt-in test loads only the operator's own native library.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB").context("set CUTEAFD_NATIVE_LIB")?)? };
    let ids: Vec<i32> = (0..cards as i32).collect();
    let devices: Vec<Device<'_>> = ids.iter().map(|&id| Device { library: &library, id }).collect();
    let checked = check_cards(&view, &bank, &layers, &ids, &vec![usize::MAX; cards])?;
    // Mounted with exactly the bytes the planner counts.
    let budget: Vec<usize> = checked.iter().map(|card| card.check.required_budget_bytes).collect();
    let mounted = mount_cards(&devices, &view, &bank, check_cards(&view, &bank, &layers, &ids, &budget)?)?;
    let mut mounted = mounted.into_iter().zip(&devices).map(|(experts, &device)| {
        let plane = |bytes| Allocation::new(device, 4096 * bytes, TEST);
        Ok(Card { experts: experts.context("a card without experts")?, stream: Stream::new(device)?,
            wire: plane(HIDDEN * 33 / 32)?, ids: plane(32)?, weights: plane(32)? })
    }).collect::<Result<Vec<_>>>()?;
    let mut call = |phase, layer, rows: &Rows| -> Result<Vec<Vec<f32>>> {
        mounted.iter_mut().map(|card| card.call(&library, phase, layer, rows)).collect()
    };
    let sum = |halves: &[Vec<f32>]| -> Vec<f32> {
        (0..halves[0].len()).map(|at| halves.iter().map(|half| half[at]).sum()).collect()
    };

    let first = Rows::new(16, 0);
    let work = tempfile::tempdir()?;
    for layer in layers {
        let want = live::reference(work.path(), layer, &first, None)?;
        let full = call(UsagePhase::Decode, layer, &first.repeated(64))?;
        let decode = check(&format!("layer {layer}, 64 decode rows"), &sum(&full), &want)?;
        for rows in [1usize, 2, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63] {
            for (rank, (few, full)) in call(UsagePhase::Decode, layer, &first.repeated(rows))?.iter().zip(&full).enumerate() {
                ensure!(few.iter().zip(full).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "layer {layer}, card {rank}: {rows} decode rows differ from the same rows among 64");
            }
        }
        let mut prefill = 0f64;
        for rows in [65usize, 256, 1000, 4096] {
            prefill = prefill.max(check(&format!("layer {layer}, {rows} prefill rows"),
                &sum(&call(UsagePhase::Prefill, layer, &first.repeated(rows))?), &want)?);
        }
        println!("layer {layer} on {cards} cards: largest error {decode:.4} in decode, {prefill:.4} in prefill");
    }
    // The order of a step: 26, 53, 26 again with other rows, 53, 54. Then the first call once more.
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
    check("layer 26, second cycle", &sum(&kept[&(1, 26)]), &want)?;
    ensure!(check("", &sum(&kept[&(0, 26)]), &want).is_err(), "the two cycles' rows can't be told apart");
    Ok(())
}
