use super::*;
use crate::families::glm54::schedule::{Buf, Op, Schedule};
use cuteafd_loader_glm54::families::glm54::{dense::{DenseCore, DensePrecision}, testing, LayerPlan, StepShape};
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_prefill::Policy};
use std::collections::BTreeSet;

struct Package { _dir: tempfile::TempDir, view: CheckpointView, catalog: Catalog }

/// A package with the real names and shapes. `keep` leaves a matrix in 16 bits.
fn package(keep: impl Fn(&str) -> bool) -> Package {
    let dir = tempfile::tempdir().unwrap();
    // The experts have no 16-bit form, and the router bias is FP32.
    testing::write_with(dir.path(), |name| keep(name) && !name.contains(".experts.") && !name.ends_with("_bias"), |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    Package { catalog: Catalog::open(&view).unwrap(), view, _dir: dir }
}

fn cards(package: &Package, gpus: usize) -> Vec<DenseCard> {
    let shape = StepShape { gpus, gpu: 0, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 16, sequences: 16 };
    let int8 = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
    DenseCore::resolve(&package.catalog, &package.view, &testing::dense_programs(), &shape, int8).unwrap().cards
}

/// Every operand of the launch list has its region, and no region is loaded that no launch reads.
#[test]
fn the_launch_list_reads_every_weight() {
    for keep in [false, true] {
        let package = package(|_| keep);
        let cfg = &package.catalog.cfg;
        let card = &cards(&package, 1)[0];
        let stems = card.staging.iter().map(|matrix| matrix.stem.clone()).collect::<BTreeSet<_>>();
        assert_eq!(stems.is_empty(), keep);
        let mut read = BTreeSet::from([catalog::EMBEDDING.to_owned(), "cos_sin".to_owned()]);
        let mut add = |name: String, bytes: Option<usize>| {
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            if stems.contains(stem) {
                read.extend(["trellis", "suh", "svh"].map(|part| format!("{stem}.{part}")));
            } else {
                let found = card.arena.view(&name).unwrap_or_else(|| panic!("no region {name}")).bytes();
                if let Some(bytes) = bytes { assert_eq!(found, bytes, "{name}"); }
                read.insert(name);
            }
        };
        let mut matrices = |layer, which| {
            let [k, n] = matrix_shape(cfg, layer, which, 1);
            add(matrix(cfg, layer, which), Some(k * n * 2));
        };
        let schedule = Schedule::new(cfg, &LayerPlan::new(cfg), &[]);
        let mut others = Vec::new();
        for op in &schedule.ops {
            match op {
                Op::Program { pointers, .. } => others.extend(pointers.iter().filter_map(|&(_, buf)| match buf {
                    Buf::Weight(weight) => Some(region(cfg, weight)), _ => None })),
                &Op::Project { layer, matrix, .. } => matrices(layer, matrix),
                &Op::ProjectPair { layer, matrices: pair, .. } => for which in pair { matrices(layer, which); },
                &Op::SelectRoutes { layer } => others.push(router_bias(cfg, layer)),
                Op::Head => others.push(catalog::HEAD.into()),
                _ => {}
            }
        }
        for name in others { add(name, None); }
        assert_eq!(read, card.arena.views().keys().cloned().collect::<BTreeSet<_>>());
    }
}

/// What is read from the package fills every region exactly, and each byte of a tensor that two GPUs split goes to one.
#[test]
fn the_fills_cover_every_region_once() {
    // On two GPUs, a matrix in 16 bits can be split by its outputs only.
    for (gpus, keep) in [(1, ""), (2, "q_b_proj"), (1, "encode everything"), (2, "encode everything")] {
        let package = package(|name| name.contains(keep));
        let cfg = &package.catalog.cfg;
        for (gpu, card) in cards(&package, gpus).iter().enumerate() {
            let regions = card.arena.views().iter().map(|(name, view)| (name.clone(), view.bytes())).collect::<BTreeMap<_, _>>();
            let mut filled = card.staging.iter().flat_map(|matrix| matrix.arena_regions()).collect::<BTreeMap<_, _>>();
            for fill in fills(&package.catalog, &package.view, card, gpu, gpus).unwrap() {
                if let Fill::Slice { region, at, part, stride, rows } = &fill {
                    assert_eq!(*at, filled.get(region).copied().unwrap_or(0), "{region} has a gap");
                    assert!((rows.end * stride) as u64 <= part.byte_length, "{region} reads past {}", part.tensor_name);
                }
                for (region, bytes) in fill.bytes(cfg, &regions) { *filled.entry(region).or_default() += bytes; }
            }
            assert_eq!(filled, regions, "GPU {gpu} of {gpus}");
        }
    }
}

#[test]
fn two_gpus_take_different_halves() {
    let package = package(|name| name.contains("q_b_proj") || name.contains("q_a_proj"));
    let cfg = &package.catalog.cfg;
    let cards = cards(&package, 2);
    let slice = |gpu: usize, which: Matrix| fills(&package.catalog, &package.view, &cards[gpu], gpu, 2).unwrap().into_iter()
        .find_map(|fill| match fill { Fill::Slice { region, rows, .. } if region == matrix(cfg, 7, which) => Some(rows), _ => None }).unwrap();
    // Each its outputs of q_b, both all of q_a.
    assert_eq!((slice(0, Matrix::QB), slice(1, Matrix::QB)), (0..8192, 8192..16384));
    assert_eq!((slice(0, Matrix::QA), slice(1, Matrix::QA)), (0..2048, 0..2048));
}

#[test]
fn a_head_of_kv_b_comes_apart_as_the_programs_read_it() {
    // [nope + v, latent] = [2 + 1, 3], values 0..9.
    let head = (0..9u16).flat_map(u16::to_le_bytes).collect::<Vec<_>>();
    let mut key = vec![0; 12];
    let values = split_head(&head, 2, 3, &mut key);
    let read = |bytes: &[u8]| bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
    // Transposed: [latent, nope].
    assert_eq!((read(&key), read(&head[values..])), (vec![0, 3, 1, 4, 2, 5], vec![6, 7, 8]));
}

#[test]
fn angles_start_with_all_cosines() {
    let cfg = &GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let table = angles(cfg, 0..3).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    assert_eq!(table.len(), 3 * 64);
    assert!(table[..32].iter().all(|&x| x == 1.0) && table[32..64].iter().all(|&x| x == 0.0));
    // Pair 0 turns by one radian per position.
    assert_eq!((table[128], table[160]), (2f32.cos(), 2f32.sin()));
    assert_eq!(angles(cfg, 2..3), angles(cfg, 0..3)[2 * 256..]);
}
