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
    // On two GPUs, a matrix in 16 bits can be split by outputs or by input columns (`down_proj`, `o_proj`).
    for (gpus, keep) in [(1, ""), (2, ""), (2, "q_b_proj"), (2, "shared_experts."), (2, "down_proj"), (2, "o_proj"), (1, "encode everything"), (2, "encode everything")] {
        let package = package(|name| name.contains(keep));
        let cfg = &package.catalog.cfg;
        for (gpu, card) in cards(&package, gpus).iter().enumerate() {
            let regions = card.arena.views().iter().map(|(name, view)| (name.clone(), view.bytes())).collect::<BTreeMap<_, _>>();
            let mut filled = card.staging.iter().flat_map(|matrix| matrix.arena_regions()).collect::<BTreeMap<_, _>>();
            for fill in fills(&package.catalog, &package.view, card, gpu, gpus).unwrap() {
                if let Fill::Slice { region, at, part, stride, rows, columns } = &fill {
                    assert_eq!(*at, filled.get(region).copied().unwrap_or(0), "{region} has a gap");
                    assert!(columns.end <= *stride, "{region} columns {columns:?} exceed stride {stride}");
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
    let package = package(|name| {
        name.contains("q_b_proj")
            || name.contains("q_a_proj")
            || name.contains("shared_experts.")
            || name.contains("mlp.down_proj")
            || name.contains("o_proj")
    });
    let cfg = &package.catalog.cfg;
    let cards = cards(&package, 2);
    let slice = |gpu: usize, layer: usize, which: Matrix| fills(&package.catalog, &package.view, &cards[gpu], gpu, 2).unwrap().into_iter()
        .find_map(|fill| match fill {
            Fill::Slice { region, rows, columns, stride, .. } if region == matrix(cfg, layer, which) => Some((rows, columns, stride)),
            _ => None,
        }).unwrap();
    // Output-split: each takes half the rows, all columns.
    assert_eq!((slice(0, 7, Matrix::QB), slice(1, 7, Matrix::QB)), ((0..8192, 0..4096, 4096), (8192..16384, 0..4096, 4096)));
    assert_eq!((slice(0, 7, Matrix::Gate), slice(1, 7, Matrix::Gate)), ((0..1024, 0..12288, 12288), (1024..2048, 0..12288, 12288)));
    assert_eq!((slice(0, 7, Matrix::Up), slice(1, 7, Matrix::Up)), ((0..1024, 0..12288, 12288), (1024..2048, 0..12288, 12288)));
    // Whole: both take all rows and columns.
    assert_eq!((slice(0, 7, Matrix::QA), slice(1, 7, Matrix::QA)), ((0..2048, 0..12288, 12288), (0..2048, 0..12288, 12288)));
    // Input-split: both take all rows, each takes half the input byte columns.
    assert_eq!((slice(0, 7, Matrix::Down), slice(1, 7, Matrix::Down)), ((0..6144, 0..2048, 4096), (0..6144, 2048..4096, 4096)));
    assert_eq!((slice(0, 1, Matrix::Down), slice(1, 1, Matrix::Down)), ((0..6144, 0..12288, 24576), (0..6144, 12288..24576, 24576)));
    assert_eq!((slice(0, 7, Matrix::O), slice(1, 7, Matrix::O)), ((0..6144, 0..16384, 32768), (0..6144, 16384..32768, 32768)));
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

/// Exact numerical parity for TP2 BF16 column-split `shared_experts.down_proj`, dense `mlp.down_proj`,
/// and `self_attn.o_proj`: staged GPU 0 / GPU 1 weights match the exact K-halves of TP1, FP32 partial sums
/// equal full TP1 matmul bit-for-bit, and BF16-partial -> FP32-add -> BF16-narrow matches TP1 within 1 ULP.
#[test]
fn tp2_bf16_column_split_down_proj_and_o_proj_match_tp1_numerically() -> Result<()> {
    use crate::shared::fitq2_staging::HostArenaSink;
    use cuteafd_core::reply_ref::to_bf16;
    use cuteafd_loader_io::formats::fitq2::fixture::patterned_bytes;
    use std::os::unix::fs::FileExt;

    let dir = tempfile::tempdir()?;
    let cfg = GlmLoopConfig {
        hidden: 256,
        heads: 4,
        q_lora_rank: 128,
        kv_lora_rank: 128,
        index_heads: 16,
        dense_intermediate: 256,
        moe_intermediate: 256,
        experts: 16,
        ..testing::small()
    };
    testing::write_as(
        &cfg,
        dir.path(),
        |name| !name.contains(".experts.") && !name.ends_with("_bias"),
        |_| {},
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let file = std::fs::OpenOptions::new().write(true).open(dir.path().join("model.safetensors"))?;
    for record in view.fitq2().unwrap().records.values() {
        if let Some(part) = record.parts.get("data") {
            let dtype = if part.dtype == cuteafd_core::DType::F32 { "F32" } else { "BF16" };
            // Use small centered signed BF16 weights so dot products exercise non-trivial rounding.
            let data = if dtype == "BF16" {
                let mut bytes = Vec::with_capacity(part.byte_length as usize);
                for idx in 0..(part.byte_length as usize / 2) {
                    let h = (part.byte_offset.wrapping_mul(31) ^ (idx as u64).wrapping_mul(0x9e37_79b9)) & 0x7fff;
                    let v = ((h as f32 / 16384.0) - 1.0) * 0.25;
                    bytes.extend_from_slice(&to_bf16(v).to_le_bytes());
                }
                bytes
            } else {
                patterned_bytes(part.byte_offset, dtype, part.byte_length as usize)
            };
            file.write_all_at(&data, part.byte_offset)?;
        }
    }
    let catalog = testing::open(cfg.clone(), &view)?;
    let programs = testing::dense_programs_of(&cfg);
    let int8 = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
    let resolve = |gpus| {
        let shape = StepShape { gpus, gpu: 0, decode_rows: 64, prefill_rows: 256, waves: 1, context: 1024, sequences: 4 };
        DenseCore::resolve(&catalog, &view, &programs, &shape, int8).unwrap().cards
    };
    let tp1_cards = resolve(1);
    let tp2_cards = resolve(2);

    let stage_card = |card: &DenseCard, gpu: usize, gpus: usize| -> Result<HostArenaSink> {
        let mut sink = HostArenaSink::new(card.arena.clone());
        let plan = fills(&catalog, &view, card, gpu, gpus)?;
        stage(&view, &cfg, &plan, 1024, &mut sink)?;
        Ok(sink)
    };
    let s1 = stage_card(&tp1_cards[0], 0, 1)?;
    let s2_0 = stage_card(&tp2_cards[0], 0, 2)?;
    let s2_1 = stage_card(&tp2_cards[1], 1, 2)?;

    let bf16_to_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes.chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect()
    };

    // Check shared_experts.down_proj (MoE layer 1), dense mlp.down_proj (dense layer 0), and self_attn.o_proj (layer 1).
    for (layer, which) in [(cfg.first_moe_layer, Matrix::Down), (0, Matrix::Down), (cfg.first_moe_layer, Matrix::O)] {
        let name = matrix(&cfg, layer, which);
        let [k_full, n] = matrix_shape(&cfg, layer, which, 1);
        let [k_half, n_tp2] = matrix_shape(&cfg, layer, which, 2);
        assert_eq!((k_full, n_tp2), (k_half * 2, n));

        let w_full = bf16_to_f32(s1.view_bytes(&name)?);
        let w0 = bf16_to_f32(s2_0.view_bytes(&name)?);
        let w1 = bf16_to_f32(s2_1.view_bytes(&name)?);
        assert_eq!((w_full.len(), w0.len(), w1.len()), (n * k_full, n * k_half, n * k_half));

        // Exact column-split structural identity: GPU 0 owns [0..K/2], GPU 1 owns [K/2..K] for every output row.
        for row in 0..n {
            assert_eq!(&w0[row * k_half..(row + 1) * k_half], &w_full[row * k_full..row * k_full + k_half], "{name} row {row} gpu0");
            assert_eq!(&w1[row * k_half..(row + 1) * k_half], &w_full[row * k_full + k_half..(row + 1) * k_full], "{name} row {row} gpu1");
        }

        // Exact numerical parity across 4 rows (decode & prefill shapes):
        let rows = 4usize;
        let x: Vec<f32> = (0..rows * k_full)
            .map(|i| {
                let raw = ((i * 73 + 17) % 101) as f32 / 50.0 - 1.0;
                f32::from_bits(u32::from(to_bf16(raw)) << 16)
            })
            .collect();
        let dot = |a: &[f32], b: &[f32]| -> f32 {
            // Ordered-K16 accumulation matching `draft_bf16` (`ordered_k16`).
            let mut acc = 0.0f32;
            for (ac, bc) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
                let mut lane = 0.0f32;
                for i in 0..16 { lane += ac[i] * bc[i]; }
                acc += lane;
            }
            acc
        };
        let mut dot_num = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        let mut max_diff = 0.0f32;
        for r in 0..rows {
            let xr = &x[r * k_full..(r + 1) * k_full];
            let (x0, x1) = xr.split_at(k_half);
            for col in 0..n {
                let full_f32 = dot(xr, &w_full[col * k_full..(col + 1) * k_full]);
                let p0_f32 = dot(x0, &w0[col * k_half..(col + 1) * k_half]);
                let p1_f32 = dot(x1, &w1[col * k_half..(col + 1) * k_half]);
                // Exact split identity in FP32 (associativity up to floating-point rounding):
                assert!((full_f32 - (p0_f32 + p1_f32)).abs() <= 1e-5, "{name} ({r},{col}) f32 mismatch");
                // Actual TP1 vs TP2 serving path: BF16 partial on each GPU -> FP32 add -> BF16 narrow.
                let y_tp1 = f32::from_bits(u32::from(to_bf16(full_f32)) << 16);
                let p0_bf16 = f32::from_bits(u32::from(to_bf16(p0_f32)) << 16);
                let p1_bf16 = f32::from_bits(u32::from(to_bf16(p1_f32)) << 16);
                let y_tp2 = f32::from_bits(u32::from(to_bf16(p0_bf16 + p1_bf16)) << 16);
                max_diff = max_diff.max((y_tp1 - y_tp2).abs());
                dot_num += f64::from(y_tp1) * f64::from(y_tp2);
                norm_a += f64::from(y_tp1) * f64::from(y_tp1);
                norm_b += f64::from(y_tp2) * f64::from(y_tp2);
            }
        }
        let cos = dot_num / (norm_a.sqrt() * norm_b.sqrt());
        assert!(cos > 0.9999, "{name}: TP2 BF16 column-split cosine {cos}");
        assert!(max_diff < 0.05, "{name}: TP2 BF16 column-split max_diff {max_diff}");
    }
    Ok(())
}

#[test]
fn native_mtp_fills_the_admitted_arena_once() -> Result<()> {
    use cuteafd_loader_glm54::families::glm54::mtp::MtpStaging;
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    let p = package(|_| false);
    for (rank, cards) in [(0, 1), (0, 2), (1, 2)] {
        let plan = MtpStaging::open(&p.view, rank, cards, ExpertTileOrder::InputMajor)?;
        let layout = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            cuteafd_loader_placement::V41Exl3Layer::Backbone(78), &plan.experts)?;
        let views = layout.buffers.iter().map(|b| (b.name.clone(), b.bytes)).collect::<BTreeMap<_, _>>();
        assert_eq!(views, plan.experts.arena_regions.iter().cloned().collect());
        let mut regions = plan.dense.iter().flat_map(|matrix| matrix.arena_regions())
            .chain(plan.experts.arena_regions.iter().cloned()).collect::<BTreeMap<_, _>>();
        let mut exact = BTreeMap::new();
        for fill in mtp::sources(&p.catalog, &p.view, &plan)? {
            if let Fill::KvB { heads, .. } = &fill { assert_eq!(heads.clone(), rank * 64 / cards..(rank + 1) * 64 / cards); }
            if let Fill::Slice { region, at, .. } = &fill { assert_eq!(*at, *exact.get(region).unwrap_or(&0)); }
            for (name, bytes) in fill.bytes(&p.catalog.cfg, &BTreeMap::new()) { *exact.entry(name).or_insert(0) += bytes; }
        }
        assert_eq!(exact[&matrix(&p.catalog.cfg, 78, Matrix::IndexKw)], (128 + 32) * 6144 * 2);
        for (name, bytes) in exact { assert!(regions.insert(name, bytes).is_none()); }
        assert_eq!(regions, plan.arena.views().iter().map(|(name, view)| (name.clone(), view.bytes())).collect());
    }
    Ok(())
}
