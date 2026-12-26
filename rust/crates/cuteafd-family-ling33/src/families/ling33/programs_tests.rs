use super::*;
use crate::families::ling33::{layers::Table, memory::{field, row_bytes}};
use cuteafd_ffi::programs::ProgramSpec;
use cuteafd_loader_ling33::families::ling33::testing::official_config;
use serde_json::Value as Json;
use std::collections::BTreeSet;

fn cfg() -> Ling33Config { Ling33Config::from_hf(&official_config()).unwrap() }

/// The receipts of T2's export, one program per kind of operand list.
fn receipts() -> Vec<Json> {
    let file: Json = serde_json::from_str(include_str!("programs/receipts.json")).unwrap();
    file["programs"].as_array().unwrap().clone()
}

fn spec(receipt: &Json) -> ProgramSpec {
    let kinds = receipt["scalars"].as_array().unwrap().iter().map(|scalar| match scalar["type"].as_str().unwrap() {
        "int32" => b'i', "int64" => b'l', "float32" => b'f', other => panic!("scalar type {other}") }).collect();
    ProgramSpec { name: receipt["base_program"].as_str().unwrap().into(),
        pointers: receipt["pointers"].as_array().unwrap().iter().map(|pointer| pointer["name"].as_str().unwrap().into()).collect(),
        scalar_kinds: kinds, scratch: Default::default(), capacity_rows: receipt["capacity_rows"].as_u64().unwrap() as u32,
        geometry: receipt["geometry"].clone() }
}

fn kinds(scalars: &[Scalar]) -> Vec<u8> {
    scalars.iter().map(|scalar| match scalar { Scalar::I32(_) => b'i', Scalar::I64(_) => b'l', Scalar::F32(_) => b'f' }).collect()
}

const RANKS: [(MlaKvLayout, StateDtype); 3] = [(MlaKvLayout::Fp8, StateDtype::Float32), (MlaKvLayout::I8, StateDtype::Float32),
    (MlaKvLayout::Fp8, StateDtype::BFloat16)];

/// Every launch of the list against the program T2 exports under its name: operands in order, scalars by type, and the
/// numbers the engine relies on.
#[test]
fn the_list_launches_the_exported_programs_as_they_are() {
    let (cfg, receipts) = (cfg(), receipts());
    let schedule = Schedule::new(&cfg, 1, &[]);
    let table = Table { offset: 0, width: 4, stride: 4 };
    let shape = Shape { first: 0, rows: 3, spec: true, pages: table, pools: table };
    let mut seen = BTreeSet::new();
    for (kv, state) in RANKS {
        let rank = Rank { gpus: 1, gpu: 0, kv, state };
        for route in [Route::decode(64).unwrap(), Route::decode(128).unwrap(), Route::Prefill] {
            for op in &schedule.ops {
                let Op::Program { kernel, pointers, scalars: values } = op else { continue };
                let name = name(&cfg, *kernel, route, rank);
                // On an RTX the decode attention is exported once per kind of card, under one name.
                for receipt in receipts.iter().filter(|receipt| receipt["base_program"] == name.as_str()) {
                    let spec = spec(receipt);
                    let live = name.ends_with(LIVE).then_some(LIVE_ROWS_POINTER);
                    let operands = pointers.iter().map(|&(operand, _)| operand).chain(live).collect::<Vec<_>>();
                    assert_eq!(spec.pointers, operands, "{name}");
                    assert_eq!(spec.scalar_kinds, kinds(&scalars(values, &shape, route, 64, 1).unwrap()), "{name}");
                    assert!(spec.capacity_rows as usize >= route.capacity(), "{name}");
                    attested::check(kind(*kernel).unwrap_or_else(|| panic!("{name} is no program of Ling-3.3's own")), &spec).unwrap();
                    seen.insert(receipt["name"].as_str().unwrap().to_owned());
                }
            }
            let commit = commit_name(route, rank);
            for receipt in receipts.iter().filter(|receipt| receipt["base_program"] == commit.as_str()) {
                let spec = spec(receipt);
                assert_eq!(spec.pointers, COMMIT_POINTERS, "{commit}");
                assert_eq!(spec.scalar_kinds, b"iiii", "{commit}");
                attested::check(Kind::KdaCommit, &spec).unwrap();
                assert_eq!(attested::number(&spec, "replay_rows").unwrap(), route.capacity());
                seen.insert(commit.clone());
            }
        }
    }
    // The export has four programs that no launch names: decode programs that count no rows on the card, values without the
    // gate, and the norm that adds two halves itself.
    let unused = receipts.iter().map(|receipt| receipt["name"].as_str().unwrap()).filter(|name| !seen.contains(*name)).collect::<Vec<_>>();
    assert_eq!(unused, ["ling33_index_producer_c_m64", "ling33_kda_core_m64", "ling33_mla_uv_bf16_h64_prefill",
        "ling33_add_rmsnorm_h4096_head_split_live"]);
}

/// The sizes the engine gives its row planes are those of the operands.
#[test]
fn row_planes_have_the_width_of_their_operands() {
    let (cfg, receipts) = (cfg(), receipts());
    let schedule = Schedule::new(&cfg, 1, &[]);
    let rank = Rank { gpus: 1, gpu: 0, kv: MlaKvLayout::Fp8, state: StateDtype::Float32 };
    let element = |dtype: &str| match dtype { "bfloat16" => 2, "float32" | "int32" => 4, "int64" => 8, "uint8" | "float8_e4m3fn" => 1, other => panic!("{other}") };
    let mut checked = 0;
    for op in &schedule.ops {
        let Op::Program { kernel, pointers, .. } = op else { continue };
        let name = name(&cfg, *kernel, Route::Prefill, rank);
        let Some(receipt) = receipts.iter().find(|receipt| receipt["base_program"] == name.as_str()) else { continue };
        for (&(_, buf), pointer) in pointers.iter().zip(receipt["pointers"].as_array().unwrap()) {
            let Some(bytes) = row_bytes(&cfg, buf, 1) else { continue };
            let shape = pointer["shape"].as_str().unwrap();
            let columns = shape.trim_start_matches("[rows").trim_end_matches(']').split(',').filter(|part| !part.is_empty())
                .map(|part| part.parse::<usize>().unwrap()).product::<usize>();
            assert!(shape.starts_with("[rows"), "{name}: {shape} of {:?}", field(buf));
            assert_eq!(bytes, columns * element(pointer["dtype"].as_str().unwrap()), "{name} {}", pointer["name"]);
            checked += 1;
        }
    }
    assert!(checked > 60, "{checked}");
}

#[test]
fn the_row_count_of_a_step_chooses_no_program() {
    assert_eq!(Route::decode(1).unwrap(), Route::decode(64).unwrap());
    assert_eq!(Route::decode(65).unwrap(), Route::decode(128).unwrap());
    assert!(Route::decode(0).is_err() && Route::decode(129).is_err());
    let table = Table { offset: 0, width: 64, stride: 64 };
    let plan = |rows| format!("{:?}", scalars(&[Value::PlanRows], &Shape { first: 0, rows, spec: false, pages: table, pools: table },
        Route::decode(64).unwrap(), 64, 0).unwrap());
    assert_eq!(plan(1), plan(64));
}

#[test]
fn scalars_follow_the_shape() {
    let shape = Shape { first: 0, rows: 7, spec: true, pages: Table { offset: 0, width: 3, stride: 5 }, pools: Table { offset: 0, width: 2, stride: 0 } };
    let of = |values: &[Value], route| format!("{:?}", scalars(values, &shape, route, 64, 21).unwrap());
    let decode = Route::decode(64).unwrap();
    assert_eq!(of(&[Value::Rows, Value::Spec], decode), "[I32(7), I32(1)]");
    assert_eq!(of(&[Value::Rows, Value::PoolWidth, Value::PoolStride], Route::Prefill), "[I32(7), I32(2), I32(0)]");
    assert_eq!(of(&[Value::Rows, Value::PageStride], decode), "[I32(7), I32(5)]");
    assert_eq!(of(&[Value::Rows, Value::PlanRows], decode), "[I32(7), I32(64)]");
    assert_eq!(of(&[Value::Rows, Value::PlanRows], Route::Prefill), "[I32(7)]");
    assert_eq!(of(&[Value::Rows, Value::RopeScale], decode), "[I32(7), F32(1.0)]");
    assert_eq!(of(&[Value::Rows, Value::QuantizeBlocks], decode), "[I32(7), I32(21)]");
}

#[test]
fn names_follow_the_records_the_state_and_the_number_of_gpus() {
    let cfg = cfg();
    let one = Rank { gpus: 1, gpu: 0, kv: MlaKvLayout::I4RopeI8, state: StateDtype::BFloat16 };
    let two = Rank { gpus: 2, gpu: 1, ..one };
    let (decode, wide) = (Route::decode(64).unwrap(), Route::decode(128).unwrap());
    assert_eq!(name(&cfg, Kernel::Attention, decode, one), "ling33_sparse_mla_decode_h64_i4_i8_m64_live");
    assert_eq!(name(&cfg, Kernel::Attention, Route::Prefill, two), "ling33_sparse_mla_prefill_h64_i4_i8_m4096");
    assert_eq!(name(&cfg, Kernel::RankPack, wide, one), "ling33_mla_rank_norm_pack_i4_i8_live");
    assert_eq!(name(&cfg, Kernel::Kda, wide, one), "ling33_kda_core_m128_bf16_live");
    assert_eq!(name(&cfg, Kernel::Kda, Route::Prefill, two), "ling332_kda_core_m4096_bf16");
    assert_eq!((commit_name(decode, one), commit_name(wide, two)), ("ling33_kda_commit_c_m64_bf16".into(), "ling332_kda_commit_c_m128_bf16".into()));
    assert_eq!(name(&cfg, Kernel::SwigluDense, decode, two), "ling32_swiglu_split_i5120_live");
    assert_eq!(name(&cfg, Kernel::SwigluClamped, Route::Prefill, one), "ling3_post_silu_split_w1280_c10");
    assert_eq!(name(&cfg, Kernel::RouterScores, decode, one), "ling3_bf16_projection_k4096_n512_f32_comp_live");
    assert_eq!(name(&cfg, Kernel::ExpertInput, decode, one), "ling3_expert_input_quant");
    // BMS records: their writer and their reader count no rows on the card.
    let bms = Rank { kv: MlaKvLayout::I4m, ..one };
    assert_eq!(name(&cfg, Kernel::Attention, decode, bms), "ling33_sparse_mla_decode_h64_i4m_m64");
    assert_eq!(name(&cfg, Kernel::IndexTopk, decode, bms), "ling33_index_topk_decode_m64_live");
}

/// On two GPUs each binds the MLA programs, since each owns some of the layers; a deployment's list has every name once.
#[test]
fn a_deployment_names_each_program_once() {
    let cfg = cfg();
    for gpus in [1, 2] {
        let schedule = Schedule::new(&cfg, gpus, &[]);
        let rank = Rank { gpus, gpu: gpus - 1, kv: MlaKvLayout::Fp8, state: StateDtype::Float32 };
        let all = names(&cfg, &schedule, 64, rank).unwrap();
        assert_eq!(all.len(), 2 * 14 - 1 + 1, "{all:?}");
        assert!(all.contains("ling33_index_expand") && all.contains("ling33_index_expand_live"));
    }
}

/// Writes the lists other tickets copy from: `LING33_LISTS=<dir> cargo test -p cuteafd-family-ling33 lists -- --ignored`.
#[test]
#[ignore = "dev-tier: writes step-programs.md and step-buffers.md for the loader's plan"]
fn lists_for_the_plan() {
    use std::fmt::Write as _;
    let dir = std::path::PathBuf::from(std::env::var("LING33_LISTS").expect("LING33_LISTS names a folder"));
    let cfg = cfg();
    let mut programs = String::from("# Programs Ling-3.3-flash's engine binds (family-ling33 `programs::names`)\n");
    for gpus in [1, 2] {
        let schedule = Schedule::new(&cfg, gpus, &[]);
        for decode_rows in [64, 128] {
            let rank = Rank { gpus, gpu: 0, kv: MlaKvLayout::Fp8, state: StateDtype::Float32 };
            writeln!(programs, "\n## {gpus} GPU(s), up to {decode_rows} decode rows, fp8 records, FP32 KDA state\n").unwrap();
            for name in names(&cfg, &schedule, decode_rows, rank).unwrap() { writeln!(programs, "- `{name}`").unwrap(); }
        }
    }
    std::fs::write(dir.join("step-programs.md"), programs).unwrap();
    let mut buffers = String::from("# Row planes and tables of a Ling-3.3-flash step (family-ling33 `memory::{field, row_bytes}`)\n\n\
        `wave`: one per decode step and per prefill unit in flight. `step`: one per GPU.\n\n| name | arena | bytes per row, 1 GPU | 2 GPUs |\n|---|---|---|---|\n");
    let mut seen = BTreeSet::new();
    for op in &Schedule::new(&cfg, 2, &[]).ops {
        let mut list = Vec::new();
        match op {
            Op::Program { pointers, .. } => list.extend(pointers.iter().map(|&(_, buf)| buf)),
            Op::Project { input, output, .. } | Op::ProjectHalf { input, output, .. } => list.extend([*input, *output]),
            Op::ProjectStack { input, outputs, .. } => { list.push(*input); list.extend(outputs) }
            Op::Join { output, .. } => list.push(*output),
            _ => {}
        }
        for buf in list {
            let third = crate::families::ling33::memory::kda_input(buf);
            let Some(name) = field(buf).or(third.map(|_| crate::families::ling33::memory::KDA_INPUTS)) else { continue };
            if !seen.insert(name) { continue; }
            let buf = if third.is_some() { Buf::KdaQ } else { buf };
            let bytes = |gpus| row_bytes(&cfg, buf, gpus).map_or("table".to_owned(), |bytes| (bytes * if third.is_some() { 3 } else { 1 }).to_string());
            let uploaded = matches!(buf, Buf::Positions3d | Buf::SeqPositions | Buf::KvSlots | Buf::PoolSlots | Buf::KdaSlots | Buf::SeqFirst
                | Buf::PageTable | Buf::PoolTable | Buf::PoolLengths);
            let arena = if uploaded { "wave, uploaded" } else if buf.outlives_part() { "wave" } else { "step" };
            writeln!(buffers, "| `{name}` | {arena} | {} | {} |", bytes(1), bytes(2)).unwrap();
        }
    }
    std::fs::write(dir.join("step-buffers.md"), buffers).unwrap();
}

/// A row's attention is split by the plan of the 64-row capacity whatever the step's rows and the program's capacity, so
/// that a row has the same result at every width.
#[test]
fn the_attention_split_depends_neither_on_the_rows_nor_on_the_capacity() {
    let (cfg, receipts) = (cfg(), receipts());
    let table = Table { offset: 0, width: 4, stride: 4 };
    let values = [Value::Rows, Value::PlanRows];
    for rows in 1..=128 {
        let shape = Shape { first: 0, rows, spec: false, pages: table, pools: table };
        let route = Route::decode(rows).unwrap();
        assert_eq!(scalars(&values, &shape, route, 64, 1).unwrap()[1], Scalar::I32(64), "{rows} rows");
    }
    let plan = |receipt: &Json| (receipt["geometry"]["attention_plan_capacity_rows"].clone(), receipt["geometry"]["decode_buckets"].clone());
    for kv in [MlaKvLayout::Fp8, MlaKvLayout::I8] {
        let rank = Rank { gpus: 1, gpu: 0, kv, state: StateDtype::Float32 };
        let of = |capacity: usize| name(&cfg, Kernel::Attention, Route::decode(capacity).unwrap(), rank);
        let (narrow, wide) = (of(64), of(128));
        for card in receipts.iter().filter(|receipt| receipt["base_program"] == narrow.as_str()) {
            assert_eq!(plan(card).0, 64, "{narrow}");
            let twin = receipts.iter().find(|receipt| receipt["base_program"] == wide.as_str() && receipt["card_sm_count"] == card["card_sm_count"]);
            if let Some(twin) = twin {
                assert_eq!(plan(card), plan(twin), "{narrow} and {wide} on {} SMs", card["card_sm_count"]);
            }
        }
    }
}
