use super::*;
use serde_json::json;

const ALL_KV_LAYOUTS: [MlaKvLayout; 8] = [
    MlaKvLayout::Bf16,
    MlaKvLayout::Fp8,
    MlaKvLayout::I8,
    MlaKvLayout::I8RopeI8,
    MlaKvLayout::I4,
    MlaKvLayout::I4RopeI8,
    MlaKvLayout::I4m,
    MlaKvLayout::I4mRopeI8,
];

fn make_buf(idx: usize, bytes: usize) -> Buffer {
    Buffer {
        ptr: ((idx + 1) * 0x10_0000_0000) as *mut c_void,
        bytes,
        device_id: 0,
        flags: 0,
    }
}

fn spec_from_entry(entry: &serde_json::Value) -> ProgramSpec {
    let pointers = entry["pointers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap().to_owned())
        .collect();
    let scalar_kinds = entry["scalars"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| match s["type"].as_str().unwrap() {
            "int32" => b'i',
            "int64" => b'l',
            "float32" => b'f',
            other => panic!("unexpected scalar type {other}"),
        })
        .collect();
    let scratch = entry["scratch_bytes_at_capacity"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_u64().unwrap()))
        .collect();
    ProgramSpec {
        name: entry["name"].as_str().unwrap().to_owned(),
        pointers,
        scalar_kinds,
        scratch,
        capacity_rows: entry["capacity_rows"].as_u64().unwrap() as u32,
        geometry: entry["geometry"].clone(),
    }
}

fn rank_norm_pack_fixture(layout: MlaKvLayout, live_rows: bool) -> (ProgramSpec, serde_json::Value) {
    let cap = if live_rows {
        if layout.is_bms() { 64 } else { 128 }
    } else {
        4096
    };
    let rl = RankNormPackLayout {
        kv_layout: layout,
        qkv_a_stride: QKV_A_STRIDE,
        capacity: cap,
        live_rows,
    };
    let mut geom = json!({
        "family": "ling3",
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_rope_dim": 64,
        "qkv_a_stride": QKV_A_STRIDE,
        "norm_eps": NORM_EPS,
        "mla_norm_round": "f32",
        "mrope_layout": "video_rope",
        "mrope_section": [8, 12, 12],
        "rope_pairing": "interleaved",
        "rope_phase_round": "bf16",
        "rope_mscale": "runtime_float32",
        "kv_cache": kv_cache_manifest_str(layout),
        "kv_cache_tag": layout.program_tag(),
        "record_bytes": kv_record_bytes(layout),
        "page_rows": 64,
        "page_stride_bytes": kv_page_stride_bytes(layout),
    });
    if layout.is_bms() {
        geom["kv_format"] = json!(kv_cache_manifest_str(layout));
        geom["bms_version"] = json!(BMS_PAGE_VERSION);
        geom["kv_bms_page_version"] = json!(BMS_PAGE_VERSION);
        geom["header_bytes"] = json!(BMS_HEADER_BYTES);
        geom["staging_channels"] = json!(BMS_STAGING_CHANNELS);
        geom["staging_row_bytes"] = json!(BMS_STAGING_CHANNELS * 2);
        geom["rope_fmt"] = json!(kv_rope_fmt(layout));
        geom["mode"] = json!("rank_norm_pack");
    }
    if live_rows {
        geom["live_rows"] = json!(true);
    }
    let ptrs: Vec<_> = rl
        .expected_pointers()
        .into_iter()
        .zip(rl.pointer_contract())
        .map(|(n, (dt, sh, ro))| json!({"name": n, "dtype": dt, "shape": sh, "role": ro}))
        .collect();
    let scalars = if layout.is_bms() {
        json!([
            {"name": "rows", "type": "int32"},
            {"name": "staging_slot_stride", "type": "int64"},
            {"name": "launch_rows_stride", "type": "int64"},
            {"name": "rope_mscale", "type": "float32"},
        ])
    } else {
        json!([
            {"name": "rows", "type": "int32"},
            {"name": "rope_mscale", "type": "float32"},
        ])
    };
    let entry = json!({
        "name": LingMlaRankNormPack::program_name(layout, live_rows),
        "op": "mla_rank_norm_pack",
        "capacity_rows": cap,
        "pointers": ptrs,
        "scalars": scalars,
        "scratch_bytes_at_capacity": {},
        "geometry": geom,
    });
    (spec_from_entry(&entry), entry)
}

fn dense_mla_fixture(
    heads: usize,
    kv_layout: MlaKvLayout,
    mode: LingMlaMode,
    capacity: usize,
    max_context: usize,
    live_rows: bool,
) -> (ProgramSpec, serde_json::Value) {
    let num_splits = match mode {
        LingMlaMode::Decode => 16,
        LingMlaMode::Extend => 1,
    };
    let scratch = DenseMlaLayout::expected_scratch_bytes(heads, capacity, num_splits);
    let dl = DenseMlaLayout {
        heads,
        kv_layout,
        mode,
        capacity,
        max_context,
        num_splits,
        scratch,
        live_rows,
    };
    let mut geom = json!({
        "family": "ling3",
        "name": "ling3_mla",
        "hidden": 4096,
        "heads": heads,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_dim": 128,
        "qk_rope_dim": 64,
        "v_head_dim": 128,
        "qkv_a_stride": QKV_A_STRIDE,
        "norm_eps": NORM_EPS,
        "page_rows": 64,
        "kv_cache": kv_cache_manifest_str(kv_layout),
        "kv_cache_tag": kv_layout.program_tag(),
        "mrope_section": [8, 12, 12],
        "record_bytes": kv_record_bytes(kv_layout),
        "page_stride_bytes": kv_page_stride_bytes(kv_layout),
        "softmax_scale": (QK_HEAD_DIM as f64).powf(-0.5),
        "mla_softmax_scale": "qk_head_dim",
        "mode": mode.as_str(),
        "max_rows": capacity,
        "max_context": max_context,
        "num_splits": num_splits,
        "chunks_per_split": 1024,
        "scratch_bytes": scratch,
    });
    if kv_layout.is_bms() {
        geom["kv_format"] = json!(kv_cache_manifest_str(kv_layout));
        geom["bms_version"] = json!(BMS_PAGE_VERSION);
        geom["kv_bms_page_version"] = json!(BMS_PAGE_VERSION);
        geom["header_bytes"] = json!(BMS_HEADER_BYTES);
        geom["rope_fmt"] = json!(kv_rope_fmt(kv_layout));
    }
    if live_rows {
        geom["live_rows"] = json!(true);
    }
    let ptrs: Vec<_> = dl
        .expected_pointers()
        .into_iter()
        .zip(dl.pointer_contract())
        .map(|(n, (dt, sh, ro))| json!({"name": n, "dtype": dt, "shape": sh, "role": ro}))
        .collect();
    let name = format!(
        "ling3_dense_mla_{}_h{heads}_{}_m{capacity}{}",
        mode.as_str(),
        kv_layout.program_tag(),
        if live_rows { "_live" } else { "" }
    );
    let op = match mode {
        LingMlaMode::Decode => "dense_mla_decode",
        LingMlaMode::Extend => "dense_mla_extend",
    };
    let entry = json!({
        "name": name,
        "op": op,
        "capacity_rows": capacity,
        "pointers": ptrs,
        "scalars": [
            {"name": "rows", "type": "int32"},
            {"name": "batch", "type": "int32"},
            {"name": "page_table_width", "type": "int64"},
            {"name": "active_splits", "type": "int32"},
        ],
        "scratch_bytes_at_capacity": {"scratch": scratch},
        "geometry": geom,
    });
    (spec_from_entry(&entry), entry)
}

fn bms_latent_fixture(live_rows: bool) -> (ProgramSpec, serde_json::Value) {
    let cap = if live_rows { 64 } else { 4096 };
    let bl = BmsLatentLayout {
        qkv_a_stride: QKV_A_STRIDE,
        capacity: cap,
        live_rows,
    };
    let ptrs: Vec<_> = bl
        .expected_pointers()
        .into_iter()
        .zip(bl.pointer_contract())
        .map(|(n, (dt, sh, ro))| json!({"name": n, "dtype": dt, "shape": sh, "role": ro}))
        .collect();
    let mut geom = json!({
        "family": "ling3",
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_rope_dim": 64,
        "qkv_a_stride": QKV_A_STRIDE,
        "norm_eps": NORM_EPS,
        "mla_norm_round": "f32",
        "mrope_layout": "video_rope",
        "mrope_section": [8, 12, 12],
        "rope_pairing": "interleaved",
        "rope_phase_round": "bf16",
        "rope_mscale": "runtime_float32",
        "bms_version": BMS_PAGE_VERSION,
        "kv_bms_page_version": BMS_PAGE_VERSION,
        "page_rows": 64,
        "mode": "latent_prepass",
    });
    if live_rows {
        geom["live_rows"] = json!(true);
    }
    let entry = json!({
        "name": LingMlaBmsLatent::program_name(live_rows),
        "op": "mla_bms_latent",
        "capacity_rows": cap,
        "pointers": ptrs,
        "scalars": [
            {"name": "rows", "type": "int32"},
            {"name": "rope_mscale", "type": "float32"},
        ],
        "scratch_bytes_at_capacity": {},
        "geometry": geom,
    });
    (spec_from_entry(&entry), entry)
}

fn q_absorb_fixture(heads: usize, mode: LingBatchedMode, live_rows: bool) -> (ProgramSpec, serde_json::Value) {
    let cap = match mode {
        LingBatchedMode::Decode => 128,
        LingBatchedMode::Prefill => 4096,
    };
    let ql = QAbsorbFp8Layout {
        heads,
        mode,
        capacity: cap,
        live_rows,
    };
    let mut geom = json!({
        "family": "ling3",
        "heads": heads,
        "qk_nope_dim": 128,
        "qk_rope_dim": 64,
        "kv_lora_rank": 512,
        "mode": mode.as_str(),
        "compute_warps": mode.compute_warps(),
        "weight_dtype": "fp8",
        "batched_scale_k": 64,
        "mrope_layout": "video_rope",
        "mrope_section": [8, 12, 12],
        "rope_pairing": "interleaved",
        "rope_phase_round": "bf16",
        "rope_mscale": "runtime_float32",
    });
    if live_rows {
        geom["live_rows"] = json!(true);
    }
    let ptrs: Vec<_> = ql
        .expected_pointers()
        .into_iter()
        .zip(ql.pointer_contract())
        .map(|(n, (dt, sh, ro))| json!({"name": n, "dtype": dt, "shape": sh, "role": ro}))
        .collect();
    let entry = json!({
        "name": LingMlaQAbsorbFp8::program_name(heads, mode, live_rows).unwrap(),
        "op": "mla_q_absorb_fp8",
        "capacity_rows": cap,
        "pointers": ptrs,
        "scalars": [
            {"name": "rows", "type": "int32"},
            {"name": "rope_mscale", "type": "float32"},
        ],
        "scratch_bytes_at_capacity": {},
        "geometry": geom,
    });
    (spec_from_entry(&entry), entry)
}

fn uv_fixture(
    heads: usize,
    mode: LingBatchedMode,
    fused_gate: bool,
    live_rows: bool,
) -> (ProgramSpec, serde_json::Value) {
    let cap = match mode {
        LingBatchedMode::Decode => 128,
        LingBatchedMode::Prefill => 4096,
    };
    let ul = UvFp8Layout {
        heads,
        mode,
        capacity: cap,
        fused_gate,
        live_rows,
    };
    let mut geom = json!({
        "family": "ling3",
        "heads": heads,
        "kv_lora_rank": 512,
        "v_head_dim": 128,
        "mode": mode.as_str(),
        "compute_warps": mode.compute_warps(),
        "weight_dtype": "fp8",
        "batched_scale_k": 64,
    });
    if fused_gate {
        geom["mla_gate_input"] = json!("normed");
        geom["mla_gate_round"] = json!("bf16");
        geom["gate_granularity"] = json!("head_wise");
    }
    if live_rows {
        geom["live_rows"] = json!(true);
    }
    let ptrs: Vec<_> = ul
        .expected_pointers()
        .into_iter()
        .zip(ul.pointer_contract())
        .map(|(n, (dt, sh, ro))| json!({"name": n, "dtype": dt, "shape": sh, "role": ro}))
        .collect();
    let name = if fused_gate {
        LingMlaGateUvFp8::program_name(heads, mode, live_rows).unwrap()
    } else {
        LingMlaUvFp8::program_name(heads, mode, live_rows).unwrap()
    };
    let entry = json!({
        "name": name,
        "op": if fused_gate { "mla_gate_uv_fp8" } else { "mla_uv_fp8" },
        "capacity_rows": cap,
        "pointers": ptrs,
        "scalars": [{"name": "rows", "type": "int32"}],
        "scratch_bytes_at_capacity": {},
        "geometry": geom,
    });
    (spec_from_entry(&entry), entry)
}

#[test]
fn kv_modes_record_sizes_bms_cap_and_i4mr_refusal() {
    let expected = [
        ("bf16", MlaKvLayout::Bf16, 1152usize, 73728usize, false),
        ("fp8", MlaKvLayout::Fp8, 656, 41984, false),
        ("i8", MlaKvLayout::I8, 672, 43008, false),
        ("i8:bf16", MlaKvLayout::I8, 672, 43008, false),
        ("i8:i8", MlaKvLayout::I8RopeI8, 608, 38912, false),
        ("i4", MlaKvLayout::I4, 416, 26624, false),
        ("i4:bf16", MlaKvLayout::I4, 416, 26624, false),
        ("i4:i8", MlaKvLayout::I4RopeI8, 352, 22528, false),
        ("i4m", MlaKvLayout::I4m, 416, 27712, true),
        ("i4m:bf16", MlaKvLayout::I4m, 416, 27712, true),
        ("i4m:i8", MlaKvLayout::I4mRopeI8, 352, 23616, true),
    ];
    for (raw, layout, rec, page, is_bms) in expected {
        let parsed = parse_kv_mode(raw).unwrap();
        assert_eq!(parsed, layout, "{raw}");
        assert_eq!(kv_record_bytes(parsed), rec, "{raw}");
        assert_eq!(kv_page_stride_bytes(parsed), page, "{raw}");
        assert_eq!(parsed.is_bms(), is_bms, "{raw}");
        assert!(validate_kv_decode_rows(parsed, 64).is_ok());
        if is_bms {
            assert!(matches!(
                validate_kv_decode_rows(parsed, 128),
                Err(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })
            ));
        } else {
            assert!(validate_kv_decode_rows(parsed, 128).is_ok());
        }
    }
    for bad in ["i4mr", "i4mr:bf16", "i4mr:i8", "I4MR"] {
        assert!(matches!(
            parse_kv_mode(bad),
            Err(LingMlaError::UnsupportedRotatedBms(_))
        ));
        assert!(matches!(
            kv_mode_from_tag(bad),
            Err(LingMlaError::UnsupportedRotatedBms(_))
        ));
    }
}

#[test]
fn mtp_layer_72_reuses_64h_target_programs_verbatim() {
    for kv in ALL_KV_LAYOUTS {
        let decode_rows = if kv.is_bms() { 64 } else { 128 };
        let target = LingMlaDescriptor::new(
            LingMlaRole::Target,
            64,
            kv,
            decode_rows,
            4096,
            MAX_CONTEXT,
            true,
        )
        .unwrap();
        let mtp = LingMlaDescriptor::new(
            LingMlaRole::MtpLayer72,
            64,
            kv,
            decode_rows,
            4096,
            MAX_CONTEXT,
            true,
        )
        .unwrap();
        assert_eq!(target.qkv_a_fp8_program(true, true), mtp.qkv_a_fp8_program(true, true));
        assert_eq!(target.rank_norm_pack_program(true), mtp.rank_norm_pack_program(true));
        assert_eq!(target.bms_latent_program(true), mtp.bms_latent_program(true));
        assert_eq!(target.bms_open_write_program(), mtp.bms_open_write_program());
        assert_eq!(target.bms_seal_program(), mtp.bms_seal_program());
        assert_eq!(target.bms_seal_from_program(), mtp.bms_seal_from_program());
        assert_eq!(
            target.q_absorb_fp8_program(LingBatchedMode::Decode, true).unwrap(),
            mtp.q_absorb_fp8_program(LingBatchedMode::Decode, true).unwrap()
        );
        assert_eq!(
            target.dense_mla_program(LingMlaMode::Decode, true).unwrap(),
            mtp.dense_mla_program(LingMlaMode::Decode, true).unwrap()
        );
        assert_eq!(
            target.dense_mla_program(LingMlaMode::Extend, false).unwrap(),
            mtp.dense_mla_program(LingMlaMode::Extend, false).unwrap()
        );
        assert_eq!(
            target.output_uv_program(LingBatchedMode::Decode, true).unwrap(),
            mtp.output_uv_program(LingBatchedMode::Decode, true).unwrap()
        );
    }
    // MTP layer 72 refuses 32-head TP2 split and refuses BMS m128.
    assert!(LingMlaDescriptor::new(LingMlaRole::MtpLayer72, 32, MlaKvLayout::Fp8, 64, 4096, 1_048_576, true).is_err());
    assert!(matches!(
        LingMlaDescriptor::new(LingMlaRole::MtpLayer72, 64, MlaKvLayout::I4m, 128, 4096, 1_048_576, true),
        Err(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })
    ));
}

#[test]
fn qkv_a_fp8_enforces_native_e4m3_storage_and_names() {
    assert_eq!(LingQkvAFp8::WEIGHT_BYTES, 2176 * 4096);
    assert_eq!(LingQkvAFp8::SCALE_BYTES, 17 * 32 * 4);
    assert_eq!(LingQkvAFp8::program_name(64, false), "native_attention_n2176_k4096_m64");
    assert_eq!(LingQkvAFp8::program_name(128, true), "native_attention_n2176_k4096_m128_live");
    assert_eq!(LingQkvAFp8::program_name(4096, false), "native_attention_n2176_k4096_m4096_static");
}

#[test]
fn rank_norm_pack_all_8_modes_big_pid_and_negative_checks() {
    for kv in ALL_KV_LAYOUTS {
        for live in [false, true] {
            let (spec, entry) = rank_norm_pack_fixture(kv, live);
            validate_entry(&spec, &entry).unwrap();
            let rl = validate_rank_norm_pack_entry(&spec, &entry).unwrap();
            let base = RankNormPackBatch {
                rows: 32,
                cache_pages: 100_000, // > 2 GiB pool for bf16/fp8/i8/i4/i4m!
                rope_mscale: 1.0,
                qkv_a: make_buf(0, 32 * QKV_A_STRIDE * 2),
                q_norm: make_buf(1, Q_LORA_RANK * 2),
                kv_norm: make_buf(2, KV_LORA_RANK * 2),
                slots: make_buf(3, 32 * 8),
                positions: make_buf(4, 32 * 3 * 8),
                inv_freq: make_buf(5, 32 * 4),
                q_resid: make_buf(6, 32 * Q_LORA_RANK * 2),
                kv_cache: make_buf(7, 100_000 * kv_page_stride_bytes(kv)),
            };
            assert!(base.kv_cache.bytes > i32::MAX as usize, "{kv:?} big-PID check");
            if kv.is_bms() {
                let bms_batch = RankNormPackBmsBatch {
                    base,
                    staging: make_buf(8, 16 * (BMS_STAGING_SLOT_ELEMS as usize) * 2),
                    staging_slots: make_buf(9, 32 * 4),
                    launch_rows: make_buf(10, 32 * BMS_STAGING_CHANNELS * 2),
                    staging_slots_count: 16,
                    staging_slot_stride: BMS_STAGING_SLOT_ELEMS,
                    launch_rows_stride: if live { 0 } else { BMS_STAGING_CHANNELS as i64 },
                };
                assert!(rl.validate_bms_batch(bms_batch).is_ok());
                // BMS decode (> 64 rows with launch_rows_stride == 0) refused fail-closed.
                let mut too_wide = bms_batch;
                too_wide.base.rows = 65;
                too_wide.launch_rows_stride = 0;
                too_wide.base.qkv_a.bytes = 65 * QKV_A_STRIDE * 2;
                too_wide.base.slots.bytes = 65 * 8;
                too_wide.base.positions.bytes = 65 * 24;
                too_wide.base.q_resid.bytes = 65 * Q_LORA_RANK * 2;
                too_wide.staging_slots.bytes = 65 * 4;
                assert!(rl.validate_bms_batch(too_wide).is_err());
                // Invalid BMS stride refused.
                let mut bad_stride = bms_batch;
                bad_stride.staging_slot_stride = 1024;
                assert!(rl.validate_bms_batch(bad_stride).is_err());
                let mut bad_launch = bms_batch;
                bad_launch.launch_rows_stride = 256;
                assert!(rl.validate_bms_batch(bad_launch).is_err());
            } else {
                assert!(rl.validate_non_bms_batch(base).is_ok());
            }
        }
    }

    // Negative manifest checks: swapped slots/positions, wrong positions shape, int32 slots, BMS live cap=128.
    let (spec, entry) = rank_norm_pack_fixture(MlaKvLayout::Fp8, false);
    let mut swapped = entry.clone();
    swapped["pointers"].as_array_mut().unwrap().swap(3, 4);
    assert!(validate_entry(&spec_from_entry(&swapped), &swapped).is_err());

    let mut bad_pos = entry.clone();
    bad_pos["pointers"][4]["shape"] = json!("[rows]");
    assert!(validate_entry(&spec, &bad_pos).is_err());

    let mut bad_slots = entry.clone();
    bad_slots["pointers"][3]["dtype"] = json!("int32");
    assert!(validate_entry(&spec, &bad_slots).is_err());

    let mut bad_mrope = spec.clone();
    bad_mrope.geometry["mrope_section"] = json!([16, 8, 8]);
    assert!(validate_entry(&bad_mrope, &entry).is_err());

    let (mut bad_bms_live, bad_bms_entry) = rank_norm_pack_fixture(MlaKvLayout::I4m, true);
    bad_bms_live.capacity_rows = 128;
    assert!(matches!(
        validate_entry(&bad_bms_live, &bad_bms_entry),
        Err(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })
    ));
}

#[test]
fn bms_latent_open_write_and_sealers_validate_positive_and_negative() {
    for live in [false, true] {
        let (spec, entry) = bms_latent_fixture(live);
        let bl = validate_bms_latent_entry(&spec, &entry).unwrap();
        validate_entry(&spec, &entry).unwrap();
        let batch = BmsLatentBatch {
            rows: 16,
            rope_mscale: 1.0,
            qkv_a: make_buf(0, 16 * QKV_A_STRIDE * 2),
            q_norm: make_buf(1, Q_LORA_RANK * 2),
            kv_norm: make_buf(2, KV_LORA_RANK * 2),
            positions: make_buf(3, 16 * 24),
            inv_freq: make_buf(4, 32 * 4),
            q_resid: make_buf(5, 16 * Q_LORA_RANK * 2),
            latent: make_buf(6, 16 * KV_LORA_RANK * 2),
            rope: make_buf(7, 16 * QK_ROPE_DIM * 2),
        };
        assert!(bl.validate_batch(batch).is_ok());
        if live {
            let mut bad = spec.clone();
            bad.capacity_rows = 128;
            assert!(matches!(
                validate_entry(&bad, &entry),
                Err(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })
            ));
        }
    }

    for kv in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        let page_stride = kv_page_stride_bytes(kv);
        let base_geom = |mode: &str| {
            json!({
                "family": "ling3",
                "kv_cache": kv_cache_manifest_str(kv),
                "kv_format": kv_cache_manifest_str(kv),
                "kv_cache_tag": kv.program_tag(),
                "bms_version": BMS_PAGE_VERSION,
                "kv_bms_page_version": BMS_PAGE_VERSION,
                "page_rows": 64,
                "block_rows": BMS_BLOCK_ROWS,
                "record_bytes": kv_record_bytes(kv),
                "header_bytes": BMS_HEADER_BYTES,
                "page_stride_bytes": page_stride,
                "rope_fmt": kv_rope_fmt(kv),
                "staging_channels": BMS_STAGING_CHANNELS,
                "staging_row_bytes": BMS_STAGING_CHANNELS * 2,
                "mode": mode,
            })
        };
        let open_e = json!({
            "name": LingMlaBmsOpenWrite::program_name(kv),
            "op": "mla_bms_open_write",
            "capacity_rows": 4096,
            "pointers": [
                {"name": "latent", "dtype": "bfloat16", "shape": "[rows,512]", "role": "in"},
                {"name": "rope", "dtype": "bfloat16", "shape": "[rows,64]", "role": "in"},
                {"name": "cache", "dtype": "uint8", "shape": format!("[pages,{page_stride}]"), "role": "inout"},
                {"name": "staging", "dtype": "bfloat16", "shape": "[staging_slots,64,512]", "role": "inout"},
                {"name": "physical_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
            ],
            "scalars": [
                {"name": "staging_slot_stride", "type": "int64"},
                {"name": "num_pages", "type": "int64"},
                {"name": "rows", "type": "int32"},
            ],
            "scratch_bytes_at_capacity": {},
            "geometry": base_geom("open_write"),
        });
        validate_entry(&spec_from_entry(&open_e), &open_e).unwrap();

        let seal_e = json!({
            "name": LingMlaBmsSeal::program_name(kv),
            "op": "mla_bms_seal",
            "capacity_rows": 64,
            "pointers": [
                {"name": "staging", "dtype": "bfloat16", "shape": "[staging_slots,64,512]", "role": "in"},
                {"name": "cache", "dtype": "uint8", "shape": format!("[pages,{page_stride}]"), "role": "inout"},
                {"name": "source_slots", "dtype": "int32", "shape": "[count]", "role": "in"},
                {"name": "page_ids", "dtype": "int32", "shape": "[count]", "role": "in"},
            ],
            "scalars": [
                {"name": "staging_slot_stride", "type": "int64"},
                {"name": "num_pages", "type": "int64"},
                {"name": "count", "type": "int32"},
            ],
            "scratch_bytes_at_capacity": {},
            "geometry": base_geom("staging"),
        });
        validate_entry(&spec_from_entry(&seal_e), &seal_e).unwrap();

        let sf_e = json!({
            "name": LingMlaBmsSealFromLaunchRows::program_name(kv),
            "op": "mla_bms_seal_from",
            "capacity_rows": 4096,
            "pointers": [
                {"name": "launch_rows", "dtype": "bfloat16", "shape": "[rows,512]", "role": "in"},
                {"name": "cache", "dtype": "uint8", "shape": format!("[pages,{page_stride}]"), "role": "inout"},
                {"name": "token_starts", "dtype": "int32", "shape": "[count]", "role": "in"},
                {"name": "page_ids", "dtype": "int32", "shape": "[count]", "role": "in"},
            ],
            "scalars": [
                {"name": "num_pages", "type": "int64"},
                {"name": "count", "type": "int32"},
            ],
            "scratch_bytes_at_capacity": {},
            "geometry": base_geom("launch_rows"),
        });
        validate_entry(&spec_from_entry(&sf_e), &sf_e).unwrap();
    }
}

#[test]
fn q_absorb_uv_and_gate_uv_enforce_native_fp8_weights_and_bf16_g_logits() {
    for heads in [64, 32] {
        for mode in [LingBatchedMode::Decode, LingBatchedMode::Prefill] {
            let live_modes: &[bool] = if mode == LingBatchedMode::Decode { &[false, true] } else { &[false] };
            for &live in live_modes {
                let (qs, qe) = q_absorb_fixture(heads, mode, live);
                let ql = validate_q_absorb_fp8_entry(&qs, &qe).unwrap();
                validate_entry(&qs, &qe).unwrap();
                let qb = QAbsorbFp8Batch {
                    rows: 16,
                    rope_mscale: 1.0,
                    q_raw: make_buf(0, 16 * heads * 192 * 2),
                    w_uk: make_buf(1, heads * 512 * 128),
                    s_uk: make_buf(2, heads * 512 * 2 * 4),
                    positions: make_buf(3, 16 * 24),
                    inv_freq: make_buf(4, 32 * 4),
                    query: make_buf(5, 16 * heads * 576 * 2),
                };
                assert!(ql.validate_batch(qb).is_ok());

                // Reject dense BF16 weight cache!
                let mut dense_q = qs.clone();
                dense_q.geometry["weight_dtype"] = json!("bfloat16");
                assert!(validate_entry(&dense_q, &qe).is_err());

                for fused in [false, true] {
                    let (us, ue) = uv_fixture(heads, mode, fused, live);
                    validate_entry(&us, &ue).unwrap();
                    let ul = if fused {
                        validate_gate_uv_fp8_entry(&us, &ue).unwrap()
                    } else {
                        validate_uv_fp8_entry(&us, &ue).unwrap()
                    };
                    if fused {
                        let gb = GateUvFp8Batch {
                            rows: 16,
                            attn: make_buf(0, 16 * heads * 512 * 2),
                            w_uv: make_buf(1, heads * 128 * 512),
                            s_uv: make_buf(2, heads * 128 * 8 * 4),
                            g_logits: make_buf(3, 16 * heads * 2),
                            out: make_buf(4, 16 * heads * 128 * 2),
                        };
                        assert!(ul.validate_gated_batch(gb).is_ok());
                        // Reject float32 g_logits (must be BF16 per L1b + #1562 R1!).
                        let mut bad_g = ue.clone();
                        bad_g["pointers"][3]["dtype"] = json!("float32");
                        assert!(validate_entry(&us, &bad_g).is_err());
                        // Reject dense BF16 w_uv!
                        let mut bad_w = us.clone();
                        bad_w.geometry["weight_dtype"] = json!("bfloat16");
                        assert!(validate_entry(&bad_w, &ue).is_err());
                    } else {
                        let ub = UvFp8Batch {
                            rows: 16,
                            attn: make_buf(0, 16 * heads * 512 * 2),
                            w_uv: make_buf(1, heads * 128 * 512),
                            s_uv: make_buf(2, heads * 128 * 8 * 4),
                            out: make_buf(3, 16 * heads * 128 * 2),
                        };
                        assert!(ul.validate_unfused_batch(ub).is_ok());
                    }
                }
            }
        }
    }
    assert!(LingMlaQAbsorbFp8::program_name(64, LingBatchedMode::Prefill, true).is_err());
    assert!(LingMlaUvFp8::program_name(64, LingBatchedMode::Prefill, true).is_err());
    assert!(LingMlaGateUvFp8::program_name(64, LingBatchedMode::Prefill, true).is_err());
}

#[test]
fn dense_mla_all_8_modes_r1_active_splits_bms_m128_refusal_and_big_pid() {
    for heads in [64, 32] {
        for kv in ALL_KV_LAYOUTS {
            let decode_caps: &[usize] = if kv.is_bms() { &[64] } else { &[64, 128] };
            for &cap in decode_caps {
                for live in [false, true] {
                    let (spec, entry) =
                        dense_mla_fixture(heads, kv, LingMlaMode::Decode, cap, MAX_CONTEXT, live);
                    validate_entry(&spec, &entry).unwrap();
                    let dl = validate_dense_mla_entry(&spec, &entry).unwrap();
                    let cache_pages = 100_000usize; // > 2 GiB pool!
                    let b = DenseMlaBatch {
                        rows: cap,
                        batch: 8,
                        cache_pages,
                        page_table_width: 256,
                        active_splits: 16,
                        query: make_buf(0, cap * heads * 576 * 2),
                        kv_cache: make_buf(1, cache_pages * kv_page_stride_bytes(kv)),
                        page_table: make_buf(2, 8 * 256 * 4),
                        cache_seqlens: make_buf(3, 8 * 4),
                        cu_seqlens_q: make_buf(4, 9 * 4),
                        attn: make_buf(5, cap * heads * 512 * 2),
                        lse: make_buf(6, cap * heads * 4),
                        scratch: make_buf(7, dl.scratch),
                    };
                    assert!(b.kv_cache.bytes > i32::MAX as usize);
                    assert!(dl.validate_batch(b).is_ok());

                    // #1562 R1 strict active_splits bounds: 0 and > num_splits refused!
                    let mut zero_splits = b;
                    zero_splits.active_splits = 0;
                    assert!(matches!(
                        dl.validate_batch(zero_splits),
                        Err(LingMlaError::InvalidActiveSplits { active_splits: 0, num_splits: 16, extend: false })
                    ));
                    let mut over_splits = b;
                    over_splits.active_splits = 17;
                    assert!(matches!(
                        dl.validate_batch(over_splits),
                        Err(LingMlaError::InvalidActiveSplits { active_splits: 17, num_splits: 16, extend: false })
                    ));
                }
            }

            // Extend mode: num_splits == 1, scratch == 0, active_splits MUST be == 1!
            let (ext_s, ext_e) =
                dense_mla_fixture(heads, kv, LingMlaMode::Extend, 4096, MAX_CONTEXT, false);
            validate_entry(&ext_s, &ext_e).unwrap();
            let el = validate_dense_mla_entry(&ext_s, &ext_e).unwrap();
            assert_eq!(el.scratch, 0);
            assert_eq!(el.num_splits, 1);
            let eb = DenseMlaBatch {
                rows: 256,
                batch: 2,
                cache_pages: 64,
                page_table_width: 32,
                active_splits: 1,
                query: make_buf(0, 256 * heads * 576 * 2),
                kv_cache: make_buf(1, 64 * kv_page_stride_bytes(kv)),
                page_table: make_buf(2, 2 * 32 * 4),
                cache_seqlens: make_buf(3, 2 * 4),
                cu_seqlens_q: make_buf(4, 3 * 4),
                attn: make_buf(5, 256 * heads * 512 * 2),
                lse: make_buf(6, 256 * heads * 4),
                scratch: make_buf(7, 0),
            };
            assert!(el.validate_batch(eb).is_ok());
            let mut bad_ext = eb;
            bad_ext.active_splits = 2;
            assert!(matches!(
                el.validate_batch(bad_ext),
                Err(LingMlaError::InvalidActiveSplits { active_splits: 2, num_splits: 1, extend: true })
            ));
            let mut bad_ext0 = eb;
            bad_ext0.active_splits = 0;
            assert!(matches!(
                el.validate_batch(bad_ext0),
                Err(LingMlaError::InvalidActiveSplits { active_splits: 0, num_splits: 1, extend: true })
            ));
        }
    }

    // Strict DECODE_ROWS=128 BMS manifest refusal!
    for bms in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        let (bad_s, bad_e) = dense_mla_fixture(64, bms, LingMlaMode::Decode, 128, 1_048_576, false);
        assert!(matches!(
            validate_entry(&bad_s, &bad_e),
            Err(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })
        ));
        assert!(matches!(
            LingDenseMla::program_name(64, bms, LingMlaMode::Decode, 128, false),
            Err(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })
        ));
    }

    // Corrupt manifest checks: wrong scratch, wrong softmax_scale, live on extend, wrong scalar kind.
    let (spec, entry) = dense_mla_fixture(64, MlaKvLayout::Fp8, LingMlaMode::Decode, 128, 1_048_576, false);
    let mut bad_scratch = spec.clone();
    bad_scratch.scratch.insert("scratch".into(), spec.scratch["scratch"] + 1024);
    assert!(validate_entry(&bad_scratch, &entry).is_err());

    let mut bad_scale = spec.clone();
    bad_scale.geometry["softmax_scale"] = json!(256.0_f64.powf(-0.5));
    assert!(validate_entry(&bad_scale, &entry).is_err());

    let mut bad_scalar = entry.clone();
    bad_scalar["scalars"][2]["type"] = json!("int32");
    assert!(validate_entry(&spec_from_entry(&bad_scalar), &bad_scalar).is_err());

    let (ext_live_s, ext_live_e) =
        dense_mla_fixture(64, MlaKvLayout::Fp8, LingMlaMode::Extend, 4096, 1_048_576, true);
    assert!(validate_entry(&ext_live_s, &ext_live_e).is_err());
}

/// Validate `Programs::attach` routing for Ling KDA core, KDA commit, and Gated MLA entries,
/// including fail-closed rejection of corrupt manifests.
#[test]
fn programs_attach_validates_ling3_kda_and_mla_and_rejects_corrupt_entries() {
    let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
    let library = fixture.load().unwrap();

    let (_, kda_core_m64) = {
        let e = json!({
            "name": "ling3_kda_core_m64",
            "op": "kda_core",
            "capacity_rows": 64,
            "scratch_bytes_at_capacity": {"scratch": 11_558_912u64},
            "geometry": {
                "family": "ling3", "hidden": 4096, "kda_heads": 64, "kda_head_dim": 128, "conv_kernel": 4,
                "max_rows": 64, "gate_lower_bound": -5.0, "output_kind": "norm",
                "projected_inputs": true, "decode": true, "norm_eps": 1e-6,
                "output_gate": "full_rank", "o_norm_dtype": "bfloat16", "round_qk": true,
                "kda_conv_round": "bf16", "kda_qk_round": "bf16", "kda_beta": "f32",
                "kda_gate": "lower_bound", "kda_l2_eps": 1e-6, "kda_onorm_eps": 1e-6,
                "kda_onorm_gate": "sigmoid",
            },
            "pointers": [
                {"name": "q", "dtype": "bfloat16", "shape": "[rows,8192]", "role": "in"},
                {"name": "k", "dtype": "bfloat16", "shape": "[rows,8192]", "role": "in"},
                {"name": "v", "dtype": "bfloat16", "shape": "[rows,8192]", "role": "in"},
                {"name": "decay", "dtype": "bfloat16", "shape": "[rows,8192]", "role": "in"},
                {"name": "gate", "dtype": "bfloat16", "shape": "[rows,8192]", "role": "in"},
                {"name": "beta", "dtype": "bfloat16", "shape": "[rows,64]", "role": "in"},
                {"name": "conv_w", "dtype": "float32", "shape": "[24576,4]", "role": "in"},
                {"name": "a_log", "dtype": "float32", "shape": "[64]", "role": "in"},
                {"name": "dt_bias", "dtype": "float32", "shape": "[8192]", "role": "in"},
                {"name": "o_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                {"name": "conv_state", "dtype": "bfloat16", "shape": "[slots,3,24576]", "role": "inout"},
                {"name": "state", "dtype": "float32", "shape": "[slots,64,128,128]", "role": "inout"},
                {"name": "slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                {"name": "seq_first", "dtype": "int32", "shape": "[rows]", "role": "in"},
                {"name": "out", "dtype": "bfloat16", "shape": "[rows,8192]", "role": "out"},
                {"name": "replay", "dtype": "float32", "shape": "[2363392]", "role": "inout"},
                {"name": "scratch", "dtype": "uint8", "shape": "[projected_kda_scratch_bytes]", "role": "scratch"},
            ],
            "scalars": [{"name": "rows", "type": "int32"}, {"name": "spec", "type": "int32"}],
        });
        (spec_from_entry(&e), e)
    };
    let kda_commit_m128 = json!({
        "name": "ling3_kda_commit_m128",
        "op": "kda_commit",
        "capacity_rows": 128,
        "scratch_bytes_at_capacity": {},
        "geometry": {"family": "ling3", "heads": 64, "channels": 24576, "replay_rows": 128, "replay_bytes": 18_907_136u64},
        "pointers": [
            {"name": "state", "dtype": "float32", "shape": "[layers,slots,64,128,128]", "role": "inout"},
            {"name": "conv_state", "dtype": "bfloat16", "shape": "[layers,slots,3,24576]", "role": "inout"},
            {"name": "replay", "dtype": "float32", "shape": "[layers,4726784]", "role": "in"},
            {"name": "tables", "dtype": "int32", "shape": "[3,sequences]", "role": "in"},
        ],
        "scalars": [
            {"name": "sequences", "type": "int32"},
            {"name": "layers", "type": "int32"},
            {"name": "slots", "type": "int32"},
        ],
    });
    let (_, rnp_fp8) = rank_norm_pack_fixture(MlaKvLayout::Fp8, false);
    let (_, rnp_fp8_live) = rank_norm_pack_fixture(MlaKvLayout::Fp8, true);
    let (_, rnp_i4m) = rank_norm_pack_fixture(MlaKvLayout::I4m, false);
    let (_, rnp_i4m_live) = rank_norm_pack_fixture(MlaKvLayout::I4m, true);
    let (_, bms_lat) = bms_latent_fixture(false);
    let (_, bms_lat_live) = bms_latent_fixture(true);
    let (_, q_abs) = q_absorb_fixture(64, LingBatchedMode::Decode, false);
    let (_, q_abs_live) = q_absorb_fixture(64, LingBatchedMode::Decode, true);
    let (_, dense_i4m) = dense_mla_fixture(64, MlaKvLayout::I4m, LingMlaMode::Decode, 64, 1_048_576, false);
    let (_, dense_i4m_live) = dense_mla_fixture(64, MlaKvLayout::I4m, LingMlaMode::Decode, 64, 1_048_576, true);
    let (_, gate_uv) = uv_fixture(64, LingBatchedMode::Decode, true, false);

    let entries = vec![
        kda_core_m64.clone(),
        kda_commit_m128.clone(),
        rnp_fp8.clone(),
        rnp_fp8_live,
        rnp_i4m.clone(),
        rnp_i4m_live,
        bms_lat,
        bms_lat_live,
        q_abs.clone(),
        q_abs_live,
        dense_i4m.clone(),
        dense_i4m_live,
        gate_uv,
    ];
    fixture.register_programs(&library, &entries).unwrap();
    let programs = library
        .programs()
        .unwrap()
        .with_manifest_value(json!({"programs": entries}))
        .unwrap();
    crate::validate_live_twin(
        programs.spec("ling3_dense_mla_decode_h64_i4m_m64").unwrap(),
        programs.spec("ling3_dense_mla_decode_h64_i4m_m64_live").unwrap(),
        &[],
    )
    .unwrap();
    crate::validate_live_twin(
        programs.spec("ling3_mla_rank_norm_pack_fp8").unwrap(),
        programs.spec("ling3_mla_rank_norm_pack_fp8_live").unwrap(),
        &["max_rows"],
    )
    .unwrap();
    crate::validate_live_twin(
        programs.spec("ling3_mla_rank_norm_pack_i4m").unwrap(),
        programs.spec("ling3_mla_rank_norm_pack_i4m_live").unwrap(),
        &["max_rows"],
    )
    .unwrap();
    crate::validate_live_twin(
        programs.spec("ling3_mla_bms_latent").unwrap(),
        programs.spec("ling3_mla_bms_latent_live").unwrap(),
        &["max_rows"],
    )
    .unwrap();
    crate::validate_live_twin(
        programs.spec("ling3_mla_q_absorb_fp8_h64_decode").unwrap(),
        programs.spec("ling3_mla_q_absorb_fp8_h64_decode_live").unwrap(),
        &[],
    )
    .unwrap();

    // Negative: corrupt entries must fail closed inside Programs::attach.
    let try_attach = |entry: serde_json::Value| {
        let list = vec![entry];
        fixture.register_programs(&library, &list).unwrap();
        library.programs().unwrap().with_manifest_value(json!({"programs": list}))
    };

    let mut legacy_rnp = rnp_fp8;
    legacy_rnp["scalars"] = json!([{"name": "rows", "type": "int32"}]);
    assert!(try_attach(legacy_rnp).is_err());

    let mut legacy_q_abs = q_abs;
    legacy_q_abs["scalars"] = json!([{"name": "rows", "type": "int32"}]);
    assert!(try_attach(legacy_q_abs).is_err());

    let mut bad_bms_hdr = rnp_i4m;
    bad_bms_hdr["geometry"]["header_bytes"] = json!(1088);
    assert!(try_attach(bad_bms_hdr).is_err());

    let mut bad_bms_128 = dense_i4m;
    bad_bms_128["name"] = json!("ling3_dense_mla_decode_h64_i4m_m128");
    bad_bms_128["capacity_rows"] = json!(128);
    bad_bms_128["geometry"]["max_rows"] = json!(128);
    assert!(try_attach(bad_bms_128).is_err());

    let mut bad_kda_norm = kda_core_m64;
    bad_kda_norm["geometry"]["o_norm_dtype"] = json!("float32");
    assert!(try_attach(bad_kda_norm).is_err());

    let mut bad_commit = kda_commit_m128;
    bad_commit["geometry"]["replay_rows"] = json!(64);
    assert!(try_attach(bad_commit).is_err());
}

#[test]
fn bms_helper_validate_batch_rejects_rows_and_counts_above_capacity() {
    let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
    let library = fixture.load().unwrap();
    let kv = MlaKvLayout::I4m;
    let page_stride = kv_page_stride_bytes(kv);
    let base_geom = |mode: &str| {
        json!({
            "family": "ling3",
            "kv_cache": kv_cache_manifest_str(kv),
            "kv_format": kv_cache_manifest_str(kv),
            "kv_cache_tag": kv.program_tag(),
            "bms_version": BMS_PAGE_VERSION,
            "kv_bms_page_version": BMS_PAGE_VERSION,
            "page_rows": 64,
            "block_rows": BMS_BLOCK_ROWS,
            "record_bytes": kv_record_bytes(kv),
            "header_bytes": BMS_HEADER_BYTES,
            "page_stride_bytes": page_stride,
            "rope_fmt": kv_rope_fmt(kv),
            "staging_channels": BMS_STAGING_CHANNELS,
            "staging_row_bytes": BMS_STAGING_CHANNELS * 2,
            "mode": mode,
        })
    };
    let page_shape = format!("[pages,{page_stride}]");
    let entries = vec![
        json!({
            "name": LingMlaBmsOpenWrite::program_name(kv),
            "op": "mla_bms_open_write",
            "capacity_rows": 4096,
            "scratch_bytes_at_capacity": {},
            "geometry": base_geom("open_write"),
            "pointers": [
                {"name": "latent", "dtype": "bfloat16", "shape": "[rows,512]", "role": "in"},
                {"name": "rope", "dtype": "bfloat16", "shape": "[rows,64]", "role": "in"},
                {"name": "cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                {"name": "staging", "dtype": "bfloat16", "shape": "[staging_slots,64,512]", "role": "inout"},
                {"name": "physical_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
            ],
            "scalars": [
                {"name": "staging_slot_stride", "type": "int64"},
                {"name": "num_pages", "type": "int64"},
                {"name": "rows", "type": "int32"},
            ],
        }),
        json!({
            "name": LingMlaBmsSeal::program_name(kv),
            "op": "mla_bms_seal",
            "capacity_rows": 64,
            "scratch_bytes_at_capacity": {},
            "geometry": base_geom("staging"),
            "pointers": [
                {"name": "staging", "dtype": "bfloat16", "shape": "[staging_slots,64,512]", "role": "in"},
                {"name": "cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                {"name": "source_slots", "dtype": "int32", "shape": "[count]", "role": "in"},
                {"name": "page_ids", "dtype": "int32", "shape": "[count]", "role": "in"},
            ],
            "scalars": [
                {"name": "staging_slot_stride", "type": "int64"},
                {"name": "num_pages", "type": "int64"},
                {"name": "count", "type": "int32"},
            ],
        }),
        json!({
            "name": LingMlaBmsSealFromLaunchRows::program_name(kv),
            "op": "mla_bms_seal_from",
            "capacity_rows": 4096,
            "scratch_bytes_at_capacity": {},
            "geometry": base_geom("launch_rows"),
            "pointers": [
                {"name": "launch_rows", "dtype": "bfloat16", "shape": "[rows,512]", "role": "in"},
                {"name": "cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                {"name": "token_starts", "dtype": "int32", "shape": "[count]", "role": "in"},
                {"name": "page_ids", "dtype": "int32", "shape": "[count]", "role": "in"},
            ],
            "scalars": [
                {"name": "num_pages", "type": "int64"},
                {"name": "count", "type": "int32"},
            ],
        }),
    ];
    fixture.register_programs(&library, &entries).unwrap();
    let programs = library
        .programs()
        .unwrap()
        .with_manifest_value(json!({"programs": entries}))
        .unwrap();

    let open = LingMlaBmsOpenWrite::bind(&programs, &LingMlaBmsOpenWrite::program_name(kv)).unwrap();
    let seal = LingMlaBmsSeal::bind(&programs, &LingMlaBmsSeal::program_name(kv)).unwrap();
    let seal_from = LingMlaBmsSealFromLaunchRows::bind(
        &programs,
        &LingMlaBmsSealFromLaunchRows::program_name(kv),
    )
    .unwrap();

    let buf = |addr: usize, bytes: usize| Buffer {
        ptr: addr as *mut std::ffi::c_void,
        bytes,
        device_id: 0,
        flags: 0,
    };
    let open_batch = |rows: usize| BmsOpenWriteBatch {
        rows,
        num_pages: 4,
        staging_slots_count: 2,
        staging_slot_stride: BMS_STAGING_SLOT_ELEMS,
        latent: buf(0x1000_0000, rows * KV_LORA_RANK * 2),
        rope: buf(0x2000_0000, rows * QK_ROPE_DIM * 2),
        cache: buf(0x3000_0000, 4 * page_stride),
        staging: buf(0x4000_0000, 2 * (BMS_STAGING_SLOT_ELEMS as usize) * 2),
        physical_slots: buf(0x5000_0000, rows * 8),
        staging_slots: buf(0x6000_0000, rows * 4),
    };
    assert!(open.validate_batch(open_batch(4096)).is_ok());
    assert!(open.validate_batch(open_batch(4097)).is_err());

    let seal_batch = |count: usize| BmsSealBatch {
        count,
        num_pages: 64,
        staging_slots_count: 2,
        staging_slot_stride: BMS_STAGING_SLOT_ELEMS,
        staging: buf(0x1000_0000, 2 * (BMS_STAGING_SLOT_ELEMS as usize) * 2),
        cache: buf(0x2000_0000, 64 * page_stride),
        source_slots: buf(0x3000_0000, count * 4),
        page_ids: buf(0x4000_0000, count * 4),
    };
    assert!(seal.validate_batch(seal_batch(64)).is_ok());
    assert!(seal.validate_batch(seal_batch(65)).is_err());

    let seal_from_batch = |count: usize, launch_rows_count: usize| BmsSealFromBatch {
        count,
        num_pages: 64,
        launch_rows_count,
        launch_rows: buf(0x1000_0000, launch_rows_count * BMS_STAGING_CHANNELS * 2),
        cache: buf(0x2000_0000, 64 * page_stride),
        token_starts: buf(0x3000_0000, count * 4),
        page_ids: buf(0x4000_0000, count * 4),
    };
    assert!(seal_from.validate_batch(seal_from_batch(64, 4096)).is_ok());
    assert!(seal_from.validate_batch(seal_from_batch(4097, 4096)).is_err());
    assert!(seal_from.validate_batch(seal_from_batch(64, 4097)).is_err());
}

/// Validate a real CPU-exported `dsv4_programs.json` or `ling3_programs.json` end-to-end
/// against EVERY Rust FFI validator (`projected_kda`, `ling3`, `native_attention`, and `validate_live_twin`).
#[test]
fn exported_ling3_manifest_validates_end_to_end() {
    let Some(paths) = std::env::var_os("CUTEAFD_LING3_MANIFESTS") else {
        return;
    };
    let mut kda_core_count = 0usize;
    let mut kda_commit_count = 0usize;
    let mut mla_count = 0usize;
    let mut bf16_proj_count = 0usize;
    let mut fp8_proj_count = 0usize;
    let mut live_twin_count = 0usize;
    for path in std::env::split_paths(&paths) {
        let listing: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let entries = listing["programs"].as_array().unwrap();
        let specs: std::collections::BTreeMap<&str, ProgramSpec> = entries
            .iter()
            .map(|entry| (entry["name"].as_str().unwrap(), spec_from_entry(entry)))
            .collect();
        for entry in entries {
            let name = entry["name"].as_str().unwrap();
            let spec = &specs[name];
            if name.starts_with("ling3_kda_core_m") || name.starts_with("ling32_kda_core_m") {
                crate::projected_kda::validate_entry(spec, entry)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                kda_core_count += 1;
            } else if name.starts_with("ling3_kda_commit_m") || name.starts_with("ling32_kda_commit_m") {
                crate::projected_kda::validate_commit_entry(spec, entry)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                kda_commit_count += 1;
            } else if name.starts_with("ling3_mla_") || name.starts_with("ling3_dense_mla_") {
                validate_entry(spec, entry).unwrap_or_else(|e| panic!("{name}: {e}"));
                mla_count += 1;
            } else if let Some(rest) = name
                .strip_prefix("ling3_bf16_projection_k4096_n")
                .or_else(|| name.strip_prefix("ling32_bf16_projection_k4096_n"))
            {
                let live = rest.ends_with("_live");
                let outputs: usize = rest.strip_suffix("_live").unwrap_or(rest).parse().unwrap();
                assert!(matches!(outputs, 32 | 64), "{name}: unexpected Ling BF16 outputs {outputs}");
                assert_eq!(spec.geometry["width"].as_u64(), Some(4096), "{name}");
                assert_eq!(spec.geometry["outputs"].as_u64(), Some(outputs as u64), "{name}");
                assert_eq!(spec.geometry["output_dtype"].as_str(), Some("torch.bfloat16"), "{name}");
                assert_eq!(spec.geometry["live_rows"].as_bool().unwrap_or(false), live, "{name}");
                assert_eq!(spec.scalar_kinds, b"i", "{name}");
                let expected_ptrs: &[&str] = if live {
                    &["x", "w", "out", "live_rows_ptr"]
                } else {
                    &["x", "w", "out"]
                };
                assert!(
                    spec.pointers.iter().map(String::as_str).eq(expected_ptrs.iter().copied()),
                    "{name}: pointers {:?}",
                    spec.pointers
                );
                bf16_proj_count += 1;
            } else if let Some(rest) = name.strip_prefix("native_attention_n") {
                let live = rest.ends_with("_live");
                let stem = rest.strip_suffix("_live").unwrap_or(rest);
                let (stem, out_kind) = stem
                    .strip_suffix("_f32")
                    .map_or((stem, ProjectionOutput::Bf16), |s| (s, ProjectionOutput::F32));
                let (n_str, tail) = stem.split_once("_k").unwrap();
                let (k_str, m_str) = tail.split_once("_m").unwrap();
                let n: usize = n_str.parse().unwrap();
                let k: usize = k_str.parse().unwrap();
                let cap: usize = m_str.parse().unwrap();
                assert_eq!(spec.capacity_rows as usize, cap, "{name}");
                if !live {
                    if cap <= 128 {
                        native_attention::validate_decode_spec(spec, k, n, cap, out_kind)
                            .unwrap_or_else(|e| panic!("{name}: {e}"));
                    } else {
                        native_attention::validate_spec(spec, k, n, cap, out_kind)
                            .unwrap_or_else(|e| panic!("{name}: {e}"));
                    }
                }
                fp8_proj_count += 1;
            } else {
                panic!("unclassified Ling manifest program {name}");
            }

            if let Some(base_name) = name.strip_suffix("_live") {
                if let Some(base_spec) = specs.get(base_name) {
                    let shared_cap_exempt: &[&str] = if base_name.starts_with("ling3_mla_rank_norm_pack_")
                        || base_name == "ling3_mla_bms_latent"
                        || base_name.contains("_bf16_projection_")
                    {
                        &["max_rows"]
                    } else {
                        &[]
                    };
                    crate::validate_live_twin(base_spec, spec, shared_cap_exempt)
                        .unwrap_or_else(|e| panic!("{name}: validate_live_twin failed: {e}"));
                    live_twin_count += 1;
                }
            }
        }
    }
    let total = kda_core_count + kda_commit_count + mla_count + bf16_proj_count + fp8_proj_count;
    println!(
        "Validated {total} real exported Ling programs: kda_core={kda_core_count}, \
         kda_commit={kda_commit_count}, mla={mla_count}, bf16_proj={bf16_proj_count}, \
         fp8_proj={fp8_proj_count}, live_twins={live_twin_count}"
    );
    assert!(
        kda_core_count > 0
            && kda_commit_count > 0
            && mla_count > 0
            && bf16_proj_count > 0
            && fp8_proj_count > 0
            && live_twin_count > 0
    );
}

#[test]
fn rope_mscale_validation_accepts_bounds_and_rejects_invalid_values() {
    let valid_mscales = [1.0_f32, 1.1386294_f32, f32::MIN_POSITIVE, 4.0_f32];
    let invalid_mscales = [
        0.0_f32,
        -0.0_f32,
        -1.0_f32,
        f32::MIN_POSITIVE / 2.0,
        f32::from_bits(1),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        4.0001_f32,
        f32::from_bits(4.0_f32.to_bits() + 1),
    ];

    for m in valid_mscales {
        assert!(validate_rope_mscale(m).is_ok(), "expected valid rope_mscale={m:?}");
    }
    for m in invalid_mscales {
        let err = validate_rope_mscale(m).unwrap_err();
        assert!(
            matches!(err, LingMlaError::InvalidRopeMscale { .. }),
            "expected InvalidRopeMscale for {m:?}, got {err:?}"
        );
    }

    let rnp_fp8 = RankNormPackLayout {
        kv_layout: MlaKvLayout::Fp8,
        qkv_a_stride: QKV_A_STRIDE,
        capacity: 128,
        live_rows: false,
    };
    let rnp_bms = RankNormPackLayout {
        kv_layout: MlaKvLayout::I4m,
        qkv_a_stride: QKV_A_STRIDE,
        capacity: 64,
        live_rows: true,
    };
    let bms_lat = BmsLatentLayout {
        qkv_a_stride: QKV_A_STRIDE,
        capacity: 64,
        live_rows: false,
    };
    let q_abs = QAbsorbFp8Layout {
        heads: 64,
        mode: LingBatchedMode::Decode,
        capacity: 128,
        live_rows: false,
    };

    let make_rnp = |kv: MlaKvLayout, rope_mscale: f32| RankNormPackBatch {
        rows: 16,
        cache_pages: 4,
        rope_mscale,
        qkv_a: make_buf(0, 16 * QKV_A_STRIDE * 2),
        q_norm: make_buf(1, Q_LORA_RANK * 2),
        kv_norm: make_buf(2, KV_LORA_RANK * 2),
        slots: make_buf(3, 16 * 8),
        positions: make_buf(4, 16 * 24),
        inv_freq: make_buf(5, 32 * 4),
        q_resid: make_buf(6, 16 * Q_LORA_RANK * 2),
        kv_cache: make_buf(7, 4 * kv_page_stride_bytes(kv)),
    };
    let make_rnp_bms = |rope_mscale: f32| RankNormPackBmsBatch {
        base: make_rnp(MlaKvLayout::I4m, rope_mscale),
        staging: make_buf(8, 2 * (BMS_STAGING_SLOT_ELEMS as usize) * 2),
        staging_slots: make_buf(9, 16 * 4),
        launch_rows: make_buf(10, 0),
        staging_slots_count: 2,
        staging_slot_stride: BMS_STAGING_SLOT_ELEMS,
        launch_rows_stride: 0,
    };
    let make_lat = |rope_mscale: f32| BmsLatentBatch {
        rows: 16,
        rope_mscale,
        qkv_a: make_buf(0, 16 * QKV_A_STRIDE * 2),
        q_norm: make_buf(1, Q_LORA_RANK * 2),
        kv_norm: make_buf(2, KV_LORA_RANK * 2),
        positions: make_buf(3, 16 * 24),
        inv_freq: make_buf(4, 32 * 4),
        q_resid: make_buf(5, 16 * Q_LORA_RANK * 2),
        latent: make_buf(6, 16 * KV_LORA_RANK * 2),
        rope: make_buf(7, 16 * QK_ROPE_DIM * 2),
    };
    let make_qa = |rope_mscale: f32| QAbsorbFp8Batch {
        rows: 16,
        rope_mscale,
        q_raw: make_buf(0, 16 * 64 * 192 * 2),
        w_uk: make_buf(1, 64 * 512 * 128),
        s_uk: make_buf(2, 64 * 512 * 2 * 4),
        positions: make_buf(3, 16 * 24),
        inv_freq: make_buf(4, 32 * 4),
        query: make_buf(5, 16 * 64 * 576 * 2),
    };

    for m in valid_mscales {
        assert!(rnp_fp8.validate_non_bms_batch(make_rnp(MlaKvLayout::Fp8, m)).is_ok());
        assert!(rnp_bms.validate_bms_batch(make_rnp_bms(m)).is_ok());
        assert!(bms_lat.validate_batch(make_lat(m)).is_ok());
        assert!(q_abs.validate_batch(make_qa(m)).is_ok());
    }
    for m in invalid_mscales {
        assert!(matches!(
            rnp_fp8.validate_non_bms_batch(make_rnp(MlaKvLayout::Fp8, m)),
            Err(LingMlaError::InvalidRopeMscale { .. })
        ));
        assert!(matches!(
            rnp_bms.validate_bms_batch(make_rnp_bms(m)),
            Err(LingMlaError::InvalidRopeMscale { .. })
        ));
        assert!(matches!(
            bms_lat.validate_batch(make_lat(m)),
            Err(LingMlaError::InvalidRopeMscale { .. })
        ));
        assert!(matches!(
            q_abs.validate_batch(make_qa(m)),
            Err(LingMlaError::InvalidRopeMscale { .. })
        ));
    }
}

#[test]
fn rope_mscale_abi_enforced_on_all_24_rope_programs_and_rejected_on_non_rope() {
    // All 24 RoPE-computing Ling3 MLA programs:
    // - 16 rank_norm_pack_* (8 KV formats x {exact, _live})
    // - 2 bms_latent ({exact, _live})
    // - 6 q_absorb_fp8 (h{64,32} x {decode, decode_live, prefill})
    let mut rope_entries: Vec<(ProgramSpec, serde_json::Value)> = Vec::new();
    for kv in ALL_KV_LAYOUTS {
        for live in [false, true] {
            rope_entries.push(rank_norm_pack_fixture(kv, live));
        }
    }
    for live in [false, true] {
        rope_entries.push(bms_latent_fixture(live));
    }
    for heads in [64, 32] {
        for (mode, live) in [
            (LingBatchedMode::Decode, false),
            (LingBatchedMode::Decode, true),
            (LingBatchedMode::Prefill, false),
        ] {
            rope_entries.push(q_absorb_fixture(heads, mode, live));
        }
    }
    assert_eq!(rope_entries.len(), 24);

    for (spec, entry) in &rope_entries {
        validate_entry(spec, entry).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        assert_eq!(spec.scalar_kinds.last(), Some(&b'f'), "{}", spec.name);
        assert_eq!(spec.geometry["rope_mscale"].as_str(), Some("runtime_float32"), "{}", spec.name);

        // Missing trailing rope_mscale scalar (legacy ABI) must fail closed.
        let mut legacy = entry.clone();
        legacy["scalars"].as_array_mut().unwrap().pop();
        assert!(validate_entry(&spec_from_entry(&legacy), &legacy).is_err(), "{}", spec.name);

        // Wrong rope_mscale scalar type must fail closed.
        let mut wrong_type = entry.clone();
        wrong_type["scalars"].as_array_mut().unwrap().last_mut().unwrap()["type"] = json!("int32");
        assert!(validate_entry(&spec_from_entry(&wrong_type), &wrong_type).is_err(), "{}", spec.name);

        // Reordered scalars (rope_mscale not trailing) must fail closed.
        let mut swapped = entry.clone();
        let arr = swapped["scalars"].as_array_mut().unwrap();
        let last = arr.len() - 1;
        arr.swap(0, last);
        assert!(validate_entry(&spec_from_entry(&swapped), &swapped).is_err(), "{}", spec.name);

        // Missing or wrong geometry.rope_mscale must fail closed.
        let mut bad_geom = entry.clone();
        bad_geom["geometry"].as_object_mut().unwrap().remove("rope_mscale");
        assert!(validate_entry(&spec_from_entry(&bad_geom), &bad_geom).is_err(), "{}", spec.name);
    }

    // Non-RoPE Ling3 MLA programs must stay unchanged and refuse any stray rope_mscale scalar.
    let (_, dense_dec) = dense_mla_fixture(64, MlaKvLayout::Fp8, LingMlaMode::Decode, 128, MAX_CONTEXT, false);
    let (_, dense_ext) = dense_mla_fixture(64, MlaKvLayout::Fp8, LingMlaMode::Extend, 4096, MAX_CONTEXT, false);
    let (_, uv_dec) = uv_fixture(64, LingBatchedMode::Decode, false, false);
    let (_, guv_dec) = uv_fixture(64, LingBatchedMode::Decode, true, false);
    for non_rope in [dense_dec, dense_ext, uv_dec, guv_dec] {
        validate_entry(&spec_from_entry(&non_rope), &non_rope).unwrap();
        let mut stray = non_rope.clone();
        stray["scalars"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name": "rope_mscale", "type": "float32"}));
        assert!(validate_entry(&spec_from_entry(&stray), &stray).is_err());
    }
}

#[test]
fn rope_mscale_ffi_launch_marshals_trailing_f32_bits_and_blocks_invalid_before_launch() {
    #[repr(align(16))]
    struct AlignedWord([u32; 4]);

    let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
    let library = fixture.load().unwrap();

    let (_, rnp_fp8) = rank_norm_pack_fixture(MlaKvLayout::Fp8, false);
    let (_, rnp_fp8_live) = rank_norm_pack_fixture(MlaKvLayout::Fp8, true);
    let (_, rnp_i4m) = rank_norm_pack_fixture(MlaKvLayout::I4m, false);
    let (_, rnp_i4m_live) = rank_norm_pack_fixture(MlaKvLayout::I4m, true);
    let (_, bms_lat) = bms_latent_fixture(false);
    let (_, bms_lat_live) = bms_latent_fixture(true);
    let (_, q_abs) = q_absorb_fixture(64, LingBatchedMode::Decode, false);
    let (_, q_abs_live) = q_absorb_fixture(64, LingBatchedMode::Decode, true);

    let entries = vec![
        rnp_fp8,
        rnp_fp8_live,
        rnp_i4m,
        rnp_i4m_live,
        bms_lat,
        bms_lat_live,
        q_abs,
        q_abs_live,
    ];
    fixture.register_programs(&library, &entries).unwrap();
    const READY: u32 = 0x5660_1337;
    for idx in 0..entries.len() {
        fixture.register_reply(&library, idx as u32, READY, b'r').unwrap();
    }
    let programs = library
        .programs()
        .unwrap()
        .with_manifest_value(json!({"programs": entries}))
        .unwrap();

    let p_rnp_fp8 = LingMlaRankNormPack::bind(&programs, "ling3_mla_rank_norm_pack_fp8").unwrap();
    let p_rnp_fp8_live = LingMlaRankNormPack::bind(&programs, "ling3_mla_rank_norm_pack_fp8_live").unwrap();
    let p_rnp_i4m = LingMlaRankNormPack::bind(&programs, "ling3_mla_rank_norm_pack_i4m").unwrap();
    let p_rnp_i4m_live = LingMlaRankNormPack::bind(&programs, "ling3_mla_rank_norm_pack_i4m_live").unwrap();
    let p_bms_lat = LingMlaBmsLatent::bind(&programs, "ling3_mla_bms_latent").unwrap();
    let p_bms_lat_live = LingMlaBmsLatent::bind(&programs, "ling3_mla_bms_latent_live").unwrap();
    let p_q_abs = LingMlaQAbsorbFp8::bind(&programs, "ling3_mla_q_absorb_fp8_h64_decode").unwrap();
    let p_q_abs_live = LingMlaQAbsorbFp8::bind(&programs, "ling3_mla_q_absorb_fp8_h64_decode_live").unwrap();

    // ptrs[0] is checked by the mock C library (`*(uint32_t *)ptrs[0] == READY`).
    let mut ready_buf = AlignedWord([READY, 0, 0, 0]);
    let ready_ptr: *mut c_void = ready_buf.0.as_mut_ptr().cast();
    let live_rows: u32 = 4;
    let live_ptr: *const u32 = &live_rows;
    let first_buf = |bytes: usize| Buffer {
        ptr: ready_ptr,
        bytes,
        device_id: 0,
        flags: 0,
    };

    let yarn_mscale = 1.1386294_f32;
    let yarn_bits = yarn_mscale.to_bits() as u64;
    let rows = 8usize;

    let make_rnp = |kv: MlaKvLayout, rope_mscale: f32| RankNormPackBatch {
        rows,
        cache_pages: 4,
        rope_mscale,
        qkv_a: first_buf(rows * QKV_A_STRIDE * 2),
        q_norm: make_buf(1, Q_LORA_RANK * 2),
        kv_norm: make_buf(2, KV_LORA_RANK * 2),
        slots: make_buf(3, rows * 8),
        positions: make_buf(4, rows * 24),
        inv_freq: make_buf(5, 32 * 4),
        q_resid: make_buf(6, rows * Q_LORA_RANK * 2),
        kv_cache: make_buf(7, 4 * kv_page_stride_bytes(kv)),
    };
    let make_rnp_bms = |rope_mscale: f32, launch_stride: i64| RankNormPackBmsBatch {
        base: make_rnp(MlaKvLayout::I4m, rope_mscale),
        staging: make_buf(8, 2 * (BMS_STAGING_SLOT_ELEMS as usize) * 2),
        staging_slots: make_buf(9, rows * 4),
        launch_rows: make_buf(10, if launch_stride > 0 { rows * BMS_STAGING_CHANNELS * 2 } else { 0 }),
        staging_slots_count: 2,
        staging_slot_stride: BMS_STAGING_SLOT_ELEMS,
        launch_rows_stride: launch_stride,
    };
    let make_lat = |rope_mscale: f32| BmsLatentBatch {
        rows,
        rope_mscale,
        qkv_a: first_buf(rows * QKV_A_STRIDE * 2),
        q_norm: make_buf(1, Q_LORA_RANK * 2),
        kv_norm: make_buf(2, KV_LORA_RANK * 2),
        positions: make_buf(3, rows * 24),
        inv_freq: make_buf(4, 32 * 4),
        q_resid: make_buf(5, rows * Q_LORA_RANK * 2),
        latent: make_buf(6, rows * KV_LORA_RANK * 2),
        rope: make_buf(7, rows * QK_ROPE_DIM * 2),
    };
    let make_qa = |rope_mscale: f32| QAbsorbFp8Batch {
        rows,
        rope_mscale,
        q_raw: first_buf(rows * 64 * 192 * 2),
        w_uk: make_buf(1, 64 * 512 * 128),
        s_uk: make_buf(2, 64 * 512 * 2 * 4),
        positions: make_buf(3, rows * 24),
        inv_freq: make_buf(4, 32 * 4),
        query: make_buf(5, rows * 64 * 576 * 2),
    };

    fixture.record_program_launches(&library).unwrap();
    unsafe {
        p_rnp_fp8.launch(make_rnp(MlaKvLayout::Fp8, yarn_mscale), std::ptr::null_mut()).unwrap();
        p_rnp_fp8_live.launch_live(make_rnp(MlaKvLayout::Fp8, 1.0), live_ptr, std::ptr::null_mut()).unwrap();
        p_rnp_i4m.launch_bms(make_rnp_bms(yarn_mscale, BMS_STAGING_CHANNELS as i64), std::ptr::null_mut()).unwrap();
        p_rnp_i4m_live.launch_bms_live(make_rnp_bms(f32::MIN_POSITIVE, 0), live_ptr, std::ptr::null_mut()).unwrap();
        p_bms_lat.launch(make_lat(yarn_mscale), std::ptr::null_mut()).unwrap();
        p_bms_lat_live.launch_live(make_lat(4.0), live_ptr, std::ptr::null_mut()).unwrap();
        p_q_abs.launch(make_qa(yarn_mscale), std::ptr::null_mut()).unwrap();
        p_q_abs_live.launch_live(make_qa(1.0), live_ptr, std::ptr::null_mut()).unwrap();
    }
    let launches = fixture.program_launches(&library).unwrap();
    assert_eq!(launches.len(), 8);
    assert_eq!(launches[0].scalars, vec![rows as u64, yarn_bits]);
    assert_eq!(launches[1].scalars, vec![rows as u64, 1.0_f32.to_bits() as u64]);
    assert_eq!(
        launches[2].scalars,
        vec![rows as u64, BMS_STAGING_SLOT_ELEMS as u64, BMS_STAGING_CHANNELS as u64, yarn_bits]
    );
    assert_eq!(
        launches[3].scalars,
        vec![rows as u64, BMS_STAGING_SLOT_ELEMS as u64, 0, f32::MIN_POSITIVE.to_bits() as u64]
    );
    assert_eq!(launches[4].scalars, vec![rows as u64, yarn_bits]);
    assert_eq!(launches[5].scalars, vec![rows as u64, 4.0_f32.to_bits() as u64]);
    assert_eq!(launches[6].scalars, vec![rows as u64, yarn_bits]);
    assert_eq!(launches[7].scalars, vec![rows as u64, 1.0_f32.to_bits() as u64]);

    // Invalid rope_mscale must fail closed BEFORE reaching C FFI (zero recorded launches).
    fixture.record_program_launches(&library).unwrap();
    for bad in [0.0_f32, -1.0, f32::MIN_POSITIVE / 2.0, f32::NAN, f32::INFINITY, 4.0001] {
        unsafe {
            assert!(matches!(
                p_rnp_fp8.launch(make_rnp(MlaKvLayout::Fp8, bad), std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_rnp_fp8_live.launch_live(make_rnp(MlaKvLayout::Fp8, bad), live_ptr, std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_rnp_i4m.launch_bms(make_rnp_bms(bad, BMS_STAGING_CHANNELS as i64), std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_rnp_i4m_live.launch_bms_live(make_rnp_bms(bad, 0), live_ptr, std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_bms_lat.launch(make_lat(bad), std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_bms_lat_live.launch_live(make_lat(bad), live_ptr, std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_q_abs.launch(make_qa(bad), std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
            assert!(matches!(
                p_q_abs_live.launch_live(make_qa(bad), live_ptr, std::ptr::null_mut()),
                Err(LingMlaError::InvalidRopeMscale { .. })
            ));
        }
    }
    assert!(fixture.program_launches(&library).unwrap().is_empty());
}
