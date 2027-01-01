//! Focused CPU behavioral, admission, guard, failure, and lifecycle unit tests for
//! DeepSeek-V4.1-Flash (`#1579`) thin FITQ 2.0 expert paging (`EXPERT_SWAP_BOUNDARY=off|static|on`).
//!
//! Live GPU graph-vs-eager parity and live GPU `other_bytes == 0` reconciliation are tracked
//! separately in `#1580`.

use super::{admission, fitq2_rtx, scheduler};
use crate::{
    cli::{Cli, Commands, NativeServeArgs},
    families::deepseek_v41::{
        v41_attention_binding::QueryBinding,
        v41_backbone_router::{test_decode_router_output, ExpertRow},
        v41_backbone_shared::test_shared_output,
        v41_experts::{
            coordinator::{NativeTp4Wave, V41Link},
            local::LocalExpertWave,
        },
        v41_target_pass::begin_online_step_or_terminate,
    },
    shared::{
        experts::{
            cache::{
                fitq2_spark_share_bytes_for_rank, ExpertCodePair, ExpertPullClient,
                Fitq2RepackPlan, Fitq2TargetGeometry, MasterLayerInit, MasterResidentTable,
                OnlinePolicyConfig, OnlineSwapCoordinator, PartialExpertCache, PullTransportClient, RepackDestOwner,
                RepackExecutor, RepackStartError, RouteDeltaBatch, SwapEpoch,
            },
            exl3::fitq2::residency_for_fitq2_layer,
            pull::{Board, ExpertKey, Failure, PullError, Share, State, Ticket},
            rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs},
        },
        memory::{device::Device, DeviceAllocation, TEST},
        serve::lanes,
        spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
    },
};
use anyhow::{ensure, Context, Result};
use clap::Parser;
use cuteafd_core::{
    expert_cache::{
        ExpertSwapBoundary, SparkPoolMode, StartupFillBudget, OWNER_LANE_META,
        OWNER_LANE_META_STAGE, OWNER_PULL_AREA, OWNER_PULL_WORDS, OWNER_SPLIT_WORK,
        V1_MAX_LOCAL_SLOTS_PER_LAYER,
    },
    remote_arena::{
        EngramColumnMap, EngramPlacementMode, HostCachePlacementMode, REMOTE_ARENA_DMABUF_ALIGN,
    },
    unqualified_work::UNQUALIFIED_WORK_MARKER,
    ExpertGeometry,
};
use cuteafd_ffi::{
    expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer,
};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::{
    self as v41_placement,
    expert_cache::{
        v41_fitq2_partial_workspace_requests, v41_plan_balanced_partial_fill, V41_EXPERTS,
        V41_FP8_K32_ROW_BYTES, V41_HIDDEN, V41_INTERMEDIATE, V41_ROUTED_LAYERS, V41_TOPK,
    },
    owners::FitqDecode,
};
use cuteafd_loader_io::formats::fitq2::{
    fixture::{generate_sparse_checkpoint, FixtureLinearSpec},
    slots::SlotClass,
};
use cuteafd_loader_placement::{
    families::deepseek_v41::v41_catalog::fitq2::{open_routed_catalog, routed_view},
    formats::fitq2::{
        plan_partial_routed_layer_staging, rank_arena_layout, ExpertTileOrder,
    },
    placement::{
        expert_cache::{
            Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission, Fitq2SplitWorkSizing,
            OnlinePullPlanSizing, PartialCacheFallback,
        },
        fitq2_admission::rising,
        saved_use::SavedUse,
    },
    plan::{
        checkpoint::CheckpointView,
        fitq_decode::{Decode, RoutedPrograms},
        fitq_prefill::Policy,
    },
    V41Exl3Layer,
};
use cuteafd_transport::{
    ExpertV2SourceKind, EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

fn parse_serve_args(extra: &[&str]) -> Result<NativeServeArgs> {
    let mut argv = vec![
        "cuteafd",
        "serve-native",
        "--snapshot",
        "/tmp/v41-snap",
        "--native-lib",
        "/tmp/libcuteafd_native.so",
        "--peers",
        "10.55.0.1:19441,10.55.0.2:19441",
    ];
    argv.extend_from_slice(extra);
    let Commands::ServeNative(args) = Cli::try_parse_from(argv)?.command else {
        anyhow::bail!("expected serve-native");
    };
    Ok(args)
}

/// Build a routed-only sparse V4.1 FITQ 2.0 checkpoint (all 40 layers x 384 experts, `SlotClass::M`).
fn write_sparse_v41_routed_fitq2(snap: &Path) -> Result<()> {
    std::fs::create_dir_all(snap)?;
    let mut signs = Vec::with_capacity(V41_ROUTED_LAYERS * (1 + V41_EXPERTS));
    let mut linears = Vec::with_capacity(V41_ROUTED_LAYERS * V41_EXPERTS * 2);
    for layer in 0..V41_ROUTED_LAYERS {
        let in_sign = format!("L{layer}.in.ffn");
        signs.push((in_sign.clone(), V41_HIDDEN, layer as i64, 0usize));
        for expert in 0..V41_EXPERTS {
            let down_sign = format!("L{layer}.in.e{expert}.down");
            signs.push((down_sign.clone(), V41_INTERMEDIATE, layer as i64, 0usize));
            let code = if (layer + expert) % 2 == 0 {
                "fq2"
            } else {
                "fq2p5"
            };
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.{layer}.ffn.experts.{expert}.gate_up"),
                layer: layer as i64,
                role: "expert".into(),
                shape: [V41_INTERMEDIATE * 2, V41_HIDDEN],
                code: code.into(),
                sign_in: in_sign.clone(),
                shard: 0,
            });
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.{layer}.ffn.experts.{expert}.down"),
                layer: layer as i64,
                role: "expert".into(),
                shape: [V41_HIDDEN, V41_INTERMEDIATE],
                code: code.into(),
                sign_in: down_sign,
                shard: 0,
            });
        }
    }
    let sign_refs: Vec<(&str, usize, i64, usize)> = signs
        .iter()
        .map(|(n, k, l, s)| (n.as_str(), *k, *l, *s))
        .collect();
    generate_sparse_checkpoint(snap, 1, V41_ROUTED_LAYERS, Some(Some(128)), &sign_refs, &linears, &[]);
    let mut config: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
    ))?;
    config["quantization_config"] = serde_json::json!({
        "quant_method": "fitq",
        "format_version": 2,
        "version": "2.0.3",
        "tile_order": "input_major",
        "manifest": "fitq_manifest.json",
    });
    std::fs::write(snap.join("config.json"), serde_json::to_vec(&config)?)?;
    Ok(())
}

struct FullSyntheticV41Fitq2 {
    _dir: tempfile::TempDir,
    snap: PathBuf,
    share: PathBuf,
    manifest: PathBuf,
    package: PathBuf,
}

/// Build a spec-valid, complete sparse V4.1 FITQ 2.0 snapshot containing all 2,416 official
/// non-routed tensors (including FITQ 2.0 `int8row` Engram tables at layers 1 and 14) plus all
/// 30,720 FITQ 2.0 routed expert records (`SlotClass::M`), together with `V41_FP8_AOT.json`,
/// `PROGRAMS.json`, and `exl3/exl3-v41-m-fitq/rtx-tp1/` slot exports.
fn full_synthetic_v41_fitq2() -> &'static FullSyntheticV41Fitq2 {
    static FIXTURE: OnceLock<FullSyntheticV41Fitq2> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        use serde_json::{json, Value};
        use std::io::Write;

        let dir = tempfile::tempdir().expect("tempdir");
        let snap = dir.path().join("snap");
        std::fs::create_dir_all(&snap).expect("mkdir snap");

        let mut config: Value = serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        ))
        .expect("official v41 config");
        config["quantization_config"] = json!({
            "quant_method": "fitq",
            "format_version": 2,
            "version": "2.0.3",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        });
        std::fs::write(
            snap.join("config.json"),
            serde_json::to_vec(&config).expect("config json"),
        )
        .expect("write config.json");

        let templates: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-tensors.json"
        ))
        .expect("official v41 tensors");

        // Build one sparse safetensors shard containing all logical physical parts.
        let shard_name = "model.safetensors";
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".into(),
            json!({
                "format": "fitq",
                "version": "2.0.3",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            }),
        );
        let mut weight_map = serde_json::Map::new();
        let mut tensors_manifest = serde_json::Map::new();
        let mut cursor = 0u64;
        let mut next_part = 0usize;
        let mut next_pad = 0usize;
        // The packages store a draft tensor under its own name; the plan counts the drafter's stages by these names.
        let own_name = std::cell::RefCell::new(None::<String>);
        let mut push_part = |dtype: &str, shape: Vec<usize>, bytes: u64, align256: bool| -> String {
            if (align256 || bytes >= 256) && cursor % 256 != 0 {
                let pad = 256 - (cursor % 256);
                let pad_key = format!("__fitq_pad_{next_pad}");
                next_pad += 1;
                header.insert(
                    pad_key,
                    json!({
                        "dtype": "U8",
                        "shape": [pad],
                        "data_offsets": [cursor, cursor + pad],
                    }),
                );
                cursor += pad;
            }
            let key = own_name.take().unwrap_or_else(|| format!("p{next_part}"));
            next_part += 1;
            let end = cursor + bytes;
            header.insert(
                key.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [cursor, end],
                }),
            );
            weight_map.insert(key.clone(), json!(shard_name));
            cursor = end;
            key
        };

        let dtype_bytes = |dtype: &str| -> u64 {
            match dtype {
                "BF16" | "F16" => 2,
                "F32" | "U32" => 4,
                "I8" | "U8" | "F8_E4M3" | "F8_E8M0" => 1,
                other => panic!("unexpected official dtype {other}"),
            }
        };

        // 1. All 2,416 non-routed, non-scale official tensors.
        for template in templates {
            let mut names = vec![template["pattern"].as_str().unwrap().to_owned()];
            for axis in template["axes"].as_array().unwrap() {
                names = names
                    .into_iter()
                    .flat_map(|name| {
                        axis.as_array()
                            .unwrap()
                            .iter()
                            .map(move |i| name.replacen("{}", &i.to_string(), 1))
                    })
                    .collect();
            }
            let dtype = template["dtype"].as_str().unwrap();
            let shape: Vec<usize> = template["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            let elems: u64 = shape.iter().map(|&d| d as u64).product();
            let bytes = elems * dtype_bytes(dtype);
            for name in names {
                if name.ends_with(".scale")
                    || (name.starts_with("layers.") && name.contains(".ffn.experts."))
                {
                    continue;
                }
                if name.starts_with("mtp.") {
                    own_name.replace(Some(name.clone()));
                }
                if name == "layers.1.engram.embed.weight" || name == "layers.14.engram.embed.weight" {
                    let layer = if name.starts_with("layers.1.") { 1 } else { 14 };
                    let rows = shape[0];
                    let cols = shape[1];
                    let u8_key = push_part("U8", vec![rows, cols], (rows * cols) as u64, true);
                    let scale_key = push_part("F16", vec![rows], (rows * 2) as u64, true);
                    tensors_manifest.insert(
                        name,
                        json!({
                            "kind": "int8row",
                            "layer": layer,
                            "role": "table",
                            "shape": shape,
                            "shard": 0,
                            "parts": { "u8": u8_key, "scale": scale_key },
                        }),
                    );
                } else if dtype == "F8_E4M3" && name.starts_with("layers.") {
                    let layer: i64 = name
                        .strip_prefix("layers.")
                        .and_then(|s| s.split('.').next())
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(-1);
                    let n = shape[0];
                    let k = shape[1];
                    let sign_name = format!("{name}.in_signs");
                    let sign_bits = push_part("U32", vec![k / 32], (k / 8) as u64, true);
                    tensors_manifest.insert(
                        sign_name.clone(),
                        json!({
                            "kind": "signs",
                            "n": k,
                            "block": 128,
                            "shape": [k],
                            "layer": layer,
                            "role": "signs",
                            "shard": 0,
                            "parts": { "bits": sign_bits },
                        }),
                    );
                    let streams_bytes = ((k / 16) * (n / 16) * 48 * 4) as u64;
                    let streams = push_part("U32", vec![k / 16, n / 16, 48], streams_bytes, true);
                    let s_row = push_part("F32", vec![n], (n * 4) as u64, true);
                    let out_signs = push_part("U32", vec![n / 32], (n / 8) as u64, true);
                    tensors_manifest.insert(
                        name,
                        json!({
                            "kind": "packed",
                            "layer": layer,
                            "role": "core",
                            "shape": [n, k],
                            "shard": 0,
                            "parts": {
                                "streams": streams,
                                "s_row": s_row,
                                "out_signs": out_signs,
                            },
                            "rot_in": 128,
                            "rot_out": 128,
                            "sign_in": sign_name,
                            "tile_order": "input_major",
                            "code": "fq6",
                            "effort": "default",
                            "unit": f32::from_bits(0x3d116618u32) as f64,
                        }),
                    );
                } else if dtype == "F8_E4M3" && name.starts_with("mtp.") {
                    let data_key = push_part("BF16", shape.clone(), elems * 2, false);
                    tensors_manifest.insert(
                        name,
                        json!({
                            "kind": "exact",
                            "dtype": "BF16",
                            "layer": -1,
                            "role": "exact",
                            "shape": shape,
                            "shard": 0,
                            "parts": { "data": data_key },
                        }),
                    );
                } else {
                    let data_key = push_part(dtype, shape.clone(), bytes, false);
                    tensors_manifest.insert(
                        name,
                        json!({
                            "kind": "exact",
                            "dtype": dtype,
                            "layer": -1,
                            "role": "exact",
                            "shape": shape,
                            "shard": 0,
                            "parts": { "data": data_key },
                        }),
                    );
                }
            }
        }

        // 2. All 40 layers x 384 routed FITQ 2.0 experts (`fq2` + `fq2p5`, `SlotClass::M`).
        for layer in 0..V41_ROUTED_LAYERS {
            let in_sign = format!("L{layer}.in.ffn");
            let in_bits = push_part("U32", vec![V41_HIDDEN / 32], (V41_HIDDEN / 8) as u64, true);
            tensors_manifest.insert(
                in_sign.clone(),
                json!({
                    "kind": "signs",
                    "n": V41_HIDDEN,
                    "block": 128,
                    "shape": [V41_HIDDEN],
                    "layer": layer,
                    "role": "signs",
                    "shard": 0,
                    "parts": { "bits": in_bits },
                }),
            );
            for expert in 0..V41_EXPERTS {
                let down_sign = format!("L{layer}.in.e{expert}.down");
                let down_bits = push_part(
                    "U32",
                    vec![V41_INTERMEDIATE / 32],
                    (V41_INTERMEDIATE / 8) as u64,
                    true,
                );
                tensors_manifest.insert(
                    down_sign.clone(),
                    json!({
                        "kind": "signs",
                        "n": V41_INTERMEDIATE,
                        "block": 128,
                        "shape": [V41_INTERMEDIATE],
                        "layer": layer,
                        "role": "signs",
                        "shard": 0,
                        "parts": { "bits": down_bits },
                    }),
                );
                let (code_name, words, unit_bits) = if (layer + expert) % 2 == 0 {
                    ("fq2", 16usize, 0x3e004030u32)
                } else {
                    ("fq2p5", 20usize, 0x3e05617au32)
                };
                for (suffix, n, k, sign_ref) in [
                    ("gate_up", V41_INTERMEDIATE * 2, V41_HIDDEN, in_sign.as_str()),
                    ("down", V41_HIDDEN, V41_INTERMEDIATE, down_sign.as_str()),
                ] {
                    let streams_bytes = ((k / 16) * (n / 16) * words * 4) as u64;
                    let streams = push_part("U32", vec![k / 16, n / 16, words], streams_bytes, true);
                    let s_row = push_part("F32", vec![n], (n * 4) as u64, true);
                    let out_signs = push_part("U32", vec![n / 32], (n / 8) as u64, true);
                    tensors_manifest.insert(
                        format!("layers.{layer}.ffn.experts.{expert}.{suffix}"),
                        json!({
                            "kind": "packed",
                            "layer": layer,
                            "role": "expert",
                            "shape": [n, k],
                            "shard": 0,
                            "parts": {
                                "streams": streams,
                                "s_row": s_row,
                                "out_signs": out_signs,
                            },
                            "rot_in": 128,
                            "rot_out": 128,
                            "sign_in": sign_ref,
                            "tile_order": "input_major",
                            "code": code_name,
                            "effort": "default",
                            "unit": f32::from_bits(unit_bits) as f64,
                        }),
                    );
                }
            }
        }

        // Write single sparse shard with valid 256-byte-aligned header + 16 KiB-aligned total length.
        let mut pad_bytes = 16384u64;
        let (mut raw_header, data_offset, total_bytes) = loop {
            header.insert(
                "__fitq_shard_pad".into(),
                json!({
                    "dtype": "U8",
                    "shape": [pad_bytes],
                    "data_offsets": [cursor, cursor + pad_bytes],
                }),
            );
            let encoded = serde_json::to_vec(&Value::Object(header.clone())).expect("padded header");
            let offset = (encoded.len() + 8).next_multiple_of(256);
            let rem = (offset as u64 + cursor) % 16384;
            let needed = if rem == 0 { 16384 } else { 16384 - rem };
            if needed == pad_bytes {
                break (encoded, offset, offset as u64 + cursor + needed);
            }
            pad_bytes = needed;
        };
        raw_header.resize(data_offset - 8, b' ');
        {
            let mut f = std::fs::File::create(snap.join(shard_name)).expect("create shard");
            f.write_all(&(raw_header.len() as u64).to_le_bytes())
                .expect("write header len");
            f.write_all(&raw_header).expect("write header");
            f.set_len(total_bytes).expect("set_len sparse shard");
        }

        let manifest_json = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0.3",
                "partial": null,
                "a8_block_size": 128,
                "names": {
                    "embedding": "embed.weight",
                    "head": "head.weight",
                    "layers": "layers",
                    "experts": "experts",
                },
                "shards": [{
                    "file": shard_name,
                    "bytes": total_bytes,
                    "data_offset": data_offset,
                    "sha256": "0".repeat(64),
                }],
                "weights_sha256": "synthetic-v41-fitq2-parity",
            },
            "tensors": tensors_manifest,
        });
        std::fs::write(
            snap.join("fitq_manifest.json"),
            serde_json::to_vec(&manifest_json).expect("fitq_manifest"),
        )
        .expect("write fitq_manifest");
        std::fs::write(
            snap.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({"metadata": {}, "weight_map": weight_map}))
                .expect("index json"),
        )
        .expect("write index.json");

        // Write V41_FP8_AOT.json, PROGRAMS.json (including dense_trellis_k6 fitq_q4k6 policies for
        // the 9 V4.1 dense core shapes), and SlotClass::M rtx-tp1 slot exports.
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        {
            let mut doc: Value =
                serde_json::from_slice(&std::fs::read(&manifest).expect("read PROGRAMS.json"))
                    .expect("parse PROGRAMS.json");
            let shapes: &[(usize, usize, usize)] = &[
                (5120, 512, 1),
                (4096, 1024, 1),
                (8192, 5120, 1),
                (5120, 1280, 1),
                (1280, 32768, 1),
                (5120, 2304, 1),
                (2304, 5120, 1),
                (6144, 25600, 1),
                (1280, 4096, 1),
            ];
            let scalars = |count: usize| (0..count).map(|_| json!({"type": "int32"})).collect::<Vec<_>>();
            let pointers = |names: &[&str]| names.iter().map(|n| json!({"name": n})).collect::<Vec<_>>();
            let mut policies = Vec::new();
            let mut entries = BTreeMap::new();
            for &(k, n, side) in shapes {
                let input = format!("trellis_input_k{k}_bf16");
                let core = format!("trellis_k{k}_n{n}_s{side}_fitq_q4k6_k6");
                let output = format!("trellis_output_n{n}_bf16");
                policies.push(json!({
                    "shape": core,
                    "input_features": k,
                    "output_features": n,
                    "sharded_side": side,
                    "bits": 6,
                    "codebook": "fitq_q4k6",
                    "native_program": core,
                    "native_input": input,
                    "output_program": output,
                }));
                entries.insert(
                    input,
                    json!({
                        "scalars": scalars(2),
                        "pointers": pointers(&["input", "suh", "rotated", "input_block_scales"]),
                        "geometry": {
                            "features": k,
                            "input_dtype": "bf16",
                            "output_dtype": "bf16",
                            "k_order": "fitq2",
                            "max_rows": 4096,
                        },
                        "scratch_bytes_at_capacity": {},
                    }),
                );
                entries.insert(
                    output,
                    json!({
                        "scalars": scalars(2),
                        "pointers": pointers(&["input", "svh", "output"]),
                        "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096},
                        "scratch_bytes_at_capacity": {},
                    }),
                );
                entries.insert(
                    core,
                    json!({
                        "scalars": scalars(3),
                        "pointers": pointers(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                        "geometry": {
                            "abi_version": 1,
                            "fitq_abi": 1,
                            "input_features": k,
                            "output_features": n,
                            "input_dtype": "bf16",
                            "bits": 6,
                            "codebook": "fitq_q4k6",
                            "sharded_side": side,
                            "rotation_count": 1,
                            "max_rows": 4096,
                            "split_k_blocks": 8,
                            "splits": k.div_ceil(1024),
                            "ctas_per_sm": 4,
                        },
                        "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
                    }),
                );
            }
            doc["families"] = json!({
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "fitq_abi": 1,
                    "row_policies": policies,
                    "v41_programs": [],
                }
            });
            let list = doc["programs"].as_array_mut().expect("programs array");
            for (name, mut entry) in entries {
                entry["name"] = json!(format!("dense_trellis_k6_{name}"));
                entry["capacity_rows"] = json!(4096);
                list.push(entry);
            }
            std::fs::write(&manifest, serde_json::to_vec(&doc).expect("encode PROGRAMS.json"))
                .expect("write PROGRAMS.json");
        }
        let share = manifest.parent().expect("share dir").to_path_buf();
        let package_name =
            cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu());
        let package = share.join("exl3").join(&package_name).join("rtx-tp1");
        for routed in [
            RoutedPrograms {
                prefill: Policy::Int8,
                decode: Policy::Exact,
                c6_decode: false,
            },
            Policy::Exact.into(),
        ] {
            write_slot_programs(
                &package,
                ExpertGeometry::DEEPSEEK_V41,
                1,
                SlotClass::M,
                ExpertTileOrder::InputMajor,
                routed,
                false,
                2752,
            )
            .expect("write slot programs");
        }

        FullSyntheticV41Fitq2 {
            _dir: dir,
            snap,
            share,
            manifest,
            package,
        }
    })
}

/// Sparks of the harness.
pub(super) const SPARKS: usize = 4;

/// Build a lightweight 3-layer partial cache (layer 0 whole-pinned, layer 1 partial `0..8`,
/// layer 2 partial `10..18`) mounted onto a real CPU `Fixture` + `LocalExpertWave` +
/// `PartialExpertCache` + `MockExchange`-backed `NativeTp4Wave`.
pub(super) struct PartialDecodeHarness<'a> {
    _dir: tempfile::TempDir,
    pub(super) _modules: Vec<cuteafd_ffi::NativeLibrary>,
    pub(super) wave: NativeTp4Wave<'a>,
    _cache: Fitq2PartialCacheAdmission,
    decode_rows: usize,
    layer1_hot: BTreeSet<u32>,
    layer2_hot: BTreeSet<u32>,
    _drop_log: Arc<Mutex<Vec<&'static str>>>,
}

struct DropRecorder {
    label: &'static str,
    log: Arc<Mutex<Vec<&'static str>>>,
}
impl Drop for DropRecorder {
    fn drop(&mut self) {
        self.log.lock().unwrap().push(self.label);
    }
}

pub(super) fn build_partial_decode_harness<'a>(
    library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    programs: &'a cuteafd_ffi::programs::Programs<'a>,
    boundary: ExpertSwapBoundary,
    decode_rows: usize,
    drop_log: Arc<Mutex<Vec<&'static str>>>,
    saved_use: Option<Arc<SavedUse>>,
) -> Result<PartialDecodeHarness<'a>> {
    build_partial_decode_harness_with(library, programs, boundary, decode_rows, drop_log, saved_use, |_| Ok(()), |_, _| Ok(None))
}

/// [`build_partial_decode_harness`] over the checkpoint that `prepare` wrote on, with the pull client of `pull` in place of
/// an attach to Sparks. `pull` gets the checkpoint and the bytes of the card's pull area.
pub(super) fn build_partial_decode_harness_with<'a>(
    library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    programs: &'a cuteafd_ffi::programs::Programs<'a>,
    boundary: ExpertSwapBoundary,
    decode_rows: usize,
    drop_log: Arc<Mutex<Vec<&'static str>>>,
    saved_use: Option<Arc<SavedUse>>,
    prepare: impl FnOnce(&Path) -> Result<()>,
    pull: impl FnOnce(&CheckpointView, usize) -> Result<Option<PullTransportClient<'a>>>,
) -> Result<PartialDecodeHarness<'a>> {
    let dir = tempfile::tempdir()?;
    let snap = dir.path().join("snap");
    write_sparse_v41_routed_fitq2(&snap)?;
    prepare(&snap)?;
    let view = routed_view(&snap)?;
    let catalog = open_routed_catalog(view)?;
    let view_ref = catalog.selected_view().context("selected_view")?;

    let package_name =
        cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu());
    let package = dir.path().join("exl3").join(&package_name).join("rtx-tp1");
    let routed = RoutedPrograms {
        prefill: Policy::Exact,
        decode: Policy::Exact,
        c6_decode: false,
    };
    write_slot_programs(
        &package,
        ExpertGeometry::DEEPSEEK_V41,
        1,
        SlotClass::M,
        ExpertTileOrder::InputMajor,
        routed,
        false,
        decode_rows,
    )?;
    let caps = routed.capacities(
        cuteafd_core::Exl3RowPolicy::for_geometry(ExpertGeometry::DEEPSEEK_V41),
        decode_rows,
    )?;
    let dirs: Vec<PathBuf> = caps
        .iter()
        .map(|&c| package.join(routed.export(c)))
        .collect();
    let cpu_modules =
        install_cpu_slot_modules(&dirs, ExpertGeometry::DEEPSEEK_V41, 1, SlotClass::M, 4)?;

    // Layer 0 acts as whole-pinned local-only; layer 1 and layer 2 are partial with disjoint sets
    // (6 `fq2` + 6 `fq2p5` experts each so `on` mode unmaps `k_stage = 2` per tier = 4 experts,
    // leaving 8 hot experts per partial layer).
    let layer0_res: Vec<usize> = (0..6).collect();
    let layer1_res: Vec<usize> = (0..12).collect();
    let layer2_res: Vec<usize> = (10..22).collect();
    let stage = |layer: usize, res: &[usize]| {
        plan_partial_routed_layer_staging(
            view_ref,
            &format!("layers.{layer}.ffn"),
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
            res,
        )
    };
    let rtx_layers = vec![
        (0usize, stage(0, &layer0_res)?),
        (1usize, stage(1, &layer1_res)?),
        (2usize, stage(2, &layer2_res)?),
    ];
    let partial_layer_ids = vec![1usize, 2usize];
    let arena_layout = rank_arena_layout(0, "fitq2", &rising(&rtx_layers))?;
    let split = Fitq2SplitWorkSizing::compute(
        decode_rows,
        V41_HIDDEN,
        V41_TOPK,
        V41_EXPERTS,
        partial_layer_ids.len(),
    )?;
    let online = if boundary.is_online() {
        let sizing = OnlinePullPlanSizing::compute(
            view_ref,
            V41_HIDDEN,
            V41_INTERMEDIATE,
            V41_EXPERTS,
            true,
            SPARKS,
            partial_layer_ids.len(),
        )?;
        let mut expert_codes = BTreeMap::new();
        for &layer in &partial_layer_ids {
            let codes: Vec<(u32, u32)> = (0..V41_EXPERTS)
                .map(|e| {
                    if (layer + e) % 2 == 0 {
                        (2020, 2020)
                    } else {
                        (10325, 10325)
                    }
                })
                .collect();
            expert_codes.insert(layer, codes);
        }
        Some(Fitq2OnlineCacheAdmission {
            sizing,
            expert_codes,
            start: Default::default(),
        })
    } else {
        None
    };

    let (plan, _, _) = v41_plan_balanced_partial_fill(
        view_ref,
        &BTreeSet::from([0usize]),
        &StartupFillBudget {
            boundary,
            cache_bytes: 512 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        },
        false,
        None,
    )?;

    let per_decode = LocalExpertWave::exl3_device_bytes(&package, decode_rows as u32, routed)?;
    let out_bytes = (decode_rows * V41_HIDDEN * 2) as u64;
    let scratch_bytes = (per_decode as u64) - out_bytes;
    let cache = Fitq2PartialCacheAdmission {
        plan,
        rtx_layers,
        partial_layer_ids,
        arena_layout,
        card1: None,
        spark_pool_mode: SparkPoolMode::Complete,
        workspace_rows: decode_rows,
        card_workspace: [scratch_bytes, out_bytes],
        card_scratch: vec![scratch_bytes],
        split,
        online,
        saved_use,
        reference_off_onboard_layers: 0,
        reference_off_arena_bytes: 0,
    };

    let device = Device {
        library: library.as_ref(),
        id: 0,
    };
    let cards = fitq2_rtx::Cards::check_partial(&catalog, &package, 0, &cache, routed)?;
    let [weights] = cards.load([device], None)?;
    let local_wave =
        LocalExpertWave::new_exl3(&weights, &package, decode_rows as u32, per_decode, None)?;

    let mut wave = NativeTp4Wave::unlinked(library.as_ref(), decode_rows as u32)?;
    wave.install_local(local_wave)?;
    let weights_owner = wave.local_immutable_exl3_weights()?;
    let dest_owners: Vec<Box<dyn RepackDestOwner + 'a>> = vec![
        Box::new(weights_owner),
        Box::new(DropRecorder {
            label: "partial_dest_owner",
            log: Arc::clone(&drop_log),
        }),
    ];
    let area = cache.online.as_ref().map_or(Ok(0), |online| -> Result<usize> {
        Ok(usize::try_from(online.sizing.card_pull(0)?.pull_area_logical_bytes)?)
    })?;
    let partial = match pull(view_ref, area)? {
        Some(client) => PartialExpertCache::new_with_pull_for_test(
            "DeepSeek-V4.1-Flash",
            library,
            &[device],
            V41_EXPERTS,
            decode_rows,
            &cache,
            client,
            |_, layer_id| wave.local_fitq2_swap_target(layer_id),
            vec![dest_owners],
        )?,
        None => PartialExpertCache::new(
            "DeepSeek-V4.1-Flash",
            library,
            device,
            V41_EXPERTS,
            decode_rows,
            &cache,
            &[],
            |layer_id| wave.local_fitq2_swap_target(layer_id),
            dest_owners,
        )?,
    };
    assert_eq!(partial.has_online(), boundary.is_online());
    let observer = partial.observer();

    let reduce = bind_reply_reduce(programs)?;
    let mock = MockExchange::new_observed(
        library,
        0,
        2,
        decode_rows,
        V41_HIDDEN * 2,
        V41_TOPK,
        V41_FP8_K32_ROW_BYTES as usize,
        true,
        false,
        Some(reduce),
        observer,
    )?;
    // Compute exact effective hot sets from the installed GPU bitsets and cross-check against
    // `ExpertMapState` (`card == host`) in `on` mode so `k_stage` unmapping is verified verbatim.
    let k_stage = cache.online.as_ref().map_or(0, |o| o.sizing.k_stage);
    let bitset_buf = partial.bitsets().buffer;
    let mut bitset_raw = vec![0u8; bitset_buf.bytes];
    library.copy_d2h_quiescent(&mut bitset_raw, bitset_buf)?;
    let words_per_layer = cuteafd_core::expert_cache::resident_bitset_words(V41_EXPERTS);
    let decode_layer_hot = |layer_id: usize, orig: &[usize]| -> Result<BTreeSet<u32>> {
        let &(offset, skip_spark) = partial
            .layers()
            .get(&layer_id)
            .with_context(|| format!("missing partial layer {layer_id}"))?;
        ensure!(!skip_spark, "partial layer {layer_id} must not set skip_spark");
        let slice = &bitset_raw[offset..offset + words_per_layer * 8];
        let mut hot = BTreeSet::new();
        for eid in 0..V41_EXPERTS {
            let word = u64::from_le_bytes(
                slice[(eid / 64) * 8..(eid / 64 + 1) * 8]
                    .try_into()
                    .unwrap(),
            );
            if ((word >> (eid % 64)) & 1) == 1 {
                hot.insert(eid as u32);
            }
        }
        let orig_set: BTreeSet<u32> = orig.iter().map(|&e| e as u32).collect();
        // Each layer stages two active tiers (`fq2` + `fq2p5`), so `MasterResidentTable` unmaps
        // `k_stage` highest-ID experts per active tier (`2 * k_stage` total).
        let expected_unmapped = k_stage * 2;
        ensure!(
            hot.is_subset(&orig_set) && hot.len() + expected_unmapped == orig_set.len(),
            "layer {layer_id}: hot set {hot:?} must unmap exactly {expected_unmapped} experts from {orig_set:?}"
        );
        Ok(hot)
    };
    let layer1_hot = decode_layer_hot(1, &layer1_res)?;
    let layer2_hot = decode_layer_hot(2, &layer2_res)?;
    if boundary.is_online() {
        let map = partial
            .map_state(true)?
            .context("on mode must expose post-k_stage ExpertMapState")?;
        ensure!(
            map.card == map.host,
            "initial post-k_stage GPU bitsets must match MasterResidentTable host digest"
        );
    }

    let link = V41Link::from_mock(mock, 0, decode_rows as u32, SPARKS);
    wave.restore_link(Some(link))?;
    wave.install_partial_cache(partial, BTreeSet::from([0usize]))?;

    Ok(PartialDecodeHarness {
        _dir: dir,
        _modules: cpu_modules,
        wave,
        _cache: cache,
        decode_rows,
        layer1_hot,
        layer2_hot,
        _drop_log: drop_log,
    })
}

#[test]
fn cli_expert_swap_boundary_defaults_off_parses_modes_and_rejects_invalid_or_duplicate_json(
) -> Result<()> {
    let default_args = parse_serve_args(&[])?;
    assert_eq!(default_args.expert_swap_boundary, ExpertSwapBoundary::Off);
    assert!(default_args.expert_static_budget_bytes.is_none());
    assert!(default_args.expert_static_ranking_json.is_none());
    let opts = default_args.expert_swap_options()?;
    assert_eq!(opts.boundary, ExpertSwapBoundary::Off);
    assert!(opts.budget_bytes.is_none() && opts.ranking.is_none());

    for (raw, expected) in [
        ("off", ExpertSwapBoundary::Off),
        ("static", ExpertSwapBoundary::Static),
        ("on", ExpertSwapBoundary::On),
    ] {
        let args = parse_serve_args(&["--expert-swap-boundary", raw])?;
        assert_eq!(args.expert_swap_boundary, expected);
    }

    for bad in ["true", "auto", "dynamic", "partial"] {
        assert!(
            parse_serve_args(&["--expert-swap-boundary", bad]).is_err(),
            "expected {bad:?} to fail closed"
        );
    }

    let dir = tempfile::tempdir()?;
    let dup = dir.path().join("dup.json");
    std::fs::write(&dup, r#"{"2":[0,1],"2":[2,3]}"#)?;
    let dup_args = parse_serve_args(&[
        "--expert-swap-boundary",
        "static",
        "--expert-static-ranking-json",
        dup.to_str().context("dup path")?,
    ])?;
    assert!(dup_args.expert_swap_options().is_err());

    let alias = dir.path().join("alias.json");
    std::fs::write(&alias, r#"{"1":[0,1],"01":[2,3]}"#)?;
    let alias_args = parse_serve_args(&[
        "--expert-swap-boundary",
        "on",
        "--expert-static-ranking-json",
        alias.to_str().context("alias path")?,
    ])?;
    assert!(alias_args.expert_swap_options().is_err());

    let good = dir.path().join("good.json");
    std::fs::write(&good, r#"{"0":[7,3,1],"20":[9,8]}"#)?;
    let good_args = parse_serve_args(&[
        "--expert-swap-boundary",
        "static",
        "--expert-static-budget-bytes",
        "4294967296",
        "--expert-static-ranking-json",
        good.to_str().context("good path")?,
    ])?;
    let parsed = good_args.expert_swap_options()?;
    assert_eq!(parsed.boundary, ExpertSwapBoundary::Static);
    assert_eq!(parsed.budget_bytes, Some(4_294_967_296));
    let ranking = parsed.ranking.expect("ranking loaded");
    assert_eq!(ranking[&0], vec![7, 3, 1]);
    assert_eq!(ranking[&20], vec![9, 8]);
    Ok(())
}

#[test]
fn prepare_preweight_fails_closed_for_non_fitq2_and_unsupported_topologies() -> Result<()> {
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let snap = tempfile::tempdir()?;
    cuteafd_loader_placement::plan::testing::write_v41_snapshot(snap.path());
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(snap.path())?;
    assert!(catalog.fitq2().is_none());

    let native_lib = library.artifact_root().join("libcuteafd_native.so");
    let snap_s = snap.path().to_str().context("snap")?;
    let lib_s = native_lib.to_str().context("lib")?;

    for mode in ["static", "on"] {
        let Commands::ServeNative(args) = Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            snap_s,
            "--native-lib",
            lib_s,
            "--peers",
            "10.55.0.1:19441",
            "--expert-swap-boundary",
            mode,
        ])?
        .command
        else {
            anyhow::bail!("expected serve-native");
        };
        let err = admission::prepare_preweight(&library, &catalog, &args)
            .err()
            .context("non-FITQ2 checkpoint must fail closed")?;
        assert!(err.to_string().contains("FITQ 2.0"), "{err:#}");
    }

    let Commands::ServeNative(args) = Cli::try_parse_from([
        "cuteafd",
        "serve-native",
        "--snapshot",
        snap_s,
        "--native-lib",
        lib_s,
        "--peers",
        "10.55.0.1:19441",
        "--expert-swap-boundary",
        "off",
        "--expert-static-budget-bytes",
        "1073741824",
    ])?
    .command
    else {
        anyhow::bail!("expected serve-native");
    };
    let err = admission::prepare_preweight(&library, &catalog, &args)
        .err()
        .context("off + budget override must fail closed")?;
    assert!(
        err.to_string().contains("EXPERT_SWAP_BOUNDARY=static or on"),
        "{err:#}"
    );
    Ok(())
}

#[test]
fn partial_workspace_requests_match_local_expert_wave_for_both_exact_and_int8_policies(
) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let snap = dir.path().join("snap");
    let share = dir.path().join("share");
    std::fs::create_dir_all(&share)?;
    let manifest = share.join("PROGRAMS.json");
    std::fs::write(&manifest, "{}")?;
    write_sparse_v41_routed_fitq2(&snap)?;
    let catalog = open_routed_catalog(routed_view(&snap)?)?;

    let package_name =
        cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu());
    let package = share.join("exl3").join(&package_name).join("rtx-tp1");

    for (prefill_policy, decode_policy) in [
        (Policy::Exact, Policy::Exact),
        (Policy::Int8, Policy::Exact),
        (Policy::Int8, Policy::Int8),
    ] {
        let routed = RoutedPrograms {
            prefill: prefill_policy,
            decode: decode_policy,
            c6_decode: false,
        };
        write_slot_programs(
            &package,
            ExpertGeometry::DEEPSEEK_V41,
            1,
            SlotClass::M,
            ExpertTileOrder::InputMajor,
            routed,
            false,
            2048,
        )?;
        let decode_plan = FitqDecode::routed_only(Decode {
            core: Policy::Exact,
            routed: decode_policy,
        });
        let expected_decode = LocalExpertWave::exl3_device_bytes(&package, 64, routed)? as u64;
        let expected_slot = LocalExpertWave::exl3_device_bytes(&package, 2048, routed)? as u64;

        let ([s0, o0], reqs0, a8_0) = v41_fitq2_partial_workspace_requests(
            &catalog,
            &manifest,
            2048,
            3,
            64,
            0,
            prefill_policy,
            &decode_plan,
        )?;
        assert_eq!(s0 + o0, expected_decode);
        assert_eq!(reqs0.iter().sum::<u64>(), expected_decode);
        assert_eq!(a8_0, routed.staging_policy() == Policy::Int8);

        let ([sp, op], reqsp, a8_p) = v41_fitq2_partial_workspace_requests(
            &catalog,
            &manifest,
            2048,
            3,
            64,
            1,
            prefill_policy,
            &decode_plan,
        )?;
        assert_eq!(sp + op, expected_slot * 3 + expected_decode);
        assert_eq!(reqsp.iter().sum::<u64>(), expected_slot * 3 + expected_decode);
        assert_eq!(a8_p, a8_0);
    }
    Ok(())
}

/// Real behavioral CPU test for V4.1 partial decode waves (`EXPERT_SWAP_BOUNDARY=static|on`):
/// exercises `NativeTp4Wave::dispatch_partial_decode_ffn`, `finish_partial_decode_ffn`,
/// `execute_local_ffn`, `begin_online_step`, and `end_online_step` on CPU with live
/// `cuteafd_split_routes_by_bitset` + `LocalExpertWave` + `PartialExpertCache` + `MockExchange`:
/// - Exact complementarity between GPU `rtx_ids` (`-1` iff cold) and Spark wire `route_masks`
///   across mixed partial layers (disjoint hot sets on layer 1 vs layer 2).
/// - Single-row (`M = 1`), odd tail-row (`M = 5`), and all-hot (`cold_masks == [0, ...]`) waves.
/// - Whole-pinned local-only layer (`has_local_layer(0) == true`) emits ZERO Spark routes and
///   rejects `dispatch_partial_decode_ffn` fail-closed.
/// - Online `k_stage = 2` free-slot unmapping shifts experts 6 & 7 from hot (`static`) to cold (`on`)
///   and delivers route observations to `WaveRouteObserver`.
pub(super) fn build_live_rows_fixture() -> Result<(tempfile::TempDir, Fixture)> {
    let root = cuteafd_core::paths::builds_root().context("CuteAFD builds root unavailable")?;
    std::fs::create_dir_all(&root)?;
    let directory = tempfile::Builder::new()
        .prefix("v41-paging-fixture-")
        .tempdir_in(root)?;
    let fixture = Fixture::build_with_live_rows_in(directory.path())?;
    Ok((directory, fixture))
}

#[test]
fn v41_partial_decode_wave_complementary_masks_tail_one_row_and_all_local() -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let decode_rows = 16usize;

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let (_fixture_dir, fixture) = build_live_rows_fixture()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
        fixture.immediate_copies(&library)?;
        let reduce_entry = reply_reduce_manifest_entry(256);
        let prog_dir = tempfile::tempdir()?;
        let prog_manifest = prog_dir.path().join("PROGRAMS.json");
        std::fs::write(
            &prog_manifest,
            serde_json::to_vec(&serde_json::json!({ "programs": [reduce_entry] }))?,
        )?;
        fixture.register_programs(&library, &[reply_reduce_manifest_entry(256)])?;
        fixture.accept_program_launches(&library)?;
        let programs = library
            .programs()?
            .with_manifest_for_sms(&prog_manifest, 188)?;

        let drop_log = Arc::new(Mutex::new(Vec::new()));
        let usage = tempfile::tempdir()?;
        let found = || SavedUse::for_test(usage.path(), "org/model", &[1, 2], V41_EXPERTS);
        let mut h =
            build_partial_decode_harness(&library, &programs, boundary, decode_rows, drop_log, Some(Arc::new(found())))?;
        // Per layer how many waves used each expert, wherever it was computed.
        let used = std::cell::RefCell::new(BTreeMap::<usize, (f64, Vec<f64>)>::new());

        assert!(h.wave.has_local_layer(0));
        assert!(!h.wave.has_local_layer(1));
        assert!(!h.wave.has_local_layer(2));
        assert_eq!(h.wave.partial_layer_entry(0), None);
        assert_eq!(h.wave.partial_layer_entry(1).map(|(_, skip)| skip), Some(false));
        assert_eq!(h.wave.partial_layer_entry(2).map(|(_, skip)| skip), Some(false));

        let input_buf = DeviceAllocation::new(&library, decode_rows * V41_HIDDEN * 2, TEST)?;
        let wire_buf = DeviceAllocation::new(
            &library,
            decode_rows * V41_FP8_K32_ROW_BYTES as usize,
            TEST,
        )?;
        let ids_buf = DeviceAllocation::new(&library, decode_rows * V41_TOPK * 4, TEST)?;
        let weights_buf = DeviceAllocation::new(&library, decode_rows * V41_TOPK * 4, TEST)?;
        let shared_buf = DeviceAllocation::new(&library, decode_rows * V41_HIDDEN * 2, TEST)?;
        let w_bytes: Vec<u8> = (0..(decode_rows * V41_TOPK))
            .flat_map(|_| (1.0f32 / 6.0).to_le_bytes())
            .collect();
        library.copy_h2d(weights_buf.buffer, &w_bytes)?;

        let run_partial = |wave: &mut NativeTp4Wave<'_>,
                           layer: usize,
                           row_routes: &[[u32; V41_TOPK]],
                           expected_hot: &BTreeSet<u32>,
                           label: &str|
         -> Result<()> {
            let m = row_routes.len();
            {
                let mut used = used.borrow_mut();
                let (waves, uses) = used.entry(layer).or_insert_with(|| (0.0, vec![0.0; V41_EXPERTS]));
                *waves += 1.0;
                for &expert in row_routes.iter().flatten().collect::<BTreeSet<_>>() { uses[expert as usize] += 1.0; }
            }
            let flat_ids: Vec<u32> = row_routes.iter().flatten().copied().collect();
            let ids_bytes: Vec<u8> = flat_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ids_slice = CuteafdDeviceBuffer {
                bytes: m * V41_TOPK * 4,
                ..ids_buf.buffer
            };
            library.copy_h2d(ids_slice, &ids_bytes)?;
            let tokens: Vec<u64> = (0..m as u64).collect();
            let rows: Vec<ExpertRow> = tokens
                .iter()
                .map(|&pos| ExpertRow {
                    request_id: 1,
                    position: pos,
                    kind: ExpertV2SourceKind::Decode,
                })
                .collect();
            let binding = QueryBinding::new(layer)?;
            let routed = test_decode_router_output(
                layer,
                m as u32,
                &tokens,
                CuteafdDeviceBuffer {
                    bytes: m * V41_HIDDEN * 2,
                    ..input_buf.buffer
                },
                CuteafdDeviceBuffer {
                    bytes: m * V41_FP8_K32_ROW_BYTES as usize,
                    ..wire_buf.buffer
                },
                ids_slice,
                CuteafdDeviceBuffer {
                    bytes: m * V41_TOPK * 4,
                    ..weights_buf.buffer
                },
                binding,
            );
            let shared = test_shared_output(
                layer,
                m as u32,
                CuteafdDeviceBuffer {
                    bytes: m * V41_HIDDEN * 2,
                    ..shared_buf.buffer
                },
                binding,
            );

            // SAFETY: live test buffers outlive the synchronized step below.
            let step_token = unsafe { wave.begin_online_step()? };
            let out_bytes = runtime.block_on(async {
                let ticket = unsafe { wave.dispatch_partial_decode_ffn(&routed, 0, &rows)? };
                let out = unsafe {
                    wave.finish_partial_decode_ffn(UsagePhase::Decode, ticket, &routed, &shared)
                        .await?
                };
                Ok::<_, anyhow::Error>(out.values.bytes)
            });
            // SAFETY: always pair `end_online_step` with `begin_online_step`.
            let end_res = unsafe { wave.end_online_step(step_token) };
            let out_bytes = out_bytes.and_then(|b| end_res.map(|()| b))?;
            assert_eq!(out_bytes, m * V41_HIDDEN * 2, "{boundary} {label}: output extent");

            // Read GPU-side `rtx_ids` written by `cuteafd_split_routes_by_bitset`.
            let rtx_ids_buf = CuteafdDeviceBuffer {
                bytes: m * V41_TOPK * 4,
                ..wave.partial_rtx_ids_buffer().context("missing rtx_ids")?
            };
            let mut rtx_raw = vec![0u8; rtx_ids_buf.bytes];
            library.copy_d2h_quiescent(&mut rtx_raw, rtx_ids_buf)?;
            let rtx_ids: Vec<i32> = rtx_raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            // Inspect Spark wire wave captured by MockExchange.
            let captured = wave.mock_take_captured();
            assert_eq!(captured.len(), 1, "{boundary} {label}: expected 1 Spark wave");
            let cap = &captured[0];
            assert_ne!(
                cap.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
                0,
                "{boundary} {label}: partial decode wave must set MASKED_ROUTES flag"
            );
            assert_eq!(cap.header.layer_id, layer as u32);
            let masks = cap
                .route_masks
                .as_ref()
                .context("masked decode wave must carry route_masks")?;
            assert_eq!(masks.len(), m, "{boundary} {label}: cold_masks length");

            // Assert exact complementarity on every (row, slot):
            // local (`rtx_ids != -1`) XOR remote (`(cold_masks[r] >> k) & 1 == 1`),
            // matching `expected_hot` bit-for-bit!
            for (r, slots) in row_routes.iter().enumerate() {
                let mut expected_mask = 0u32;
                for (k, &eid) in slots.iter().enumerate() {
                    let is_hot = expected_hot.contains(&eid);
                    let got_rtx = rtx_ids[r * V41_TOPK + k];
                    let got_cold = ((masks[r] >> k) & 1) == 1;
                    if is_hot {
                        assert_eq!(
                            got_rtx, eid as i32,
                            "{boundary} {label} row={r} slot={k} eid={eid}: hot expert missing from rtx_ids"
                        );
                        assert!(
                            !got_cold,
                            "{boundary} {label} row={r} slot={k} eid={eid}: hot expert leaked to Spark cold mask"
                        );
                    } else {
                        expected_mask |= 1u32 << k;
                        assert_eq!(
                            got_rtx, -1,
                            "{boundary} {label} row={r} slot={k} eid={eid}: cold expert leaked into rtx_ids"
                        );
                        assert!(
                            got_cold,
                            "{boundary} {label} row={r} slot={k} eid={eid}: cold expert missing from Spark cold mask"
                        );
                    }
                }
                assert_eq!(
                    masks[r], expected_mask,
                    "{boundary} {label} row={r}: cold mask mismatch"
                );
            }
            Ok(())
        };

        // 1) Mixed multi-row wave on layer 1 (all-hot, all-cold, alternating, boundary experts 6 & 7).
        run_partial(
            &mut h.wave,
            1,
            &[
                [0, 1, 2, 3, 4, 5],       // all hot in both static & on -> mask 0x00
                [100, 101, 102, 103, 104, 105], // all cold -> mask 0x3F
                [0, 50, 2, 60, 4, 70],    // alternating -> mask 0x2A
                [5, 8, 9, 10, 11, 383],   // experts 8..12 hot in static, cold in on (2 tiers * k_stage=2)!
            ],
            &h.layer1_hot,
            "layer1-mixed-m4",
        )?;

        // 2) Layer 2 with disjoint resident set (proves per-layer bitset offset!).
        run_partial(
            &mut h.wave,
            2,
            &[
                [0, 1, 2, 3, 4, 5],       // cold on layer 2 (even though hot on layer 1!) -> 0x3F
                [10, 11, 12, 13, 14, 15], // hot on layer 2 -> 0x00
                [10, 0, 18, 19, 20, 300], // boundary 18..21 hot in static, cold in on!
            ],
            &h.layer2_hot,
            "layer2-disjoint-m3",
        )?;

        // 3) Single-row decode (`M = 1`).
        run_partial(&mut h.wave, 1, &[[1, 200, 3, 201, 5, 202]], &h.layer1_hot, "m1")?;

        // 4) Odd tail-row decode (`M = 5`, non-power-of-two tail row 4).
        run_partial(
            &mut h.wave,
            1,
            &[
                [0, 1, 2, 3, 4, 5],
                [20, 21, 22, 23, 24, 25],
                [0, 20, 1, 21, 2, 22],
                [383, 382, 381, 380, 379, 378],
                [4, 99, 5, 98, 3, 97], // tail row 4
            ],
            &h.layer1_hot,
            "tail-m5",
        )?;

        // 5) All-hot partial wave (zero cold Spark routes on every row: `cold_masks == [0, 0, 0]`).
        let hot6: Vec<u32> = h.layer1_hot.iter().copied().take(6).collect();
        assert_eq!(hot6.len(), 6);
        let row_a = [hot6[0], hot6[1], hot6[2], hot6[3], hot6[4], hot6[5]];
        let row_b = [hot6[5], hot6[4], hot6[3], hot6[2], hot6[1], hot6[0]];
        let row_c = [hot6[2], hot6[3], hot6[0], hot6[1], hot6[5], hot6[4]];
        run_partial(
            &mut h.wave,
            1,
            &[row_a, row_b, row_c],
            &h.layer1_hot,
            "all-hot-zero-cold",
        )?;

        // 6) Whole-pinned layer 0: runs 100% locally with ZERO Spark waves captured, and
        //    `dispatch_partial_decode_ffn` on non-partial layer 0 fails closed!
        {
            let m = 3usize;
            let tokens = [0u64, 1, 2];
            let rows: Vec<ExpertRow> = tokens
                .iter()
                .map(|&pos| ExpertRow {
                    request_id: 1,
                    position: pos,
                    kind: ExpertV2SourceKind::Decode,
                })
                .collect();
            let binding = QueryBinding::new(0)?;
            let ids_slice = CuteafdDeviceBuffer {
                bytes: m * V41_TOPK * 4,
                ..ids_buf.buffer
            };
            let zero_ids = [0u32, 1, 2, 3, 4, 5].repeat(m);
            let zero_bytes: Vec<u8> = zero_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            library.copy_h2d(ids_slice, &zero_bytes)?;
            let routed = test_decode_router_output(
                0,
                m as u32,
                &tokens,
                CuteafdDeviceBuffer {
                    bytes: m * V41_HIDDEN * 2,
                    ..input_buf.buffer
                },
                CuteafdDeviceBuffer {
                    bytes: m * V41_FP8_K32_ROW_BYTES as usize,
                    ..wire_buf.buffer
                },
                ids_slice,
                CuteafdDeviceBuffer {
                    bytes: m * V41_TOPK * 4,
                    ..weights_buf.buffer
                },
                binding,
            );
            let shared = test_shared_output(
                0,
                m as u32,
                CuteafdDeviceBuffer {
                    bytes: m * V41_HIDDEN * 2,
                    ..shared_buf.buffer
                },
                binding,
            );
            // Calling partial dispatch on whole-pinned layer 0 fails closed.
            let bad = unsafe { h.wave.dispatch_partial_decode_ffn(&routed, 0, &rows) };
            assert!(bad.is_err(), "whole-pinned layer 0 must not enter partial dispatch");

            // Local execution completes with ZERO Spark routes captured!
            let out = unsafe { h.wave.execute_local_ffn(UsagePhase::Decode, &routed, &shared)? };
            assert_eq!(out.values.bytes, m * V41_HIDDEN * 2);
            assert!(
                h.wave.mock_take_captured().is_empty(),
                "{boundary}: whole-pinned local wave must emit zero Spark routes"
            );
        }

        // In `on` mode, verify `WaveRouteObserver` observed waves and GPU bitsets match host map.
        if boundary.is_online() {
            h.wave.begin_online_round();
            h.wave.pump_online_transfers()?;
            h.wave.end_online_round();
            h.wave.tick_online_cache()?;
            let map_state = h
                .wave
                .partial_map_state(true)?
                .context("on mode must expose ExpertMapState")?;
            assert_eq!(map_state.epoch, 0);
            assert_eq!(map_state.host.len(), 2);
            assert_eq!(
                map_state.card, map_state.host,
                "GPU resident bitsets must match host resident bitsets"
            );
        }

        h.wave.retire_link();
        drop(h);
        // A fixed map saves its use as well, without a step having told it to (#1752). The harness gives `on` no folder.
        let saved = found();
        for layer in [1, 2] {
            let saved = saved.layer(layer).map(|(waves, uses)| (waves.round(), uses.iter().map(|uses| uses.round()).collect()));
            assert_eq!(saved, if boundary.is_online() { None } else { used.borrow().get(&layer).cloned() }, "{boundary} layer {layer}");
        }
        assert_eq!(used.borrow().len(), 2, "one layer was never decoded");
    }
    Ok(())
}

/// Fault-injecting pure-CPU `#1518` pull client for testing V4.1 failed swap handling.
struct FaultPullClient {
    spark_world: usize,
    board: Board,
    serial: u64,
    tickets: Vec<(Ticket, u64, State)>,
    rank_share_bytes: Vec<u32>,
}
impl FaultPullClient {
    fn new(rank_share_bytes: Vec<u32>) -> Self {
        let spark_world = rank_share_bytes.len();
        Self {
            spark_world,
            board: Board::default(),
            serial: 0,
            tickets: Vec::new(),
            rank_share_bytes,
        }
    }
    fn set_state(&mut self, ticket: Ticket, state: State) {
        if let Some(entry) = self.tickets.iter_mut().find(|(t, _, _)| *t == ticket) {
            entry.2 = state;
        }
    }
    fn last_ticket(&self) -> Ticket {
        self.tickets.last().expect("at least one ticket").0
    }
}

struct SharedFaultPull(Arc<Mutex<FaultPullClient>>);
impl ExpertPullClient for SharedFaultPull {
    fn spark_world(&self) -> usize {
        self.0.lock().unwrap().spark_world
    }
    fn shares(&self, _key: ExpertKey) -> Result<Vec<Share>, PullError> {
        let g = self.0.lock().unwrap();
        Ok(g.rank_share_bytes
            .iter()
            .enumerate()
            .map(|(rank, &bytes)| Share {
                rank: rank as u8,
                bytes,
            })
            .collect())
    }
    fn request(&self, _key: ExpertKey, offset: u64) -> Result<Ticket, PullError> {
        let mut g = self.0.lock().unwrap();
        g.serial += 1;
        let serial = g.serial;
        let ticket = g.board.open(serial).ok_or(PullError::Full)?;
        g.tickets.push((ticket, offset, State::Queued));
        Ok(ticket)
    }
    fn state(&self, ticket: Ticket) -> State {
        self.0
            .lock()
            .unwrap()
            .tickets
            .iter()
            .find(|(t, _, _)| *t == ticket)
            .map_or(State::Closed, |(_, _, s)| *s)
    }
    fn cancel(&self, ticket: Ticket) {
        let mut g = self.0.lock().unwrap();
        if let Some(entry) = g.tickets.iter_mut().find(|(t, _, _)| *t == ticket) {
            if !entry.2.ended() {
                entry.2 = State::Cancelled;
            }
        }
    }
    fn close(&self, ticket: Ticket) {
        let mut g = self.0.lock().unwrap();
        if let Some(entry) = g.tickets.iter_mut().find(|(t, _, _)| *t == ticket) {
            entry.2 = State::Closed;
        }
    }
}

struct FaultRepack {
    next_fence: u64,
    next_error: Option<bool>, // Some(false) = PreEnqueue, Some(true) = PostEnqueue
    ready: BTreeMap<u64, Result<bool>>,
}
impl FaultRepack {
    fn new() -> Self {
        Self {
            next_fence: 1,
            next_error: None,
            ready: BTreeMap::new(),
        }
    }
}
impl RepackExecutor for FaultRepack {
    fn start_repack(
        &mut self,
        _slot: usize,
        _slot_offset: u64,
        _plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        if let Some(post) = self.next_error.take() {
            return Err(if post {
                RepackStartError::PostEnqueue(anyhow::anyhow!("injected post-enqueue repack fault"))
            } else {
                RepackStartError::PreEnqueue(anyhow::anyhow!("injected pre-enqueue repack fault"))
            });
        }
        let id = self.next_fence;
        self.next_fence += 1;
        self.ready.insert(id, Ok(true));
        Ok(id)
    }
    fn poll_repack(&mut self, fence_id: u64) -> Result<bool> {
        self.ready.remove(&fence_id).unwrap_or(Ok(true))
    }
    fn drain_repack_fallback(&mut self, _fence_id: u64) -> Result<()> {
        Err(anyhow::anyhow!("simulated unproven repack drain"))
    }
}

/// Real behavioral CPU test for:
/// 1. Failed online swaps in V4.1 geometry (`384` experts, `5120` hidden, `2304` intermediate):
///    - Pull `Failed(Link)` frees the staging slot, preserves epoch/residency, keeps transport alive,
///      and allows retry after cooldown to commit cleanly.
///    - Repack `PreEnqueue` error aborts cleanly without leaking slot or corrupting epoch/residency.
///    - Repack `PostEnqueue` error quarantines the slot safely without corrupting epoch/residency.
/// 2. Failed `begin_online_step` on live `NativeTp4Wave` surfaces `lanes::UnprovenDrain` via
///    `begin_online_step_or_terminate`, and `round_failure::handle` refuses to reset links and
///    terminates the engine (`[NIT 2]`).
/// 3. `fitq2_rtx::Modules::retain_admitted` releases preloaded decode modules after fallback with
///    `RTX_EXPERT_LAYERS=0` (`[NIT 4]`).
#[test]
fn v41_online_failed_swap_begin_step_termination_and_module_cleanup() -> Result<()> {
    // Part A: Failed swaps in real V4.1 geometry (384 experts, 4 Sparks, staged from V4.1 FITQ 2.0).
    const SEC: u64 = 1_000_000_000;
    let spark_world = 4usize;
    let layer_id = 12usize;
    let full = full_synthetic_v41_fitq2();
    let view = routed_view(&full.snap)?;
    // Uniform fq2 resident set `[0, 2, 4, 6, 8, 10, 12, 14]` (even experts are fq2 in our fixture).
    let staged_res: Vec<usize> = (0..8).map(|i| i * 2).collect();
    let staging = plan_partial_routed_layer_staging(
        &view,
        &format!("layers.{layer_id}.ffn"),
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &staged_res,
    )?;
    let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &staging)?;
    const FQ2_MARKER: u32 = 2020;
    const FQ2P5_MARKER: u32 = 10325;
    let expert_codes: Vec<ExpertCodePair> = (0..V41_EXPERTS)
        .map(|e| {
            let marker = if (layer_id + e) % 2 == 0 {
                FQ2_MARKER
            } else {
                FQ2P5_MARKER
            };
            ExpertCodePair {
                fc1_marker: marker,
                fc2_marker: marker,
            }
        })
        .collect();
    let fq2_pair = ExpertCodePair {
        fc1_marker: FQ2_MARKER,
        fc2_marker: FQ2_MARKER,
    };
    let rank_share_bytes: Vec<u32> = (0..spark_world)
        .map(|rank| {
            fitq2_spark_share_bytes_for_rank(
                V41_HIDDEN,
                V41_INTERMEDIATE,
                spark_world,
                rank,
                true,
                fq2_pair,
            )
            .map(|b| b as u32)
        })
        .collect::<Result<Vec<_>>>()?;
    let total_pull: u64 = rank_share_bytes.iter().map(|&b| u64::from(b)).sum();
    let staging_slots = 2usize;
    let (slot_stride, _) =
        cuteafd_core::expert_cache::online_pull_area_logical_bytes(total_pull, staging_slots)?;

    let tiers = layout.tiers.clone();
    let projection_counts = layout.projection_counts.clone();
    let layer_init = MasterLayerInit {
        layer_id,
        layout,
        gated: true,
        expert_codes,
        descriptor_map: staging.descriptor_map.clone(),
        resident_bitset: staging.resident_bitset(),
        spark_resident: None,
        bitset_device_offset: 0,
    };
    let geom = Fitq2TargetGeometry {
        layer_id,
        world: 1,
        rank: 0,
        hidden: V41_HIDDEN,
        global_intermediate: V41_INTERMEDIATE,
        local_intermediate: V41_INTERMEDIATE,
        intermediate_offset: 0,
        experts: V41_EXPERTS,
        gated: true,
        tile_order: ExpertTileOrder::InputMajor,
        tiers,
        projection_counts,
    };
    // k_stage = 2 unmaps experts 12 and 14 -> 6 resident fq2 experts `[0, 2, 4, 6, 8, 10]` + 2 free slots!
    let master = MasterResidentTable::new(vec![layer_init], 2)?;
    let mut targets = BTreeMap::new();
    targets.insert(layer_id, geom);
    let pull_state = Arc::new(Mutex::new(FaultPullClient::new(rank_share_bytes)));
    let mut coord = OnlineSwapCoordinator::new(
        OnlinePolicyConfig {
            base_hysteresis: 1.35,
            min_hold_ns: 0,
            retry_cooldown_ns: 5 * SEC,
            max_in_flight: staging_slots,
            max_swaps_per_step: 1,
            ..Default::default()
        },
        master,
        targets,
        1,
        staging_slots,
        slot_stride,
        spark_world,
        Some(SharedFaultPull(Arc::clone(&pull_state))),
        FaultRepack::new(),
        0,
    )?;
    let initial_resident = coord.master().layer(layer_id).unwrap().resident_experts();
    assert_eq!(initial_resident, vec![0, 2, 4, 6, 8, 10]);
    assert_eq!(coord.master().global_epoch(), SwapEpoch(0));

    let hot_cold = |cold_expert: usize| RouteDeltaBatch {
        layers: vec![(layer_id, 5, vec![(cold_expert, 20)])],
        hot_routes: 0,
        cold_routes: 20,
        observed_waves: 5,
    };

    // 1) Inject pull `Failed(Link)` on cold fq2 expert 100 -> slot released, epoch & residency
    //    intact, transport stays alive (`!transport_down`)!
    let s1 = coord.tick(SEC, Some(&hot_cold(100)), |_| Ok(true))?;
    assert_eq!(s1.swaps_requested, 1);
    let t1 = pull_state.lock().unwrap().last_ticket();
    pull_state
        .lock()
        .unwrap()
        .set_state(t1, State::Failed(Failure::Link));
    let s2 = coord.tick(2 * SEC, None, |_| Ok(true))?;
    assert_eq!(s2.swaps_committed, 0);
    assert_eq!(coord.master().global_epoch(), SwapEpoch(0));
    assert_eq!(
        coord.master().layer(layer_id).unwrap().resident_experts(),
        initial_resident
    );
    assert_eq!(coord.telemetry().pull_failed_link, 1);
    assert_eq!(coord.telemetry().active_staging_slots, 0);
    assert_eq!(coord.telemetry().quarantined_staging_slots, 0);
    assert!(!coord.telemetry().transport_down);

    // 2) Inject `RepackStartError::PreEnqueue` on cold fq2 expert 102 -> aborts cleanly, slot freed,
    //    epoch & residency intact!
    coord.repack_mut().next_error = Some(false);
    let s3 = coord.tick(3 * SEC, Some(&hot_cold(102)), |_| Ok(true))?;
    assert_eq!(s3.swaps_requested, 1);
    let t2 = pull_state.lock().unwrap().last_ticket();
    pull_state.lock().unwrap().set_state(t2, State::Complete);
    let s4 = coord.tick(4 * SEC, None, |_| Ok(true))?;
    assert_eq!(s4.swaps_committed, 0);
    assert_eq!(coord.master().global_epoch(), SwapEpoch(0));
    assert_eq!(
        coord.master().layer(layer_id).unwrap().resident_experts(),
        initial_resident
    );
    assert_eq!(coord.telemetry().repacks_started, 0);
    assert_eq!(coord.telemetry().active_staging_slots, 0);
    assert_eq!(coord.telemetry().quarantined_staging_slots, 0);
    assert_eq!(coord.telemetry().slots_quarantined, 0);

    // 3) Inject `RepackStartError::PostEnqueue` on cold fq2 expert 104 -> slot quarantined safely,
    //    epoch & residency intact!
    coord.repack_mut().next_error = Some(true);
    let s5 = coord.tick(5 * SEC, Some(&hot_cold(104)), |_| Ok(true))?;
    assert_eq!(s5.swaps_requested, 1);
    let t3 = pull_state.lock().unwrap().last_ticket();
    pull_state.lock().unwrap().set_state(t3, State::Complete);
    let s6 = coord.tick(6 * SEC, None, |_| Ok(true))?;
    assert_eq!(s6.swaps_committed, 0);
    assert_eq!(coord.master().global_epoch(), SwapEpoch(0));
    assert_eq!(
        coord.master().layer(layer_id).unwrap().resident_experts(),
        initial_resident
    );
    assert_eq!(coord.telemetry().repacks_started, 0);
    assert_eq!(coord.telemetry().slots_quarantined, 1);
    assert_eq!(coord.telemetry().quarantined_staging_slots, 1);

    // 4) Subsequent healthy retry of expert 100 after 5s cooldown expires commits cleanly on the
    //    remaining healthy staging slot!
    let s7 = coord.tick(10 * SEC, Some(&hot_cold(100)), |_| Ok(true))?;
    assert_eq!(s7.swaps_requested, 1);
    let t4 = pull_state.lock().unwrap().last_ticket();
    pull_state.lock().unwrap().set_state(t4, State::Complete);
    let s8 = coord.tick(11 * SEC, None, |_| Ok(true))?;
    assert_eq!(s8.swaps_committed, 0, "first tick launches repack");
    let s9 = coord.tick(12 * SEC, None, |_| Ok(true))?;
    assert_eq!(s9.swaps_committed, 1);
    assert_eq!(coord.master().global_epoch(), SwapEpoch(1));
    assert!(coord
        .master()
        .layer(layer_id)
        .unwrap()
        .resident_experts()
        .contains(&100));

    // Part B: Failed `begin_online_step` on live `NativeTp4Wave` -> `begin_online_step_or_terminate`
    // returns `UnprovenDrain`, and `round_failure::handle` terminates without resetting links!
    {
        let (_fixture_dir, fixture) = build_live_rows_fixture()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
        fixture.immediate_copies(&library)?;
        let prog_dir = tempfile::tempdir()?;
        let prog_manifest = prog_dir.path().join("PROGRAMS.json");
        std::fs::write(
            &prog_manifest,
            serde_json::to_vec(&serde_json::json!({ "programs": [reply_reduce_manifest_entry(256)] }))?,
        )?;
        fixture.register_programs(&library, &[reply_reduce_manifest_entry(256)])?;
        fixture.accept_program_launches(&library)?;
        let programs = library
            .programs()?
            .with_manifest_for_sms(&prog_manifest, 188)?;

        let drop_log = Arc::new(Mutex::new(Vec::new()));
        let mut h = build_partial_decode_harness(
            &library,
            &programs,
            ExpertSwapBoundary::On,
            16,
            drop_log,
            None,
        )?;
        // Exhaust all 8 ring slots (`ONLINE_STEP_EVENT_RING == 8`) without calling `end_online_step`
        // so the 9th `begin_online_step` deterministically fails inside `OnlineStepDriver::begin_step`.
        let mut leaked_tokens = Vec::new();
        for _ in 0..8 {
            // SAFETY: live stream, cleaned up below via `end_online_step`.
            leaked_tokens.push(unsafe { begin_online_step_or_terminate(&mut h.wave)? });
        }
        let err = unsafe { begin_online_step_or_terminate(&mut h.wave) }
            .err()
            .context("9th begin_online_step must fail when step ring is empty")?;
        assert!(
            err.is::<lanes::UnprovenDrain>(),
            "failed begin_online_step must escalate to UnprovenDrain: {err:#}"
        );

        let (member, _rx, _) = scheduler::round_failure::tests::active_fixture(1, 0);
        let mut active = [Some(member)];
        let mut resets = 0usize;
        let handled = scheduler::round_failure::handle(&mut active, err, || {
            resets += 1;
            Ok(())
        })
        .err()
        .context("round_failure::handle must terminate on begin_online_step UnprovenDrain")?;
        assert!(handled.is::<lanes::UnprovenDrain>());
        assert_eq!(
            resets, 0,
            "failed begin_online_step must NOT reset links and continue serving"
        );

        for tok in leaked_tokens {
            let _ = unsafe { h.wave.end_online_step(tok) };
        }
        h.wave.retire_link();
    }

    // Part C (`[NIT 4]`): `fitq2_rtx::Modules::retain_admitted` releases preloaded decode modules
    // after a fallback when `RTX_EXPERT_LAYERS=0`.
    {
        let full = full_synthetic_v41_fitq2();
        let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
        let share_lib = full.share.join("libcuteafd_native.so");
        let routed_exact = RoutedPrograms {
            prefill: Policy::Exact,
            decode: Policy::Exact,
            c6_decode: false,
        };
        let caps = routed_exact.capacities(
            cuteafd_core::Exl3RowPolicy::for_geometry(ExpertGeometry::DEEPSEEK_V41),
            64,
        )?;
        let dirs: Vec<PathBuf> = caps
            .iter()
            .map(|&c| full.package.join(routed_exact.export(c)))
            .collect();
        let _cpu_mods =
            install_cpu_slot_modules(&dirs, ExpertGeometry::DEEPSEEK_V41, 1, SlotClass::M, 4)?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
        let Commands::ServeNative(mut args) = Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            full.snap.to_str().context("snap")?,
            "--native-lib",
            share_lib.to_str().context("lib")?,
            "--peers",
            "10.55.0.1:19441,10.55.0.2:19441,10.55.0.3:19441,10.55.0.4:19441",
            "--rtx-expert-layers",
            "0",
            "--expert-swap-boundary",
            "static",
        ])?
        .command
        else {
            anyhow::bail!("expected serve-native");
        };
        args.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
        args.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        let preweight = admission::prepare_preweight(&library, &catalog, &args)?;
        let manifest_doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
        let manifest_entries = manifest_doc["programs"]
            .as_array()
            .context("manifest programs")?;
        fixture.register_programs(&library, manifest_entries)?;
        let programs = library
            .programs()?
            .with_manifest_for_sms(&full.manifest, 188)?;
        // Copy slot package into `library.artifact_root()` where `Modules::preload` loads it.
        let art_pkg = library
            .artifact_root()
            .join("exl3")
            .join(
                cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu()),
            )
            .join("rtx-tp1");
        if art_pkg.exists() {
            std::fs::remove_dir_all(&art_pkg)?;
        }
        std::fs::create_dir_all(art_pkg.parent().unwrap())?;
        std::os::unix::fs::symlink(&full.package, &art_pkg)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let mut modules = fitq2_rtx::Modules::preload(
            device,
            Some(&programs),
            &catalog,
            &args,
            &preweight,
            2048,
            1,
        )?;
        assert!(!modules.has_prefill(), "RTX_EXPERT_LAYERS=0 must not preload prefill modules");
        assert!(modules.has_decode(), "RTX_EXPERT_LAYERS=0 + static must preload decode modules");
        // Simulate fallback with `onboard_layers == 0` and `partial_expert_cache == None`:
        modules.retain_admitted(false, false);
        assert!(
            !modules.has_decode() && !modules.has_prefill(),
            "fallback with RTX_EXPERT_LAYERS=0 must drop preloaded decode modules"
        );
    }
    Ok(())
}

/// Real behavioral CPU test for cancel and shutdown with a partial decode wave IN FLIGHT:
/// - Starts an online round (`begin_online_round`) and online step (`begin_online_step`).
/// - Dispatches a masked partial decode wave (`dispatch_partial_decode_ffn`) leaving
///   `NativePartialDecodeTicket` in flight (never calling `finish_partial_decode_ffn`).
/// - Verifies BOTH explicit cancel/retire (`end_online_step` -> `release_waits` ->
///   `end_online_round` -> `retire_link` -> drop) AND direct `Drop` of `NativeTp4Wave` while a
///   wave is in flight: no deadlock/hang on `MockExchange` worker thread, link retired cleanly,
///   and `PartialExpertCache` drops its repack owners cleanly during wave teardown.
#[test]
fn v41_partial_decode_cancel_and_shutdown_with_wave_in_flight() -> Result<()> {
    for explicit_retire in [true, false] {
        let (_fixture_dir, fixture) = build_live_rows_fixture()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
        fixture.immediate_copies(&library)?;
        let prog_dir = tempfile::tempdir()?;
        let prog_manifest = prog_dir.path().join("PROGRAMS.json");
        std::fs::write(
            &prog_manifest,
            serde_json::to_vec(&serde_json::json!({ "programs": [reply_reduce_manifest_entry(256)] }))?,
        )?;
        fixture.register_programs(&library, &[reply_reduce_manifest_entry(256)])?;
        fixture.accept_program_launches(&library)?;
        let programs = library
            .programs()?
            .with_manifest_for_sms(&prog_manifest, 188)?;

        let drop_log = Arc::new(Mutex::new(Vec::new()));
        let mut h = build_partial_decode_harness(
            &library,
            &programs,
            ExpertSwapBoundary::On,
            16,
            Arc::clone(&drop_log),
            None,
        )?;

        let m = 4usize;
        let input_buf = DeviceAllocation::new(&library, m * V41_HIDDEN * 2, TEST)?;
        let wire_buf = DeviceAllocation::new(&library, m * V41_FP8_K32_ROW_BYTES as usize, TEST)?;
        let ids_buf = DeviceAllocation::new(&library, m * V41_TOPK * 4, TEST)?;
        let weights_buf = DeviceAllocation::new(&library, m * V41_TOPK * 4, TEST)?;
        let flat_ids: Vec<u32> = [0u32, 100, 1, 101, 2, 102].repeat(m);
        library.copy_h2d(
            ids_buf.buffer,
            &flat_ids
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        library.copy_h2d(
            weights_buf.buffer,
            &(0..(m * V41_TOPK))
                .flat_map(|_| (1.0f32 / 6.0).to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let tokens = [0u64, 1, 2, 3];
        let rows: Vec<ExpertRow> = tokens
            .iter()
            .map(|&pos| ExpertRow {
                request_id: 7,
                position: pos,
                kind: ExpertV2SourceKind::Decode,
            })
            .collect();
        let binding = QueryBinding::new(1)?;
        let routed = test_decode_router_output(
            1,
            m as u32,
            &tokens,
            input_buf.buffer,
            wire_buf.buffer,
            ids_buf.buffer,
            weights_buf.buffer,
            binding,
        );

        // Pin round, open online step, and dispatch a masked partial decode wave WITHOUT finishing it.
        h.wave.begin_online_round();
        // SAFETY: paired with `end_online_step` below.
        let step_token = unsafe { h.wave.begin_online_step()? };
        let in_flight_ticket =
            unsafe { h.wave.dispatch_partial_decode_ffn(&routed, 0, &rows)? };
        assert!(h.wave.has_link());

        // Cancel/shutdown path: close step, release waits, release round pin, retire or drop wave.
        unsafe { h.wave.end_online_step(step_token)? };
        h.wave.release_waits();
        h.wave.end_online_round();
        drop(in_flight_ticket);
        if explicit_retire {
            h.wave.retire_link();
            assert!(!h.wave.has_link(), "retire_link must close and drop the link");
        }
        assert!(
            drop_log.lock().unwrap().is_empty(),
            "partial owners stay live until wave drops"
        );
        drop(h);
        assert_eq!(
            *drop_log.lock().unwrap(),
            vec!["partial_dest_owner"],
            "explicit_retire={explicit_retire}: dropping NativeTp4Wave must tear down PartialExpertCache cleanly"
        );
    }
    Ok(())
}

/// Captures tracing events (for `[NIT 3]` fallback `warn!` level verification).
#[derive(Default)]
struct LevelCapture {
    events: Arc<Mutex<Vec<(tracing::Level, String)>>>,
}
struct LevelSubscriber(Arc<Mutex<Vec<(tracing::Level, String)>>>);
impl tracing::Subscriber for LevelSubscriber {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Msg(String);
        impl tracing::field::Visit for Msg {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                if field.name() == "message" {
                    self.0 = value.to_owned();
                }
            }
        }
        let mut msg = Msg(String::new());
        event.record(&mut msg);
        self.0
            .lock()
            .unwrap()
            .push((*event.metadata().level(), msg.0));
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Real `plan == server` admission parity test on a spec-valid synthetic complete V4.1 FITQ 2.0
/// fixture (`1xRTX 96 GiB + 4xSpark`, 180 GiB host RAM):
/// - Verifies byte-for-byte parity between offline `cuteafd plan` (`PlanInput::open_with_families`)
///   and live daemon admission (`resolve_with_owners_for_host_with_catalog_policy`) for
///   `EXPERT_SWAP_BOUNDARY=off`, `static`, and `on`.
/// - Verifies `ENGRAM_PLACEMENT=spark` prefix raising parity between `plan` and `server`.
/// - Verifies fallback parity when Spark capacity cannot fit `on` export + Engram under
///   `RTX_EXPERT_LAYERS=0`, and verifies `[NIT 3]` that live admission logs the fallback at `WARN`.
#[test]
fn v41_plan_equals_server_admission_parity_for_fitq2_static_and_on() -> Result<()> {
    use crate::cli::EngramPlacementArg;
    use crate::shared::prefix::HostCachePlacementArg;
    use cuteafd_loader_placement::placement::{ArchContext, OnboardSetting};
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions, ExpertPlacement, MediaMode, PlanInput, PlanOptions,
    };

    let full = full_synthetic_v41_fitq2();
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
    assert!(catalog.fitq2().is_some());

    let rtx_total: usize = 96 << 30;
    let host_180g = (180u64 << 30, 140u64 << 30);
    let prefill_rows = 2048u32;
    let prefill_waves = 1u8;
    let decode_lanes = 1u8;
    let decode_rows = 64u32;
    let concurrency = 16u32;
    let prefix_entries = 16u32;
    let spark_ranks = 4usize;

    let fp8_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(full.share.join("V41_FP8_AOT.json"))?)?;
    let package_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
    let mode = v41_placement::resident::Fp8Head::for_catalog(&catalog);
    let target_layout = v41_placement::weight_layout::TargetLayout::from_headers(
        catalog.tensors().iter().map(|t| &t.metadata),
        catalog.exl3_core(),
        None,
        true,
        mode,
        false,
        false,
    )?;
    let launch_prefill_exact = v41_placement::launch_prefill(
        &catalog,
        cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
        decode_rows,
        spark_ranks,
    )?;
    let dense_prec = v41_placement::dense_precision(launch_prefill_exact);
    let decode_plan = FitqDecode::resolve(
        &catalog,
        cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
        &package_json,
        &target_layout,
        decode_rows as usize,
    )?
    .with_prefill(
        dense_prec,
        &package_json,
        &target_layout,
        &catalog,
        prefill_rows as usize,
    )?;
    let programs = v41_placement::owners::NativePrograms::new(&fp8_json, 188)?
        .with_core(catalog.exl3_core(), false, u64::from(decode_rows))?
        .with_prefill_precision(dense_prec)
        .with_fitq_decode(decode_plan.clone());
    let target = programs.target(
        u64::from(decode_rows),
        decode_lanes,
        u64::from(prefill_waves) * u64::from(prefill_rows),
        u64::from(prefill_rows),
        1,
        usize::from(prefill_waves),
        u64::from(concurrency),
        mode,
        true,
    )?;
    let transport = v41_placement::owners::transports(
        u64::from(decode_rows),
        u64::from(decode_lanes),
        u64::from(prefill_rows),
        spark_ranks,
        usize::from(prefill_waves),
        cuteafd_core::SparkReplyFormat::Bf16,
    )?;
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        u64::from(concurrency),
        u64::from(prefix_entries),
        v41_placement::resident::prefix_mark_bytes(false),
        LayoutOptions::default().mimo_prefix_mark_bytes,
        true,
    );
    let fixed_weights = v41_placement::owners::target_arena_demands(&target_layout);
    let target_owners =
        v41_placement::owners::TargetOwners::new(fixed_weights, target, 1, transport, marks)?;
    let startup = vec![v41_placement::owners::vocabulary_load_phase(
        &target_layout.ranks[0],
        mode,
    )?];
    let arch_ctx = ArchContext::coordinator(rtx_total as u64, None).context_bytes;
    let mod_bytes = v41_placement::admission::MODULE_BYTES;
    let preweight_used = arch_ctx + mod_bytes;
    let memory = vec![(rtx_total - usize::try_from(preweight_used)?, rtx_total)];
    let spark_peers: Vec<std::net::SocketAddr> = (1..=spark_ranks)
        .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
        .collect();
    let native_lib = full.share.join("libcuteafd_native.so");

    let canonical_host_owners = |ledger: &cuteafd_core::memory_layout::HostLayout| -> Vec<(String, u64)> {
        let mut entries: Vec<(String, u64)> = ledger
            .items
            .iter()
            .map(|i| (format!("{:?}:{}", i.category, i.group), i.bytes))
            .collect();
        entries.sort();
        entries
    };

    let plan_options = |sparks: usize, boundary: ExpertSwapBoundary, onboard: admission::LocalLayers, engram_mode: EngramPlacementMode, spark_cap: u64| PlanOptions {
        vision: MediaMode::Auto,
        audio: MediaMode::Off,
        fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
        fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
        placement: ExpertPlacement::from_spark_ranks(sparks),
        spark_budget_bytes: Some(spark_cap),
        coordinator_gpu_budget_bytes: rtx_total as u64,
        inventory_host_memory: Some(host_180g),
        layout: Some(LayoutOptions {
            host_memory: Some(host_180g),
            rtx_bytes: vec![rtx_total as u64],
            spark_allocation_budget_bytes: Some(spark_cap),
            host_cache_placement: HostCachePlacementMode::Local,
            engram_placement: engram_mode,
            fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
            fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
            onboard: Some(match onboard {
                admission::LocalLayers::Auto => OnboardSetting::Auto,
                admission::LocalLayers::All => OnboardSetting::All,
                admission::LocalLayers::Count(n) => OnboardSetting::Layers(n),
            }),
            prefill_rows: u64::from(prefill_rows),
            prefill_unit_rows: Some(u64::from(prefill_rows)),
            prefill_waves: u64::from(prefill_waves),
            prefill_lanes: u64::from(prefill_waves),
            prefill_reserve_rows: Some(u64::from(prefill_waves) * u64::from(prefill_rows)),
            decode_lanes,
            decode_rows,
            context_tokens: 32_768,
            pool_tokens: Some(131_072),
            concurrency: u64::from(concurrency),
            mimo_prefix_entries: u64::from(prefix_entries),
            expert_usage: false,
            native_mtp_layers: 0,
            physical_sms: Some(188),
            workspace_manifest: Some(full.manifest.clone()),
            expert_swap_boundary: boundary,
            ..Default::default()
        }),
        ..Default::default()
    };

    let run_pair = |boundary: ExpertSwapBoundary,
                    onboard: admission::LocalLayers,
                    engram_mode: EngramPlacementMode,
                    spark_cap: u64|
     -> Result<(cuteafd_loader_plan::plan::PlanReport, admission::Admitted, Vec<(tracing::Level, String)>)> {
        let launch_prefill = v41_placement::launch_prefill(
            &catalog,
            cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
            decode_rows,
            spark_ranks,
        )?;
        let (experts, workspace) = if matches!(onboard, admission::LocalLayers::Count(0)) {
            (v41_placement::expert_costs(&catalog, 1, 0)?, Vec::new())
        } else {
            v41_placement::expert_inventory(
                &catalog,
                &full.manifest,
                u64::from(prefill_rows),
                1,
                188,
                usize::from(prefill_waves),
                u64::from(prefill_waves) * u64::from(prefill_rows),
                u64::from(decode_rows),
                decode_lanes,
                launch_prefill,
                decode_plan.clone(),
            )?
        };

        let plan_opts = plan_options(spark_ranks, boundary, onboard, engram_mode, spark_cap);

        let boundary_str = match boundary {
            ExpertSwapBoundary::Off => "off",
            ExpertSwapBoundary::Static => "static",
            ExpertSwapBoundary::On => "on",
        };
        let peers_csv = spark_peers
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let Commands::ServeNative(mut daemon_args) = Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            full.snap.to_str().context("snap")?,
            "--native-lib",
            native_lib.to_str().context("lib")?,
            "--peers",
            &peers_csv,
            "--prefill-batch-tokens",
            &prefill_rows.to_string(),
            "--prefill-waves",
            &prefill_waves.to_string(),
            "--prefill-reserve-rows",
            &(u32::from(prefill_waves) * prefill_rows).to_string(),
            "--decode-lanes",
            &decode_lanes.to_string(),
            "--decode-rows",
            &decode_rows.to_string(),
            "--concurrency",
            &concurrency.to_string(),
            "--max-context-tokens",
            "32768",
            "--pool-tokens",
            "131072",
            "--prefix-cache-entries",
            &prefix_entries.to_string(),
            "--expert-swap-boundary",
            boundary_str,
        ])?
        .command
        else {
            anyhow::bail!("expected serve-native");
        };
        daemon_args.rtx_expert_layers = onboard;
        daemon_args.vision_peers = Some("10.55.0.3:19541".into());
        daemon_args.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        daemon_args.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
        daemon_args.prefix.host_cache_placement = HostCachePlacementArg::Local;
        daemon_args.engram_placement = match engram_mode {
            EngramPlacementMode::Auto => EngramPlacementArg::Auto,
            EngramPlacementMode::Local => EngramPlacementArg::Local,
            EngramPlacementMode::Spark => EngramPlacementArg::Spark,
        };
        daemon_args.mapped_scale_preload_gib =
            cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        daemon_args.expert_usage = false;

        let policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(spark_cap),
            ..Default::default()
        };
        let plan_report = policy.scoped(|| {
            PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?
                .plan(&plan_opts)
        })?;
        ensure!(
            plan_report.fits && plan_report.placement_supported,
            "plan refused {boundary:?} {onboard:?} {engram_mode:?}: {:?}",
            plan_report.hints
        );

        let log_cap = LevelCapture::default();
        let daemon = tracing::subscriber::with_default(
            LevelSubscriber(Arc::clone(&log_cap.events)),
            || {
                policy.scoped(|| {
                    admission::resolve_with_owners_for_host_with_catalog_policy(
                        &daemon_args,
                        &memory,
                        experts,
                        workspace,
                        &[0],
                        0,
                        &target_owners.fixed,
                        &target_layout.ranks,
                        &startup,
                        None,
                        &[preweight_used],
                        host_180g,
                        admission::SparkEngramCommitSelection::Policy,
                        Some(&catalog),
                    )
                })
            },
        )?;
        let logs = log_cap.events.lock().unwrap().clone();
        Ok((plan_report, daemon, logs))
    };

    // 1) Spacious Sparks (120 GiB/rank): verify `off`, `static`, and `on` achieve exact
    //    `plan == server` parity!
    let cap_120g = 120u64 << 30;
    let (plan_off, daemon_off, _) = run_pair(
        ExpertSwapBoundary::Off,
        admission::LocalLayers::Auto,
        EngramPlacementMode::Local,
        cap_120g,
    )?;
    assert!(daemon_off.partial_expert_cache.is_none());
    assert!(
        plan_off
            .unqualified_work_warnings
            .iter()
            .all(|w| w.area != "expert_swap_boundary"),
        "off mode must not emit expert_swap_boundary unqualified warning"
    );
    let off_pool = daemon_off.placement.pool_tokens;
    assert_eq!(
        plan_off.solver_placement.as_ref().unwrap().pool_tokens,
        off_pool
    );

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let (plan, daemon, logs) = run_pair(
            boundary,
            admission::LocalLayers::Auto,
            EngramPlacementMode::Local,
            cap_120g,
        )?;
        let plan_pl = plan.solver_placement.as_ref().unwrap();
        assert_eq!(plan_pl.pool_tokens, daemon.placement.pool_tokens);
        assert_eq!(
            daemon.placement.pool_tokens, off_pool,
            "{boundary}: KV pool must stay locked to Pass 1 off pool"
        );
        assert_eq!(plan_pl.onboard_layers, daemon.placement.onboard_layers);
        assert_eq!(
            plan.spark_leftover_bytes.as_deref(),
            Some(daemon.spark_leftover_bytes.as_slice()),
            "{boundary}: Spark leftovers must match byte-for-byte between plan and server"
        );
        assert_eq!(
            canonical_host_owners(plan.host_ledger.as_ref().unwrap()),
            canonical_host_owners(&daemon.host_ledger),
            "{boundary}: host ledger owners must match byte-for-byte"
        );
        // The masked decode link stages one mask word per row: the plan charges what its staging then takes more.
        let egress = |ledger: &cuteafd_core::memory_layout::HostLayout| {
            ledger.items.iter().filter(|i| i.group == "transport/egress").map(|i| i.bytes).sum::<u64>()
        };
        let staged = |masked: bool| -> Result<u64> {
            use crate::shared::experts::staging::RouteStaging;
            let build = if masked { RouteStaging::with_masks } else { RouteStaging::new };
            Ok(build(decode_rows as usize, 6, 5280)?.bytes as u64)
        };
        assert!(staged(true)? > staged(false)?);
        assert_eq!(
            egress(&daemon.host_ledger) - egress(&daemon_off.host_ledger),
            staged(true)? - staged(false)?,
            "{boundary}: masked staging in the plan"
        );
        let cache = daemon
            .partial_expert_cache
            .as_ref()
            .with_context(|| format!("{boundary}: expected admitted partial_expert_cache"))?;
        assert!(daemon.partial_cache_fallback.is_none());
        assert_eq!(cache.online.is_some(), boundary.is_online());
        assert!(
            daemon.placement.items[0]
                .iter()
                .all(|i| i.group != "other"),
            "{boundary}: zero other_bytes on GPU 0"
        );
        assert!(daemon.placement.items[0]
            .iter()
            .any(|i| i.group == OWNER_LANE_META));
        assert!(daemon.placement.items[0]
            .iter()
            .any(|i| i.group == OWNER_SPLIT_WORK));
        assert_eq!(
            daemon.placement.items[0]
                .iter()
                .any(|i| i.group == OWNER_PULL_AREA),
            boundary.is_online()
        );
        assert_eq!(
            plan_pl.items[0]
                .iter()
                .any(|i| i.group == OWNER_PULL_AREA),
            boundary.is_online()
        );
        assert_eq!(
            plan_pl.expert_ranges[0].peak_bytes,
            daemon.placement.expert_ranges[0].peak_bytes,
            "{boundary}: GPU 0 expert arena+workspace peak must match between plan and server\nplan_items={:#?}\ndaemon_items={:#?}",
            plan_pl.items[0],
            daemon.placement.items[0],
        );
        let expected_note = cuteafd_loader_placement::placement::expert_cache::partial_cache_note(
            Some(cache),
            boundary,
            None,
            daemon.placement.pool_tokens,
            daemon.placement.onboard_layers,
        )
        .unwrap();
        let plan_notes = &plan.memory_layout.as_ref().unwrap().notes;
        assert!(
            plan_notes.contains(&expected_note),
            "{boundary}: plan notes must contain identical partial_cache_note:\nwant: {expected_note}\ngot: {plan_notes:#?}"
        );
        // Active paging logs at INFO (not WARN) and emits exactly one `#1580` warning in plan.
        assert!(
            logs.iter()
                .any(|(lvl, msg)| *lvl == tracing::Level::INFO && msg.contains("EXPERT_SWAP_BOUNDARY=")),
            "{boundary}: active admission must log at INFO"
        );
        let swap_warnings: Vec<_> = plan
            .unqualified_work_warnings
            .iter()
            .filter(|w| w.area == "expert_swap_boundary")
            .collect();
        assert_eq!(swap_warnings.len(), 1);
        assert!(swap_warnings[0].format().contains(UNQUALIFIED_WORK_MARKER));
        assert!(swap_warnings[0].detail.contains("#1580"));
        if boundary.is_online() {
            assert!(daemon
                .host_ledger
                .items
                .iter()
                .any(|i| i.group == OWNER_LANE_META_STAGE));
            assert!(daemon
                .host_ledger
                .items
                .iter()
                .any(|i| i.group == OWNER_PULL_WORDS));
        }
    }

    // The plan warns except on the measured three Sparks with a drafter (#1580).
    let drafter = tempfile::tempdir()?;
    cuteafd_loader_placement::plan::testing::write_v41_snapshot(drafter.path());
    for (sparks, drafting) in [(2, true), (3, true), (4, true), (3, false), (4, false)] {
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let mut options = plan_options(sparks, boundary, admission::LocalLayers::Auto, EngramPlacementMode::Local, 200 << 30);
            if drafting {
                let layout = options.layout.as_mut().unwrap();
                (layout.native_mtp_layers, layout.v41_drafter_snapshot) = (3, Some(drafter.path().into()));
            }
            let plan = PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?.plan(&options)?;
            let case = format!("{boundary}, {sparks} Sparks, drafting: {drafting}");
            ensure!(plan.fits && plan.placement_supported, "{case}: {:?}", plan.hints);
            let notes = &plan.memory_layout.as_ref().unwrap().notes;
            assert!(notes.iter().any(|note| note.contains("cached_experts=")), "{case}: no cache in the plan: {notes:?}");
            let warnings = plan.unqualified_work_warnings.iter().filter(|w| w.area == "expert_swap_boundary").count();
            assert_eq!(warnings, usize::from((sparks, drafting) != (3, true)), "{case}");
        }
    }

    // 2) Tight Sparks + `ENGRAM_PLACEMENT=spark` + `RTX_EXPERT_LAYERS=0` + `EXPERT_SWAP_BOUNDARY=on`:
    //    Compute exact Spark budget where `off` at `p = 0` fits Engram with `export/2` headroom,
    //    so `on` cannot fit `spark_expert_export_bytes()` + Engram -> BOTH `plan` and `server`
    //    must fall back cleanly to `off` (`SparkCapacityShortfall`), preserve Spark Engram, AND
    //    server must log the fallback at `WARN` (`[NIT 3]`)!
    let (exp_arena, exp_reg) =
        cuteafd_loader_placement::placement::expert_cache::spark_expert_export_bytes()?;
    let exp_total = exp_arena + exp_reg;
    let engram_row_bytes = catalog.fitq2().unwrap().engram_row_bytes()?;
    let engram_map = EngramColumnMap::for_v41(engram_row_bytes, spark_ranks)?;
    let engram_per_rank = engram_map
        .per_rank_accounting(REMOTE_ARENA_DMABUF_ALIGN as u64)?
        .total_bytes();
    let probe_cap = 200u64 << 30;
    let (_, probe_off, _) = run_pair(
        ExpertSwapBoundary::Off,
        admission::LocalLayers::Count(0),
        EngramPlacementMode::Local,
        probe_cap,
    )?;
    let min_left_p0 = probe_off
        .spark_leftover_bytes
        .iter()
        .copied()
        .min()
        .context("probe leftovers")?;
    let max_used_p0 = probe_cap - min_left_p0;
    let tight_cap = max_used_p0 + engram_per_rank + (exp_total / 2).max(1);

    let (plan_fb, daemon_fb, logs_fb) = run_pair(
        ExpertSwapBoundary::On,
        admission::LocalLayers::Count(0),
        EngramPlacementMode::Spark,
        tight_cap,
    )?;
    assert!(daemon_fb.partial_expert_cache.is_none());
    assert!(matches!(
        daemon_fb.partial_cache_fallback,
        Some(PartialCacheFallback::SparkCapacityShortfall { .. })
    ));
    assert!(daemon_fb.host.spark_engram_active);
    assert_eq!(
        plan_fb.spark_leftover_bytes.as_deref(),
        Some(daemon_fb.spark_leftover_bytes.as_slice()),
        "fallback plan == server leftovers must match"
    );
    assert_eq!(
        plan_fb.engram_placement.as_ref().unwrap().resolved,
        daemon_fb.host.engram_decision.resolved
    );
    assert!(
        plan_fb
            .unqualified_work_warnings
            .iter()
            .all(|w| w.area != "expert_swap_boundary"),
        "fallback must NOT emit expert_swap_boundary unqualified warning"
    );
    assert!(
        logs_fb
            .iter()
            .any(|(lvl, msg)| *lvl == tracing::Level::WARN && msg.contains("EXPERT_SWAP_BOUNDARY=on")),
        "EXPERT_SWAP_BOUNDARY fallback must log at WARN level ([NIT 3]), got: {logs_fb:?}"
    );
    Ok(())
}
