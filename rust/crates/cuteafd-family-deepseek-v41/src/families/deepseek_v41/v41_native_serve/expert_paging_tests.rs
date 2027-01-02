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
        v41_target_pass::{
            begin_online_step_or_terminate, begin_online_step_tp2_or_terminate,
            DistributedTargetPass, VerificationTarget,
        },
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
pub(super) fn write_sparse_v41_routed_fitq2(snap: &Path) -> Result<()> {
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

pub(super) struct FullSyntheticV41Fitq2 {
    _dir: tempfile::TempDir,
    pub(super) snap: PathBuf,
    pub(super) share: PathBuf,
    pub(super) manifest: PathBuf,
    package: PathBuf,
    package_tp2: PathBuf,
}

/// Build a spec-valid, complete sparse V4.1 FITQ 2.0 snapshot containing all 2,416 official
/// non-routed tensors (including FITQ 2.0 `int8row` Engram tables at layers 1 and 14) plus all
/// 30,720 FITQ 2.0 routed expert records (`SlotClass::M`), together with `V41_FP8_AOT.json`,
/// `PROGRAMS.json`, and `exl3/exl3-v41-m-fitq/rtx-tp1/` slot exports.
pub(super) fn full_synthetic_v41_fitq2() -> &'static FullSyntheticV41Fitq2 {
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
                (5120, 1152, 1),
                (1152, 5120, 2),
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
        let package_tp2 = share.join("exl3").join(&package_name).join("rtx-tp2");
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
            .expect("write tp1 slot programs");
            write_slot_programs(
                &package_tp2,
                ExpertGeometry::DEEPSEEK_V41,
                2,
                SlotClass::M,
                ExpertTileOrder::InputMajor,
                routed,
                false,
                2752,
            )
            .expect("write tp2 slot programs");
        }

        FullSyntheticV41Fitq2 {
            _dir: dir,
            snap,
            share,
            manifest,
            package,
            package_tp2,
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
            0,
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
        decode_lanes: Some(decode_lanes),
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
        daemon_args.embedding_placement = Some(crate::shared::token_io::EmbedPlacement::Gpu);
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

/// `#1750` PR 1: V4.1 TP2 split-half (`rtx_world = 2, rank = 0 | 1, local_intermediate = 1152`,
/// gated `5120 x 2304`) `Fitq2RepackPlan` round-trip for BOTH:
/// - 4 Sparks (`[640, 640, 512, 512]` uneven channels): RTX 0 pulls ONLY Sparks `{0, 1}`; RTX 1
///   pulls ONLY Sparks `{1, 2, 3}` (straddling Spark 1 at channel 1152!).
/// - 6 Sparks (`[384; 6]` even channels): RTX 0 pulls ONLY Sparks `{0, 1, 2}`; RTX 1 pulls ONLY
///   Sparks `{3, 4, 5}`.
/// Proves exact byte-for-byte split-half repack into each card's own device half with ZERO host
/// payload hop and ZERO wasted Spark rank pulls.
#[test]
fn v41_tp2_split_half_fitq2_repack_round_trip_for_4_and_6_sparks() -> Result<()> {
    use crate::shared::experts::cache::{fitq2_overlapping_spark_ranks, RepackCopyOp, SlotBundle};
    use cuteafd_loader_placement::formats::fitq2::{
        plan_routed_layer_staging, plan_routed_layer_staging_ep, routed_shard,
    };

    let full = full_synthetic_v41_fitq2();
    let view = routed_view(&full.snap)?;
    let layer_id = 3usize;
    let layer_prefix = format!("layers.{layer_id}.ffn");
    const FQ2_MARKER: u32 = 2020;
    const FQ2P5_MARKER: u32 = 10325;

    // Reference TP2 rank-0 and rank-1 staging layouts for layer 3.
    let stage_rtx = [
        plan_routed_layer_staging(&view, &layer_prefix, 2, 0, false, false, ExpertTileOrder::InputMajor)?,
        plan_routed_layer_staging(&view, &layer_prefix, 2, 1, false, false, ExpertTileOrder::InputMajor)?,
    ];
    for rank in 0..2 {
        assert_eq!(stage_rtx[rank].local_intermediate, V41_INTERMEDIATE / 2);
    }

    for (spark_world, expected_card0_ranks, expected_card1_ranks) in [
        (4usize, vec![0usize, 1], vec![1usize, 2, 3]),
        (6usize, vec![0usize, 1, 2], vec![3usize, 4, 5]),
    ] {
        // Verify exact channel partitioning across Sparks.
        let widths: Vec<usize> = (0..spark_world)
            .map(|r| {
                routed_shard(V41_INTERMEDIATE, spark_world, r)
                    .map(|s| s.width)
                    .map_err(|e| anyhow::anyhow!("{e}"))
            })
            .collect::<Result<_>>()?;
        assert_eq!(widths.iter().sum::<usize>(), V41_INTERMEDIATE);
        if spark_world == 4 {
            assert_eq!(widths, vec![640, 640, 512, 512]);
        } else {
            assert_eq!(widths, vec![384; 6]);
        }

        // Verify Spark-side staging plans exist for every rank.
        let spark_stages: Vec<_> = (0..spark_world)
            .map(|r| {
                plan_routed_layer_staging_ep(
                    &view,
                    &layer_prefix,
                    spark_world,
                    r,
                    1,
                    0,
                    true,
                    false,
                    ExpertTileOrder::InputMajor,
                )
            })
            .collect::<Result<_>>()?;

        // Check both `fq2` (expert 1, since 3+1=4 even) and `fq2p5` (expert 0, since 3+0=3 odd).
        for (expert_id, marker) in [(1usize, FQ2_MARKER), (0usize, FQ2P5_MARKER)] {
            let codes = ExpertCodePair {
                fc1_marker: marker,
                fc2_marker: marker,
            };
            let rank_shares: Vec<usize> = (0..spark_world)
                .map(|r| {
                    fitq2_spark_share_bytes_for_rank(
                        V41_HIDDEN,
                        V41_INTERMEDIATE,
                        spark_world,
                        r,
                        true,
                        codes,
                    )
                })
                .collect::<Result<_>>()?;

            for (card, expected_ranks) in [
                (0usize, &expected_card0_ranks),
                (1usize, &expected_card1_ranks),
            ] {
                let layout = residency_for_fitq2_layer(
                    V41Exl3Layer::Backbone(layer_id),
                    &stage_rtx[card],
                )?;
                let geom = Fitq2TargetGeometry::from_routed_shard(
                    layer_id,
                    2,
                    card,
                    V41_HIDDEN,
                    V41_INTERMEDIATE,
                    V41_EXPERTS,
                    true,
                    ExpertTileOrder::InputMajor,
                    layout.tiers.clone(),
                    layout.projection_counts.clone(),
                )?;
                let overlapping =
                    fitq2_overlapping_spark_ranks(&geom, spark_world, spark_world, expert_id)?;
                assert_eq!(
                    &overlapping, expected_ranks,
                    "spark_world={spark_world} card={card}: unexpected overlapping Spark ranks"
                );
                let overlapping_shares: Vec<usize> =
                    overlapping.iter().map(|&sr| rank_shares[sr]).collect();
                // Pick the exact slot bundle for this expert's tier.
                let tier_idx = layout
                    .tiers
                    .iter()
                    .position(|&m| m == marker as usize)
                    .context("missing tier for marker")?;
                let bundle = SlotBundle {
                    fc1_tier: tier_idx,
                    fc1_local: 0,
                    fc2_tier: tier_idx,
                    fc2_local: 0,
                };
                let plan = Fitq2RepackPlan::build(
                    &geom,
                    spark_world,
                    expert_id,
                    codes,
                    bundle,
                    &overlapping_shares,
                )?;
                assert!(
                    !plan.ops.is_empty(),
                    "spark_world={spark_world} card={card} expert={expert_id}: plan must emit copy ops"
                );
                // Every copy op must read strictly inside this card's overlapping pull buffer and
                // write directly into this card's device target arena (zero host hop!).
                let total_pull_bytes: usize = overlapping_shares.iter().sum();
                assert_eq!(plan.total_pull_bytes, total_pull_bytes);
                for op in &plan.ops {
                    match *op {
                        RepackCopyOp::Copy1D {
                            src_offset, bytes, ..
                        } => {
                            assert!(
                                src_offset + bytes <= total_pull_bytes,
                                "1D repack op reads outside card {card} pull area"
                            );
                        }
                        RepackCopyOp::Copy2D {
                            src_offset,
                            src_pitch,
                            width_bytes,
                            height,
                            ..
                        } => {
                            let end = if height == 0 {
                                src_offset
                            } else {
                                src_offset + (height - 1) * src_pitch + width_bytes
                            };
                            assert!(
                                end <= total_pull_bytes,
                                "2D repack op reads outside card {card} pull area"
                            );
                        }
                    }
                }
                // Cross-check card pull byte total equals strictly the overlapping Spark ranks' sum,
                // strictly less than pulling all Sparks!
                let all_sparks_bytes: usize = rank_shares.iter().sum();
                assert!(
                    total_pull_bytes < all_sparks_bytes,
                    "TP2 card {card} must pull strictly less than full expert ({total_pull_bytes} vs {all_sparks_bytes})"
                );
                assert_eq!(spark_stages[overlapping[0]].local_intermediate, widths[overlapping[0]]);
            }
        }
    }
    Ok(())
}

/// `#1750` PR 1: `fitq2_rtx::Cards::<2>::check_partial_multi` preflights both TP2 cards' unified
/// partial arenas (for `P = 0` and `P > 0`), supports BOTH mount loading (`load(..., None)`) AND
/// `PushPolicy::Required` (`pushed()` returning 2 exact `RtxSet`s), and fails closed on missing
/// `rtx-tp2` package, missing `card1` (`rtx_world != 2`), or mismatched device/budget.
#[test]
fn v41_tp2_cards_check_partial_multi_preflight_push_and_fail_closed() -> Result<()> {
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::v41_plan_balanced_partial_fill_for_cards;
    use cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheCard;

    let (_fixture_dir, fixture) = build_live_rows_fixture()?;
    let library = Arc::new(fixture.load()?);
    for dev in 0..2 {
        fixture.configure_memory(&library, dev, 1 << 30)?;
    }
    fixture.immediate_copies(&library)?;
    let d0 = Device { library: &library, id: 0 };
    let d1 = Device { library: &library, id: 1 };

    let dir = tempfile::tempdir()?;
    let snap = dir.path().join("snap");
    write_sparse_v41_routed_fitq2(&snap)?;
    let view = routed_view(&snap)?;
    let catalog = open_routed_catalog(view)?;
    let view_ref = catalog.selected_view().context("selected_view")?;

    let package_name =
        cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu());
    let package_tp2 = dir.path().join("exl3").join(&package_name).join("rtx-tp2");
    let routed = RoutedPrograms {
        prefill: Policy::Exact,
        decode: Policy::Exact,
        c6_decode: false,
    };
    let decode_rows = 64usize;
    write_slot_programs(
        &package_tp2,
        ExpertGeometry::DEEPSEEK_V41,
        2,
        SlotClass::M,
        ExpertTileOrder::InputMajor,
        routed,
        false,
        decode_rows,
    )?;

    // Test both `P = 0` (pure partial) and `P = 1` (whole-pinned layer 0 + partial layers 1, 20).
    for pinned_p in [0usize, 1] {
        let mut rtx_layers_by_card = [Vec::new(), Vec::new()];
        for rank in 0..2 {
            if pinned_p == 1 {
                rtx_layers_by_card[rank].push((
                    0usize,
                    plan_partial_routed_layer_staging(
                        view_ref,
                        "layers.0.ffn",
                        2,
                        rank,
                        false,
                        false,
                        ExpertTileOrder::InputMajor,
                        &(0..6).collect::<Vec<_>>(),
                    )?,
                ));
            }
            for layer in [1usize, 20usize] {
                rtx_layers_by_card[rank].push((
                    layer,
                    plan_partial_routed_layer_staging(
                        view_ref,
                        &format!("layers.{layer}.ffn"),
                        2,
                        rank,
                        false,
                        false,
                        ExpertTileOrder::InputMajor,
                        &(0..8).collect::<Vec<_>>(),
                    )?,
                ));
            }
        }
        let arena0 = rank_arena_layout(0, "fitq2", &rising(&rtx_layers_by_card[0]))?;
        let arena1 = rank_arena_layout(1, "fitq2", &rising(&rtx_layers_by_card[1]))?;
        let pinned_set: BTreeSet<usize> = (0..pinned_p).collect();
        let (plan, _, _) = v41_plan_balanced_partial_fill_for_cards(
            view_ref,
            &pinned_set,
            &StartupFillBudget {
                boundary: ExpertSwapBoundary::Static,
                cache_bytes: 512 << 20,
                per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
                arena_alignment_bytes: 256,
                exec_workspace_bytes: 0,
                decode_lanes: 1,
                split_work_bytes: 0,
            },
            false,
            None,
            2,
        )?;
        let split = Fitq2SplitWorkSizing::compute(decode_rows, V41_HIDDEN, V41_TOPK, V41_EXPERTS, 2)?;
        let cache = Fitq2PartialCacheAdmission {
            plan,
            rtx_layers: rtx_layers_by_card[0].clone(),
            partial_layer_ids: vec![1, 20],
            arena_layout: arena0.clone(),
            card1: Some(Fitq2PartialCacheCard {
                rtx_layers: rtx_layers_by_card[1].clone(),
                arena_layout: arena1.clone(),
            }),
            spark_pool_mode: SparkPoolMode::Complete,
            workspace_rows: decode_rows,
            card_workspace: [0, 0],
            card_scratch: Vec::new(),
            split,
            online: None,
            saved_use: None,
            reference_off_onboard_layers: pinned_p,
            reference_off_arena_bytes: 0,
        };

        // 1. Mount path: check_partial_multi + load([d0, d1], None) succeeds for both ranks.
        let cards = fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            &package_tp2,
            [0, 1],
            &cache,
            routed,
        )?;
        let [w0, w1] = cards.load([d0, d1], None)?;
        assert_eq!(w0.device().id, 0);
        assert_eq!(w1.device().id, 1);

        // 2. Fail-closed checks:
        //    (a) Missing `card1` (`rtx_world == 1`) refused by `Cards::<2>::check_partial_multi`.
        let mut bad_single = cache.clone();
        bad_single.card1 = None;
        assert!(fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            &package_tp2,
            [0, 1],
            &bad_single,
            routed,
        )
        .is_err());

        //    (b) Missing `rtx-tp2` package directory fails closed.
        let missing_pkg = dir.path().join("nonexistent-rtx-tp2");
        assert!(fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            &missing_pkg,
            [0, 1],
            &cache,
            routed,
        )
        .is_err());

        //    (c) Undersized arena budget fails closed.
        let mut tiny_budget = cache.clone();
        tiny_budget.card1.as_mut().unwrap().arena_layout =
            cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                "tiny",
                vec![("w".into(), 256)],
            )?;
        assert!(fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            &package_tp2,
            [0, 1],
            &tiny_budget,
            routed,
        )
        .is_err());
    }
    Ok(())
}

/// Copy a slot package tree into an isolated per-test directory so parallel tests invoking
/// `install_cpu_slot_modules` never race on shared manifests or `libcuteafd_exl3.so` symlinks.
fn clone_slot_package(src: &std::path::Path) -> Result<tempfile::TempDir> {
    fn copy_tree(from: &std::path::Path, to: &std::path::Path) -> Result<()> {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let dst = to.join(entry.file_name());
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                copy_tree(&entry.path(), &dst)?;
            } else if file_type.is_file() {
                std::fs::copy(entry.path(), dst)?;
            }
        }
        Ok(())
    }
    let dir = tempfile::tempdir()?;
    copy_tree(src, dir.path())?;
    Ok(dir)
}

/// `#1750` PR 1: End-to-end 2x RTX V4.1 masked decode dispatch + TP2 combine across BOTH GPU 0
/// (`layers 0..19`, owner = 0 -> landing GPU 1 -> return to GPU 0) AND GPU 1 (`layers 20..39`,
/// owner = 1 -> landing GPU 1 -> stays on GPU 1), plus `skip_spark = true` enforcement and
/// `Storage::new_shared_only` (`P = 0` prefill savings).
#[test]
fn v41_tp2_masked_dispatch_and_combine_both_halves_and_skip_spark() -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_backbone_shared::tp2::Weights as SharedWeights,
        v41_block::FfnInput,
        v41_core_matrix::Step,
        v41_experts::tp2_ffn,
    };
    use crate::shared::experts::rtx::pair::OwnerWeights;
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::v41_plan_balanced_partial_fill_for_cards;
    use cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheCard;
    use std::rc::Rc;

    let (_fixture_dir, fixture) = build_live_rows_fixture()?;
    let library = Arc::new(fixture.load()?);
    for dev in 0..2 {
        fixture.configure_memory(&library, dev, 2 << 30)?;
    }
    fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.split_head_model(&library)?;
    fixture.immediate_copies(&library)?;
    let devices = [
        Device { library: &library, id: 0 },
        Device { library: &library, id: 1 },
    ];
    let full = full_synthetic_v41_fitq2();
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
    let view_ref = catalog.selected_view().context("selected_view")?;

    // Merge `full.manifest` (dense_trellis_k6 policies) + `reply_reduce_manifest_entry(256)` so
    // both `SharedWeights::load_in_with_programs` and `bind_reply_reduce` bind cleanly on CPU!
    let prog_dir = tempfile::tempdir()?;
    let prog_manifest = prog_dir.path().join("PROGRAMS.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
    let reduce_entry = reply_reduce_manifest_entry(256);
    doc["programs"]
        .as_array_mut()
        .context("programs array")?
        .push(reduce_entry);
    let all_entries: Vec<serde_json::Value> =
        doc["programs"].as_array().context("programs array")?.clone();
    std::fs::write(&prog_manifest, serde_json::to_vec(&doc)?)?;
    fixture.register_programs(&library, &all_entries)?;
    fixture.accept_program_launches(&library)?;
    let programs = library
        .programs()?
        .with_manifest_for_sms(&prog_manifest, 188)?;

    let private_pkg = clone_slot_package(&full.package_tp2)?;
    let package_tp2 = private_pkg.path();

    for decode_rows in [4usize, 128usize] {
        let routed = RoutedPrograms {
            prefill: Policy::Exact,
            decode: Policy::Exact,
            c6_decode: false,
        };
        let caps = routed.capacities(
            cuteafd_core::Exl3RowPolicy::for_geometry(ExpertGeometry::DEEPSEEK_V41),
            decode_rows,
        )?;
        let dirs: Vec<PathBuf> = caps
            .iter()
            .map(|&c| package_tp2.join(routed.export(c)))
            .collect();
        let cpu_modules =
            install_cpu_slot_modules(&dirs, ExpertGeometry::DEEPSEEK_V41, 2, SlotClass::M, 4)?;

        // Install shared TP2 weights for layers 0..22 on both GPUs (covering layer 0 pinned, layer 1
        // GPU-0 partial, layer 20 GPU-1 partial, and layer 21 complete skip_spark=true!).
        let shared: [Rc<Vec<SharedWeights<'_>>>; 2] = [0usize, 1]
            .map(|rank| -> Result<Rc<Vec<SharedWeights<'_>>>> {
                let mut vec = Vec::with_capacity(22);
                for layer in 0..22 {
                    let budget = SharedWeights::load_peak_device_bytes_for(&catalog, layer, rank)?;
                    vec.push(SharedWeights::load_in_with_programs(
                        devices[rank],
                        &catalog,
                        layer,
                        budget,
                        None,
                        Some(&programs),
                    )?);
                }
                Ok(Rc::new(vec))
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .ok()
            .expect("two shared ranks");

        // Verify `Storage::new_shared_only` (`P = 0` prefill) omits routed OwnerPair cleanly and uses
        // strictly less device memory than routed+shared storage.
        let shared_only_bytes = tp2_ffn::Storage::shared_only_storage_bytes(
            &library,
            &catalog,
            decode_rows as u32,
            decode_rows as u32,
            Step::Prefill,
        )?;
        let full_storage_bytes = tp2_ffn::Storage::exl3_storage_bytes(
            &library,
            &catalog,
            package_tp2,
            decode_rows as u32,
            decode_rows as u32,
            Step::Prefill,
            routed,
        )?;
        assert!(
            shared_only_bytes < full_storage_bytes,
            "decode_rows={decode_rows}: shared-only P=0 prefill ({shared_only_bytes} B) must save routed scratch vs full ({full_storage_bytes} B)"
        );
        let shared_only_storage = tp2_ffn::Storage::new_shared_only(
            shared.clone(),
            decode_rows as u32,
            decode_rows as u32,
            Step::Prefill,
        )?;
        let shared_only_wave = tp2_ffn::Wave::on_storage(shared_only_storage);
        assert!(!shared_only_wave.contains(0));
        assert!(shared_only_wave.contains_shared(0));
        assert!(shared_only_wave.contains_shared(20));

        // Stage layers:
        // - layer 0: whole-pinned
        // - layer 1: partial on GPU 0 (hot experts 0..6)
        // - layer 20: partial on GPU 1 (hot experts 10..16)
        // - layer 21: complete (skip_spark = true)
        let layer1_hot: BTreeSet<u32> = (0u32..6).collect();
        let layer20_hot: BTreeSet<u32> = (10u32..16).collect();
        let all_experts: Vec<usize> = (0..V41_EXPERTS).collect();
        let mut rtx_layers_by_card = [Vec::new(), Vec::new()];
        for rank in 0..2 {
            rtx_layers_by_card[rank].push((
                0usize,
                plan_partial_routed_layer_staging(
                    view_ref,
                    "layers.0.ffn",
                    2,
                    rank,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    &(0..6).collect::<Vec<_>>(),
                )?,
            ));
            rtx_layers_by_card[rank].push((
                1usize,
                plan_partial_routed_layer_staging(
                    view_ref,
                    "layers.1.ffn",
                    2,
                    rank,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    &(0..6).collect::<Vec<_>>(),
                )?,
            ));
            rtx_layers_by_card[rank].push((
                20usize,
                plan_partial_routed_layer_staging(
                    view_ref,
                    "layers.20.ffn",
                    2,
                    rank,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    &(10..16).collect::<Vec<_>>(),
                )?,
            ));
            let mut complete_l21 = plan_partial_routed_layer_staging(
                view_ref,
                "layers.21.ffn",
                2,
                rank,
                false,
                false,
                ExpertTileOrder::InputMajor,
                &all_experts,
            )?;
            // Mark layer 21 complete (`resident_experts = None` -> `skip_spark = true`).
            complete_l21.resident_experts = None;
            rtx_layers_by_card[rank].push((21usize, complete_l21));
        }

        let arena0 = rank_arena_layout(0, "fitq2", &rising(&rtx_layers_by_card[0]))?;
        let arena1 = rank_arena_layout(1, "fitq2", &rising(&rtx_layers_by_card[1]))?;
        let (plan, _, _) = v41_plan_balanced_partial_fill_for_cards(
            view_ref,
            &BTreeSet::from([0usize]),
            &StartupFillBudget {
                boundary: ExpertSwapBoundary::Static,
                cache_bytes: 512 << 20,
                per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
                arena_alignment_bytes: 256,
                exec_workspace_bytes: 0,
                decode_lanes: 1,
                split_work_bytes: 0,
            },
            false,
            None,
            2,
        )?;
        let split = Fitq2SplitWorkSizing::compute(decode_rows, V41_HIDDEN, V41_TOPK, V41_EXPERTS, 3)?;
        let cache = Fitq2PartialCacheAdmission {
            plan,
            rtx_layers: rtx_layers_by_card[0].clone(),
            partial_layer_ids: vec![1, 20, 21],
            arena_layout: arena0,
            card1: Some(Fitq2PartialCacheCard {
                rtx_layers: rtx_layers_by_card[1].clone(),
                arena_layout: arena1,
            }),
            spark_pool_mode: SparkPoolMode::Complete,
            workspace_rows: decode_rows,
            card_workspace: [0, 0],
            card_scratch: Vec::new(),
            split,
            online: None,
            saved_use: None,
            reference_off_onboard_layers: 1,
            reference_off_arena_bytes: 0,
        };

        let cards = fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            package_tp2,
            [0, 1],
            &cache,
            routed,
        )?;
        let routed_weights = cards.load(devices, None)?.map(OwnerWeights::Exl3);
        let tp2_wave = tp2_ffn::Wave::new_for_layers(
            routed_weights,
            shared,
            decode_rows as u32,
            [None, None],
        )?;

        // Build GPU-1 landing NativeTp4Wave with MockExchange + PartialExpertCache (landing_card = 1).
        let reduce = bind_reply_reduce(&programs)?;
        let mock = MockExchange::new_observed(
            &library,
            1,
            2,
            decode_rows,
            V41_HIDDEN * 2,
            V41_TOPK,
            V41_FP8_K32_ROW_BYTES as usize,
            true,
            false,
            Some(reduce),
            None,
        )?;
        // Poison freshly allocated staging arenas with 0xFF (`expert_id = u32::MAX >= 384`)
        // so any premature worker read ahead of queued `sm_copy_regions` deterministically fails
        // with "invalid native expert route" instead of depending on uninitialized heap bytes.
        mock.fill_staging(0xFF);
        let link = V41Link::from_mock(mock, 1, decode_rows as u32, 4);
        let mut transport = devices[1].own(|| NativeTp4Wave::with_link(&library, link))?;
        transport.install_tp2(tp2_wave)?;
        let w0 = transport.tp2_immutable_exl3_weights(0)?;
        let w1 = transport.tp2_immutable_exl3_weights(1)?;
        let partial = PartialExpertCache::new_multi_with_landing(
            "DeepSeek-V4.1-Flash",
            &library,
            &devices,
            1,
            V41_EXPERTS,
            decode_rows,
            &cache,
            &[],
            |card, layer_id| transport.tp2_fitq2_swap_target(card, layer_id),
            vec![vec![Box::new(w0)], vec![Box::new(w1)]],
        )?;
        assert_eq!(partial.landing_card(), 1);
        assert_eq!(partial.hot_plus_shared().buffer.device_id, 1);
        transport.get_mut().enable_masked_routes()?;
        transport
            .get_mut()
            .install_partial_cache(partial, BTreeSet::from([0usize]))?;

        // Check layer classification contracts.
        assert!(transport.has_local_layer(0));
        assert_eq!(transport.partial_layer_entry(0), None);
        assert!(!transport.has_local_layer(1));
        assert_eq!(transport.partial_layer_entry(1).map(|(_, s)| s), Some(false));
        assert!(!transport.has_local_layer(20));
        assert_eq!(transport.partial_layer_entry(20).map(|(_, s)| s), Some(false));
        assert!(!transport.has_local_layer(21));
        assert_eq!(transport.partial_layer_entry(21).map(|(_, s)| s), Some(true));

        let rt = tokio::runtime::Builder::new_current_thread().build()?;
        let live_counts: Vec<usize> = if decode_rows == 128 {
            vec![1, 5, 65, 128]
        } else {
            vec![1, decode_rows]
        };

        // Exercise BOTH layer 1 (owner = GPU 0 -> returns to GPU 0) AND layer 20 (owner = GPU 1 ->
        // stays on GPU 1) across every live row count, asserting exact Spark cold masks AND exact
        // masked `rtx_ids` executed on BOTH GPU 0 and GPU 1!
        for (layer, owner_gpu, expected_hot) in [
            (1usize, 0i32, &layer1_hot),
            (20usize, 1i32, &layer20_hot),
        ] {
            let owner_idx = owner_gpu as usize;
            let peer_idx = 1 - owner_idx;
            let dev = devices[owner_idx];
            let input_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 10240, TEST)?;
            let wire_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 5280, TEST)?;
            let ids_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
            let weights_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
            let router_stream = crate::shared::memory::device::Stream::new(dev)?;

            let owner_rtx_ids_buf = transport
                .partial_card_rtx_ids_buffer(owner_idx)
                .context("missing owner card rtx_ids")?;
            let peer_ids_buf = transport.tp2_peer_ids_buffer(peer_idx)?;
            assert_eq!(owner_rtx_ids_buf.device_id, owner_gpu);
            assert_eq!(peer_ids_buf.device_id, peer_idx as i32);

            for &m in &live_counts {
                // Poison the peer card's `peer_ids_buf` before each iteration so we prove
                // `tp2_ffn`'s peer copy actually populates the peer card's masked `rtx_ids`
                // rather than reading stale data from a previous step.
                let peer_poison: Vec<u8> = (0..m * V41_TOPK)
                    .flat_map(|_| (-99i32).to_le_bytes())
                    .collect();
                let peer_ids_slice = CuteafdDeviceBuffer {
                    bytes: m * V41_TOPK * 4,
                    ..peer_ids_buf
                };
                devices[peer_idx].run(|| library.copy_h2d(peer_ids_slice, &peer_poison))?;

                // Build distinct per-row route patterns covering all-hot (0x00), all-cold (0x3F),
                // alternating (0x2A), mixed hot/cold, and boundary expert IDs 0 & 383. Ensure
                // every row's 6 expert IDs are strictly distinct for BOTH `layer1_hot` (0..6) and
                // `layer20_hot` (10..16).
                let hot_vec: Vec<u32> = expected_hot.iter().copied().collect();
                let cold_zero_or_20 = if expected_hot.contains(&0) { 20 } else { 0 };
                let row_routes: Vec<[u32; V41_TOPK]> = (0..m)
                    .map(|r| match r % 5 {
                        0 => [hot_vec[0], hot_vec[1], hot_vec[2], hot_vec[3], hot_vec[4], hot_vec[5]],
                        1 => [100, 101, 102, 103, 104, 105],
                        2 => [hot_vec[0], 50, hot_vec[2], 60, hot_vec[4], 70],
                        3 => [cold_zero_or_20, hot_vec[1], 30, hot_vec[3], 200, 383],
                        _ => [383, hot_vec[5], hot_vec[0], 99, 45, hot_vec[2]],
                    })
                    .collect();
                let all_ids: Vec<u8> = row_routes
                    .iter()
                    .flat_map(|row| row.iter().flat_map(|id| id.to_ne_bytes()))
                    .collect();
                let all_w: Vec<u8> = (0..m * V41_TOPK)
                    .flat_map(|_| (1.0f32 / 6.0).to_ne_bytes())
                    .collect();
                let ids_slice = CuteafdDeviceBuffer {
                    bytes: m * 24,
                    ..ids_buf.buffer
                };
                let weights_slice = CuteafdDeviceBuffer {
                    bytes: m * 24,
                    ..weights_buf.buffer
                };
                let input_slice = CuteafdDeviceBuffer {
                    bytes: m * 10240,
                    ..input_buf.buffer
                };
                let wire_slice = CuteafdDeviceBuffer {
                    bytes: m * 5280,
                    ..wire_buf.buffer
                };
                dev.run(|| {
                    library.copy_h2d(input_slice, &vec![0u8; input_slice.bytes])?;
                    library.copy_h2d(wire_slice, &vec![0u8; wire_slice.bytes])?;
                    library.copy_h2d(ids_slice, &all_ids)?;
                    library.copy_h2d(weights_slice, &all_w)
                })?;

                let rows_meta: Vec<ExpertRow> = (0..m)
                    .map(|i| ExpertRow {
                        kind: ExpertV2SourceKind::Decode,
                        request_id: (i + 1) as u64,
                        position: i as u64,
                    })
                    .collect();
                let tokens: Vec<u64> = (0..m as u64).collect();
                let binding = QueryBinding::new(layer)?;
                let mut routed_out = test_decode_router_output(
                    layer,
                    m as u32,
                    &tokens,
                    input_slice,
                    wire_slice,
                    ids_slice,
                    weights_slice,
                    binding,
                );
                routed_out.stream = router_stream.raw;
                let ffn_in = FfnInput::for_test(layer, binding, input_slice, &tokens);

                // Clear prior recorded EXL3 launches and Spark waves before this step.
                for module in &cpu_modules {
                    Fixture::take_exl3_launches(module)?;
                }
                let _ = transport.mock_take_captured();

                let ticket = unsafe {
                    transport
                        .get_mut()
                        .dispatch_partial_decode_ffn(&routed_out, 1, &rows_meta)?
                };
                let out = rt.block_on(unsafe {
                    transport.get_mut().finish_partial_decode_tp2_ffn(
                        UsagePhase::Decode,
                        ticket,
                        &ffn_in,
                        &routed_out,
                    )
                })?;
                assert_eq!(
                    out.values.device_id, owner_gpu,
                    "cap={decode_rows} m={m} layer={layer} (owner GPU {owner_gpu}): output device mismatch"
                );
                assert_eq!(out.values.bytes, m * 10240);

                // 1. Assert BOTH GPU 0 and GPU 1 executed their TP2 routed half with masked IDs
                //    (catching a missing card half OR unmasked raw `ids_buf` passed to either card!).
                let mut route_launches = Vec::new();
                let mut core_count = 0usize;
                let mut sum_count = 0usize;
                for module in &cpu_modules {
                    for launch in Fixture::take_exl3_launches(module)? {
                        match launch.kind {
                            'r' => route_launches.push(launch),
                            'c' => core_count += 1,
                            's' => sum_count += 1,
                            _ => {}
                        }
                    }
                }
                assert_eq!(
                    route_launches.len(),
                    2,
                    "cap={decode_rows} m={m} layer={layer}: both TP2 cards must run route prep (got {})",
                    route_launches.len()
                );
                assert_eq!(
                    (core_count, sum_count),
                    (2, 2),
                    "cap={decode_rows} m={m} layer={layer}: both TP2 cards must execute core+sum"
                );
                for launch in &route_launches {
                    assert_eq!(launch.rows, m);
                }
                let launched_id_ptrs: BTreeSet<usize> =
                    route_launches.iter().map(|l| l.ptrs[0]).collect();
                let expected_id_ptrs = BTreeSet::from([
                    owner_rtx_ids_buf.ptr as usize,
                    peer_ids_buf.ptr as usize,
                ]);
                assert_eq!(
                    launched_id_ptrs, expected_id_ptrs,
                    "cap={decode_rows} m={m} layer={layer}: both GPU 0 and GPU 1 must execute masked rtx_ids (never raw ids_buf={:#x})",
                    ids_buf.buffer.ptr as usize
                );

                // Drain streams first so the CPU peer-ordering fixture executes queued
                // `copy_peer_async` ops (which real GPU hardware already completed before
                // `stream.complete()` returned) before we read back BOTH cards' executed `rtx_ids`.
                router_stream.drain()?;
                fixture.forget_peer_operations(&library)?;

                // 2. Read back executed `rtx_ids` from BOTH GPU 0 and GPU 1!
                let read_i32_ids = |device: Device<'_>, buf: CuteafdDeviceBuffer| -> Result<Vec<i32>> {
                    let slice = CuteafdDeviceBuffer {
                        bytes: m * V41_TOPK * 4,
                        ..buf
                    };
                    let mut raw = vec![0u8; slice.bytes];
                    device.run(|| library.copy_d2h_quiescent(&mut raw, slice))?;
                    Ok(raw
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect())
                };
                let (gpu0_ids, gpu1_ids) = if owner_idx == 0 {
                    (
                        read_i32_ids(devices[0], owner_rtx_ids_buf)?,
                        read_i32_ids(devices[1], peer_ids_buf)?,
                    )
                } else {
                    (
                        read_i32_ids(devices[0], peer_ids_buf)?,
                        read_i32_ids(devices[1], owner_rtx_ids_buf)?,
                    )
                };

                // 3. Inspect captured Spark wire wave and assert exact complementarity with BOTH
                //    GPU 0 and GPU 1 executed `rtx_ids` on every (row, slot)!
                let captured = transport.mock_take_captured();
                assert_eq!(
                    captured.len(),
                    1,
                    "cap={decode_rows} m={m} layer={layer}: expected exactly 1 masked Spark wave"
                );
                let cap = &captured[0];
                assert_ne!(
                    cap.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
                    0,
                    "cap={decode_rows} m={m} layer={layer}: missing MASKED_ROUTES flag"
                );
                assert_eq!(cap.header.layer_id, layer as u32);
                let masks = cap
                    .route_masks
                    .as_ref()
                    .context("masked TP2 decode wave must carry route_masks")?;
                assert_eq!(masks.len(), m, "cap={decode_rows} m={m} layer={layer}: masks len");

                for (r, slots) in row_routes.iter().enumerate() {
                    let mut expected_mask = 0u32;
                    for (k, &eid) in slots.iter().enumerate() {
                        let is_hot = expected_hot.contains(&eid);
                        let got_gpu0 = gpu0_ids[r * V41_TOPK + k];
                        let got_gpu1 = gpu1_ids[r * V41_TOPK + k];
                        let got_cold = ((masks[r] >> k) & 1) == 1;
                        if is_hot {
                            assert_eq!(
                                got_gpu0, eid as i32,
                                "cap={decode_rows} m={m} layer={layer} r={r} k={k}: GPU 0 missed hot expert {eid}"
                            );
                            assert_eq!(
                                got_gpu1, eid as i32,
                                "cap={decode_rows} m={m} layer={layer} r={r} k={k}: GPU 1 missed hot expert {eid}"
                            );
                            assert!(
                                !got_cold,
                                "cap={decode_rows} m={m} layer={layer} r={r} k={k}: hot expert {eid} leaked to Spark cold mask"
                            );
                        } else {
                            expected_mask |= 1u32 << k;
                            assert_eq!(
                                got_gpu0, -1,
                                "cap={decode_rows} m={m} layer={layer} r={r} k={k}: cold expert {eid} leaked to GPU 0"
                            );
                            assert_eq!(
                                got_gpu1, -1,
                                "cap={decode_rows} m={m} layer={layer} r={r} k={k}: cold expert {eid} leaked to GPU 1"
                            );
                            assert!(
                                got_cold,
                                "cap={decode_rows} m={m} layer={layer} r={r} k={k}: cold expert {eid} missing from Spark cold mask"
                            );
                        }
                    }
                    assert_eq!(
                        masks[r], expected_mask,
                        "cap={decode_rows} m={m} layer={layer} r={r}: Spark cold mask mismatch"
                    );
                }
            }
        }

        // Whole-pinned layer 0 executes locally on BOTH TP2 cards with ZERO Spark waves!
        {
            let m = decode_rows.min(4);
            let dev = devices[0];
            let binding = QueryBinding::new(0)?;
            let tokens: Vec<u64> = (0..m as u64).collect();
            let input_buf = crate::shared::memory::device::Allocation::new(dev, m * 10240, TEST)?;
            let wire_buf = crate::shared::memory::device::Allocation::new(dev, m * 5280, TEST)?;
            let ids_buf = crate::shared::memory::device::Allocation::new(dev, m * 24, TEST)?;
            let weights_buf = crate::shared::memory::device::Allocation::new(dev, m * 24, TEST)?;
            let all_ids: Vec<u8> = (0..m)
                .flat_map(|_| [0u32, 1, 2, 3, 4, 5].into_iter().flat_map(u32::to_ne_bytes))
                .collect();
            let all_w: Vec<u8> = (0..m * V41_TOPK)
                .flat_map(|_| (1.0f32 / 6.0).to_ne_bytes())
                .collect();
            dev.run(|| {
                library.copy_h2d(input_buf.buffer, &vec![0u8; input_buf.buffer.bytes])?;
                library.copy_h2d(wire_buf.buffer, &vec![0u8; wire_buf.buffer.bytes])?;
                library.copy_h2d(ids_buf.buffer, &all_ids)?;
                library.copy_h2d(weights_buf.buffer, &all_w)
            })?;
            let routed_out = test_decode_router_output(
                0,
                m as u32,
                &tokens,
                input_buf.buffer,
                wire_buf.buffer,
                ids_buf.buffer,
                weights_buf.buffer,
                binding,
            );
            let ffn_in = FfnInput::for_test(0, binding, input_buf.buffer, &tokens);
            for module in &cpu_modules {
                Fixture::take_exl3_launches(module)?;
            }
            let _ = transport.mock_take_captured();
            let out = rt.block_on(unsafe {
                transport
                    .get_mut()
                    .execute_tp2_ffn(UsagePhase::Decode, &ffn_in, &routed_out)
            })?;
            assert_eq!(out.values.device_id, 0);
            assert_eq!(out.values.bytes, m * 10240);
            assert!(
                transport.mock_take_captured().is_empty(),
                "cap={decode_rows}: whole-pinned layer 0 must send 0 Spark waves"
            );
            let r_count: usize = cpu_modules
                .iter()
                .map(|module| {
                    Fixture::take_exl3_launches(module)
                        .unwrap()
                        .into_iter()
                        .filter(|l| l.kind == 'r')
                        .count()
                })
                .sum();
            assert_eq!(r_count, 2, "cap={decode_rows}: whole-pinned layer 0 must run both TP2 cards");
        }

        // Layer 21 (`skip_spark = true`) MUST fail closed if mistakenly dispatched through masked Spark path!
        {
            let dev = devices[1];
            let tokens: Vec<u64> = (0..decode_rows as u64).collect();
            let rows_meta: Vec<ExpertRow> = (0..decode_rows)
                .map(|i| ExpertRow {
                    kind: ExpertV2SourceKind::Decode,
                    request_id: (i + 1) as u64,
                    position: i as u64,
                })
                .collect();
            let binding = QueryBinding::new(21)?;
            let input_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 10240, TEST)?;
            let wire_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 5280, TEST)?;
            let ids_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
            let weights_buf =
                crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
            let router_stream = crate::shared::memory::device::Stream::new(dev)?;
            let mut routed_out = test_decode_router_output(
                21,
                decode_rows as u32,
                &tokens,
                input_buf.buffer,
                wire_buf.buffer,
                ids_buf.buffer,
                weights_buf.buffer,
                binding,
            );
            routed_out.stream = router_stream.raw;
            let _ = transport.mock_take_captured();
            let err = unsafe {
                transport
                    .get_mut()
                    .dispatch_partial_decode_ffn(&routed_out, 1, &rows_meta)
            }
            .err()
            .expect("skip_spark=true layer must refuse masked Spark dispatch");
            assert!(
                err.to_string().contains("skip_spark=true"),
                "unexpected error: {err:#}"
            );
            assert!(
                transport.mock_take_captured().is_empty(),
                "refused skip_spark=true dispatch must emit 0 Spark waves"
            );
            router_stream.drain()?;
        }

        transport.get_mut().retire_link();
    }
    Ok(())
}

/// Review #6165 Nit 2: Cancellation and shutdown with a two-card masked decode wave in flight
/// across BOTH `owner = 0` (cross-device GPU 0 -> GPU 1) and `owner = 1` (GPU 1):
/// 1. Dropped unlanded masked `NativePartialDecodeTicket` followed by `release_waits` + `retire_link`.
/// 2. In-flight `finish_partial_decode_tp2_ffn` future cancelled/dropped mid-flight (exercising
///    `tp2_ffn` cancellation guard + unlanded `Waves` ticket), followed by `release_waits` + `retire_link`.
/// 3. Unlanded masked wave dropped directly through `Drop for NativeTp4Wave` without explicit `retire_link`.
/// All three must complete cleanly without hang or cross-device CUDA event/stream error.
#[test]
fn v41_tp2_partial_decode_cancellation_and_shutdown_in_flight() -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_backbone_shared::tp2::Weights as SharedWeights,
        v41_block::FfnInput,
        v41_experts::tp2_ffn,
    };
    use crate::shared::experts::rtx::pair::OwnerWeights;
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::v41_plan_balanced_partial_fill_for_cards;
    use cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheCard;
    use std::future::Future;
    use std::rc::Rc;
    use std::task::{Context as TaskContext, RawWaker, RawWakerVTable, Waker};

    fn noop_waker() -> Waker {
        unsafe fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        unsafe fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        // SAFETY: trivial stateless no-op waker for single-poll cancellation tests.
        unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
    }

    let (_fixture_dir, fixture) = build_live_rows_fixture()?;
    let library = Arc::new(fixture.load()?);
    for dev in 0..2 {
        fixture.configure_memory(&library, dev, 2 << 30)?;
    }
    fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.split_head_model(&library)?;
    fixture.immediate_copies(&library)?;
    let devices = [
        Device { library: &library, id: 0 },
        Device { library: &library, id: 1 },
    ];
    let full = full_synthetic_v41_fitq2();
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
    let view_ref = catalog.selected_view().context("selected_view")?;

    let prog_dir = tempfile::tempdir()?;
    let prog_manifest = prog_dir.path().join("PROGRAMS.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
    doc["programs"]
        .as_array_mut()
        .context("programs array")?
        .push(reply_reduce_manifest_entry(256));
    let all_entries: Vec<serde_json::Value> =
        doc["programs"].as_array().context("programs array")?.clone();
    std::fs::write(&prog_manifest, serde_json::to_vec(&doc)?)?;
    fixture.register_programs(&library, &all_entries)?;
    fixture.accept_program_launches(&library)?;
    let programs = library
        .programs()?
        .with_manifest_for_sms(&prog_manifest, 188)?;

    let private_pkg = clone_slot_package(&full.package_tp2)?;
    let package_tp2 = private_pkg.path();

    let decode_rows = 4usize;
    let routed = RoutedPrograms {
        prefill: Policy::Exact,
        decode: Policy::Exact,
        c6_decode: false,
    };
    let caps = routed.capacities(
        cuteafd_core::Exl3RowPolicy::for_geometry(ExpertGeometry::DEEPSEEK_V41),
        decode_rows,
    )?;
    let dirs: Vec<PathBuf> = caps
        .iter()
        .map(|&c| package_tp2.join(routed.export(c)))
        .collect();
    let _cpu_modules =
        install_cpu_slot_modules(&dirs, ExpertGeometry::DEEPSEEK_V41, 2, SlotClass::M, 4)?;

    let shared: [Rc<Vec<SharedWeights<'_>>>; 2] = [0usize, 1]
        .map(|rank| -> Result<Rc<Vec<SharedWeights<'_>>>> {
            let mut vec = Vec::with_capacity(21);
            for layer in 0..21 {
                let budget = SharedWeights::load_peak_device_bytes_for(&catalog, layer, rank)?;
                vec.push(SharedWeights::load_in_with_programs(
                    devices[rank],
                    &catalog,
                    layer,
                    budget,
                    None,
                    Some(&programs),
                )?);
            }
            Ok(Rc::new(vec))
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .ok()
        .expect("two shared ranks");

    let mut rtx_layers_by_card = [Vec::new(), Vec::new()];
    for rank in 0..2 {
        for (layer, hot) in [(1usize, 0..6), (20usize, 10..16)] {
            rtx_layers_by_card[rank].push((
                layer,
                plan_partial_routed_layer_staging(
                    view_ref,
                    &format!("layers.{layer}.ffn"),
                    2,
                    rank,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    &hot.collect::<Vec<_>>(),
                )?,
            ));
        }
    }
    let arena0 = rank_arena_layout(0, "fitq2", &rising(&rtx_layers_by_card[0]))?;
    let arena1 = rank_arena_layout(1, "fitq2", &rising(&rtx_layers_by_card[1]))?;
    let (plan, _, _) = v41_plan_balanced_partial_fill_for_cards(
        view_ref,
        &BTreeSet::new(),
        &StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 512 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        },
        false,
        None,
        2,
    )?;
    let split = Fitq2SplitWorkSizing::compute(decode_rows, V41_HIDDEN, V41_TOPK, V41_EXPERTS, 2)?;
    let cache = Fitq2PartialCacheAdmission {
        plan,
        rtx_layers: rtx_layers_by_card[0].clone(),
        partial_layer_ids: vec![1, 20],
        arena_layout: arena0,
        card1: Some(Fitq2PartialCacheCard {
            rtx_layers: rtx_layers_by_card[1].clone(),
            arena_layout: arena1,
        }),
        spark_pool_mode: SparkPoolMode::Complete,
        workspace_rows: decode_rows,
        card_workspace: [0, 0],
        card_scratch: Vec::new(),
        split,
        online: None,
        saved_use: None,
        reference_off_onboard_layers: 0,
        reference_off_arena_bytes: 0,
    };

    let build_transport = || -> Result<crate::shared::memory::device::DeviceOwner<'_, NativeTp4Wave<'_>>> {
        let cards = fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            package_tp2,
            [0, 1],
            &cache,
            routed,
        )?;
        let routed_weights = cards.load(devices, None)?.map(OwnerWeights::Exl3);
        let tp2_wave = tp2_ffn::Wave::new_for_layers(
            routed_weights,
            shared.clone(),
            decode_rows as u32,
            [None, None],
        )?;
        let reduce = bind_reply_reduce(&programs)?;
        let mock = MockExchange::new_observed(
            &library,
            1,
            2,
            decode_rows,
            V41_HIDDEN * 2,
            V41_TOPK,
            V41_FP8_K32_ROW_BYTES as usize,
            true,
            false,
            Some(reduce),
            None,
        )?;
        // Poison freshly allocated staging arenas with 0xFF (`expert_id = u32::MAX >= 384`)
        // so any premature worker read ahead of queued `sm_copy_regions` deterministically fails
        // with "invalid native expert route" instead of depending on uninitialized heap bytes.
        mock.fill_staging(0xFF);
        let link = V41Link::from_mock(mock, 1, decode_rows as u32, 4);
        let mut transport = devices[1].own(|| NativeTp4Wave::with_link(&library, link))?;
        transport.install_tp2(tp2_wave)?;
        let w0 = transport.tp2_immutable_exl3_weights(0)?;
        let w1 = transport.tp2_immutable_exl3_weights(1)?;
        let partial = PartialExpertCache::new_multi_with_landing(
            "DeepSeek-V4.1-Flash",
            &library,
            &devices,
            1,
            V41_EXPERTS,
            decode_rows,
            &cache,
            &[],
            |card, layer_id| transport.tp2_fitq2_swap_target(card, layer_id),
            vec![vec![Box::new(w0)], vec![Box::new(w1)]],
        )?;
        transport.get_mut().enable_masked_routes()?;
        transport.get_mut().install_partial_cache(partial, BTreeSet::new())?;
        Ok(transport)
    };

    let rows_meta: Vec<ExpertRow> = (0..decode_rows)
        .map(|i| ExpertRow {
            kind: ExpertV2SourceKind::Decode,
            request_id: (i + 1) as u64,
            position: i as u64,
        })
        .collect();
    let tokens: Vec<u64> = (0..decode_rows as u64).collect();
    let all_w: Vec<u8> = (0..decode_rows * V41_TOPK)
        .flat_map(|_| (1.0f32 / 6.0).to_ne_bytes())
        .collect();

    for (layer, owner_gpu, ids_data) in [
        (1usize, 0i32, [0u32, 1, 2, 100, 200, 300]),
        (20usize, 1i32, [10u32, 11, 12, 1, 2, 3]),
    ] {
        let dev = devices[owner_gpu as usize];
        let input_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 10240, TEST)?;
        let wire_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 5280, TEST)?;
        let ids_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
        let weights_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
        let all_ids: Vec<u8> = (0..decode_rows)
            .flat_map(|_| ids_data.iter().flat_map(|id| id.to_ne_bytes()))
            .collect();
        dev.run(|| {
            library.copy_h2d(input_buf.buffer, &vec![0u8; input_buf.buffer.bytes])?;
            library.copy_h2d(wire_buf.buffer, &vec![0u8; wire_buf.buffer.bytes])?;
            library.copy_h2d(ids_buf.buffer, &all_ids)?;
            library.copy_h2d(weights_buf.buffer, &all_w)
        })?;
        let router_stream = crate::shared::memory::device::Stream::new(dev)?;
        let binding = QueryBinding::new(layer)?;
        let mut routed_out = test_decode_router_output(
            layer,
            decode_rows as u32,
            &tokens,
            input_buf.buffer,
            wire_buf.buffer,
            ids_buf.buffer,
            weights_buf.buffer,
            binding,
        );
        routed_out.stream = router_stream.raw;

        // (a) Drop unlanded masked ticket before finish, then release_waits + drain router_stream
        //     + retire_link + drop (draining cross-device `router_stream` before freeing arenas/control).
        {
            let mut transport = build_transport()?;
            let ticket = unsafe {
                transport
                    .get_mut()
                    .dispatch_partial_decode_ffn(&routed_out, 1, &rows_meta)?
            };
            drop(ticket);
            transport.get_mut().release_waits();
            router_stream.drain()?;
            transport.get_mut().retire_link();
            drop(transport);
            crate::shared::spark_waves::healthy()?;
        }

        // (c) Drop `NativeTp4Wave` directly with an unlanded two-card masked wave in flight
        //     (proving `Drop` drains/releases cleanly even when `retire_link` was not called).
        {
            let mut transport = build_transport()?;
            let ticket = unsafe {
                transport
                    .get_mut()
                    .dispatch_partial_decode_ffn(&routed_out, 1, &rows_meta)?
            };
            drop(ticket);
            drop(transport);
            crate::shared::spark_waves::healthy()?;
        }

        router_stream.drain()?;
    }

    // (b) Hold streams back via queued-copy readiness (`Poll::Pending`), assert `Poll::Pending` on
    //     `finish_partial_decode_tp2_ffn` across BOTH `owner = 0` and `owner = 1`, and cancel/drop
    //     the future genuinely mid-flight before shutdown.
    fixture.queued_experts(&library)?;
    for (layer, owner_gpu, ids_data) in [
        (1usize, 0i32, [0u32, 1, 2, 100, 200, 300]),
        (20usize, 1i32, [10u32, 11, 12, 1, 2, 3]),
    ] {
        let dev = devices[owner_gpu as usize];
        let input_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 10240, TEST)?;
        let wire_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 5280, TEST)?;
        let ids_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
        let weights_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
        let hold_buf = crate::shared::memory::device::Allocation::new(dev, 64, TEST)?;
        let all_ids: Vec<u8> = (0..decode_rows)
            .flat_map(|_| ids_data.iter().flat_map(|id| id.to_ne_bytes()))
            .collect();
        dev.run(|| {
            library.copy_h2d(input_buf.buffer, &vec![0u8; input_buf.buffer.bytes])?;
            library.copy_h2d(wire_buf.buffer, &vec![0u8; wire_buf.buffer.bytes])?;
            library.copy_h2d(ids_buf.buffer, &all_ids)?;
            library.copy_h2d(weights_buf.buffer, &all_w)
        })?;
        let router_stream = crate::shared::memory::device::Stream::new(dev)?;
        let binding = QueryBinding::new(layer)?;
        let mut routed_out = test_decode_router_output(
            layer,
            decode_rows as u32,
            &tokens,
            input_buf.buffer,
            wire_buf.buffer,
            ids_buf.buffer,
            weights_buf.buffer,
            binding,
        );
        routed_out.stream = router_stream.raw;
        let ffn_in = FfnInput::for_test(layer, binding, input_buf.buffer, &tokens);

        let mut transport = build_transport()?;
        fixture.advance_queued_experts(&library, 65536)?;
        let ticket = unsafe {
            transport
                .get_mut()
                .dispatch_partial_decode_ffn(&routed_out, 1, &rows_meta)?
        };
        // Regression guard for `#1789`: under `queued_experts`, `sm_copy_regions` and
        // `cuda_stream_write_value32(Staged, 1)` stay queued together, so pausing before
        // `advance_queued_experts` must never let the worker read `0xFF`-poisoned staging.
        std::thread::sleep(std::time::Duration::from_millis(5));
        crate::shared::spark_waves::healthy()?;
        fixture.advance_queued_experts(&library, 65536)?;
        // Queue one unadvanced async upload on `router_stream` so `cuda_stream_query` reports
        // pending (`0`) and `finish_partial_decode_tp2_ffn` suspends deterministically mid-flight.
        let hold_bytes = [0u8; 4];
        dev.run(|| unsafe {
            library.copy_h2d_async(hold_buf.buffer, &hold_bytes, router_stream.raw)
        })?;
        let waker = noop_waker();
        let mut cx = TaskContext::from_waker(&waker);
        {
            let mut fut = std::pin::pin!(unsafe {
                transport.get_mut().finish_partial_decode_tp2_ffn(
                    UsagePhase::Decode,
                    ticket,
                    &ffn_in,
                    &routed_out,
                )
            });
            assert!(
                matches!(fut.as_mut().poll(&mut cx), std::task::Poll::Pending),
                "layer {layer} owner {owner_gpu}: expected Poll::Pending so cancellation drops mid-flight"
            );
            // Drop `fut` while genuinely mid-flight (`Poll::Pending`) to exercise cancellation guard.
        }
        fixture.advance_queued_experts(&library, 65536)?;
        transport.get_mut().release_waits();
        router_stream.drain()?;
        transport.get_mut().retire_link();
        drop(transport);
        crate::shared::spark_waves::healthy()?;
    }
    Ok(())
}

/// `#1750` PR 2: End-to-end 2x RTX `plan == server` parity for BOTH `EXPERT_SWAP_BOUNDARY=static`
/// AND `EXPERT_SWAP_BOUNDARY=on` across `Onboard::Auto`, `Count(0)` (`P=0`), and `Count(4)` (`P>0`),
/// `2×4` (asymmetric straddling pull areas) & `2×6` (symmetric pull areas) Sparks, `DECODE_ROWS=32`
/// & `64`, AND unset `DECODE_LANES` at `CONCURRENCY=16` (proving auto `decode_lanes = 1` parity
/// between `cuteafd plan` and `serve-native`, while explicit `DECODE_LANES=2` still fails closed!).
/// Verifies identical `pool_tokens`, `onboard_layers`, `spark_leftover_bytes`, `host_ledger`,
/// `tp2.peak_bytes[0..2]`, `other_bytes == 0` on both GPUs, `OWNER_PULL_AREA` on both GPUs for `on`,
/// `split_hot_shared` on GPU 1 only, zero `LATE_STREAM_SLABS`, and `[UNQUALIFIED_WORK]` warning.
#[test]
fn v41_tp2_plan_and_server_admission_parity_static_and_on() -> Result<()> {
    use crate::cli::EngramPlacementArg;
    use crate::shared::prefix::HostCachePlacementArg;
    use cuteafd_loader_placement::placement::{ArchContext, OnboardSetting};
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions, ExpertPlacement, MediaMode, PlanInput, PlanOptions,
    };

    let full = full_synthetic_v41_fitq2();
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
    // 56 GiB/card simulates 96 GiB cards after a large KV pool / sidecars leave ~15..20 layers'
    // worth of VRAM per card for partial expert caching (TJ Ask #486 elastic VRAM scenario).
    let rtx_total = 56usize << 30;
    let host_180g = (180u64 << 30, 160u64 << 30);
    let prefill_rows = 2048u32;
    let prefill_waves = 1u8;
    let concurrency = 16u32;
    let prefix_entries = 4u32;
    let pool_tokens = 262_144u64;

    let mode = crate::families::deepseek_v41::v41_tensors::head_mode(&catalog);
    let map = crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder();
    let target_layout = crate::families::deepseek_v41::weight_layout::target_layout(
        &catalog,
        Some(map),
        true,
        mode,
        false,
        false,
    )?;
    let fp8_json: serde_json::Value = serde_json::from_slice(&std::fs::read(
        full.share.join("V41_FP8_AOT.json"),
    )?)?;
    let package_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
    let arch_ctx = ArchContext::coordinator(rtx_total as u64, None).context_bytes;
    let mod_bytes = v41_placement::admission::MODULE_BYTES;
    let preweight_used = arch_ctx + mod_bytes;
    let memory = vec![(rtx_total - usize::try_from(preweight_used)?, rtx_total); 2];
    let native_lib = full.share.join("libcuteafd_native.so");
    let cap_120g = 120u64 << 30;

    let canonical_host_owners =
        |ledger: &cuteafd_core::memory_layout::HostLayout| -> Vec<(String, u64)> {
            let mut entries: Vec<(String, u64)> = ledger
                .items
                .iter()
                .map(|i| (format!("{:?}:{}", i.category, i.group), i.bytes))
                .collect();
            entries.sort();
            entries
        };

    // 1. Verify BOTH `static` and `on` on 2x RTX:
    //    - When `DECODE_LANES` is unset (`None`), BOTH `cuteafd plan` and `serve-native`
    //      automatically resolve `1` decode lane and fit cleanly.
    //    - Explicit `DECODE_LANES=2` fails closed with an actionable refusal in BOTH `plan`
    //      and `serve-native::normalize_serving`.
    //    - `EXPERT_SWAP_BOUNDARY=off` keeps auto `2` lanes on 2x RTX at `concurrency = 16`.
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let auto_lane_opts = PlanOptions {
            vision: MediaMode::Auto,
            audio: MediaMode::Off,
            decode_lanes: None,
            fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
            fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
            placement: ExpertPlacement::from_spark_ranks(4),
            spark_budget_bytes: Some(cap_120g),
            coordinator_gpu_budget_bytes: rtx_total as u64,
            inventory_host_memory: Some(host_180g),
            layout: Some(LayoutOptions {
                host_memory: Some(host_180g),
                rtx_bytes: vec![rtx_total as u64; 2],
                force_gpu_embedding: true,
                spark_allocation_budget_bytes: Some(cap_120g),
                host_cache_placement: HostCachePlacementMode::Local,
                engram_placement: EngramPlacementMode::Local,
                fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
                fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
                onboard: Some(OnboardSetting::Auto),
                prefill_rows: u64::from(prefill_rows),
                prefill_unit_rows: Some(u64::from(prefill_rows)),
                prefill_waves: u64::from(prefill_waves),
                prefill_lanes: u64::from(prefill_waves),
                prefill_reserve_rows: Some(u64::from(prefill_waves) * u64::from(prefill_rows)),
                decode_lanes: 2, // overwritten by resolved `report.decode_lanes`
                decode_rows: 64,
                context_tokens: 32_768,
                pool_tokens: Some(pool_tokens),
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
        let policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(cap_120g),
            ..Default::default()
        };
        let auto_report = policy.scoped(|| {
            PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?
                .plan(&auto_lane_opts)
        })?;
        assert!(
            auto_report.fits && auto_report.placement_supported,
            "{boundary}: 2x RTX with unset DECODE_LANES must auto-resolve 1 lane and fit: {:?}",
            auto_report.hints
        );
        assert_eq!(auto_report.decode_lanes, 1, "{boundary}");

        let mut two_lane_opts = auto_lane_opts;
        two_lane_opts.decode_lanes = Some(2);
        let err = policy
            .scoped(|| {
                PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?
                    .plan(&two_lane_opts)
            })
            .err()
            .expect("explicit DECODE_LANES=2 on 2x RTX paging must fail")
            .to_string();
        assert!(
            err.contains("requires 1 decode lane") && err.contains("DECODE_LANES=1"),
            "{boundary}: explicit DECODE_LANES=2 must fail with actionable hint, got: {err}"
        );
    }

    // Also verify `serve-native` auto-resolves `decode_lanes = 1` when unset (`None`) under
    // `static`/`on` on 2x RTX at `concurrency = 16`, keeps `2` for `off`, preserves explicit `2`
    // in `resolved_decode_lanes`, and refuses explicit `2` in `normalize_serving` with an actionable hint.
    {
        let off_args = parse_serve_args(&["--rtx-gpus", "2", "--concurrency", "16"])?;
        assert_eq!(off_args.resolved_decode_lanes(), 2);
        for flag in ["static", "on"] {
            let mut auto_args = parse_serve_args(&[
                "--rtx-gpus",
                "2",
                "--concurrency",
                "16",
                "--expert-swap-boundary",
                flag,
            ])?;
            assert_eq!(auto_args.resolved_decode_lanes(), 1, "{flag} auto decode_lanes");
            assert_eq!(super::normalize_serving(&mut auto_args)?, 1, "{flag} normalize_serving");
            assert_eq!(auto_args.decode_lanes, Some(1), "{flag} normalized decode_lanes");
            let mut explicit2 = parse_serve_args(&[
                "--rtx-gpus",
                "2",
                "--concurrency",
                "16",
                "--decode-lanes",
                "2",
                "--expert-swap-boundary",
                flag,
            ])?;
            assert_eq!(explicit2.resolved_decode_lanes(), 2, "{flag} explicit decode_lanes=2");
            let serve_err = super::normalize_serving(&mut explicit2).unwrap_err().to_string();
            assert!(
                serve_err.contains("requires 1 decode lane") && serve_err.contains("DECODE_LANES=1"),
                "{flag}: serve explicit --decode-lanes 2 must fail with actionable hint, got: {serve_err}"
            );
        }
    }

    // 2. Verify exact `plan == server` parity across BOTH `static` and `on`, `Auto`/`Count(0)`/`Count(4)`,
    //    `4` & `6` Sparks, `decode_rows = 32` & `64` (without drafting, V4.1's boot verify demand cap is 64;
    //    `decode_rows = 128` is covered in `expert_cache::v41_dual_rtx_online_admission_matrix_*`),
    //    with `DECODE_LANES` UNSET (`None`, auto -> 1)!
    let cases: &[(ExpertSwapBoundary, admission::LocalLayers, usize, u32)] = &[
        (ExpertSwapBoundary::Static, admission::LocalLayers::Auto, 4, 64),
        (ExpertSwapBoundary::Static, admission::LocalLayers::Count(0), 4, 64),
        (ExpertSwapBoundary::On, admission::LocalLayers::Auto, 4, 64),
        (ExpertSwapBoundary::On, admission::LocalLayers::Count(0), 4, 32),
        (ExpertSwapBoundary::On, admission::LocalLayers::Count(4), 6, 64),
        (ExpertSwapBoundary::On, admission::LocalLayers::Auto, 6, 64),
    ];

    for &(boundary, onboard, spark_ranks, decode_rows) in cases {
        let label = format!("{boundary}/{onboard:?}/{spark_ranks}xSpark/r{decode_rows}");
        let spark_peers: Vec<std::net::SocketAddr> = (1..=spark_ranks)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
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
            1,
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(prefill_rows),
            2,
            usize::from(prefill_waves),
            u64::from(concurrency),
            mode,
            false,
        )?;
        let transport = v41_placement::owners::transports(
            u64::from(decode_rows),
            1,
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
            v41_placement::owners::TargetOwners::new(fixed_weights, target, 2, transport, marks)?;
        let (experts, workspace) = v41_placement::expert_inventory(
            &catalog,
            &full.manifest,
            u64::from(prefill_rows),
            2,
            188,
            usize::from(prefill_waves),
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(decode_rows),
            1,
            launch_prefill_exact,
            decode_plan.clone(),
        )?;
        // Leave `decode_lanes: None` in BOTH `PlanOptions` and `ServeNative` argv to prove
        // auto-resolution to `1` decode lane stays in lockstep!
        // Plan and serve independently open a saved file. Keep the other static
        // case cold so parity covers both startup paths.
        use cuteafd_loader_placement::placement::saved_use::{SavedUseDir, StartOrder};
        let usage = tempfile::tempdir()?;
        let warm = boundary == ExpertSwapBoundary::Static && matches!(onboard, admission::LocalLayers::Auto);
        let folder = || warm.then(|| SavedUseDir::new(usage.path()));
        if warm {
            let routed: Vec<_> = (0..V41_ROUTED_LAYERS).collect();
            let view = catalog.selected_view().context("missing selected view")?;
            let start = StartOrder::new(None, folder().as_ref(), view, &routed, V41_EXPERTS);
            let mut saved = start.saved().unwrap().as_ref().clone();
            let mut hits = vec![0; V41_EXPERTS];
            hits[V41_EXPERTS / 2..].fill(10);
            saved.add(V41_ROUTED_LAYERS - 1, 10, &hits);
            saved.write()?;
        }
        let plan_opts = PlanOptions {
            vision: MediaMode::Auto,
            audio: MediaMode::Off,
            decode_lanes: None,
            decode_rows: Some(decode_rows),
            fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
            fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
            placement: ExpertPlacement::from_spark_ranks(spark_ranks),
            spark_budget_bytes: Some(cap_120g),
            coordinator_gpu_budget_bytes: rtx_total as u64,
            inventory_host_memory: Some(host_180g),
            layout: Some(LayoutOptions {
                host_memory: Some(host_180g),
                rtx_bytes: vec![rtx_total as u64; 2],
                force_gpu_embedding: true,
                spark_allocation_budget_bytes: Some(cap_120g),
                host_cache_placement: HostCachePlacementMode::Local,
                engram_placement: EngramPlacementMode::Local,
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
                decode_lanes: 2, // overwritten by `PlanInput::plan` auto-resolved `report.decode_lanes == 1`
                decode_rows,
                context_tokens: 32_768,
                pool_tokens: Some(pool_tokens),
                concurrency: u64::from(concurrency),
                mimo_prefix_entries: u64::from(prefix_entries),
                expert_usage: false,
                native_mtp_layers: 0,
                physical_sms: Some(188),
                workspace_manifest: Some(full.manifest.clone()),
                expert_swap_boundary: boundary,
                saved_use: folder(),
                ..Default::default()
            }),
            ..Default::default()
        };

        let peers_csv = spark_peers
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let boundary_str = boundary.to_string();
        let Commands::ServeNative(mut daemon_args) = Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            full.snap.to_str().context("snap")?,
            "--native-lib",
            native_lib.to_str().context("lib")?,
            "--peers",
            &peers_csv,
            "--rtx-gpus",
            "2",
            "--prefill-batch-tokens",
            &prefill_rows.to_string(),
            "--prefill-waves",
            &prefill_waves.to_string(),
            "--prefill-reserve-rows",
            &(u32::from(prefill_waves) * prefill_rows).to_string(),
            "--decode-rows",
            &decode_rows.to_string(),
            "--concurrency",
            &concurrency.to_string(),
            "--max-context-tokens",
            "32768",
            "--pool-tokens",
            &pool_tokens.to_string(),
            "--prefix-cache-entries",
            &prefix_entries.to_string(),
            "--expert-swap-boundary",
            &boundary_str,
        ])?
        .command
        else {
            anyhow::bail!("expected serve-native");
        };
        daemon_args.rtx_expert_layers = onboard;
        daemon_args.embedding_placement = Some(crate::shared::token_io::EmbedPlacement::Gpu);
        daemon_args.vision_peers = Some(
            if spark_ranks == 6 {
                "10.55.0.1:19541"
            } else {
                "10.55.0.3:19541"
            }
            .into(),
        );
        daemon_args.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        daemon_args.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
        daemon_args.prefix.host_cache_placement = HostCachePlacementArg::Local;
        daemon_args.engram_placement = EngramPlacementArg::Local;
        daemon_args.mapped_scale_preload_gib =
            cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        daemon_args.expert_usage = false;
        daemon_args.saved_use = folder();
        assert_eq!(daemon_args.resolved_decode_lanes(), 1, "{label}");

        let policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(cap_120g),
            ..Default::default()
        };
        let plan_report = policy.scoped(|| {
            PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?
                .plan(&plan_opts)
        })?;
        ensure!(
            plan_report.fits && plan_report.placement_supported,
            "{label}: 2x RTX plan refused: {:?}",
            plan_report.hints
        );
        assert_eq!(plan_report.decode_lanes, 1, "{label}: plan auto decode_lanes");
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
                        &[0, 0],
                        0,
                        &target_owners.fixed,
                        &target_layout.ranks,
                        &[],
                        None,
                        &[preweight_used, preweight_used],
                        host_180g,
                        admission::SparkEngramCommitSelection::Policy,
                        Some(&catalog),
                    )
                })
            },
        )?;
        let logs = log_cap.events.lock().unwrap().clone();
        assert!(
            logs.iter()
                .any(|(lvl, msg)| *lvl == tracing::Level::INFO && msg.contains("EXPERT_SWAP_BOUNDARY=")),
            "{label}: active 2x RTX admission must log at INFO"
        );

        let plan_pl = plan_report.solver_placement.as_ref().unwrap();
        assert_eq!(plan_pl.pool_tokens, daemon.placement.pool_tokens, "{label}");
        assert_eq!(plan_pl.onboard_layers, daemon.placement.onboard_layers, "{label}");
        let expected_p = match onboard {
            admission::LocalLayers::Count(p) => p,
            _ => 0,
        };
        assert_eq!(daemon.placement.onboard_layers, expected_p, "{label}");
        assert_eq!(
            plan_report.spark_leftover_bytes.as_deref(),
            Some(daemon.spark_leftover_bytes.as_slice()),
            "{label}: Spark leftovers must match byte-for-byte"
        );
        assert_eq!(
            canonical_host_owners(plan_report.host_ledger.as_ref().unwrap()),
            canonical_host_owners(&daemon.host_ledger),
            "{label}: host ledger owners must match byte-for-byte"
        );
        let cache = daemon
            .partial_expert_cache
            .as_ref()
            .with_context(|| format!("{label}: expected admitted 2x RTX partial_expert_cache"))?;
        assert_eq!(cache.rtx_world(), 2, "{label}");
        if warm {
            assert_eq!(cache.plan.fill_order[0], V41_ROUTED_LAYERS - 1);
            assert!(cache.saved_use.is_some());
        }
        assert!(cache.card1.is_some(), "{label}");
        assert_eq!(cache.online.is_some(), boundary.is_online(), "{label}");
        assert!(daemon.partial_cache_fallback.is_none(), "{label}");
        assert_eq!(
            plan_pl.tp2.as_ref().unwrap().peak_bytes,
            daemon.placement.tp2.as_ref().unwrap().peak_bytes,
            "{label}: 2x RTX TP2 peak_bytes must match between plan and server"
        );
        for gpu in 0..2 {
            assert!(
                daemon.placement.items[gpu].iter().all(|i| i.group != "other"),
                "{label}: GPU {gpu} had 'other' owner"
            );
            assert!(
                daemon.placement.items[gpu].iter().any(|i| i.group == OWNER_LANE_META),
                "{label}"
            );
            assert!(
                daemon.placement.items[gpu].iter().any(|i| i.group == OWNER_SPLIT_WORK),
                "{label}"
            );
            assert_eq!(
                daemon.placement.items[gpu].iter().any(|i| i.group == OWNER_PULL_AREA),
                boundary.is_online(),
                "{label}: GPU {gpu} OWNER_PULL_AREA mismatch"
            );
            assert!(
                daemon.placement.items[gpu]
                    .iter()
                    .all(|i| i.group != v41_placement::streams::LATE_STREAM_SLABS),
                "{label}: 2x RTX GPU {gpu} must not charge LATE_STREAM_SLABS"
            );
        }
        if let Some(online) = cache.online.as_ref() {
            let pull0 = online.sizing.card_pull(0)?.pull_area_logical_bytes;
            let pull1 = online.sizing.card_pull(1)?.pull_area_logical_bytes;
            if spark_ranks == 4 {
                assert!(
                    pull1 > pull0,
                    "{label}: 4-Spark GPU 1 straddling pull area ({pull1}) must exceed GPU 0 ({pull0})"
                );
            } else {
                assert_eq!(
                    pull0, pull1,
                    "{label}: 6-Spark pull areas must match"
                );
            }
        }
        // `split_hot_shared` must be charged ONLY on GPU 1!
        let alloc_ids: BTreeSet<&str> = daemon
            .solved
            .facts
            .allocations
            .iter()
            .map(|a| a.id.as_str())
            .collect();
        assert!(!alloc_ids.contains("v41.expert_cache.0.split_hot_shared"), "{label}");
        assert!(alloc_ids.contains("v41.expert_cache.1.split_hot_shared"), "{label}");
        assert_eq!(
            alloc_ids.contains("v41.expert_cache.0.pull_area"),
            boundary.is_online(),
            "{label}"
        );
        assert_eq!(
            alloc_ids.contains("v41.expert_cache.1.pull_area"),
            boundary.is_online(),
            "{label}"
        );

        // 2x RTX MUST emit the `[UNQUALIFIED_WORK]` warning!
        let swap_warnings: Vec<_> = plan_report
            .unqualified_work_warnings
            .iter()
            .filter(|w| w.area == "expert_swap_boundary")
            .collect();
        assert_eq!(swap_warnings.len(), 1, "{label}");
        assert!(swap_warnings[0].cell.contains("2xRTX"), "{label}");
        assert!(
            swap_warnings[0].cell.contains(&format!("boundary={boundary}")),
            "{label}"
        );
        assert!(swap_warnings[0].format().contains(UNQUALIFIED_WORK_MARKER), "{label}");
    }
    Ok(())
}

/// Review #6165 IMPORTANT #1 (extended for BOTH `static` and `on` + end-to-end tight-Spark
/// `plan == server` `off` fallback): End-to-end 2x RTX `plan == server` parity with
/// `pool_tokens: None` (automatic KV pool) on a tight 2x RTX pair for BOTH `Onboard::Auto` and
/// `Onboard::Layers(0)` across BOTH `EXPERT_SWAP_BOUNDARY=static` AND `EXPERT_SWAP_BOUNDARY=on`:
/// - Baseline `EXPERT_SWAP_BOUNDARY=off` succeeds with 1+ whole layers and a sub-2M pool.
/// - `EXPERT_SWAP_BOUNDARY=static` and `on` with `pool_tokens: None` succeed monotonically for
///   BOTH `Auto` and `Layers(0)` (`pool_tokens >= off_pool_tokens`, `other_bytes == 0`, zero
///   `LATE_STREAM_SLABS`, `OWNER_PULL_AREA` on both GPUs for `on`, exact `plan == server` parity
///   on `pool_tokens`, `onboard_layers`, `tp2.peak_bytes`, `spark_leftover_bytes`, and `host_ledger`).
/// - Under `Onboard::Auto` when Sparks cannot hold all 40 layers (tight `spark_cap`), BOTH `plan`
///   and `server` execute their `solve_off_min1` fallback end-to-end and agree identically on
///   `onboard_layers >= 1`, `pool_tokens`, `spark_leftover_bytes`, `host_ledger`, and `other_bytes == 0`!
#[test]
fn v41_tp2_plan_and_server_parity_auto_pool_tight_cards_auto_and_zero() -> Result<()> {
    use crate::cli::EngramPlacementArg;
    use crate::shared::prefix::HostCachePlacementArg;
    use cuteafd_loader_placement::placement::{ArchContext, OnboardSetting};
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions, ExpertPlacement, MediaMode, PlanInput, PlanOptions,
    };

    let full = full_synthetic_v41_fitq2();
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
    // Tight 2x RTX pair (16 GiB/card): fits dense core + 1 whole layer with a sub-target KV pool
    // under `off`, so Pass 1 with `pool_tokens: None` under `Auto` genuinely lands on 0 whole
    // layers and grows the automatic KV pool right up to the zero-layer partial floor!
    let rtx_total = 16usize << 30;
    let host_180g = (180u64 << 30, 160u64 << 30);
    let spark_ranks = 4usize;
    let prefill_rows = 2048u32;
    let prefill_waves = 1u8;
    let decode_lanes = 1u8;
    let decode_rows = 64u32;
    let concurrency = 16u32;
    let prefix_entries = 4u32;

    let mode = crate::families::deepseek_v41::v41_tensors::head_mode(&catalog);
    let map = crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder();
    let target_layout = crate::families::deepseek_v41::weight_layout::target_layout(
        &catalog,
        Some(map),
        true,
        mode,
        false,
        false,
    )?;
    let fp8_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(full.share.join("V41_FP8_AOT.json"))?)?;
    let package_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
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
        2,
        usize::from(prefill_waves),
        u64::from(concurrency),
        mode,
        false,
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
        v41_placement::owners::TargetOwners::new(fixed_weights, target, 2, transport, marks)?;
    let arch_ctx = ArchContext::coordinator(rtx_total as u64, None).context_bytes;
    let mod_bytes = v41_placement::admission::MODULE_BYTES;
    let preweight_used = arch_ctx + mod_bytes;
    let memory = vec![(rtx_total - usize::try_from(preweight_used)?, rtx_total); 2];
    let spark_peers: Vec<std::net::SocketAddr> = (1..=spark_ranks)
        .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
        .collect();
    let peers_csv = spark_peers
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let native_lib = full.share.join("libcuteafd_native.so");
    let cap_120g = 120u64 << 30;

    let canonical_host_owners =
        |ledger: &cuteafd_core::memory_layout::HostLayout| -> Vec<(String, u64)> {
            let mut entries: Vec<(String, u64)> = ledger
                .items
                .iter()
                .map(|i| (format!("{:?}:{}", i.category, i.group), i.bytes))
                .collect();
            entries.sort();
            entries
        };

    let run_pair = |boundary: ExpertSwapBoundary,
                    onboard: admission::LocalLayers,
                    spark_cap: u64|
     -> Result<(cuteafd_loader_plan::plan::PlanReport, admission::Admitted)> {
        let (experts, workspace) = v41_placement::expert_inventory(
            &catalog,
            &full.manifest,
            u64::from(prefill_rows),
            2,
            188,
            usize::from(prefill_waves),
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(decode_rows),
            decode_lanes,
            launch_prefill_exact,
            decode_plan.clone(),
        )?;
        let plan_opts = PlanOptions {
            vision: MediaMode::Auto,
            audio: MediaMode::Off,
            decode_lanes: if boundary.is_enabled() { None } else { Some(decode_lanes) },
            fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
            fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request::EXACT,
            placement: ExpertPlacement::from_spark_ranks(spark_ranks),
            spark_budget_bytes: Some(spark_cap),
            coordinator_gpu_budget_bytes: rtx_total as u64,
            inventory_host_memory: Some(host_180g),
            layout: Some(LayoutOptions {
                host_memory: Some(host_180g),
                rtx_bytes: vec![rtx_total as u64; 2],
                force_gpu_embedding: true,
                spark_allocation_budget_bytes: Some(spark_cap),
                host_cache_placement: HostCachePlacementMode::Local,
                engram_placement: EngramPlacementMode::Local,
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
                pool_tokens: None, // Automatic KV pool!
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

        let mut argv = vec![
            "cuteafd".to_string(),
            "serve-native".to_string(),
            "--snapshot".to_string(),
            full.snap.to_str().context("snap")?.to_string(),
            "--native-lib".to_string(),
            native_lib.to_str().context("lib")?.to_string(),
            "--peers".to_string(),
            peers_csv.clone(),
            "--rtx-gpus".to_string(),
            "2".to_string(),
            "--prefill-batch-tokens".to_string(),
            prefill_rows.to_string(),
            "--prefill-waves".to_string(),
            prefill_waves.to_string(),
            "--prefill-reserve-rows".to_string(),
            (u32::from(prefill_waves) * prefill_rows).to_string(),
            "--decode-rows".to_string(),
            decode_rows.to_string(),
            "--concurrency".to_string(),
            concurrency.to_string(),
            "--max-context-tokens".to_string(),
            "32768".to_string(),
            "--prefix-cache-entries".to_string(),
            prefix_entries.to_string(),
            "--expert-swap-boundary".to_string(),
            boundary.to_string(),
        ];
        if !boundary.is_enabled() {
            argv.push("--decode-lanes".to_string());
            argv.push(decode_lanes.to_string());
        }
        let Commands::ServeNative(mut daemon_args) = Cli::try_parse_from(&argv)?.command else {
            anyhow::bail!("expected serve-native");
        };
        daemon_args.rtx_expert_layers = onboard;
        daemon_args.embedding_placement = Some(crate::shared::token_io::EmbedPlacement::Gpu);
        daemon_args.vision_peers = Some("10.55.0.3:19541".into());
        daemon_args.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        daemon_args.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
        daemon_args.prefix.host_cache_placement = HostCachePlacementArg::Local;
        daemon_args.engram_placement = EngramPlacementArg::Local;
        daemon_args.mapped_scale_preload_gib =
            cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        daemon_args.expert_usage = false;
        assert_eq!(daemon_args.resolved_decode_lanes(), 1);

        let policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(spark_cap),
            ..Default::default()
        };
        let plan_report = policy.scoped(|| {
            PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?
                .plan(&plan_opts)
        })?;
        let minimum = usize::from(!boundary.is_enabled());
        let daemon = policy.scoped(|| {
            admission::resolve_with_owners_for_host_with_catalog_policy(
                &daemon_args,
                &memory,
                experts,
                workspace,
                &[0, 0],
                minimum,
                &target_owners.fixed,
                &target_layout.ranks,
                &[],
                None,
                &[preweight_used, preweight_used],
                host_180g,
                admission::SparkEngramCommitSelection::Policy,
                Some(&catalog),
            )
        })?;
        Ok((plan_report, daemon))
    };

    // Baseline `off` on tight 2x 25 GiB cards with `pool_tokens: None`: succeeds with >= 1 layer.
    let (off_plan, off_daemon) = run_pair(
        ExpertSwapBoundary::Off,
        admission::LocalLayers::Auto,
        cap_120g,
    )?;
    ensure!(
        off_plan.fits && off_plan.placement_supported,
        "tight 2x RTX off baseline must succeed: {:?}",
        off_plan.hints
    );
    let off_pl = off_plan.solver_placement.as_ref().unwrap();
    assert_eq!(off_pl.pool_tokens, off_daemon.placement.pool_tokens);
    assert_eq!(off_pl.onboard_layers, off_daemon.placement.onboard_layers);
    assert_eq!(
        off_daemon.placement.onboard_layers, 1,
        "16 GiB tight pair should force off baseline to exactly 1 whole layer (pool={})",
        off_daemon.placement.pool_tokens
    );

    // 1 & 2. Both `Auto` and `Count(0)` across BOTH `static` AND `on` with `pool_tokens: None`
    //        MUST succeed monotonically with `other_bytes == 0`, zero `LATE_STREAM_SLABS`, and
    //        exact `plan == server` parity!
    let mut all40_spark_used = 0u64;
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        for onboard in [admission::LocalLayers::Auto, admission::LocalLayers::Count(0)] {
            let (plan_report, daemon) = run_pair(boundary, onboard, cap_120g)?;
            ensure!(
                plan_report.fits && plan_report.placement_supported,
                "tight 2x RTX {boundary} pool_tokens=None refused {onboard:?}: {:?}",
                plan_report.hints
            );
            assert_eq!(plan_report.decode_lanes, 1, "{boundary}/{onboard:?}");
            let plan_pl = plan_report.solver_placement.as_ref().unwrap();
            assert_eq!(plan_pl.pool_tokens, daemon.placement.pool_tokens, "{boundary}/{onboard:?}");
            assert_eq!(plan_pl.onboard_layers, daemon.placement.onboard_layers, "{boundary}/{onboard:?}");
            assert_eq!(daemon.placement.onboard_layers, 0, "{boundary}/{onboard:?}");
            assert!(
                daemon.placement.pool_tokens >= off_daemon.placement.pool_tokens,
                "{boundary}/{onboard:?}: automatic pool ({}) must be monotonic vs off ({})",
                daemon.placement.pool_tokens,
                off_daemon.placement.pool_tokens
            );
            assert_eq!(
                plan_pl.tp2.as_ref().unwrap().peak_bytes,
                daemon.placement.tp2.as_ref().unwrap().peak_bytes,
                "{boundary}/{onboard:?}: TP2 peak_bytes must match between plan and server"
            );
            assert_eq!(
                plan_report.spark_leftover_bytes.as_deref(),
                Some(daemon.spark_leftover_bytes.as_slice()),
                "{boundary}/{onboard:?}: Spark leftovers must match byte-for-byte"
            );
            assert_eq!(
                canonical_host_owners(plan_report.host_ledger.as_ref().unwrap()),
                canonical_host_owners(&daemon.host_ledger),
                "{boundary}/{onboard:?}: host ledger must match byte-for-byte"
            );
            let cache = daemon
                .partial_expert_cache
                .as_ref()
                .with_context(|| format!("{boundary}/{onboard:?}: expected admitted partial cache"))?;
            assert!(cache.plan.cached_expert_count >= 1, "{boundary}/{onboard:?}");
            assert_eq!(cache.online.is_some(), boundary.is_online(), "{boundary}/{onboard:?}");
            assert!(daemon.partial_cache_fallback.is_none(), "{boundary}/{onboard:?}");
            for gpu in 0..2 {
                assert!(
                    daemon.placement.items[gpu].iter().all(|i| i.group != "other"),
                    "{boundary}/{onboard:?}: GPU {gpu} had 'other' owner"
                );
                assert!(
                    daemon.placement.items[gpu]
                        .iter()
                        .all(|i| i.group != v41_placement::streams::LATE_STREAM_SLABS),
                    "{boundary}/{onboard:?}: GPU {gpu} must not charge LATE_STREAM_SLABS"
                );
                if boundary.is_online() {
                    assert!(
                        daemon.placement.items[gpu]
                            .iter()
                            .any(|i| i.group == cuteafd_core::expert_cache::OWNER_PULL_AREA),
                        "{boundary}/{onboard:?}: GPU {gpu} missing OWNER_PULL_AREA"
                    );
                }
            }
            if boundary == ExpertSwapBoundary::Static
                && matches!(onboard, admission::LocalLayers::Count(0))
            {
                let min_left = daemon
                    .spark_leftover_bytes
                    .iter()
                    .copied()
                    .min()
                    .unwrap_or(0);
                all40_spark_used = cap_120g.saturating_sub(min_left);
            }
        }
    }

    // 2b. End-to-end tight-Spark fallback parity (`plan` AND `serve` both execute `solve_off_min1`):
    //     Choose a Spark cap that fits plain `off` in BOTH `plan` (`memory_layout`) and `serve`
    //     (`v41_spark_leftover_bytes`), yet is strictly below the 40-layer Spark demand so `Auto`
    //     with `pool_tokens: None` falls back cleanly to `off` (>= 1 layer) in BOTH `plan` and
    //     `serve` across BOTH `static` and `on`!
    {
        let min_off_left = off_daemon
            .spark_leftover_bytes
            .iter()
            .copied()
            .min()
            .unwrap_or(0);
        let off_spark_used = cap_120g.saturating_sub(min_off_left);
        let off_plan_spark_used = off_plan
            .memory_layout
            .as_ref()
            .expect("off_plan memory_layout")
            .devices
            .iter()
            .filter(|d| d.name().starts_with("spark"))
            .map(|d| d.used_bytes())
            .max()
            .unwrap_or(0);
        let off_spark_floor = off_spark_used.max(off_plan_spark_used);
        assert!(
            off_spark_floor < all40_spark_used,
            "off Spark floor (serve={off_spark_used}, plan={off_plan_spark_used}, onboard={}) \
             must be strictly below 40-layer Spark demand ({all40_spark_used})",
            off_daemon.placement.onboard_layers
        );
        let tight_spark_cap = off_spark_floor + (all40_spark_used - off_spark_floor) / 2;
        assert!(tight_spark_cap > off_spark_floor && tight_spark_cap < all40_spark_used);

        let (off_tight_plan, off_tight_daemon) =
            run_pair(ExpertSwapBoundary::Off, admission::LocalLayers::Auto, tight_spark_cap)?;
        ensure!(
            off_tight_plan.fits && off_tight_plan.placement_supported,
            "plain off baseline must fit at tight_spark_cap={tight_spark_cap}: {:?}",
            off_tight_plan.hints
        );
        assert_eq!(
            off_tight_plan.solver_placement.as_ref().unwrap().onboard_layers,
            off_tight_daemon.placement.onboard_layers
        );

        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let (fb_plan, fb_daemon) =
                run_pair(boundary, admission::LocalLayers::Auto, tight_spark_cap)?;
            ensure!(
                fb_plan.fits && fb_plan.placement_supported,
                "tight Spark cap {boundary} Auto must fall back cleanly to off in plan: {:?}",
                fb_plan.hints
            );
            let fb_plan_pl = fb_plan.solver_placement.as_ref().unwrap();
            assert_eq!(fb_plan_pl.pool_tokens, fb_daemon.placement.pool_tokens, "{boundary}");
            assert_eq!(fb_plan_pl.onboard_layers, fb_daemon.placement.onboard_layers, "{boundary}");
            assert!(
                fb_daemon.placement.onboard_layers >= 1,
                "{boundary}: tight Spark Auto fallback must recover >= 1 whole layer"
            );
            assert!(
                fb_daemon.partial_expert_cache.is_none(),
                "{boundary}: expected fallback to off without partial cache, got onboard={} (off={}), \
                 pool={} (off={}), tight_spark_cap={tight_spark_cap}, off_spark_used={off_spark_used}, \
                 off_plan_spark_used={off_plan_spark_used}, all40_spark_used={all40_spark_used}, \
                 fb_leftovers={:?}, cached_experts={:?}",
                fb_daemon.placement.onboard_layers,
                off_daemon.placement.onboard_layers,
                fb_daemon.placement.pool_tokens,
                off_daemon.placement.pool_tokens,
                fb_daemon.spark_leftover_bytes,
                fb_daemon.partial_expert_cache.as_ref().map(|c| (c.plan.pinned_layer_count, c.plan.cached_expert_count)),
            );
            assert!(
                matches!(
                    fb_daemon.partial_cache_fallback,
                    Some(cuteafd_loader_placement::placement::expert_cache::PartialCacheFallback::SparkCapacityShortfall { .. })
                ),
                "{boundary}: expected SparkCapacityShortfall, got {:?}",
                fb_daemon.partial_cache_fallback
            );
            assert_eq!(
                fb_plan.spark_leftover_bytes.as_deref(),
                Some(fb_daemon.spark_leftover_bytes.as_slice()),
                "{boundary}: fallback Spark leftovers must match between plan and server"
            );
            assert_eq!(
                canonical_host_owners(fb_plan.host_ledger.as_ref().unwrap()),
                canonical_host_owners(&fb_daemon.host_ledger),
                "{boundary}: fallback host ledger must match between plan and server"
            );
            for gpu in 0..2 {
                assert!(
                    fb_daemon.placement.items[gpu].iter().all(|i| i.group != "other"),
                    "{boundary}: fallback GPU {gpu} had 'other' owner"
                );
            }
        }
    }

    // 3. Tiny explicit partial budget (< 1 partial expert) on tight 2x RTX with `pool_tokens: None`:
    //    - `Auto` MUST NOT refuse: it cleanly recovers to `off` with >= 1 whole layer!
    //    - Explicit `Count(0)` MUST refuse with an accurate message (never blaming `auto`!).
    {
        let (experts, workspace) = v41_placement::expert_inventory(
            &catalog,
            &full.manifest,
            u64::from(prefill_rows),
            2,
            188,
            usize::from(prefill_waves),
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(decode_rows),
            decode_lanes,
            launch_prefill_exact,
            decode_plan.clone(),
        )?;
        let Commands::ServeNative(mut auto_args) = Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            full.snap.to_str().context("snap")?,
            "--native-lib",
            native_lib.to_str().context("lib")?,
            "--peers",
            &peers_csv,
            "--rtx-gpus",
            "2",
            "--prefill-batch-tokens",
            &prefill_rows.to_string(),
            "--prefill-waves",
            &prefill_waves.to_string(),
            "--prefill-reserve-rows",
            &(u32::from(prefill_waves) * prefill_rows).to_string(),
            "--decode-rows",
            &decode_rows.to_string(),
            "--concurrency",
            &concurrency.to_string(),
            "--max-context-tokens",
            "32768",
            "--prefix-cache-entries",
            &prefix_entries.to_string(),
            "--expert-swap-boundary",
            "static",
        ])?
        .command
        else {
            anyhow::bail!("expected serve-native");
        };
        auto_args.rtx_expert_layers = admission::LocalLayers::Auto;
        auto_args.embedding_placement = Some(crate::shared::token_io::EmbedPlacement::Gpu);
        auto_args.vision_peers = Some("10.55.0.3:19541".into());
        auto_args.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        auto_args.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
        auto_args.prefix.host_cache_placement = HostCachePlacementArg::Local;
        auto_args.engram_placement = EngramPlacementArg::Local;
        auto_args.mapped_scale_preload_gib =
            cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        auto_args.expert_usage = false;
        auto_args.expert_static_budget_bytes = Some(1 << 20);

        let policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(cap_120g),
            ..Default::default()
        };
        let fb_daemon = policy.scoped(|| {
            admission::resolve_with_owners_for_host_with_catalog_policy(
                &auto_args,
                &memory,
                experts.clone(),
                workspace.clone(),
                &[0, 0],
                0,
                &target_owners.fixed,
                &target_layout.ranks,
                &[],
                None,
                &[preweight_used, preweight_used],
                host_180g,
                admission::SparkEngramCommitSelection::Policy,
                Some(&catalog),
            )
        })?;
        assert!(
            fb_daemon.placement.onboard_layers >= 1,
            "Auto with sub-1-expert partial budget must fall back to >= 1 whole layer"
        );
        assert_eq!(fb_daemon.placement.pool_tokens, off_daemon.placement.pool_tokens);
        assert!(fb_daemon.partial_expert_cache.is_none());
        for gpu in 0..2 {
            assert!(
                fb_daemon.placement.items[gpu].iter().all(|i| i.group != "other"),
                "fallback GPU {gpu} had 'other' owner"
            );
        }

        let mut zero_args = auto_args;
        zero_args.rtx_expert_layers = admission::LocalLayers::Count(0);
        let zero_err = policy
            .scoped(|| {
                admission::resolve_with_owners_for_host_with_catalog_policy(
                    &zero_args,
                    &memory,
                    experts,
                    workspace,
                    &[0, 0],
                    0,
                    &target_owners.fixed,
                    &target_layout.ranks,
                    &[],
                    None,
                    &[preweight_used, preweight_used],
                    host_180g,
                    admission::SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                )
            })
            .err()
            .expect("explicit Count(0) with sub-1-expert partial budget must fail")
            .to_string();
        assert!(
            zero_err.contains("RTX_EXPERT_LAYERS=0") && zero_err.contains("single partial expert"),
            "explicit Count(0) refusal should be accurate, got: {zero_err}"
        );
    }
    Ok(())
}

/// Pure-CPU dual-card fault-injecting `#1518` pull client for testing V4.1 2× RTX atomic
/// split-half pull/repack commits and peer-card failure rollbacks.
struct DualCardFaultPullClient {
    spark_world: usize,
    boards: [Board; 2],
    serial: u64,
    tickets: Vec<(Ticket, u8, Vec<u8>, State)>,
    rank_share_bytes: Vec<u32>,
}
impl DualCardFaultPullClient {
    fn new(rank_share_bytes: Vec<u32>) -> Self {
        let spark_world = rank_share_bytes.len();
        Self {
            spark_world,
            boards: [Board::default(), Board::default()],
            serial: 0,
            tickets: Vec::new(),
            rank_share_bytes,
        }
    }
    fn last_for_card(&self, card: u8) -> (Ticket, Vec<u8>) {
        self.tickets
            .iter()
            .rev()
            .find(|(_, c, _, _)| *c == card)
            .map(|(t, _, ranks, _)| (*t, ranks.clone()))
            .expect("ticket for card")
    }
    fn set_state(&mut self, ticket: Ticket, state: State) {
        if let Some(entry) = self.tickets.iter_mut().find(|(t, _, _, _)| *t == ticket) {
            entry.3 = state;
        }
    }
}
struct SharedDualCardFaultPull(Arc<Mutex<DualCardFaultPullClient>>);
impl ExpertPullClient for SharedDualCardFaultPull {
    fn spark_world(&self) -> usize {
        self.0.lock().unwrap().spark_world
    }
    fn card_count(&self) -> usize {
        2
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
    fn request(&self, key: ExpertKey, offset: u64) -> Result<Ticket, PullError> {
        let ranks: Vec<u8> = (0..self.spark_world() as u8).collect();
        self.request_on_card(key, 0, offset, &ranks)
    }
    fn request_on_card(
        &self,
        _key: ExpertKey,
        card: u8,
        _offset: u64,
        ranks: &[u8],
    ) -> Result<Ticket, PullError> {
        let mut g = self.0.lock().unwrap();
        g.serial += 1;
        let serial = g.serial;
        let ticket = g.boards[usize::from(card)].open(serial).ok_or(PullError::Full)?;
        g.tickets.push((ticket, card, ranks.to_vec(), State::Queued));
        Ok(ticket)
    }
    fn state(&self, ticket: Ticket) -> State {
        self.0
            .lock()
            .unwrap()
            .tickets
            .iter()
            .find(|(t, _, _, _)| *t == ticket)
            .map_or(State::Closed, |(_, _, _, s)| *s)
    }
    fn cancel(&self, ticket: Ticket) {
        let mut g = self.0.lock().unwrap();
        if let Some(entry) = g.tickets.iter_mut().find(|(t, _, _, _)| *t == ticket) {
            if !entry.3.ended() {
                entry.3 = State::Cancelled;
            }
        }
    }
    fn close(&self, ticket: Ticket) {
        let mut g = self.0.lock().unwrap();
        if let Some(entry) = g.tickets.iter_mut().find(|(t, _, _, _)| *t == ticket) {
            entry.3 = State::Closed;
        }
    }
}

struct DualCardFaultRepack {
    next_fence: u64,
    next_error_by_card: [Option<bool>; 2],
    ready: BTreeMap<u64, Result<bool>>,
    started_by_card: [usize; 2],
}
impl DualCardFaultRepack {
    fn new() -> Self {
        Self {
            next_fence: 1,
            next_error_by_card: [None, None],
            ready: BTreeMap::new(),
            started_by_card: [0, 0],
        }
    }
}
impl RepackExecutor for DualCardFaultRepack {
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        self.start_repack_on_card(0, slot, slot_offset, plan)
    }
    fn start_repack_on_card(
        &mut self,
        card: usize,
        _slot: usize,
        _slot_offset: u64,
        _plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        if let Some(post) = self.next_error_by_card[card].take() {
            return Err(if post {
                RepackStartError::PostEnqueue(anyhow::anyhow!(
                    "injected card {card} post-enqueue repack fault"
                ))
            } else {
                RepackStartError::PreEnqueue(anyhow::anyhow!(
                    "injected card {card} pre-enqueue repack fault"
                ))
            });
        }
        self.started_by_card[card] += 1;
        let id = self.next_fence;
        self.next_fence += 1;
        self.ready.insert(id, Ok(true));
        Ok(id)
    }
    fn poll_repack(&mut self, fence_id: u64) -> Result<bool> {
        self.ready.remove(&fence_id).unwrap_or(Ok(true))
    }
    fn drain_repack_fallback(&mut self, _fence_id: u64) -> Result<()> {
        Err(anyhow::anyhow!("simulated unproven dual-card repack drain"))
    }
}

/// `#1750` PR 2: Comprehensive CPU behavioral test for 2× RTX V4.1 live step-boundary swapping
/// (`EXPERT_SWAP_BOUNDARY=on`):
/// - Part A: Full 2-GPU CPU fixture (`devices = [0, 1]`, `landing_card = 1`) with `NativeTp4Wave`,
///   `tp2_ffn::Wave`, `MockExchange` (with `WaveRouteObserver::with_cards(2)`), and
///   `PartialExpertCache::new_multi_with_landing` in `On` mode:
///   - `DistributedTargetPass` `VerificationTarget` trait hooks (`begin_online_round`,
///     `pump_online_transfers`, `end_online_round`, `tick_online_cache`, `decoding_online_requests`).
///   - Multi-step `begin_online_step_tp2` -> masked TP2 decode on BOTH layer 1 (GPU 0 owner) and
///     layer 20 (GPU 1 owner) -> exact complementarity of `rtx_ids` vs Spark `route_masks` ->
///     `end_online_step_tp2` across multiple steps with zero cross-card waits.
///   - `#1718` / `#2361` `decode_on_card` update: held immutable during pinned round, then published
///     atomically to BOTH GPU 0 & GPU 1 at the unpinned step boundary (`map_state(true)` proves
///     `card == host`, `epoch` increments without moving weights, next masked wave splits by new set).
///   - `enable_decode_share()` + `decoding(requests)` single-device safety (and double-enable refusal).
///   - Fail-closed null `lane_streams` check, failed `begin_online_step_tp2_or_terminate` escalating
///     to `lanes::UnprovenDrain` (terminating with 0 link resets), and clean `retire_link()` + `Drop`
///     draining GPU 0 & GPU 1 TP2 routed streams before `partial` drops.
/// - Part B: `OnlineSwapCoordinator::new_multi_card` split-half pull -> atomic dual-card publish ->
///   exact failure rollback (card 1 pull `Failure::Link` & repack `PreEnqueue` after card 0 reached
///   `RepackReady`, proving zero half-publication!) -> pinned-round eviction/replacement on BOTH
///   `4` Sparks (straddling Spark 1: card 0 pulls `{0, 1}`, card 1 pulls `{1, 2, 3}`) AND `6` Sparks
///   (even split: card 0 pulls `{0, 1, 2}`, card 1 pulls `{3, 4, 5}`).
#[test]
fn v41_tp2_online_swap_lifecycle_multistep_atomic_rollback_and_decode_on_card() -> Result<()> {
    use crate::families::deepseek_v41::{
        v41_backbone_shared::tp2::Weights as SharedWeights,
        v41_block::FfnInput,
        v41_experts::tp2_ffn,
    };
    use crate::shared::experts::rtx::pair::OwnerWeights;
    use cuteafd_loader_placement::placement::expert_cache::{
        extract_online_expert_codes, fitq2_startup_layer_specs, Fitq2PartialCacheCard,
        OnlinePullTopology,
    };
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::v41_plan_balanced_partial_fill_for_cards;
    use std::rc::Rc;

    // -------------------------------------------------------------------------
    // Part A: Live 2-GPU CPU fixture + NativeTp4Wave + PartialExpertCache (On)
    // -------------------------------------------------------------------------
    {
        let full = full_synthetic_v41_fitq2();
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
        let view_ref = catalog.selected_view().context("selected_view")?;
        let decode_rows = 8usize;
        let spark_ranks = 4usize;

        let (_fixture_dir, fixture) = build_live_rows_fixture()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_memory(&library, 1, 96 << 30)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture-tp2-on")?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.split_head_model(&library)?;
        fixture.immediate_copies(&library)?;
        // Merge `full.manifest` (dense_trellis_k6 policies) + `reply_reduce_manifest_entry(256)` so
        // both `SharedWeights::load_in_with_programs` and `bind_reply_reduce` bind cleanly on CPU!
        let prog_dir = tempfile::tempdir()?;
        let prog_manifest = prog_dir.path().join("PROGRAMS.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
        doc["programs"]
            .as_array_mut()
            .context("programs array")?
            .push(reply_reduce_manifest_entry(256));
        let all_entries: Vec<serde_json::Value> =
            doc["programs"].as_array().context("programs array")?.clone();
        std::fs::write(&prog_manifest, serde_json::to_vec(&doc)?)?;
        fixture.register_programs(&library, &all_entries)?;
        fixture.accept_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_for_sms(&prog_manifest, 188)?;

        let devices = [
            Device { library: &library, id: 0 },
            Device { library: &library, id: 1 },
        ];
        let routed = RoutedPrograms {
            prefill: Policy::Exact,
            decode: Policy::Exact,
            c6_decode: false,
        };
        // Private per-test TP2 slot package dir so parallel tests never race on `full.package_tp2` symlinks!
        let private_tp2_pkg = prog_dir.path().join("rtx-tp2");
        write_slot_programs(
            &private_tp2_pkg,
            ExpertGeometry::DEEPSEEK_V41,
            2,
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
            .map(|&c| private_tp2_pkg.join(routed.export(c)))
            .collect();
        let _cpu_mods =
            install_cpu_slot_modules(&dirs, ExpertGeometry::DEEPSEEK_V41, 2, SlotClass::M, 4)?;

        let shared: [Rc<Vec<SharedWeights<'_>>>; 2] = [0usize, 1]
            .map(|rank| -> Result<Rc<Vec<SharedWeights<'_>>>> {
                let mut vec = Vec::with_capacity(22);
                for layer in 0..22 {
                    let budget = SharedWeights::load_peak_device_bytes_for(&catalog, layer, rank)?;
                    vec.push(SharedWeights::load_in_with_programs(
                        devices[rank],
                        &catalog,
                        layer,
                        budget,
                        None,
                        Some(&programs),
                    )?);
                }
                Ok(Rc::new(vec))
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .ok()
            .expect("2 shared ranks");

        // Layer 0 whole-pinned; layers 1 (GPU 0 owner) & 20 (GPU 1 owner) swappable partial with
        // 8 uniform fq2 experts `[0, 2, 4, 6, 8, 10, 12, 14]` -> k_stage=2 unmaps 12 & 14 so
        // `[0, 2, 4, 6, 8, 10]` start resident; layer 21 complete (`skip_spark = true`).
        let staged_res: Vec<usize> = (0..8).map(|i| i * 2).collect();
        let all_experts: Vec<usize> = (0..V41_EXPERTS).collect();
        let mut rtx_layers_by_card = [Vec::new(), Vec::new()];
        for rank in 0..2 {
            for layer in [0usize, 1, 20] {
                rtx_layers_by_card[rank].push((
                    layer,
                    plan_partial_routed_layer_staging(
                        view_ref,
                        &format!("layers.{layer}.ffn"),
                        2,
                        rank,
                        false,
                        false,
                        ExpertTileOrder::InputMajor,
                        &staged_res,
                    )?,
                ));
            }
            let mut complete_l21 = plan_partial_routed_layer_staging(
                view_ref,
                "layers.21.ffn",
                2,
                rank,
                false,
                false,
                ExpertTileOrder::InputMajor,
                &all_experts,
            )?;
            complete_l21.resident_experts = None;
            rtx_layers_by_card[rank].push((21usize, complete_l21));
        }
        let arena0 = rank_arena_layout(0, "fitq2", &rising(&rtx_layers_by_card[0]))?;
        let arena1 = rank_arena_layout(1, "fitq2", &rising(&rtx_layers_by_card[1]))?;
        let (plan, _, _) = v41_plan_balanced_partial_fill_for_cards(
            view_ref,
            &BTreeSet::from([0usize]),
            &StartupFillBudget {
                boundary: ExpertSwapBoundary::On,
                cache_bytes: 512 << 20,
                per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
                arena_alignment_bytes: 256,
                exec_workspace_bytes: 0,
                decode_lanes: 1,
                split_work_bytes: 0,
            },
            false,
            None,
            2,
        )?;
        let swappable_ids = vec![1usize, 20];
        let layer_entries: Vec<(usize, String, u8, bool)> = [0usize, 1, 20, 21]
            .into_iter()
            .map(|l| (l, format!("layers.{l}.ffn"), cuteafd_core::expert_cache::PRIORITY_TIER_STANDARD, false))
            .collect();
        let layer_specs = fitq2_startup_layer_specs(view_ref, &layer_entries, 2, 0)?;
        let expert_codes = extract_online_expert_codes(&layer_specs, &swappable_ids);
        let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
            view_ref,
            V41_HIDDEN,
            V41_INTERMEDIATE,
            V41_EXPERTS,
            true,
            OnlinePullTopology {
                rtx_world: 2,
                spark_world: spark_ranks,
                routed_tp: spark_ranks,
            },
            swappable_ids.len(),
        )?;
        let split = Fitq2SplitWorkSizing::compute(decode_rows, V41_HIDDEN, V41_TOPK, V41_EXPERTS, 3)?;
        let cache = Fitq2PartialCacheAdmission {
            plan,
            rtx_layers: rtx_layers_by_card[0].clone(),
            partial_layer_ids: vec![1, 20, 21],
            arena_layout: arena0,
            card1: Some(Fitq2PartialCacheCard {
                rtx_layers: rtx_layers_by_card[1].clone(),
                arena_layout: arena1,
            }),
            spark_pool_mode: SparkPoolMode::Complete,
            workspace_rows: decode_rows,
            card_workspace: [0, 0],
            card_scratch: Vec::new(),
            split,
            online: Some(Fitq2OnlineCacheAdmission {
                sizing: online_sizing,
                expert_codes,
                start: Default::default(),
            }),
            saved_use: None,
            reference_off_onboard_layers: 1,
            reference_off_arena_bytes: 0,
        };

        let cards = fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            &private_tp2_pkg,
            [0, 1],
            &cache,
            routed,
        )?;
        let routed_weights = cards.load(devices, None)?.map(OwnerWeights::Exl3);
        let tp2_wave = tp2_ffn::Wave::new_for_layers(
            routed_weights,
            shared,
            decode_rows as u32,
            [None, None],
        )?;

        let reduce = bind_reply_reduce(&programs)?;
        let mock = MockExchange::new_observed(
            &library,
            1,
            2,
            decode_rows,
            V41_HIDDEN * 2,
            V41_TOPK,
            V41_FP8_K32_ROW_BYTES as usize,
            true,
            false,
            Some(reduce),
            None,
        )?;
        let link = V41Link::from_mock(mock, 1, decode_rows as u32, spark_ranks);
        let mut transport = devices[1].own(|| NativeTp4Wave::with_link(&library, link))?;
        transport.install_tp2(tp2_wave)?;
        let w0 = transport.tp2_immutable_exl3_weights(0)?;
        let w1 = transport.tp2_immutable_exl3_weights(1)?;
        let partial = PartialExpertCache::new_multi_with_landing(
            "DeepSeek-V4.1-Flash",
            &library,
            &devices,
            1,
            V41_EXPERTS,
            decode_rows,
            &cache,
            &[],
            |card, layer_id| transport.tp2_fitq2_swap_target(card, layer_id),
            vec![vec![Box::new(w0)], vec![Box::new(w1)]],
        )?;
        assert!(partial.has_online());
        assert_eq!(partial.card_count(), 2);
        assert_eq!(partial.landing_card(), 1);
        let observer = partial.observer().context("2x RTX on must expose WaveRouteObserver")?;
        transport.get_mut().enable_masked_routes()?;
        transport.get_mut().set_route_observer(observer)?;
        transport
            .get_mut()
            .install_partial_cache(partial, BTreeSet::from([0usize]))?;

        // Initial map state: both GPUs hold identical `(descriptor_map, decode_on_card)` digests matching host!
        let init_map = transport
            .partial_map_state(true)?
            .context("on mode must expose map_state")?;
        assert_eq!(init_map.epoch, 0);
        assert_eq!(init_map.host, init_map.card);
        assert_eq!(init_map.host.len(), 2);

        let router_s0 = crate::shared::memory::device::Stream::new(devices[0])?;
        let router_s1 = crate::shared::memory::device::Stream::new(devices[1])?;
        let lane_streams = [router_s0.raw, router_s1.raw];

        // Null `lane_streams` must fail closed!
        assert!(unsafe { transport.get_mut().begin_online_step_tp2([std::ptr::null_mut(), router_s1.raw]) }.is_err());
        assert!(unsafe { transport.get_mut().begin_online_step_tp2([router_s0.raw, std::ptr::null_mut()]) }.is_err());

        let rt = tokio::runtime::Builder::new_current_thread().build()?;
        let rows_meta: Vec<ExpertRow> = (0..decode_rows)
            .map(|i| ExpertRow {
                kind: ExpertV2SourceKind::Decode,
                request_id: (i + 1) as u64,
                position: i as u64,
            })
            .collect();
        let tokens: Vec<u64> = (0..decode_rows as u64).collect();

        let run_step_check = |transport: &mut crate::shared::memory::device::DeviceOwner<'_, NativeTp4Wave<'_>>,
                              layer: usize,
                              owner_gpu: usize,
                              row_ids: [u32; 6],
                              expected_hot: &BTreeSet<u32>,
                              label: &str|
         -> Result<()> {
            let dev = devices[owner_gpu];
            let binding = QueryBinding::new(layer)?;
            let input_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 10240, TEST)?;
            let wire_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 5280, TEST)?;
            let ids_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
            let weights_buf = crate::shared::memory::device::Allocation::new(dev, decode_rows * 24, TEST)?;
            let all_ids: Vec<u8> = (0..decode_rows)
                .flat_map(|_| row_ids.iter().flat_map(|id| id.to_ne_bytes()))
                .collect();
            let all_w: Vec<u8> = (0..decode_rows * 6)
                .flat_map(|_| (1.0f32 / 6.0).to_ne_bytes())
                .collect();
            dev.run(|| {
                library.copy_h2d(input_buf.buffer, &vec![0u8; input_buf.buffer.bytes])?;
                library.copy_h2d(wire_buf.buffer, &vec![0u8; wire_buf.buffer.bytes])?;
                library.copy_h2d(ids_buf.buffer, &all_ids)?;
                library.copy_h2d(weights_buf.buffer, &all_w)
            })?;
            let mut routed_out = test_decode_router_output(
                layer,
                decode_rows as u32,
                &tokens,
                input_buf.buffer,
                wire_buf.buffer,
                ids_buf.buffer,
                weights_buf.buffer,
                binding,
            );
            routed_out.stream = lane_streams[owner_gpu];
            let ffn_in = FfnInput::for_test(layer, binding, input_buf.buffer, &tokens);

            // SAFETY: live per-card streams; paired with `end_online_step_tp2`.
            let tok = unsafe { begin_online_step_tp2_or_terminate(transport, lane_streams)? };
            assert!(tok.is_some(), "{label}: on mode must return step token");
            let wave_res = (|| -> Result<usize> {
                let ticket = unsafe {
                    transport
                        .get_mut()
                        .dispatch_partial_decode_ffn(&routed_out, 1, &rows_meta)?
                };
                let out = rt.block_on(unsafe {
                    transport.get_mut().finish_partial_decode_tp2_ffn(
                        UsagePhase::Decode,
                        ticket,
                        &ffn_in,
                        &routed_out,
                    )
                })?;
                assert_eq!(out.values.device_id, owner_gpu as i32, "{label}");
                Ok(out.values.bytes)
            })();
            let end_res = unsafe { transport.get_mut().end_online_step_tp2(tok, lane_streams) };
            let out_bytes = wave_res.and_then(|b| end_res.map(|()| b))?;
            // Drain both cards' streams before local test `input_buf`/`wire_buf`/`ids_buf` drop
            // (CPU `peer_ordering_model` flushes per-stream queued copies on stream synchronize).
            transport.synchronize_tp2_publish()?;
            assert_eq!(out_bytes, decode_rows * 10240, "{label}");

            // Check exact complementarity on `owner_gpu`'s `rtx_ids` vs Spark `route_masks`!
            let rtx_ids_buf = CuteafdDeviceBuffer {
                bytes: decode_rows * V41_TOPK * 4,
                ..transport
                    .partial_card_rtx_ids_buffer(owner_gpu)
                    .context("missing card rtx_ids")?
            };
            let mut rtx_raw = vec![0u8; rtx_ids_buf.bytes];
            dev.run(|| library.copy_d2h_quiescent(&mut rtx_raw, rtx_ids_buf))?;
            let rtx_ids: Vec<i32> = rtx_raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let captured = transport.mock_take_captured();
            assert_eq!(captured.len(), 1, "{label}");
            let masks = captured[0].route_masks.as_ref().context("missing route_masks")?;
            for r in 0..decode_rows {
                let mut exp_mask = 0u32;
                for (k, &eid) in row_ids.iter().enumerate() {
                    let is_hot = expected_hot.contains(&eid);
                    let got_rtx = rtx_ids[r * V41_TOPK + k];
                    let got_cold = ((masks[r] >> k) & 1) == 1;
                    if is_hot {
                        assert_eq!(got_rtx, eid as i32, "{label} row={r} slot={k} eid={eid}");
                        assert!(!got_cold, "{label} row={r} slot={k} eid={eid}");
                    } else {
                        exp_mask |= 1u32 << k;
                        assert_eq!(got_rtx, -1, "{label} row={r} slot={k} eid={eid}");
                        assert!(got_cold, "{label} row={r} slot={k} eid={eid}");
                    }
                }
                assert_eq!(masks[r], exp_mask, "{label} row={r}");
            }
            Ok(())
        };

        // Step 1: initial resident set `[0, 2, 4, 6, 8, 10]` on BOTH layer 1 (GPU 0) and layer 20 (GPU 1)
        // via `DistributedTargetPass`'s `VerificationTarget` trait hooks!
        let initial_hot: BTreeSet<u32> = [0, 2, 4, 6, 8, 10].into_iter().collect();
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::decoding_online_requests(&mut transport, 2);
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::begin_online_round(&mut transport);
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::pump_online_transfers(&mut transport)?;
        run_step_check(&mut transport, 1, 0, [0, 2, 12, 14, 100, 200], &initial_hot, "step1-layer1")?;
        run_step_check(&mut transport, 20, 1, [4, 6, 8, 12, 100, 300], &initial_hot, "step1-layer20")?;

        // Step 2 (`#1718` / `#2361` `decode_on_card` + speculative round pinning):
        // Request a reduced `decode_on_card` subset `{0, 4}` on layer 1 WHILE the round is pinned.
        // Pumping inside the pinned round MUST NOT change either card's bitset!
        let mut wanted = vec![0u64; cuteafd_core::expert_cache::resident_bitset_words(V41_EXPERTS)];
        wanted[0] = (1u64 << 0) | (1u64 << 4);
        transport
            .get_mut()
            .partial_online_mut()
            .context("missing online driver")?
            .set_decode_on_card(1, &wanted)?;
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::pump_online_transfers(&mut transport)?;
        // Still pinned -> layer 1 MUST still split using `initial_hot` (`{0, 2, 4, 6, 8, 10}`)!
        run_step_check(&mut transport, 1, 0, [0, 2, 4, 6, 100, 200], &initial_hot, "step2-still-pinned")?;
        let mid_map = transport.partial_map_state(true)?.unwrap();
        assert_eq!(mid_map.epoch, 0, "pinned round must not advance epoch");
        assert_eq!(mid_map.host, mid_map.card);

        // Unpin round -> boundary `tick_online_cache` commits `decode_on_card = {0, 4}` atomically!
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::end_online_round(&mut transport);
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::tick_online_cache(&mut transport)?;
        let reduced_hot: BTreeSet<u32> = [0, 4].into_iter().collect();
        run_step_check(&mut transport, 1, 0, [0, 2, 4, 6, 100, 200], &reduced_hot, "step3-post-decode-on-card")?;
        let post_map = transport.partial_map_state(true)?.unwrap();
        assert_eq!(post_map.epoch, 1, "decode_on_card change must advance epoch without moving weights");
        assert_eq!(post_map.committed, 0, "decode_on_card changes no weight slots");
        assert_eq!(post_map.host, post_map.card, "GPU 0 & GPU 1 must publish identical decode_on_card tables");
        assert_ne!(post_map.host, init_map.host);

        // Step 3: `enable_decode_share()` + `decoding(2)` works cleanly (and second enable fails closed).
        transport.get_mut().enable_decode_share()?;
        assert!(
            transport.get_mut().enable_decode_share().is_err(),
            "second enable_decode_share must fail closed"
        );
        <DistributedTargetPass<'_, '_> as VerificationTarget<'_>>::decoding_online_requests(&mut transport, 2);

        // Step 4: Exhaust `ONLINE_STEP_EVENT_RING == 8` without closing -> 9th `begin_online_step_tp2_or_terminate`
        // drains BOTH cards' publish streams and escalates to `UnprovenDrain`, and `round_failure::handle`
        // terminates with 0 link resets!
        let mut leaked_tokens = Vec::new();
        for _ in 0..8 {
            leaked_tokens.push(unsafe { begin_online_step_tp2_or_terminate(&mut transport, lane_streams)? });
        }
        let err = unsafe { begin_online_step_tp2_or_terminate(&mut transport, lane_streams) }
            .err()
            .context("9th begin_online_step_tp2 must fail when step ring is empty")?;
        assert!(
            err.is::<lanes::UnprovenDrain>(),
            "failed begin_online_step_tp2 must escalate to UnprovenDrain: {err:#}"
        );
        let (member, _rx, _) = scheduler::round_failure::tests::active_fixture(1, 0);
        let mut active = [Some(member)];
        let mut resets = 0usize;
        let handled = scheduler::round_failure::handle(&mut active, err, || {
            resets += 1;
            Ok(())
        })
        .err()
        .context("round_failure::handle must terminate on TP2 begin_online_step UnprovenDrain")?;
        assert!(handled.is::<lanes::UnprovenDrain>());
        assert_eq!(resets, 0, "failed begin_online_step_tp2 must NOT reset links");

        for tok in leaked_tokens {
            let _ = unsafe { transport.get_mut().end_online_step_tp2(tok, lane_streams) };
        }
        router_s0.drain()?;
        router_s1.drain()?;
        transport.get_mut().retire_link();
        drop(transport);
    }

    // -------------------------------------------------------------------------
    // Part B: Dual-card `OnlineSwapCoordinator::new_multi_card` split-half pull,
    //         atomic dual-card commit, exact failure rollback, and pinned-round
    //         eviction/replacement on BOTH 4 Sparks (straddling) & 6 Sparks (even)!
    // -------------------------------------------------------------------------
    const SEC: u64 = 1_000_000_000;
    const FQ2_MARKER: u32 = 2020;
    const FQ2P5_MARKER: u32 = 10325;
    let full = full_synthetic_v41_fitq2();
    let view = routed_view(&full.snap)?;
    let layer_id = 12usize;
    let staged_res: Vec<usize> = (0..8).map(|i| i * 2).collect();

    for (spark_world, exp_ranks0, exp_ranks1) in [
        (4usize, vec![0u8, 1], vec![1u8, 2, 3]),
        (6usize, vec![0u8, 1, 2], vec![3u8, 4, 5]),
    ] {
        let staging0 = plan_partial_routed_layer_staging(
            &view,
            &format!("layers.{layer_id}.ffn"),
            2,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
            &staged_res,
        )?;
        let staging1 = plan_partial_routed_layer_staging(
            &view,
            &format!("layers.{layer_id}.ffn"),
            2,
            1,
            false,
            false,
            ExpertTileOrder::InputMajor,
            &staged_res,
        )?;
        let layout0 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &staging0)?;
        let layout1 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &staging1)?;
        let expert_codes: Vec<ExpertCodePair> = (0..V41_EXPERTS)
            .map(|e| {
                let marker = if (layer_id + e) % 2 == 0 { FQ2_MARKER } else { FQ2P5_MARKER };
                ExpertCodePair { fc1_marker: marker, fc2_marker: marker }
            })
            .collect();
        let fq2_pair = ExpertCodePair { fc1_marker: FQ2_MARKER, fc2_marker: FQ2_MARKER };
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
        let staging_slots = 2usize;
        let card_strides: Vec<u64> = [&exp_ranks0, &exp_ranks1]
            .into_iter()
            .map(|ranks| -> Result<u64> {
                let sum: u64 = ranks.iter().map(|&r| u64::from(rank_share_bytes[r as usize])).sum();
                Ok(cuteafd_core::expert_cache::online_pull_area_logical_bytes(sum, staging_slots)?.0)
            })
            .collect::<Result<Vec<_>>>()?;

        let tiers0 = layout0.tiers.clone();
        let proj0 = layout0.projection_counts.clone();
        let layer_init = MasterLayerInit {
            layer_id,
            layout: layout0,
            gated: true,
            expert_codes,
            descriptor_map: staging0.descriptor_map.clone(),
            resident_bitset: staging0.resident_bitset(),
            spark_resident: None,
            bitset_device_offset: 0,
        };
        let geom0 = Fitq2TargetGeometry {
            layer_id,
            world: 2,
            rank: 0,
            hidden: V41_HIDDEN,
            global_intermediate: V41_INTERMEDIATE,
            local_intermediate: V41_INTERMEDIATE / 2,
            intermediate_offset: 0,
            experts: V41_EXPERTS,
            gated: true,
            tile_order: ExpertTileOrder::InputMajor,
            tiers: tiers0,
            projection_counts: proj0,
        };
        let geom1 = Fitq2TargetGeometry {
            layer_id,
            world: 2,
            rank: 1,
            hidden: V41_HIDDEN,
            global_intermediate: V41_INTERMEDIATE,
            local_intermediate: V41_INTERMEDIATE / 2,
            intermediate_offset: V41_INTERMEDIATE / 2,
            experts: V41_EXPERTS,
            gated: true,
            tile_order: ExpertTileOrder::InputMajor,
            tiers: layout1.tiers.clone(),
            projection_counts: layout1.projection_counts.clone(),
        };
        let master = MasterResidentTable::new(vec![layer_init], 2)?;
        let targets = vec![
            BTreeMap::from([(layer_id, geom0)]),
            BTreeMap::from([(layer_id, geom1)]),
        ];
        let pull_state = Arc::new(Mutex::new(DualCardFaultPullClient::new(rank_share_bytes)));
        let mut coord = OnlineSwapCoordinator::new_multi_card(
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
            card_strides,
            spark_world,
            Some(SharedDualCardFaultPull(Arc::clone(&pull_state))),
            DualCardFaultRepack::new(),
            0,
        )?;
        let init_res = coord.master().layer(layer_id).unwrap().resident_experts();
        assert_eq!(init_res, vec![0, 2, 4, 6, 8, 10]);

        let hot_cold = |cold_expert: usize| RouteDeltaBatch {
            layers: vec![(layer_id, 5, vec![(cold_expert, 30)])],
            hot_routes: 0,
            cold_routes: 30,
            observed_waves: 5,
        };

        // 1) Atomic dual-card publish: card 0 pulls exact `exp_ranks0`, card 1 pulls exact `exp_ranks1`.
        //    Card 0 finishing repack BEFORE card 1 finishes pull MUST NOT half-publish!
        let s1 = coord.tick(SEC, Some(&hot_cold(100)), |_| Ok(true))?;
        assert_eq!(s1.swaps_requested, 1, "spark_world={spark_world}");
        let (t0, r0) = pull_state.lock().unwrap().last_for_card(0);
        let (t1, r1) = pull_state.lock().unwrap().last_for_card(1);
        assert_eq!(r0, exp_ranks0, "spark_world={spark_world}: card 0 overlapping Spark ranks");
        assert_eq!(r1, exp_ranks1, "spark_world={spark_world}: card 1 overlapping Spark ranks");
        pull_state.lock().unwrap().set_state(t0, State::Complete);
        // Tick twice so card 0 starts and finishes repack (`RepackReady`) while card 1 is still Queued.
        let _ = coord.tick(2 * SEC, None, |_| Ok(true))?;
        let s_half = coord.tick(3 * SEC, None, |_| Ok(true))?;
        assert_eq!(s_half.swaps_committed, 0, "card 0 alone MUST NOT half-publish");
        assert_eq!(coord.master().global_epoch(), SwapEpoch(0));
        assert!(!coord.master().layer(layer_id).unwrap().resident_experts().contains(&100));

        // Now complete card 1 pull -> start repack -> poll repack -> atomic dual-card commit!
        pull_state.lock().unwrap().set_state(t1, State::Complete);
        let _ = coord.tick(4 * SEC, None, |_| Ok(true))?;
        let s_commit = coord.tick(5 * SEC, None, |_| Ok(true))?;
        assert_eq!(s_commit.swaps_committed, 1, "spark_world={spark_world}");
        assert_eq!(coord.master().global_epoch(), SwapEpoch(1));
        assert!(coord.master().layer(layer_id).unwrap().resident_experts().contains(&100));
        let res_after_1 = coord.master().layer(layer_id).unwrap().resident_experts();

        // 2) Exact failure rollback (card 1 pull `Failure::Link` AFTER card 0 reached `RepackReady`):
        //    ZERO half-publication, card 0 aborted cleanly, slot released, epoch unchanged!
        let s2 = coord.tick(6 * SEC, Some(&hot_cold(102)), |_| Ok(true))?;
        assert_eq!(s2.swaps_requested, 1);
        let (t0, _) = pull_state.lock().unwrap().last_for_card(0);
        let (t1, _) = pull_state.lock().unwrap().last_for_card(1);
        pull_state.lock().unwrap().set_state(t0, State::Complete);
        let _ = coord.tick(7 * SEC, None, |_| Ok(true))?;
        let _ = coord.tick(8 * SEC, None, |_| Ok(true))?;
        pull_state.lock().unwrap().set_state(t1, State::Failed(Failure::Link));
        let s_fail = coord.tick(9 * SEC, None, |_| Ok(true))?;
        assert_eq!(s_fail.swaps_committed, 0);
        assert_eq!(coord.master().global_epoch(), SwapEpoch(1));
        assert_eq!(coord.master().layer(layer_id).unwrap().resident_experts(), res_after_1);
        assert_eq!(coord.telemetry().active_staging_slots, 0);
        assert_eq!(coord.telemetry().quarantined_staging_slots, 0);

        // 3) Exact failure rollback (card 1 `RepackStartError::PreEnqueue` AFTER card 0 reached `RepackReady`):
        //    ZERO half-publication, slot freed, epoch unchanged!
        coord.repack_mut().next_error_by_card[1] = Some(false);
        let s3 = coord.tick(10 * SEC, Some(&hot_cold(104)), |_| Ok(true))?;
        assert_eq!(s3.swaps_requested, 1);
        let (t0, _) = pull_state.lock().unwrap().last_for_card(0);
        let (t1, _) = pull_state.lock().unwrap().last_for_card(1);
        pull_state.lock().unwrap().set_state(t0, State::Complete);
        let _ = coord.tick(11 * SEC, None, |_| Ok(true))?;
        let _ = coord.tick(12 * SEC, None, |_| Ok(true))?;
        pull_state.lock().unwrap().set_state(t1, State::Complete);
        let s_pre = coord.tick(13 * SEC, None, |_| Ok(true))?;
        assert_eq!(s_pre.swaps_committed, 0);
        assert_eq!(coord.master().global_epoch(), SwapEpoch(1));
        assert_eq!(coord.master().layer(layer_id).unwrap().resident_experts(), res_after_1);
        assert_eq!(coord.telemetry().active_staging_slots, 0);
        assert_eq!(coord.telemetry().quarantined_staging_slots, 0);

        // 4) Speculative round pinning (`begin_spec_round` / `end_spec_round`) + eviction/replacement:
        //    Both cards pull + repack cold expert 106 to `RepackReady` while pinned -> deferred until
        //    `end_spec_round`, then committed atomically on boundary `tick`!
        let (pin, pinned_epoch) = coord.begin_spec_round();
        assert_eq!(pinned_epoch, SwapEpoch(1));
        let s4 = coord.tick(15 * SEC, Some(&hot_cold(106)), |_| Ok(true))?;
        assert_eq!(s4.swaps_requested, 1);
        let (t0, _) = pull_state.lock().unwrap().last_for_card(0);
        let (t1, _) = pull_state.lock().unwrap().last_for_card(1);
        pull_state.lock().unwrap().set_state(t0, State::Complete);
        pull_state.lock().unwrap().set_state(t1, State::Complete);
        let _ = coord.tick(16 * SEC, None, |_| Ok(true))?;
        let s_pinned = coord.tick(17 * SEC, None, |_| Ok(true))?;
        assert!(s_pinned.map_pinned);
        assert_eq!(s_pinned.swaps_committed, 0, "pinned speculative round MUST defer commit");
        assert_eq!(s_pinned.ready_commits_pending, 1);
        assert_eq!(coord.master().global_epoch(), SwapEpoch(1));

        coord.end_spec_round(pin)?;
        let s_unpinned = coord.tick(18 * SEC, None, |_| Ok(true))?;
        assert!(!s_unpinned.map_pinned);
        assert_eq!(s_unpinned.swaps_committed, 1, "unpinned boundary MUST commit deferred dual-card swap");
        assert_eq!(coord.master().global_epoch(), SwapEpoch(2));
        assert!(coord.master().layer(layer_id).unwrap().resident_experts().contains(&106));
        assert_eq!(
            coord.master().layer(layer_id).unwrap().resident_experts().len(),
            6,
            "eviction + replacement must preserve fixed resident slot count (k_stage=2 free)"
        );
    }

    Ok(())
}
