use cuteafd_loader_io::formats::fitq2::slots::SlotPrograms;
use std::sync::OnceLock;
use cuteafd_loader_placement::plan::fitq_prefill::Policy as DraftPolicy;

use cuteafd_loader_placement::formats::fitq2::verify_fitq2_ep_expert_block;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CoreView;

use super::super::weight_layout::target_arenas;
use super::*;
use crate::placement::families::hy4_flash::layer_modes;
use crate::plan::families::hy4_flash::Hy4Flash;
use cuteafd_loader_plan::plan::family::Family;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;

pub(super) fn package() -> &'static CheckpointView {
    static PACKAGE: OnceLock<(tempfile::TempDir, CheckpointView)> = OnceLock::new();
    &PACKAGE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        fixture::write(dir.path(), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        (dir, view)
    }).1
}

pub(super) fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| Catalog::open(package()).unwrap())
}

#[test]
fn every_record_of_a_full_package_has_one_role() -> Result<()> {
    let (view, catalog) = (package(), catalog());
    let manifest = view.fitq2().unwrap();
    assert_eq!(catalog.roles.len(), manifest.records.len());
    let mut counts = BTreeMap::<&str, usize>::new();
    for role in catalog.roles.values() {
        *counts.entry(match role {
            Role::HostRows => "host rows",
            Role::Core => "core",
            Role::Decoded => "decoded",
            Role::Exact => "exact",
            Role::Expert { .. } => "expert",
            Role::Drafter => "drafter",
            Role::EngramTable => "table",
            Role::Vision => "vision",
            Role::Signs => "signs",
            Role::Unused => "unused",
        }).or_default() += 1;
    }
    // Core: q_b, linear_gate and o_proj of 42 layers, 3 matrices of the dense layer, 5 of the 41 others.
    assert_eq!(counts["core"], 3 * 42 + 3 + 5 * 41);
    // Decoded: 42 kv_b, and 1 value and 4 key projections at 4 Engram layers.
    assert_eq!(counts["decoded"], 42 + 4 * 5);
    assert_eq!(counts["host rows"], 2);
    // The published checkpoint has 1354 tensors besides experts, drafter and vision.
    assert_eq!(counts["exact"], 1354 - 334 - 62 - 2 - 4);
    assert_eq!(counts["expert"], 41 * 512 * 2);
    // Drafter: 15 tensors in each of 5 layers and 10 outside them.
    assert_eq!(counts["drafter"], 5 * 15 + 10);
    assert_eq!(counts["table"], 4);
    assert_eq!(counts["vision"], 441);
    // Signs: one per dense input (gate and up share theirs, with the latent down projection where there is one, and so do
    // the five projections of an Engram layer), 162 native fq6 vision inputs, and per routed layer one gate/up and 512 down.
    assert_eq!(counts["signs"], (3 * 42 + 2 + 3 * 41) + 42 + 4 + 1 + 162 + 41 * 513);
    assert_eq!(counts["unused"], 1);
    Ok(())
}

/// Names, types and shapes from the headers of the published Hy4-flash package: layer 0 (dense), 1 (sparse, with
/// Engram), the attention of 2 (sliding window), the drafter and the globals; of a numbered group the first.
#[test]
fn shapes_are_those_of_the_published_package() -> Result<()> {
    const PUBLISHED: &[(&str, &str, &[usize], &str)] = &[
        ("model.layers.0.", "F32", &[8], "hc_attn_layer.hc_pre.hc_base hc_mlp_layer.hc_pre.hc_base"),
        ("model.layers.0.", "F32", &[8, 12288], "hc_attn_layer.hc_pre.hc_fn hc_mlp_layer.hc_pre.hc_fn"),
        ("model.layers.0.", "F32", &[2], "hc_attn_layer.hc_pre.hc_scale hc_mlp_layer.hc_pre.hc_scale"),
        ("model.layers.0.", "BF16", &[3072], "input_layernorm.weight mlp.post_fc2_norm.weight \
            post_attention_layernorm.weight"),
        ("model.layers.0.", "BF16", &[3072, 13824], "mlp.down_proj.weight"),
        ("model.layers.0.", "BF16", &[13824, 3072], "mlp.gate_proj.weight mlp.up_proj.weight"),
        ("model.layers.1.", "BF16", &[3072], "engram_layer.key_projs.0.bias engram_layer.norm_key.0.weight \
            engram_layer.norm_query.0.weight engram_layer.unified_per_hc_scales.0 engram_layer.unified_pre_gamma \
            engram_layer.value_proj.bias input_layernorm.weight mlp.combine_output_norm.weight \
            post_attention_layernorm.weight self_attn.post_proj_norm.weight"),
        ("model.layers.1.", "BF16", &[3072, 1536], "engram_layer.key_projs.0.weight \
            engram_layer.value_proj.weight mlp.routed_expert_up_proj.weight mlp.shared_experts.down_proj.weight"),
        ("model.layers.1.", "BF16", &[96], "engram_layer.lookup_per_head_norms.0.weight"),
        ("model.layers.1.", "I32", &[120818], "engram_layer.lookup_table"),
        ("model.layers.1.", "F32", &[8], "hc_attn_layer.hc_pre.hc_base hc_mlp_layer.hc_pre.hc_base"),
        ("model.layers.1.", "F32", &[8, 12288], "hc_attn_layer.hc_pre.hc_fn hc_mlp_layer.hc_pre.hc_fn"),
        ("model.layers.1.", "F32", &[2], "hc_attn_layer.hc_pre.hc_scale hc_mlp_layer.hc_pre.hc_scale"),
        ("model.layers.1.", "F32", &[512], "mlp.gate.e_score_correction_bias"),
        ("model.layers.1.", "BF16", &[512, 3072], "mlp.gate.weight"),
        ("model.layers.1.", "BF16", &[1536, 3072], "mlp.routed_expert_down_proj.weight \
            mlp.shared_experts.gate_proj.weight mlp.shared_experts.up_proj.weight"),
        ("model.layers.1.", "BF16", &[16, 3072], "self_attn.compressed_indexer.head_weight_projection.weight"),
        ("model.layers.1.", "F32", &[4, 128], "self_attn.compressed_indexer.intra_group_ape"),
        ("model.layers.1.", "F32", &[128, 128], "self_attn.compressed_indexer.key_gate_projection.weight \
            self_attn.compressed_indexer.key_value_projection.weight"),
        ("model.layers.1.", "F32", &[128], "self_attn.compressed_indexer.key_norm.weight"),
        ("model.layers.1.", "BF16", &[2048, 1024], "self_attn.compressed_indexer.query_projection.weight"),
        ("model.layers.1.", "BF16", &[128], "self_attn.compressed_indexer.token_key_norm.weight"),
        ("model.layers.1.", "BF16", &[128, 3072], "self_attn.compressed_indexer.token_key_projection.weight"),
        ("model.layers.1.", "BF16", &[512], "self_attn.kv_a_layernorm.weight"),
        ("model.layers.1.", "BF16", &[576, 3072], "self_attn.kv_a_proj_with_mqa.weight"),
        ("model.layers.1.", "BF16", &[14336, 512], "self_attn.kv_b_proj.weight"),
        ("model.layers.1.", "F32", &[32], "self_attn.learnable_sink_param"),
        ("model.layers.1.", "BF16", &[8192, 3072], "self_attn.linear_gate.weight"),
        ("model.layers.1.", "BF16", &[3072, 8192], "self_attn.o_proj.weight"),
        ("model.layers.1.", "BF16", &[1024], "self_attn.q_a_layernorm.weight"),
        ("model.layers.1.", "BF16", &[1024, 3072], "self_attn.q_a_proj.weight"),
        ("model.layers.1.", "BF16", &[8192, 1024], "self_attn.q_b_proj.weight"),
        ("model.layers.2.self_attn.", "BF16", &[512], "kv_a_layernorm.weight"),
        ("model.layers.2.self_attn.", "BF16", &[576, 3072], "kv_a_proj_with_mqa.weight"),
        ("model.layers.2.self_attn.", "BF16", &[28672, 512], "kv_b_proj.weight"),
        ("model.layers.2.self_attn.", "F32", &[64], "learnable_sink_param"),
        ("model.layers.2.self_attn.", "BF16", &[16384, 3072], "linear_gate.weight"),
        ("model.layers.2.self_attn.", "BF16", &[3072, 16384], "o_proj.weight"),
        ("model.layers.2.self_attn.", "BF16", &[3072], "post_proj_norm.weight"),
        ("model.layers.2.self_attn.", "BF16", &[1024], "q_a_layernorm.weight"),
        ("model.layers.2.self_attn.", "BF16", &[1024, 3072], "q_a_proj.weight"),
        ("model.layers.2.self_attn.", "BF16", &[16384, 1024], "q_b_proj.weight"),
        ("model.dfly_layers.0.", "BF16", &[3072], "input_layernorm.weight post_attention_layernorm.weight \
            self_attn.post_proj_norm.weight"),
        ("model.dfly_layers.0.", "BF16", &[3072, 9216], "mlp.down_proj.weight"),
        ("model.dfly_layers.0.", "BF16", &[9216, 3072], "mlp.gate_proj.weight mlp.up_proj.weight"),
        ("model.dfly_layers.0.", "BF16", &[512], "self_attn.kv_a_layernorm.weight"),
        ("model.dfly_layers.0.", "BF16", &[576, 3072], "self_attn.kv_a_proj_with_mqa.weight"),
        ("model.dfly_layers.0.", "BF16", &[14336, 512], "self_attn.kv_b_proj.weight"),
        ("model.dfly_layers.0.", "BF16", &[32], "self_attn.learnable_sink_param"),
        ("model.dfly_layers.0.", "BF16", &[8192, 3072], "self_attn.linear_gate.weight"),
        ("model.dfly_layers.0.", "BF16", &[3072, 8192], "self_attn.o_proj.weight"),
        ("model.dfly_layers.0.", "BF16", &[1024], "self_attn.q_a_layernorm.weight"),
        ("model.dfly_layers.0.", "BF16", &[1024, 3072], "self_attn.q_a_proj.weight"),
        ("model.dfly_layers.0.", "BF16", &[8192, 1024], "self_attn.q_b_proj.weight"),
        ("model.dfly_layers.mtp_fusion.", "BF16", &[3072, 6144], "eh_proj.weight"),
        ("model.dfly_layers.mtp_fusion.", "BF16", &[3072], "enorm.weight gate hnorm.weight"),
        ("model.dfly_layers.hidden_correction.", "BF16", &[3072, 3072], "down_proj.weight"),
        ("model.dfly_layers.hidden_correction.", "BF16", &[3072], "embed_norm.weight hidden_norm.weight"),
        ("model.dfly_layers.hidden_correction.", "BF16", &[3072, 6144], "gate_proj.weight up_proj.weight"),
        ("model.dfly_layers.final_norm.", "BF16", &[3072], "weight"),
        ("model.hc_head.", "F32", &[4], "hc_head_base"),
        ("model.hc_head.", "F32", &[4, 12288], "hc_head_fn"),
        ("model.hc_head.", "F32", &[1], "hc_head_scale"),
        ("model.embed_tokens.", "BF16", &[120832, 3072], "weight"),
        ("model.norm.", "BF16", &[3072], "weight"),
        ("lm_head.", "BF16", &[120832, 3072], "weight"),
    ];
    let cfg = &catalog().cfg;
    let target = expected_target(cfg)?;
    let drafter = draft::tensor_shapes(cfg, &Hy4DflyConfig::from_hf(&fixture::config(), cfg)?.unwrap());
    let mut found = 0;
    for (prefix, dtype, shape, names) in PUBLISHED {
        for name in names.split_whitespace().map(|name| format!("{prefix}{name}")) {
            let (want, storage) = match drafter.get(&name) {
                Some(shape) => (shape, "BF16"),
                None => {
                    let tensor = target.get(&name).with_context(|| name.clone())?;
                    (&tensor.shape, match tensor.storage {
                        Storage::F32 => "F32",
                        Storage::I32 => "I32",
                        Storage::Bf16 | Storage::MappedEngram => "BF16",
                    })
                }
            };
            assert_eq!((want.as_slice(), storage), (*shape, *dtype), "{name}");
            found += 1;
        }
    }
    assert_eq!(found, 97);
    Ok(())
}

/// One H128-clean half per card, the same views as the arena layout the engine allocates.
#[test]
fn dense_matrices_match_the_arenas_of_every_placement() -> Result<()> {
    let (view, catalog) = (package(), catalog());
    let manifest = view.fitq2().unwrap();
    let checkpoint = Checkpoint::open_view_for_spark_role(view, "test", |_| false)?;
    for (gpus, placement) in [(1, AttentionPlacement::Heads), (2, AttentionPlacement::Heads),
        (2, AttentionPlacement::Context), (2, AttentionPlacement::Layers)] {
        let modes = layer_modes(&catalog.cfg, gpus, placement);
        let arenas = target_arenas(&checkpoint, &catalog.cfg, &catalog.core, &modes, gpus)?;
        let mut seen = 0;
        for (gpu, arena) in arenas.iter().enumerate() {
            let rank = catalog.dense_rank(manifest, &modes, gpus, gpu)?;
            seen += rank.native.len();
            assert_eq!(rank.native.iter().map(|s| &s.stem).collect::<Vec<_>>(), arena.core.keys().collect::<Vec<_>>());
            for staging in &rank.native {
                staging.validate_against_core_layout(&arena.core[&staging.stem])?;
            }
            for matrix in &rank.decoded {
                let [n, k] = matrix.source.local_shape;
                let bytes = arena.arena.view(&matrix.view).with_context(|| matrix.view.clone())?.bytes();
                assert!(matrix.offset + 2 * n * k <= bytes, "{}", matrix.view);
            }
        }
        assert_eq!(seen, if gpus == 2 && placement != AttentionPlacement::Layers { 2 * 334 } else { 334 });
    }
    Ok(())
}

#[test]
fn experts_are_split_over_every_world_with_their_own_codes() -> Result<()> {
    let (view, catalog) = (package(), catalog());
    for (world, spark) in [(1, false), (2, false), (1, true), (2, true), (4, true)] {
        for layer in [1, 41] {
            for rank in 0..world {
                let staged = catalog.routed_layer(view, layer, ExpertRank { rank, world, spark }, false,
                    ExpertTileOrder::InputMajor)?;
                assert_eq!(verify_fitq2_ep_expert_block(&staged, 0, 1, 512)?.len(), 512);
                assert_eq!((staged.hidden, staged.local_intermediate, staged.tiers.len()), (1536, 1536 / world, 3));
                staged.verify_accounting()?;
            }
        }
    }
    Ok(())
}

/// The catalog of the package after `edit`.
fn changed(edit: impl FnOnce(&mut BTreeMap<String, Record>)) -> Result<Catalog> {
    let mut manifest = package().fitq2().unwrap().clone();
    edit(&mut manifest.records);
    Catalog::from_manifest(&fixture::config(), &manifest, |_| false, false)
}

const NORM: &str = "model.norm.weight";
const O_PROJ: &str = "model.layers.2.self_attn.o_proj.weight";
const KV_B: &str = "model.layers.2.self_attn.kv_b_proj.weight";
const GATE_UP: &str = "model.layers.3.mlp.experts.7.gate_up";
const DOWN: &str = "model.layers.3.mlp.experts.7.down";
const FC1: &str = "vit.layers.0.mlp.dense_h_to_4h.weight";
const DRAFT_Q: &str = "model.dfly_layers.0.self_attn.q_b_proj.weight";

fn recode(record: &mut Record, code: u32) {
    let Kind::Linear { marker, .. } = &mut record.kind else { panic!("not encoded") };
    *marker = code;
}

/// Store `name` as an encoded matrix.
fn encode(records: &mut BTreeMap<String, Record>, name: &str, code: u32) {
    records.get_mut(name).unwrap().kind = Kind::Linear { marker: code, sign_in: "in.model.layers.2.self_attn.o_proj".into() };
}

fn rename(records: &mut BTreeMap<String, Record>, from: &str, to: &str) {
    let record = records.remove(from).unwrap();
    records.insert(to.into(), record);
}

/// Store a copy of the signs record `signs` as `name`.
fn signs_as(records: &mut BTreeMap<String, Record>, signs: &str, name: &str) {
    let copy = records[signs].clone();
    assert!(copy.parts.contains_key("bits"));
    records.insert(name.into(), copy);
}

#[test]
fn a_package_that_is_not_hy4_flash_is_an_error() {
    type Edit = fn(&mut BTreeMap<String, Record>);
    let cases: &[(&str, Edit)] = &[
        ("the package lacks model.norm.weight", |r| { r.remove(NORM); }),
        ("the package lacks model.layers.1.engram_layer.value_proj.bias", |r| { r.remove("model.layers.1.engram_layer.value_proj.bias"); }),
        ("the package lacks model.layers.2.self_attn.o_proj.weight", |r| { r.remove(O_PROJ); }),
        ("the package lacks model.layers.11.engram_layer.multi_head_embedding.embedding.weight",
            |r| { r.remove("model.layers.11.engram_layer.multi_head_embedding.embedding.weight"); }),
        ("the package lacks model.layers.11.engram_layer.lookup_table", |r| { r.remove("model.layers.11.engram_layer.lookup_table"); }),
        ("the package lacks model.dfly_layers.0.self_attn.q_b_proj.weight", |r| { r.remove(DRAFT_Q); }),
        ("the package lacks model.layers.3.mlp.experts.7.gate_up", |r| { r.remove(GATE_UP); }),
        ("the package lacks model.layers.3.mlp.experts.7.down", |r| { r.remove(DOWN); }),
        // Encoded and unencoded parts of a tower.
        ("the package lacks vit.layers.0.mlp.dense_h_to_4h.weight", |r| { r.remove(FC1); }),
        ("the package lacks vit.layers.26.input_layernorm.bias", |r| { r.remove("vit.layers.26.input_layernorm.bias"); }),
        // Signs under the name of a target tensor, an expert, a drafter norm, a vision norm and the confidence head.
        ("model.norm.weight: holds input signs", |r| signs_as(r, "in.model.layers.2.self_attn.q_b_proj", NORM)),
        ("experts.7.down: holds input signs", |r| signs_as(r, "in.model.layers.3.mlp.experts.7.down", DOWN)),
        ("final_norm.weight: holds input signs",
            |r| signs_as(r, "in.model.layers.2.self_attn.q_b_proj", "model.dfly_layers.final_norm.weight")),
        ("vit.layers.0.input_layernorm.weight: holds input signs",
            |r| signs_as(r, "in.vit.layers.0.mlp.dense_h_to_4h.weight", "vit.layers.0.input_layernorm.weight")),
        ("confidence_head.proj.bias: holds input signs",
            |r| signs_as(r, "in.vit.layers.0.mlp.dense_h_to_4h.weight", "model.dfly_layers.confidence_head.proj.bias")),
        ("model.extra.weight is not a tensor", |r| rename(r, NORM, "model.extra.weight")),
        ("model.dfly_layers.5.mlp.up_proj.weight is not a tensor",
            |r| rename(r, "model.dfly_layers.4.mlp.up_proj.weight", "model.dfly_layers.5.mlp.up_proj.weight")),
        ("vit.layers.27.input_layernorm.bias is not a tensor",
            |r| rename(r, "vit.layers.26.input_layernorm.bias", "vit.layers.27.input_layernorm.bias")),
        ("the model has 512 experts", |r| rename(r, DOWN, "model.layers.3.mlp.experts.512.down")),
        ("layer 0 has no routed experts", |r| rename(r, DOWN, "model.layers.0.mlp.experts.7.down")),
        ("layer 42 has no routed experts", |r| rename(r, DOWN, "model.layers.42.mlp.experts.7.down")),
        ("model.layers.3.mlp.experts.7.side is not a tensor", |r| rename(r, DOWN, "model.layers.3.mlp.experts.7.side")),
        ("model.norm.weight: expected [3072], found [3200]", |r| r.get_mut(NORM).unwrap().shape = vec![3200]),
        ("model.layers.2.self_attn.o_proj.weight: expected [3072, 16384]", |r| r.get_mut(O_PROJ).unwrap().shape = vec![3072, 8192]),
        ("model.layers.3.mlp.experts.7.down: expected [1536, 1536]", |r| r.get_mut(DOWN).unwrap().shape = vec![3072, 1536]),
        ("model.layers.3.mlp.experts.7.gate_up: expected [3072, 1536]", |r| r.get_mut(GATE_UP).unwrap().shape = vec![1536, 1536]),
        ("dense_h_to_4h.weight: expected [4304, 1152]", |r| r.get_mut(FC1).unwrap().shape = vec![1152, 4304]),
        ("model.norm.weight: the manifest gives layer 0", |r| r.get_mut(NORM).unwrap().layer = 0),
        ("o_proj.weight: the manifest gives layer 3", |r| r.get_mut(O_PROJ).unwrap().layer = 3),
        ("experts.7.down: the manifest gives layer 2", |r| r.get_mut(DOWN).unwrap().layer = 2),
        ("model.norm.weight: expected Bf16 [3072], found F32", |r| r.get_mut(NORM).unwrap().parts.get_mut("data").unwrap().dtype = DType::F32),
        ("model.hc_head.hc_head_base: expected F32 [4], found Bf16",
            |r| r.get_mut("model.hc_head.hc_head_base").unwrap().parts.get_mut("data").unwrap().dtype = DType::Bf16),
        ("q_b_proj.weight: expected Bf16 [8192, 1024]", |r| r.get_mut(DRAFT_Q).unwrap().shape = vec![8192, 512]),
        ("model.norm.weight: stored under another name, p7", |r| r.get_mut(NORM).unwrap().parts.get_mut("data").unwrap().name = "p7".into()),
        ("this expert has the matrix twice", |r| {
            let copy = r[DOWN].clone();
            r.insert(format!("{DOWN}.weight"), copy);
        }),
        ("experts.7: gate and up must be one matrix or one each", |r| {
            rename(r, GATE_UP, "model.layers.3.mlp.experts.7.gate");
            r.get_mut("model.layers.3.mlp.experts.7.gate").unwrap().shape = vec![1536, 1536];
        }),
        ("experts.7.down: an expert must be packed", |r| {
            let part = r.get_mut(DOWN).unwrap().parts.remove("streams").unwrap();
            r.get_mut(DOWN).unwrap().parts.insert("u8".into(), part);
        }),
        ("experts.7.down: an expert must be packed", |r| r.get_mut(DOWN).unwrap().kind = Kind::Exact),
        ("key_value_projection.weight: must be stored unencoded",
            |r| encode(r, "model.layers.1.self_attn.compressed_indexer.key_value_projection.weight", 8)),
        ("lm_head.weight: cannot be stored as Int8Row", |r| r.get_mut(HEAD_WEIGHT).unwrap().kind = Kind::Int8Row),
        ("model.embed_tokens.weight: cannot be stored as InputRotated", |r| {
            let kind = r[HEAD_WEIGHT].kind.clone();
            r.get_mut(EMBEDDING).unwrap().kind = kind;
        }),
        ("dense_h_to_4h.weight: native fq6 vision rotation mismatch (expected rot_in=128, got rot_in=16)", |r| {
            let Kind::NativeVisionFq6 { rot_in, .. } = &mut r.get_mut(FC1).unwrap().kind else { panic!("not native fq6") };
            *rot_in = 16;
        }),
        ("vit.embeddings.position_embedding.weight: not an eligible Hy4-flash native fq6 vision GEMM", |r| {
            let kind = r[FC1].kind.clone();
            r.get_mut("vit.embeddings.position_embedding.weight").unwrap().kind = kind;
        }),
    ];
    for (want, edit) in cases {
        let error = format!("{:#}", changed(edit).expect_err(want));
        assert!(error.contains(want), "want {want:?}, got {error:?}");
    }
}

#[test]
fn what_has_no_program_is_refused_by_tensor() -> Result<()> {
    type Edit = fn(&mut BTreeMap<String, Record>);
    let cases: &[(&str, &str, Edit)] = &[
        (O_PROJ, "no program runs a dense matrix in code 20025 (only fq0p5 to fq6 and plain8)", |r| recode(r.get_mut(O_PROJ).unwrap(), 20025)),
        (KV_B, "no program runs a dense matrix in code 99999 ", |r| recode(r.get_mut(KV_B).unwrap(), 99999)),
        ("model.layers.1.self_attn.compressed_indexer.token_key_projection.weight", "no FITQ program runs this matrix",
            |r| encode(r, "model.layers.1.self_attn.compressed_indexer.token_key_projection.weight", 8)),
        ("model.layers.1.mlp.gate.weight", "no FITQ program runs this matrix", |r| encode(r, "model.layers.1.mlp.gate.weight", 8)),
        ("model.layers.1.self_attn.kv_a_proj_with_mqa.weight", "no FITQ program runs this matrix",
            |r| encode(r, "model.layers.1.self_attn.kv_a_proj_with_mqa.weight", 1046)),
        (HEAD_WEIGHT, "no FITQ program runs this matrix", |r| encode(r, HEAD_WEIGHT, 1046)),
        (DRAFT_Q, "an encoded drafter has no programs", |r| encode(r, DRAFT_Q, 1046)),
        (FC1, "unsupported Hy4-flash vision encoding", |r| encode(r, FC1, 1046)),
        // Every packed code has a routed program.
        (GATE_UP, "no routed program decodes plain8 (2 matrices use it)", |r| {
            recode(r.get_mut(GATE_UP).unwrap(), 8);
            recode(r.get_mut("model.layers.9.mlp.experts.0.down").unwrap(), 8);
        }),
        ("model.layers.3.mlp.experts", "5 codes in one layer; the routed programs take 4", |r| {
            // Layer 3 has fq1p25, fq1p5 and fq1p75.
            recode(r.get_mut(GATE_UP).unwrap(), 4);
            recode(r.get_mut(DOWN).unwrap(), 1046);
        }),
    ];
    for (tensor, reason, edit) in cases {
        let catalog = changed(edit)?;
        assert_eq!(catalog.refusals.len(), 1, "{:?}", catalog.refusals);
        assert_eq!(&catalog.refusals[0].tensor, tensor);
        assert!(catalog.refusals[0].reason.contains(reason), "{:?}", catalog.refusals);
        let error = format!("{:#}", catalog.require_programs().unwrap_err());
        assert!(error.contains(&format!("{tensor}: {}", catalog.refusals[0].reason)), "{error}");
        assert!(catalog.routed_programs().is_err());
        let stem = tensor.strip_suffix(".weight").unwrap_or(tensor);
        assert!(!catalog.core.contains_key(stem) && !catalog.decoded.contains_key(stem));
    }
    // A long list is cut, and says so.
    let catalog = changed(|records| {
        for layer in 2..14 { recode(records.get_mut(&format!("model.layers.{layer}.self_attn.o_proj.weight")).unwrap(), 20025); }
    })?;
    let error = format!("{:#}", catalog.require_programs().unwrap_err());
    assert!(catalog.refusals.len() == 12 && error.ends_with("; and 4 more"), "{error}");
    // All six sub-2-bit FITQ 2.0 codes are admitted on dense core and decoded matrices.
    let catalog = changed(|records| {
        for (layer, marker) in [(2, 20050), (3, 20075), (4, 20100), (5, 20125), (6, 20150), (7, 20175)] {
            recode(records.get_mut(&format!("model.layers.{layer}.self_attn.o_proj.weight")).unwrap(), marker);
        }
        recode(records.get_mut(KV_B).unwrap(), 20150);
    })?;
    catalog.require_programs()?;
    Ok(())
}

#[test]
fn other_forms_the_engine_can_run_are_taken() -> Result<()> {
    // Two codes for all experts, stored as separate gate and up matrices.
    let catalog = changed(|records| {
        for record in records.values_mut().filter(|record| record.role == "proj" && record.shape[1] == 1536) {
            if let Kind::Linear { marker, .. } = &mut record.kind {
                if *marker != 8 { *marker = if record.shape[0] == 3072 { 2020 } else { 2030 }; }
            }
        }
        let mut gate = records.remove(GATE_UP).unwrap();
        gate.shape = vec![1536, 1536];
        records.insert("model.layers.3.mlp.experts.7.up_proj.weight".into(), gate.clone());
        records.insert("model.layers.3.mlp.experts.7.gate_proj.weight".into(), gate);
    })?;
    assert_eq!(catalog.routed_programs()?, SlotPrograms::for_codes([2020, 2030], true)?);
    assert_eq!((catalog.experts[&3].gate_up[7], catalog.experts[&3].down[7]), (2020, 2030));

    // Unencoded core, head and embedding.
    let catalog = changed(|records| {
        for name in [O_PROJ, KV_B, HEAD_WEIGHT, EMBEDDING] {
            let record = records.get_mut(name).unwrap();
            let mut data = record.parts.values().next().unwrap().clone();
            (data.name, data.dtype) = (name.into(), DType::Bf16);
            (record.kind, record.parts) = (Kind::Exact, BTreeMap::from([("data".into(), data)]));
        }
    })?;
    for name in [O_PROJ, KV_B, HEAD_WEIGHT, EMBEDDING] { assert_eq!(catalog.roles[name], Role::Exact); }
    catalog.require_programs()
}

#[test]
fn gate_and_up_of_one_expert_share_their_code() {
    let error = changed(|records| {
        let mut gate = records.remove(GATE_UP).unwrap();
        gate.shape = vec![1536, 1536];
        records.insert("model.layers.3.mlp.experts.7.up".into(), gate.clone());
        recode(&mut gate, 4);
        records.insert("model.layers.3.mlp.experts.7.gate".into(), gate);
    }).unwrap_err();
    assert!(format!("{error:#}").contains("experts.7: gate and up have different codes"), "{error:#}");
}

/// Nothing stands in for the BF16 tables of a model trained on them.
#[test]
fn a_model_trained_on_bf16_rows_must_bring_its_tables() -> Result<()> {
    let mut config = fixture::config();
    config["text_config"]["engram_fp8_embedding"] = false.into();
    let mut manifest = package().fitq2().unwrap().clone();
    let catalog = Catalog::from_manifest(&config, &manifest, |_| false, true)?;
    assert!(catalog.roles.values().any(|role| *role == Role::EngramTable));
    let parts = catalog.components(&manifest)?;
    assert_ne!(parts.iter().find(|part| part.component == Component::MappedTable).unwrap().status, cuteafd_loader_plan::plan::Status::Unused);
    manifest.records.retain(|name, _| !name.contains(".multi_head_embedding."));
    let error = Catalog::from_manifest(&config, &manifest, |_| false, true).unwrap_err().to_string();
    assert_eq!(error, "the package lacks model.layers.1.engram_layer.multi_head_embedding.embedding.weight");
    Ok(())
}

/// The Engram tables with their lookup tables and the vision tower may come from another checkpoint.
#[test]
fn another_checkpoint_can_supply_tables_and_vision() -> Result<()> {
    let mut manifest = package().fitq2().unwrap().clone();
    manifest.records.retain(|name, _| !name.contains(".multi_head_embedding.") && !name.ends_with(".lookup_table")
        && !name.starts_with("vit."));
    let read = |supplied: fn(&str) -> bool, tables| Catalog::from_manifest(&fixture::config(), &manifest, supplied, tables);
    let catalog = read(|name| name.ends_with(".lookup_table"), true)?;
    assert!(!catalog.roles.values().any(|role| matches!(role, Role::EngramTable | Role::Vision)));
    let cases: [(fn(&str) -> bool, bool, &str); 2] = [
        (|_| false, true, "model.layers.1.engram_layer.lookup_table"),
        (|name| name.ends_with(".lookup_table"), false, "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"),
    ];
    for (supplied, tables, lacks) in cases {
        assert_eq!(read(supplied, tables).unwrap_err().to_string(), format!("the package lacks {lacks}"));
    }
    Ok(())
}

#[test]
fn slices_and_views_have_hand_computed_sizes() -> Result<()> {
    let (manifest, catalog) = (package().fitq2().unwrap(), catalog());
    // q_b of a sparse layer: 32 heads of 256, from 1024, at 6 bits.
    let q_b = "model.layers.1.self_attn.q_b_proj";
    for (ranks, rows) in [(1, 8192), (2, 4096)] {
        let slice = &catalog.dense_slices(ranks)?[q_b];
        assert_eq!((slice.tp, slice.shape), (ranks, [rows, 1024]));
        assert_eq!((slice.bytes.tiles, slice.bytes.row_scales), (rows as u64 * 768, rows as u64 * 4));
        assert_eq!((slice.bytes.input_signs, slice.bytes.output_signs), (2048, rows as u64 * 2));
    }
    // Latent projections stay whole on both cards; inputs of o_proj are halved.
    let slices = catalog.dense_slices(2)?;
    assert_eq!((slices["model.layers.1.mlp.routed_expert_up_proj"].tp, slices["model.layers.1.mlp.routed_expert_up_proj"].shape), (1, [3072, 1536]));
    assert_eq!(slices["model.layers.2.self_attn.o_proj"].shape, [3072, 8192]);

    let modes = layer_modes(&catalog.cfg, 2, AttentionPlacement::Context);
    let rank = catalog.dense_rank(manifest, &modes, 2, 1)?;
    let decoded = |record: &str| rank.decoded.iter().find(|matrix| matrix.source.record_name == record).unwrap();
    // 64 heads of 448 rows in a sliding layer: the second card has the last 32.
    let kv_b = decoded(KV_B);
    assert_eq!(kv_b.source.output_bands, [14336..28672]);
    assert_eq!((kv_b.view.as_str(), kv_b.offset), (KV_B, 0));
    let key = decoded("model.layers.11.engram_layer.key_projs.2.weight");
    assert_eq!((key.view.as_str(), key.offset), ("model.layers.11.engram_layer.key_projs.packed.weight", 2 * 3072 * 1536 * 2));
    assert_eq!(key.source.local_shape, [3072, 1536]);
    assert_eq!(decoded("model.layers.11.engram_layer.value_proj.weight").view, "model.layers.11.engram_layer.value_proj.weight");

    // The plan's slices: attention split over two cards, or whole layers on each.
    let planned = |attention| anyhow::Ok(Hy4Flash.fitq2_dense_slices(package(), 2, attention)?.unwrap());
    assert_eq!(planned(AttentionPlacement::Heads)?[q_b].shape, [4096, 1024]);
    assert_eq!(planned(AttentionPlacement::Layers)?[q_b].shape, [8192, 1024]);

    // Whole layers: the first card has 0..21, and no matrix is split.
    let modes = layer_modes(&catalog.cfg, 2, AttentionPlacement::Layers);
    let rank = catalog.dense_rank(manifest, &modes, 2, 0)?;
    assert_eq!(rank.native.len(), 6 + 20 * 8);
    assert!(rank.native.iter().all(|staging| staging.global_shape == staging.local_shape));
    assert!(catalog.dense_rank(manifest, &modes, 2, 2).is_err() && catalog.dense_rank(manifest, &modes[1..], 2, 0).is_err());
    let split = layer_modes(&catalog.cfg, 2, AttentionPlacement::Heads);
    assert!(catalog.dense_rank(manifest, &split, 1, 0).is_err());
    Ok(())
}

/// `cuteafd plan` shows every part, and names what has no program.
#[test]
fn the_plan_shows_every_part_of_the_package() -> Result<()> {
    use cuteafd_loader_plan::plan::{render, spec::Component, PlanInput, PlanOptions, RuntimeStatus, Status};
    let options = PlanOptions { inventory_host_memory: Some((16 << 30, 8 << 30)), ..Default::default() };
    let input = PlanInput::open_with_families(package().snapshot(), crate::FAMILIES)?;
    let report = input.plan_spark_count(&options, 6, Some(2))?;
    // Without the second checkpoint the tables are missing.
    assert_eq!((report.family.as_deref(), report.runtime), (Some("hy4_flash"), Some(RuntimeStatus::Serving)));
    assert!(!report.fits && !report.executable());
    assert!(report.config_error.as_ref().is_some_and(|error| error.contains("FP8 Engram")), "{:?}", report.config_error);
    let part = |component| report.components.iter().find(|part| part.component == component).unwrap();
    // The BF16 tables: 160 rows of 96 values at 4 layers.
    let tables = part(Component::MappedTable);
    assert_eq!((tables.tensors, tables.bytes, tables.status), (4, 4 * 160 * 96 * 2, Status::Unused));
    let vision = part(Component::Vision);
    assert_eq!(vision.status, Status::Planned);
    assert_eq!(vision.formats.get("FITQ fq6"), Some(&162));
    assert_eq!(vision.formats.get("BF16"), Some(&279));
    assert_eq!(part(Component::RoutedExpert).formats.values().sum::<usize>(), 41 * 512 * 2);
    // int8row: 120832 rows of 3072 bytes and an F16 scale.
    assert_eq!(part(Component::Embedding).bytes, 120832 * (3072 + 2));
    // Head in fq6, row scales and the shared input signs; no output signs.
    assert_eq!(part(Component::LmHead).bytes, 120832 * 3072 * 6 / 8 + 120832 * 4 + 3072 / 8);
    let inventory = report.fitq2.as_ref().unwrap();
    assert_eq!(report.components.iter().map(|part| part.bytes).sum::<u64>(), inventory.stored_bytes);
    assert_eq!(inventory.dense_slices.as_ref().unwrap().len(), 334);
    let text = render(&report);
    for want in ["mapped_table", "int8row x1", "FITQ plain8", "FITQ fq6"] {
        assert!(text.contains(want), "{want} not in\n{text}");
    }

    // A layer with more codes than the routed programs take, and an encoded drafter.
    let five = |record: &str| match record { GATE_UP => Some("fq4"), DOWN => Some("fq6"), _ => None };
    let recoded = |code: &dyn Fn(&str) -> Option<&'static str>| -> Result<_> {
        let dir = tempfile::tempdir()?;
        fixture::write_with(dir.path(), code, |_| {});
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let report = input.plan_spark_count(&options, 6, Some(2));
        Ok((dir, report))
    };
    let (_dir, refused) = recoded(&five)?;
    let error = format!("{:#}", anyhow::Error::from(refused.err().context("five codes in a layer have a program now")?));
    assert!(error.contains("model.layers.3.mlp.experts: 5 codes in one layer; the routed programs take 4"), "{error}");
    // Any other reason stands alone, even if the package has such a layer.
    let dir = tempfile::tempdir()?;
    fixture::write_with(dir.path(), five, |_| {});
    let three = PlanOptions {
        layout: Some(cuteafd_loader_plan::plan::layout::LayoutOptions { rtx_bytes: vec![96 << 30; 3], ..Default::default() }), ..options.clone()
    };
    let refused = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?.plan_spark_count(&three, 6, Some(2)).err().unwrap();
    let error = format!("{:#}", anyhow::Error::from(refused));
    assert!(error.contains("one or two local RTX devices") && !error.contains("model.layers.3"), "{error}");
    // The plan counts core matrices in any dense code, tiles of 16 x 16 values.
    let (_dir, report) = recoded(&|record| match record { O_PROJ => Some("fq5p5"), KV_B => Some("fq4"), _ => None })?;
    let report = report?;
    let text = render(&report);
    assert!(text.contains("FITQ fq5p5") && text.contains("FITQ fq4"), "{text}");
    let slices = report.fitq2.as_ref().unwrap().dense_slices.as_ref().unwrap();
    assert_eq!(slices[O_PROJ.strip_suffix(".weight").unwrap()].bytes.tiles, 3072 * 16384 / 256 * 176);
    let (_dir, report) = recoded(&|record| (record == DRAFT_Q).then_some("fq6"))?;
    let report = report?;
    let text = render(&report);
    assert!(text.contains(&format!("{DRAFT_Q}: an encoded drafter has no programs")), "{text}");
    assert_eq!(report.components.iter().find(|part| part.component == Component::Speculator).unwrap().status, Status::MissingKernel);
    Ok(())
}

fn dfly21_config() -> serde_json::Value {
    let mut config = fixture::config();
    config["dfly_enable_hidden_correction"] = false.into();
    config["dfly_enable_logit_correction"] = true.into();
    config["dfly_logit_correction_num_slots"] = 7.into();
    config["dfly_sample_from_anchor"] = true.into();
    config["dfly_block_size"] = 8.into();
    config["dfly_mtp_fusion"] = "fuse012".into();
    config
}

#[test]
fn dfly21_partial_fq6_keeps_exact_kv_a_and_names_wrong_codes() -> Result<()> {
    const QB: &str = "model.dfly_layers.0.self_attn.q_b_proj.weight";
    let dir = tempfile::tempdir()?;
    let config = dfly21_config();
    fixture::write_config(dir.path(), config.clone(), |name| (name == QB).then_some("fq6"), |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let dfly = Hy4DflyConfig::from_hf(&config, &catalog.cfg)?.unwrap();
    let checkpoint = Checkpoint::open_view_for_role(&view, "DFly2", |name| name.starts_with(draft::PREFIX))?;
    let mut admission = draft::Admission::new_tp(&checkpoint, &catalog.cfg, &dfly, &catalog.core,
        cuteafd_core::MlaKvLayout::Fp8, 1, 64, 2)?;
    assert!(admission.bind_fitq_programs(&fixture::programs(|_| {}), DraftPolicy::Int8).is_err());
    admission.bind_fitq_programs(&fixture::programs(|_| {}), DraftPolicy::Exact)?;
    assert!(admission.ranks.iter().all(|r| !r.trellis.as_ref().unwrap().extents.contains_key("a8_decode")));
    admission.bind_fitq_programs(&fixture::build(&[], true, |_| {}), DraftPolicy::Int8)?;
    for rank in admission.ranks {
        assert_eq!(rank.weights.fitq.len(), 1);
        assert!(rank.weights.fitq_rot64.is_empty());
        assert!(rank.workspace.view("kv_a_fq6_scratch").is_none());
        assert_eq!(rank.weights.arena.view("model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight")
            .unwrap().bytes(), 576 * 3072 * 2);
    }
    let mut wrong = view.fitq2().unwrap().records[QB].clone();
    recode(&mut wrong, 4);
    let error = draft::check_fq6(&dfly, QB, &wrong.shape, &wrong).unwrap_err().to_string();
    assert!(error.contains(QB) && error.contains("found fq4 H128 [8192, 1024]"), "{error}");
    Ok(())
}

#[test]
fn dfly21_fq6_uses_rank_local_packed_views_and_absorbed_mla() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let config = dfly21_config();
    let text = Hy4FlashConfig::from_hf(&config)?;
    let dfly = Hy4DflyConfig::from_hf(&config, &text)?.unwrap();
    let shapes = draft::tensor_shapes(&text, &dfly);
    fixture::write_config(dir.path(), config, |name| {
        let shape = shapes.get(name)?;
        (shape.len() == 2 && !name.ends_with(".out_proj.weight")).then_some("fq6")
    }, |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    assert!(catalog.core.keys().all(|stem| !stem.starts_with(draft::PREFIX)));
    let checkpoint = Checkpoint::open_view_for_role(&view, "DFly2", |name| name.starts_with(draft::PREFIX))?;
    let h128_only = fixture::build(&[], true, |_| {});
    let mut programs = h128_only.clone();
    let pointers = [
        ("x", "bfloat16", "[rows,3072]", "in"), ("payload", "uint8", "[1329408]", "in"),
        ("suh", "float16", "[3072]", "in"), ("svh", "float16", "[576]", "in"),
        ("scratch", "uint8", "[6580224]", "scratch"), ("output", "bfloat16", "[rows,576]", "out"),
    ].map(|(name, dtype, shape, role)| serde_json::json!({"name":name, "dtype":dtype, "shape":shape, "role":role}));
    programs["programs"].as_array_mut().unwrap().push(serde_json::json!({
        "name":"fitq2_fq6_rot64_decode_k3072_n576_a8", "capacity_rows":448, "pointers":pointers,
        "scalars":[{"name":"rows","type":"int32"},{"name":"cta_limit","type":"int32"}],
        "scratch_bytes_at_capacity":{"scratch":6580224},
        "geometry":{"abi_version":1,"kind":"fq6","rot_in":128,"rot_out":64,"input_features":3072,
            "output_features":576,"max_rows":448,"exact_row_cap":448,"phase":"decode","precision":"a8",
            "output_dtype":"bf16","prerotated":false,"live_rows":false}
    }));
    let mut incomplete = programs.clone();
    incomplete["programs"].as_array_mut().unwrap()
        .retain(|program| !program["name"].as_str().unwrap().contains("draft_logit_down"));
    for tp in [1, 2] {
        let mut admission = draft::Admission::new_tp(&checkpoint, &text, &dfly, &catalog.core,
            cuteafd_core::MlaKvLayout::Fp8, 64, 64, tp)?;
        admission.bind_fitq_programs(&programs, DraftPolicy::Int8)?;
        let missing = admission.bind_fitq_programs(&h128_only, DraftPolicy::Int8).unwrap_err();
        assert!(missing.to_string().contains("missing fitq2_fq6_rot64_decode_k3072_n576_a8"), "{missing:#}");
        let failure = admission.bind_fitq_programs(&incomplete, DraftPolicy::Int8).unwrap_err();
        assert!(failure.to_string().contains("logit_correction.down_proj"), "{failure:#}");
        for rank in admission.ranks {
            let weights = rank.weights;
            assert_eq!(weights.fitq.len(), if rank.rank == 0 { 39 } else { 35 });
            assert_eq!(weights.fitq_absorbed.len(), 5);
            assert_eq!(weights.fitq_rot64.len(), 5);
            assert!(rank.workspace.view("kv_padded").is_none());
            assert_eq!(rank.workspace.view("kv_a_fq6_scratch").unwrap().bytes(), 6_580_224);
            for stem in &weights.fitq_rot64 {
                assert!(weights.arena.view(&format!("{stem}.weight")).is_none());
                for (suffix, bytes) in [("trellis", 1_329_408), ("suh", 6144), ("svh", 1152)] {
                    assert_eq!(weights.arena.view(&format!("{stem}.{suffix}")).unwrap().bytes(), bytes);
                }
            }
            assert_eq!(rank.conversion_requests.len(), 4);
            let scratch = rank.trellis.unwrap();
            assert_eq!(scratch.extents.len(), 2);
            assert_eq!(scratch.extents["accumulator"], 64 * (9216 / tp) * 4);
            assert_eq!(scratch.extents["a8_decode"],
                cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, 3072, 16384)?);
            for source in &weights.fitq {
                assert_eq!(source.marker, FITQ2_FQ6_MARKER);
                assert!(weights.arena.view(&source.record_name).is_none());
                for (name, bytes) in source.arena_regions() {
                    assert_eq!(weights.arena.view(&name).unwrap().bytes(), bytes);
                }
                if source.stem.ends_with(".mlp.down_proj") {
                    assert_eq!(source.local_shape, [3072, 9216 / tp]);
                    assert_eq!(source.program_key().2, tp);
                }
            }
            for source in weights.fitq_absorbed.values() {
                assert_eq!(weights.arena.view(&source.record_name).unwrap().bytes(), 14336 / tp * 512 * 2);
                assert!(weights.arena.view(&format!("{}.trellis", source.stem)).is_none());
            }
        }
    }
    Ok(())
}
