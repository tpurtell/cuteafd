use crate::shared::experts::rtx::push::fitq2_group::Fitq2Group;
use super::*;
use crate::families::ling33::weights_push::{adopt, Group};
use crate::shared::{
    experts::rtx::push::tests::check_fitq2_alone,
    fitq2_staging::HostArenaSink,
    memory::{push_fitq2::{check_landing, RoutedPush, RtxSet}, push_fitq2_dense::check_group_landing, TEST_ARENA},
};
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    fitq2::slots::code_kind,
    fitq2::fixture::{block_float_records, int8row_record, linear_record, low_tile, patterned_bytes, signs_record, write_package, PartSpec},
};
use cuteafd_loader_ling33::families::ling33::{cache::MlaOwners, catalog::{is_vision_tensor, Stored, CORE_WIDTHS}, testing::{fitq2_config, official_config, official_tensors, LOW_CODES},
    Ling33Attention};
use cuteafd_loader_placement::plan::{checkpoint::CoreView, testing::write_snapshot};
use cuteafd_loader_placement::formats::fitq2::{plan_dense_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
    RoutedLayerStaging};
use rustix::fs::{setxattr, XattrFlags};
use serde_json::{json, Value};
use Ling33Attention::{Kda, SparseMla};

/// The codes of the experts of the two packages (RFC 2.3).
pub(crate) const BPW4: &[&str] = &["fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5"];
pub(crate) const BPW2: &[&str] = &["fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3"];

/// Small matrices with the real names and block sizes. Layer 0 is dense, 2 and 3 have the sparse MLA.
pub(crate) fn config() -> Ling33Config {
    let official = Ling33Config::from_hf(&official_config()).unwrap();
    Ling33Config { hidden: 512, vocab: 256, layers: 4, attention: vec![Kda, Kda, SparseMla, SparseMla], first_dense: 1,
        dense_intermediate: 512, experts: 16, moe_intermediate: 512, shared_intermediate: 512, heads: 4, q_lora_rank: 256,
        routed_limits: vec![0.0; 4], shared_limits: vec![0.0; 4], ..official }
}

type Item = (String, i64, (Value, Vec<PartSpec>));

pub(crate) struct Package {
    _dir: tempfile::TempDir,
    pub cfg: Ling33Config,
    pub view: CheckpointView,
    pub expected: BTreeMap<String, Vec<usize>>,
    /// Of the vendor's checkpoint; a package has its manifest.
    pub official: Option<Catalog>,
}

/// `exact` keeps a matrix in BF16, as FITQ may.
pub(crate) fn package(codes: &[&str], exact: impl Fn(&str) -> bool) -> Package { package_of(config(), codes, exact) }

/// As [`package`], for a model of another size.
pub(crate) fn package_of(cfg: Ling33Config, codes: &[&str], exact: impl Fn(&str) -> bool) -> Package {
    package_with_head(cfg, codes, exact, [128, 1])
}

/// As [`package_of`], with the head's rotations: `[128, 1]` is the stock package's, decoded to BF16 at load; with
/// `[128; 2]` the head stays encoded.
pub(crate) fn package_with_head(cfg: Ling33Config, codes: &[&str], exact: impl Fn(&str) -> bool, head: [usize; 2]) -> Package {
    package_with_gates(cfg, codes, exact, head, |_| false)
}

/// Every `f_proj` and `g_proj` of a KDA layer in FP8 with block scales, but `f_proj` of layer 1.
pub(crate) fn mixed_gates(name: &str) -> bool { !name.contains("layers.1.attention.f_proj") }

/// As [`package_with_head`], with those `f_proj` and `g_proj` of a KDA layer in FP8 with block scales that `fp8` names.
pub(crate) fn package_with_gates(cfg: Ling33Config, codes: &[&str], exact: impl Fn(&str) -> bool, head: [usize; 2], fp8: impl Fn(&str) -> bool) -> Package {
    let mut records: Vec<Item> = Vec::new();
    let mut seed = 1;
    let plain = |seed: u32, dtype: &'static str, shape: &[usize]| {
        let bytes = shape.iter().product::<usize>() * if dtype == "F32" { 4 } else { 2 };
        (json!({"kind":"exact","dtype":dtype,"role":"tensor","shape":shape}),
            vec![PartSpec("data", dtype, shape.to_vec(), patterned_bytes(seed.into(), dtype, bytes))])
    };
    let mut put = |name: String, layer: i64, record: Option<(&str, [usize; 2], [usize; 2], &str)>, dtype: &'static str, shape: &[usize]| {
        seed += 2;
        let gate = layer >= 0 && cfg.attention[layer as usize] == Kda && (name.ends_with(".f_proj.weight") || name.ends_with(".g_proj.weight"));
        if gate && fp8(&name) {
            records.extend(block_float_records(&name, [shape[0], shape[1]], Some(seed.into())).map(|(name, record)| (name, layer, record)));
            return;
        }
        let record = match record {
            Some((code, shape, rotations, signs)) if !exact(&name) => linear_record(code, shape, rotations, signs, seed),
            _ => plain(seed, dtype, shape),
        };
        records.push((name, layer, record));
    };
    let (hidden, wide) = (cfg.hidden, cfg.kda_width());
    let core = ["fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8", "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75"];
    let mut next = 0;
    let mut code = || { next += 1; core[next % core.len()] };
    for layer in 0..cfg.layers {
        let l = layer as i64;
        let at = |name: &str| format!("model.layers.{layer}.{name}");
        let signs = |of: &str| format!("L{layer}.in.{of}");
        for norm in ["input_layernorm", "post_attention_layernorm"] { put(at(&format!("{norm}.weight")), l, None, "BF16", &[hidden]); }
        if cfg.attention[layer] == Kda {
            // Layer 0 can stack Q+K like the stock package. Layer 1 exercises the mixed-code fallback.
            let q = code();
            let k = if layer == 0 { q } else { code() };
            for (name, book) in [("q_proj", q), ("k_proj", k), ("v_proj", code())] {
                put(at(&format!("attention.{name}.weight")), l, Some((book, [wide, hidden], [128; 2], &signs("attn"))), "BF16", &[wide, hidden]);
            }
            put(at("attention.o_proj.weight"), l, Some((code(), [hidden, wide], [128; 2], &signs("o"))), "BF16", &[hidden, wide]);
            for name in ["f_proj", "g_proj"] { put(at(&format!("attention.{name}.weight")), l, None, "BF16", &[wide, hidden]); }
            put(at("attention.b_proj.weight"), l, None, "BF16", &[cfg.heads, hidden]);
            for name in ["q", "k", "v"] { put(at(&format!("attention.{name}_conv1d.weight")), l, None, "BF16", &[wide, 1, 4]); }
            put(at("attention.A_log"), l, None, "F32", &[cfg.heads]);
            put(at("attention.dt_bias"), l, None, "F32", &[wide]);
            put(at("attention.o_norm.weight"), l, None, "BF16", &[cfg.kda_head_dim]);
        } else {
            let (q, kv, query) = (cfg.q_lora_rank, cfg.kv_lora_rank, cfg.heads * (cfg.qk_nope_dim + cfg.qk_rope_dim));
            put(at("attention.q_a_proj.weight"), l, Some(("plain8", [q, hidden], [128; 2], &signs("attn"))), "BF16", &[q, hidden]);
            let latent = kv + cfg.qk_rope_dim;
            put(at("attention.kv_a_proj_with_mqa.weight"), l, Some(("plain8", [latent, hidden], [128, 64], &signs("attn"))), "BF16", &[latent, hidden]);
            put(at("attention.q_b_proj.weight"), l, Some((code(), [query, q], [128; 2], &signs("q_b"))), "BF16", &[query, q]);
            put(at("attention.dense.weight"), l, Some((code(), [hidden, wide], [128; 2], &signs("o"))), "BF16", &[hidden, wide]);
            put(at("attention.g_proj.weight"), l, None, "BF16", &[cfg.heads, hidden]);
            put(at("attention.q_a_layernorm.weight"), l, None, "BF16", &[q]);
            put(at("attention.kv_a_layernorm.weight"), l, None, "BF16", &[kv]);
            put(at("attention.w_kc"), l, None, "BF16", &[cfg.heads, cfg.qk_nope_dim, kv]);
            put(at("attention.w_vc"), l, None, "BF16", &[cfg.heads, kv, cfg.v_head_dim]);
            for (name, shape) in [("wq_b.weight", vec![cfg.index_heads * cfg.index_head_dim, q]), ("wk.weight", vec![cfg.index_head_dim, hidden]),
                ("wk_gate.weight", vec![cfg.index_head_dim, hidden]), ("wk_gate_ape", vec![cfg.index_ratio, cfg.index_head_dim]),
                ("weights_proj.weight", vec![cfg.index_heads, hidden]), ("k_norm.weight", vec![cfg.index_head_dim]), ("k_norm.bias", vec![cfg.index_head_dim])] {
                put(at(&format!("attention.indexer.{name}")), l, None, "BF16", &shape);
            }
        }
        let (mlp, inter) = if cfg.is_moe(layer) { ("mlp.shared_experts", cfg.shared_intermediate) } else { ("mlp", cfg.dense_intermediate) };
        for name in ["gate_proj", "up_proj"] {
            put(at(&format!("{mlp}.{name}.weight")), l, Some((code(), [inter, hidden], [128; 2], &signs("mlp"))), "BF16", &[inter, hidden]);
        }
        put(at(&format!("{mlp}.down_proj.weight")), l, Some((code(), [hidden, inter], [128; 2], &signs("down"))), "BF16", &[hidden, inter]);
        if cfg.is_moe(layer) {
            put(at("mlp.gate.weight"), l, None, "BF16", &[cfg.experts, hidden]);
            put(at("mlp.gate.expert_bias"), l, None, "F32", &[cfg.experts]);
            for expert in 0..cfg.experts {
                // A layer holds at most four codes; the three layers together hold all of them. The two matrices of an
                // expert may differ, and `gate_up` takes the signs of the shared expert.
                let code = |at: usize| codes[(at % 4 + 4 * layer) % codes.len()];
                let inter = cfg.moe_intermediate;
                put(at(&format!("mlp.experts.{expert}.gate_up")), l, Some((code(expert), [2 * inter, hidden], [128; 2], &signs("mlp"))), "BF16", &[]);
                put(at(&format!("mlp.experts.{expert}.down")), l, Some((code(expert + 1), [hidden, inter], [128; 2], &signs(&format!("e{expert}")))), "BF16", &[]);
            }
        }
    }
    put("model.norm.weight".into(), -1, None, "BF16", &[hidden]);
    put(HEAD.into(), -1, Some(("plain8", [cfg.vocab, hidden], head, "HEAD.in")), "BF16", &[cfg.vocab, hidden]);
    if exact(EMBEDDING) { put(EMBEDDING.into(), -1, None, "BF16", &[cfg.vocab, hidden]); }
    // The signs the matrices ask for.
    let mut inputs = BTreeMap::new();
    for (_, layer, (record, _)) in &records {
        if let Some(name) = record["sign_in"].as_str() { inputs.insert(name.to_owned(), (*layer, record["shape"][1].as_u64().unwrap() as usize)); }
    }
    records.extend(inputs.into_iter().enumerate().map(|(n, (name, (layer, width)))| (name, layer, signs_record(width, 128, 9000 + n as u32))));
    if !exact(EMBEDDING) {
        let scales = (0..cfg.vocab as u16).map(|row| 0x2c00 + row * 4).collect::<Vec<_>>();
        records.push((EMBEDDING.into(), -1, int8row_record([cfg.vocab, hidden], &scales, patterned_bytes(77, "U8", cfg.vocab * hidden))));
    }
    let expected = records.iter().map(|(name, _, (record, _))| (name.clone(), serde_json::from_value(record["shape"].clone()).unwrap())).collect();
    let mut json = official_config();
    json["text_config"]["num_hidden_layers"] = cfg.layers.into();
    let dir = tempfile::tempdir().unwrap();
    write_package(dir.path(), json, records, |root| root["meta"]["names"]["embedding"] = EMBEDDING.into());
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    Package { _dir: dir, cfg, view, expected, official: None }
}

/// The small model as the vendor stores it: FP8 with block scales, in one shard with real headers. No byte pattern repeats
/// from one tensor to the next. The experts and the vision tower stay empty.
pub(crate) fn official() -> Package { official_of(config()) }

/// As [`official`], for a model of another size.
pub(crate) fn official_of(cfg: Ling33Config) -> Package {
    let dir = tempfile::tempdir().unwrap();
    let mut json = official_config();
    let text = &mut json["text_config"];
    for (name, value) in [("num_hidden_layers", cfg.layers), ("first_k_dense_replace", cfg.first_dense), ("hidden_size", cfg.hidden),
        ("num_experts", cfg.experts), ("moe_intermediate_size", cfg.moe_intermediate)] { text[name] = value.into(); }
    text["expert_swiglu_limit_list"] = json!(cfg.routed_limits);
    text["share_expert_swiglu_limit_list"] = json!(cfg.shared_limits);
    let tensors = official_tensors(&cfg);
    write_snapshot(dir.path(), &json, &tensors, None);
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::small(cfg.clone(), &view).unwrap();
    for (n, (name, dtype, _)) in tensors.iter().enumerate().filter(|(_, (name, ..))| !name.contains(".experts.") && !is_vision_tensor(name)) {
        let part = catalog.part(&view, name).unwrap();
        let bytes = patterned_bytes(n as u64 * 2 + 1, dtype, part.byte_length as usize);
        let file = std::fs::File::options().write(true).open(dir.path().join(&part.shard)).unwrap();
        std::os::unix::fs::FileExt::write_all_at(&file, &bytes, part.byte_offset).unwrap();
    }
    Package { _dir: dir, cfg, view, expected: BTreeMap::new(), official: Some(catalog) }
}

impl Package {
    /// As SparkNest shows a snapshot that it can push.
    pub(crate) fn mark(&self) {
        setxattr(self.view.snapshot(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty()).unwrap();
        let shard = if self.official.is_some() { "model-00001-of-00001.safetensors" } else { "model.safetensors" };
        setxattr(self.view.snapshot().join(shard), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty()).unwrap();
    }

    /// Bytes for the experts of the vendor's checkpoint, no two tensors alike.
    fn fill_experts(&self) {
        let catalog = self.official.as_ref().unwrap();
        for (n, (name, tensor)) in catalog.tensors.iter().enumerate().filter(|(_, (name, _))| name.contains(".experts.")) {
            assert_eq!(tensor.stored, Stored::Fp8);
            for (k, name) in [name.clone(), scale_name(name)].into_iter().enumerate() {
                let (part, dtype) = catalog.header(&name).unwrap();
                let bytes = patterned_bytes((n * 2 + k) as u64 + 1, if dtype == DType::F32 { "F32" } else { "F8_E4M3" }, part.byte_length as usize);
                let file = std::fs::File::options().write(true).open(self.view.snapshot().join(&part.shard)).unwrap();
                std::os::unix::fs::FileExt::write_all_at(&file, &bytes, part.byte_offset).unwrap();
            }
        }
    }

    /// The experts of MoE layers `layers` on one card (`sparks == 0`) or one Spark.
    pub(crate) fn experts(&self, layers: &[usize], rank: usize, [ep, tp]: [usize; 2], spark: bool) -> Vec<RoutedLayerStaging> {
        layers.iter().map(|layer| plan_routed_layer_staging_ep(&self.view, &format!("model.layers.{layer}.mlp"), tp, rank % tp, ep, rank / tp,
            spark, false, ExpertTileOrder::InputMajor).unwrap()).collect()
    }
}

/// `DenseCore::resolve` for the small package, which `Catalog` refuses: KDA by heads over both cards, the sparse MLA whole on
/// one after the other, or as `owners` says.
pub(crate) struct Planned { pub arena: WeightArenaLayout, pub staging: Vec<DenseProjectionStaging>, pub fp8: Vec<Fp8Matrix>, gpu: usize, gpus: usize }

impl Planned {
    pub(crate) fn card<'p>(&'p self, package: &'p Package) -> Card<'p> {
        Card { cfg: &package.cfg, view: &package.view, arena: &self.arena, staging: &self.staging, plain8_rot64: &[], fp8: &self.fp8, official: package.official.as_ref(),
            gpu: self.gpu, gpus: self.gpus }
    }
}

pub(crate) fn plan(package: &Package, gpu: usize, gpus: usize) -> Planned { plan_over(package, gpu, gpus, MlaOwners::ByTurns) }

pub(crate) fn plan_over(package: &Package, gpu: usize, gpus: usize, owners: MlaOwners) -> Planned {
    let cfg = &package.cfg;
    let sparse = cfg.layers_with(SparseMla);
    let owns = |name: &str| match name.strip_prefix("model.layers.").and_then(|rest| rest.split_once('.')) {
        Some((layer, rest)) if rest.starts_with("attention.") =>
            sparse.iter().position(|l| l.to_string() == layer).is_none_or(|n| owners.card(n, gpus) == gpu),
        Some(_) => true,
        None => gpu == 0,
    };
    // What a region holds of a tensor that is stored without a code.
    let exact = |regions: &mut Vec<(String, usize)>, name: &str, bytes: usize| {
        let (stem, last) = name.trim_end_matches(".weight").rsplit_once('.').unwrap_or(("", name));
        let kda = |last: &str| matches!(last, "f_proj" | "b_proj" | "A_log" | "dt_bias" | "q_proj" | "k_proj" | "v_proj" | "o_proj")
            || last == "g_proj" && !sparse.iter().any(|l| stem == format!("model.layers.{l}.attention"));
        let part = if kda(last) || stem.ends_with("mlp") && last != "gate" && last != "expert_bias" || stem.ends_with("shared_experts") { gpus } else { 1 };
        match last {
            "q_conv1d" => regions.push((format!("{stem}.conv_w"), 3 * 2 * bytes / gpus)),
            "wk" => regions.push((format!("{stem}.w_ikw"), bytes + bytes + bytes * cfg.index_heads / cfg.index_head_dim)),
            "w_kc" | "w_vc" => regions.push((format!("{name}_t"), bytes)),
            "k_conv1d" | "v_conv1d" | "wk_gate" | "weights_proj" => {}
            _ => regions.push((name.to_owned(), bytes / part)),
        }
    };
    let (mut regions, mut staging, mut fp8) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(catalog) = &package.official {
        for (name, tensor) in catalog.tensors.iter().filter(|(name, _)| owns(name) && !name.contains(".experts.") && !is_vision_tensor(name)) {
            if tensor.stored != Stored::Fp8 {
                exact(&mut regions, name, catalog.part(&package.view, name).unwrap().byte_length as usize);
                continue;
            }
            let (global, last) = ([tensor.shape[0], tensor.shape[1]], name.trim_end_matches(".weight").rsplit('.').next().unwrap());
            let share = |side: usize| gpu * side / gpus..(gpu + 1) * side / gpus;
            let (rows, columns) = match last {
                "q_a_proj" | "q_b_proj" | "kv_a_proj_with_mqa" | "dense" => (0..global[0], 0..global[1]),
                "o_proj" | "down_proj" => (0..global[0], share(global[1])),
                _ => (share(global[0]), 0..global[1]),
            };
            regions.push((name.clone(), rows.len() * columns.len()));
            regions.push((scale_name(name), rows.len().div_ceil(128) * columns.len().div_ceil(128) * 4));
            fp8.push(Fp8Matrix { name: name.clone(), global, rows, columns });
        }
    } else {
        staging = plan_dense_staging(&package.view, &package.expected, CORE_WIDTHS, gpu, gpus, |stem| Card::split(gpus, stem)).unwrap().into_iter()
            .filter(|matrix| owns(&matrix.stem)).collect::<Vec<_>>();
        regions.extend(staging.iter().flat_map(DenseProjectionStaging::arena_regions));
        for (name, record) in &manifest(&package.view).unwrap().records {
            if !owns(name) || name.contains(".experts.") || record.kind == Kind::Signs || matches!(record.kind, Kind::Linear { .. }) { continue; }
            if name.ends_with("_scale_inv") { continue; }
            if matches!(record.kind, Kind::BlockFloat { .. }) {
                let [n, k] = [record.shape[0], record.shape[1]];
                let rows = gpu * n / gpus..(gpu + 1) * n / gpus;
                regions.push((name.clone(), rows.len() * k));
                regions.push((scale_name(name), rows.len().div_ceil(128) * k.div_ceil(128) * 4));
                fp8.push(Fp8Matrix { name: name.clone(), global: [n, k], rows, columns: 0..k });
                continue;
            }
            if decoded(record) { regions.push((name.clone(), 2 * record.shape.iter().product::<usize>())); continue; }
            exact(&mut regions, name, record.parts["data"].byte_length as usize);
        }
    }
    // Last, as `DenseCard` has it: the arena ends where these few bytes do.
    regions.push((INV_FREQ.to_owned(), cfg.qk_rope_dim / 2 * 4));
    Planned { arena: WeightArenaLayout::new(format!("ling33/dense/{gpu}"), regions).unwrap(), staging, fp8, gpu, gpus }
}

pub(crate) fn mounted(card: &Card) -> Result<HostArenaSink> {
    let mut sink = HostArenaSink::new(card.arena.clone());
    stage(card, mount_host_bytes(card)?, &mut sink)?;
    sink.verify_complete()?;
    Ok(sink)
}

/// The stored bytes of a tensor, read past the loader.
fn raw(package: &Package, name: &str) -> Vec<u8> {
    let part = match &package.official {
        Some(catalog) => catalog.part(&package.view, name).unwrap(),
        None => PhysicalPart::from_record(&manifest(&package.view).unwrap().records[name], "data").unwrap(),
    };
    let mut out = vec![0; part.byte_length as usize];
    let file = std::fs::File::open(package.view.snapshot().join(&part.shard)).unwrap();
    std::os::unix::fs::FileExt::read_exact_at(&file, &mut out, part.byte_offset).unwrap();
    out
}

#[test]
fn the_mount_fills_every_region_with_its_tensors() {
    check_exact_regions(&package(BPW4, |_| false));
    check_exact_regions(&package_with_gates(config(), BPW4, |_| false, [128, 1], mixed_gates));
}

/// What the vendor's checkpoint has in 16 and 32 bits goes to the same regions as that of a package.
#[test]
fn the_mount_fills_every_region_of_the_official_checkpoint() { check_exact_regions(&official()); }

fn check_exact_regions(package: &Package) {
    let cfg = &package.cfg;
    for gpus in [1, 2] {
        for gpu in 0..gpus {
            let planned = plan(package, gpu, gpus);
            let sink = mounted(&planned.card(package)).unwrap();
            let read = |name: &str| sink.view_bytes(name).unwrap().to_vec();
            let share = |bytes: &[u8]| { let part = bytes.len() / gpus; bytes[gpu * part..(gpu + 1) * part].to_vec() };
            for layer in [0, 1] {
                let at = |name: &str| format!("model.layers.{layer}.attention.{name}");
                // In FP8 these two are among the matrices, with their scales.
                let gates = ["f_proj.weight", "g_proj.weight"].into_iter().filter(|name| !planned.fp8.iter().any(|matrix| matrix.name == at(name)));
                for name in gates.chain(["b_proj.weight", "A_log", "dt_bias"]) {
                    assert_eq!(read(&at(name)), share(&raw(package, &at(name))), "{name}");
                }
                assert_eq!(read(&at("o_norm.weight")), raw(package, &at("o_norm.weight")));
                let conv = ["q", "k", "v"].iter().flat_map(|which| share(&raw(package, &at(&format!("{which}_conv1d.weight")))))
                    .collect::<Vec<_>>().chunks(2).flat_map(|v| [0, 0, v[0], v[1]]).collect::<Vec<_>>();
                assert_eq!(read(&at("conv_w")), conv);
            }
            for (n, layer) in [2, 3].into_iter().enumerate() {
                let at = |name: &str| format!("model.layers.{layer}.attention.{name}");
                if n % gpus != gpu { assert!(planned.arena.view(&at("w_kc_t")).is_none()); continue; }
                assert_eq!(read(&at("indexer.w_ikw")), ["wk", "weights_proj", "wk_gate"].iter()
                    .flat_map(|name| raw(package, &at(&format!("indexer.{name}.weight")))).collect::<Vec<_>>());
                for (name, [rows, columns]) in [("w_kc", [cfg.qk_nope_dim, cfg.kv_lora_rank]), ("w_vc", [cfg.kv_lora_rank, cfg.v_head_dim])] {
                    let (stored, found) = (raw(package, &at(name)), read(&at(&format!("{name}_t"))));
                    for head in 0..cfg.heads { for row in 0..rows { for column in 0..columns {
                        let (from, to) = (((head * rows + row) * columns + column) * 2, ((head * columns + column) * rows + row) * 2);
                        assert_eq!(stored[from..from + 2], found[to..to + 2], "{name} {head} {row} {column}");
                    } } }
                }
                if package.official.is_some() { continue; }
                let kv = at("kv_a_proj_with_mqa.weight");
                let rows = Bf16Rows::open(package.view.snapshot(), manifest(&package.view).unwrap(), &kv).unwrap();
                let mut decoded = vec![0; rows.shape()[0] * cfg.hidden * 2];
                rows.read_into(0..rows.shape()[0], &mut decoded).unwrap();
                assert_eq!(read(&kv), decoded);
            }
        }
    }
}

/// Every FP8 matrix and its scales, value by value: the rows of this card, or its columns of every row.
#[test]
fn the_mount_gives_each_card_its_part_of_an_fp8_matrix() {
    let package = official();
    let catalog = package.official.as_ref().unwrap();
    for gpus in [1, 2] {
        for gpu in 0..gpus {
            let planned = plan(&package, gpu, gpus);
            let sink = mounted(&planned.card(&package)).unwrap();
            let owned = catalog.tensors.iter().filter(|(name, tensor)| tensor.stored == Stored::Fp8 && !name.contains(".experts.")
                && planned.arena.view(name).is_some()).count();
            // Every layer has three in its FFN and KDA six more. Of the four of a sparse MLA one card has all.
            let expected = 4 * 3 + 2 * 6 + 2 * 4 / gpus;
            assert_eq!((planned.fp8.len(), owned), (expected, expected));
            let mut parts = BTreeSet::new();
            for matrix in &planned.fp8 {
                let (stored, found) = (raw(&package, &matrix.name), sink.view_bytes(&matrix.name).unwrap());
                let wanted = matrix.rows.clone().flat_map(|row| stored[row * matrix.global[1]..][matrix.columns.clone()].to_vec()).collect::<Vec<_>>();
                assert!(found == wanted, "{} on card {gpu} of {gpus}", matrix.name);
                let (stored, found) = (raw(&package, &scale_name(&matrix.name)), sink.view_bytes(&scale_name(&matrix.name)).unwrap());
                let (width, columns) = (matrix.global[1].div_ceil(128), matrix.columns.start / 128..matrix.columns.end.div_ceil(128));
                let wanted = (matrix.rows.start / 128..matrix.rows.end.div_ceil(128))
                    .flat_map(|row| stored[(row * width + columns.start) * 4..(row * width + columns.end) * 4].to_vec()).collect::<Vec<_>>();
                assert!(found == wanted, "the scales of {} on card {gpu} of {gpus}", matrix.name);
                parts.insert((matrix.rows.len() == matrix.global[0], matrix.columns.len() == matrix.global[1], matrix.output() == ProjectionOutput::F32));
            }
            let split = BTreeSet::from([(true, true, false), (false, true, false), (true, false, true)]);
            assert_eq!(parts, if gpus == 1 { BTreeSet::from([(true, true, false)]) } else { split });
        }
    }
}

/// The FP8 gates of a package go to the card as they are stored, rows and scales, and nothing else changes for them: every
/// other region has the bytes that the same package gives with BF16 gates.
#[test]
fn a_package_gives_each_card_its_rows_of_an_fp8_gate() {
    let [plain, gated] = [package(BPW2, |_| false), package_with_gates(config(), BPW2, |_| false, [128, 1], mixed_gates)];
    for (gpu, gpus) in [(0, 1), (0, 2), (1, 2)] {
        let [before, planned] = [&plain, &gated].map(|package| plan(package, gpu, gpus));
        assert!(before.fp8.is_empty());
        let names = planned.fp8.iter().map(|matrix| matrix.name.as_str()).collect::<Vec<_>>();
        assert_eq!(names, ["0.attention.f", "0.attention.g", "1.attention.g"].map(|name| format!("model.layers.{name}_proj.weight")));
        let [old, new] = [mounted(&before.card(&plain)).unwrap(), mounted(&planned.card(&gated)).unwrap()];
        for matrix in &planned.fp8 {
            assert_eq!(matrix.output(), ProjectionOutput::Bf16);
            let scales = scale_name(&matrix.name);
            for (name, row) in [(&matrix.name, matrix.global[1]), (&scales, matrix.global[1].div_ceil(128) * 4)] {
                let stored = raw(&gated, name);
                let part = stored.len() / gpus;
                assert!(part % row == 0 && new.view_bytes(name).unwrap() == &stored[gpu * part..(gpu + 1) * part], "{name} on card {gpu} of {gpus}");
            }
            // One byte a value and a scale for 128 x 128 of them, in place of two bytes a value.
            let [was, is] = [before.arena.view(&matrix.name), planned.arena.view(&matrix.name)].map(|view| view.unwrap().bytes());
            assert_eq!((was, planned.arena.view(&scales).unwrap().bytes()), (2 * is, is / (128 * 128) * 4));
        }
        for name in before.arena.views().keys().filter(|name| !names.contains(&name.as_str())) {
            assert!(old.view_bytes(name).unwrap() == new.view_bytes(name).unwrap(), "{name} on card {gpu} of {gpus}");
        }
    }
    // More rows than the package has.
    let mut planned = plan(&gated, 0, 1);
    planned.fp8[0].global[0] *= 2;
    planned.fp8[0].rows = 0..planned.fp8[0].global[0];
    assert!(fills(&planned.card(&gated)).unwrap_err().to_string().contains("are not in the checkpoint's"));
}

/// The ring cuts a matrix wherever a chunk ends, also inside a row.
#[test]
fn columns_do_not_depend_on_where_a_chunk_ends() {
    let stored = (0..=255u8).cycle().take(7 * 24).collect::<Vec<_>>();
    for (from, to) in [(0, 12), (12, 24), (5, 6), (0, 24)] {
        let columns = Convert::Columns { stride: 24, from, to };
        let wanted = stored.chunks(24).flat_map(|row| row[from..to].to_vec()).collect::<Vec<_>>();
        for chunk in [1, 5, 12, 23, 24, 25, 100, stored.len()] {
            let mut found = Vec::new();
            for (n, input) in stored.chunks(chunk).enumerate() {
                let at = n * chunk;
                assert_eq!(columns.converted(at), found.len());
                let mut out = vec![0; columns.converted(at + input.len()) - found.len()];
                columns.apply(at, input, &mut out);
                found.extend(out);
            }
            assert_eq!(found, wanted, "columns {from}..{to} in chunks of {chunk}");
        }
    }
}

/// Every weight the launches name is on the card that needs it.
#[test]
fn the_launch_list_finds_every_weight() {
    let package = package(BPW4, |_| false);
    let cfg = &package.cfg;
    let (whole, first) = (plan(&package, 0, 1), plan(&package, 0, 2));
    let mut read = BTreeSet::from([EMBEDDING.to_owned()]);
    let mut add = |name: String| {
        for planned in [&whole, &first] {
            let stem = name.trim_end_matches(".weight");
            let encoded = planned.staging.iter().any(|matrix| matrix.stem == stem);
            assert!(encoded || planned.arena.view(&name).is_some() || name.starts_with("model.layers.3.attention"), "no {name}");
        }
        match whole.staging.iter().find(|matrix| matrix.stem == name.trim_end_matches(".weight")) {
            Some(matrix) => read.extend(matrix.arena_regions().into_iter().map(|(name, _)| name)),
            None => { read.insert(name); }
        }
    };
    for weight in [Weight::FinalNorm, Weight::InvFreq] { add(region(cfg, weight)); }
    add(HEAD.into());
    for layer in 0..cfg.layers {
        add(region(cfg, Weight::InputNorm(layer)));
        add(region(cfg, Weight::PostNorm(layer)));
        if cfg.is_moe(layer) { add(region(cfg, Weight::Router(layer))); add(region(cfg, Weight::RouterBias(layer))); }
        let (weights, matrices) = match cfg.attention[layer] {
            Kda => (vec![Weight::ConvW(layer), Weight::ALog(layer), Weight::DtBias(layer), Weight::ONorm(layer)],
                vec![Matrix::Q, Matrix::K, Matrix::V, Matrix::Decay, Matrix::OutGate, Matrix::Beta]),
            SparseMla => (vec![Weight::QNorm(layer), Weight::KvNorm(layer), Weight::KeyUp(layer), Weight::ValueUp(layer), Weight::IndexQ(layer),
                Weight::IndexKw(layer), Weight::IndexNorm(layer), Weight::IndexNormBias(layer), Weight::IndexApe(layer)],
                vec![Matrix::QA, Matrix::KvA, Matrix::QB, Matrix::HeadGate]),
        };
        weights.into_iter().for_each(|weight| add(region(cfg, weight)));
        matrices.into_iter().chain([Matrix::O, Matrix::Gate, Matrix::Up, Matrix::Down]).for_each(|which| add(matrix(cfg, layer, which)));
    }
    assert_eq!(read, whole.arena.views().keys().cloned().collect(), "a region that no launch reads");
}

#[test]
fn matrices_kept_in_16_bits_load_as_stored() {
    let kept = |name: &str| [EMBEDDING, HEAD].contains(&name) || name.ends_with("kv_a_proj_with_mqa.weight") || name.ends_with("q_proj.weight")
        || name.ends_with("attention.dense.weight");
    let package = package(BPW4, kept);
    for gpus in [1, 2] {
        let planned = plan(&package, 0, gpus);
        let sink = mounted(&planned.card(&package)).unwrap();
        for name in [EMBEDDING, HEAD, "model.layers.2.attention.kv_a_proj_with_mqa.weight", "model.layers.2.attention.dense.weight"] {
            assert_eq!(sink.view_bytes(name).unwrap(), raw(&package, name), "{name}");
        }
        let q = "model.layers.0.attention.q_proj.weight";
        assert_eq!(sink.view_bytes(q).unwrap(), &raw(&package, q)[..package.cfg.kda_width() * package.cfg.hidden * 2 / gpus]);
    }
}

#[test]
fn a_16_bit_matrix_is_not_split_by_its_inputs() {
    let package = self::package(BPW4, |name| name.ends_with("0.attention.o_proj.weight"));
    mounted(&plan(&package, 0, 1).card(&package)).unwrap();
    let error = fills(&plan(&package, 1, 2).card(&package)).unwrap_err().to_string();
    assert!(error.contains("model.layers.0.attention.o_proj.weight: only an encoded matrix can be split by its inputs"), "{error}");
}

#[test]
fn a_mounted_load_needs_all_of_its_host_memory() {
    let (package, official) = (package(BPW2, |_| false), official());
    for (gpu, gpus) in [(0, 1), (0, 2), (1, 2)] {
        // Without encoded or decoded matrices only the ring and the converted tensors count.
        let planned = plan(&official, gpu, gpus);
        let card = planned.card(&official);
        let (needed, wanted) = (mount_host_bytes(&card).unwrap(), fills(&card).unwrap());
        let mut sink = HostArenaSink::new(card.arena.clone());
        let ring = Fitq2Stager::new(card.view.snapshot()).exact_tensors(&stored(&wanted), &mut Regions::new(&wanted, &mut sink)).unwrap().peak_transient_bytes as u64;
        assert!(ring + scratch_bytes(&wanted) as u64 <= needed);
        assert!(stage(&card, needed - 1, &mut HostArenaSink::new(card.arena.clone())).is_err());

        let planned = plan(&package, gpu, gpus);
        let card = planned.card(&package);
        let needed = mount_host_bytes(&card).unwrap();
        let fills = fills(&card).unwrap();
        let rows = fills.iter().filter(|(_, fill)| **fill == Fill::Rows)
            .map(|(name, _)| { let r = &manifest(card.view).unwrap().records[name]; Bf16Rows::host_bytes(&r.kind, [r.shape[0], r.shape[1]]).unwrap() as u64 }).max().unwrap();
        // What the ring reports while it runs, and the buffer for the converted tensors beside it.
        let mut sink = HostArenaSink::new(card.arena.clone());
        let scratch = scratch_bytes(&fills) as u64;
        let mut ring = Fitq2Stager::new(card.view.snapshot());
        let exact = ring.exact_tensors(&stored(&fills), &mut Regions::new(&fills, &mut sink)).unwrap().peak_transient_bytes as u64 + scratch;
        let dense = ring.dense_projections(card.staging, &mut sink).unwrap().peak_transient_bytes as u64;
        assert!(scratch > 0 && exact.max(dense).max(rows) <= needed, "{exact} {dense} {rows} {needed}");
        let error = stage(&card, needed - 1, &mut HostArenaSink::new(card.arena.clone())).unwrap_err().to_string();
        assert!(error.contains(&format!("takes {needed} bytes of host memory, {} are admitted", needed - 1)), "{error}");
    }
}

/// Bit for bit what `_compute_bailing_default_rope_parameters` of the official checkpoint gives in PyTorch 2.12 on the CPU.
#[test]
fn the_frequencies_are_the_official_ones() {
    let official: [u32; 32] = [0x3f800000, 0x3f17628e, 0x3eb30ad2, 0x3e53c09f, 0x3dfa7046, 0x3d9418a3, 0x3d2f2717, 0x3ccf26f9, 0x3c74ff79,
        0x3c10e102, 0x3bab58fd, 0x3b4aa6e9, 0x3aefacf0, 0x3a8dbb46, 0x3a27a00d, 0x39c63fe0, 0x396a77ff, 0x390aa70b, 0x38a3fbd1, 0x3841f152,
        0x37e56002, 0x3787a3ef, 0x37206bd4, 0x36bdbab9, 0x3660645b, 0x3604b194, 0x359cefa8, 0x35399b8e, 0x34db846a, 0x3481cf9d, 0x341986dd, 0x33b5934f];
    let found = inv_freq(&config()).chunks(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
    assert_eq!(found, official);
}

/// The names of the launch list lead to the bytes of the arena, whichever way they came.
fn check_bound(card: &Card, weights: &Weights, library: &cuteafd_ffi::NativeLibrary) -> Result<()> {
    let oracle = mounted(card)?;
    let check = |buffer: Buffer, name: &str| -> Result<()> {
        let mut data = vec![0; buffer.bytes];
        library.copy_d2h_quiescent(&mut data, buffer)?;
        ensure!(data == oracle.view_bytes(name)?, "{name} is bound to other bytes");
        Ok(())
    };
    check(weights.weight(Weight::InvFreq)?, INV_FREQ)?;
    check(weights.weight(Weight::ConvW(1))?, "model.layers.1.attention.conv_w")?;
    let kv = matrix(card.cfg, 2 + card.gpu, Matrix::KvA);
    if card.official.is_some() {
        for (layer, which) in [(2 + card.gpu, Matrix::KvA), (0, Matrix::Q), (1, Matrix::Decay), (1, Matrix::O), (0, Matrix::Down)] {
            let (name, Loaded::Fp8(found)) = (matrix(card.cfg, layer, which), weights.matrix(layer, which)?) else { bail!("{which:?} is not in FP8") };
            check(found.weight, &name)?;
            check(found.scales, &scale_name(&name))?;
            let part = card.gpus == 2 && matches!(which, Matrix::O | Matrix::Down);
            ensure!((found.output == ProjectionOutput::F32) == part, "{name}: {:?}", found.output);
        }
        ensure!(matches!(weights.matrix(0, Matrix::Beta)?, Loaded::Bf16(_)), "b_proj has no scales");
    } else {
        let Loaded::Bf16(buffer) = weights.matrix(2 + card.gpu, Matrix::KvA)? else { bail!("kv_a is still encoded") };
        check(buffer, &kv)?;
        let Loaded::Encoded(q) = weights.matrix(0, Matrix::Q)? else { bail!("q_proj has no encoded form") };
        check(q.payload.buffer, "model.layers.0.attention.q_proj.trellis")?;
        for (layer, which) in [(0, Matrix::Decay), (0, Matrix::OutGate), (1, Matrix::Decay), (1, Matrix::OutGate)] {
            let name = matrix(card.cfg, layer, which);
            match weights.matrix(layer, which)? {
                Loaded::Fp8(found) if card.fp8.iter().any(|matrix| matrix.name == name) => {
                    check(found.weight, &name)?;
                    check(found.scales, &scale_name(&name))?;
                }
                Loaded::Bf16(found) if card.fp8.iter().all(|matrix| matrix.name != name) => check(found, &name)?,
                _ => bail!("{name} is bound in another form than its package has"),
            }
        }
        ensure!(!weights.has_fp8_halves(), "no matrix in FP8 is split by its inputs");
    }
    ensure!(weights.embedding().is_ok() == (card.gpu == 0) && weights.head().is_ok() == (card.gpu == 0), "head or embedding on the wrong card");
    ensure!(weights.encoded().count() == card.staging.len(), "encoded matrices");
    ensure!(weights.backing()?.buffer.bytes >= card.arena.bytes(), "backing");
    Ok(())
}

#[test]
fn mounted_weights_are_bound_by_the_names_of_the_launches() -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    for (package, gpus) in [(package(BPW4, |_| false), [1, 2]), (package_with_gates(config(), BPW4, |_| false, [128, 1], mixed_gates), [1, 2]), (official(), [1, 2])].into_iter().flat_map(|(package, gpus)| {
        let package = std::rc::Rc::new(package);
        gpus.map(|gpus| (package.clone(), gpus))
    }) {
        for gpu in 0..gpus {
            fixture.configure_memory(&library, gpu as i32, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let planned = plan(&package, gpu, gpus);
            let card = planned.card(&package);
            let device = Device { library: &library, id: gpu as i32 };
            let arena = DeviceWeightArena::new(device, planned.arena.clone(), TEST_ARENA)?;
            check_bound(&card, &Weights::load(device, &card, &arena, mount_host_bytes(&card)?)?, &library)?;
        }
    }
    Ok(())
}

/// Two or four Sparks: the group of the cards, with a layer of experts on each.
fn check_group<const N: usize>(package: &Package) -> Result<()> {
    let planned: [Planned; N] = std::array::from_fn(|gpu| plan(package, gpu, N));
    let group = Group::new(std::array::from_fn(|gpu| planned[gpu].card(package)), package.expected.clone());
    let budgets = group.demand()?.map(|demand| demand.staging.bytes().unwrap());
    let experts: [RoutedLayerStaging; N] = std::array::from_fn(|gpu| package.experts(&[N], gpu, [1, N], false).remove(0));
    let land = |budgets| {
        let selection = |view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]| group.selection(view, rank, staging);
        check_group_landing(&package.view, group.layouts(), group.contract(&selection), budgets, &experts, |rank| mounted(&group.cards[rank]))
    };
    land(budgets)?;
    for rank in 0..N {
        let mut short = budgets;
        short[rank] -= 1;
        let error = land(short).unwrap_err();
        ensure!(format!("{error:#}").contains("host admission exceeded"), "{error:#}");
    }
    Ok(())
}

#[test]
fn pushed_cards_match_mounted_ones() -> Result<()> {
    for codes in [BPW4, BPW2] {
        let package = package(codes, |_| false);
        package.mark();
        check_group::<1>(&package)?;
        check_group::<2>(&package)?;
    }
    // With matrices that FITQ kept in 16 bits.
    let package = package(BPW4, |name| name == EMBEDDING || name.ends_with("kv_a_proj_with_mqa.weight") || name.ends_with("gate_proj.weight") && !name.contains(".experts."));
    package.mark();
    check_group::<1>(&package)?;
    check_group::<2>(&package)?;
    // With `f_proj` and `g_proj` in FP8.
    let package = package_with_gates(config(), BPW4, |_| false, [128, 1], mixed_gates);
    package.mark();
    check_group::<1>(&package)?;
    check_group::<2>(&package)
}

/// All experts on two cards, through the group that has no Sparks.
#[test]
fn pushed_cards_without_sparks_match_mounted_ones() -> Result<()> {
    for codes in [BPW2, BPW4] {
        let package = package(codes, |_| false);
        package.mark();
        let planned = [0, 1].map(|gpu| plan(&package, gpu, 2));
        let group = Group::new([0, 1].map(|gpu| planned[gpu].card(&package)), package.expected.clone());
        let budgets = group.demand()?.map(|demand| demand.staging.bytes().unwrap());
        let experts = [0, 1].map(|gpu| package.experts(&[1, 2, 3], gpu, [1, 2], false));
        let set = |layers: &Vec<RoutedLayerStaging>, short: usize| {
            let refs = layers.iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&refs, 0)?;
            RtxSet::new(package.view.snapshot(), layers.clone().into(), push.device_bytes(), push.tail_bytes(), push.pinned_bytes() - short)
        };
        assert!(set(&experts[0], 1).is_err());
        let sets = vec![[set(&experts[0], 0)?, set(&experts[1], 0)?]];
        let selection = |view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]| group.selection(view, rank, staging);
        let mut bound = 0;
        check_fitq2_alone(&package.view, group.layouts(), group.contract(&selection), budgets, sets, &experts,
            |rank| mounted(&group.cards[rank]), |rank, arena| {
                bound += 1;
                check_bound(&group.cards[rank], &adopt(&group.cards[rank], arena)?, arena.allocation().device.library)
            })?;
        assert_eq!(bound, 2);
    }
    Ok(())
}

/// Cards whose experts are all on Sparks receive their dense weights alone.
fn check_without_experts<const N: usize>(package: &Package) -> Result<()> {
    let planned: [Planned; N] = std::array::from_fn(|gpu| plan(package, gpu, N));
    let group: Group<N> = Group::new(std::array::from_fn(|gpu| planned[gpu].card(package)), package.expected.clone());
    let demand = group.demand()?;
    for (card, demand) in group.cards.iter().zip(&demand) {
        ensure!(card.arena.bytes() % WeightArenaLayout::ALIGNMENT != 0 && demand.tail > 0,
            "the host part must follow an arena that ends between two alignment steps");
    }
    let budgets = demand.map(|demand| demand.staging.bytes().unwrap());
    let selection = |view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]| group.selection(view, rank, staging);
    check_fitq2_alone(&package.view, group.layouts(), group.contract(&selection), budgets, vec![], &std::array::from_fn(|_| vec![]),
        |rank| mounted(&group.cards[rank]),
        |rank, arena| check_bound(&group.cards[rank], &adopt(&group.cards[rank], arena)?, arena.allocation().device.library))
}

#[test]
fn pushed_cards_without_experts_match_mounted_ones() -> Result<()> {
    let package = package(BPW2, |_| false);
    package.mark();
    check_without_experts::<1>(&package)?;
    check_without_experts::<2>(&package)
}

/// The vendor's checkpoint over the real protocol: every dense region as mounted, and every expert's bytes and scales, whole on
/// one card and halved on two, bound by the shared FP8 owners.
#[test]
fn pushed_official_cards_have_the_bytes_of_the_checkpoint() -> Result<()> {
    check_official_group::<1>(&[1, 2, 3])?;
    check_official_group::<2>(&[1, 2, 3])?;
    check_official_group::<2>(&[])
}

fn check_official_group<const N: usize>(layers: &[usize]) -> Result<()> {
    use crate::families::ling33::{experts::fp8, startup::group::{Fp8Experts, Receivers}, weights_push::Sets};
    use crate::shared::experts::rtx::push::tests::check_fp8_landing;
    use cuteafd_loader_ling33::families::ling33::routed_fp8::{shape, Fp8Bank};
    use cuteafd_loader_placement::{fp8_catalog_with_checkpoint, plan::checkpoint::Checkpoint};
    let geometry = cuteafd_loader_ling33::families::ling33::routed::GEOMETRY;
    if let Err(set) = cuteafd_core::set_expert_geometry(geometry) { ensure!(set == geometry, "geometry {set:?}"); }
    let package = official();
    package.fill_experts();
    package.mark();
    let build = tempfile::tempdir()?;
    let _modules = fp8::tests::install(build.path(), &package.cfg, N)?;
    let bank = Fp8Bank::open(&package.view, package.official.as_ref().context("official")?, &build.path().join("PROGRAMS.json"), N, 0, 2752)?;
    let planned: [Planned; N] = std::array::from_fn(|gpu| plan(&package, gpu, N));
    let group = Group::new(std::array::from_fn(|gpu| planned[gpu].card(&package)), BTreeMap::new());

    let admitted: [usize; N] = std::array::from_fn(|gpu| {
        let regions = layers.iter().map(|&layer| bank.regions(layer, N, gpu).unwrap()).collect::<Vec<_>>();
        if layers.is_empty() { 0 } else { Fp8Bank::arena(gpu as i32, &regions).unwrap().bytes() }
    });
    let experts = |admitted: [usize; N]| Fp8Experts { bank: &bank, cards: layers.to_vec(), admitted, sparks: Vec::new() };
    if !layers.is_empty() { assert!(Receivers::plan_fp8(&group, &experts(admitted.map(|bytes| bytes - 1))).is_err()); }
    let receivers = Receivers::plan_fp8(&group, &experts(admitted))?;
    let tables = |rank: usize| receivers.expert_charges.iter().any(|owner| owner.id == format!("ling33.push.{rank}.routed_tables"));
    assert!((0..N).all(|rank| tables(rank) != layers.is_empty()));
    let Sets::Fp8(sets) = receivers.sets else { bail!("FP8 experts were planned as something else") };
    let budgets = group.demand()?.map(|demand| demand.staging.bytes().unwrap());
    assert_eq!(receivers.dense, budgets);

    let catalog = fp8_catalog_with_checkpoint(package.view.snapshot(), shape(&package.cfg), Some(&Checkpoint::open_view(&package.view)?))?;
    let selection = |view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]| group.selection(view, rank, staging);
    check_fp8_landing(&package.view, &catalog, group.layouts(), group.contract(&selection), budgets, sets, |rank| mounted(&group.cards[rank]), |devices, delivered| {
        let mut arrived = Vec::new();
        for (rank, owners) in delivered.into_iter().enumerate() {
            let library = devices[rank].library;
            check_bound(&group.cards[rank], &adopt(&group.cards[rank], &owners.core)?, library)?;
            ensure!(owners.experts.iter().map(|layer| layer.layer).eq(layers.iter().copied()), "card {rank} has other layers");
            for layer in &owners.experts { check_expert_layer(&package, layer, [rank, N], library)?; }
            arrived.push(owners.experts);
        }
        let ids = devices.iter().map(|device| device.id).collect::<Vec<_>>();
        let checked = fp8::check(&package.cfg, &bank, layers, &ids, &[1 << 30; N])?;
        let owners = fp8::adopt(devices, &bank, checked, arrived)?;
        ensure!(owners.len() == if layers.is_empty() { 0 } else { N } && owners.iter().all(|owner| owner.layers() == layers), "bound to other layers");
        // A start compares what it holds with the plan, by name and size.
        for (rank, owner) in owners.iter().enumerate() {
            let held = crate::families::ling33::owners::experts(&ids[rank..=rank], layers.len(), |inventory| owner.allocation_receipts(inventory, "rank.0"))?;
            let regions = layers.iter().map(|&layer| bank.regions(layer, N, rank)).collect::<Result<Vec<_>>>()?;
            let arena = Fp8Bank::arena(rank as i32, &regions)?;
            ensure!(held.iter().any(|owner| owner.id == arena.id() && owner.bytes == arena.bytes() as u64), "card {rank} of {N} holds {held:?}");
        }
        Ok(())
    })
}

/// A card's part of every expert: rows of gate and up, columns of down, and the same of their scales.
fn check_expert_layer(package: &Package, layer: &crate::shared::experts::fp8::Fp8Layer, [rank, cards]: [usize; 2], library: &cuteafd_ffi::NativeLibrary) -> Result<()> {
    let (hidden, width) = (package.cfg.hidden, package.cfg.moe_intermediate);
    let planes = layer.planes().map(|plane| {
        let plane = plane.context("an empty plane")?;
        let mut data = vec![0; plane.bytes];
        library.copy_d2h_quiescent(&mut data, plane)?;
        Ok(data)
    }).collect::<Result<Vec<_>>>()?;
    let mut wanted = Vec::new();
    for (projection, [rows, columns]) in [("gate", [width, hidden]), ("up", [width, hidden]), ("down", [hidden, width])] {
        for (scales, block, value) in [(false, 1, 1), (true, 128, 4)] {
            let mut plane = Vec::new();
            for expert in 0..package.cfg.experts {
                let name = format!("model.layers.{}.mlp.experts.{expert}.{projection}_proj.weight", layer.layer);
                let stored = raw(package, &if scales { scale_name(&name) } else { name });
                let (rows, stride) = (rows / block, columns / block * value);
                if projection == "down" {
                    let part = stride / cards;
                    for row in stored.chunks_exact(stride) { plane.extend_from_slice(&row[rank * part..(rank + 1) * part]); }
                } else {
                    let part = rows / cards * stride;
                    plane.extend_from_slice(&stored[rank * part..(rank + 1) * part]);
                }
            }
            wanted.push((format!("{projection}, scales {scales}"), plane));
        }
    }
    ensure!(planes.len() == wanted.len(), "{} planes", planes.len());
    for (name, plane) in wanted {
        ensure!(plane.iter().any(|&byte| byte != 0) && planes.contains(&plane), "layer {} on card {rank} of {cards}: {name}", layer.layer);
    }
    Ok(())
}

/// Every rank of two Sparks (EP1 x TP2) and four (EP2 x TP2).
#[test]
fn pushed_sparks_match_mounted_ones() -> Result<()> {
    for codes in [BPW4, BPW2] {
        let package = package(codes, |_| false);
        package.mark();
        for sparks in [2, 4] {
            let mut seen = 0;
            for rank in 0..sparks {
                let layers = package.experts(&[1, 2, 3], rank, [sparks / 2, 2], true);
                assert!(layers.iter().all(|layer| layer.spark && layer.world == 2 && layer.rank == rank % 2));
                seen += layers[0].experts;
                check_landing(package.view.snapshot(), &layers).with_context(|| format!("Spark {rank} of {sparks}"))?;
            }
            assert_eq!(seen, 2 * package.cfg.experts);
            let found = package.experts(&[1, 2, 3], 0, [1, 2], true).iter().flat_map(|layer| layer.projections.iter().map(|p| p.marker))
                .collect::<BTreeSet<_>>();
            assert_eq!(found.len(), codes.len(), "every code of the package");
        }
    }
    Ok(())
}

/// A matrix in each code below 2 bits, written by stock FITQ 2.0.1 (`fixtures/fitq2_low_dense/make_cases.py`): what the
/// loader puts on one card and on each of two has the values, row scales and signs that FITQ's own decoder reads.
#[test]
fn matrices_below_two_bits_load_as_fitq_decodes_them() {
    let from = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cuteafd-loader-io/tests/fixtures/fitq2_low_dense");
    let dir = tempfile::tempdir().unwrap();
    for file in ["model.safetensors", "model.safetensors.index.json", "fitq_manifest.json"] {
        std::fs::copy(from.join(file), dir.path().join(file)).unwrap();
    }
    std::fs::write(dir.path().join("config.json"), fitq2_config().to_string()).unwrap();
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let expected = manifest(&view).unwrap().records.iter().map(|(name, record)| (name.clone(), record.shape.clone())).collect();
    let decoded = std::fs::read(from.join("decoded.safetensors")).unwrap();
    let start = 8 + u64::from_le_bytes(decoded[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&decoded[8..start]).unwrap();
    let fitq = |name: &str| {
        let [from, to] = [0, 1].map(|end| start + header[name]["data_offsets"][end].as_u64().unwrap() as usize);
        &decoded[from..to]
    };
    for gpus in [1, 2] {
        let mut codes = BTreeSet::new();
        for gpu in 0..gpus {
            let staging = plan_dense_staging(&view, &expected, CORE_WIDTHS, gpu, gpus, |stem| Card::split(gpus, stem)).unwrap();
            let regions = staging.iter().flat_map(DenseProjectionStaging::arena_regions).collect::<Vec<_>>();
            let mut sink = HostArenaSink::new(WeightArenaLayout::new("low", regions).unwrap());
            Fitq2Stager::new(dir.path()).dense_projections(&staging, &mut sink).unwrap();
            sink.verify_complete().unwrap();
            for matrix in &staging {
                let (name, [rows, columns]) = (&matrix.record_name, matrix.local_shape);
                let code = code_kind(matrix.marker as usize).unwrap();
                codes.insert(code);
                let outputs = matrix.output_bands.iter().cloned().flatten().collect::<Vec<_>>();
                let inputs = matrix.input_range.clone();
                let at = |part: &str| sink.view_bytes(&format!("{}.{part}", matrix.stem)).unwrap();
                let (tiles, scales) = at("trellis").split_at(matrix.tiles_bytes);
                let tiles = tiles.chunks_exact(matrix.tile_bytes).map(|tile|
                    low_tile(code, &tile.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>())).collect::<Vec<_>>();
                // Blocks of 128 outputs over all inputs, or blocks of 128 inputs over all outputs.
                let tile = |n: usize, k: usize| match matrix.side {
                    TrellisSide::Output => (n / 8 * (columns / 16) + k) * 8 + n % 8,
                    TrellisSide::Input => (k / 8 * (rows / 128) + n / 8) * 64 + k % 8 * 8 + n % 8,
                };
                let (values, width) = (fitq(name), matrix.global_shape[1]);
                for (n, row) in outputs.iter().enumerate() {
                    for (k, column) in inputs.clone().enumerate() {
                        assert_eq!(tiles[tile(n / 16, k / 16)][n % 16 * 16 + k % 16], values[row * width + column],
                            "{name} in {code}, card {gpu} of {gpus}: output {row}, input {column}");
                    }
                }
                let stored = fitq(&format!("{name}.s_row"));
                assert_eq!(scales, outputs.iter().flat_map(|row| stored[4 * row..][..4].to_vec()).collect::<Vec<_>>(), "{name}");
                let sign = |negative: u8| if negative == 1 { 0xbc00u16 } else { 0x3c00 }.to_le_bytes();
                let stored = fitq(&format!("{name}.inputs"));
                assert_eq!(at("suh"), inputs.flat_map(|column| sign(stored[column])).collect::<Vec<_>>(), "{name}");
                let stored = fitq(&format!("{name}.outputs"));
                assert_eq!(at("svh"), outputs.iter().flat_map(|row| sign(stored[*row])).collect::<Vec<_>>(), "{name}");
            }
        }
        assert_eq!(codes, LOW_CODES.into(), "{gpus} card(s)");
    }
}
