//! Flash Next's head split over two GPUs (`ATTENTION_PLACEMENT=heads`, #863): what each GPU holds.
//!
//! Each GPU has half the attention, KV and GDN heads of every layer and half the shared expert's
//! inner units; their FP32 outputs are partials the GPUs sum. Norms, hyper-connections, the
//! indexer, the router and the shared gate are whole on both; PLE, the embedding, the final
//! mixer, the head and the MTP layer are whole on GPU 0 only. The cuts are the ones SparkInfer's
//! `qwen4_tp2_half` programs compute over.
use super::{config::Qwen4Architecture, Qwen4Config};
use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowServingLayout;
use std::ops::Range;

pub const RANKS: usize = 2;

/// Rows of the packed shared gate/up operand of the half programs.
pub const SHARED_GATE_UP_ROWS: usize = 656;

/// Bytes per value of an attention partial on the link (FP32 in every layer).
pub const ATTENTION_LINK_BYTES: u64 = 4;
/// Bytes per value of a MoE partial on the link: the routed and shared FP32 partials are added, then
/// rounded once to BF16.
pub const MOE_LINK_BYTES: u64 = 2;

/// One GPU's receive storage for the partials, one entry per allocation in their order: four fixed slots per
/// prefill lane (layer parity x attention or MoE) at the wider link format, the slots' flags with one
/// spare, optional wait progress, and the abort word.
pub fn exchange_requests(hidden: u64, rows: u64, lanes: u64) -> Option<Vec<u64>> {
    partial_requests(hidden, rows, lanes, cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics())
}

fn partial_requests(hidden: u64, rows: u64, lanes: u64, diagnostics: bool) -> Option<Vec<u64>> {
    let slots = usize::try_from(lanes.checked_mul(4)?).ok()?;
    let slot = rows.checked_mul(hidden)?.checked_mul(ATTENTION_LINK_BYTES.max(MOE_LINK_BYTES))?.max(256);
    let sizes = vec![usize::try_from(slot).ok()?; slots];
    let mut requests = cuteafd_loader_placement::serving_capacity::peer_storage::peer_exchange_requests(&sizes, diagnostics).ok()?;
    requests.push(256); // Abort publisher.
    Some(requests)
}

/// One GPU's receive storage for the routes its expert `Pair` exchanges, in the order it is allocated: the
/// live and the checked routes of its one lane, the flags and the abort word. No input rows: every GPU has its own.
pub fn route_requests(topk: usize, rows: usize) -> Vec<u64> {
    let slot = (cuteafd_loader_placement::serving_capacity::PackedRoutes::new(rows, topk).bytes as u64).max(256);
    vec![slot, slot, 256, 256]
}

/// What `heads` needs from a launch besides its geometry; plan and serve refuse with the same words.
pub struct Launch<'a> {
    pub cfg: &'a Qwen4Config,
    pub gpus: usize,
    pub kv_format: GqaRowServingLayout,
    pub decode_rows: usize,
    /// `DECODE_GRAPH_BUCKETS=on`; `auto` resolves to off.
    pub graph_buckets: bool,
    /// Every routed expert is an EXL3 half on each RTX.
    pub exl3_on_rtx: bool,
    pub representation: super::resident::Qwen4Representation,
    /// The checkpoint view keeps the original BF16 core.
    pub original_core: bool,
    /// A DFlash2 drafter instead of native MTP.
    pub dflash: bool,
}

impl Launch<'_> {
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.cfg.architecture == Qwen4Architecture::FlashNext,
            "ATTENTION_PLACEMENT=heads Launch check is for Qwen 3.8 Flash Next only"
        );
        self.cfg.tp2_half()?;
        ensure!(self.gpus == RANKS, "ATTENTION_PLACEMENT=heads needs two RTX GPUs");
        ensure!(self.exl3_on_rtx,
            "ATTENTION_PLACEMENT=heads needs EXL3 experts with all routed layers on the two RTX GPUs; use ATTENTION_PLACEMENT=layers for Spark, FP8 or NVFP4 experts");
        ensure!(self.original_core && !self.representation.fp8_projections,
            "ATTENTION_PLACEMENT=heads runs the BF16 core only; use the original core without --fp8-decode, or ATTENTION_PLACEMENT=layers");
        ensure!(matches!(self.kv_format, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8),
            "ATTENTION_PLACEMENT=heads supports GQA_KV_CACHE=fp8 or bf16, not {}", self.kv_format);
        ensure!(self.decode_rows <= super::VERIFY_ROWS,
            "ATTENTION_PLACEMENT=heads supports DECODE_ROWS up to {}, not {}", super::VERIFY_ROWS, self.decode_rows);
        ensure!(!self.graph_buckets, "ATTENTION_PLACEMENT=heads has no graph buckets; set DECODE_GRAPH_BUCKETS=auto or off");
        ensure!(!self.dflash, "ATTENTION_PLACEMENT=heads supports SPECULATOR=mtp or off, not DFlash2");
        Ok(())
    }
}

/// What Qwen4 MoE `ATTENTION_PLACEMENT=heads` needs from a launch besides its
/// geometry; plan and serve refuse with the same words.
pub struct MoeLaunch<'a> {
    pub cfg: &'a Qwen4Config,
    pub gpus: usize,
    pub kv_format: GqaRowServingLayout,
    pub decode_rows: usize,
    /// The checkpoint view keeps the original BF16 core (official FP8 or MC EXL3 `original`).
    pub original_core: bool,
    /// Native FITQ 2.0 checkpoint (unsupported under `heads`).
    pub fitq2: bool,
}

impl MoeLaunch<'_> {
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.cfg.architecture == Qwen4Architecture::Moe,
            "ATTENTION_PLACEMENT=heads MoeLaunch applies to Qwen4 MoE only"
        );
        self.cfg.tp2_half()?;
        ensure!(self.gpus == RANKS, "ATTENTION_PLACEMENT=heads needs two RTX GPUs");
        ensure!(
            !self.fitq2,
            "ATTENTION_PLACEMENT=heads on Qwen4 MoE does not support native FITQ 2.0 checkpoints; use ATTENTION_PLACEMENT=auto or layers"
        );
        ensure!(
            self.original_core,
            "ATTENTION_PLACEMENT=heads on Qwen4 MoE runs CORE_VIEW=original (BF16 core) only (MC compact core views are unsupported); use CORE_VIEW=original or ATTENTION_PLACEMENT=layers"
        );
        ensure!(
            matches!(self.kv_format, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8),
            "ATTENTION_PLACEMENT=heads on Qwen4 MoE supports GQA_KV_CACHE=fp8 or bf16 only (integer/BMS KV caches are unsupported), not {}",
            self.kv_format
        );
        ensure!(
            self.decode_rows <= super::VERIFY_ROWS,
            "ATTENTION_PLACEMENT=heads on Qwen4 MoE supports DECODE_ROWS up to {} (DECODE_ROWS > {} is unsupported), not {}",
            super::VERIFY_ROWS,
            super::VERIFY_ROWS,
            self.decode_rows
        );
        Ok(())
    }
}

/// The half-program manifest family for `arch`.
pub const fn family(arch: Qwen4Architecture) -> &'static str {
    match arch {
        Qwen4Architecture::FlashNext => "qwen42",
        Qwen4Architecture::Moe => "qwen4moe2",
    }
}

/// The half-program name prefix for `arch`.
pub const fn prefix(arch: Qwen4Architecture) -> &'static str {
    match arch {
        Qwen4Architecture::FlashNext => "qwen42_",
        Qwen4Architecture::Moe => "qwen4moe2_",
    }
}

/// Refuse a library without `arch`'s half programs (and `_live` decode twins when `live`).
pub fn check_programs_for(
    arch: Qwen4Architecture,
    kv_format: GqaRowServingLayout,
    live: bool,
    contains: impl Fn(&str) -> bool,
) -> Result<()> {
    let missing: Vec<_> = programs_for(arch, kv_format, live)
        .into_iter()
        .filter(|name| !contains(name))
        .collect();
    ensure!(
        missing.is_empty(),
        "ATTENTION_PLACEMENT=heads needs the half programs {}; rebuild the image with the {} geometry",
        missing.join(", "),
        family(arch)
    );
    Ok(())
}

/// Refuse a library without the Flash Next half programs. `contains` looks a program name up.
pub fn check_programs(kv_format: GqaRowServingLayout, contains: impl Fn(&str) -> bool) -> Result<()> {
    check_programs_for(Qwen4Architecture::FlashNext, kv_format, false, contains)
}

/// The half programs `arch` needs for `kv_format` (plus the six `_live` decode twins when `live`).
pub fn programs_for(arch: Qwen4Architecture, kv_format: GqaRowServingLayout, live: bool) -> Vec<String> {
    let pfx = prefix(arch);
    let kv = kv_format.program_suffix();
    let mut names = vec![
        format!("{pfx}gdn_commit"),
        format!("{pfx}shared"),
        format!("{pfx}attn_post_c{kv}"),
    ];
    for cap in ["m64", "m4096"] {
        names.extend([
            format!("{pfx}gdn_{cap}"),
            format!("{pfx}attn_projection_{cap}"),
            format!("{pfx}sparse_gqa{kv}_{cap}"),
            format!("{pfx}attn_o_{cap}"),
        ]);
    }
    if live {
        names.extend([
            format!("{pfx}gdn_m64_live"),
            format!("{pfx}attn_projection_m64_live"),
            format!("{pfx}attn_post_c{kv}_live"),
            format!("{pfx}sparse_gqa{kv}_m64_live"),
            format!("{pfx}attn_o_m64_live"),
            format!("{pfx}shared_live"),
        ]);
    }
    names
}

/// The Flash Next half programs a launch needs, by the exporter's `qwen42` family prefix.
pub fn programs(kv_format: GqaRowServingLayout) -> Vec<String> {
    programs_for(Qwen4Architecture::FlashNext, kv_format, false)
}

/// The part of one checkpoint tensor a GPU holds: row ranges in storage order, then columns,
/// in elements. A vector is one row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cut {
    pub rows: Vec<Range<usize>>,
    pub cols: Range<usize>,
}

impl Cut {
    pub fn whole(shape: &[usize]) -> Self {
        let (rows, cols) = matrix(shape);
        Self { rows: vec![0..rows], cols: 0..cols }
    }
    pub fn row_count(&self) -> usize { self.rows.iter().map(Range::len).sum() }
    pub fn elements(&self) -> usize { self.row_count() * self.cols.len() }
}

/// `[rows, everything else]` of a tensor; a vector is one row.
fn matrix(shape: &[usize]) -> (usize, usize) {
    if shape.len() < 2 { (1, shape.iter().product()) } else { (shape[0], shape[1..].iter().product()) }
}

impl Qwen4Config {
    /// One GPU's geometry of the head split.
    pub fn tp2_half(&self) -> Result<Self> {
        ensure!(matches!(self.architecture, Qwen4Architecture::FlashNext | Qwen4Architecture::Moe),
            "ATTENTION_PLACEMENT=heads has programs for Qwen 3.8 Flash Next and Qwen4 MoE only");
        ensure!(self.kv_heads == RANKS && [self.heads, self.gdn_key_heads, self.gdn_value_heads, self.shared_intermediate]
            .iter().all(|n| n % RANKS == 0), "the head split needs two KV heads and even head and shared-expert counts");
        Ok(Self { heads: self.heads / RANKS, kv_heads: 1, gdn_key_heads: self.gdn_key_heads / RANKS,
            gdn_value_heads: self.gdn_value_heads / RANKS, shared_intermediate: self.shared_intermediate / RANKS,
            ..self.clone() })
    }

    /// A geometry [`Self::tp2_half`] made.
    pub fn is_tp2_half(&self) -> bool {
        matches!(self.architecture, Qwen4Architecture::FlashNext | Qwen4Architecture::Moe) && self.kv_heads == 1
    }

    /// One KV record. The programs move records 16 bytes at a time, so one FP8 head's 520 bytes take 528.
    pub fn kv_record_bytes(&self, format: GqaRowServingLayout) -> usize {
        format.record_bytes(self.kv_heads, self.head_dim).next_multiple_of(16)
    }

    /// One 64-row KV page: the records plus a BMS page's block headers.
    pub fn kv_page_bytes(&self, format: GqaRowServingLayout) -> usize {
        let rows = cuteafd_core::KV_BMS_SEAL_ROWS;
        if format.bms_layout().is_some() { format.page_bytes(self.kv_heads, self.head_dim, rows) }
        else { rows * self.kv_record_bytes(format) }
    }
}

/// `rank`'s part of the layer tensor `name` (`model.language_model.layers.N.*`); `cfg` is the whole
/// model's geometry. Tensors outside the split sites are whole on every GPU that loads them.
pub fn cut(cfg: &Qwen4Config, name: &str, shape: &[usize], rank: usize) -> Result<Cut> {
    ensure!(rank < RANKS, "head split rank {rank} out of range");
    let (rows, cols) = matrix(shape);
    let half = |at: usize, n: usize| at + rank * n / RANKS..at + (rank + 1) * n / RANKS;
    let site = name.split_once(".linear_attn.").or_else(|| name.split_once(".self_attn."))
        .or_else(|| name.split_once(".mlp.")).map_or("", |(_, site)| site);
    let (key, value) = (cfg.gdn_key_heads * cfg.gdn_head_dim, cfg.gdn_value_width());
    // `split`: the extent that is cut; every half holds whole heads.
    let (cut, split, expected) = match site {
        // Stored as one Q, one K and one V block.
        "in_proj_qkv.weight" | "conv1d.weight" => (Cut { rows: vec![half(0, key), half(key, key), half(2 * key, value)],
            cols: 0..cols }, rows, 2 * key + value),
        "in_proj_z.weight" => (Cut { rows: vec![half(0, rows)], cols: 0..cols }, rows, value),
        "in_proj_b.weight" | "in_proj_a.weight" => (Cut { rows: vec![half(0, rows)], cols: 0..cols }, rows, cfg.gdn_value_heads),
        "A_log" | "dt_bias" => (Cut { rows: vec![0..1], cols: half(0, cols) }, cols, cfg.gdn_value_heads),
        "out_proj.weight" => (Cut { rows: vec![0..rows], cols: half(0, cols) }, cols, value),
        // Each head's query rows are followed by its output gate rows.
        "q_proj.weight" => (Cut { rows: vec![half(0, rows)], cols: 0..cols }, rows, 2 * cfg.heads * cfg.head_dim),
        "k_proj.weight" | "v_proj.weight" => (Cut { rows: vec![half(0, rows)], cols: 0..cols }, rows, cfg.kv_heads * cfg.head_dim),
        "o_proj.weight" => (Cut { rows: vec![0..rows], cols: half(0, cols) }, cols, cfg.heads * cfg.head_dim),
        "shared_expert.gate_proj.weight" | "shared_expert.up_proj.weight" =>
            (Cut { rows: vec![half(0, rows)], cols: 0..cols }, rows, cfg.shared_intermediate),
        "shared_expert.down_proj.weight" => (Cut { rows: vec![0..rows], cols: half(0, cols) }, cols, cfg.shared_intermediate),
        _ => return Ok(Cut::whole(shape)),
    };
    ensure!(split == expected, "{name}: shape {shape:?} does not divide by heads (expected {expected}, found {split})");
    Ok(cut)
}

/// Checkpoint bytes of `cut` from a tensor of `shape` and `byte_length`.
pub fn cut_bytes(cut: &Cut, shape: &[usize], byte_length: usize) -> Result<usize> {
    let whole: usize = shape.iter().product();
    ensure!(whole > 0 && byte_length % whole == 0, "head split of a tensor without whole elements");
    cut.elements().checked_mul(byte_length / whole).context("head split tensor extent overflow")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::qwen4_config;

    fn config() -> Qwen4Config { Qwen4Config::from_hf(&qwen4_config(48)).unwrap() }

    #[test]
    fn the_half_geometry_is_the_programs() {
        let cfg = config();
        let half = cfg.tp2_half().unwrap();
        assert_eq!((half.heads, half.kv_heads, half.gdn_key_heads, half.gdn_value_heads, half.shared_intermediate),
            (12, 1, 8, 24, 320));
        // SparkInfer tests/integration/test_cuteafd_qwen4_tp2_halves.py::test_half_geometry.
        assert_eq!((half.gdn_conv_width() + half.gdn_value_width() + 2 * half.gdn_value_heads, half.attn_in_width(),
            half.gdn_value_width()), (8240, 7296, 3072));
        assert!(half.is_tp2_half() && !cfg.is_tp2_half());
        assert_eq!(super::super::weight_layout::SharedGateUpLayout::new(&half).unwrap().rows, SHARED_GATE_UP_ROWS);
        let record = |c: &Qwen4Config, f| c.kv_record_bytes(f);
        assert_eq!([GqaRowServingLayout::Fp8, GqaRowServingLayout::Bf16].map(|f| (record(&cfg, f), record(&half, f))),
            [(1040, 528), (2048, 1024)]);
        for format in [GqaRowServingLayout::I8, GqaRowServingLayout::I8I4, GqaRowServingLayout::I4] {
            assert_eq!(record(&cfg, format), format.record_bytes(2, 256), "whole {format} records keep their size");
        }
        assert!(half.tp2_half().unwrap_err().to_string().contains("two KV heads"));
        let moe = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json")).unwrap()).unwrap();
        let moe_half = moe.tp2_half().unwrap();
        assert_eq!((moe_half.heads, moe_half.kv_heads, moe_half.gdn_key_heads, moe_half.gdn_value_heads, moe_half.shared_intermediate),
            (8, 1, 8, 16, 256));
        assert_eq!((moe_half.gdn_conv_width() + moe_half.gdn_value_width() + 2 * moe_half.gdn_value_heads,
            moe_half.attn_in_width(), moe_half.gdn_value_width()), (6176, 5248, 2048));
        assert!(moe_half.is_tp2_half() && !moe.is_tp2_half());
        let shared = super::super::weight_layout::SharedGateUpLayout::new(&moe_half).unwrap();
        assert_eq!((shared.rows, shared.padding_rows), (513, 0));
        assert_eq!([GqaRowServingLayout::Fp8, GqaRowServingLayout::Bf16].map(|f| (record(&moe, f), record(&moe_half, f))),
            [(1040, 528), (2048, 1024)]);
        assert!(moe_half.tp2_half().unwrap_err().to_string().contains("two KV heads"));
    }

    #[test]
    fn qwen4_moe_head_split_program_contract_and_launch_checks() {
        let moe = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json")).unwrap()).unwrap();
        assert_eq!((family(Qwen4Architecture::Moe), prefix(Qwen4Architecture::Moe)), ("qwen4moe2", "qwen4moe2_"));
        let mut union = std::collections::BTreeSet::new();
        for kv in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8] {
            let exact = programs_for(Qwen4Architecture::Moe, kv, false);
            assert_eq!(exact.len(), 11);
            let live = programs_for(Qwen4Architecture::Moe, kv, true);
            assert_eq!(live.len(), 17);
            assert!(check_programs_for(Qwen4Architecture::Moe, kv, true, |name| live.iter().any(|n| n == name)).is_ok());
            let missing_err = check_programs_for(Qwen4Architecture::Moe, kv, true, |name| name != "qwen4moe2_shared_live")
                .unwrap_err().to_string();
            assert!(missing_err.contains("qwen4moe2_shared_live") && missing_err.contains("qwen4moe2"), "{missing_err}");
            union.extend(live);
        }
        assert_eq!(union.len(), 22, "exact 22-stem frozen qwen4moe2 contract");
        let launch = || MoeLaunch {
            cfg: &moe,
            gpus: 2,
            kv_format: GqaRowServingLayout::Fp8,
            decode_rows: 64,
            original_core: true,
            fitq2: false,
        };
        launch().check().unwrap();
        MoeLaunch { kv_format: GqaRowServingLayout::Bf16, ..launch() }.check().unwrap();
        for (refused, words) in [
            (MoeLaunch { gpus: 1, ..launch() }, "two RTX"),
            (MoeLaunch { fitq2: true, ..launch() }, "native FITQ 2.0"),
            (MoeLaunch { original_core: false, ..launch() }, "MC compact core views"),
            (MoeLaunch { kv_format: GqaRowServingLayout::I4mr, ..launch() }, "integer/BMS KV caches"),
            (MoeLaunch { kv_format: GqaRowServingLayout::I8, ..launch() }, "integer/BMS KV caches"),
            (MoeLaunch { decode_rows: 128, ..launch() }, "DECODE_ROWS > 64"),
        ] {
            let error = refused.check().unwrap_err().to_string();
            assert!(
                error.contains("ATTENTION_PLACEMENT=heads") && error.contains(words)
                    && !error.contains("Step 2") && !error.contains("#1595"),
                "{error}"
            );
        }
    }

    #[test]
    fn partial_exchange_charges_progress_between_control_and_abort() {
        for (lanes, rows, control, progress) in [(1, 4096, 256, 256), (3, 2752, 256, 13 * 48), (4, 2048, 17 * 16, 17 * 48)] {
            let mut expected = vec![rows * 2560 * 4; 4 * lanes as usize];
            expected.extend([control, 256]);
            assert_eq!(partial_requests(2560, rows, lanes, false).unwrap(), expected);
            expected.insert(expected.len() - 1, progress);
            assert_eq!(partial_requests(2560, rows, lanes, true).unwrap(), expected);
        }
    }

    #[test]
    fn unsupported_launches_name_the_setting_to_change() {
        let cfg = config();
        let moe = Qwen4Config { architecture: Qwen4Architecture::Moe, ..cfg.clone() };
        let launch = || Launch { cfg: &cfg, gpus: 2, kv_format: GqaRowServingLayout::Fp8, decode_rows: 64, graph_buckets: false,
            exl3_on_rtx: true, representation: Default::default(), original_core: true, dflash: false };
        launch().check().unwrap();
        Launch { kv_format: GqaRowServingLayout::Bf16, ..launch() }.check().unwrap();
        // The head's own FP8 copy is not a projection.
        Launch { representation: super::super::resident::Qwen4Representation { fp8_projections: false, fp8_head: true }, ..launch() }.check().unwrap();
        for (refused, words) in [(Launch { cfg: &moe, ..launch() }, "Flash Next only"), (Launch { gpus: 1, ..launch() }, "two RTX"),
            (Launch { exl3_on_rtx: false, ..launch() }, "EXL3 experts"), (Launch { original_core: false, ..launch() }, "BF16 core"),
            (Launch { representation: super::super::resident::Qwen4Representation { fp8_projections: true, fp8_head: false }, ..launch() }, "--fp8-decode"),
            (Launch { kv_format: GqaRowServingLayout::I8, ..launch() }, "GQA_KV_CACHE=fp8 or bf16"),
            (Launch { kv_format: GqaRowServingLayout::I4m, ..launch() }, "GQA_KV_CACHE=fp8 or bf16"),
            (Launch { decode_rows: 128, ..launch() }, "DECODE_ROWS up to 64"),
            (Launch { graph_buckets: true, ..launch() }, "DECODE_GRAPH_BUCKETS=auto or off"), (Launch { dflash: true, ..launch() }, "DFlash2")] {
            let error = refused.check().unwrap_err().to_string();
            assert!(error.contains("ATTENTION_PLACEMENT=heads") && error.contains(words), "{error}");
        }
    }

    #[test]
    fn both_cuts_partition_each_split_tensor_by_whole_heads() {
        let cfg = config();
        let layer = "model.language_model.layers.3";
        for (name, shape) in [("linear_attn.in_proj_qkv.weight", vec![10240, 2560]), ("linear_attn.conv1d.weight", vec![10240, 1, 4]),
            ("linear_attn.in_proj_z.weight", vec![6144, 2560]), ("linear_attn.in_proj_b.weight", vec![48, 2560]),
            ("linear_attn.A_log", vec![48]), ("linear_attn.out_proj.weight", vec![2560, 6144]),
            ("self_attn.q_proj.weight", vec![12288, 2560]), ("self_attn.k_proj.weight", vec![512, 2560]),
            ("self_attn.o_proj.weight", vec![2560, 6144]), ("mlp.shared_expert.up_proj.weight", vec![640, 2560]),
            ("mlp.shared_expert.down_proj.weight", vec![2560, 640])] {
            let name = format!("{layer}.{name}");
            let parts = [0, 1].map(|rank| cut(&cfg, &name, &shape, rank).unwrap());
            assert!(parts.iter().all(|part| part.elements() * 2 == Cut::whole(&shape).elements()), "{name}");
            let mut rows: Vec<_> = parts.iter().flat_map(|p| p.rows.iter().cloned().flatten()).collect();
            rows.sort_unstable();
            rows.dedup();
            let mut cols: Vec<_> = parts.iter().flat_map(|p| p.cols.clone()).collect();
            cols.sort_unstable();
            cols.dedup();
            assert_eq!(rows.len() * cols.len(), Cut::whole(&shape).elements(), "{name} leaves elements out");
        }
        // Q, K and V heads stay in their own blocks.
        let qkv = cut(&cfg, &format!("{layer}.linear_attn.in_proj_qkv.weight"), &[10240, 2560], 1).unwrap();
        assert_eq!(qkv.rows, [1024..2048, 3072..4096, 7168..10240]);
        for (name, shape) in [("self_attn.indexer.index_qk_proj.weight", vec![640, 2560]), ("linear_attn.norm.weight", vec![128]),
            ("mlp.shared_expert_gate.weight", vec![1, 2560]), ("mlp.gate.weight", vec![512, 2560]), ("self_attn.q_norm.weight", vec![256])] {
            assert_eq!(cut(&cfg, &format!("{layer}.{name}"), &shape, 1).unwrap(), Cut::whole(&shape), "{name}");
        }
        assert!(cut(&cfg, &format!("{layer}.self_attn.k_proj.weight"), &[1024, 2560], 0).is_err());
    }
}
