//! Resident representations of the Qwen projections whose precision serve-qwen4
//! selects (`--fp8-decode` / `--fp8-projections`, `--mtp-fp8-head`). Every
//! Qwen checkpoint stores these as BF16 (`modules_to_not_convert`); exactly one
//! representation of each weight is resident: the checkpoint's BF16, or an E4M3
//! copy made at load (the BF16 source is load staging only).
//!
//! * GDN `w_in` / `w_out` and full-attention `w_in` / `w_o` (target layers and
//!   the MTP layer), each group independently: BF16, or E4M3 with FP32 128x128
//!   block scales (`[ceil(N/128), K/128]`), one layout for every decode and
//!   prefill program.
//! * `lm_head`, shared by the target and the MTP drafts: BF16, or E4M3 with FP32
//!   per-row x 128-K scales (`[V, H/128]`), run in 64-row `*_head_fp8` spans.
use super::{Qwen4Attention, Qwen4Config};

mod checkpoint;
pub use checkpoint::{checkpoint_resident_bytes, Qwen4CheckpointResident};

/// The BF16 projection groups held as E4M3 copies made at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fp8Projections {
    /// GDN `w_in = [in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`.
    #[serde(default)]
    pub gdn_in: bool,
    /// GDN `w_out` (`out_proj`).
    #[serde(default)]
    pub gdn_out: bool,
    /// Full-attention `w_in = [q_proj; k_proj; v_proj; indexer.index_qk_proj]`.
    #[serde(default)]
    pub attn_in: bool,
    /// Full-attention `w_o` (`o_proj`).
    #[serde(default)]
    pub attn_o: bool,
}

impl Fp8Projections {
    pub const NONE: Self = Self { gdn_in: false, gdn_out: false, attn_in: false, attn_o: false };
    pub const ALL: Self = Self { gdn_in: true, gdn_out: true, attn_in: true, attn_o: true };
    /// Group names as `--fp8-projections` and `QWEN_FP8_DECODE` spell them.
    pub const NAMES: [&'static str; 4] = ["gdn-in", "gdn-out", "attn-in", "attn-o"];

    /// Every group, or none of them.
    pub fn uniform(fp8: bool) -> Self {
        if fp8 { Self::ALL } else { Self::NONE }
    }

    pub fn any(self) -> bool {
        self != Self::NONE
    }

    pub fn all(self) -> bool {
        self == Self::ALL
    }

    fn flags(self) -> [bool; 4] {
        [self.gdn_in, self.gdn_out, self.attn_in, self.attn_o]
    }

    /// The exported program stem of a layer's projection program `base` (`gdn`,
    /// `attn_projection`, `attn_o`) under this selection: the BF16 program, the
    /// FP8-only `_w8` program, or for GDN with one FP8 projection `gdn_w8in` / `gdn_w8out`.
    pub fn program_stem(self, base: &str) -> Option<&'static str> {
        Some(match base {
            "gdn" => match (self.gdn_in, self.gdn_out) {
                (false, false) => "gdn",
                (true, true) => "gdn_w8",
                (true, false) => "gdn_w8in",
                (false, true) => "gdn_w8out",
            },
            "attn_projection" => if self.attn_in { "attn_projection_w8" } else { "attn_projection" },
            "attn_o" => if self.attn_o { "attn_o_w8" } else { "attn_o" },
            _ => return None,
        })
    }

    /// The layer projection program `base` a variant stem belongs to (`gdn_w8in` -> `gdn`).
    pub fn stem_base(stem: &str) -> Option<&'static str> {
        Some(match stem {
            "gdn" | "gdn_w8" | "gdn_w8in" | "gdn_w8out" => "gdn",
            "attn_projection" | "attn_projection_w8" => "attn_projection",
            "attn_o" | "attn_o_w8" => "attn_o",
            _ => return None,
        })
    }

    /// Whether `operand` of a layer with `attention` is held as E4M3.
    pub fn selects(self, attention: Qwen4Attention, operand: &str) -> bool {
        match (attention, operand) {
            (Qwen4Attention::Gdn, "w_in") => self.gdn_in,
            (Qwen4Attention::Gdn, "w_out") => self.gdn_out,
            (Qwen4Attention::Full, "w_in") => self.attn_in,
            (Qwen4Attention::Full, "w_o") => self.attn_o,
            _ => false,
        }
    }
}

impl std::str::FromStr for Fp8Projections {
    type Err = String;

    /// `all`, `none`, or a comma list of `gdn-in`, `gdn-out`, `attn-in`, `attn-o`.
    fn from_str(value: &str) -> Result<Self, String> {
        match value.trim() {
            "all" => return Ok(Self::ALL),
            "none" | "" => return Ok(Self::NONE),
            _ => {}
        }
        let mut out = Self::NONE;
        for name in value.split(',').map(str::trim) {
            let flag = match name {
                "gdn-in" => &mut out.gdn_in,
                "gdn-out" => &mut out.gdn_out,
                "attn-in" => &mut out.attn_in,
                "attn-o" => &mut out.attn_o,
                _ => return Err(format!("unknown FP8 projection group {name:?} (all, none, or a comma list of {})",
                    Self::NAMES.join(", "))),
            };
            if std::mem::replace(flag, true) {
                return Err(format!("FP8 projection group {name:?} is listed twice"));
            }
        }
        Ok(out)
    }
}

impl std::fmt::Display for Fp8Projections {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.all() { return f.write_str("all"); }
        if !self.any() { return f.write_str("none"); }
        let names: Vec<_> = Self::NAMES.iter().zip(self.flags()).filter(|(_, on)| *on).map(|(n, _)| *n).collect();
        f.write_str(&names.join(","))
    }
}

/// The projection representations a serve configuration selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen4Representation {
    /// GDN and attention in/out projection groups held as E4M3 only.
    #[serde(default)]
    pub fp8_projections: Fp8Projections,
    /// The shared LM head held as E4M3 only.
    #[serde(default)]
    pub fp8_head: bool,
}

impl Qwen4Representation {
    /// The checkpoint's BF16 everywhere.
    pub fn is_checkpoint(&self) -> bool {
        *self == Self::default()
    }
}

/// One selectable weight: its rows and columns and where it sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4Projection {
    /// Target layer index, or `None` for the MTP layer / the head.
    pub layer: Option<usize>,
    pub attention: Qwen4Attention,
    pub operand: &'static str,
    pub rows: usize,
    pub cols: usize,
}

/// Requested storage for a native scalar/vector operand, including the loader's minimum.
pub fn native_operand_bytes(bytes: usize) -> usize {
    bytes.max(256)
}

/// Device bytes of a BF16 `[rows, cols]` weight.
pub fn bf16_bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 2
}

/// Device bytes of an E4M3 `[rows, cols]` weight with FP32 128x128 block scales.
pub fn fp8_block_bytes(rows: usize, cols: usize) -> usize {
    rows * cols + fp8_block_scale_bytes(rows, cols)
}

/// Bytes of the FP32 128x128 block-scale grid of a `[rows, cols]` weight.
pub fn fp8_block_scale_bytes(rows: usize, cols: usize) -> usize {
    rows.div_ceil(128) * cols.div_ceil(128) * 4
}

/// Device bytes of an E4M3 `[rows, cols]` weight with FP32 per-row x 128-K scales.
pub fn fp8_row_bytes(rows: usize, cols: usize) -> usize {
    rows * cols + rows * cols.div_ceil(128) * 4
}

/// Selected and alternative bytes of the selectable weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qwen4ResidentBytes {
    /// The projections as selected, and all of them as BF16 / as FP8.
    pub projections: usize,
    pub projections_bf16: usize,
    pub projections_fp8: usize,
    /// The head as selected, and as BF16 / as FP8.
    pub head: usize,
    pub head_bf16: usize,
    pub head_fp8: usize,
    /// Largest transient device staging of a conversion (one BF16 projection
    /// before its E4M3 copy replaces it; the head converts on the host).
    pub max_device_staging: usize,
}

impl Qwen4ResidentBytes {
    pub fn selected(&self) -> usize {
        self.projections + self.head
    }

    /// What two resident formats (BF16 plus FP8 copies) of the same weights would hold.
    pub fn dual(&self) -> usize {
        self.projections_bf16 + self.projections_fp8 + self.head_bf16 + self.head_fp8
    }
}

/// The two selectable projections of a layer with `attention` (packed as the
/// qwen4 programs take them: GDN `w_in = [qkv; z; b; a]`, attention `w_in =
/// [q; k; v; index_qk]`).
pub fn layer_projections(cfg: &Qwen4Config, attention: Qwen4Attention, layer: Option<usize>) -> [Qwen4Projection; 2] {
    match attention {
        Qwen4Attention::Gdn => [
            Qwen4Projection { layer, attention, operand: "w_in", rows: cfg.gdn_conv_width() + cfg.gdn_value_width()
                + 2 * cfg.gdn_value_heads, cols: cfg.hidden },
            Qwen4Projection { layer, attention, operand: "w_out", rows: cfg.hidden, cols: cfg.gdn_value_width() },
        ],
        Qwen4Attention::Full => [
            Qwen4Projection { layer, attention, operand: "w_in", rows: cfg.attn_in_width(), cols: cfg.hidden },
            Qwen4Projection { layer, attention, operand: "w_o", rows: cfg.hidden, cols: cfg.heads * cfg.head_dim },
        ],
    }
}

/// The selectable projections of target layers `0..layers` (and the MTP layer with `mtp`).
pub fn projections(cfg: &Qwen4Config, layers: usize, mtp: bool) -> Vec<Qwen4Projection> {
    let mut out: Vec<Qwen4Projection> = (0..layers.min(cfg.layers))
        .flat_map(|l| layer_projections(cfg, cfg.attention[l], Some(l))).collect();
    if mtp {
        out.extend(layer_projections(cfg, Qwen4Attention::Full, None));
    }
    out
}

/// Resident bytes of the selectable weights under `selected`.
pub fn resident_bytes(cfg: &Qwen4Config, layers: usize, mtp: bool, selected: Qwen4Representation)
    -> Qwen4ResidentBytes {
    let projections = projections(cfg, layers, mtp);
    let projections_bf16 = projections.iter().map(|p| bf16_bytes(p.rows, p.cols)).sum();
    let projections_fp8 = projections.iter().map(|p| fp8_block_bytes(p.rows, p.cols)).sum();
    let fp8 = |p: &&Qwen4Projection| selected.fp8_projections.selects(p.attention, p.operand);
    let head_bf16 = bf16_bytes(cfg.vocab_size, cfg.hidden);
    let head_fp8 = fp8_row_bytes(cfg.vocab_size, cfg.hidden);
    Qwen4ResidentBytes {
        projections: projections.iter().map(|p| if fp8(&p) { fp8_block_bytes(p.rows, p.cols) }
            else { bf16_bytes(p.rows, p.cols) }).sum(),
        projections_bf16,
        projections_fp8,
        head: if selected.fp8_head { head_fp8 } else { head_bf16 },
        head_bf16,
        head_fp8,
        max_device_staging: projections.iter().filter(fp8).map(|p| bf16_bytes(p.rows, p.cols)).max().unwrap_or(0),
    }
}

/// The BF16 operand names a layer must not hold when its projections are FP8-only.
pub const BF16_PROJECTION_OPERANDS: [&str; 3] = ["w_in", "w_out", "w_o"];

/// The FP8-only operand pair (E4M3 values, FP32 scales) replacing a BF16 projection operand.
pub fn fp8_operands(operand: &str) -> Option<(&'static str, &'static str)> {
    match operand {
        "w_in" => Some(("w_in_fp8", "w_in_scale")),
        "w_out" => Some(("w_out_fp8", "w_out_scale")),
        "w_o" => Some(("w_o_fp8", "w_o_scale")),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Qwen4Config {
        let types: Vec<&str> = (0..48).map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" }).collect();
        Qwen4Config::from_hf(&serde_json::json!({
            "model_type": "qwen4_exp", "text_config": {
                "model_type": "qwen4_exp_text", "vocab_size": 248320, "hidden_size": 2560, "num_hidden_layers": 48,
                "layer_types": types, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640, "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 320,
                "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
                "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                "linear_conv_kernel_dim": 4, "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 8,
                "ple_embed_dim": 2560, "ple_conv_kernel_size": 4, "eos_token_id": 248044,
                "output_gate_type": "sigmoid", "mtp_num_hidden_layers": 1}})).unwrap()
    }

    #[test]
    fn program_shapes_and_single_copy_bytes() {
        let cfg = cfg();
        let p = projections(&cfg, 48, true);
        assert_eq!(p.len(), 2 * 48 + 2);
        assert_eq!((p[0].rows, p[0].cols), (16480, 2560));
        assert_eq!((p[1].rows, p[1].cols), (2560, 6144));
        assert_eq!((p[6].rows, p[6].cols, p[6].operand), (13952, 2560, "w_in"));
        assert_eq!((p[7].rows, p[7].cols, p[7].operand), (2560, 6144, "w_o"));
        assert_eq!(fp8_block_scale_bytes(16480, 2560), 129 * 20 * 4);
        let bf16 = resident_bytes(&cfg, 48, true, Qwen4Representation::default());
        let fp8 = resident_bytes(&cfg, 48, true, Qwen4Representation { fp8_projections: Fp8Projections::ALL, fp8_head: true });
        assert_eq!(bf16.projections, bf16.projections_bf16);
        assert_eq!(fp8.projections, fp8.projections_fp8);
        assert_eq!(fp8.head, 248320 * 2560 + 248320 * 20 * 4);
        // FP8 single copies hold about half the BF16 bytes, never both formats.
        assert!(fp8.selected() * 2 < bf16.selected() + bf16.selected() / 50);
        assert!(fp8.selected() < fp8.dual() && bf16.selected() < bf16.dual());
        assert_eq!(fp8.max_device_staging, bf16_bytes(16480, 2560));
        assert_eq!(bf16.max_device_staging, 0);
        // Each group converts alone. Layers 0..3: three GDN layers, then one full-attention layer.
        let all_bf16 = resident_bytes(&cfg, 4, false, Qwen4Representation::default()).projections;
        let delta = |rows: usize, cols: usize| bf16_bytes(rows, cols) - fp8_block_bytes(rows, cols);
        for (groups, saved, staging) in [
            ("gdn-in", 3 * delta(16480, 2560), bf16_bytes(16480, 2560)),
            ("gdn-out", 3 * delta(2560, 6144), bf16_bytes(2560, 6144)),
            ("attn-in", delta(13952, 2560), bf16_bytes(13952, 2560)),
            ("attn-o", delta(2560, 6144), bf16_bytes(2560, 6144)),
            ("gdn-in,attn-o", 3 * delta(16480, 2560) + delta(2560, 6144), bf16_bytes(16480, 2560)),
        ] {
            let selected = Qwen4Representation { fp8_projections: groups.parse().unwrap(), fp8_head: false };
            let bytes = resident_bytes(&cfg, 4, false, selected);
            assert_eq!(all_bf16 - bytes.projections, saved, "{groups}");
            assert_eq!(bytes.max_device_staging, staging, "{groups}");
        }
    }

    #[test]
    fn projection_groups_parse_and_print() {
        assert_eq!("all".parse::<Fp8Projections>().unwrap(), Fp8Projections::ALL);
        assert_eq!("none".parse::<Fp8Projections>().unwrap(), Fp8Projections::NONE);
        let mixed: Fp8Projections = "gdn-in,attn-o".parse().unwrap();
        assert_eq!(mixed, Fp8Projections { gdn_in: true, attn_o: true, ..Fp8Projections::NONE });
        assert_eq!(mixed.to_string(), "gdn-in,attn-o");
        assert_eq!("gdn-in,gdn-out,attn-in,attn-o".parse::<Fp8Projections>().unwrap().to_string(), "all");
        assert!("gdn-in,gdn-in".parse::<Fp8Projections>().is_err());
        assert!("lm-head".parse::<Fp8Projections>().is_err());
        assert!(mixed.selects(Qwen4Attention::Gdn, "w_in") && !mixed.selects(Qwen4Attention::Gdn, "w_out"));
        assert!(mixed.selects(Qwen4Attention::Full, "w_o") && !mixed.selects(Qwen4Attention::Full, "w_in"));
        assert_eq!(["gdn", "attn_projection", "attn_o"].map(|b| mixed.program_stem(b).unwrap()),
            ["gdn_w8in", "attn_projection", "attn_o_w8"]);
        assert_eq!(Fp8Projections::ALL.program_stem("gdn"), Some("gdn_w8"));
        assert_eq!(Fp8Projections { gdn_out: true, ..Fp8Projections::NONE }.program_stem("gdn"), Some("gdn_w8out"));
        for stem in ["gdn", "gdn_w8", "gdn_w8in", "gdn_w8out"] { assert_eq!(Fp8Projections::stem_base(stem), Some("gdn")); }
        assert_eq!(Fp8Projections::stem_base("index_topk"), None);
        // The checkpoint representation serializes to nothing in sealed shapes.
        assert!(Qwen4Representation::default().is_checkpoint());
        let json = serde_json::to_value(Qwen4Representation { fp8_projections: mixed, fp8_head: true }).unwrap();
        assert_eq!(serde_json::from_value::<Qwen4Representation>(json).unwrap().fp8_projections, mixed);
    }
}
