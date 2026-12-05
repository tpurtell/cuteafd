//! Attention quality tiers, independent of weights and KV storage.

/// Attention quality tier; implementations need not use the tier name's operand type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AttentionPrecision {
    #[default]
    Bf16,
    Fp8,
}

impl AttentionPrecision {
    pub const fn name(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::Fp8 => "fp8" }
    }
}

impl std::fmt::Display for AttentionPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.name()) }
}

/// Accept only the shared AOT sparse MLA ABI, not unrelated
/// programs which also use BF16/FP8 in their names.
/// Preserves an optional trailing `_live` suffix (`*_m{rows}_bf16_live` -> `*_m{rows}_live`).
pub fn sparse_mla_precision_stem(name: &str) -> Option<(std::borrow::Cow<'_, str>, AttentionPrecision)> {
    let (base, live) = name.strip_suffix("_live").map_or((name, false), |base| (base, true));
    let (base_stem, precision) = base.strip_suffix("_bf16").map_or((base, AttentionPrecision::Fp8),
        |stem| (stem, AttentionPrecision::Bf16));
    let (family, suffix) = base_stem.split_once("_sparse_mla_")?;
    let (kind, rows) = suffix.rsplit_once("_m")?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|x| x.is_ascii_digit());
    if !digits(rows) { return None; }
    let partial = kind.strip_prefix("partial_h").or_else(|| kind.strip_prefix("nope_partial_h"));
    let supported = if let Some(shape) = partial {
        let (heads, splits) = shape.split_once("_s")?;
        digits(heads) && digits(splits) && match family {
            "ml4" => true,
            "glm" | "glmf" | "dsv4f" | "dsv4p" => kind.starts_with("partial_h"),
            _ => false,
        }
    } else { match family {
        "glm" | "glm2" | "glmf" | "glmf2" => kind == "decode",
        "ml4" | "ml42" => matches!(kind, "decode" | "prefill" | "nope_decode" | "nope_prefill"),
        "dsv4f" | "dsv4f2" | "dsv4p" | "dsv4p2" => matches!(kind,
            "decode_win" | "decode_c4" | "decode_c128" | "prefill_win" | "prefill_c4" | "prefill_c128"),
        _ => false,
    }};
    if !supported { return None; }
    let stem = match (live, precision) {
        (false, _) => std::borrow::Cow::Borrowed(base_stem),
        (true, AttentionPrecision::Fp8) => std::borrow::Cow::Borrowed(name),
        (true, AttentionPrecision::Bf16) => std::borrow::Cow::Owned(format!("{base_stem}_live")),
    };
    Some((stem, precision))
}

/// Export name of the BF16 arithmetic alternate for logical sparse MLA stem `stem`.
/// Preserves a trailing `_live` suffix (`*_m{rows}_live` -> `*_m{rows}_bf16_live`).
pub fn sparse_mla_bf16_export(stem: &str) -> String {
    match stem.strip_suffix("_live") {
        Some(base) => format!("{base}_bf16_live"),
        None => format!("{stem}_bf16"),
    }
}

/// Present the selected entry under its logical name for scratch and code
/// admission. Older planning-only inventories retain their estimates; serving
/// requires the exact selected symbol before allocating its owners.
pub fn select_sparse_mla_manifest(manifest: &mut serde_json::Value, precision: AttentionPrecision) {
    let Some(entries) = manifest["programs"].as_array_mut() else { return; };
    let alternatives: std::collections::HashSet<_> = entries.iter().filter_map(|p| {
        let (stem, mode) = sparse_mla_precision_stem(p["name"].as_str()?)?;
        (mode == AttentionPrecision::Bf16).then(|| stem.into_owned())
    }).collect();
    entries.retain_mut(|entry| {
        let Some((stem, mode)) = entry["name"].as_str().and_then(sparse_mla_precision_stem) else { return true; };
        match (precision, mode) {
            (AttentionPrecision::Bf16, AttentionPrecision::Bf16) => { entry["name"] = stem.into_owned().into(); true },
            (AttentionPrecision::Bf16, AttentionPrecision::Fp8) => {
                !alternatives.contains(stem.as_ref())
                    && stem.strip_suffix("_live").is_none_or(|base| !alternatives.contains(base))
            }
            (AttentionPrecision::Fp8, _) => mode == precision,
        }
    });
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0:?}: expected bf16 or fp8")]
pub struct AttentionPrecisionError(String);

impl std::str::FromStr for AttentionPrecision {
    type Err = AttentionPrecisionError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            other => Err(AttentionPrecisionError(other.into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_selects_code_and_scratch_under_the_same_logical_name() {
        let base = "glm_sparse_mla_decode_m64";
        let original = serde_json::json!({"programs": [
            {"name": base, "scratch": 12},
            {"name": "glm_sparse_mla_decode_m64_bf16", "scratch": 34},
            {"name": "ml4_sparse_mla_nope_partial_h0_s1_m64", "scratch": 56},
            {"name": "ml4_sparse_mla_nope_partial_h0_s1_m64_bf16", "scratch": 78},
        ]});
        for (mode, bytes) in [(AttentionPrecision::Bf16, 34), (AttentionPrecision::Fp8, 12)] {
            let mut manifest = original.clone();
            select_sparse_mla_manifest(&mut manifest, mode);
            let programs = manifest["programs"].as_array().unwrap();
            assert_eq!(programs.len(), 2);
            assert_eq!(programs.iter().find(|p| p["name"] == base).unwrap()["scratch"], bytes);
            let partial_bytes = if mode == AttentionPrecision::Bf16 { 78 } else { 56 };
            assert_eq!(programs.iter().find(|p| p["name"] == "ml4_sparse_mla_nope_partial_h0_s1_m64").unwrap()["scratch"], partial_bytes);
        }
    }

    #[test]
    fn shared_default_never_depends_on_checkpoint_format() {
        assert_eq!(AttentionPrecision::default(), AttentionPrecision::Bf16);
        for mode in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            assert_eq!(mode.to_string().parse(), Ok(mode));
            assert_eq!(serde_json::to_string(&mode).unwrap(), format!("\"{mode}\""));
        }
        for removed in ["auto", "", "BF16", "bf16-qk/fp8-pv"] {
            assert!(removed.parse::<AttentionPrecision>().is_err(), "{removed}");
        }
    }

    #[test]
    fn live_sparse_mla_programs_pair_fp8_and_bf16_identically_to_non_live() {
        for base in [
            "glmf_sparse_mla_decode_m64",
            "glmf_sparse_mla_decode_m128",
            "glmf2_sparse_mla_decode_m64",
            "glmf_sparse_mla_partial_h0_s4_m64",
        ] {
            let live = format!("{base}_live");
            let bf16_live = format!("{base}_bf16_live");
            assert_eq!(sparse_mla_bf16_export(base), format!("{base}_bf16"));
            assert_eq!(sparse_mla_bf16_export(&live), bf16_live);
            assert_eq!(sparse_mla_precision_stem(&live), Some((std::borrow::Cow::Borrowed(live.as_str()), AttentionPrecision::Fp8)));
            assert_eq!(sparse_mla_precision_stem(&bf16_live), Some((std::borrow::Cow::Owned(live.clone()), AttentionPrecision::Bf16)));
        }
        for rejected in [
            "glmf_sparse_mla_decode_m64_live_bf16",
            "glmf_sparse_mla_decode_m64_live_live",
            "glmf_sparse_mla_decode_kvi8_m64_live",
            "glmf_sparse_mla_decode_kvbf16_m64_live",
            "glmf_sparse_mla_decode_kvi4_m64_live",
            "glmf_sparse_mla_decode_kvi8_m64_bf16_live",
            "glmf_mla_producer_m64_live",
        ] {
            assert_eq!(sparse_mla_precision_stem(rejected), None, "{rejected}");
        }
        let paired = serde_json::json!({"programs": [
            {"name": "glmf_sparse_mla_decode_m64", "scratch": 10},
            {"name": "glmf_sparse_mla_decode_m64_bf16", "scratch": 20},
            {"name": "glmf_sparse_mla_decode_m64_live", "scratch": 30},
            {"name": "glmf_sparse_mla_decode_m64_bf16_live", "scratch": 40},
            {"name": "glmf2_sparse_mla_decode_m64_live", "scratch": 50},
            {"name": "glmf2_sparse_mla_decode_m64_bf16_live", "scratch": 60},
        ]});
        for (mode, base_s, live_s, split_s) in [(AttentionPrecision::Bf16, 20, 40, 60), (AttentionPrecision::Fp8, 10, 30, 50)] {
            let mut manifest = paired.clone();
            select_sparse_mla_manifest(&mut manifest, mode);
            let programs = manifest["programs"].as_array().unwrap();
            assert_eq!(programs.len(), 3, "{mode}");
            assert_eq!(programs.iter().find(|p| p["name"] == "glmf_sparse_mla_decode_m64").unwrap()["scratch"], base_s);
            assert_eq!(programs.iter().find(|p| p["name"] == "glmf_sparse_mla_decode_m64_live").unwrap()["scratch"], live_s);
            assert_eq!(programs.iter().find(|p| p["name"] == "glmf2_sparse_mla_decode_m64_live").unwrap()["scratch"], split_s);
        }
        // Never leave an FP8 `*_live` entry behind when the non-live base moved to BF16 without a `_bf16_live` partner.
        let mut mismatched = serde_json::json!({"programs": [
            {"name": "glmf_sparse_mla_decode_m64", "scratch": 10},
            {"name": "glmf_sparse_mla_decode_m64_bf16", "scratch": 20},
            {"name": "glmf_sparse_mla_decode_m64_live", "scratch": 30},
        ]});
        select_sparse_mla_manifest(&mut mismatched, AttentionPrecision::Bf16);
        let programs = mismatched["programs"].as_array().unwrap();
        assert_eq!(programs.len(), 1);
        assert_eq!(programs[0]["name"], "glmf_sparse_mla_decode_m64");
        assert_eq!(programs[0]["scratch"], 20);
    }
}
