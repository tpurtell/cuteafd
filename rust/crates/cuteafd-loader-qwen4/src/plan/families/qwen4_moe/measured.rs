//! What has been measured on hardware for Qwen4 MoE. Every feasible cell runs; one without a
//! result warns and names it. A new result is a new value or row here.
use cuteafd_core::unqualified_work::{checkpoint_label, unmeasured, MeasuredCells, Measurement, UnqualifiedWorkWarning};
use cuteafd_core::GqaRowServingLayout;
use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::fitq_decode, plan::fitq_prefill};

const CHECKPOINT: &str = "checkpoint";
const CORE: &str = "core";
const LAYOUT: &str = "layout";
const SPECULATOR: &str = "speculator";
const KV: &str = "kv";
const FITQ_PREFILL: &str = "exl3-prefill";
const FITQ_DECODE: &str = "exl3-decode";

const R1: &str = "1xRTX+0xSpark";
const R2: &str = "2xRTX+0xSpark";
const R1S1: &str = "1xRTX+1xSpark";
const R1S2: &str = "1xRTX+2xSpark";
const R1S4: &str = "1xRTX+4xSpark";
const ALL_CORES: &[&str] = &["original", "k8-compact", "k6-compact", "fp8-compact"];

const FIDELITY: &[Measurement] = &[Measurement::Fidelity];
/// The ten-prompt set: speculative tokens equal plain decoding's.
const LOSSLESS: &[Measurement] = &[Measurement::LosslessSpeculation];
/// Restored rows are byte-identical to the saved ones.
const PREFIX: &[Measurement] = &[Measurement::PrefixCache];

const MEASURED: &[MeasuredCells] = &[
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fp8"]), (LAYOUT, &[R1, R2]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fp8"]), (LAYOUT, &[R1]), (KV, &["i4m", "i4mr"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["mcg-k4", "mul1-k4"]), (CORE, ALL_CORES), (LAYOUT, &[R1]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["mcg-k4", "mul1-k4"]), (CORE, &["original", "k6-compact"]), (LAYOUT, &[R2]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["mcg-k4"]), (CORE, &["original"]), (LAYOUT, &[R1S1, R1S2, R1S4]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R2]), (KV, &["fp8"]), (FITQ_PREFILL, &["int8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1, R2, R1S1, R1S2, R1S4]), (KV, &["fp8"]), (FITQ_PREFILL, &["exact"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k8-compact"]), (LAYOUT, &[R1]), (KV, &["fp8"]), (FITQ_PREFILL, &["int8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1S4]), (KV, &["fp8"]), (FITQ_PREFILL, &["int8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["mcg-k2", "mul1-k2", "mul1-k3"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["mul1-k2"]), (CORE, &["k6-compact"]), (LAYOUT, &[R2]), (KV, &["fp8"])]),
    MeasuredCells(FIDELITY, &[(CHECKPOINT, &["mul1-k2", "mul1-k3"]), (CORE, &["original"]), (LAYOUT, &[R1]), (KV, &["fp8"])]),
    MeasuredCells(LOSSLESS, &[(CHECKPOINT, &["fp8"]), (LAYOUT, &[R1, R2, R1S1, "1xRTX+6xSpark"]), (SPECULATOR, &["dflash2"]), (KV, &["fp8"])]),
    MeasuredCells(LOSSLESS, &[(CHECKPOINT, &["fp8"]), (LAYOUT, &[R1, R2]), (SPECULATOR, &["dflash2"]), (KV, &["i4mr"])]),
    MeasuredCells(LOSSLESS, &[
        (CHECKPOINT, &["fp8"]),
        (LAYOUT, &[R1, R2, R1S1, R1S2, "1xRTX+3xSpark", R1S4, "1xRTX+5xSpark", "1xRTX+6xSpark"]),
        (SPECULATOR, &["mtp"]),
        (KV, &["fp8"]),
    ]),
    MeasuredCells(LOSSLESS, &[(CHECKPOINT, &["mcg-k4", "mul1-k4"]), (CORE, ALL_CORES), (LAYOUT, &[R1]), (SPECULATOR, &["dflash2"]), (KV, &["fp8"])]),
    MeasuredCells(LOSSLESS, &[(CHECKPOINT, &["mcg-k4", "mul1-k4"]), (CORE, &["original"]), (LAYOUT, &[R2]), (SPECULATOR, &["dflash2"]), (KV, &["fp8"])]),
    MeasuredCells(LOSSLESS, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1]), (SPECULATOR, &["dflash2"]), (KV, &["fp8"])]),
    MeasuredCells(LOSSLESS, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R2]), (SPECULATOR, &["dflash2"]), (KV, &["fp8"])]),
    MeasuredCells(PREFIX, &[(CHECKPOINT, &["fp8"]), (LAYOUT, &[R1, R2]), (KV, &["fp8"])]),
    MeasuredCells(PREFIX, &[(CHECKPOINT, &["mcg-k4", "mul1-k4"]), (CORE, ALL_CORES), (LAYOUT, &[R1]), (KV, &["fp8"])]),
    MeasuredCells(PREFIX, &[(CHECKPOINT, &["mcg-k4", "mul1-k4"]), (CORE, &["original"]), (LAYOUT, &[R2]), (KV, &["fp8"])]),
    MeasuredCells(PREFIX, &[(CHECKPOINT, &["mul1-k2", "mul1-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1, R2]), (KV, &["fp8"])]),
    MeasuredCells(PREFIX, &[(CHECKPOINT, &["mul1-k3", "fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R1]), (KV, &["fp8"])]),
    MeasuredCells(PREFIX, &[(CHECKPOINT, &["fitqp-k4"]), (CORE, &["k6-compact"]), (LAYOUT, &[R2]), (KV, &["fp8"])]),
];

/// The settings a Qwen4 MoE result depends on.
#[derive(Debug, Clone, Copy)]
pub struct ServingCell<'a> {
    /// The checkpoint's `config.json`.
    pub config: &'a serde_json::Value,
    pub core: CoreView,
    pub rtx: usize,
    pub sparks: usize,
    /// `off`, `dflash2` or `mtp`.
    pub speculator: &'static str,
    pub kv: GqaRowServingLayout,
    pub fitq_prefill: fitq_prefill::Policy,
    pub fitq_decode: fitq_decode::Decode,
    pub vision: bool,
}

impl ServingCell<'_> {
    fn settings(&self) -> Vec<(&'static str, String)> {
        let checkpoint = checkpoint_label(&self.config["quantization_config"]);
        let fitq = checkpoint.starts_with("fitq");
        let mut settings = vec![(CHECKPOINT, checkpoint), (CORE, self.core.name().into()),
            (LAYOUT, format!("{}xRTX+{}xSpark", self.rtx, self.sparks)),
            (SPECULATOR, self.speculator.into()), (KV, self.kv.label().into())];
        if fitq {
            settings.push((FITQ_PREFILL, self.fitq_prefill.to_string()));
        }
        if self.fitq_decode.int8() {
            settings.push((FITQ_DECODE, self.fitq_decode.to_string()));
        }
        settings
    }

    /// Only admitted MUL1 owners can change a measured A16 cell. In particular, a plain
    /// INT8 request on the original view runs just the routed programs.
    pub fn unmeasured_for_execution(&self, exec: &crate::placement::families::qwen4::moe_plan::MoeExecution,
        request: fitq_prefill::Request) -> Vec<UnqualifiedWorkWarning> {
        use cuteafd_loader_placement::formats::mul1_prefill::Precision;
        let core = exec.compact.iter().flat_map(|core| &core.ranks)
            .any(|rank| rank.projections[1].mul1().is_some_and(|owner| owner.precision == Precision::A8));
        let mul1 = fitq_prefill::declared_codebook(self.config) == Some(cuteafd_loader_io::Exl3Codebook::Mul1);
        // Qwen4 RTX MUL1 auto stays A16. Spark auto can select INT8 independently when the package ships it.
        let rtx = mul1 && !exec.onboard_layers.is_empty() && request.routed() == fitq_prefill::Request::Int8;
        let spark = mul1 && exec.exl3_spark.iter().any(|rank| rank.fitq_prefill == fitq_prefill::Policy::Int8);
        self.unmeasured_with_mul1(core, rtx, spark)
    }

    /// One warning for each result this cell has none of.
    pub fn unmeasured(&self) -> Vec<UnqualifiedWorkWarning> {
        self.unmeasured_with_mul1(false, false, false)
    }

    fn unmeasured_with_mul1(&self, core_int8: bool, rtx_int8: bool, spark_int8: bool) -> Vec<UnqualifiedWorkWarning> {
        let mut wanted = vec![Measurement::Fidelity, Measurement::PrefixCache];
        if self.speculator != "off" {
            wanted.push(Measurement::LosslessSpeculation);
        }
        if self.vision {
            wanted.push(Measurement::Vision);
        }
        let mut settings = self.settings();
        if core_int8 { settings.push(("mul1-core-prefill", "int8".into())); }
        if rtx_int8 { settings.push(("mul1-rtx-prefill", "int8".into())); }
        if spark_int8 { settings.push(("mul1-spark-prefill", "int8".into())); }
        // Every row was measured with 16-bit decode and every MUL1 row with 16-bit prefill.
        let measured = if self.fitq_decode.int8() || core_int8 || rtx_int8 || spark_int8 { &[] } else { MEASURED };
        unmeasured("qwen4_moe", &settings, &wanted, measured)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::PhysicalKvLayout as _;
    use serde_json::{json, Value};

    fn areas(config: &Value, core: CoreView, (rtx, sparks): (usize, usize), speculator: &'static str) -> Vec<&'static str> {
        ServingCell { config, core, rtx, sparks, speculator, kv: GqaRowServingLayout::Fp8,
            fitq_prefill: fitq_prefill::Policy::Int8, fitq_decode: fitq_decode::Decode::EXACT, vision: false }.unmeasured().iter().map(|w| w.area).collect()
    }

    fn exl3(codebook: &str, bits: u32, format: Option<u32>) -> Value {
        let mut config = json!({"quantization_config": {"quant_method": "exl3", "codebook": codebook, "bits": bits}});
        if let Some(format) = format { config["quantization_config"]["fitq_format"] = json!(format); }
        config
    }

    #[test]
    fn measured_cells_are_silent_and_others_name_the_missing_result() {
        let fp8 = json!({"quantization_config": {"quant_method": "fp8"}});
        assert!(areas(&fp8, CoreView::Original, (1, 0), "dflash2").is_empty());
        assert!(areas(&fp8, CoreView::Original, (2, 0), "mtp").is_empty());
        assert_eq!(areas(&fp8, CoreView::Original, (1, 1), "mtp"), ["fidelity", "prefix_cache"]);
        let mul1 = exl3("mul1", 4, None);
        assert!(areas(&mul1, CoreView::K6Compact, (1, 0), "dflash2").is_empty());
        assert_eq!(areas(&mul1, CoreView::K6Compact, (2, 0), "dflash2"), ["lossless_speculation"]);
        assert!(areas(&mul1, CoreView::K6Compact, (2, 0), "off").is_empty());
    }

    #[test]
    fn mul1_int8_prefill_does_not_inherit_exact_measurements() {
        let config = exl3("mul1", 4, None);
        let cell = ServingCell { config: &config, core: CoreView::K6Compact, rtx: 1, sparks: 0, speculator: "dflash2",
            kv: GqaRowServingLayout::Fp8, fitq_prefill: fitq_prefill::Policy::Int8,
            fitq_decode: fitq_decode::Decode::EXACT, vision: false };
        assert!(cell.unmeasured_with_mul1(false, false, false).is_empty());
        for (core, rtx, spark) in [(true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
            let warnings = cell.unmeasured_with_mul1(core, rtx, spark);
            assert_eq!(warnings.iter().map(|w| w.area).collect::<Vec<_>>(),
                ["fidelity", "prefix_cache", "lossless_speculation"]);
            for warning in warnings {
                assert_eq!(warning.cell.contains("mul1-core-prefill=int8"), core);
                assert_eq!(warning.cell.contains("mul1-rtx-prefill=int8"), rtx);
                assert_eq!(warning.cell.contains("mul1-spark-prefill=int8"), spark);
            }
        }
    }

    #[test]
    fn retired_flat_fitq_never_inherits_a_fitqp_measurement() {
        let (flat, fitqp) = (exl3("fitq", 4, None), exl3("fitq", 4, Some(2)));
        assert_eq!(areas(&flat, CoreView::K6Compact, (1, 0), "dflash2"), ["fidelity", "prefix_cache", "lossless_speculation"]);
        assert!(areas(&fitqp, CoreView::K6Compact, (1, 0), "dflash2").is_empty());
    }

    #[test]
    fn int8_decode_inherits_no_result_measured_at_16_bits() {
        use fitq_prefill::Policy::{Exact, Int8};
        let config = exl3("fitq", 4, Some(2));
        for (core, routed) in [(Exact, Exact), (Int8, Exact), (Exact, Int8), (Int8, Int8)] {
            let decode = fitq_decode::Decode { core, routed };
            let warnings = ServingCell { config: &config, core: CoreView::K6Compact, rtx: 1, sparks: 0, speculator: "dflash2",
                kv: GqaRowServingLayout::Fp8, fitq_prefill: Int8, fitq_decode: decode, vision: false }.unmeasured();
            assert_eq!(warnings.len(), if decode.int8() { 3 } else { 0 }, "{decode}");
        }
    }

    #[test]
    fn fitqp_int8_fidelity_covers_only_the_layouts_that_ran() {
        let missing = |bits, layout| areas(&exl3("fitq", bits, Some(2)), CoreView::K6Compact, layout, "off");
        for (bits, layout) in [(4, (1, 4))] {
            assert_eq!(missing(bits, layout), ["prefix_cache"], "K{bits} {layout:?}");
        }
        for (bits, layout) in [(4, (1, 2)), (3, (1, 2)), (3, (1, 4)), (2, (2, 0)), (2, (1, 4))] {
            assert_eq!(missing(bits, layout), ["fidelity", "prefix_cache"], "K{bits} {layout:?}");
        }
    }

    #[test]
    fn a_config_that_names_no_measured_checkpoint_warns() {
        let areas = |config: Value| areas(&config, CoreView::Original, (1, 0), "dflash2");
        let mut k4 = exl3("mul1", 4, None);
        k4["quantization_config"]["bits"] = json!(4.0);
        assert!(areas(k4.clone()).is_empty());
        k4["quantization_config"].as_object_mut().unwrap().remove("bits");
        for config in [k4, json!({}), json!({"quantization_config": {"quant_method": "modelopt"}})] {
            assert_eq!(areas(config.clone()), ["fidelity", "prefix_cache", "lossless_speculation"], "{config}");
        }
    }

    /// A misspelled key or value would silently never match.
    #[test]
    fn every_row_uses_settings_a_cell_can_have() {
        for row in MEASURED {
            for (key, values) in row.1 {
                for value in *values {
                    let known = match *key {
                        CHECKPOINT => *value == "fp8" || value.split_once("-k").is_some_and(|(codebook, bits)|
                            ["mcg", "mul1", "fitqp"].contains(&codebook) && bits.parse::<u32>().is_ok()),
                        CORE => ALL_CORES.contains(value),
                        LAYOUT => value.strip_suffix("xSpark").and_then(|v| v.split_once("xRTX+"))
                            .is_some_and(|(rtx, sparks)| ["1", "2"].contains(&rtx) && sparks.parse::<usize>().is_ok_and(|n| n <= 8)),
                        SPECULATOR => ["dflash2", "mtp"].contains(value),
                        KV => GqaRowServingLayout::ALL.iter().chain(GqaRowServingLayout::BMS).any(|kv| kv.label() == *value),
                        FITQ_PREFILL => ["int8", "exact"].contains(value),
                        _ => false,
                    };
                    assert!(known, "{key}={value}");
                }
            }
        }
    }
}
