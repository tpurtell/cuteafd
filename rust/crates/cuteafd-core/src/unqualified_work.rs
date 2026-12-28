//! Reusable structured warning helper for feasible but not-yet-hardware-verified cells.
//!
//! Policy: never block feasible topologies, cluster/batch sizes, or combinations behind
//! hardcoded per-cell qualification allowlists when physical memory admission and kernel ABI
//! contracts already validate feasibility. Let feasible configurations proceed and emit a
//! structured, bot-detectable `[UNQUALIFIED_WORK]` warning via [`warn_unqualified_work`] so
//! automated bots can harvest and verify unmeasured cells.

/// Tracing target for all unqualified-work warnings (bot-filterable).
pub const UNQUALIFIED_WORK_TARGET: &str = "cuteafd::unqualified_work";

/// Structured marker field and log prefix for bot grepping (`[UNQUALIFIED_WORK]`).
pub const UNQUALIFIED_WORK_MARKER: &str = "UNQUALIFIED_WORK";

/// Structured `[UNQUALIFIED_WORK]` warning payload carried on admission and plan results so
/// callers emit the tracing event only after the selected placement is finalized (never during
/// speculative candidate evaluation loops or before live Spark commit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnqualifiedWorkWarning {
    pub area: &'static str,
    pub family: &'static str,
    pub cell: String,
    pub detail: &'static str,
}

impl UnqualifiedWorkWarning {
    pub fn new(
        area: &'static str,
        family: &'static str,
        cell: impl Into<String>,
        detail: &'static str,
    ) -> Self {
        Self {
            area,
            family,
            cell: cell.into(),
            detail,
        }
    }

    pub fn format(&self) -> String {
        format_unqualified_work(self.area, self.family, &self.cell, self.detail)
    }

    pub fn emit(&self) {
        warn_unqualified_work(self.area, self.family, &self.cell, self.detail);
    }
}

/// Formats a canonical bot-detectable `[UNQUALIFIED_WORK]` string so `PlanReport` notes/hints,
/// JSON fields, and tests share the exact log prefix without duplication.
pub fn format_unqualified_work(area: &str, family: &str, cell: &str, detail: &str) -> String {
    format!("[{UNQUALIFIED_WORK_MARKER}] area={area} family={family} cell={cell}: {detail}")
}

/// Emits a structured, bot-detectable `[UNQUALIFIED_WORK]` warning on target
/// [`UNQUALIFIED_WORK_TARGET`] (`cuteafd::unqualified_work`).
///
/// Invoke only on unverified cells so verified cells incur zero formatting or logging overhead.
pub fn warn_unqualified_work(area: &str, family: &str, cell: &str, detail: &str) {
    tracing::warn!(
        target: "cuteafd::unqualified_work",
        marker = UNQUALIFIED_WORK_MARKER,
        area,
        family,
        cell,
        detail,
        "[UNQUALIFIED_WORK] area={area} family={family} cell={cell}: {detail}"
    );
}

/// A hardware result a serving cell can have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Measurement {
    Fidelity,
    LosslessSpeculation,
    PrefixCache,
    Vision,
    /// The FITQ 2.0 slot INT8 decode kernel over the routed experts that run on the cards.
    SlotInt8DecodeOnCards,
    /// The same kernel over the routed experts that run on Sparks.
    SlotInt8DecodeOnSparks,
    /// The FITQ 2.0 slot INT8 prefill kernel over the routed experts that run on the cards.
    SlotInt8PrefillOnCards,
    /// The same kernel over the routed experts that run on Sparks.
    SlotInt8PrefillOnSparks,
}

impl Measurement {
    pub const fn area(self) -> &'static str {
        match self {
            Self::Fidelity => "fidelity",
            Self::LosslessSpeculation => "lossless_speculation",
            Self::PrefixCache => "prefix_cache",
            Self::Vision => "vision",
            Self::SlotInt8DecodeOnCards => "fitq2_slot_int8_decode_rtx",
            Self::SlotInt8DecodeOnSparks => "fitq2_slot_int8_decode_sparks",
            Self::SlotInt8PrefillOnCards => "fitq2_slot_int8_prefill_rtx",
            Self::SlotInt8PrefillOnSparks => "fitq2_slot_int8_prefill_sparks",
        }
    }

    const fn detail(self) -> &'static str {
        match self {
            Self::Fidelity => "output fidelity against the reference has not been measured with these settings",
            Self::LosslessSpeculation => "speculative output has not been compared with plain decoding on hardware with these settings",
            Self::PrefixCache => "prefix-cache restores have not been compared with a fresh prefill on hardware with these settings",
            Self::Vision => "image input has not been measured on hardware with these settings",
            Self::SlotInt8DecodeOnCards => "the FITQ 2.0 slot INT8 decode kernel has not run this family's routed experts on the cards (RTX)",
            Self::SlotInt8DecodeOnSparks => "the FITQ 2.0 slot INT8 decode kernel has not run this family's routed experts on Sparks",
            Self::SlotInt8PrefillOnCards => "the FITQ 2.0 slot INT8 prefill kernel has not run this family's routed experts on the cards (RTX)",
            Self::SlotInt8PrefillOnSparks => "the FITQ 2.0 slot INT8 prefill kernel has not run this family's routed experts on Sparks",
        }
    }
}

/// Cells with hardware results: the results, then each setting they depend on with the values
/// they cover. A setting that is not listed does not affect them.
#[derive(Debug)]
pub struct MeasuredCells(
    pub &'static [Measurement],
    pub &'static [(&'static str, &'static [&'static str])],
);

impl MeasuredCells {
    fn covers(&self, cell: &[(&'static str, String)]) -> bool {
        self.1.iter().all(|(key, values)| {
            cell.iter().any(|(name, value)| name == key && values.contains(&value.as_str()))
        })
    }
}

/// The name a measured row uses for a checkpoint, from its `quantization_config`: the method, or
/// for EXL3 the routed experts' codebook and bits (`fitqp` is FITQ format 2, `fitqp3` is format 3).
/// A missing method or bit count reads `unknown`, which no row names, so the cell warns.
pub fn checkpoint_label(quant: &serde_json::Value) -> String {
    match quant["quant_method"].as_str() {
        Some("exl3") => {
            let codebook = match quant["codebook"].as_str().unwrap_or("mcg") {
                "fitq" if quant["fitq_format"] == 2 => "fitqp",
                "fitq" if quant["fitq_format"] == 3 => "fitqp3",
                codebook => codebook,
            };
            // As a number: 4 and 4.0 both name k4.
            quant["bits"].as_f64().map_or_else(|| format!("{codebook}-unknown"), |bits| format!("{codebook}-k{bits}"))
        }
        Some(method) => method.into(),
        None => "unknown".into(),
    }
}

/// One warning for each of `wanted` that no row of `measured` covers. It never refuses:
/// the cell runs, and the warning says which result is missing.
pub fn unmeasured(
    family: &'static str,
    cell: &[(&'static str, String)],
    wanted: &[Measurement],
    measured: &[MeasuredCells],
) -> Vec<UnqualifiedWorkWarning> {
    let label = cell.iter().map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join("/");
    wanted
        .iter()
        .filter(|&&wanted| !measured.iter().any(|row| row.0.contains(&wanted) && row.covers(cell)))
        .map(|wanted| UnqualifiedWorkWarning::new(wanted.area(), family, label.clone(), wanted.detail()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    #[derive(Debug, Default)]
    struct CapturedEvent {
        target: String,
        level: Option<Level>,
        fields: BTreeMap<String, String>,
    }

    struct FieldRecorder<'a>(&'a mut BTreeMap<String, String>);

    impl Visit for FieldRecorder<'_> {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }

        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0
                .insert(field.name().to_owned(), format!("{value:?}"));
        }
    }

    struct CaptureSubscriber(Arc<Mutex<Vec<CapturedEvent>>>);

    impl Subscriber for CaptureSubscriber {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _span: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _span: &Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut fields = BTreeMap::new();
            event.record(&mut FieldRecorder(&mut fields));
            self.0
                .lock()
                .expect("capture lock")
                .push(CapturedEvent {
                    target: event.metadata().target().to_owned(),
                    level: Some(*event.metadata().level()),
                    fields,
                });
        }
        fn enter(&self, _span: &Id) {}
        fn exit(&self, _span: &Id) {}
    }

    #[test]
    fn warn_unqualified_work_emits_structured_bot_detectable_event() {
        assert_eq!(UNQUALIFIED_WORK_TARGET, "cuteafd::unqualified_work");
        assert_eq!(UNQUALIFIED_WORK_MARKER, "UNQUALIFIED_WORK");

        let events = Arc::new(Mutex::new(Vec::new()));
        let subscriber = CaptureSubscriber(Arc::clone(&events));
        crate::test_tracing::with_default(subscriber, || {
            warn_unqualified_work(
                "engram_placement",
                "deepseek_v41",
                "2xRTX+6xSpark/fp8",
                "ENGRAM_PLACEMENT=auto promoted to Spark on an unverified topology/cell; hardware verification pending",
            );
        });

        let captured = events.lock().expect("capture lock");
        assert_eq!(captured.len(), 1);
        let ev = &captured[0];
        assert_eq!(ev.target, UNQUALIFIED_WORK_TARGET);
        assert_eq!(ev.level, Some(Level::WARN));
        assert_eq!(ev.fields.get("marker").map(String::as_str), Some("UNQUALIFIED_WORK"));
        assert_eq!(ev.fields.get("area").map(String::as_str), Some("engram_placement"));
        assert_eq!(ev.fields.get("family").map(String::as_str), Some("deepseek_v41"));
        assert_eq!(ev.fields.get("cell").map(String::as_str), Some("2xRTX+6xSpark/fp8"));
        assert_eq!(
            ev.fields.get("detail").map(String::as_str),
            Some("ENGRAM_PLACEMENT=auto promoted to Spark on an unverified topology/cell; hardware verification pending")
        );
        let expected_msg = format_unqualified_work(
            "engram_placement",
            "deepseek_v41",
            "2xRTX+6xSpark/fp8",
            "ENGRAM_PLACEMENT=auto promoted to Spark on an unverified topology/cell; hardware verification pending",
        );
        assert_eq!(
            ev.fields.get("message").map(String::as_str),
            Some(expected_msg.as_str())
        );
        assert!(expected_msg.starts_with("[UNQUALIFIED_WORK] "));
        drop(captured);

        let warning = UnqualifiedWorkWarning::new(
            "engram_placement",
            "deepseek_v41",
            "2xRTX+6xSpark/fp8",
            "ENGRAM_PLACEMENT=auto promoted to Spark on an unverified topology/cell; hardware verification pending",
        );
        assert_eq!(warning.format(), expected_msg);
        crate::test_tracing::with_default(CaptureSubscriber(Arc::clone(&events)), || {
            warning.emit();
        });
        let captured = events.lock().expect("capture lock");
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[1].fields, captured[0].fields);
        assert_eq!(captured[1].target, UNQUALIFIED_WORK_TARGET);
        assert_eq!(captured[1].level, Some(Level::WARN));
    }

    #[test]
    fn a_checkpoint_is_named_by_what_its_config_states() {
        use serde_json::json;
        for (quant, label) in [
            (json!({"quant_method": "fp8"}), "fp8"),
            (json!({"quant_method": "mxfp4"}), "mxfp4"),
            (json!({"quant_method": "modelopt"}), "modelopt"),
            (json!({}), "unknown"),
            (serde_json::Value::Null, "unknown"),
            (json!({"quant_method": "exl3", "bits": 4}), "mcg-k4"),
            (json!({"quant_method": "exl3", "codebook": "mul1", "bits": 4.0}), "mul1-k4"),
            (json!({"quant_method": "exl3", "codebook": "fitq", "bits": 2.5}), "fitq-k2.5"),
            (json!({"quant_method": "exl3", "codebook": "fitq", "fitq_format": 2, "bits": 3}), "fitqp-k3"),
            (json!({"quant_method": "exl3", "codebook": "fitq", "fitq_format": 3, "bits": 2.5}), "fitqp3-k2.5"),
            (json!({"quant_method": "exl3", "codebook": "mul1"}), "mul1-unknown"),
        ] {
            assert_eq!(checkpoint_label(&quant), label, "{quant}");
        }
    }

    #[test]
    fn unmeasured_warns_once_for_each_result_no_row_covers() {
        const MEASURED: &[MeasuredCells] = &[
            MeasuredCells(&[Measurement::Fidelity], &[("checkpoint", &["fp8", "k4"])]),
            MeasuredCells(
                &[Measurement::LosslessSpeculation],
                &[("checkpoint", &["k4"]), ("layout", &["1xRTX+0xSpark"])],
            ),
        ];
        let cell = |layout: &str| [("checkpoint", "k4".to_owned()), ("layout", layout.to_owned())];
        let wanted = [Measurement::Fidelity, Measurement::LosslessSpeculation];
        assert!(unmeasured("test", &cell("1xRTX+0xSpark"), &wanted, MEASURED).is_empty());
        let warnings = unmeasured("test", &cell("2xRTX+0xSpark"), &wanted, MEASURED);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].format().starts_with(
            "[UNQUALIFIED_WORK] area=lossless_speculation family=test cell=checkpoint=k4/layout=2xRTX+0xSpark: "
        ));
        assert_eq!(unmeasured("test", &cell("1xRTX+0xSpark"), &[Measurement::PrefixCache], MEASURED).len(), 1);
    }

    /// The slot INT8 decode and prefill kernels warn for each place they run a family's experts, and a row that
    /// names one of them and no setting ends that warning in every cell.
    #[test]
    fn slot_int8_kernels_warn_by_place_until_a_row_names_them() {
        let cell = [("layout", "2xRTX+2xSpark".to_owned())];
        const DECODE: &[Measurement] = &[Measurement::SlotInt8DecodeOnCards, Measurement::SlotInt8DecodeOnSparks];
        const PREFILL: &[Measurement] = &[Measurement::SlotInt8PrefillOnCards, Measurement::SlotInt8PrefillOnSparks];
        for (kernel, wanted) in [("decode", DECODE), ("prefill", PREFILL)] {
            let areas = [format!("fitq2_slot_int8_{kernel}_rtx"), format!("fitq2_slot_int8_{kernel}_sparks")];
            let warnings = unmeasured("test", &cell, wanted, &[]);
            assert_eq!(warnings.iter().map(|w| w.area).collect::<Vec<_>>(), areas);
            assert!(warnings.iter().all(|w| w.detail.contains(&format!("slot INT8 {kernel} kernel"))));
            assert!(warnings[0].detail.ends_with("on the cards (RTX)") && warnings[1].detail.ends_with("on Sparks"));
            let cards = [MeasuredCells(&wanted[..1], &[])];
            let left = unmeasured("test", &cell, wanted, &cards);
            assert_eq!(left.iter().map(|w| w.area).collect::<Vec<_>>(), areas[1..]);
            let both = [MeasuredCells(wanted, &[])];
            assert!(unmeasured("test", &cell, wanted, &both).is_empty());
        }
    }
}
