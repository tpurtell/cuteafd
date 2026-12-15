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
}
