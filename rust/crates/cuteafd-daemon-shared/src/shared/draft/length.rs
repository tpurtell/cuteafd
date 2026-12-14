//! One draft configuration for every family and speculator.
use cuteafd_core::DraftControl;

/// `DRAFT_POLICY`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DraftPolicyChoice {
    /// Keep the leading drafts while their calibrated product stays above 0.3, plus one explore.
    #[default]
    History,
    /// `history` with each round's cut set from the online ratio of non-row time per
    /// request to per-row time (`cuteafd_core::clamped`).
    Clamped,
    /// Verify no drafts.
    Off,
}

#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub struct DraftLength {
    /// Verify this many drafts every round, capped by the drafter's native block and the
    /// step's row budget: a fixed width for measurement. Unset follows `--draft-policy`.
    #[arg(long, env = "DRAFT_LENGTH", global = true, value_parser = parse)]
    pub draft_length: Option<usize>,
    /// How many drafts each request verifies.
    #[arg(long, global = true, value_enum, default_value_t)]
    pub draft_policy: DraftPolicyChoice,
    /// Zero preserves native attention; positive values bound shared draft context.
    #[arg(long, global = true, default_value_t = 0)]
    pub draft_context_window: usize,
}

pub fn parse(value: &str) -> Result<usize, String> {
    value.parse::<usize>().ok().filter(|&n| n > 0)
        .ok_or_else(|| "draft length must be a positive integer".into())
}

impl DraftLength {
    pub fn report_inactive(self, active: bool) {
        if !active {
            if let Some(length) = self.draft_length {
                tracing::info!("DRAFT_LENGTH={length} ignored: no speculator");
            }
            cuteafd_bench::context::set_resolved("draft-mode", "no speculation");
        }
    }

    /// A fixed width wins over the policy; it is a measurement override.
    pub fn control(self) -> DraftControl {
        match (self.draft_length, self.draft_policy) {
            (Some(length), _) => DraftControl::Fixed(length),
            (None, DraftPolicyChoice::History | DraftPolicyChoice::Clamped) => DraftControl::History,
            (None, DraftPolicyChoice::Off) => DraftControl::Off,
        }
    }

    /// The keep cut each `history` round uses.
    pub fn cut_rule(self) -> cuteafd_core::CutRule {
        match (self.draft_length, self.draft_policy) {
            (None, DraftPolicyChoice::Clamped) => cuteafd_core::CutRule::Clamped,
            _ => cuteafd_core::CutRule::Fixed,
        }
    }

    /// The most drafts a round verifies from a drafter whose native block is `native`.
    pub fn effective(self, native: usize) -> usize {
        match self.control() {
            DraftControl::History => native,
            DraftControl::Fixed(length) => length.min(native),
            DraftControl::Off => 0,
        }
    }

    /// Drafts a round may verify for a request whose anchor sits at `position`, after the
    /// policy cut. Over BMS KV pages (`bms`) no verify window crosses a page end (RFC #402 C5:
    /// at most `63 - position % 64`), so every verify row sees the pages plain decode sees at
    /// its position; other caches are not clamped.
    pub fn page_clamp(bms: bool, position: usize) -> usize {
        if bms { cuteafd_core::max_verify_drafts(position) } else { usize::MAX }
    }

    /// The card's draft mode.
    pub fn label(self, native: usize) -> String {
        match self.control() {
            DraftControl::History if self.cut_rule() == cuteafd_core::CutRule::Clamped => "clamped".into(),
            DraftControl::History => "adaptive".into(),
            DraftControl::Fixed(_) => format!("fixed {}", self.effective(native)),
            DraftControl::Off => "no speculation".into(),
        }
    }
}

