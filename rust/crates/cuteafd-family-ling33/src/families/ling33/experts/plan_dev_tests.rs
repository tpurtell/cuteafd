//! The plan against the card loader at every count of expert layers. About six minutes on the CPU.
use anyhow::Result;

#[test]
#[ignore = "dev-tier: every count of expert layers from 0 to 68 on the cards, at 16 and 64 decode rows (about 6 minutes)"]
fn the_plan_counts_what_a_card_binds_at_every_count_of_layers() -> Result<()> {
    super::tests::plan_against_cards(&(0..=68).collect::<Vec<_>>(), &[16, 64])
}
