//! The plan of the first real start, written out for the hardware run: two RTX cards, no Sparks, every expert layer on
//! the cards.
use anyhow::{Context, Result};
use cuteafd_loader_ling33::families::ling33::testing;
use cuteafd_loader_plan::plan::{layout::LayoutOptions, testing::SimulatedHost, ExpertPlacement, Family, MediaMode, PlanInput, PlanOptions};
use std::{fmt::Write as _, path::PathBuf};

/// `LING33_FIRST_START=<file> cargo test -p cuteafd-family-ling33 first_start -- --ignored`. With `LING33_PACKAGE` (a
/// snapshot) and `LING33_PROGRAMS` (the build's `PROGRAMS.json`) it plans that package; without them the loader's
/// package of official names and sizes with 2 bpw experts and no data.
#[test]
#[ignore = "dev-tier: writes the planned memory per card of the first start to LING33_FIRST_START"]
fn first_start_plan() -> Result<()> {
    static FAMILIES: [&'static dyn Family; 1] = [&cuteafd_loader_ling33::plan::Ling33];
    let out = PathBuf::from(std::env::var("LING33_FIRST_START").context("LING33_FIRST_START names the file to write")?);
    let dir = tempfile::tempdir()?;
    let (package, programs, source) = match (std::env::var_os("LING33_PACKAGE"), std::env::var_os("LING33_PROGRAMS")) {
        (Some(package), Some(programs)) => (PathBuf::from(&package), PathBuf::from(programs), format!("{}", PathBuf::from(&package).display())),
        _ => (dir.path().to_owned(), testing::write_planner_inputs(dir.path(), testing::full_dense_ladder_code, testing::expert_code_2bpw),
            "the loader's test package: official names and sizes, 2 bpw experts, no data".to_owned()),
    };
    let host = SimulatedHost::raptor();
    let report = PlanInput::open_with_families(&package, &FAMILIES)?.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(0),
        vision: MediaMode::Off,
        layout: Some(LayoutOptions { host_memory: Some(host.host_ram), rtx_bytes: vec![host.gpu_bytes; 2],
            workspace_manifest: Some(programs), ..Default::default() }),
        ..Default::default()
    })?;
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let mut text = format!("Ling-3.3-flash, planned first start: 2 RTX, no Sparks, vision off, every other option at its default\n\
        package: {source}\nfits: {}, supported: {}, decode rows: {}\n", report.fits, report.placement_supported, report.decode_rows);
    if let Some(placement) = &report.solver_placement { writeln!(text, "expert layers on the cards: {}", placement.onboard_layers)?; }
    for hint in &report.hints { writeln!(text, "hint: {} ({})", hint.what, hint.how)?; }
    let layout = report.memory_layout.as_ref().context("the plan has no memory layout")?;
    writeln!(text, "pool tokens: {}", layout.pool_tokens)?;
    for note in &layout.notes { writeln!(text, "note: {note}")?; }
    for device in &layout.devices {
        let used = device.used_bytes();
        writeln!(text, "\n{}: {used} of {} bytes ({:.2} of {:.2} GiB), {} left, records for {} tokens", device.name(),
            device.capacity_bytes, gib(used), gib(device.capacity_bytes), device.capacity_bytes.saturating_sub(used), device.kv_tokens)?;
        let mut categories = std::collections::BTreeMap::<String, u64>::new();
        // Owners of one kind, such as the driver's page tables of every pinned buffer, on one line.
        let mut owners = std::collections::BTreeMap::<(String, &str), (usize, u64)>::new();
        for item in &device.items {
            let category = format!("{:?}", item.category);
            *categories.entry(category.clone()).or_default() += item.bytes;
            let owner = owners.entry((category, &item.group)).or_default();
            *owner = (owner.0 + 1, owner.1 + item.bytes);
        }
        for (category, bytes) in &categories { writeln!(text, "  {category:<12} {bytes:>14} bytes  {:>8.3} GiB", gib(*bytes))?; }
        for ((category, group), (count, bytes)) in &owners {
            writeln!(text, "    {category:<10} {bytes:>14}  {group}{}", if *count > 1 { format!(" ({count} owners)") } else { String::new() })?;
        }
    }
    std::fs::write(&out, text).with_context(|| format!("writing {}", out.display()))?;
    assert!(report.fits && report.placement_supported, "the first start does not fit: {:?}", report.hints);
    Ok(())
}
