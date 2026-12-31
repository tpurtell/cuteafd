//! Explicit maintenance of one architecture-specific local AOT cache.
#[cfg(not(target_os = "linux"))]
fn main() -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "local AOT cache maintenance requires Linux",
    ))
}

#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    use cuteafd_core::aot_gc::{collect, GcMode, DEFAULT_CAP_BYTES};
    use std::{env, io, path::Path};
    let usage = || {
        io::Error::other(
        "usage: cuteafd-aot-cache-gc --dry-run|--apply L1 [CAP_BYTES] (published groups and entries combined, default 20 GiB, minimum age 24 hours, also sweeps abandoned stages older than 24 hours independent of cap)"
    )
    };
    let mut args = env::args_os().skip(1);
    let mode = match args.next().as_deref().and_then(|arg| arg.to_str()) {
        Some("--apply") => GcMode::Apply,
        Some("--dry-run") => GcMode::DryRun,
        _ => return Err(usage()),
    };
    let root = args.next().ok_or_else(usage)?;
    let cap = match args.next() {
        Some(value) => value
            .to_str()
            .ok_or_else(usage)?
            .parse::<u64>()
            .map_err(|_| usage())?,
        None => DEFAULT_CAP_BYTES,
    };
    if args.next().is_some() {
        return Err(usage());
    }
    let report = collect(Path::new(&root), cap, mode)?;
    println!(
        "{}",
        serde_json::json!({
            "dry_run": mode == GcMode::DryRun,
            "cap_bytes": cap,
            "remaining_snapshot_bytes": report.scanned_bytes - report.selected_bytes,
            "report": report,
        })
    );
    Ok(())
}
