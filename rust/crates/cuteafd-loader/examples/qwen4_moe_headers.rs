//! Inspect Qwen4-35B-A3B-FP8 without loading tensor payloads or opening any device.
use anyhow::{Context, Result};
use cuteafd_loader::families::qwen4::moe_fp8::Qwen4MoeFp8;
use cuteafd_loader::plan::Checkpoint;

fn main() -> Result<()> {
    let path = std::env::args_os().nth(1).context("usage: qwen4_moe_headers SNAPSHOT")?;
    let checkpoint = Checkpoint::open(path.as_ref())?;
    let inventory = Qwen4MoeFp8::inspect(&checkpoint)?;
    println!("{inventory:#?}");
    Ok(())
}
