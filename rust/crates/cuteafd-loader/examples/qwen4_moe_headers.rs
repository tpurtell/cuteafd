//! Inspect Qwen4-35B-A3B-FP8 without loading tensor payloads or opening any device.
use anyhow::{ensure, Context, Result};
use cuteafd_loader::families::qwen4::moe_fp8::Qwen4MoeFp8;
use cuteafd_loader::placement::families::qwen4::moe_experts::{ExpertHome, PACKAGE};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: qwen4_moe_headers SNAPSHOT [SPARK_WORLD SPARK_RANK]";
    let path = args.next().context(usage)?;
    let inventory = Qwen4MoeFp8::inspect(path.as_ref())?;
    println!("{inventory:#?}");
    if let Some(world) = args.next() {
        let world = world.to_str().context(usage)?.parse()?;
        let rank = args.next().context(usage)?;
        let rank = rank.to_str().context(usage)?.parse()?;
        ensure!(args.next().is_none(), "{usage}");
        for arena in inventory.expert_arenas(ExpertHome::Spark { world, rank }, 0..inventory.geometry.layers, true)? {
            println!("{} arena={} bytes={}", PACKAGE, arena.layout.id(), arena.layout.bytes());
            for layer in arena.layers {
                println!(
                    "layer={} program={} units={} map={}",
                    layer.map().layer,
                    layer.program(),
                    layer.map().resident_units(),
                    layer.map().fingerprint()
                );
            }
        }
    }
    Ok(())
}
